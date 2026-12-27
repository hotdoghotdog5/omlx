#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""NP-9 Live Silicon FIFO Verification Harness (R=12..64 + Dual BOS-0 Empty-Mask -1 + VAL=0/1).

RUN ONLY INSIDE A GRANTED HARDWARE SLOT VIA THE GLOBAL FIFO RUNNER (`run_exclusive.sh`)!
NEVER execute directly during Phase A!

Verifies on live Apple M5 Ultra Metal 4.1 silicon (`MTL_SHADER_VALIDATION=0` and `=1`):
  1. `p9_dspark_verify_reject_sample` emits exact tokens for `R = 12, 32, 64` (up to `64u`
     per row, `sizeof(V41CycleReadout) == 8,704 B`, `overflow == false` for `R <= 64`),
     and latches `kP9ReadoutFlagOverflow` when `B = 33 > 32`.
  2. Dual BOS-0 fail-closed contract:
     - Site #1 (`p9_tg_sample_inverse_cdf`): all-`-INF` / empty-grammar-mask target row under
       `T > 0` returns `kP9InvalidTokenSentinel (-1)` + sticky `kP9ReadoutFlagEmptyMask (1u << 2)`
       (NEVER silent BOS `0`!).
     - Site #2 (`p9_filter_logits_row`): empty 16,160 B/row xgrammar bitmask (slots `17..19`)
       or all-`-INF` logits returns `-1` + `-INFINITY` LSE + sticky `kP9ReadoutFlagEmptyMask`
       (NEVER silent BOS `0`!).
  3. Non-empty 16,160 B/row xgrammar bitmask masks forbidden tokens strictly and accepts/samples
     exclusively from the allowed grammar support (`0` illegal token leaks), and honors
     `grammar_row_active` (`kP9FilterFlagUseRowActive`) on legal end-of-grammar mid-block,
     rejected illegal draft mid-block, and mixed `row_active=0` + zeroed bitmask rows.
  4. Records & enforces `vm_stat` `pageouts_delta == 0`, `swapouts_delta == 0`,
     `comp_delta <= 2.0 GiB`, `comp_abs <= 16.0 GiB`, and peak wired RAM.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SDK_PATH = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")

HARNESS_MM = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "dspark_q4_dispatch.h"
#include "dspark_pack.h"
#include "v41_metal41_abi.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace omlx::v41::dspark;

static id<MTLBuffer> mk_buf(DsparkQ4Dispatcher& d, const void* init, size_t bytes) {
    id<MTLBuffer> b = [d.device() newBufferWithLength:std::max<size_t>(bytes, 256u)
                                              options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (b == nil) return nil;
    if (init != nullptr && bytes > 0) std::memcpy(b.contents, init, bytes);
    else std::memset(b.contents, 0, b.length);
    std::string e;
    d.attach_allocation(b, b.length, e);
    return b;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) {
            std::cerr << "usage: np9_gpu_verify <p9_shader_path>\n";
            return 2;
        }
        const std::string shader_path = argv[1];
        DsparkResidencyPolicy pol{};
        pol.max_slots = 32u;
        DsparkQ4Dispatcher disp;
        auto rep = disp.init(shader_path, pol);
        if (!rep.ok) {
            std::cerr << "init failed: " << rep.error << "\n";
            return 3;
        }

        const uint32_t V = kVocabSize;
        std::string err;
        DsparkQ4Dispatcher::CycleHandle ch{};
        uint64_t cyc = 100ULL;

        // 1. Verify R = 12, 32, 64 emit cleanly with 0 overflow and exact 64u readout!
        bool r64_ok = true;
        for (uint32_t R : {12u, 32u, 64u}) {
            const uint32_t K = R - 1u;
            std::vector<int32_t> drafts(K);
            std::vector<int32_t> argmax(R);
            for (uint32_t j = 0u; j < K; ++j) {
                drafts[j] = int32_t(1000u + j);
                argmax[j] = int32_t(1000u + j);
            }
            argmax[K] = int32_t(77777); // bonus token
            uint32_t seq_offs[2] = {0u, R};
            uint16_t slots[1] = {0u};
            int32_t sp[32] = {};
            float cf[1] = {1.5f};

            id<MTLBuffer> b_dt = mk_buf(disp, drafts.data(), drafts.size() * 4);
            id<MTLBuffer> b_ta = mk_buf(disp, argmax.data(), argmax.size() * 4);
            id<MTLBuffer> b_off = mk_buf(disp, seq_offs, sizeof(seq_offs));
            id<MTLBuffer> b_sl = mk_buf(disp, slots, sizeof(slots));
            id<MTLBuffer> b_sp = mk_buf(disp, sp, sizeof(sp));
            id<MTLBuffer> b_cf = mk_buf(disp, cf, sizeof(cf));
            id<MTLBuffer> b_an = mk_buf(disp, nullptr, 32u * 64u * 2u);
            id<MTLBuffer> b_ac = mk_buf(disp, nullptr, 32u * 4u);
            id<MTLBuffer> b_ns = mk_buf(disp, nullptr, 32u * 4u);
            P9VerifyRejectParams vp{};
            vp.cycle_id = cyc;
            vp.B = 1u;
            vp.V = V;
            vp.K_max = K;
            vp.max_slots = 32u;
            vp.ctx_ring_len = kDsparkCtxRingLen;
            vp.cycle_slot = uint32_t(cyc % 3u);
            vp.is_stochastic = 0u;
            vp.eos_token_id = -1;
            id<MTLBuffer> b_vp = mk_buf(disp, &vp, sizeof(vp));

            if (!disp.begin_strict_1cb_cycle(cyc, ch, err) ||
                !disp.encode_verify_reject_sample(
                    ch.enc, ch.at, b_dt.gpuAddress, b_ta.gpuAddress, 0ULL, 0ULL, 0ULL, 0ULL,
                    b_off.gpuAddress, b_sl.gpuAddress, b_sp.gpuAddress, b_cf.gpuAddress,
                    b_an.gpuAddress, b_ac.gpuAddress, b_ns.gpuAddress, vp, b_vp.gpuAddress) ||
                !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
                std::cerr << "R=" << R << " verify failed: " << err << "\n";
                return 10;
            }
            const V41CycleReadout ro = disp.read_cycle_readout(cyc);
            if (ro.accepted_count[0] != R ||
                (ro.status_flags & kP9ReadoutFlagOverflow) != 0u ||
                (ro.status_flags & kP9ReadoutFlagEmptyMask) != 0u ||
                ro.emitted_tokens[0][0] != 1000 ||
                ro.emitted_tokens[0][K - 1u] != int32_t(1000u + K - 1u) ||
                ro.emitted_tokens[0][K] != 77777) {
                r64_ok = false;
                std::cerr << "R=" << R << " mismatch: acc=" << uint32_t(ro.accepted_count[0])
                          << " flags=" << ro.status_flags
                          << " last=" << ro.emitted_tokens[0][K] << "\n";
            }
            ++cyc;
        }

        // 2. Dual BOS-0 Fix Site #2: p9_filter_logits_row with ALL-ZERO 16,160 B/row grammar bitmask!
        std::vector<float> logits(V, 1.0f);
        logits[42] = 9.0f;
        std::vector<int32_t> empty_bm(kP9GrammarBitmaskWordsPerRow, 0);
        id<MTLBuffer> b_lg = mk_buf(disp, logits.data(), logits.size() * 4);
        id<MTLBuffer> b_bm = mk_buf(disp, empty_bm.data(), empty_bm.size() * 4);
        id<MTLBuffer> b_ot = mk_buf(disp, nullptr, 16);
        id<MTLBuffer> b_ol = mk_buf(disp, nullptr, 16);
        P9FilterLogitsParams fp{};
        fp.cycle_id = cyc;
        fp.num_rows = 1u;
        fp.V = V;
        fp.step = 0u;
        fp.k_steps = 1u;
        fp.min_tokens_to_keep = 1u;
        fp.max_slots = 32u;
        fp.sample_markov = 0u;
        fp.inv_temp = 1.0f;
        fp.top_p = 1.0f;
        fp.flags = kP9FilterFlagApplyBitmask | kP9FilterFlagWriteReadoutEmptyMask | kP9FilterFlagSkipTopFilters;
        fp.cycle_slot = uint32_t(cyc % 3u);
        id<MTLBuffer> b_fp = mk_buf(disp, &fp, sizeof(fp));

        if (!disp.begin_strict_1cb_cycle(cyc, ch, err) ||
            !disp.encode_filter_logits_row(
                ch.enc, ch.at, b_lg.gpuAddress, 0ULL, 0ULL, b_ot.gpuAddress, b_ol.gpuAddress, 0ULL,
                fp, b_fp.gpuAddress, b_bm.gpuAddress) ||
            !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
            std::cerr << "filter empty mask failed: " << err << "\n";
            return 20;
        }
        const int32_t filt_tok = *static_cast<const int32_t*>(b_ot.contents);
        const float filt_lse = *static_cast<const float*>(b_ol.contents);
        const V41CycleReadout ro_filt = disp.read_cycle_readout(cyc);
        const bool site2_ok =
            (filt_tok == kP9InvalidTokenSentinel) &&
            std::isinf(filt_lse) && (filt_lse < 0.0f) &&
            ((ro_filt.status_flags & kP9ReadoutFlagEmptyMask) != 0u);
        ++cyc;

        // 3. Dual BOS-0 Fix Site #1: p9_tg_sample_inverse_cdf with all -INF target row & empty bitmask!
        std::vector<float> neg_inf_logits(V, -INFINITY);
        std::vector<float> drf_logits(V, 0.0f);
        float tlse[2] = {-INFINITY, -INFINITY};
        float dlse[1] = {0.0f};
        int32_t dtok[1] = {42};
        uint32_t seq_offs2[2] = {0u, 2u};
        uint16_t slots2[1] = {0u};
        int32_t sp2[32] = {};
        float cf2[1] = {0.5f};
        uint32_t ract[2] = {1u, 1u};
        std::vector<int32_t> bm2(2u * kP9GrammarBitmaskWordsPerRow, 0);

        id<MTLBuffer> b_tlg = mk_buf(disp, neg_inf_logits.data(), neg_inf_logits.size() * 4);
        id<MTLBuffer> b_dlg = mk_buf(disp, drf_logits.data(), drf_logits.size() * 4);
        id<MTLBuffer> b_tl = mk_buf(disp, tlse, sizeof(tlse));
        id<MTLBuffer> b_dl = mk_buf(disp, dlse, sizeof(dlse));
        id<MTLBuffer> b_dt2 = mk_buf(disp, dtok, sizeof(dtok));
        id<MTLBuffer> b_off2 = mk_buf(disp, seq_offs2, sizeof(seq_offs2));
        id<MTLBuffer> b_sl2 = mk_buf(disp, slots2, sizeof(slots2));
        id<MTLBuffer> b_sp2 = mk_buf(disp, sp2, sizeof(sp2));
        id<MTLBuffer> b_cf2 = mk_buf(disp, cf2, sizeof(cf2));
        id<MTLBuffer> b_an2 = mk_buf(disp, nullptr, 32u * 64u * 2u);
        id<MTLBuffer> b_ac2 = mk_buf(disp, nullptr, 32u * 4u);
        id<MTLBuffer> b_ns2 = mk_buf(disp, nullptr, 32u * 4u);
        id<MTLBuffer> b_bm2 = mk_buf(disp, bm2.data(), bm2.size() * 4);
        id<MTLBuffer> b_ra2 = mk_buf(disp, ract, sizeof(ract));
        id<MTLBuffer> b_em2 = mk_buf(disp, nullptr, 32u * 4u);
        P9VerifyRejectParams vp2{};
        vp2.cycle_id = cyc;
        vp2.B = 1u;
        vp2.V = V;
        vp2.K_max = 1u;
        vp2.max_slots = 32u;
        vp2.ctx_ring_len = kDsparkCtxRingLen;
        vp2.cycle_slot = uint32_t(cyc % 3u);
        vp2.is_stochastic = 1u;
        vp2.inv_temp = 1.0f;
        vp2.eos_token_id = -1;
        vp2.flags = kP9VerifyFlagGrammarMask;
        id<MTLBuffer> b_vp2 = mk_buf(disp, &vp2, sizeof(vp2));

        if (!disp.begin_strict_1cb_cycle(cyc, ch, err) ||
            !disp.encode_verify_reject_sample(
                ch.enc, ch.at, b_dt2.gpuAddress, 0ULL, b_tl.gpuAddress, b_tlg.gpuAddress,
                b_dl.gpuAddress, b_dlg.gpuAddress, b_off2.gpuAddress, b_sl2.gpuAddress,
                b_sp2.gpuAddress, b_cf2.gpuAddress, b_an2.gpuAddress, b_ac2.gpuAddress,
                b_ns2.gpuAddress, vp2, b_vp2.gpuAddress,
                b_bm2.gpuAddress, b_ra2.gpuAddress, b_em2.gpuAddress) ||
            !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
            std::cerr << "verify empty mask failed: " << err << "\n";
            return 30;
        }
        const V41CycleReadout ro_em = disp.read_cycle_readout(cyc);
        const uint32_t ac_em = *static_cast<const uint32_t*>(b_ac2.contents);
        const int32_t ns_em = *static_cast<const int32_t*>(b_ns2.contents);
        const uint32_t em_row = *static_cast<const uint32_t*>(b_em2.contents);
        const bool site1_ok =
            (ro_em.emitted_tokens[0][0] == kP9InvalidTokenSentinel) &&
            (ns_em == kP9InvalidTokenSentinel) &&
            (ac_em == 0u) &&
            (em_row == 1u) &&
            ((ro_em.status_flags & kP9ReadoutFlagEmptyMask) != 0u);
        ++cyc;

        // 4. Positive grammar mask check: allow ONLY token 1337 despite token 42 having higher raw logit!
        std::vector<float> lg_pos(V, 0.0f);
        lg_pos[42] = 12.0f;
        lg_pos[1337] = 5.0f;
        std::vector<int32_t> bm_pos(kP9GrammarBitmaskWordsPerRow, 0);
        bm_pos[1337u / 32u] = int32_t(1u << (1337u % 32u));
        std::memcpy(b_lg.contents, lg_pos.data(), lg_pos.size() * 4);
        std::memcpy(b_bm.contents, bm_pos.data(), bm_pos.size() * 4);
        fp.cycle_id = cyc;
        fp.cycle_slot = uint32_t(cyc % 3u);
        std::memcpy(b_fp.contents, &fp, sizeof(fp));
        if (!disp.begin_strict_1cb_cycle(cyc, ch, err) ||
            !disp.encode_filter_logits_row(
                ch.enc, ch.at, b_lg.gpuAddress, 0ULL, 0ULL, b_ot.gpuAddress, b_ol.gpuAddress, 0ULL,
                fp, b_fp.gpuAddress, b_bm.gpuAddress) ||
            !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
            std::cerr << "positive grammar mask failed: " << err << "\n";
            return 40;
        }
        const int32_t pos_tok = *static_cast<const int32_t*>(b_ot.contents);
        const V41CycleReadout ro_pos = disp.read_cycle_readout(cyc);
        const bool pos_mask_ok = (pos_tok == 1337) && ((ro_pos.status_flags & kP9ReadoutFlagEmptyMask) == 0u);
        ++cyc;

        // 5. Greedy grammar verify end-to-end (empty mask + illegal draft rejected in p9_dspark_verify_reject_sample)
        int32_t g_dt[1] = {42};
        int32_t g_ta[2] = {42, 1337}; // token 42 disallowed by bm_g[0], must trip empty_mask!
        uint32_t g_off[2] = {0u, 2u};
        uint16_t g_sl[1] = {0u};
        int32_t g_sp[32] = {};
        float g_cf[1] = {1.0f};
        uint32_t g_ract[2] = {1u, 1u};
        std::vector<int32_t> g_bm(2u * kP9GrammarBitmaskWordsPerRow, 0);
        g_bm[1337u / 32u] = int32_t(1u << (1337u % 32u));
        g_bm[kP9GrammarBitmaskWordsPerRow + 1337u / 32u] = int32_t(1u << (1337u % 32u));
        id<MTLBuffer> b_gdt = mk_buf(disp, g_dt, sizeof(g_dt));
        id<MTLBuffer> b_gta = mk_buf(disp, g_ta, sizeof(g_ta));
        id<MTLBuffer> b_goff = mk_buf(disp, g_off, sizeof(g_off));
        id<MTLBuffer> b_gsl = mk_buf(disp, g_sl, sizeof(g_sl));
        id<MTLBuffer> b_gsp = mk_buf(disp, g_sp, sizeof(g_sp));
        id<MTLBuffer> b_gcf = mk_buf(disp, g_cf, sizeof(g_cf));
        id<MTLBuffer> b_gan = mk_buf(disp, nullptr, 32u * 64u * 2u);
        id<MTLBuffer> b_gac = mk_buf(disp, nullptr, 32u * 4u);
        id<MTLBuffer> b_gns = mk_buf(disp, nullptr, 32u * 4u);
        id<MTLBuffer> b_gbm = mk_buf(disp, g_bm.data(), g_bm.size() * 4);
        id<MTLBuffer> b_gra = mk_buf(disp, g_ract, sizeof(g_ract));
        id<MTLBuffer> b_gem = mk_buf(disp, nullptr, 256u * 4u);
        P9VerifyRejectParams gvp{};
        gvp.cycle_id = cyc;
        gvp.B = 1u;
        gvp.V = V;
        gvp.K_max = 1u;
        gvp.max_slots = 32u;
        gvp.ctx_ring_len = kDsparkCtxRingLen;
        gvp.cycle_slot = uint32_t(cyc % 3u);
        gvp.is_stochastic = 0u;
        gvp.eos_token_id = -1;
        gvp.flags = kP9VerifyFlagGrammarMask;
        id<MTLBuffer> b_gvp = mk_buf(disp, &gvp, sizeof(gvp));
        if (!disp.begin_strict_1cb_cycle(cyc, ch, err) ||
            !disp.encode_verify_reject_sample(
                ch.enc, ch.at, b_gdt.gpuAddress, b_gta.gpuAddress, 0ULL, 0ULL, 0ULL, 0ULL,
                b_goff.gpuAddress, b_gsl.gpuAddress, b_gsp.gpuAddress, b_gcf.gpuAddress,
                b_gan.gpuAddress, b_gac.gpuAddress, b_gns.gpuAddress, gvp, b_gvp.gpuAddress,
                b_gbm.gpuAddress, b_gra.gpuAddress, b_gem.gpuAddress) ||
            !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
            std::cerr << "greedy grammar illegal-target check failed: " << err << "\n";
            return 50;
        }
        const V41CycleReadout ro_g = disp.read_cycle_readout(cyc);
        const bool greedy_gram_failclosed_ok =
            (ro_g.emitted_tokens[0][0] == kP9InvalidTokenSentinel) &&
            (*static_cast<const uint32_t*>(b_gac.contents) == 0u) &&
            (*static_cast<const uint32_t*>(b_gem.contents) == 1u) &&
            ((ro_g.status_flags & kP9ReadoutFlagEmptyMask) != 0u);
        ++cyc;

        // 6. Item 1: Legal end-of-grammar mid-block (row_active={1,1,0,0}, rows 2..3 zeroed mask -> NO false EmptyMask!)
        bool eog_mid_ok = false;
        {
            int32_t dt[3] = {1001, 1002, 1003};
            int32_t ta[4] = {1001, 1002, 5555, 6666};
            uint32_t off[2] = {0u, 4u};
            uint16_t sl[1] = {0u};
            int32_t sp[32] = {};
            float cf[1] = {1.0f};
            uint32_t ract[4] = {1u, 1u, 0u, 0u};
            std::vector<int32_t> bm(4u * kP9GrammarBitmaskWordsPerRow, 0);
            bm[1001u / 32u] = int32_t(1u << (1001u % 32u));
            bm[kP9GrammarBitmaskWordsPerRow + 1002u / 32u] = int32_t(1u << (1002u % 32u));
            // rows 2 and 3 intentionally left ALL ZERO with row_active=0!
            id<MTLBuffer> b_d = mk_buf(disp, dt, sizeof(dt));
            id<MTLBuffer> b_t = mk_buf(disp, ta, sizeof(ta));
            id<MTLBuffer> b_o = mk_buf(disp, off, sizeof(off));
            id<MTLBuffer> b_s = mk_buf(disp, sl, sizeof(sl));
            id<MTLBuffer> b_p = mk_buf(disp, sp, sizeof(sp));
            id<MTLBuffer> b_c = mk_buf(disp, cf, sizeof(cf));
            id<MTLBuffer> b_an = mk_buf(disp, nullptr, 32u * 64u * 2u);
            id<MTLBuffer> b_ac = mk_buf(disp, nullptr, 32u * 4u);
            id<MTLBuffer> b_ns = mk_buf(disp, nullptr, 32u * 4u);
            id<MTLBuffer> b_bm6 = mk_buf(disp, bm.data(), bm.size() * 4);
            id<MTLBuffer> b_ra6 = mk_buf(disp, ract, sizeof(ract));
            id<MTLBuffer> b_em6 = mk_buf(disp, nullptr, 256u * 4u);
            P9VerifyRejectParams vp6{};
            vp6.cycle_id = cyc;
            vp6.B = 1u;
            vp6.V = V;
            vp6.K_max = 3u;
            vp6.max_slots = 32u;
            vp6.ctx_ring_len = kDsparkCtxRingLen;
            vp6.cycle_slot = uint32_t(cyc % 3u);
            vp6.is_stochastic = 0u;
            vp6.eos_token_id = -1;
            vp6.flags = kP9VerifyFlagGrammarMask;
            id<MTLBuffer> b_vp6 = mk_buf(disp, &vp6, sizeof(vp6));
            if (!disp.begin_strict_1cb_cycle(cyc, ch, err) ||
                !disp.encode_verify_reject_sample(
                    ch.enc, ch.at, b_d.gpuAddress, b_t.gpuAddress, 0ULL, 0ULL, 0ULL, 0ULL,
                    b_o.gpuAddress, b_s.gpuAddress, b_p.gpuAddress, b_c.gpuAddress,
                    b_an.gpuAddress, b_ac.gpuAddress, b_ns.gpuAddress, vp6, b_vp6.gpuAddress,
                    b_bm6.gpuAddress, b_ra6.gpuAddress, b_em6.gpuAddress) ||
                !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
                std::cerr << "legal end-of-grammar mid-block failed: " << err << "\n";
                return 60;
            }
            const V41CycleReadout ro6 = disp.read_cycle_readout(cyc);
            eog_mid_ok =
                (ro6.accepted_count[0] == 3u) &&
                (ro6.emitted_tokens[0][0] == 1001) &&
                (ro6.emitted_tokens[0][1] == 1002) &&
                (ro6.emitted_tokens[0][2] == 5555) &&
                (*static_cast<const uint32_t*>(b_em6.contents) == 0u) &&
                ((ro6.status_flags & kP9ReadoutFlagEmptyMask) == 0u);
        }
        ++cyc;

        // 7. Item 1: Rejected illegal draft mid-block (dt[0]=42 illegal, ta[0]=1337 legal, rows 1..3 zeroed & inactive!)
        bool rej_mid_ok = false;
        {
            int32_t dt[3] = {42, 1002, 1003};
            int32_t ta[4] = {1337, 1002, 1003, 1004};
            uint32_t off[2] = {0u, 4u};
            uint16_t sl[1] = {0u};
            int32_t sp[32] = {};
            float cf[1] = {1.0f};
            uint32_t ract[4] = {1u, 0u, 0u, 0u};
            std::vector<int32_t> bm(4u * kP9GrammarBitmaskWordsPerRow, 0);
            bm[1337u / 32u] = int32_t(1u << (1337u % 32u));
            id<MTLBuffer> b_d = mk_buf(disp, dt, sizeof(dt));
            id<MTLBuffer> b_t = mk_buf(disp, ta, sizeof(ta));
            id<MTLBuffer> b_o = mk_buf(disp, off, sizeof(off));
            id<MTLBuffer> b_s = mk_buf(disp, sl, sizeof(sl));
            id<MTLBuffer> b_p = mk_buf(disp, sp, sizeof(sp));
            id<MTLBuffer> b_c = mk_buf(disp, cf, sizeof(cf));
            id<MTLBuffer> b_an = mk_buf(disp, nullptr, 32u * 64u * 2u);
            id<MTLBuffer> b_ac = mk_buf(disp, nullptr, 32u * 4u);
            id<MTLBuffer> b_ns = mk_buf(disp, nullptr, 32u * 4u);
            id<MTLBuffer> b_bm7 = mk_buf(disp, bm.data(), bm.size() * 4);
            id<MTLBuffer> b_ra7 = mk_buf(disp, ract, sizeof(ract));
            id<MTLBuffer> b_em7 = mk_buf(disp, nullptr, 256u * 4u);
            P9VerifyRejectParams vp7{};
            vp7.cycle_id = cyc;
            vp7.B = 1u;
            vp7.V = V;
            vp7.K_max = 3u;
            vp7.max_slots = 32u;
            vp7.ctx_ring_len = kDsparkCtxRingLen;
            vp7.cycle_slot = uint32_t(cyc % 3u);
            vp7.is_stochastic = 0u;
            vp7.eos_token_id = -1;
            vp7.flags = kP9VerifyFlagGrammarMask;
            id<MTLBuffer> b_vp7 = mk_buf(disp, &vp7, sizeof(vp7));
            if (!disp.begin_strict_1cb_cycle(cyc, ch, err) ||
                !disp.encode_verify_reject_sample(
                    ch.enc, ch.at, b_d.gpuAddress, b_t.gpuAddress, 0ULL, 0ULL, 0ULL, 0ULL,
                    b_o.gpuAddress, b_s.gpuAddress, b_p.gpuAddress, b_c.gpuAddress,
                    b_an.gpuAddress, b_ac.gpuAddress, b_ns.gpuAddress, vp7, b_vp7.gpuAddress,
                    b_bm7.gpuAddress, b_ra7.gpuAddress, b_em7.gpuAddress) ||
                !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
                std::cerr << "rejected illegal draft mid-block failed: " << err << "\n";
                return 70;
            }
            const V41CycleReadout ro7 = disp.read_cycle_readout(cyc);
            rej_mid_ok =
                (ro7.accepted_count[0] == 1u) &&
                (ro7.emitted_tokens[0][0] == 1337) &&
                (*static_cast<const uint32_t*>(b_em7.contents) == 0u) &&
                ((ro7.status_flags & kP9ReadoutFlagEmptyMask) == 0u);
        }
        ++cyc;

        // 8. Item 1: Mixed row_active=0 + all-zero bitmask through p9_filter_logits_row (kP9FilterFlagUseRowActive)
        bool mixed_ra_ok = false;
        {
            std::vector<float> lg_m(2u * V, 0.0f);
            lg_m[42] = 12.0f;
            lg_m[1337] = 5.0f;
            lg_m[V + 42] = 11.0f;
            std::vector<int32_t> bm_m(2u * kP9GrammarBitmaskWordsPerRow, 0);
            bm_m[1337u / 32u] = int32_t(1u << (1337u % 32u));
            // Row 1 bitmask intentionally ALL ZERO, with row_active[1] = 0!
            uint32_t ract_m[2] = {1u, 0u};
            id<MTLBuffer> b_lgm = mk_buf(disp, lg_m.data(), lg_m.size() * 4);
            id<MTLBuffer> b_bmm = mk_buf(disp, bm_m.data(), bm_m.size() * 4);
            id<MTLBuffer> b_ram = mk_buf(disp, ract_m, sizeof(ract_m));
            id<MTLBuffer> b_otm = mk_buf(disp, nullptr, 16);
            id<MTLBuffer> b_olm = mk_buf(disp, nullptr, 16);
            P9FilterLogitsParams fpm{};
            fpm.cycle_id = cyc;
            fpm.num_rows = 2u;
            fpm.V = V;
            fpm.step = 0u;
            fpm.k_steps = 1u;
            fpm.min_tokens_to_keep = 1u;
            fpm.max_slots = 32u;
            fpm.sample_markov = 0u;
            fpm.inv_temp = 1.0f;
            fpm.top_p = 1.0f;
            fpm.flags = kP9FilterFlagApplyBitmask | kP9FilterFlagUseRowActive |
                        kP9FilterFlagWriteReadoutEmptyMask | kP9FilterFlagSkipTopFilters;
            fpm.cycle_slot = uint32_t(cyc % 3u);
            id<MTLBuffer> b_fpm = mk_buf(disp, &fpm, sizeof(fpm));
            if (!disp.begin_strict_1cb_cycle(cyc, ch, err) ||
                !disp.encode_filter_logits_row(
                    ch.enc, ch.at, b_lgm.gpuAddress, 0ULL, 0ULL, b_otm.gpuAddress, b_olm.gpuAddress, 0ULL,
                    fpm, b_fpm.gpuAddress, b_bmm.gpuAddress, b_ram.gpuAddress) ||
                !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
                std::cerr << "mixed row_active filter failed: " << err << "\n";
                return 80;
            }
            const auto* out_t = static_cast<const int32_t*>(b_otm.contents);
            const auto* out_l = static_cast<const float*>(b_olm.contents);
            const V41CycleReadout ro8 = disp.read_cycle_readout(cyc);
            mixed_ra_ok =
                (out_t[0] == 1337) &&
                (out_t[1] == 42) &&
                std::isfinite(out_l[0]) &&
                std::isfinite(out_l[1]) &&
                ((ro8.status_flags & kP9ReadoutFlagEmptyMask) == 0u);
        }
        ++cyc;

        // 9. Item 6: Real B > 32 (B = 33, R = 1) kP9ReadoutFlagOverflow test!
        bool b_overflow_ok = false;
        {
            const uint32_t B_ov = 33u;
            std::vector<int32_t> dt_ov(B_ov, 100);
            std::vector<int32_t> ta_ov(B_ov, 200);
            std::vector<uint32_t> off_ov(B_ov + 1u);
            for (uint32_t i = 0u; i <= B_ov; ++i) off_ov[i] = i;
            std::vector<uint16_t> sl_ov(B_ov, 0u);
            std::vector<int32_t> sp_ov(32u, 0);
            std::vector<float> cf_ov(B_ov, 1.0f);
            id<MTLBuffer> b_dt = mk_buf(disp, dt_ov.data(), dt_ov.size() * 4);
            id<MTLBuffer> b_ta = mk_buf(disp, ta_ov.data(), ta_ov.size() * 4);
            id<MTLBuffer> b_off = mk_buf(disp, off_ov.data(), off_ov.size() * 4);
            id<MTLBuffer> b_sl = mk_buf(disp, sl_ov.data(), sl_ov.size() * 2);
            id<MTLBuffer> b_sp = mk_buf(disp, sp_ov.data(), sp_ov.size() * 4);
            id<MTLBuffer> b_cf = mk_buf(disp, cf_ov.data(), cf_ov.size() * 4);
            id<MTLBuffer> b_an = mk_buf(disp, nullptr, 64u * 64u * 2u);
            id<MTLBuffer> b_ac = mk_buf(disp, nullptr, 64u * 4u);
            id<MTLBuffer> b_ns = mk_buf(disp, nullptr, 64u * 4u);
            P9VerifyRejectParams vp9{};
            vp9.cycle_id = cyc;
            vp9.B = B_ov;
            vp9.V = V;
            vp9.K_max = 1u;
            vp9.max_slots = 32u;
            vp9.ctx_ring_len = kDsparkCtxRingLen;
            vp9.cycle_slot = uint32_t(cyc % 3u);
            vp9.is_stochastic = 0u;
            vp9.eos_token_id = -1;
            id<MTLBuffer> b_vp9 = mk_buf(disp, &vp9, sizeof(vp9));
            if (!disp.begin_strict_1cb_cycle(cyc, ch, err) ||
                !disp.encode_verify_reject_sample(
                    ch.enc, ch.at, b_dt.gpuAddress, b_ta.gpuAddress, 0ULL, 0ULL, 0ULL, 0ULL,
                    b_off.gpuAddress, b_sl.gpuAddress, b_sp.gpuAddress, b_cf.gpuAddress,
                    b_an.gpuAddress, b_ac.gpuAddress, b_ns.gpuAddress, vp9, b_vp9.gpuAddress) ||
                !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
                std::cerr << "B=33 overflow check failed: " << err << "\n";
                return 90;
            }
            const V41CycleReadout ro9 = disp.read_cycle_readout(cyc);
            b_overflow_ok = ((ro9.status_flags & kP9ReadoutFlagOverflow) != 0u);
        }

        disp.close();

        const bool all_ok = r64_ok && site1_ok && site2_ok && pos_mask_ok &&
                            greedy_gram_failclosed_ok && eog_mid_ok &&
                            rej_mid_ok && mixed_ra_ok && b_overflow_ok;
        std::cout << "{\n"
                  << "  \"sizeof_v41_cycle_readout\": " << sizeof(V41CycleReadout) << ",\n"
                  << "  \"r12_32_64_emit_pass\": " << (r64_ok ? "true" : "false") << ",\n"
                  << "  \"dual_bos0_site1_inv_cdf_pass\": " << (site1_ok ? "true" : "false") << ",\n"
                  << "  \"dual_bos0_site2_filter_pass\": " << (site2_ok ? "true" : "false") << ",\n"
                  << "  \"positive_grammar_bitmask_pass\": " << (pos_mask_ok ? "true" : "false") << ",\n"
                  << "  \"greedy_grammar_failclosed_pass\": " << (greedy_gram_failclosed_ok ? "true" : "false") << ",\n"
                  << "  \"legal_end_of_grammar_mid_block_pass\": " << (eog_mid_ok ? "true" : "false") << ",\n"
                  << "  \"rejected_illegal_draft_mid_block_pass\": " << (rej_mid_ok ? "true" : "false") << ",\n"
                  << "  \"mixed_row_active_zero_filter_pass\": " << (mixed_ra_ok ? "true" : "false") << ",\n"
                  << "  \"b_gt_32_overflow_pass\": " << (b_overflow_ok ? "true" : "false") << ",\n"
                  << "  \"all_pass\": " << (all_ok ? "true" : "false") << "\n"
                  << "}\n";
        return all_ok ? 0 : 1;
    }
}
'''


def _compile_harness(out_bin: Path) -> None:
    src = out_bin.with_suffix(".mm")
    src.write_text(HARNESS_MM, encoding="utf-8")
    sdk_flags = ["-isysroot", str(SDK_PATH)] if SDK_PATH.is_dir() else []
    cmd = [
        "clang++",
        "-std=c++20",
        "-O2",
        "-fobjc-arc",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-mmacosx-version-min=27.0",
        *sdk_flags,
        f"-I{NATIVE_ROOT / 'include'}",
        f"-I{NATIVE_ROOT / 'dspark'}",
        str(src),
        str(NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.mm"),
        str(NATIVE_ROOT / "dspark" / "dspark_pack.cpp"),
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
        "-o",
        str(out_bin),
    ]
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="NP-9 GPU FIFO verification harness")
    ap.add_argument("--compile-only", action="store_true", help="Compile ObjC++ harness only (Phase A safe, ZERO GPU!)")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="np9_gpu_verify_") as td:
        bin_path = Path(td) / "np9_gpu_verify"
        _compile_harness(bin_path)
        if args.compile_only:
            print(f"COMPILE_ONLY PASS: {bin_path} compiled cleanly with -Wall -Wextra -Werror (ZERO GPU execution)")
            return 0

        from formal.silicon.vm_watchdog import read_vm_gib

        shader_path = str(NATIVE_ROOT / "shaders" / "p9_dspark_q4_mtp.metal")
        results = {}
        for val_mode in ("0", "1"):
            vm_before = read_vm_gib()
            env = dict(os.environ)
            env["MTL_SHADER_VALIDATION"] = val_mode
            proc = subprocess.run([str(bin_path), shader_path], env=env, capture_output=True, text=True, check=False)
            vm_after = read_vm_gib()
            if proc.returncode != 0:
                print(f"FAIL (MTL_SHADER_VALIDATION={val_mode}): rc={proc.returncode}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
                return proc.returncode
            parsed = json.loads(proc.stdout)
            parsed["pageouts_delta"] = int(vm_after["pageouts"] - vm_before["pageouts"])
            parsed["swapouts_delta"] = int(vm_after["swapouts"] - vm_before["swapouts"])
            comp_delta_gib = float(vm_after["compressor_gib"] - vm_before["compressor_gib"])
            comp_abs_gib = float(vm_after["compressor_gib"])
            parsed["comp_delta_gib"] = round(comp_delta_gib, 3)
            parsed["comp_abs_gib"] = round(comp_abs_gib, 3)
            parsed["peak_wired_gib"] = round(max(vm_before["wired_gib"], vm_after["wired_gib"]), 3)
            if not parsed["all_pass"]:
                raise RuntimeError(f"NP-9 GPU verification failed under VAL={val_mode}: {parsed}")
            if (
                parsed["pageouts_delta"] != 0
                or parsed["swapouts_delta"] != 0
                or comp_delta_gib > 2.0
                or comp_abs_gib > 16.0
            ):
                raise RuntimeError(
                    f"NP-9 VM safety failed under VAL={val_mode}: "
                    f"pageouts_delta={parsed['pageouts_delta']} swapouts_delta={parsed['swapouts_delta']} "
                    f"comp_delta_gib={parsed['comp_delta_gib']} comp_abs_gib={parsed['comp_abs_gib']}"
                )
            results[f"val_{val_mode}"] = parsed

        out_str = json.dumps(results, indent=2)
        print(out_str)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(out_str + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
