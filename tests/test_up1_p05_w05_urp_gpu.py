# SPDX-License-Identifier: MIT
"""UP1-P05 W0-5: GPU parity and cold-SLC timing race, URP vs the live compact gather + unpack.

Run only through /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh inside a granted FIFO slot.

The harness links the shipped dispatchers and encodes both arms the way the engine does:
  live: gather(window + M * 512 pooled rows) -> unpack(all)
  urp:  gather(window) -> unpack(window) -> clear + mark -> rank -> remap + decode
"""

from __future__ import annotations

import json
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

HARNESS_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#import "csa2/csa2_w0p2v3_dispatch.h"
#import "csa2/o56_urp_dispatch.h"
#import "runtime/v41_integrated_forward_impl.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

using namespace omlx::v41;
using ::v41::V41PrefillGatherTopkCompactArgsHost;

namespace {

constexpr uint32_t kSlot = 5u;
constexpr uint32_t kSlabShift = 11u; // 2,048 pages per slab, so the page ids span several slabs
constexpr uint32_t kPagesPerSlab = 1u << kSlabShift;
constexpr uint64_t kPageBytes = uint64_t(kPageRows) * kCompRowBytes;
constexpr uint32_t kPackedGrid[3] = {7u, 3u, 1u};
constexpr uint32_t kShortGrid[3] = {2u, 5u, 1u};

[[noreturn]] void die(const std::string& message) {
    std::fprintf(stderr, "harness: %s\n", message.c_str());
    std::exit(1);
}

uint32_t mix(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352Du;
    x ^= x >> 15; x *= 0x846CA68Bu;
    return x ^ (x >> 16);
}

struct Options {
    std::map<std::string, uint32_t> values;
    uint32_t get(const std::string& name) const {
        const auto it = values.find(name);
        if (it == values.end()) die("missing option " + name);
        return it->second;
    }
};

// One sequence: a top-K table, and the host's own answer for the union.
struct Sequence {
    uint32_t idx_src = 0, kv_src = 0, ratio = 0, M = 0, q_off = 0, start_pos = 0, num_pooled = 0;
    id<MTLBuffer> topk = nil;

    uint32_t visible(uint32_t q) const { return std::min((start_pos + q + 1u) / ratio, num_pooled); }
    uint32_t selected(uint32_t q, uint32_t k) const {
        return static_cast<const uint32_t*>(topk.contents)[uint64_t(q_off + q) * kIdxTopK + k];
    }
};

struct Expected { uint32_t n_unique = 0, bad_pages = 0; };

class Harness {
public:
    Harness(const std::string& native_root, const std::string& p1_metallib, const Options& opt)
        : native_root_(native_root), opt_(opt) {
        dev_ = MTLCreateSystemDefaultDevice();
        if (dev_ == nil) die("no Metal device");
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:p1_metallib.c_str()]];
        id<MTLLibrary> lib = [dev_ newLibraryWithURL:url error:&err];
        id<MTLFunction> fn = [lib newFunctionWithName:@"v41_p1_prefill_gather_topk_compact"];
        if (fn == nil) die("live gather kernel not found");
        gather_ = [dev_ newComputePipelineStateWithFunction:fn error:&err];
        queue_ = [dev_ newMTL4CommandQueue];
        allocator_ = [dev_ newCommandAllocator];
        MTL4ArgumentTableDescriptor* table_desc = [MTL4ArgumentTableDescriptor new];
        table_desc.maxBufferBindCount = 16;
        table_ = [dev_ newArgumentTableWithDescriptor:table_desc error:&err];
        residency_ = [dev_ newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        if (gather_ == nil || queue_ == nil || allocator_ == nil || table_ == nil || residency_ == nil) {
            die("Metal 4 setup failed");
        }
        const auto report = p6_.initialize(dev_, native_root_ + "/shaders/p6_csa2_w0p2v3.metal");
        if (!report.ok) die("P6 dispatcher: " + report.error);
    }

    // The sequence under test, plus two smaller ones that run through the URP scratch before it.
    void prepare() {
        main_ = make_sequence(opt_.get("idx_src"), opt_.get("m"), opt_.get("q_off"), opt_.get("rows"), 0x51u);
        decoys_ = {make_sequence(0u, std::min(main_.M, 4u), 1u, opt_.get("rows"), 0xA3u),
                   make_sequence(6u, std::min(main_.M, 8u), 2u, opt_.get("rows"), 0xC7u)};

        const uint32_t rows = std::max({main_.num_pooled, decoys_[0].num_pooled, decoys_[1].num_pooled});
        num_pages_ = (rows + kPageRows - 1u) / kPageRows;
        page_ids_ = std::bit_ceil(num_pages_);
        for (uint32_t first = 0u; first < page_ids_; first += kPagesPerSlab) {
            id<MTLBuffer> slab = buffer(std::min(kPagesPerSlab, page_ids_) * kPageBytes);
            auto* words = static_cast<uint32_t*>(slab.contents);
            for (uint64_t i = 0u; i < slab.length / 4u; ++i) words[i] = mix(uint32_t(i) ^ (first << 13) ^ 0x9E3779B9u);
            slabs_[first >> kSlabShift] = slab.gpuAddress;
        }

        page_table_ = buffer(uint64_t(kNumKvSrcLayers) * kMaxBatch * kMaxPagesPerSeq * 4u);
        std::memset(page_table_.contents, 0xFF, page_table_.length);
        for (uint32_t kv = 0u; kv < kNumKvSrcLayers; ++kv) {
            // Scattered pages, and a different mapping per KV source.
            for (uint32_t p = 0u; p < num_pages_; ++p) entry(kv, p) = int32_t((p * 40503u + 17u + kv) & (page_ids_ - 1u));
        }
        for (uint32_t i = 0u; i < opt_.get("unmapped"); ++i) entry(main_.kv_src, i * 7u + 1u) = -1;

        prior_ = std::min(main_.start_pos, uint32_t(kWinSize));
        win_rows_ = prior_ + main_.M;
        win_ring_ = buffer(uint64_t(kSlot + 1u) * kWinSize * kWinRowBytes);
        win_new_ = buffer(uint64_t(main_.q_off + main_.M) * kWinRowBytes);
        std::memset(win_ring_.contents, 0x3C, win_ring_.length);
        std::memset(win_new_.contents, 0x35, win_new_.length);
        const uint64_t compact_rows = uint64_t(main_.M) * kIdxTopK;
        live_pool_ = buffer(compact_rows * kCompRowBytes);
        live_topk_ = buffer(uint64_t(main_.q_off + main_.M) * kIdxTopK * 4u);
        live_pool_bf_ = buffer(compact_rows * kO56PoolRowBytes);
        for (Arm* arm : {&live_, &urp_arm_}) {
            arm->window = buffer(uint64_t(win_rows_) * kWinRowBytes);
            arm->window_bf = buffer(uint64_t(win_rows_) * kO56PoolRowBytes);
            arm->gather_args = buffer(sizeof(V41PrefillGatherTopkCompactArgsHost));
            arm->unpack_args = buffer(sizeof(P6UnpackParams));
        }

        urp::O56UrpConfig config{};
        config.native_root = native_root_;
        config.cap_rows = opt_.get("cap_rows");
        config.max_query_rows = std::max(main_.M, 8u);
        config.host_visible_scratch = opt_.get("reps") == 0u; // the race uses Private scratch, as the engine does
        std::string error;
        urp_ = urp::O56UrpDispatcher::create(dev_, config, &error);
        if (urp_ == nullptr) die(error);
        for (id<MTLBuffer> b : urp_->owned_residency_buffers()) [residency_ addAllocation:b];
        if (opt_.get("reps") != 0u) evict_ = buffer(768ull << 20);
        [residency_ commit];
        [residency_ requestResidency];
        [queue_ addResidencySet:residency_];
    }

    void run_parity() {
        const Expected want = expected(main_);
        const Expected want_decoy[2] = {expected(decoys_[0]), expected(decoys_[1])};
        id<MTLBuffer> pool = urp_buffer(@"o56_urp_pool");
        id<MTLBuffer> remap = urp_buffer(@"o56_urp_remap");
        std::memset(pool.contents, 0xA5, pool.length);
        std::memset(remap.contents, 0xA5, remap.length);

        const bool with_decoys = opt_.get("decoys") != 0u;
        const uint32_t group = with_decoys ? 2u : 0u;
        urp::O56UrpOutputs out{};
        submit([&](id<MTL4ComputeCommandEncoder> enc) {
            encode_live(enc);
            encode_window(enc);
            urp_->invalidate_bitmaps();
            for (uint32_t i = 0u; i < group; ++i) encode_urp(enc, i, decoys_[i], &out);
            encode_urp(enc, group, main_, &out);
        });

        bool decoys_ok = true;
        for (uint32_t i = 0u; i < group; ++i) {
            const auto st = urp_->read_status(0u, i);
            decoys_ok = decoys_ok && st->n_unique == want_decoy[i].n_unique && st->bad_pages == want_decoy[i].bad_pages;
        }

        const auto st = urp_->read_status(0u, group);
        uint64_t mismatched_rows = 0u, invalid_rows = 0u, untouched = 1u;
        if (st->overflow == 0u) {
            const auto* live_topk = static_cast<const uint32_t*>(live_topk_.contents) + uint64_t(main_.q_off) * kIdxTopK;
            const auto* urp_topk = static_cast<const uint32_t*>(remap.contents);
            const auto* live_bf = static_cast<const uint8_t*>(live_pool_bf_.contents);
            const auto* urp_bf = static_cast<const uint8_t*>(pool.contents);
            for (uint64_t i = 0u; i < uint64_t(main_.M) * kIdxTopK; ++i) {
                const uint32_t a = live_topk[i], b = urp_topk[i];
                if (a == kO56InvalidRow || b == kO56InvalidRow) {
                    invalid_rows += 1u;
                    mismatched_rows += a != b;
                } else {
                    mismatched_rows += b >= st->n_unique ||
                        std::memcmp(live_bf + uint64_t(a) * kO56PoolRowBytes, urp_bf + uint64_t(b) * kO56PoolRowBytes,
                                    kO56PoolRowBytes) != 0;
                }
            }
        } else {
            for (id<MTLBuffer> b : {pool, remap}) {
                const auto* bytes = static_cast<const uint8_t*>(b.contents);
                untouched = untouched && std::all_of(bytes, bytes + b.length, [](uint8_t v) { return v == 0xA5u; });
            }
        }
        const bool window_ok =
            std::memcmp(live_.window_bf.contents, urp_arm_.window_bf.contents, live_.window_bf.length) == 0;
        const auto total = [](const uint32_t (&g)[3]) { return g[0] + g[1] + g[2]; };
        std::printf(
            "{\"accepts\":%d,\"overflow\":%u,\"n_unique\":%u,\"want_unique\":%u,\"bad_pages\":%u,\"want_bad\":%u,"
            "\"mismatched_rows\":%llu,\"invalid_rows\":%llu,\"window_ok\":%d,\"decoys_ok\":%d,\"untouched\":%llu,"
            "\"decode_grid\":%u,\"remap_grid\":%u,\"short_grid\":%u,\"packed_grid\":%u}\n",
            int(urp_->accepts(0u, group, group_of(main_))), st->overflow, st->n_unique, want.n_unique, st->bad_pages,
            want.bad_pages, (unsigned long long)mismatched_rows, (unsigned long long)invalid_rows, int(window_ok),
            int(decoys_ok), (unsigned long long)untouched, total(st->decode_tgs), total(st->remap_tgs),
            total(st->attn_short_tgs), total(st->attn_packed_tgs));
    }

    void run_race() {
        std::vector<double> live_ms, urp_ms;
        urp::O56UrpOutputs out{};
        const auto live_once = [&] { return cold([&](id<MTL4ComputeCommandEncoder> enc) { encode_live(enc); }); };
        const auto urp_once = [&] {
            return cold([&](id<MTL4ComputeCommandEncoder> enc) {
                encode_window(enc);
                urp_->invalidate_bitmaps();
                encode_urp(enc, 0u, main_, &out);
            });
        };
        const uint32_t reps = opt_.get("reps");
        constexpr uint32_t kWarmup = 2u;
        for (uint32_t r = 0u; r < reps + kWarmup; ++r) {
            // Alternate which arm goes first so drift cancels.
            double a = 0.0, b = 0.0;
            if (r % 2u == 0u) { a = live_once(); b = urp_once(); } else { b = urp_once(); a = live_once(); }
            if (r >= kWarmup) { live_ms.push_back(a); urp_ms.push_back(b); }
        }
        const auto st = urp_->read_status(0u, 0u);
        const auto list = [](const std::vector<double>& v) {
            std::string s;
            for (double x : v) s += (s.empty() ? "" : ",") + std::to_string(x);
            return s;
        };
        std::printf("{\"overflow\":%u,\"n_unique\":%u,\"want_unique\":%u,\"live_ms\":[%s],\"urp_ms\":[%s]}\n",
                    st->overflow, st->n_unique, expected(main_).n_unique, list(live_ms).c_str(), list(urp_ms).c_str());
    }

private:
    struct Arm { id<MTLBuffer> window = nil, window_bf = nil, gather_args = nil, unpack_args = nil; };

    id<MTLBuffer> buffer(uint64_t bytes) {
        id<MTLBuffer> b = [dev_ newBufferWithLength:bytes
                                            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (b == nil) die("allocation failed");
        [residency_ addAllocation:b];
        return b;
    }

    int32_t& entry(uint32_t kv, uint32_t page) {
        return static_cast<int32_t*>(page_table_.contents)[(uint64_t(kv) * kMaxBatch + kSlot) * kMaxPagesPerSeq + page];
    }

    // Ascending top-K sets in which each query brings `fresh` new rows. Every third set ends with an empty (-1) entry
    // and every third with a row that only the last query may see. Rows of queries before q_off belong to nobody here.
    Sequence make_sequence(uint32_t idx_src, uint32_t M, uint32_t q_off, uint32_t rows, uint32_t seed) {
        Sequence s{};
        s.idx_src = idx_src;
        s.kv_src = urp::kv_src_idx_for_idx_src(idx_src);
        s.ratio = s.kv_src < kNumRatio2SrcLayers ? 2u : 1u;
        s.M = M;
        s.q_off = q_off;
        s.start_pos = rows * s.ratio;
        s.num_pooled = (s.start_pos + M) / s.ratio;
        if (!csa2::p6_can_use_compact_topk(s.ratio, s.num_pooled, s.start_pos, M, kIdxTopK)) die("not a compact case");
        s.topk = buffer(uint64_t(q_off + M) * kIdxTopK * 4u);
        auto* topk = static_cast<uint32_t*>(s.topk.contents);
        const uint32_t fresh = opt_.get("fresh");
        const uint32_t stride = rows / (kIdxTopK + (M - 1u) * fresh);
        if (stride == 0u) die("too few pooled rows");
        for (uint32_t q = 0u; q < q_off + M; ++q) {
            uint32_t* row = topk + uint64_t(q) * kIdxTopK;
            for (uint32_t k = 0u; k < kIdxTopK; ++k) {
                const uint32_t hot = q < q_off ? k : (q - q_off) * fresh + k;
                row[k] = hot * stride + mix(hot ^ seed ^ (q < q_off ? 0x5EED0000u : 0u)) % stride;
            }
            if (q % 3u == 0u) row[kIdxTopK - 1u] = 0xFFFFFFFFu;
            if (q % 3u == 1u) row[kIdxTopK - 1u] = s.num_pooled - 1u;
        }
        return s;
    }

    Expected expected(const Sequence& s) {
        std::set<uint32_t> bad;
        std::vector<bool> seen(s.num_pooled);
        Expected e{};
        for (uint32_t q = 0u; q < s.M; ++q) {
            for (uint32_t k = 0u; k < kIdxTopK; ++k) {
                const uint32_t r = s.selected(q, k);
                if (r >= s.visible(q)) continue;
                if (entry(s.kv_src, r / kPageRows) < 0) { bad.insert(r / kPageRows); continue; }
                e.n_unique += !seen[r];
                seen[r] = true;
            }
        }
        e.bad_pages = uint32_t(bad.size());
        return e;
    }

    id<MTLBuffer> urp_buffer(NSString* label) {
        for (id<MTLBuffer> b : urp_->owned_residency_buffers()) if ([b.label isEqualToString:label]) return b;
        die("URP buffer not found");
    }

    void barrier(id<MTL4ComputeCommandEncoder> enc) {
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
    }

    // Gather + unpack as the exec loop encodes them. pooled_rows == 0 is the window-only form used with URP.
    void encode_gather_unpack(id<MTL4ComputeCommandEncoder> enc, const Arm& arm, uint32_t pooled_rows) {
        V41PrefillGatherTopkCompactArgsHost g{};
        g.win_ring_ptr = win_ring_.gpuAddress;
        g.win_new_ptr = win_new_.gpuAddress;
        std::copy_n(slabs_, 16, g.kv_slabs);
        g.page_table_ptr = page_table_.gpuAddress;
        g.topk_in_ptr = main_.topk.gpuAddress;
        g.out_win_ptr = arm.window.gpuAddress;
        g.out_pool_ptr = live_pool_.gpuAddress;
        g.out_topk_ptr = live_topk_.gpuAddress;
        g.slot_id = kSlot;
        g.start_pos = main_.start_pos;
        g.prior_rows = prior_;
        g.seq_offset = main_.q_off;
        g.seq_len = main_.M;
        g.kv_src_idx = main_.kv_src;
        g.num_pooled = main_.num_pooled;
        g.ratio = main_.ratio;
        g.slab_shift = kSlabShift;
        g.slab_mask = kPagesPerSlab - 1u;
        g.n_pages_cap = page_ids_;
        std::memcpy(arm.gather_args.contents, &g, sizeof(g));
        [table_ setAddress:arm.gather_args.gpuAddress atIndex:0];
        [enc setArgumentTable:table_];
        [enc setComputePipelineState:gather_];
        [enc dispatchThreadgroups:MTLSizeMake(win_rows_ + pooled_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier(enc);

        P6Csa2Params p{};
        p.window = int32_t(kWinSize);
        p.ratio = int32_t(main_.ratio);
        p.num_pooled = int32_t(main_.M * kIdxTopK);
        p.num_window = int32_t(win_rows_);
        p.seq_len = int32_t(main_.M);
        p.topk_k = int32_t(kIdxTopK);
        p.num_heads = int32_t(kNumHeads);
        p.flags = kP6FlagCompactTopk;
        const P6UnpackParams u{win_rows_, pooled_rows, 0u, 0u};
        std::memcpy(arm.unpack_args.contents, &u, sizeof(u));
        csa2::Csa2GpuAddresses addrs{};
        addrs.window_packed = arm.window.gpuAddress;
        addrs.pooled_packed = live_pool_.gpuAddress;
        addrs.scratch_local_bf = arm.window_bf.gpuAddress;
        addrs.scratch_pooled_bf = live_pool_bf_.gpuAddress;
        addrs.unpack_params_gpu = arm.unpack_args.gpuAddress;
        if (!p6_.encode_unpack_only_mtl4(enc, table_, p, addrs, pooled_rows == 0u)) die("unpack was not encoded");
        barrier(enc);
    }
    void encode_live(id<MTL4ComputeCommandEncoder> enc) { encode_gather_unpack(enc, live_, main_.M * kIdxTopK); }
    void encode_window(id<MTL4ComputeCommandEncoder> enc) { encode_gather_unpack(enc, urp_arm_, 0u); }

    urp::O56UrpGroup group_of(const Sequence& s) const {
        urp::O56UrpGroup g{};
        g.topk_gpu_addr = s.topk.gpuAddress;
        g.page_table_gpu_addr = page_table_.gpuAddress;
        g.kv_slab_gpu_addrs = slabs_;
        g.num_kv_slabs = 16u;
        g.q_off = s.q_off;
        g.M = s.M;
        g.num_pooled = s.num_pooled;
        g.ratio = s.ratio;
        g.start_pos = s.start_pos;
        g.idx_src_idx = s.idx_src;
        g.slot_id = kSlot;
        g.slab_shift = kSlabShift;
        g.slab_mask = kPagesPerSlab - 1u;
        g.n_kv_pages_cap = page_ids_;
        std::copy_n(kShortGrid, 3, g.attn_short_tgs);
        std::copy_n(kPackedGrid, 3, g.attn_packed_tgs);
        return g;
    }

    void encode_urp(id<MTL4ComputeCommandEncoder> enc, uint32_t group, const Sequence& s, urp::O56UrpOutputs* out) {
        std::string error;
        if (!urp_->encode_urp_mtl4(enc, 0u, group, group_of(s), out, &error)) die(error);
    }

    template <typename Encode>
    double submit(const Encode& encode) {
        __block double ms = 0.0;
        __block bool ok = false;
        @autoreleasepool {
            [allocator_ reset];
            id<MTL4CommandBuffer> cb = [dev_ newCommandBuffer];
            [cb beginCommandBufferWithAllocator:allocator_];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode(enc);
            [enc endEncoding];
            [cb endCommandBuffer];
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            MTL4CommitOptions* options = [MTL4CommitOptions new];
            [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                ok = feedback.error == nil;
                ms = (feedback.GPUEndTime - feedback.GPUStartTime) * 1000.0;
                dispatch_semaphore_signal(done);
            }];
            id<MTL4CommandBuffer> buffers[1] = {cb};
            [queue_ commit:buffers count:1 options:options];
            if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC)) != 0) die("GPU timeout");
        }
        if (!ok) die("command buffer failed");
        return ms;
    }

    // Overwrites a buffer larger than the SLC first, in its own command buffer, so both arms start cold.
    template <typename Encode>
    double cold(const Encode& encode) {
        evict_value_ ^= 0xFFu;
        submit([&](id<MTL4ComputeCommandEncoder> enc) {
            [enc fillBuffer:evict_ range:NSMakeRange(0, evict_.length) value:evict_value_];
        });
        return submit(encode);
    }

    std::string native_root_;
    Options opt_;
    id<MTLDevice> dev_ = nil;
    id<MTLComputePipelineState> gather_ = nil;
    id<MTL4CommandQueue> queue_ = nil;
    id<MTL4CommandAllocator> allocator_ = nil;
    id<MTL4ArgumentTable> table_ = nil;
    id<MTLResidencySet> residency_ = nil;
    csa2::Csa2W0P2v3Dispatcher p6_;
    std::unique_ptr<urp::O56UrpDispatcher> urp_;

    Sequence main_;
    std::vector<Sequence> decoys_;
    uint64_t slabs_[16] = {};
    uint32_t num_pages_ = 0, page_ids_ = 0, prior_ = 0, win_rows_ = 0;
    uint8_t evict_value_ = 0x11u;
    id<MTLBuffer> page_table_ = nil, win_ring_ = nil, win_new_ = nil;
    id<MTLBuffer> live_pool_ = nil, live_topk_ = nil, live_pool_bf_ = nil, evict_ = nil;
    Arm live_, urp_arm_;
};

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 3) die("usage: harness <native_root> <p1.metallib> name=value ...");
        Options opt;
        for (int i = 3; i < argc; ++i) {
            const std::string arg(argv[i]);
            const size_t eq = arg.find('=');
            if (eq == std::string::npos) die("bad option " + arg);
            opt.values[arg.substr(0, eq)] = uint32_t(std::stoul(arg.substr(eq + 1)));
        }
        Harness harness(argv[1], argv[2], opt);
        harness.prepare();
        if (opt.get("reps") == 0u) harness.run_parity(); else harness.run_race();
    }
    return 0;
}
"""

HOST_CHECK = r"""
#include "csa2/o56_urp_dispatch.h"

#include <cstdio>
#include <cstdlib>

using namespace omlx::v41::urp;

static_assert(sizeof(O56UrpArgs) == 256u && alignof(O56UrpArgs) == 16u);
static_assert(sizeof(O56UrpStatus) == 80u && alignof(O56UrpStatus) == 16u);
static_assert(sizeof(KsdhLayerKey) == 32u);

struct BaseRequest { int unused = 0; };
struct Mode1Request { bool ced_exact_invariance = false; };

#define CHECK(cond) do { if (!(cond)) { std::printf("FAILED line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    const KsdhLayerKey key{3u, 4u, 5u, 300000u, 0u, 600000u, 128u, 1u};
    CHECK(key == key);
    uint32_t KsdhLayerKey::* const fields[] = {
        &KsdhLayerKey::kv_src_idx, &KsdhLayerKey::idx_src_idx, &KsdhLayerKey::slot_id, &KsdhLayerKey::num_pooled,
        &KsdhLayerKey::pool_row_offset, &KsdhLayerKey::start_pos, &KsdhLayerKey::len, &KsdhLayerKey::compact_flag};
    for (auto field : fields) {
        KsdhLayerKey other = key;
        other.*field ^= 1u;
        CHECK(!(other == key));
    }

    const uint32_t expected_idx_src[] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3,
                                         3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7};
    for (uint32_t layer = 2u; layer < kNumLayers; ++layer) {
        const uint32_t idx_src = idx_src_idx_for_layer(layer);
        CHECK(idx_src == expected_idx_src[layer - 2u]);
        CHECK(kv_src_idx_for_idx_src(idx_src) == (idx_src < 3u ? idx_src : 3u));
    }
    CHECK(idx_src_idx_for_layer(0u) == 0u && idx_src_idx_for_layer(1u) == 0u);

    CHECK(worst_case_union_rows(512u, 1u << 20) == kO56CapRows);
    CHECK(worst_case_union_rows(8192u, 1000u) == 1000u);
    CHECK(worst_case_union_rows(513u, 1u << 20) > kO56CapRows);

    unsetenv("OMLX_V41_P5_URP_ENABLE");
    unsetenv("OMLX_V41_KSDH_FALLBACK_ENABLE");
    CHECK(!urp_enabled());
    CHECK(ksdh_active(false));
    CHECK(!ksdh_active(true));
    setenv("OMLX_V41_KSDH_FALLBACK_ENABLE", "1", 1);
    CHECK(!ksdh_active(true));
    setenv("OMLX_V41_KSDH_FALLBACK_ENABLE", "0", 1);
    CHECK(!ksdh_active(false));
    setenv("OMLX_V41_P5_URP_ENABLE", "garbage", 1);
    CHECK(!urp_enabled());
    setenv("OMLX_V41_P5_URP_ENABLE", "1", 1);
    CHECK(urp_enabled());

    CHECK(!mode1_requested(BaseRequest{}));
    CHECK(!mode1_requested(Mode1Request{}));
    CHECK(mode1_requested(Mode1Request{true}));
    std::puts("O56_HOST_OK");
    return 0;
}
"""

SOURCES = ("csa2/csa2_w0p2v3_dispatch.mm", "csa2/o56_urp_dispatch.mm")
CAP_ROWS = 262144


def build_harness(out_dir: Path) -> tuple[Path, Path]:
    """Compiles the harness and the live gather metallib. Does not touch the GPU."""
    xcrun = shutil.which("xcrun")
    clang = shutil.which("clang++")
    assert xcrun is not None and clang is not None, "the Xcode toolchain (xcrun, clang++) is required"
    source = out_dir / "o56_w05_harness.mm"
    binary = out_dir / "o56_w05_harness"
    metallib = out_dir / "p1_barriers_common.metallib"
    source.write_text(HARNESS_MM, encoding="utf-8")
    sdk = subprocess.run([xcrun, "--sdk", "macosx", "--show-sdk-path"], capture_output=True, text=True, check=True)

    metal_cmd = [
        *(xcrun, "--sdk", "macosx", "metal", "-std=metal4.1", "-fmetal-math-mode=safe", "-mmacosx-version-min=27.0"),
        *("-Wall", "-Wextra", "-Werror"),
        *("-I", str(NATIVE_ROOT / "include"), str(NATIVE_ROOT / "shaders" / "p1_barriers_common.metal")),
        *("-o", str(metallib)),
    ]
    host_cmd = [
        *(clang, "-std=c++20", "-O2", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-mmacosx-version-min=27.0"),
        *("-isysroot", sdk.stdout.strip(), f"-I{NATIVE_ROOT}", f"-I{NATIVE_ROOT / 'include'}"),
        *(str(source), *(str(NATIVE_ROOT / rel) for rel in SOURCES)),
        *("-framework", "Foundation", "-framework", "Metal", "-o", str(binary)),
    ]
    for cmd in (metal_cmd, host_cmd):
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr
    return binary, metallib


def test_host_header_key_mapping_and_gates(tmp_path: Path) -> None:
    """Runs the shipped host header: key equality per field, layer mapping, and the URP / KSD-H / MODE1 gates."""
    clang = shutil.which("clang++")
    assert clang is not None, "clang++ is required"
    source = tmp_path / "o56_host_check.cpp"
    binary = tmp_path / "o56_host_check"
    source.write_text(HOST_CHECK, encoding="utf-8")
    cmd = [clang, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{NATIVE_ROOT}", str(source), "-o", str(binary)]
    build = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout
    assert "O56_HOST_OK" in run.stdout


@pytest.fixture(scope="module")
def harness(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return build_harness(tmp_path_factory.mktemp("o56_w05"))


def _run(harness: tuple[Path, Path], **options: int) -> dict[str, Any]:
    binary, metallib = harness
    values = {
        "idx_src": 3,
        "m": 16,
        "q_off": 0,
        "rows": 300000,
        "fresh": 32,
        "unmapped": 0,
        "cap_rows": CAP_ROWS,
        "decoys": 1,
        "reps": 0,
    }
    assert options.keys() <= values.keys()
    values.update(options)
    args = [f"{name}={value}" for name, value in values.items()]
    cmd = [str(binary), str(NATIVE_ROOT), str(metallib), *args]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr
    parsed: dict[str, Any] = json.loads(result.stdout)
    return parsed


def _assert_parity(out: dict[str, Any]) -> None:
    # Parity relies on o56_urp_clear_bitmap zeroing the full kO56MaxPages bitmap half before decoys & main
    urp_src = (NATIVE_ROOT / "shaders" / "o56_urp_union_rank_pool.metal").read_text(encoding="utf-8")
    assert "kernel void o56_urp_clear_bitmap(" in urp_src
    assert out["accepts"] == 1
    assert out["overflow"] == 0
    assert out["mismatched_rows"] == 0
    assert out["invalid_rows"] > 0
    assert out["n_unique"] == out["want_unique"] > 0
    assert out["bad_pages"] == out["want_bad"]
    assert out["window_ok"] == 1
    assert out["decoys_ok"] == 1
    assert out["short_grid"] == 8
    assert out["packed_grid"] == 0


@pytest.mark.parametrize(
    ("idx_src", "m", "q_off"),
    [(0, 16, 0), (2, 3, 5), (3, 128, 0), (4, 16, 9), (5, 33, 1), (6, 16, 31), (7, 128, 17), (3, 512, 0)],
    ids=["L2", "L14_qoff", "L20", "L24_qoff", "L28_qoff", "L32_qoff", "L36_qoff", "L20_M512"],
)
def test_bit_parity_with_live_gather_and_unpack(
    harness: tuple[Path, Path], idx_src: int, m: int, q_off: int
) -> None:
    out = _run(harness, idx_src=idx_src, m=m, q_off=q_off)
    _assert_parity(out)
    assert out["bad_pages"] == 0


def test_unmapped_pages_match_the_live_gather(harness: tuple[Path, Path]) -> None:
    out = _run(harness, idx_src=5, m=32, q_off=3, unmapped=40)
    _assert_parity(out)
    assert out["bad_pages"] > 0


def test_overflow_skips_remap_and_decode(harness: tuple[Path, Path]) -> None:
    out = _run(harness, idx_src=4, m=16, q_off=2, cap_rows=600, decoys=0)
    assert out["accepts"] == 0
    assert out["overflow"] == 1
    assert out["n_unique"] == out["want_unique"] > 600
    assert out["decode_grid"] == 0
    assert out["remap_grid"] == 0
    assert out["untouched"] == 1
    assert out["short_grid"] == 0
    assert out["packed_grid"] == 11


@pytest.mark.parametrize("fresh", [8, 64, 256])
@pytest.mark.parametrize("m", [128, 256, 512])
def test_cold_slc_race(harness: tuple[Path, Path], m: int, fresh: int) -> None:
    """Reports the race at 1M pooled rows. The numbers decide OMLX_V41_P5_URP_ENABLE; no winner is asserted."""
    out = _run(harness, idx_src=4, m=m, q_off=7, rows=1 << 20, fresh=fresh, decoys=0, reps=12)
    assert out["overflow"] == 0
    assert out["n_unique"] == out["want_unique"]
    assert len(out["live_ms"]) == len(out["urp_ms"]) == 12
    assert min(out["live_ms"] + out["urp_ms"]) > 0.0
    live = statistics.median(out["live_ms"])
    urp = statistics.median(out["urp_ms"])
    ratio = statistics.median(a / b for a, b in zip(out["live_ms"], out["urp_ms"]))
    record = {"M": m, "fresh": fresh, "n_unique": out["n_unique"], "live_ms": live, "urp_ms": urp, "speedup": ratio}
    print(f"W0-5 {json.dumps(record)}")
