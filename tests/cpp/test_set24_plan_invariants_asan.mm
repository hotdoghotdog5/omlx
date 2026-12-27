// SPDX-License-Identifier: MIT
// T1-3 Pass 4 (S-0192): Pure-CPU Objective-C++ ASan/UBSan Invariant Suite for
// v41::compute_set24_graph_colored_plan()
//
// ZERO GPU/driver touch: directly exercises the real compiled Set 24 graph-coloring
// planner in runtime/step_dispatcher.mm under -fsanitize=address,undefined.
//
// Covers all S-0192 bug classes:
//   1. Cross-layer persistence (S-0192#2, #4): idx_topk, engram_rows_bf[0..1],
//      engram_row_ids[0..1] ALL persistent == true && phase_mask == all_phases
//      across cap_m in {512, 4096, 8192} x wqb_after_p5 in {false, true}.
//   2. Contiguous live-range & overlap_wqb_with_p5 (S-0192#3): qr_aq has NO gaps
//      from phase 9..19 (!wqb_after_p5) or 9..20 (wqb_after_p5), p4_splitk_pre_g /
//      p4_splitk cover phases 18..19 when !wqb_after_p5, AND zero byte-range overlap
//      for any pair of slices sharing a phase bit!
//   3. Sizing parity (S-0192#5): dspark_base_logits >= align_up(v_max_b * kDraftMaxNeural, 64)
//      * kVocabSize * sizeof(float) and dspark_main_kv >= kDsparkNumLayers * v_cap_m * kHeadDim * sizeof(uint16_t).
//   4. Prime 64 KiB skew residue (S-0192#6): across cap_m in {512, 4096, 8192} x
//      include_flowprefill_ckpt in {false, true}, (q_buf & 0xFFFF)==0x0D300,
//      (attn_grouped & 0xFFFF)==0x0C700, (wo_a_out & 0xFFFF)==0x09D00.

#include "step_dispatcher.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr uint64_t phase_bit(uint32_t p) noexcept {
    return 1ULL << p;
}

constexpr uint64_t phase_range(uint32_t lo, uint32_t hi) noexcept {
    uint64_t m = 0ULL;
    for (uint32_t p = lo; p <= hi; ++p) {
        m |= phase_bit(p);
    }
    return m;
}

constexpr uint64_t align_up_64(uint64_t v) noexcept {
    return (v + 63ULL) & ~63ULL;
}

uint32_t g_checks_passed = 0u;
uint32_t g_checks_failed = 0u;

void report_check(bool cond, const char* label, const std::string& detail = "") {
    if (cond) {
        g_checks_passed++;
    } else {
        g_checks_failed++;
        if (detail.empty()) {
            std::printf("[FAIL] %s\n", label);
        } else {
            std::printf("[FAIL] %s: %s\n", label, detail.c_str());
        }
    }
}

void check_pair_non_overlap(const v41::Set24ScratchPlan& plan, const char* ctx) {
    uint32_t overlaps = 0u;
    std::string first_err;
    for (size_t i = 0; i < plan.slices.size(); ++i) {
        const auto& a = plan.slices[i];
        const uint64_t a_end = a.offset + a.bytes;
        for (size_t j = i + 1u; j < plan.slices.size(); ++j) {
            const auto& b = plan.slices[j];
            if ((a.phase_mask & b.phase_mask) == 0ULL) continue;
            const uint64_t b_end = b.offset + b.bytes;
            if (a.offset < b_end && b.offset < a_end) {
                overlaps++;
                if (first_err.empty()) {
                    char buf[256];
                    std::snprintf(
                        buf, sizeof(buf),
                        "%s [%llu..%llu) mask=0x%llx overlaps %s [%llu..%llu) mask=0x%llx (shared=0x%llx)",
                        a.name.c_str(), (unsigned long long)a.offset, (unsigned long long)a_end,
                        (unsigned long long)a.phase_mask,
                        b.name.c_str(), (unsigned long long)b.offset, (unsigned long long)b_end,
                        (unsigned long long)b.phase_mask,
                        (unsigned long long)(a.phase_mask & b.phase_mask));
                    first_err = buf;
                }
            }
        }
    }
    report_check(overlaps == 0u, ctx, first_err);
}

// 1. Cross-layer persistence invariant (S-0192#2, #4)
void test_cross_layer_persistence() {
    const uint64_t all_phases = phase_range(0u, 32u);
    const char* const must_persist[5] = {
        "idx_topk",
        "engram_rows_bf[0]",
        "engram_rows_bf[1]",
        "engram_row_ids[0]",
        "engram_row_ids[1]",
    };
    for (uint32_t cap_m : {512u, 4096u, 8192u}) {
        for (bool wqb_after_p5 : {false, true}) {
            const auto plan = v41::compute_set24_graph_colored_plan(
                cap_m, 256u, kMaxRefPagesUpfront, true, 0ULL, 0ULL, false,
                v41::kDefaultVerifyStageSlots, v41::kDefaultVerifyStageRowsM,
                wqb_after_p5, false);
            for (const char* name : must_persist) {
                const auto* sl = plan.find_slice(name);
                char label[160];
                std::snprintf(label, sizeof(label),
                              "S-0192#2/4 persist cap_m=%u wqb_after_p5=%d slice=%s",
                              cap_m, int(wqb_after_p5), name);
                if (!sl) {
                    report_check(false, label, "slice missing from plan");
                    continue;
                }
                char detail[160];
                std::snprintf(detail, sizeof(detail),
                              "persistent=%d phase_mask=0x%llx expected=0x%llx",
                              int(sl->persistent),
                              (unsigned long long)sl->phase_mask,
                              (unsigned long long)all_phases);
                report_check(sl->persistent && (sl->phase_mask == all_phases), label, detail);
            }
        }
    }
}

// 2. Contiguous live-range & overlap_wqb_with_p5 invariant (S-0192#3)
void test_contiguous_live_ranges_and_non_overlap() {
    for (uint32_t cap_m : {512u, 4096u, 8192u}) {
        for (bool wqb_after_p5 : {false, true}) {
            const auto plan = v41::compute_set24_graph_colored_plan(
                cap_m, 256u, kMaxRefPagesUpfront, true, 0ULL, 0ULL, false,
                v41::kDefaultVerifyStageSlots, v41::kDefaultVerifyStageRowsM,
                wqb_after_p5, false);

            char ctx[160];
            std::snprintf(ctx, sizeof(ctx), "S-0192#3 zero-overlap cap_m=%u wqb_after_p5=%d",
                          cap_m, int(wqb_after_p5));
            check_pair_non_overlap(plan, ctx);

            std::string ov_err;
            char ov_lbl[160];
            std::snprintf(ov_lbl, sizeof(ov_lbl), "S-0192#3 plan.verify_zero_overlap cap_m=%u wqb_after_p5=%d",
                          cap_m, int(wqb_after_p5));
            report_check(plan.verify_zero_overlap(&ov_err), ov_lbl, ov_err);

            const uint64_t req_qr_aq = wqb_after_p5 ? phase_range(9u, 20u) : phase_range(9u, 19u);
            const auto* qr_aq = plan.find_slice("qr_aq");
            char qr_lbl[160];
            std::snprintf(qr_lbl, sizeof(qr_lbl), "S-0192#3 qr_aq live-range cap_m=%u wqb_after_p5=%d",
                          cap_m, int(wqb_after_p5));
            if (!qr_aq) {
                report_check(false, qr_lbl, "qr_aq slice missing");
            } else {
                char det[160];
                std::snprintf(det, sizeof(det), "mask=0x%llx missing_bits=0x%llx",
                              (unsigned long long)qr_aq->phase_mask,
                              (unsigned long long)(req_qr_aq & ~qr_aq->phase_mask));
                report_check((qr_aq->phase_mask & req_qr_aq) == req_qr_aq, qr_lbl, det);
            }

            if (!wqb_after_p5) {
                const uint64_t req_18_19 = phase_range(18u, 19u);
                for (const char* nm : {"p4_splitk_pre_g", "p4_splitk"}) {
                    const auto* sl = plan.find_slice(nm);
                    char lbl[160];
                    std::snprintf(lbl, sizeof(lbl), "S-0192#3 %s phases 18..19 cap_m=%u", nm, cap_m);
                    if (!sl) {
                        report_check(false, lbl, "slice missing");
                    } else {
                        char det[160];
                        std::snprintf(det, sizeof(det), "mask=0x%llx missing_bits=0x%llx",
                                      (unsigned long long)sl->phase_mask,
                                      (unsigned long long)(req_18_19 & ~sl->phase_mask));
                        report_check((sl->phase_mask & req_18_19) == req_18_19, lbl, det);
                    }
                }
            }
        }
    }
}

// 3. Sizing parity invariant (S-0192#5)
void test_dspark_sizing_parity() {
    const uint64_t v_max_b = kP9DsparkMaxReadoutB;
    const uint64_t v_cap_m = kVerifyStageCapM;
    const uint64_t req_logits =
        align_up_64(v_max_b * uint64_t(kDraftMaxNeural)) * uint64_t(kVocabSize) * sizeof(float);
    const uint64_t req_main_kv =
        uint64_t(kDsparkNumLayers) * v_cap_m * uint64_t(kHeadDim) * sizeof(uint16_t);

    for (uint32_t cap_m : {512u, 4096u, 8192u}) {
        const auto plan = v41::compute_set24_graph_colored_plan(cap_m, 256u);
        const auto* lg = plan.find_slice("dspark_base_logits");
        char lbl1[160];
        std::snprintf(lbl1, sizeof(lbl1), "S-0192#5 dspark_base_logits cap_m=%u", cap_m);
        if (!lg) {
            report_check(false, lbl1, "slice missing");
        } else {
            char det[160];
            std::snprintf(det, sizeof(det), "got=%llu B expected>=%llu B",
                          (unsigned long long)lg->bytes, (unsigned long long)req_logits);
            report_check(lg->bytes >= req_logits, lbl1, det);
        }

        const auto* mkv = plan.find_slice("dspark_main_kv");
        char lbl2[160];
        std::snprintf(lbl2, sizeof(lbl2), "S-0192#5 dspark_main_kv cap_m=%u", cap_m);
        if (!mkv) {
            report_check(false, lbl2, "slice missing");
        } else {
            char det[160];
            std::snprintf(det, sizeof(det), "got=%llu B expected>=%llu B",
                          (unsigned long long)mkv->bytes, (unsigned long long)req_main_kv);
            report_check(mkv->bytes >= req_main_kv, lbl2, det);
        }
    }
}

// 4. Prime 64 KiB skew residue invariant (S-0192#6)
void test_prime_64k_skew_residues() {
    struct SkewExpect {
        const char* name;
        uint64_t residue;
    };
    static constexpr SkewExpect kExpects[3] = {
        {"q_buf",        0x0D300ULL},
        {"attn_grouped", 0x0C700ULL},
        {"wo_a_out",     0x09D00ULL},
    };
    for (uint32_t cap_m : {512u, 4096u, 8192u}) {
        for (bool inc_fp : {false, true}) {
            const auto plan = v41::compute_set24_graph_colored_plan(
                cap_m, 256u, kMaxRefPagesUpfront, true, 0ULL, 0ULL, false,
                v41::kDefaultVerifyStageSlots, v41::kDefaultVerifyStageRowsM,
                false, inc_fp);
            for (const auto& ex : kExpects) {
                const auto* sl = plan.find_slice(ex.name);
                char lbl[160];
                std::snprintf(lbl, sizeof(lbl),
                              "S-0192#6 skew cap_m=%u inc_fp=%d slice=%s",
                              cap_m, int(inc_fp), ex.name);
                if (!sl) {
                    report_check(false, lbl, "slice missing");
                } else {
                    const uint64_t got = sl->offset & 0xFFFFULL;
                    char det[160];
                    std::snprintf(det, sizeof(det), "offset=0x%llx residue=0x%05llx expected=0x%05llx",
                                  (unsigned long long)sl->offset,
                                  (unsigned long long)got,
                                  (unsigned long long)ex.residue);
                    report_check(got == ex.residue, lbl, det);
                }
            }
        }
    }
}

} // namespace

int main() {
    test_cross_layer_persistence();
    test_contiguous_live_ranges_and_non_overlap();
    test_dspark_sizing_parity();
    test_prime_64k_skew_residues();
    std::printf("SET24_PLAN_INVARIANTS_SUMMARY passed=%u failed=%u\n",
                g_checks_passed, g_checks_failed);
    return (g_checks_failed == 0u) ? 0 : 1;
}
