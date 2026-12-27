// SPDX-License-Identifier: MIT
// nanobind==3.1.0 Python bindings for UP5-P4 C++20 Adaptive Controller.
// Built as standalone `_up5_adaptive_controller` by spec/build_spec_host.py so
// o3b_spec_host.cpp stays untouched (zero cross-branch merge conflict!).

#include "up5_adaptive_controller.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <chrono>
#include <algorithm>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;
using namespace v41::up5;

NB_MODULE(_up5_adaptive_controller, m) {
    m.doc() = "UP5-P4 C++20 Fast K-Coupled Hull Controller, p=9 RLS, Calibeating, and E2 K=0 Wake";

    m.attr("kUp5ConfLogitsMaxK")      = kUp5ConfLogitsMaxK;
    m.attr("kUp5VerifyCaptureCapM")   = kUp5VerifyCaptureCapM;
    m.attr("kUp5ConfLogitsSlotBytes") = kUp5ConfLogitsSlotBytes;
    m.attr("kUp5RlsDim")              = kUp5RlsDim;
    m.attr("kUp5LutCells")            = kUp5LutCells;
    m.attr("kUp5RlsStateBytes")       = kUp5RlsStateBytes;
    m.attr("kUp5DefaultAdaServeSloMs")= kUp5DefaultAdaServeSloMs;
    m.attr("kUp5K0StealthCap1Pct")    = kUp5K0StealthCap1Pct;

    m.def("entropy_h_inf", &up5_entropy_h_inf, "lse"_a, "max_val"_a);
    m.def("entropy_h1_from_su", &up5_entropy_h1_from_su, "sum_exp"_a, "sum_u"_a);
    m.def("base_rt2_verify_ms", &base_rt2_verify_ms,
          "batch_size"_a, "m_total"_a, "mean_ctx"_a = 128.0f, "max_ctx"_a = 128.0f,
          "max_ctx_weight"_a = 0.5f, "is_stochastic"_a = false, "has_tree"_a = false,
          "verify_ema_scale"_a = 1.0f);
    m.def("draft_dfly2_native_ms", &draft_dfly2_native_ms,
          "b_draft"_a, "k1_cap"_a, "block_size"_a = 16u);

    m.def("plan_fast_k_coupled",
          [](const std::vector<std::vector<nb::tuple>>& py_menus,
             float mean_ctx,
             float max_ctx,
             bool is_stochastic,
             float slo_ms,
             uint32_t m_hard_cap,
             uint32_t block_size,
             float max_ctx_weight,
             float e_uniq) -> nb::dict {
              const uint32_t B = static_cast<uint32_t>(std::min<size_t>(py_menus.size(), kUp5MaxBatch));
              SlotMenu menus[kUp5MaxBatch]{};
              for (uint32_t i = 0u; i < B; ++i) {
                  const uint32_t n = static_cast<uint32_t>(std::min<size_t>(py_menus[i].size(), kMaxActionsPerSlot));
                  menus[i].count = n;
                  for (uint32_t a = 0u; a < n; ++a) {
                      const nb::tuple& t = py_menus[i][a];
                      menus[i].actions[a] = SlotAction{
                          nb::cast<uint16_t>(t[0]),
                          nb::cast<uint16_t>(t[1]),
                          nb::cast<uint16_t>(t[2]),
                          nb::cast<uint16_t>(t[3]),
                          nb::cast<float>(t[4]),
                      };
                  }
              }
              const auto p = plan_fast_k_coupled(
                  menus, B, mean_ctx, max_ctx, is_stochastic,
                  slo_ms, m_hard_cap, block_size, max_ctx_weight, nullptr, e_uniq);
              std::vector<uint16_t> chosen(p.chosen_idx, p.chosen_idx + B);
              nb::dict d;
              d["batch_size"] = p.batch_size;
              d["m_total"]    = p.m_total;
              d["b_draft"]    = p.b_draft;
              d["k1_actual"]  = p.k1_actual;
              d["ops_count"]  = p.ops_count;
              d["has_tree"]   = p.has_tree;
              d["slo_ok"]     = p.slo_ok;
              d["exp_tau"]    = p.exp_tau;
              d["verify_ms"]  = p.verify_ms;
              d["draft_ms"]   = p.draft_ms;
              d["total_ms"]   = p.total_ms;
              d["tps"]        = p.tps;
              d["chosen_idx"] = chosen;
              return d;
          },
          "menus"_a, "mean_ctx"_a = 128.0f, "max_ctx"_a = 128.0f,
          "is_stochastic"_a = false, "slo_ms"_a = kUp5DefaultAdaServeSloMs,
          "m_hard_cap"_a = kUp5VerifyCaptureCapM, "block_size"_a = kUp5MaxBlockSize,
          "max_ctx_weight"_a = 0.5f, "e_uniq"_a = 0.0f);

    // Pure C++20 timing harness (zero Python loop overhead) for < 25 us p99 SLA verification!
    m.def("bench_fast_k_coupled_us",
          [](const std::vector<std::vector<nb::tuple>>& py_menus,
             uint32_t iters,
             float mean_ctx,
             float max_ctx,
             bool is_stochastic,
             float slo_ms) -> nb::dict {
              const uint32_t B = static_cast<uint32_t>(std::min<size_t>(py_menus.size(), kUp5MaxBatch));
              SlotMenu menus[kUp5MaxBatch]{};
              for (uint32_t i = 0u; i < B; ++i) {
                  const uint32_t n = static_cast<uint32_t>(std::min<size_t>(py_menus[i].size(), kMaxActionsPerSlot));
                  menus[i].count = n;
                  for (uint32_t a = 0u; a < n; ++a) {
                      const nb::tuple& t = py_menus[i][a];
                      menus[i].actions[a] = SlotAction{
                          nb::cast<uint16_t>(t[0]),
                          nb::cast<uint16_t>(t[1]),
                          nb::cast<uint16_t>(t[2]),
                          nb::cast<uint16_t>(t[3]),
                          nb::cast<float>(t[4]),
                      };
                  }
              }
              // Warmup
              volatile double sink = 0.0;
              for (uint32_t w = 0u; w < 100u; ++w) {
                  auto p = plan_fast_k_coupled(menus, B, mean_ctx, max_ctx, is_stochastic, slo_ms);
                  sink += p.tps;
              }
              std::vector<double> us(iters, 0.0);
              uint32_t ops = 0u;
              for (uint32_t it = 0u; it < iters; ++it) {
                  const auto t0 = std::chrono::steady_clock::now();
                  auto p = plan_fast_k_coupled(menus, B, mean_ctx, max_ctx, is_stochastic, slo_ms);
                  const auto t1 = std::chrono::steady_clock::now();
                  sink += p.tps;
                  ops = p.ops_count;
                  us[it] = std::chrono::duration<double, std::micro>(t1 - t0).count();
              }
              std::sort(us.begin(), us.end());
              const size_t p50_i = us.size() / 2u;
              const size_t p99_i = std::min(us.size() - 1u, (us.size() * 99u) / 100u);
              nb::dict d;
              d["p50_us"] = us[p50_i];
              d["p99_us"] = us[p99_i];
              d["max_us"] = us.back();
              d["ops_count"] = ops;
              d["sink"] = double(sink);
              return d;
          },
          "menus"_a, "iters"_a = 1000u, "mean_ctx"_a = 4096.0f, "max_ctx"_a = 32768.0f,
          "is_stochastic"_a = false, "slo_ms"_a = kUp5DefaultAdaServeSloMs);

    nb::class_<RlsLatencyModel9>(m, "RlsLatencyModel9")
        .def(nb::init<double, double>(), "lambda_"_a = 0.995, "ridge"_a = 1e-3)
        .def("reset", &RlsLatencyModel9::reset, "lambda_"_a = 0.995, "ridge"_a = 1e-3)
        .def("predict_raw", &RlsLatencyModel9::predict_raw,
             "batch_size"_a, "m_total"_a, "mean_ctx"_a, "max_ctx"_a, "e_uniq"_a = 0.0f)
        .def("predict_ms", &RlsLatencyModel9::predict_ms,
             "batch_size"_a, "m_total"_a, "mean_ctx"_a, "max_ctx"_a, "e_uniq"_a = 0.0f,
             "is_stochastic"_a = false, "has_tree"_a = false, "max_ctx_weight"_a = 0.5f)
        .def("update", &RlsLatencyModel9::update,
             "batch_size"_a, "m_total"_a, "mean_ctx"_a, "max_ctx"_a, "e_uniq"_a, "observed_ms"_a)
        .def_prop_ro("update_count", &RlsLatencyModel9::update_count)
        .def_prop_ro("verify_ema_scale", &RlsLatencyModel9::verify_ema_scale);

    nb::class_<UncensoredHierPlattCalibeater>(m, "UncensoredHierPlattCalibeater")
        .def(nb::init<>())
        .def("reset", &UncensoredHierPlattCalibeater::reset)
        .def("predict",
             [](const UncensoredHierPlattCalibeater& self, uint32_t seg, float z, bool st) {
                 auto r = self.predict(seg, z, st);
                 nb::dict d;
                 d["prob"] = r.prob;
                 d["bss"] = r.bss;
                 d["bss_fallback_active"] = r.bss_fallback_active;
                 return d;
             },
             "domain_seg"_a, "conf_logit"_a, "is_stochastic"_a)
        .def("observe", &UncensoredHierPlattCalibeater::observe,
             "domain_seg"_a, "conf_logit"_a, "accepted"_a, "is_stochastic"_a,
             "is_mode_a"_a = false, "is_grammar_forced"_a = false)
        .def("observe_prefix",
             [](UncensoredHierPlattCalibeater& self,
                uint32_t seg, const std::vector<float>& logits,
                uint32_t k_used, uint32_t acc_draft, bool st,
                bool is_mode_a, bool is_grammar_forced) {
                 return self.observe_prefix(
                     seg, logits.data(), static_cast<uint32_t>(logits.size()),
                     k_used, acc_draft, st, is_mode_a, is_grammar_forced);
             },
             "domain_seg"_a, "conf_logits"_a, "k_used"_a, "acc_draft"_a, "is_stochastic"_a,
             "is_mode_a"_a = false, "is_grammar_forced"_a = false)
        .def("bss", &UncensoredHierPlattCalibeater::bss, "domain_seg"_a, "is_stochastic"_a)
        .def_prop_ro("skipped_mode_a", &UncensoredHierPlattCalibeater::skipped_mode_a)
        .def_prop_ro("skipped_grammar", &UncensoredHierPlattCalibeater::skipped_grammar)
        .def_prop_ro("skipped_censored", &UncensoredHierPlattCalibeater::skipped_censored);

    nb::class_<K0WakeController>(m, "K0WakeController")
        .def(nb::init<uint32_t>(), "n_cap_stealth"_a = 0u)
        .def("reset", &K0WakeController::reset, "n_cap_stealth"_a = 0u)
        .def("trip", &K0WakeController::trip, "init_h1"_a = 0.0f)
        .def("step",
             [](K0WakeController& self, float h1_cur, uint32_t sam_len,
                bool struct_hit, bool grammar_entry, bool new_req) {
                 K0WakeInputs in{h1_cur, sam_len, struct_hit, grammar_entry, new_req};
                 auto dec = self.step(in);
                 nb::dict d;
                 d["wake"] = dec.wake;
                 d["r_probe"] = dec.r_probe;
                 d["reset_backoff"] = dec.reset_backoff;
                 d["reason"] = static_cast<uint8_t>(dec.reason);
                 return d;
             },
             "h1_cur"_a, "sam_sa_match_len"_a = 0u,
             "struct_tag_hit"_a = false, "grammar_forced_entry"_a = false, "new_request"_a = false)
        .def("observe_probe_outcome",
             [](K0WakeController& self, uint8_t reason_code, uint32_t acc_draft, bool confirm_hit_ok) {
                 self.observe_probe_outcome(static_cast<K0WakeReason>(reason_code), acc_draft, confirm_hit_ok);
             },
             "reason"_a, "acc_draft"_a, "confirm_hit_ok"_a = true)
        .def_prop_ro("tripped", &K0WakeController::tripped)
        .def_prop_ro("probe_interval", &K0WakeController::probe_interval)
        .def_prop_ro("delta_cooldown", &K0WakeController::delta_cooldown)
        .def_prop_ro("fail_streak", &K0WakeController::fail_streak)
        .def_prop_ro("delta_fail_streak", &K0WakeController::delta_fail_streak);
}
