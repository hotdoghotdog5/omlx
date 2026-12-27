// SPDX-License-Identifier: MIT
// Campaign UP-1 Pillar 12 (UP1-P12) — Standalone RT2-D3 Pure-CPU Probe:
//   Chunked FMOPA za.h (FEAT_SME_F16F16, K_c={256,512,1024})
//   vs In-L1d SMOPA za.s (K_s={256,512,1024}, L0..L35 B2 + 10*mean(|x|) L1 MAD Omega)
//   vs BFMOPA za.s (NP-7 baseline)
//
// Features:
//   - SIGILL-guarded capability probes (smstart v0..v31 canary, movaz za.h, luti4 zt0)
//   - dlsym(RTLD_DEFAULT, "dispatch_apply_cluster") (NO leading underscore on macOS Mach-O!)
//   - Full 8,320 B B2 tile decode (all 128/128 blocks, hoisted smstart/smstop + LUTI4+fmul)
//   - Acquire-release cache-line-isolated producer-consumer slot sync (6T-8T QoS UI)
//   - Real non-zero a_stride_bytes / b_stride_bytes across allocated panels
//   - True 1-step FP16 SQNR (K_c=256/512/1024) + B2/C4 + outlier detection JSON output
//
// Compile (ONLY when .fifo_queue/running/ is empty AND lock.d is absent!):
//   clang++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
//     -Iomlx/native/deepseek_v41_metal41/include \
//     -Iomlx/native/deepseek_v41_metal41/runtime \
//     omlx/native/deepseek_v41_metal41/runtime/v41_sme2p1_moe_engine.cpp \
//     omlx/native/deepseek_v41_metal41/probes/probe_rt2_d3_fmopa_vs_smopa.cpp \
//     -o build/probe_rt2_d3_fmopa_vs_smopa

#include "../runtime/v41_sme2p1_moe_engine.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
    int reps = 10;
    int pc_jobs = 16;
    uint32_t kc = 512u;
    uint32_t ks = 1024u;
    uint32_t threads_per_cluster = 4u;
    bool use_luti4 = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--reps=", 7) == 0) {
            reps = static_cast<int>(std::strtol(argv[i] + 7, nullptr, 10));
        } else if (std::strncmp(argv[i], "--pc-jobs=", 10) == 0) {
            pc_jobs = static_cast<int>(std::strtol(argv[i] + 10, nullptr, 10));
        } else if (std::strncmp(argv[i], "--kc=", 5) == 0) {
            const uint32_t v = static_cast<uint32_t>(std::strtoul(argv[i] + 5, nullptr, 10));
            if (v == 256u || v == 512u || v == 1024u) kc = v;
        } else if (std::strncmp(argv[i], "--ks=", 5) == 0) {
            const uint32_t v = static_cast<uint32_t>(std::strtoul(argv[i] + 5, nullptr, 10));
            if (v == 256u || v == 512u || v == 1024u) ks = v;
        } else if (std::strncmp(argv[i], "--tpc=", 6) == 0) {
            const uint32_t v = static_cast<uint32_t>(std::strtoul(argv[i] + 6, nullptr, 10));
            if (v >= 2u && v <= 4u) threads_per_cluster = v;
        } else if (std::strcmp(argv[i], "--no-luti4") == 0) {
            use_luti4 = false;
        }
    }

    omlx::v41::sme2p1::Sme2p1EngineConfig cfg{};
    cfg.mode = omlx::v41::sme2p1::Sme2p1KernelMode::kFmopaZah;
    cfg.fmopa_k_chunk = kc;
    cfg.smopa_k_chunk = ks;
    cfg.threads_per_cluster = threads_per_cluster;
    cfg.use_instream_luti4 = use_luti4;
    cfg.cpu_expert_budget = 64u;

    omlx::v41::sme2p1::Sme2p1MoeEngine engine(cfg);
    const auto r = engine.run_pure_cpu_fmopa_vs_smopa_bench(reps, pc_jobs);

    std::printf("{\n");
    std::printf("  \"probe\": \"probe_rt2_d3_fmopa_vs_smopa (UP1-P12)\",\n");
    std::printf("  \"kc\": %u, \"ks\": %u, \"tpc\": %u, \"use_luti4\": %s,\n",
                kc, ks, threads_per_cluster, use_luti4 ? "true" : "false");
    std::printf("  \"reps\": %d, \"pc_jobs\": %d,\n", reps, pc_jobs);
    std::printf("  \"smstart_canary_ok\": %s,\n", r.caps.smstart_canary_ok ? "true" : "false");
    std::printf("  \"fmopa_zah_movaz_ok\": %s,\n", r.caps.fmopa_zah_movaz_ok ? "true" : "false");
    std::printf("  \"luti4_zt0_ok\": %s,\n", r.caps.luti4_zt0_ok ? "true" : "false");
    std::printf("  \"dispatch_apply_cluster_ok\": %s,\n", r.caps.dispatch_apply_cluster_ok ? "true" : "false");
    std::printf("  \"theory_sqnr_db_k256\": %.2f,\n", omlx::v41::sme2p1::expected_fmopa_zah_sqnr_db(256u));
    std::printf("  \"theory_sqnr_db_k512\": %.2f,\n", omlx::v41::sme2p1::expected_fmopa_zah_sqnr_db(512u));
    std::printf("  \"theory_sqnr_db_k1024\": %.2f,\n", omlx::v41::sme2p1::expected_fmopa_zah_sqnr_db(1024u));
    std::printf("  \"fmopa_zah_1t_ms\": %.4f, \"fmopa_zah_1t_tflops\": %.4f,\n", r.fmopa_zah_1t_ms, r.fmopa_zah_1t_tflops);
    std::printf("  \"smopa_1t_ms\": %.4f, \"smopa_1t_tops\": %.4f,\n", r.smopa_1t_ms, r.smopa_1t_tops);
    std::printf("  \"bfmopa_1t_ms\": %.4f, \"bfmopa_1t_tflops\": %.4f,\n", r.bfmopa_1t_ms, r.bfmopa_1t_tflops);
    std::printf("  \"fmopa_zah_pc_ms\": %.4f, \"fmopa_zah_pc_tflops\": %.4f,\n", r.fmopa_zah_pc_ms, r.fmopa_zah_pc_tflops);
    std::printf("  \"smopa_pc_ms\": %.4f, \"smopa_pc_tops\": %.4f,\n", r.smopa_pc_ms, r.smopa_pc_tops);
    std::printf("  \"fmopa_zah_b2_sqnr_db_k512\": %.2f,\n", r.fmopa_zah_hw_sqnr_db_k512);
    std::printf("  \"fmopa_zah_c4_sqnr_db_k512\": %.2f,\n", r.fmopa_zah_c4_sqnr_db_k512);
    std::printf("  \"smopa_outlier_sqnr_db\": %.2f,\n", r.smopa_outlier_sqnr_db);
    std::printf("  \"smopa_l1_mad_det_pct\": %.2f,\n", r.smopa_l1_mad_det_pct);
    std::printf("  \"x_bf16_to_f16_pack_ms\": %.4f,\n", r.x_bf16_to_f16_pack_ms);
    std::printf("  \"neon_swiglu_bf16_ms\": %.4f,\n", r.neon_swiglu_bf16_ms);
    std::printf("  \"winner\": \"%s\"\n", r.winner.c_str());
    std::printf("}\n");
    return (r.caps.smstart_canary_ok && r.fmopa_zah_hw_sqnr_db_k512 >= 45.0 &&
            r.fmopa_zah_c4_sqnr_db_k512 >= 45.0 && r.smopa_l1_mad_det_pct >= 99.0) ? 0 : 1;
}
