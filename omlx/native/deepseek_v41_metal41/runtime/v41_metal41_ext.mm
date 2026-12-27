// SPDX-License-Identifier: MIT
// Pillar 1: nanobind==3.1.0 Python Extension for Native C++20/ObjC++ Metal 4.1 Direct-Dispatch Engine
// Canonical ABI: ../include/v41_metal41_abi.h (single source of truth).

#import "ane_metal41_bridge.h"
#import "clpc_ioreport.h"
#import "ioreport_telemetry.h"
#import "metal41_runtime.h"
#import "mmap_arena_loader.h"
#import "residency_arena.h"
#import "step_dispatcher.h"
#import "v41_integrated_forward.h"
#import "v41_up3_p10_ane_bank.h"
#import "../codecs/ecf4_engram_pack.h"
#import "../dspark/dspark_pack.h"
#import "../mhc/mhc_gate_multiseq_dispatch.h"
#import "../moe/moe_c4_b2_pack.h"
#import "../moe/moe_dispatch.h"
#import "../moe/tb3_moe_q3_g64.h"
#import "../codecs/head_embed_engram_dispatch.h"
#import "../codecs/tb3_engram_codecs.h"
#import "../moe/moe_sme2_splite.h"
#import "../statepool/decode_attn_dispatch.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <mach/vm_inherit.h>
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

nb::dict residency_stats_to_dict(const v41::ResidencyStats& s) {
    nb::dict d;
    d["total_sets_configured"] = s.total_sets_configured;
    d["active_sets_on_queue"] = s.active_sets_on_queue;
    d["external_active_sets"] = s.external_active_sets;
    d["max_residency_sets"] = s.max_residency_sets;
    d["moe_active_sets"] = s.moe_active_sets;
    d["dense_active_sets"] = s.dense_active_sets;
    d["engram_active_sets"] = s.engram_active_sets;
    d["kv_idx_active_sets"] = s.kv_idx_active_sets;
    d["state_pool_active_sets"] = s.state_pool_active_sets;
    d["scratch_active_sets"] = s.scratch_active_sets;
    d["drafter_active_sets"] = s.drafter_active_sets;
    d["unmap_before_grow_state"] = s.unmap_before_grow_state;
    d["engram_mode"] = s.engram_mode;
    d["peak_active_sets_observed"] = s.peak_active_sets_observed;
    d["min_active_sets_during_last_transition"] = s.min_active_sets_during_last_transition;
    d["total_allocated_bytes"] = s.total_allocated_bytes;
    d["max_single_set_bytes"] = s.max_single_set_bytes;
    d["recommended_max_working_set_bytes"] = s.recommended_max_working_set_bytes;
    d["idle_refresh_count"] = s.idle_refresh_count;
    d["runtime_commit_count"] = s.runtime_commit_count;
    d["heartbeat_running"] = s.heartbeat_running;
    d["heartbeat_refresh_count"] = s.heartbeat_refresh_count;
    d["heartbeat_skipped_busy_sets"] = s.heartbeat_skipped_busy_sets;
    d["heartbeat_skipped_pressure_count"] = s.heartbeat_skipped_pressure_count;
    d["last_heartbeat_duration_us"] = s.last_heartbeat_duration_us;
    d["quarantined_on_close"] = s.quarantined_on_close;
    d["detach_preceded_grow"] = s.detach_preceded_grow;
    return d;
}

nb::dict mapped_slab_to_dict(const v41::MappedSlabResult& r) {
    nb::dict d;
    d["slab_id"] = r.slab_id;
    d["role"] = r.role;
    d["gpu_address"] = r.gpu_address;
    d["byte_length"] = r.byte_length;
    d["wrap_s"] = r.wrap_s;
    d["sha256_s"] = r.sha256_s;
    d["residency_s"] = r.residency_s;
    d["total_s"] = r.total_s;
    d["mincore_before_pct"] = r.mincore_before_pct;
    d["mincore_after_pct"] = r.mincore_after_pct;
    d["sha256_verified"] = r.sha256_verified;
    d["non_nil"] = r.non_nil;
    return d;
}

nb::dict two_phase_result_to_dict(const v41::TwoPhaseLoadResult& r) {
    nb::dict d;
    d["ok"] = r.ok;
    d["error"] = r.error;
    d["phase1_backbone_ttft_s"] = r.phase1_backbone_ttft_s;
    d["phase2_engram_async_s"] = r.phase2_engram_async_s;
    d["phase1_bytes"] = r.phase1_bytes;
    d["phase2_bytes"] = r.phase2_bytes;
    d["phase1_slabs"] = r.phase1_slabs;
    d["phase2_slabs"] = r.phase2_slabs;
    nb::list slabs;
    for (const auto& s : r.slabs) {
        slabs.append(mapped_slab_to_dict(s));
    }
    d["slabs"] = slabs;
    return d;
}

struct PyBufferGuard {
    Py_buffer view{};
    bool active = false;

    bool acquire(nb::object obj, int flags, const char* arg_name) {
        if (obj.is_none()) return false;
        if (PyObject_GetBuffer(obj.ptr(), &view, flags) != 0) {
            throw nb::python_error();
        }
        if (view.len < 0) {
            PyBuffer_Release(&view);
            throw std::invalid_argument(std::string(arg_name) + " buffer length is negative");
        }
        active = true;
        return true;
    }

    ~PyBufferGuard() {
        if (active) {
            PyBuffer_Release(&view);
            active = false;
        }
    }

    PyBufferGuard() = default;
    PyBufferGuard(const PyBufferGuard&) = delete;
    PyBufferGuard& operator=(const PyBufferGuard&) = delete;
};

} // namespace

NB_MODULE(_v41_metal41_ext, m) {
    m.doc() = "DeepSeek-V4.1-Flash-1214 Native Metal 4.1 Direct-Dispatch Engine (Pillar 1)";

    m.def("clpc_sample_energy_json", [](uint32_t window_ms) {
        v41::ClpcEnergySampler s;
        std::string err;
        if (!s.init(&err)) {
            v41::ClpcEnergyDelta d{};
            d.error = err;
            return d.to_json();
        }
        v41::ClpcEnergyDelta d{};
        {
            nb::gil_scoped_release release;
            d = s.sample_window(window_ms);
        }
        return d.to_json();
    }, "window_ms"_a = 50u);
    m.def("ioreport_sample_residency_json", [](uint32_t window_ms) {
        v41::IoReportResidencySampler s;
        std::string err;
        if (!s.init(&err)) {
            v41::IoReportResidencySnapshot sn{};
            sn.error = err;
            return sn.to_json();
        }
        v41::IoReportResidencySnapshot sn{};
        {
            nb::gil_scoped_release release;
            sn = s.sample_once(window_ms);
        }
        return sn.to_json();
    }, "window_ms"_a = 100u);
    m.def("compute_np1_delta_rollback_bytes_per_slot",
          &v41::compute_np1_delta_rollback_bytes_per_slot,
          "r_max"_a, "include_engram_hist2"_a = true);
    m.def("is_tier2_disjoint_prefill_allowed",
          &v41::is_tier2_disjoint_prefill_allowed,
          "active_kv_slabs"_a, "itl_slo_active"_a, "has_active_decode"_a);
    m.def("tier2_disjoint_buffer_index",
          &v41::tier2_disjoint_buffer_index,
          "iter"_a);
    m.def("default_device_name", &v41::Metal41Runtime::default_device_name);

    // Canonical ABI layout & constant inspection (direct from v41_metal41_abi.h)
    m.def("abi_info", []() {
        nb::dict d;
        d["kNumLayers"] = kNumLayers;
        d["kDim"] = kDim;
        d["kMoeInter"] = kMoeInter;
        d["kNumExperts"] = kNumExperts;
        d["kVocabSize"] = kVocabSize;
        d["kMaxBatch"] = kMaxBatch;
        d["kMaxPrefillChunk"] = kMaxPrefillChunk;
        d["kDefaultPrefillChunk"] = kDefaultPrefillChunk;
        d["kVerifyMetaCapM"] = kVerifyMetaCapM;
        d["kVerifyStageCapM"] = kVerifyStageCapM;
        d["kVerifyMaxTreeNodes"] = kVerifyMaxTreeNodes;
        d["kP5VerifyScoresMaxBytes"] = kP5VerifyScoresMaxBytes;
        d["kP9DsparkMaxReadoutB"] = kP9DsparkMaxReadoutB;
        d["kP9DsparkMaxEmitPerRow"] = kP9DsparkMaxEmitPerRow;
        d["kDraftMaxNeural"] = kDraftMaxNeural;
        d["kP9ReadoutFlagEmptyMask"] = kP9ReadoutFlagEmptyMask;
        d["kP9InvalidTokenSentinel"] = kP9InvalidTokenSentinel;
        d["kP9GrammarWordsPerRow"] = kP9GrammarWordsPerRow;
        d["kP9VerifyGrammarSlotBytes"] = kP9VerifyGrammarSlotBytes;
        d["kP9VerifyGrammarRingBytes"] = kP9VerifyGrammarRingBytes;
        d["kP9Tier1DfaMaxStates"] = kP9Tier1DfaMaxStates;
        d["kP9Tier1DfaBitmaskBytes"] = kP9Tier1DfaBitmaskBytes;
        d["kP9Tier1DfaInvalidState"] = kP9Tier1DfaInvalidState;
        d["kP9Tier1DfaUnconstrainedState"] = kP9Tier1DfaUnconstrainedState;
        d["kP9Tier1DfaNoEdge"] = kP9Tier1DfaNoEdge;
        d["kDraftHeadMxfp4G32FullVocab"] = uint32_t(kDraftHeadMxfp4G32FullVocab);
        d["kDsparkConfLogitsRingSlots"] = kDsparkConfLogitsRingSlots;
        d["kDsparkConfLogitsSlotBytes"] = kDsparkConfLogitsSlotBytes;
        d["kFreedPagesRingSlots"] = kFreedPagesRingSlots;
        d["kFreedPagesRingCap"] = kFreedPagesRingCap;
        d["kP3NumBuckets"] = kP3NumBuckets;
        d["kP3W2IndBase"] = kP3W2IndBase;
        d["kP3W2PersistIndSlot"] = kP3W2PersistIndSlot;
        d["kP3NumIndirectSlots"] = kP3NumIndirectSlots;
        d["kP3BucketOffByteOff"] = kP3BucketOffByteOff;
        d["kP3BucketOffCount"] = kP3BucketOffCount;
        d["kP3IndAllocBytes"] = kP3IndAllocBytes;
        d["kP3PackedTilesPoolCap"] = kP3PackedTilesPoolCap;
        d["kP3FlagForceNaxNoMr4"] = kP3FlagForceNaxNoMr4;
        d["kP3FlagAtomicW2Combine"] = kP3FlagAtomicW2Combine;
        d["kP3FlagDisableMr1Mr2"] = kP3FlagDisableMr1Mr2;
        d["kP3FlagEnablePersistMixedC8"] = kP3FlagEnablePersistMixedC8;
        d["kP3FlagEnablePersist"] = kP3FlagEnablePersist;
        d["kL39W2B2Base"] = kL39W2B2Base;
        d["kMaxResidencySets"] = kMaxResidencySets;
        d["kDefaultResidencySets"] = kDefaultResidencySets;
        d["kV3ResidencyActiveSets"] = kV3ResidencyActiveSets;
        d["kV3ResidencySpareSets"] = kV3ResidencySpareSets;
        d["kLazyKvSet0Slabs"] = kLazyKvSet0Slabs;
        d["kLazyKvSet1Slabs"] = kLazyKvSet1Slabs;
        d["kIdxStateMergedSetId"] = kIdxStateMergedSetId;
        d["kRuntimeScratchSetId"] = kRuntimeScratchSetId;
        d["kMaxSetBytes"] = kMaxSetBytes;
        d["kMaxBlitChunkBytes"] = kMaxBlitChunkBytes;
        d["kMaxPersistentTGs"] = kMaxPersistentTGs;
        d["kAdaptiveM8192KvThrottleGiB"] = kAdaptiveM8192KvThrottleGiB;
        d["kHybridEngramKvTriggerGiB"] = kHybridEngramKvTriggerGiB;
        d["kHybridEngramKvRevertGiB"] = kHybridEngramKvRevertGiB;
        d["kNumDescriptorSlots"] = kNumDescriptorSlots;
        d["kMaxStaticOpsPerLayer"] = kMaxStaticOpsPerLayer;
        d["kMaxDynamicOpsPerStep"] = kMaxDynamicOpsPerStep;
        d["kC4ExpBaseDefault"] = kC4ExpBaseDefault;
        d["kPackThreads"] = v41::kPackThreads;
        d["kPreadThreads"] = v41::kPreadThreads;
        d["sizeof_LayerWeightPtrs"] = sizeof(LayerWeightPtrs);
        d["sizeof_ModelGlobalWeightPtrs"] = sizeof(ModelGlobalWeightPtrs);
        d["sizeof_BatchedV41StatePool"] = sizeof(BatchedV41StatePool);
        d["sizeof_MultiSeqMeta"] = sizeof(MultiSeqMeta);
        d["sizeof_V41CycleReadout"] = sizeof(V41CycleReadout);
        d["sizeof_V41VerifyCommitArgs"] = sizeof(V41VerifyCommitArgs);
        d["sizeof_DsparkWeightPtrs"] = sizeof(DsparkWeightPtrs);
        d["sizeof_P9FilterLogitsParams"] = sizeof(P9FilterLogitsParams);
        d["sizeof_P9Tier1DfaStepParams"] = sizeof(P9Tier1DfaStepParams);
        d["sizeof_P3MoeDispatchArgs"] = sizeof(P3MoeDispatchArgs);
        d["sizeof_P3B1DispatchArgs"] = sizeof(P3B1DispatchArgs);
        d["sizeof_MoeSparsePtrs"] = sizeof(MoeSparsePtrs);
        d["sizeof_B2KOuterDirHeader"] = sizeof(B2KOuterDirHeader);
        d["sizeof_P5Bw1Params"] = sizeof(P5Bw1Params);
        d["sizeof_P5MergePairParams"] = sizeof(P5MergePairParams);
        d["kDenseBf16GateW"] = uint32_t(kDenseBf16GateW);
        d["kP3B2KOuterDirMagic"] = kP3B2KOuterDirMagic;
        d["sizeof_StaticOpArgs"] = sizeof(StaticOpArgs);
        d["sizeof_StaticOpArgsTable"] = sizeof(StaticOpArgsTable);
        d["sizeof_OpArgs"] = sizeof(OpArgs);
        d["sizeof_StepHeader"] = sizeof(StepHeader);
        d["sizeof_StepDescriptor"] = sizeof(StepDescriptor);
        d["sizeof_ResidencySlabEntry"] = sizeof(ResidencySlabEntry);
        d["sizeof_ResidencySlabPlan"] = sizeof(ResidencySlabPlan);
        d["kKvCodecNativeFp4"] = uint32_t(kKvCodecNativeFp4);
        d["kKvCodecTurboLloyd3Bit"] = uint32_t(kKvCodecTurboLloyd3Bit);
        d["kKvCodecTurboLloyd2BitUnbiased"] = uint32_t(kKvCodecTurboLloyd2BitUnbiased);
        d["kKvRotAttnB1SplitSoftmax"] = uint32_t(kKvRotAttnB1SplitSoftmax);
        d["kKvRotAttnB2WoaAbsorbed"] = uint32_t(kKvRotAttnB2WoaAbsorbed);
        d["kIdxCodecNativeFp4"] = uint32_t(kIdxCodecNativeFp4);
        d["kIdxCodecTurboLloyd2Bit"] = uint32_t(kIdxCodecTurboLloyd2Bit);
        d["kKvTurbo3DataRowBytes"] = kKvTurbo3DataRowBytes;
        d["kKvTurbo2DataRowBytes"] = kKvTurbo2DataRowBytes;
        d["kIdxTurbo2DataRowBytes"] = kIdxTurbo2DataRowBytes;
        d["kKvTurbo3SoaPageBytes"] = kKvTurbo3SoaPageBytes;
        d["kKvTurbo2SoaPageBytes"] = kKvTurbo2SoaPageBytes;
        d["kIdxTurbo2SoaPageBytes"] = kIdxTurbo2SoaPageBytes;
        d["kMaxRefPagesUpfrontTurbo"] = kMaxRefPagesUpfrontTurbo;
        d["kMaxKvSlabsTurbo"] = kMaxKvSlabsTurbo;
        d["sizeof_V41TurboKvPackArgs"] = sizeof(V41TurboKvPackArgs);
        d["sizeof_V41TurboAppendSoaArgs"] = sizeof(V41TurboAppendSoaArgs);
        d["sizeof_V41TurboIdxScoreArgs"] = sizeof(V41TurboIdxScoreArgs);
        d["sizeof_V41TurboDecodeAttnArgs"] = sizeof(V41TurboDecodeAttnArgs);
        d["sizeof_V41TurboVerifyAttnArgs"] = sizeof(V41TurboVerifyAttnArgs);
        d["sizeof_V41TurboB2RopeAqArgs"] = sizeof(V41TurboB2RopeAqArgs);
        d["sizeof_V41TurboStageVerifyArgs"] = sizeof(V41TurboStageVerifyArgs);
        d["sizeof_V41TurboCompactTopkArgs"] = sizeof(V41TurboCompactTopkArgs);
        d["MAP_SHARED"] = static_cast<int>(MAP_SHARED);
        d["MAP_PRIVATE"] = static_cast<int>(MAP_PRIVATE);
        return d;
    });

    m.def(
        "canonical_residency_plan",
        [](bool high_kv_b2_mode, bool disk_stream_engram, uint32_t active_kv_slabs,
           uint8_t kv_codec_mode, uint64_t kv_slab_bytes) {
            const ResidencySlabPlan p = v41::ResidencyArena::make_canonical_v3_plan(
                high_kv_b2_mode, disk_stream_engram, active_kv_slabs, 0ULL,
                kv_codec_mode, kv_slab_bytes);
            nb::dict d;
            d["num_sets"] = p.num_sets;
            d["mode_flags"] = p.mode_flags;
            d["max_set_bytes_limit"] = p.max_set_bytes_limit;
            d["max_blit_chunk_limit"] = p.max_blit_chunk_limit;
            d["total_wired_excl_kv_bytes"] = p.total_wired_excl_kv_bytes;
            d["free_kv_headroom_bytes"] = p.free_kv_headroom_bytes;
            d["unmap_before_grow_state"] = p.unmap_before_grow_state;
            nb::list entries;
            for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
                const auto& e = p.entries[i];
                nb::dict ed;
                ed["slab_id"] = e.slab_id;
                ed["role"] = e.role;
                ed["num_buffers"] = e.num_buffers;
                ed["total_bytes"] = e.total_bytes;
                ed["storage_mode"] = e.storage_mode;
                ed["layer_lo"] = e.layer_lo;
                ed["layer_hi"] = e.layer_hi;
                ed["active_on_queue"] = e.active_on_queue;
                entries.append(ed);
            }
            d["entries"] = entries;
            return d;
        },
        "high_kv_b2_mode"_a = false, "disk_stream_engram"_a = false,
        "active_kv_slabs"_a = 5u, "kv_codec_mode"_a = 0u, "kv_slab_bytes"_a = 0ULL);

    m.def(
        "validate_mmap_flags",
        [](int mmap_flags) {
            std::string err;
            bool ok = v41::validate_v41_mmap_flags(mmap_flags, err);
            nb::dict d;
            d["ok"] = ok;
            d["error"] = err;
            return d;
        },
        "mmap_flags"_a);

    // 36T ARM64 NEON C4 4-bit scale packer (Option A direct unpacked .safetensors pack-on-load)
    // Rejects any out-of-range scale cleanly with ValueError (ZERO silent truncation!).
    m.def(
        "pack_c4_scales_neon_36t",
        [](const nb::bytes& raw_scales, uint8_t c4_exp_base, uint32_t num_threads) {
            const uint64_t n = static_cast<uint64_t>(raw_scales.size());
            const uint8_t* src = reinterpret_cast<const uint8_t*>(raw_scales.c_str());
            std::string packed(n / 2ULL, '\0');
            v41::NeonPackC4Result r{};
            {
                nb::gil_scoped_release release;
                r = v41::pack_c4_scales_neon_36t(
                    src, n, c4_exp_base, reinterpret_cast<uint8_t*>(packed.data()), num_threads);
            }
            if (!r.ok) {
                throw std::invalid_argument(r.error);
            }
            nb::dict d;
            d["ok"] = r.ok;
            d["num_scales"] = r.num_scales;
            d["packed_bytes"] = r.packed_bytes;
            d["escape_count"] = r.escape_count;
            d["threads_used"] = r.threads_used;
            d["elapsed_ms"] = r.elapsed_ms;
            d["gb_s"] = r.gb_s;
            d["packed"] = nb::bytes(packed.data(), packed.size());
            return d;
        },
        "raw_scales"_a, "c4_exp_base"_a = kC4ExpBaseDefault,
        "num_threads"_a = v41::kPackThreads);

    // 36T ARM64 NEON 128B C4 MoE tile swizzle packer (W13 fused 32+32=64 rows OR W2 64 rows -> 4224 B/tile)
    m.def(
        "pack_w13_w2_c4_swizzle_neon_36t",
        [](const nb::bytes& w_primary_fp4, const nb::bytes& w_primary_sc,
           const nb::bytes& w3_fp4, const nb::bytes& w3_sc,
           uint32_t num_experts, uint32_t n_rows, uint32_t k_dim,
           bool is_w13, uint8_t c4_exp_base, uint32_t num_threads) {
            if (num_experts == 0 || k_dim == 0 || (k_dim % 128u) != 0) {
                throw std::invalid_argument("num_experts > 0 and k_dim must be a positive multiple of 128");
            }
            if (is_w13 && (n_rows == 0 || (n_rows % 32u) != 0)) {
                throw std::invalid_argument("W13 n_rows must be a positive multiple of 32");
            }
            if (!is_w13 && (n_rows == 0 || (n_rows % 64u) != 0)) {
                throw std::invalid_argument("W2 n_rows must be a positive multiple of 64");
            }
            const uint64_t exp_fp4_bytes = uint64_t(num_experts) * n_rows * (k_dim / 2u);
            const uint64_t exp_sc_bytes = uint64_t(num_experts) * n_rows * (k_dim / 32u);
            if (w_primary_fp4.size() != exp_fp4_bytes || w_primary_sc.size() != exp_sc_bytes) {
                throw std::invalid_argument("w_primary_fp4 / w_primary_sc byte length mismatch");
            }
            if (is_w13 && (w3_fp4.size() != exp_fp4_bytes || w3_sc.size() != exp_sc_bytes)) {
                throw std::invalid_argument("w3_fp4 / w3_sc byte length mismatch for W13");
            }
            const uint32_t nt = is_w13 ? (n_rows / 32u) : (n_rows / 64u);
            const uint32_t kt = k_dim / 128u;
            const uint64_t out_bytes = uint64_t(num_experts) * nt * kt * kC4TileBytes;
            std::string dst(static_cast<size_t>(out_bytes), '\0');

            v41::NeonPackC4SwizzleResult r{};
            {
                nb::gil_scoped_release release;
                r = v41::pack_w13_w2_c4_swizzle_neon_36t(
                    reinterpret_cast<const uint8_t*>(w_primary_fp4.c_str()),
                    reinterpret_cast<const uint8_t*>(w_primary_sc.c_str()),
                    is_w13 ? reinterpret_cast<const uint8_t*>(w3_fp4.c_str()) : nullptr,
                    is_w13 ? reinterpret_cast<const uint8_t*>(w3_sc.c_str()) : nullptr,
                    num_experts, n_rows, k_dim, is_w13, c4_exp_base,
                    reinterpret_cast<uint8_t*>(dst.data()), num_threads);
            }
            if (!r.ok) {
                throw std::invalid_argument(r.error);
            }
            nb::dict d;
            d["ok"] = r.ok;
            d["num_experts"] = r.num_experts;
            d["nt"] = r.nt;
            d["kt"] = r.kt;
            d["total_tiles"] = r.total_tiles;
            d["output_bytes"] = r.output_bytes;
            d["escape_count"] = r.escape_count;
            d["threads_used"] = r.threads_used;
            d["elapsed_ms"] = r.elapsed_ms;
            d["gb_s"] = r.gb_s;
            d["packed_tiles"] = nb::bytes(dst.data(), dst.size());
            return d;
        },
        "w_primary_fp4"_a, "w_primary_sc"_a,
        "w3_fp4"_a = nb::bytes("", 0), "w3_sc"_a = nb::bytes("", 0),
        "num_experts"_a = 1u, "n_rows"_a = 64u, "k_dim"_a = 128u,
        "is_w13"_a = false, "c4_exp_base"_a = kC4ExpBaseDefault,
        "num_threads"_a = v41::kPackThreads);

    // 36T ARM64 NEON lossless SplitZip-12b 2D tiled encoder (tile_esc_off[161,601] + row CSR)
    m.def(
        "pack_splitzip12_tile_esc_off_neon_36t",
        [](const nb::bytes& raw_bf16_bytes, uint32_t rows, uint32_t cols,
           uint8_t exp_base, uint32_t num_threads) {
            const uint64_t expected_bytes = uint64_t(rows) * uint64_t(cols) * 2ULL;
            if (rows == 0 || cols == 0 || (rows % 32u) != 0 || (cols % 128u) != 0 ||
                raw_bf16_bytes.size() != expected_bytes) {
                throw std::invalid_argument(
                    "rows must be mult of 32, cols mult of 128, and raw_bf16_bytes == rows*cols*2");
            }
            const uint64_t total_elems = uint64_t(rows) * uint64_t(cols);
            std::string exp4_pk(static_cast<size_t>(total_elems / 2ULL), '\0');
            std::string sm_u8(static_cast<size_t>(total_elems), '\0');
            std::vector<uint32_t> tile_esc_off;
            std::vector<uint32_t> tile_esc_val;
            std::vector<uint32_t> row_esc_off;
            std::vector<uint16_t> row_esc_idx;
            std::vector<uint16_t> row_esc_val;
            v41::NeonPackSplitZip12TiledResult r{};
            {
                nb::gil_scoped_release release;
                r = v41::pack_splitzip12_tile_esc_off_neon_36t(
                    reinterpret_cast<const uint16_t*>(raw_bf16_bytes.c_str()),
                    rows, cols, exp_base,
                    reinterpret_cast<uint8_t*>(exp4_pk.data()),
                    reinterpret_cast<uint8_t*>(sm_u8.data()),
                    tile_esc_off, tile_esc_val,
                    row_esc_off, row_esc_idx, row_esc_val,
                    num_threads);
            }
            if (!r.ok) {
                throw std::invalid_argument(r.error);
            }
            nb::dict d;
            d["ok"] = r.ok;
            d["rows"] = r.rows;
            d["cols"] = r.cols;
            d["tiles_r"] = r.tiles_r;
            d["tiles_k"] = r.tiles_k;
            d["total_tiles"] = r.total_tiles;
            d["exp4_bytes"] = r.exp4_bytes;
            d["sm_bytes"] = r.sm_bytes;
            d["escape_count"] = r.escape_count;
            d["threads_used"] = r.threads_used;
            d["elapsed_ms"] = r.elapsed_ms;
            d["gb_s"] = r.gb_s;
            d["exp4_pk"] = nb::bytes(exp4_pk.data(), exp4_pk.size());
            d["sm_u8"] = nb::bytes(sm_u8.data(), sm_u8.size());
            d["tile_esc_off"] = tile_esc_off;
            d["tile_esc_val"] = tile_esc_val;
            d["row_esc_off"] = row_esc_off;
            d["row_esc_idx"] = row_esc_idx;
            d["row_esc_val"] = row_esc_val;
            return d;
        },
        "raw_bf16_bytes"_a, "rows"_a, "cols"_a, "exp_base"_a = kSplitZip12ExpBase,
        "num_threads"_a = v41::kPackThreads);

    // 36T ARM64 NEON lossless SplitZip-12b BF16 encoder (lm_head & embed.weight pack-on-load)
    m.def(
        "pack_splitzip12_bf16_neon_36t",
        [](const nb::bytes& raw_bf16_bytes, uint8_t exp_base, uint32_t num_threads) {
            if ((raw_bf16_bytes.size() % 4) != 0 || raw_bf16_bytes.size() == 0) {
                throw std::invalid_argument("raw_bf16_bytes must be non-empty multiple of 4 bytes (even BF16 count)");
            }
            const uint64_t num_elems = static_cast<uint64_t>(raw_bf16_bytes.size()) / 2ULL;
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw_bf16_bytes.c_str());
            std::string exp4_pk(num_elems / 2ULL, '\0');
            std::string sm_u8(num_elems, '\0');
            std::vector<uint32_t> esc_idx;
            std::vector<uint16_t> esc_val;
            v41::NeonPackSplitZip12Result r{};
            {
                nb::gil_scoped_release release;
                r = v41::pack_splitzip12_bf16_neon_36t(
                    src, num_elems, exp_base,
                    reinterpret_cast<uint8_t*>(exp4_pk.data()),
                    reinterpret_cast<uint8_t*>(sm_u8.data()),
                    esc_idx, esc_val, num_threads);
            }
            if (!r.ok) {
                throw std::runtime_error(r.error);
            }
            nb::dict d;
            d["ok"] = r.ok;
            d["num_elems"] = r.num_elems;
            d["exp4_bytes"] = r.exp4_bytes;
            d["sm_bytes"] = r.sm_bytes;
            d["escape_count"] = r.escape_count;
            d["threads_used"] = r.threads_used;
            d["elapsed_ms"] = r.elapsed_ms;
            d["gb_s"] = r.gb_s;
            d["exp4_pk"] = nb::bytes(exp4_pk.data(), exp4_pk.size());
            d["sm_u8"] = nb::bytes(sm_u8.data(), sm_u8.size());
            d["esc_indices"] = esc_idx;
            d["esc_vals"] = esc_val;
            return d;
        },
        "raw_bf16_bytes"_a, "exp_base"_a = kSplitZip12ExpBase,
        "num_threads"_a = v41::kPackThreads);

    m.def(
        "write_arena_file",
        [](const std::string& path, const nb::list& slab_specs, bool use_nocache) {
            std::vector<std::string> owned_payloads;
            std::vector<v41::ArenaSlabWriteSpec> specs;
            owned_payloads.reserve(slab_specs.size());
            specs.reserve(slab_specs.size());

            for (nb::handle item : slab_specs) {
                nb::dict sd = nb::cast<nb::dict>(item);
                nb::bytes payload = nb::cast<nb::bytes>(sd["data"]);
                owned_payloads.emplace_back(payload.c_str(), payload.size());
                v41::ArenaSlabWriteSpec sp{};
                sp.slab_id = nb::cast<uint32_t>(sd["slab_id"]);
                sp.role = static_cast<V41SlabRole>(nb::cast<uint32_t>(sd["role"]));
                sp.layer_lo = sd.contains("layer_lo") ? nb::cast<uint32_t>(sd["layer_lo"]) : 0u;
                sp.layer_hi = sd.contains("layer_hi") ? nb::cast<uint32_t>(sd["layer_hi"]) : 0u;
                sp.byte_length = owned_payloads.back().size();
                specs.push_back(sp);
            }
            for (size_t i = 0; i < specs.size(); ++i) {
                specs[i].data = owned_payloads[i].data();
            }

            std::string err;
            bool ok = false;
            {
                nb::gil_scoped_release release;
                ok = v41::write_omlx_v41_arena_file(path, specs, use_nocache, err);
            }
            if (!ok) {
                throw std::runtime_error(err);
            }
            return true;
        },
        "path"_a, "slab_specs"_a, "use_nocache"_a = true);

    // RAII LoadedChunkHandle (DEV-02 UAF Fix: owns Metal buffers & residency lifetime!)
    nb::class_<v41::LoadedChunkHandle>(m, "LoadedChunkHandle")
        .def_prop_ro("file_path", &v41::LoadedChunkHandle::file_path)
        .def_prop_ro("total_bytes_loaded", &v41::LoadedChunkHandle::total_bytes_loaded)
        .def_prop_ro("chunk_count", &v41::LoadedChunkHandle::chunk_count)
        .def_prop_ro("tensor_count", &v41::LoadedChunkHandle::tensor_count)
        .def_prop_ro("max_chunk_bytes_used", &v41::LoadedChunkHandle::max_chunk_bytes_used)
        .def_prop_ro("elapsed_s", &v41::LoadedChunkHandle::elapsed_s)
        .def_prop_ro("gb_s", &v41::LoadedChunkHandle::gb_s)
        .def_prop_ro("target_slab_id", &v41::LoadedChunkHandle::target_slab_id)
        .def_prop_ro("is_resident", &v41::LoadedChunkHandle::is_resident)
        .def_prop_ro("arena_slab_still_resident", &v41::LoadedChunkHandle::arena_slab_still_resident)
        .def_prop_ro("is_closed", &v41::LoadedChunkHandle::is_closed)
        .def_prop_ro("buffer_count", &v41::LoadedChunkHandle::buffer_count)
        .def_prop_ro("buffer_gpu_addresses", &v41::LoadedChunkHandle::buffer_gpu_addresses)
        .def_prop_ro("buffer_lengths", &v41::LoadedChunkHandle::buffer_lengths)
        .def_prop_ro("tensors", [](const v41::LoadedChunkHandle& self) {
            nb::list tlist;
            for (const auto& t : self.tensors()) {
                nb::dict td;
                td["name"] = t.name;
                td["dtype"] = t.dtype;
                td["shape"] = t.shape;
                td["data_begin"] = t.data_begin;
                td["data_end"] = t.data_end;
                td["bytes"] = t.data_end - t.data_begin;
                td["buffer_index"] = t.buffer_index;
                td["buffer_offset"] = t.buffer_offset;
                tlist.append(td);
            }
            return tlist;
        })
        .def(
            "read_bytes",
            [](const v41::LoadedChunkHandle& self, size_t buf_index, uint64_t offset,
               uint64_t length) {
                std::string out;
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.read_bytes(buf_index, offset, length, out, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return nb::bytes(out.data(), out.size());
            },
            "buf_index"_a, "offset"_a, "length"_a)
        .def(
            "sha256_hex",
            [](const v41::LoadedChunkHandle& self, size_t buf_index, uint64_t byte_length) {
                std::string hex;
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.buffer_sha256_hex(buf_index, byte_length, hex, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return hex;
            },
            "buf_index"_a = 0u, "byte_length"_a = 0ULL)
        .def("close", [](v41::LoadedChunkHandle& self) {
            nb::gil_scoped_release release;
            self.close();
        });

    // Non-blocking 2-Phase Arena Load Handle (DEV-11: Phase 2 overlaps genuinely asynchronously!)
    nb::class_<v41::TwoPhaseArenaLoader>(m, "ArenaLoadHandle")
        .def("phase1_result", [](const v41::TwoPhaseArenaLoader& self) {
            return two_phase_result_to_dict(self.phase1_result());
        })
        .def("engram_ready", &v41::TwoPhaseArenaLoader::engram_ready)
        .def("wait_engram_ready", [](v41::TwoPhaseArenaLoader& self) {
            v41::TwoPhaseLoadResult r{};
            {
                nb::gil_scoped_release release;
                r = self.wait_engram_ready();
            }
            return two_phase_result_to_dict(r);
        });

    nb::class_<v41::Metal41Runtime>(m, "Metal41Runtime")
        .def(nb::init<const std::string&>(), "archive_path"_a = "")
        .def("is_ready", &v41::Metal41Runtime::is_ready)
        .def("init_error", &v41::Metal41Runtime::init_error)
        .def("device_name", &v41::Metal41Runtime::device_name)
        .def("recommended_max_working_set_bytes",
             &v41::Metal41Runtime::recommended_max_working_set_bytes)
        .def("current_allocated_bytes", &v41::Metal41Runtime::current_allocated_bytes)
        .def("shared_event_value", [](const v41::Metal41Runtime& self) -> uint64_t {
            id<MTLSharedEvent> ev = self.shared_event();
            return ev ? static_cast<uint64_t>(ev.signaledValue) : 0ULL;
        })
        .def(
            "compile_metal_file",
            [](v41::Metal41Runtime& self, const std::string& file_path, const std::string& lib_name,
               bool math_mode_safe, bool also_verify_device_library) {
                v41::CompileMetrics cm;
                {
                    nb::gil_scoped_release release;
                    cm = self.compile_metal_file(
                        file_path, lib_name, math_mode_safe, also_verify_device_library);
                }
                nb::dict d;
                d["ok"] = cm.ok;
                d["error"] = cm.error;
                d["library_name"] = cm.library_name;
                d["compile_ms"] = cm.compile_ms;
                d["used_math_mode_safe"] = cm.used_math_mode_safe;
                d["verified_device_new_library"] = cm.verified_device_new_library;
                return d;
            },
            "file_path"_a, "lib_name"_a, "math_mode_safe"_a = true,
            "also_verify_device_library"_a = false)
        .def(
            "compile_metal_source",
            [](v41::Metal41Runtime& self, const std::string& source, const std::string& lib_name,
               const std::string& include_base_dir, bool math_mode_safe,
               bool also_verify_device_library) {
                v41::CompileMetrics cm;
                {
                    nb::gil_scoped_release release;
                    cm = self.compile_metal_source(
                        source, lib_name, include_base_dir, math_mode_safe,
                        also_verify_device_library);
                }
                nb::dict d;
                d["ok"] = cm.ok;
                d["error"] = cm.error;
                d["library_name"] = cm.library_name;
                d["compile_ms"] = cm.compile_ms;
                d["used_math_mode_safe"] = cm.used_math_mode_safe;
                d["verified_device_new_library"] = cm.verified_device_new_library;
                return d;
            },
            "source"_a, "lib_name"_a, "include_base_dir"_a = "", "math_mode_safe"_a = true,
            "also_verify_device_library"_a = false)
        .def(
            "create_pipeline",
            [](v41::Metal41Runtime& self, const std::string& lib_name, const std::string& func_name,
               const std::string& pso_name, bool persistent) {
                v41::PipelineMetrics pm;
                {
                    nb::gil_scoped_release release;
                    pm = self.create_pipeline(lib_name, func_name, pso_name, persistent);
                }
                nb::dict d;
                d["ok"] = pm.ok;
                d["error"] = pm.error;
                d["pipeline_name"] = pm.pipeline_name;
                d["build_ms"] = pm.build_ms;
                d["max_total_threads_per_tg"] = pm.max_total_threads_per_tg;
                d["thread_execution_width"] = pm.thread_execution_width;
                d["static_threadgroup_memory_bytes"] = pm.static_threadgroup_memory_bytes;
                d["persistent"] = pm.persistent;
                d["loaded_from_archive"] = pm.loaded_from_archive;
                return d;
            },
            "lib_name"_a, "func_name"_a, "pso_name"_a = "", "persistent"_a = false)
        .def(
            "save_pipeline_archive",
            [](v41::Metal41Runtime& self, const std::string& path) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.save_pipeline_archive(path, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return true;
            },
            "path"_a)
        .def(
            "load_pipeline_archive",
            [](v41::Metal41Runtime& self, const std::string& path) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.load_pipeline_archive(path, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return true;
            },
            "path"_a)
        .def("has_loaded_archive", &v41::Metal41Runtime::has_loaded_archive)
        .def(
            "attach_25_set_arena",
            [](v41::Metal41Runtime& self, const nb::list& slab_specs) {
                std::vector<v41::SlabBufferSpec> specs;
                specs.reserve(slab_specs.size());
                for (nb::handle item : slab_specs) {
                    nb::dict d = nb::cast<nb::dict>(item);
                    v41::SlabBufferSpec sp{};
                    sp.slab_id = nb::cast<uint32_t>(d["slab_id"]);
                    sp.role = static_cast<V41SlabRole>(nb::cast<uint32_t>(d["role"]));
                    sp.layer_lo = d.contains("layer_lo") ? nb::cast<uint32_t>(d["layer_lo"]) : 0u;
                    sp.layer_hi = d.contains("layer_hi") ? nb::cast<uint32_t>(d["layer_hi"]) : 0u;
                    sp.storage_mode = d.contains("storage_mode")
                                          ? static_cast<V41StorageModeFlags>(nb::cast<uint32_t>(d["storage_mode"]))
                                          : kStorageSharedUntracked;
                    sp.buffer_sizes = nb::cast<std::vector<uint64_t>>(d["buffer_sizes"]);
                    specs.push_back(std::move(sp));
                }
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.arena().attach_25_set_arena(specs, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return residency_stats_to_dict(self.arena().stats());
            },
            "slab_specs"_a)
        .def(
            "test_attach_synthetic_25_set_arena",
            [](v41::Metal41Runtime& self, uint64_t bytes_per_buffer) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.arena().test_attach_synthetic_25_set_arena(bytes_per_buffer, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return residency_stats_to_dict(self.arena().stats());
            },
            "bytes_per_buffer"_a = 65536ULL)
        .def(
            "residency_stats",
            [](const v41::Metal41Runtime& self) {
                nb::dict d = residency_stats_to_dict(self.arena().stats());
                const ResidencySlabPlan p = self.arena().plan();
                uint64_t kv_pool_bytes = 0ULL;
                for (uint32_t i = 0u; i < kMaxResidencySets; ++i) {
                    const auto& e = p.entries[i];
                    if (e.active_on_queue != 0u &&
                        (e.role == kSlabRoleKvPool || e.role == kSlabRoleIdxPool)) {
                        kv_pool_bytes += e.total_bytes;
                    }
                }
                d["kv_pool_bytes"] = kv_pool_bytes;
                d["dense_set_bytes"] = p.entries[v41::ResidencyArena::kDenseSetId].total_bytes;
                d["dense_set_num_buffers"] = p.entries[v41::ResidencyArena::kDenseSetId].num_buffers;
                return d;
            })
        .def(
            "transition_to_hybrid_ssd",
            [](v41::Metal41Runtime& self, const std::vector<uint64_t>& extra_kv_slab_bytes) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.arena().transition_to_hybrid_ssd(extra_kv_slab_bytes, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return residency_stats_to_dict(self.arena().stats());
            },
            "extra_kv_slab_bytes"_a)
        .def(
            "transition_to_full_ram",
            [](v41::Metal41Runtime& self) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.arena().transition_to_full_ram(err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return residency_stats_to_dict(self.arena().stats());
            })
        .def(
            "evaluate_kv_pressure",
            [](v41::Metal41Runtime& self, uint64_t active_kv_bytes,
               uint64_t default_extra_kv_slab_bytes) {
                std::string err;
                bool transitioned = false;
                {
                    nb::gil_scoped_release release;
                    transitioned = self.arena().evaluate_kv_pressure(
                        active_kv_bytes, default_extra_kv_slab_bytes, err);
                }
                if (!err.empty()) {
                    throw std::runtime_error(err);
                }
                nb::dict d = residency_stats_to_dict(self.arena().stats());
                d["transitioned"] = transitioned;
                return d;
            },
            "active_kv_bytes"_a, "default_extra_kv_slab_bytes"_a = 65536ULL)
        .def(
            "refresh_residency_if_idle",
            [](v41::Metal41Runtime& self, double idle_threshold_s) {
                bool refreshed = false;
                {
                    nb::gil_scoped_release release;
                    refreshed = self.arena().maybe_refresh_residency_if_idle(idle_threshold_s);
                }
                return refreshed;
            },
            "idle_threshold_s"_a = 1.0)
        .def(
            "test_rewind_last_activity_seconds",
            [](v41::Metal41Runtime& self, double seconds) {
                self.arena().test_rewind_last_activity_seconds(seconds);
            },
            "seconds"_a)
        .def(
            "test_inject_hybrid_kv_failure_at_index",
            [](v41::Metal41Runtime& self, int fail_idx) {
                self.arena().test_inject_hybrid_kv_failure_at_index(fail_idx);
            },
            "fail_idx"_a)
        .def(
            "test_inject_full_ram_failure_at_index",
            [](v41::Metal41Runtime& self, int fail_idx) {
                self.arena().test_inject_full_ram_failure_at_index(fail_idx);
            },
            "fail_idx"_a)
        .def(
            "map_file_shared_nocopy",
            [](v41::Metal41Runtime& self, const std::string& path, uint64_t file_offset,
               uint64_t byte_length, uint32_t slab_id, uint32_t role, int mmap_flags) {
                id<MTLBuffer> buf = nil;
                v41::MappedSlabResult mr{};
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = v41::map_file_shared_nocopy(
                        self.device(), &self.arena(), path, file_offset, byte_length, slab_id,
                        static_cast<V41SlabRole>(role), 0u, 0u, mmap_flags, false, nullptr, buf,
                        mr, err);
                }
                if (!ok) {
                    throw std::invalid_argument(err);
                }
                return mapped_slab_to_dict(mr);
            },
            "path"_a, "file_offset"_a = 0ULL, "byte_length"_a = 0ULL, "slab_id"_a = 0u,
            "role"_a = static_cast<uint32_t>(kSlabRoleMoeC4),
            "mmap_flags"_a = static_cast<int>(MAP_SHARED))
        .def(
            "load_arena_two_phase",
            [](v41::Metal41Runtime& self, const std::string& arena_path, bool verify_sha256_async) {
                auto loader =
                    std::make_shared<v41::TwoPhaseArenaLoader>(self.device(), &self.arena());
                v41::TwoPhaseLoadResult p1{};
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = loader->start_load(arena_path, verify_sha256_async, p1);
                }
                if (!ok) {
                    throw std::runtime_error(p1.error);
                }
                return loader;
            },
            "arena_path"_a, "verify_sha256_async"_a = false,
            nb::keep_alive<0, 1>())
        .def(
            "gpu_touch_slab",
            [](v41::Metal41Runtime& self, uint32_t slab_id) {
                uint32_t checksum = 0;
                double mincore_pct = -1.0;
                double elapsed_ms = 0.0;
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.gpu_touch_slab(slab_id, checksum, mincore_pct, elapsed_ms, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                nb::dict d;
                d["slab_id"] = slab_id;
                d["xor_checksum"] = checksum;
                d["mincore_after_pct"] = mincore_pct;
                d["elapsed_ms"] = elapsed_ms;
                return d;
            },
            "slab_id"_a)
        .def(
            "load_safetensors_nocache",
            [](v41::Metal41Runtime& self, const std::string& path,
               const std::vector<std::string>& tensor_filter, uint64_t max_chunk_bytes,
               int32_t target_slab_id, uint32_t role) {
                std::shared_ptr<v41::LoadedChunkHandle> handle;
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.load_safetensors_nocache(
                        path, tensor_filter, max_chunk_bytes, target_slab_id,
                        static_cast<V41SlabRole>(role), handle, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return handle;
            },
            "path"_a, "tensor_filter"_a = std::vector<std::string>{},
            "max_chunk_bytes"_a = v41::kMaxStreamingChunkBytes,
            "target_slab_id"_a = -1,
            "role"_a = static_cast<uint32_t>(kSlabRoleDenseHeadEmb),
            nb::keep_alive<0, 1>())
        .def(
            "gpu_read_u32_from_handle",
            [](v41::Metal41Runtime& self, const v41::LoadedChunkHandle& handle,
               size_t buf_index, uint64_t byte_offset) {
                uint32_t val = 0;
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.gpu_read_u32_from_handle(handle, buf_index, byte_offset, val, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return val;
            },
            "handle"_a, "buf_index"_a = 0u, "byte_offset"_a = 0ULL)
        .def(
            "benchmark_prng_stream",
            [](v41::Metal41Runtime& self, uint64_t total_bytes, uint32_t num_slabs,
               uint32_t num_tgs, uint32_t tg_size, int warmup, int iters) {
                v41::PrngStreamBenchResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.benchmark_prng_stream(
                        total_bytes, num_slabs, num_tgs, tg_size, warmup, iters);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["total_bytes"] = r.total_bytes;
                d["num_slabs"] = r.num_slabs;
                d["dispatches"] = r.dispatches;
                d["num_tgs"] = r.num_tgs;
                d["tg_size"] = r.tg_size;
                d["gpu_med_ms"] = r.gpu_med_ms;
                d["gpu_min_ms"] = r.gpu_min_ms;
                d["wall_med_ms"] = r.wall_med_ms;
                d["gpu_med_gbs"] = r.gpu_med_gbs;
                d["gpu_peak_gbs"] = r.gpu_peak_gbs;
                d["wall_med_gbs"] = r.wall_med_gbs;
                d["nonzero"] = r.nonzero;
                return d;
            },
            "total_bytes"_a = 13041664000ULL, "num_slabs"_a = 10u, "num_tgs"_a = 4096u,
            "tg_size"_a = 256u, "warmup"_a = 2, "iters"_a = 6)
        .def(
            "benchmark_coherent_barriers",
            [](v41::Metal41Runtime& self, uint32_t num_tgs, uint32_t n_rounds,
               uint32_t payload_bytes, int warmup, int iters) {
                v41::CoherentBarrierBenchResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.benchmark_coherent_barriers(
                        num_tgs, n_rounds, payload_bytes, warmup, iters);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["num_tgs"] = r.num_tgs;
                d["n_rounds"] = r.n_rounds;
                d["payload_bytes"] = r.payload_bytes;
                d["gpu_med_ms"] = r.gpu_med_ms;
                d["wall_med_ms"] = r.wall_med_ms;
                d["us_per_step"] = r.us_per_step;
                d["cross_die_exact"] = r.cross_die_exact;
                d["matched"] = r.matched;
                d["expected"] = r.expected;
                return d;
            },
            "num_tgs"_a = 160u, "n_rounds"_a = 560u, "payload_bytes"_a = 16384u, "warmup"_a = 2,
            "iters"_a = 6)
        .def(
            "verify_gt4gib_copy_fill_canaries",
            [](v41::Metal41Runtime& self, uint64_t buffer_bytes) {
                v41::Gt4GiBCanaryResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.verify_gt4gib_copy_fill_canaries(buffer_bytes);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["buffer_bytes"] = r.buffer_bytes;
                d["canary_offset"] = r.canary_offset;
                d["mtl4_copy_chunks"] = r.mtl4_copy_chunks;
                d["mtl4_fill_chunks"] = r.mtl4_fill_chunks;
                d["mtl3_copy_chunks"] = r.mtl3_copy_chunks;
                d["mtl3_fill_chunks"] = r.mtl3_fill_chunks;
                d["mtl4_copy_cpu_val"] = r.mtl4_copy_cpu_val;
                d["mtl4_copy_gpu_val"] = r.mtl4_copy_gpu_val;
                d["mtl4_fill_cpu_val"] = r.mtl4_fill_cpu_val;
                d["mtl4_fill_gpu_val"] = r.mtl4_fill_gpu_val;
                d["mtl3_copy_cpu_val"] = r.mtl3_copy_cpu_val;
                d["mtl3_fill_cpu_val"] = r.mtl3_fill_cpu_val;
                d["mtl4_copy_pass"] = r.mtl4_copy_pass;
                d["mtl4_fill_pass"] = r.mtl4_fill_pass;
                d["mtl3_copy_pass"] = r.mtl3_copy_pass;
                d["mtl3_fill_pass"] = r.mtl3_fill_pass;
                return d;
            },
            "buffer_bytes"_a = (5ULL << 30))
        .def(
            "verify_multiqueue_coexistence",
            [](v41::Metal41Runtime& self, uint32_t q4_sets, uint32_t q3_sets) {
                v41::MultiQueueCoexistResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.verify_multiqueue_coexistence(q4_sets, q3_sets);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["q4_sets"] = r.q4_sets;
                d["q3_sets"] = r.q3_sets;
                d["total_active_sets"] = r.total_active_sets;
                d["pass_no_sigabrt"] = r.pass_no_sigabrt;
                return d;
            },
            "q4_sets"_a = 32u, "q3_sets"_a = 10u)
        .def("close", [](v41::Metal41Runtime& self) {
            nb::gil_scoped_release release;
            self.close();
        });

    nb::class_<v41::StepDispatcher>(m, "StepDispatcher")
        .def(nb::init<v41::Metal41Runtime&, uint64_t>(), "runtime"_a,
             "activation_scratch_bytes"_a = (8ULL << 20), nb::keep_alive<1, 2>())
        .def("is_ready", &v41::StepDispatcher::is_ready)
        .def("init_error", &v41::StepDispatcher::init_error)
        .def("activation_arena_gpu_ptr", &v41::StepDispatcher::activation_arena_gpu_ptr)
        .def("activation_arena_bytes", &v41::StepDispatcher::activation_arena_bytes)
        .def("step_descriptor_ring_bytes", &v41::StepDispatcher::step_descriptor_ring_bytes)
        .def("static_ops_table_bytes", &v41::StepDispatcher::static_ops_table_bytes)
        .def("plan_size", &v41::StepDispatcher::plan_size)
        .def("clear_plan", &v41::StepDispatcher::clear_plan)
        .def(
            "configure_static_op",
            [](v41::StepDispatcher& self, uint32_t layer_idx, uint32_t op_slot,
               uint64_t weight_ptr, uint64_t scale_ptr, uint32_t n_dim, uint32_t k_dim,
               uint32_t op_kind, uint32_t static_flags, float param0, float param1) {
                StaticOpArgs sa{};
                std::memset(&sa, 0, sizeof(sa));
                sa.weight_ptr = weight_ptr;
                sa.scale_ptr = scale_ptr;
                sa.n_dim = n_dim;
                sa.k_dim = k_dim;
                sa.layer_idx = layer_idx;
                sa.op_kind = op_kind;
                sa.static_flags = static_flags;
                sa.param0 = param0;
                sa.param1 = param1;
                std::string err;
                if (!self.configure_static_op(layer_idx, op_slot, sa, err)) {
                    throw std::runtime_error(err);
                }
                return true;
            },
            "layer_idx"_a, "op_slot"_a, "weight_ptr"_a, "scale_ptr"_a, "n_dim"_a, "k_dim"_a,
            "op_kind"_a = 0u, "static_flags"_a = 0u, "param0"_a = 0.0f, "param1"_a = 0.0f)
        .def(
            "add_dispatch",
            [](v41::StepDispatcher& self, const std::string& pso_name, uint32_t grid_x,
               uint32_t grid_y, uint32_t grid_z, uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
               uint32_t op_idx, bool barrier_after, bool wait_fence, bool update_fence,
               bool persistent) {
                v41::PlannedDispatch op{};
                op.pso_name = pso_name;
                op.grid_x = grid_x;
                op.grid_y = grid_y;
                op.grid_z = grid_z;
                op.tg_x = tg_x;
                op.tg_y = tg_y;
                op.tg_z = tg_z;
                op.op_idx = op_idx;
                op.barrier_after = barrier_after;
                op.wait_fence = wait_fence;
                op.update_fence = update_fence;
                op.persistent = persistent;
                std::string err;
                if (!self.add_dispatch(op, err)) {
                    throw std::runtime_error(err);
                }
                return true;
            },
            "pso_name"_a, "grid_x"_a = 1u, "grid_y"_a = 1u, "grid_z"_a = 1u, "tg_x"_a = 32u,
            "tg_y"_a = 1u, "tg_z"_a = 1u, "op_idx"_a = 0u, "barrier_after"_a = false,
            "wait_fence"_a = false, "update_fence"_a = false, "persistent"_a = false)
        .def(
            "submit_step",
            [](v41::StepDispatcher& self, uint64_t step_id, uint32_t batch_size_b,
               uint32_t total_tokens_m, bool is_prefill, uint32_t lm_head_mode,
               uint32_t engram_mode, bool last_token_only, uint32_t num_dynamic_ops,
               uint64_t input_ids_gpu_ptr, uint64_t logits_out_gpu_ptr,
               uint64_t image_mask_gpu_ptr, uint64_t rope_pos_gpu_ptr,
               bool wait_for_completion, bool collect_gpu_timing) {
                v41::StepSubmitParams sp{};
                sp.step_id = step_id;
                sp.batch_size_b = batch_size_b;
                sp.total_tokens_m = total_tokens_m;
                sp.is_prefill = is_prefill;
                sp.lm_head_mode = lm_head_mode;
                sp.engram_mode = engram_mode;
                sp.last_token_only = last_token_only;
                sp.input_ids_gpu_ptr = input_ids_gpu_ptr;
                sp.logits_out_gpu_ptr = logits_out_gpu_ptr;
                sp.image_mask_gpu_ptr = image_mask_gpu_ptr;
                sp.rope_pos_gpu_ptr = rope_pos_gpu_ptr;
                sp.wait_for_completion = wait_for_completion;
                sp.collect_gpu_timing = collect_gpu_timing;
                sp.dynamic_ops.resize(num_dynamic_ops);
                for (uint32_t i = 0; i < num_dynamic_ops; ++i) {
                    auto& op = sp.dynamic_ops[i];
                    op.m_or_b = total_tokens_m;
                    op.n_dim = kDim;
                    op.k_dim = kDim;
                    op.layer_idx = i % kNumLayers;
                    op.op_kind = i % kMaxStaticOpsPerLayer;
                }
                v41::StepSubmitResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.submit_step(sp);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["slot_idx"] = r.slot_idx;
                d["signal_val"] = r.signal_val;
                d["enqueue_ms"] = r.enqueue_ms;
                d["gpu_ms"] = r.gpu_ms;
                d["diag_magic"] = r.diag_magic;
                d["diag_step_id"] = r.diag_step_id;
                d["diag_io_ptrs_xor"] = r.diag_io_ptrs_xor;
                d["diag_slot_idx"] = r.diag_slot_idx;
                d["diag_num_ops"] = r.diag_num_ops;
                d["diag_op_checksum"] = r.diag_op_checksum;
                d["diag_static_checksum"] = r.diag_static_checksum;
                d["diag_dispatch_count"] = r.diag_dispatch_count;
                d["diag_engram_mode"] = r.diag_engram_mode;
                d["refreshed_residency_after_idle"] = r.refreshed_residency_after_idle;
                return d;
            },
            "step_id"_a, "batch_size_b"_a = 1u, "total_tokens_m"_a = 1u, "is_prefill"_a = false,
            "lm_head_mode"_a = static_cast<uint32_t>(kLmHeadSplitZip12Gemv),
            "engram_mode"_a = static_cast<uint32_t>(kEngramEcf4BitPackRam),
            "last_token_only"_a = false, "num_dynamic_ops"_a = 1u,
            "input_ids_gpu_ptr"_a = 0ULL, "logits_out_gpu_ptr"_a = 0ULL,
            "image_mask_gpu_ptr"_a = 0ULL, "rope_pos_gpu_ptr"_a = 0ULL,
            "wait_for_completion"_a = true, "collect_gpu_timing"_a = true)
        .def(
            "wait_step",
            [](v41::StepDispatcher& self, uint64_t signal_val, uint64_t timeout_ms) {
                bool done = false;
                {
                    nb::gil_scoped_release release;
                    done = self.wait_step(signal_val, timeout_ms);
                }
                return done;
            },
            "signal_val"_a, "timeout_ms"_a = 10000ULL)
        .def(
            "benchmark_enqueue_latency",
            [](v41::StepDispatcher& self, uint32_t num_dispatches, uint32_t num_barriers,
               uint32_t iters) {
                v41::EnqueueBenchResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.benchmark_enqueue_latency(num_dispatches, num_barriers, iters);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["num_dispatches"] = r.num_dispatches;
                d["num_barriers"] = r.num_barriers;
                d["iters"] = r.iters;
                d["enqueue_min_ms"] = r.enqueue_min_ms;
                d["enqueue_med_ms"] = r.enqueue_med_ms;
                d["enqueue_p95_ms"] = r.enqueue_p95_ms;
                d["enqueue_mean_ms"] = r.enqueue_mean_ms;
                return d;
            },
            "num_dispatches"_a = 400u, "num_barriers"_a = 200u, "iters"_a = 200u)
        .def("close", [](v41::StepDispatcher& self) {
            nb::gil_scoped_release release;
            self.close();
        });

    auto init_summary_to_dict = [](const v41::IntegratedInitSummary& s) {
        nb::dict d;
        d["ok"] = s.ok;
        d["error"] = s.error;
        d["p1_ready"] = s.p1_ready;
        d["p2_ready"] = s.p2_ready;
        d["p2_uses_shared_queue"] = s.p2_uses_shared_queue;
        d["p2_uses_shared_compiler"] = s.p2_uses_shared_compiler;
        d["p2_residency_sets_accounted"] = s.p2_residency_sets_accounted;
        d["p2_unified_in_arena"] = s.p2_unified_in_arena;
        d["p2_external_sets"] = s.p2_external_sets;
        d["p3_ready"] = s.p3_ready;
        d["p4_ready"] = s.p4_ready;
        d["p5_ready"] = s.p5_ready;
        d["p6_ready"] = s.p6_ready;
        d["p7_ready"] = s.p7_ready;
        d["p8_ready"] = s.p8_ready;
        d["p1_glue_pso_count"] = s.p1_glue_pso_count;
        d["p3_pso_count"] = s.p3_pso_count;
        d["p3_pso_total_count"] = s.p3_pso_total_count;
        d["p5_pso_count"] = s.p5_pso_count;
        d["p8_pso_count"] = s.p8_pso_count;
        d["arena_active_sets"] = s.arena_active_sets;
        d["arena_external_sets"] = s.arena_external_sets;
        d["arena_max_sets"] = s.arena_max_sets;
        d["default_engram_mode"] = s.default_engram_mode;
        d["init_ms"] = s.init_ms;
        return d;
    };

    // Zero-copy Py_buffer RAII wrapper for reading contiguous bytes/numpy/memoryview in C++
    // Acquires PyBUF_FORMAT (with PyBUF_SIMPLE fallback) so dtype mismatches (e.g. float16/int16
    // passed as BF16 uint16, or float64/int32 passed as int64 engram_hist) are rejected loudly!
    struct PyBufView {
        Py_buffer view{};
        bool active = false;
        PyBufView() = default;
        ~PyBufView() { if (active) PyBuffer_Release(&view); }
        PyBufView(const PyBufView&) = delete;
        PyBufView& operator=(const PyBufView&) = delete;
        bool acquire(nb::handle obj) {
            if (obj.is_none()) return true;
            if (PyObject_GetBuffer(obj.ptr(), &view, PyBUF_FORMAT) != 0) {
                PyErr_Clear();
                if (PyObject_GetBuffer(obj.ptr(), &view, PyBUF_SIMPLE) != 0) {
                    PyErr_Clear();
                    return false;
                }
            }
            active = true;
            return true;
        }
        const void* ptr() const { return active ? view.buf : nullptr; }
        size_t nbytes() const { return active ? static_cast<size_t>(view.len) : 0u; }
        Py_ssize_t itemsize() const { return active ? view.itemsize : 0; }
        const char* format() const { return (active && view.format) ? view.format : nullptr; }

        // Strip leading native/little-endian byte-order prefix ('@', '=', '<') from PEP 3118 format string
        static const char* strip_le_prefix(const char* fmt) noexcept {
            if (!fmt) return nullptr;
            if (fmt[0] == '@' || fmt[0] == '=' || fmt[0] == '<') return fmt + 1;
            return fmt;
        }
        // Accept raw bytes ('B'/'b'/null with itemsize==1) OR uint16 ('H' with itemsize==2);
        // explicitly reject float16 ('e'), int16 ('h'), float32 ('f'), etc.
        bool is_bf16_u16_or_raw_bytes() const noexcept {
            if (!active) return true;
            const char* f = strip_le_prefix(format());
            if (!f) return (itemsize() == 1 || itemsize() == 2);
            if (std::strcmp(f, "H") == 0) return itemsize() == 2;
            if (std::strcmp(f, "B") == 0 || std::strcmp(f, "b") == 0) return itemsize() == 1;
            return false;
        }
        // Accept signed 64-bit integer ('q' or 8-byte 'l'); explicitly reject float64 ('d'), uint64 ('Q'), int32 ('i'), etc.
        bool is_int64_buffer() const noexcept {
            if (!active) return false;
            if (itemsize() != 8) return false;
            const char* f = strip_le_prefix(format());
            if (!f) return false;
            return (std::strcmp(f, "q") == 0) || (std::strcmp(f, "l") == 0);
        }
        // Accept float32 ('f' with itemsize==4) OR raw bytes ('B' with itemsize==1)
        bool is_f32_or_raw_bytes() const noexcept {
            if (!active) return true;
            const char* f = strip_le_prefix(format());
            if (!f) return (itemsize() == 4 || itemsize() == 1);
            if (std::strcmp(f, "f") == 0) return itemsize() == 4;
            if (std::strcmp(f, "B") == 0) return itemsize() == 1;
            return false;
        }
    };

    auto extract_i32_vec = [](nb::handle obj, const char* name) -> std::vector<int32_t> {
        if (obj.is_none()) return {};
        nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu> arr;
        if (nb::try_cast<nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu>>(obj, arr)) {
            const size_t n = arr.size();
            const int32_t* p = arr.data();
            return (n > 0u && p != nullptr) ? std::vector<int32_t>(p, p + n) : std::vector<int32_t>{};
        }
        try {
            return nb::cast<std::vector<int32_t>>(obj);
        } catch (const std::exception& e) {
            throw std::invalid_argument(std::string(name) + ": expected contiguous int32 ndarray or list[int]: " + e.what());
        }
    };

    auto extract_u8_vec = [](nb::handle obj, const char* name) -> std::vector<uint8_t> {
        if (obj.is_none()) return {};
        nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu> arr;
        if (nb::try_cast<nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu>>(obj, arr)) {
            const size_t n = arr.size();
            const uint8_t* p = arr.data();
            return (n > 0u && p != nullptr) ? std::vector<uint8_t>(p, p + n) : std::vector<uint8_t>{};
        }
        try {
            return nb::cast<std::vector<uint8_t>>(obj);
        } catch (const std::exception& e) {
            throw std::invalid_argument(std::string(name) + ": expected contiguous uint8 ndarray or list[int]: " + e.what());
        }
    };

    auto extract_u16_vec = [](nb::handle obj, const char* name) -> std::vector<uint16_t> {
        if (obj.is_none()) return {};
        nb::ndarray<const uint16_t, nb::c_contig, nb::device::cpu> arr;
        if (nb::try_cast<nb::ndarray<const uint16_t, nb::c_contig, nb::device::cpu>>(obj, arr)) {
            const size_t n = arr.size();
            const uint16_t* p = arr.data();
            return (n > 0u && p != nullptr) ? std::vector<uint16_t>(p, p + n) : std::vector<uint16_t>{};
        }
        try {
            return nb::cast<std::vector<uint16_t>>(obj);
        } catch (const std::exception& e) {
            throw std::invalid_argument(std::string(name) + ": expected contiguous uint16 ndarray or list[int]: " + e.what());
        }
    };

    auto extract_u32_vec = [](nb::handle obj, const char* name) -> std::vector<uint32_t> {
        if (obj.is_none()) return {};
        nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> arr;
        if (nb::try_cast<nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu>>(obj, arr)) {
            const size_t n = arr.size();
            const uint32_t* p = arr.data();
            return (n > 0u && p != nullptr) ? std::vector<uint32_t>(p, p + n) : std::vector<uint32_t>{};
        }
        try {
            return nb::cast<std::vector<uint32_t>>(obj);
        } catch (const std::exception& e) {
            throw std::invalid_argument(std::string(name) + ": expected contiguous uint32 ndarray or list[int]: " + e.what());
        }
    };

    nb::class_<v41::IntegratedForwardEngine>(m, "IntegratedForwardEngine")
        .def(
            nb::init<v41::Metal41Runtime*, const std::string&>(),
            "runtime"_a, "native_root_dir"_a,
            nb::keep_alive<1, 2>())
        .def(
            "initialize",
            [init_summary_to_dict](v41::IntegratedForwardEngine& self,
                                   uint32_t n_kv_pages_cap,
                                   uint32_t opt_in_kv_codec,
                                   uint32_t opt_in_idx_codec,
                                   uint32_t opt_in_kv_rot_attn_mode) {
                if (opt_in_kv_codec > uint32_t(kKvCodecTurboLloyd2BitUnbiased)) {
                    throw std::invalid_argument("Invalid opt_in_kv_codec value: " + std::to_string(opt_in_kv_codec));
                }
                if (opt_in_idx_codec > uint32_t(kIdxCodecTurboLloyd2Bit)) {
                    throw std::invalid_argument("Invalid opt_in_idx_codec value: " + std::to_string(opt_in_idx_codec));
                }
                if (opt_in_kv_rot_attn_mode > uint32_t(kKvRotAttnB2WoaAbsorbed)) {
                    throw std::invalid_argument("Invalid opt_in_kv_rot_attn_mode value: " + std::to_string(opt_in_kv_rot_attn_mode));
                }
                v41::IntegratedInitSummary s{};
                {
                    nb::gil_scoped_release release;
                    s = self.initialize(
                        n_kv_pages_cap,
                        static_cast<uint8_t>(opt_in_kv_codec),
                        static_cast<uint8_t>(opt_in_idx_codec),
                        static_cast<uint8_t>(opt_in_kv_rot_attn_mode));
                }
                return init_summary_to_dict(s);
            },
            "n_kv_pages_cap"_a = 1024u,
            "opt_in_kv_codec"_a = 0u,
            "opt_in_idx_codec"_a = 0u,
            "opt_in_kv_rot_attn_mode"_a = 0u)
        .def("is_ready", &v41::IntegratedForwardEngine::is_ready)
        .def("has_loaded_weights", &v41::IntegratedForwardEngine::has_loaded_weights)
        .def("max_slots", &v41::IntegratedForwardEngine::max_slots)
        .def("mode1_direct_paged_ready", &v41::IntegratedForwardEngine::mode1_direct_paged_ready)
        .def(
            "init_summary",
            [init_summary_to_dict](const v41::IntegratedForwardEngine& self) {
                return init_summary_to_dict(self.init_summary());
            })
        .def(
            "topology_info",
            [](const v41::IntegratedForwardEngine& self) {
                const auto& t = self.topology();
                nb::dict d;
                d["num_layers"] = t.num_layers;
                d["vocab_size"] = t.vocab_size;
                d["n_routed_experts"] = t.n_routed_experts;
                d["engram_pad_id"] = t.engram_pad_id;
                d["strict_dec1_exact_40l_c4"] = t.strict_dec1_exact_40l_c4;
                d["opt_in_kv_codec"] = uint32_t(t.opt_in_kv_codec);
                d["opt_in_idx_codec"] = uint32_t(t.opt_in_idx_codec);
                d["opt_in_kv_rot_attn_mode"] = uint32_t(t.opt_in_kv_rot_attn_mode);
                d["opt_in_nondet_moe_combine"] = t.opt_in_nondet_moe_combine;
                d["opt_in_ane_late_dense"] = t.opt_in_ane_late_dense;
                d["opt_in_moe_w32_skip"] = t.opt_in_moe_w32_skip;
                d["opt_in_moe_p11_7b"] = t.opt_in_moe_p11_7b;
                d["opt_in_moe_p11_h2_lut"] = t.opt_in_moe_p11_h2_lut;
                d["opt_in_moe_p12_11b_mid"] = t.opt_in_moe_p12_11b_mid;
                d["opt_in_act_mxfp8_tierb"] = t.opt_in_act_mxfp8_tierb;
                d["moe_scale_portfolio"] = t.moe_scale_portfolio;
                d["max_rope_pos"] = t.max_rope_pos;
                return d;
            })
        .def(
            "configure_topology",
            [](v41::IntegratedForwardEngine& self, const nb::dict& cfg_dict) {
                v41::ModelTopologyConfig c = v41::ModelTopologyConfig::canonical_40l();
                if (cfg_dict.contains("num_layers")) c.num_layers = nb::cast<uint32_t>(cfg_dict["num_layers"]);
                if (cfg_dict.contains("vocab_size")) c.vocab_size = nb::cast<uint32_t>(cfg_dict["vocab_size"]);
                if (cfg_dict.contains("n_routed_experts")) c.n_routed_experts = nb::cast<uint32_t>(cfg_dict["n_routed_experts"]);
                if (cfg_dict.contains("topk")) c.topk = nb::cast<uint32_t>(cfg_dict["topk"]);
                if (cfg_dict.contains("score_func")) c.score_func = nb::cast<uint32_t>(cfg_dict["score_func"]);
                if (cfg_dict.contains("norm_topk_prob")) c.norm_topk_prob = nb::cast<bool>(cfg_dict["norm_topk_prob"]);
                if (cfg_dict.contains("gate_temp")) c.gate_temp = nb::cast<float>(cfg_dict["gate_temp"]);
                if (cfg_dict.contains("route_scale")) c.route_scale = nb::cast<float>(cfg_dict["route_scale"]);
                if (cfg_dict.contains("norm_eps")) c.norm_eps = nb::cast<float>(cfg_dict["norm_eps"]);
                if (cfg_dict.contains("hc_eps")) c.hc_eps = nb::cast<float>(cfg_dict["hc_eps"]);
                if (cfg_dict.contains("swiglu_limit")) c.swiglu_limit = nb::cast<float>(cfg_dict["swiglu_limit"]);
                if (cfg_dict.contains("sinkhorn_iters")) c.sinkhorn_iters = nb::cast<uint32_t>(cfg_dict["sinkhorn_iters"]);
                if (cfg_dict.contains("rope_theta")) c.rope_theta = nb::cast<float>(cfg_dict["rope_theta"]);
                if (cfg_dict.contains("compress_rope_theta")) c.compress_rope_theta = nb::cast<float>(cfg_dict["compress_rope_theta"]);
                if (cfg_dict.contains("original_seq_len")) c.original_seq_len = nb::cast<uint32_t>(cfg_dict["original_seq_len"]);
                if (cfg_dict.contains("rope_factor")) c.rope_factor = nb::cast<float>(cfg_dict["rope_factor"]);
                if (cfg_dict.contains("beta_fast")) c.beta_fast = nb::cast<float>(cfg_dict["beta_fast"]);
                if (cfg_dict.contains("beta_slow")) c.beta_slow = nb::cast<float>(cfg_dict["beta_slow"]);
                if (cfg_dict.contains("candidate_source_layer")) c.candidate_source_layer = nb::cast<int32_t>(cfg_dict["candidate_source_layer"]);
                if (cfg_dict.contains("engram_pad_id")) c.engram_pad_id = nb::cast<uint32_t>(cfg_dict["engram_pad_id"]);
                if (cfg_dict.contains("max_rope_pos")) c.max_rope_pos = nb::cast<uint32_t>(cfg_dict["max_rope_pos"]);
                if (cfg_dict.contains("strict_dec1_exact_40l_c4")) {
                    c.strict_dec1_exact_40l_c4 = nb::cast<bool>(cfg_dict["strict_dec1_exact_40l_c4"]);
                }
                if (cfg_dict.contains("moe_scale_portfolio")) {
                    const uint32_t v = nb::cast<uint32_t>(cfg_dict["moe_scale_portfolio"]);
                    if (v > uint32_t(kMoePortfolioC4Exact40L)) {
                        throw std::invalid_argument("Invalid moe_scale_portfolio value: " + std::to_string(v));
                    }
                    c.moe_scale_portfolio = v;
                }
                if (cfg_dict.contains("opt_in_kv_codec")) {
                    const uint32_t v = nb::cast<uint32_t>(cfg_dict["opt_in_kv_codec"]);
                    if (v > uint32_t(kKvCodecTurboLloyd2BitUnbiased)) {
                        throw std::invalid_argument("Invalid opt_in_kv_codec value: " + std::to_string(v));
                    }
                    c.opt_in_kv_codec = static_cast<uint8_t>(v);
                }
                if (cfg_dict.contains("opt_in_idx_codec")) {
                    const uint32_t v = nb::cast<uint32_t>(cfg_dict["opt_in_idx_codec"]);
                    if (v > uint32_t(kIdxCodecTurboLloyd2Bit)) {
                        throw std::invalid_argument("Invalid opt_in_idx_codec value: " + std::to_string(v));
                    }
                    c.opt_in_idx_codec = static_cast<uint8_t>(v);
                }
                if (cfg_dict.contains("opt_in_kv_rot_attn_mode")) {
                    const uint32_t v = nb::cast<uint32_t>(cfg_dict["opt_in_kv_rot_attn_mode"]);
                    if (v > uint32_t(kKvRotAttnB2WoaAbsorbed)) {
                        throw std::invalid_argument("Invalid opt_in_kv_rot_attn_mode value: " + std::to_string(v));
                    }
                    c.opt_in_kv_rot_attn_mode = static_cast<uint8_t>(v);
                }
                if (cfg_dict.contains("opt_in_nondet_moe_combine")) {
                    c.opt_in_nondet_moe_combine = nb::cast<bool>(cfg_dict["opt_in_nondet_moe_combine"]);
                }
                if (cfg_dict.contains("opt_in_ane_late_dense")) {
                    c.opt_in_ane_late_dense = nb::cast<bool>(cfg_dict["opt_in_ane_late_dense"]);
                }
                if (cfg_dict.contains("opt_in_moe_w32_skip")) {
                    c.opt_in_moe_w32_skip = nb::cast<bool>(cfg_dict["opt_in_moe_w32_skip"]);
                }
                if (cfg_dict.contains("opt_in_moe_p11_7b")) {
                    c.opt_in_moe_p11_7b = nb::cast<bool>(cfg_dict["opt_in_moe_p11_7b"]);
                }
                if (cfg_dict.contains("opt_in_moe_p11_h2_lut")) {
                    c.opt_in_moe_p11_h2_lut = nb::cast<bool>(cfg_dict["opt_in_moe_p11_h2_lut"]);
                }
                if (cfg_dict.contains("opt_in_moe_p12_11b_mid")) {
                    c.opt_in_moe_p12_11b_mid = nb::cast<bool>(cfg_dict["opt_in_moe_p12_11b_mid"]);
                }
                if (cfg_dict.contains("opt_in_act_mxfp8_tierb")) {
                    c.opt_in_act_mxfp8_tierb = nb::cast<bool>(cfg_dict["opt_in_act_mxfp8_tierb"]);
                }
                if (cfg_dict.contains("compress_ratios")) {
                    auto v = nb::cast<std::vector<uint32_t>>(cfg_dict["compress_ratios"]);
                    c.compress_ratios.fill(0u);
                    for (size_t i = 0; i < std::min<size_t>(v.size(), kNumLayers); ++i) c.compress_ratios[i] = v[i];
                }
                if (cfg_dict.contains("kv_source_layers")) {
                    auto v = nb::cast<std::vector<uint32_t>>(cfg_dict["kv_source_layers"]);
                    c.is_kv_source.fill(0u);
                    c.kv_src_idx.fill(-1);
                    for (uint32_t l : v) if (l < kNumLayers) c.is_kv_source[l] = 1u;
                    for (uint32_t l = 0; l < c.num_layers; ++l) {
                        if (c.compress_ratios[l] == 0u) continue;
                        int8_t src = -1;
                        for (size_t k = 0; k < v.size(); ++k) if (l >= v[k]) src = static_cast<int8_t>(k);
                        c.kv_src_idx[l] = src;
                    }
                }
                if (cfg_dict.contains("index_source_layers")) {
                    auto v = nb::cast<std::vector<uint32_t>>(cfg_dict["index_source_layers"]);
                    c.is_index_source.fill(0u);
                    for (uint32_t l : v) if (l < kNumLayers) c.is_index_source[l] = 1u;
                }
                if (cfg_dict.contains("engram_layer_ids")) {
                    auto v = nb::cast<std::vector<uint32_t>>(cfg_dict["engram_layer_ids"]);
                    c.engram_table_idx.fill(-1);
                    for (size_t i = 0; i < std::min<size_t>(v.size(), kNumEngramLayers); ++i) {
                        if (v[i] < kNumLayers) c.engram_table_idx[v[i]] = static_cast<int8_t>(i);
                    }
                }
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.configure_topology(c, err);
                }
                if (!ok) throw std::runtime_error(err);
                return true;
            },
            "cfg"_a)
        .def(
            "set_moe_scale_portfolio",
            [](v41::IntegratedForwardEngine& self, uint32_t portfolio) {
                if (portfolio > uint32_t(kMoePortfolioC4Exact40L)) {
                    throw std::invalid_argument("Invalid moe_scale_portfolio value: " + std::to_string(portfolio));
                }
                self.set_moe_scale_portfolio(portfolio);
            },
            "portfolio"_a)
        .def(
            "load_global_weights",
            [](v41::IntegratedForwardEngine& self,
               nb::object embed_bf16, nb::object head_bf16, nb::object final_norm_bf16,
               nb::object engram_token_map, nb::object engram_mults,
               nb::object engram_mods, nb::object engram_offs, uint32_t engram_num_tables) {
                PyBufView b_emb, b_head, b_fn, b_tmap, b_mults, b_mods, b_offs;
                if (!b_emb.acquire(embed_bf16) || !b_head.acquire(head_bf16) || !b_fn.acquire(final_norm_bf16) ||
                    !b_tmap.acquire(engram_token_map) || !b_mults.acquire(engram_mults) ||
                    !b_mods.acquire(engram_mods) || !b_offs.acquire(engram_offs)) {
                    throw std::runtime_error("load_global_weights: buffer protocol acquisition failed");
                }
                const auto& topo = self.topology();
                const size_t V = static_cast<size_t>(topo.vocab_size);
                auto req_bytes = [](const PyBufView& bv, size_t min_bytes, const char* name) {
                    if (bv.ptr() == nullptr || bv.nbytes() < min_bytes) {
                        throw std::invalid_argument(
                            std::string("load_global_weights: ") + name + " buffer too small (got " +
                            std::to_string(bv.nbytes()) + " B, need >= " + std::to_string(min_bytes) + " B)");
                    }
                };
                req_bytes(b_emb, V * size_t(kDim) * sizeof(uint16_t), "embed_bf16");
                req_bytes(b_head, V * size_t(kDim) * sizeof(uint16_t), "head_bf16");
                req_bytes(b_fn, size_t(kDim) * sizeof(uint16_t), "final_norm_bf16");
                if (engram_num_tables > 0u &&
                    (b_tmap.ptr() || b_mults.ptr() || b_mods.ptr() || b_offs.ptr())) {
                    const size_t nt = std::min<size_t>(engram_num_tables, kNumEngramLayers);
                    req_bytes(b_tmap, V * sizeof(uint32_t), "engram_token_map");
                    req_bytes(b_mults, nt * 4u * sizeof(uint64_t), "engram_mults");
                    req_bytes(b_mods, nt * size_t(kEngramTotalHeads) * sizeof(uint32_t), "engram_mods");
                    req_bytes(b_offs, nt * size_t(kEngramTotalHeads) * sizeof(uint32_t), "engram_offs");
                }
                v41::HostGlobalWeightsView gv{};
                gv.embed_bf16 = reinterpret_cast<const uint16_t*>(b_emb.ptr());
                gv.head_bf16 = reinterpret_cast<const uint16_t*>(b_head.ptr());
                gv.final_norm_bf16 = reinterpret_cast<const uint16_t*>(b_fn.ptr());
                gv.engram_token_map = reinterpret_cast<const uint32_t*>(b_tmap.ptr());
                gv.engram_mults = reinterpret_cast<const uint64_t*>(b_mults.ptr());
                gv.engram_mods = reinterpret_cast<const uint32_t*>(b_mods.ptr());
                gv.engram_offs = reinterpret_cast<const uint32_t*>(b_offs.ptr());
                gv.engram_num_tables = engram_num_tables;
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.load_global_weights(gv, err);
                }
                if (!ok) throw std::runtime_error(err);
                return true;
            },
            "embed_bf16"_a, "head_bf16"_a, "final_norm_bf16"_a,
            "engram_token_map"_a = nb::none(), "engram_mults"_a = nb::none(),
            "engram_mods"_a = nb::none(), "engram_offs"_a = nb::none(),
            "engram_num_tables"_a = 0u)
        .def(
            "load_host_engram_table",
            [](v41::IntegratedForwardEngine& self, uint32_t table_idx,
               nb::object weight_fp8, nb::object scales_u8, uint64_t num_rows, bool promote_to_ram_ecf4) {
                PyBufView bw, bs;
                if (!bw.acquire(weight_fp8) || !bs.acquire(scales_u8)) {
                    throw std::runtime_error("load_host_engram_table: buffer acquisition failed");
                }
                if (num_rows == 0u || num_rows > (std::numeric_limits<size_t>::max() / size_t(kEngramHeadDim))) {
                    throw std::invalid_argument("load_host_engram_table: invalid num_rows");
                }
                const size_t min_w = static_cast<size_t>(num_rows) * size_t(kEngramHeadDim);
                const size_t min_s = static_cast<size_t>(num_rows) * size_t(kEngramHeadDim / 32u);
                if (bw.ptr() == nullptr || bw.nbytes() < min_w) {
                    throw std::invalid_argument(
                        "load_host_engram_table: weight_fp8 buffer too small (got " +
                        std::to_string(bw.nbytes()) + " B, need >= " + std::to_string(min_w) + " B)");
                }
                if (bs.ptr() == nullptr || bs.nbytes() < min_s) {
                    throw std::invalid_argument(
                        "load_host_engram_table: scales_u8 buffer too small (got " +
                        std::to_string(bs.nbytes()) + " B, need >= " + std::to_string(min_s) + " B)");
                }
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.load_host_engram_table(
                        table_idx,
                        reinterpret_cast<const uint8_t*>(bw.ptr()),
                        reinterpret_cast<const uint8_t*>(bs.ptr()),
                        num_rows, promote_to_ram_ecf4, err);
                }
                if (!ok) throw std::runtime_error(err);
                return true;
            },
            "table_idx"_a, "weight_fp8"_a, "scales_u8"_a, "num_rows"_a, "promote_to_ram_ecf4"_a = false)
        .def(
            "load_layer_weights",
            [](v41::IntegratedForwardEngine& self, uint32_t layer_idx, const nb::dict& d) {
                const auto& topo = self.topology();
                const size_t E = static_cast<size_t>(topo.n_routed_experts);
                std::vector<std::unique_ptr<PyBufView>> pins;
                auto get_ptr = [&](const char* key, size_t min_bytes) -> const void* {
                    if (!d.contains(key)) return nullptr;
                    nb::object obj = d[key];
                    if (obj.is_none()) return nullptr;
                    auto pv = std::make_unique<PyBufView>();
                    if (!pv->acquire(obj)) {
                        throw std::runtime_error(std::string("load_layer_weights: invalid buffer for ") + key);
                    }
                    if (pv->nbytes() < min_bytes) {
                        throw std::invalid_argument(
                            std::string("load_layer_weights: ") + key + " buffer too small (got " +
                            std::to_string(pv->nbytes()) + " B, need >= " + std::to_string(min_bytes) + " B)");
                    }
                    const void* p = pv->ptr();
                    pins.push_back(std::move(pv));
                    return p;
                };
                auto get_bool = [&](const char* key, bool def_v) -> bool {
                    return d.contains(key) ? nb::cast<bool>(d[key]) : def_v;
                };
                auto mxfp8_w_bytes = [](uint32_t N, uint32_t K) -> size_t {
                    return size_t(N) * size_t(K / 4u) * sizeof(uint32_t);
                };
                auto mxfp8_s_bytes = [](uint32_t N, uint32_t K, bool is_2d) -> size_t {
                    return size_t(is_2d ? ((N + 31u) / 32u) : N) * size_t(K / 32u);
                };
                v41::HostLayerWeightsView lv{};
                lv.layer_idx = layer_idx;
                lv.wq_a_s_is_2d = get_bool("wq_a_s_is_2d", true);
                lv.wq_a_w = reinterpret_cast<const uint32_t*>(get_ptr("wq_a_w", mxfp8_w_bytes(kQLoraRank, kDim)));
                lv.wq_a_s = reinterpret_cast<const uint8_t*>(get_ptr("wq_a_s", mxfp8_s_bytes(kQLoraRank, kDim, lv.wq_a_s_is_2d)));
                lv.wkv_s_is_2d = get_bool("wkv_s_is_2d", true);
                lv.wkv_w = reinterpret_cast<const uint32_t*>(get_ptr("wkv_w", mxfp8_w_bytes(kHeadDim, kDim)));
                lv.wkv_s = reinterpret_cast<const uint8_t*>(get_ptr("wkv_s", mxfp8_s_bytes(kHeadDim, kDim, lv.wkv_s_is_2d)));
                lv.wq_b_s_is_2d = get_bool("wq_b_s_is_2d", true);
                lv.wq_b_w = reinterpret_cast<const uint32_t*>(get_ptr("wq_b_w", mxfp8_w_bytes(kNumHeads * kHeadDim, kQLoraRank)));
                lv.wq_b_s = reinterpret_cast<const uint8_t*>(get_ptr("wq_b_s", mxfp8_s_bytes(kNumHeads * kHeadDim, kQLoraRank, lv.wq_b_s_is_2d)));
                constexpr uint32_t kWoAN = kOGroups * kOLoraRank;
                constexpr uint32_t kWoAK = (kNumHeads / kOGroups) * kHeadDim;
                lv.wo_a_s_is_2d = get_bool("wo_a_s_is_2d", true);
                lv.wo_a_w = reinterpret_cast<const uint32_t*>(get_ptr("wo_a_w", mxfp8_w_bytes(kWoAN, kWoAK)));
                lv.wo_a_s = reinterpret_cast<const uint8_t*>(get_ptr("wo_a_s", mxfp8_s_bytes(kWoAN, kWoAK, lv.wo_a_s_is_2d)));
                lv.wo_a_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("wo_a_bf16", size_t(kWoAN) * size_t(kWoAK) * sizeof(uint16_t)));
                lv.wo_b_s_is_2d = get_bool("wo_b_s_is_2d", true);
                lv.wo_b_w = reinterpret_cast<const uint32_t*>(get_ptr("wo_b_w", mxfp8_w_bytes(kDim, kWoAN)));
                lv.wo_b_s = reinterpret_cast<const uint8_t*>(get_ptr("wo_b_s", mxfp8_s_bytes(kDim, kWoAN, lv.wo_b_s_is_2d)));
                lv.q_norm_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("q_norm_bf16", size_t(kQLoraRank) * sizeof(uint16_t)));
                lv.kv_norm_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("kv_norm_bf16", size_t(kHeadDim) * sizeof(uint16_t)));
                lv.attn_sinks_fp32 = reinterpret_cast<const float*>(get_ptr("attn_sinks_fp32", size_t(kNumHeads) * sizeof(float)));
                lv.attn_norm_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("attn_norm_bf16", size_t(kDim) * sizeof(uint16_t)));
                lv.ffn_norm_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("ffn_norm_bf16", size_t(kDim) * sizeof(uint16_t)));
                lv.hc_attn_fn_fp32 = reinterpret_cast<const float*>(get_ptr("hc_attn_fn_fp32", size_t(24u) * size_t(kHcMult * kDim) * sizeof(float)));
                lv.hc_attn_base_fp32 = reinterpret_cast<const float*>(get_ptr("hc_attn_base_fp32", size_t(24u) * sizeof(float)));
                lv.hc_attn_scale_fp32 = reinterpret_cast<const float*>(get_ptr("hc_attn_scale_fp32", size_t(3u) * sizeof(float)));
                lv.hc_ffn_fn_fp32 = reinterpret_cast<const float*>(get_ptr("hc_ffn_fn_fp32", size_t(24u) * size_t(kHcMult * kDim) * sizeof(float)));
                lv.hc_ffn_base_fp32 = reinterpret_cast<const float*>(get_ptr("hc_ffn_base_fp32", size_t(24u) * sizeof(float)));
                lv.hc_ffn_scale_fp32 = reinterpret_cast<const float*>(get_ptr("hc_ffn_scale_fp32", size_t(3u) * sizeof(float)));
                if (d.contains("gate_weight_bf16")) {
                    lv.gate_weight_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("gate_weight_bf16", E * size_t(kDim) * sizeof(uint16_t)));
                } else {
                    lv.gate_weight_fp32 = reinterpret_cast<const float*>(get_ptr("gate_weight_fp32", E * size_t(kDim) * sizeof(float)));
                }
                lv.gate_bias_fp32 = reinterpret_cast<const float*>(get_ptr("gate_bias_fp32", E * sizeof(float)));
                lv.gate_bias_vl_fp32 = reinterpret_cast<const float*>(get_ptr("gate_bias_vl_fp32", E * sizeof(float)));
                lv.experts_w1_u32 = reinterpret_cast<const uint32_t*>(get_ptr("experts_w1_u32", E * size_t(kMoeInter) * size_t(kDim / 2u)));
                lv.experts_w1_s = reinterpret_cast<const uint8_t*>(get_ptr("experts_w1_s", E * size_t(kMoeInter) * size_t(kDim / 32u)));
                lv.experts_w3_u32 = reinterpret_cast<const uint32_t*>(get_ptr("experts_w3_u32", E * size_t(kMoeInter) * size_t(kDim / 2u)));
                lv.experts_w3_s = reinterpret_cast<const uint8_t*>(get_ptr("experts_w3_s", E * size_t(kMoeInter) * size_t(kDim / 32u)));
                lv.experts_w2_u32 = reinterpret_cast<const uint32_t*>(get_ptr("experts_w2_u32", E * size_t(kDim) * size_t(kMoeInter / 2u)));
                lv.experts_w2_s = reinterpret_cast<const uint8_t*>(get_ptr("experts_w2_s", E * size_t(kDim) * size_t(kMoeInter / 32u)));
                lv.shared_w1_s_is_2d = get_bool("shared_w1_s_is_2d", true);
                lv.shared_w1_w = reinterpret_cast<const uint32_t*>(get_ptr("shared_w1_w", mxfp8_w_bytes(kMoeInter, kDim)));
                lv.shared_w1_s = reinterpret_cast<const uint8_t*>(get_ptr("shared_w1_s", mxfp8_s_bytes(kMoeInter, kDim, lv.shared_w1_s_is_2d)));
                lv.shared_w3_s_is_2d = get_bool("shared_w3_s_is_2d", true);
                lv.shared_w3_w = reinterpret_cast<const uint32_t*>(get_ptr("shared_w3_w", mxfp8_w_bytes(kMoeInter, kDim)));
                lv.shared_w3_s = reinterpret_cast<const uint8_t*>(get_ptr("shared_w3_s", mxfp8_s_bytes(kMoeInter, kDim, lv.shared_w3_s_is_2d)));
                lv.shared_w2_s_is_2d = get_bool("shared_w2_s_is_2d", true);
                lv.shared_w2_w = reinterpret_cast<const uint32_t*>(get_ptr("shared_w2_w", mxfp8_w_bytes(kDim, kMoeInter)));
                lv.shared_w2_s = reinterpret_cast<const uint8_t*>(get_ptr("shared_w2_s", mxfp8_s_bytes(kDim, kMoeInter, lv.shared_w2_s_is_2d)));
                lv.comp_wkv_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("comp_wkv_bf16", size_t(kHeadDim) * size_t(kDim) * sizeof(uint16_t)));
                lv.comp_wgate_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("comp_wgate_bf16", size_t(kHeadDim) * size_t(kDim) * sizeof(uint16_t)));
                lv.comp_norm_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("comp_norm_bf16", size_t(kHeadDim) * sizeof(uint16_t)));
                lv.idx_wq_b_s_is_2d = get_bool("idx_wq_b_s_is_2d", true);
                lv.idx_wq_b_w = reinterpret_cast<const uint32_t*>(get_ptr("idx_wq_b_w", mxfp8_w_bytes(kIdxHeads * kIdxHeadDim, kQLoraRank)));
                lv.idx_wq_b_s = reinterpret_cast<const uint8_t*>(get_ptr("idx_wq_b_s", mxfp8_s_bytes(kIdxHeads * kIdxHeadDim, kQLoraRank, lv.idx_wq_b_s_is_2d)));
                lv.idx_wk_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("idx_wk_bf16", size_t(kIdxHeadDim) * size_t(kHeadDim) * sizeof(uint16_t)));
                lv.idx_k_norm_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("idx_k_norm_bf16", size_t(kIdxHeadDim) * sizeof(uint16_t)));
                lv.idx_weights_proj_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("idx_weights_proj_bf16", size_t(kIdxHeads) * size_t(kDim) * sizeof(uint16_t)));
                constexpr uint32_t kEngIn = kEngramTotalHeads * kEngramHeadDim;
                constexpr uint32_t kEngOut = kDim * (kHcMult + 1u);
                lv.engram_wkv_s_is_2d = get_bool("engram_wkv_s_is_2d", true);
                lv.engram_wkv_w = reinterpret_cast<const uint32_t*>(get_ptr("engram_wkv_w", mxfp8_w_bytes(kEngOut, kEngIn)));
                lv.engram_wkv_s = reinterpret_cast<const uint8_t*>(get_ptr("engram_wkv_s", mxfp8_s_bytes(kEngOut, kEngIn, lv.engram_wkv_s_is_2d)));
                lv.engram_q_weight_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("engram_q_weight_bf16", size_t(kHcMult) * size_t(kDim) * sizeof(uint16_t)));
                lv.engram_k_weight_bf16 = reinterpret_cast<const uint16_t*>(get_ptr("engram_k_weight_bf16", size_t(kHcMult) * size_t(kDim) * sizeof(uint16_t)));
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.load_layer_weights(lv, err);
                }
                if (!ok) throw std::runtime_error(err);
                return true;
            },
            "layer_idx"_a, "tensors"_a)
        .def(
            "set_engram_hash_tables",
            [](v41::IntegratedForwardEngine& self,
               nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> token_map,
               uint32_t vocab_size,
               nb::ndarray<const uint64_t, nb::c_contig, nb::device::cpu> mults,
               nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> mods,
               nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> offs,
               uint32_t num_tables) {
                if (vocab_size == 0u || token_map.size() < size_t(vocab_size)) {
                    throw std::invalid_argument(
                        "set_engram_hash_tables: token_map size " + std::to_string(token_map.size()) +
                        " < vocab_size " + std::to_string(vocab_size));
                }
                if (num_tables == 0u) {
                    throw std::invalid_argument("set_engram_hash_tables: num_tables must be >= 1");
                }
                const size_t need_mults = size_t(num_tables) * 4u;
                const size_t need_table_entries = size_t(num_tables) * 24u;
                if (mults.size() < need_mults) {
                    throw std::invalid_argument(
                        "set_engram_hash_tables: mults size " + std::to_string(mults.size()) +
                        " < " + std::to_string(need_mults));
                }
                if (mods.size() < need_table_entries || offs.size() < need_table_entries) {
                    throw std::invalid_argument(
                        "set_engram_hash_tables: mods/offs size (" + std::to_string(mods.size()) + ", " +
                        std::to_string(offs.size()) + ") < " + std::to_string(need_table_entries));
                }
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.set_engram_hash_tables(
                        token_map.data(), vocab_size,
                        mults.data(), mods.data(), offs.data(),
                        num_tables, err);
                }
                if (!ok) throw std::runtime_error(err);
                return true;
            },
            "token_map"_a, "vocab_size"_a, "mults"_a, "mods"_a, "offs"_a, "num_tables"_a)
        .def(
            "finalize_loaded_weights",
            [](v41::IntegratedForwardEngine& self) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.finalize_loaded_weights(err);
                }
                if (!ok) throw std::runtime_error(err);
                return true;
            })
        .def(
            "load_checkpoint_option_a",
            [](v41::IntegratedForwardEngine& self, const std::string& model_dir,
               bool promote_engram_to_ram, uint32_t max_layers,
               bool strict_dec1_exact_40l_c4,
               bool opt_in_moe_p11_7b,
               bool opt_in_moe_p12_11b_mid,
               bool opt_in_moe_p11_h2_lut) {
                v41::CheckpointLoadResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.load_checkpoint_option_a(
                        model_dir, promote_engram_to_ram, max_layers, strict_dec1_exact_40l_c4,
                        opt_in_moe_p11_7b, opt_in_moe_p12_11b_mid, opt_in_moe_p11_h2_lut);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["layers_loaded"] = r.layers_loaded;
                d["shards_read"] = r.shards_read;
                d["mtp_tensors_skipped"] = r.mtp_tensors_skipped;
                d["c4_layers"] = r.c4_layers;
                d["b2_layers"] = r.b2_layers;
                d["engram_disk_tables_opened"] = r.engram_disk_tables_opened;
                d["total_resident_bytes"] = r.total_resident_bytes;
                d["arena_active_sets"] = r.arena_active_sets;
                d["elapsed_ms"] = r.elapsed_ms;
                return d;
            },
            "model_dir"_a, "promote_engram_to_ram"_a = true,
            "max_layers"_a = kNumLayers, "strict_dec1_exact_40l_c4"_a = false,
            "opt_in_moe_p11_7b"_a = false, "opt_in_moe_p12_11b_mid"_a = false,
            "opt_in_moe_p11_h2_lut"_a = false)
        .def(
            "configure_dense_mxfp6_e2m3",
            [](v41::IntegratedForwardEngine& self, bool enabled, uint32_t mode, bool reuse_s_orig) {
                std::string err;
                if (!self.configure_dense_mxfp6_e2m3(enabled, mode, reuse_s_orig, &err)) {
                    throw std::runtime_error(err.empty() ? "configure_dense_mxfp6_e2m3 failed" : err);
                }
                return true;
            },
            "enabled"_a = false, "mode"_a = 0u, "reuse_s_orig"_a = false)
        .def("allocate_slot", [](v41::IntegratedForwardEngine& self) {
            nb::gil_scoped_release release;
            return self.allocate_slot();
        })
        .def("runtime_max_slots", [](const v41::IntegratedForwardEngine& self) {
            return self.runtime_max_slots();
        })
        .def("resize_max_slots", [](v41::IntegratedForwardEngine& self, uint32_t target_slots) {
            nb::gil_scoped_release release;
            std::string err;
            if (!self.resize_max_slots(target_slots, err)) {
                throw std::runtime_error(err.empty() ? "resize_max_slots failed" : err);
            }
            return true;
        }, "target_slots"_a)
        .def("free_slot", [](v41::IntegratedForwardEngine& self, uint16_t slot_id) {
            nb::gil_scoped_release release;
            return self.free_slot(slot_id);
        }, "slot_id"_a)
        .def("reset_slot", [](v41::IntegratedForwardEngine& self, uint16_t slot_id) {
            nb::gil_scoped_release release;
            return self.reset_slot(slot_id);
        }, "slot_id"_a)
        .def("get_slot_pos", [](const v41::IntegratedForwardEngine& self, uint16_t slot_id) {
            nb::gil_scoped_release release;
            return self.get_slot_pos(slot_id);
        }, "slot_id"_a)
        .def("set_slot_pos", [](v41::IntegratedForwardEngine& self, uint16_t slot_id, int32_t pos) {
            nb::gil_scoped_release release;
            self.set_slot_pos(slot_id, pos);
        }, "slot_id"_a, "pos"_a)
        .def(
            "export_slot_state",
            [](v41::IntegratedForwardEngine& self,
               uint16_t slot_id,
               nb::object row_start_by_src,
               nb::object row_end_by_src) {
                std::array<int64_t, kNumKvSrcLayers> rs{};
                std::array<int64_t, kNumKvSrcLayers> re{};
                const int64_t* rs_ptr = nullptr;
                const int64_t* re_ptr = nullptr;
                if (!row_start_by_src.is_none()) {
                    auto v = nb::cast<std::vector<int64_t>>(row_start_by_src);
                    if (v.size() != kNumKvSrcLayers) {
                        throw std::invalid_argument("export_slot_state: row_start_by_src must have length 4");
                    }
                    for (size_t i = 0; i < kNumKvSrcLayers; ++i) rs[i] = v[i];
                    rs_ptr = rs.data();
                }
                if (!row_end_by_src.is_none()) {
                    auto v = nb::cast<std::vector<int64_t>>(row_end_by_src);
                    if (v.size() != kNumKvSrcLayers) {
                        throw std::invalid_argument("export_slot_state: row_end_by_src must have length 4");
                    }
                    for (size_t i = 0; i < kNumKvSrcLayers; ++i) re[i] = v[i];
                    re_ptr = re.data();
                }

                v41::SlotStateExportResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.export_slot_state(slot_id, rs_ptr, re_ptr);
                }

                auto wrap_u8 = [](std::vector<uint8_t>&& vec_in, size_t ndim, const size_t* shape) {
                    auto vec = std::make_unique<std::vector<uint8_t>>(std::move(vec_in));
                    if (vec->empty()) vec->reserve(1u);
                    uint8_t* p = vec->data();
                    nb::capsule owner(vec.get(), [](void* ptr) noexcept {
                        delete static_cast<std::vector<uint8_t>*>(ptr);
                    });
                    vec.release();
                    return nb::ndarray<nb::numpy, uint8_t, nb::c_contig>(p, ndim, shape, owner);
                };
                auto wrap_f32 = [](std::vector<float>&& vec_in, size_t ndim, const size_t* shape) {
                    auto vec = std::make_unique<std::vector<float>>(std::move(vec_in));
                    if (vec->empty()) vec->reserve(1u);
                    float* p = vec->data();
                    nb::capsule owner(vec.get(), [](void* ptr) noexcept {
                        delete static_cast<std::vector<float>*>(ptr);
                    });
                    vec.release();
                    return nb::ndarray<nb::numpy, float, nb::c_contig>(p, ndim, shape, owner);
                };
                auto wrap_i64 = [](const std::array<int64_t, kEngramHistoryDepth>& arr_in) {
                    auto vec = std::make_unique<std::vector<int64_t>>(arr_in.begin(), arr_in.end());
                    int64_t* p = vec->data();
                    nb::capsule owner(vec.get(), [](void* ptr) noexcept {
                        delete static_cast<std::vector<int64_t>*>(ptr);
                    });
                    vec.release();
                    const size_t shape[1] = {kEngramHistoryDepth};
                    return nb::ndarray<nb::numpy, int64_t, nb::c_contig>(p, 1, shape, owner);
                };

                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["slot_pos"] = r.slot_pos;
                if (r.ok) {
                    const size_t wr_shape[3] = {kNumLayers, static_cast<size_t>(r.win_len), kWinRowBytes};
                    d["win_ring"] = wrap_u8(std::move(r.win_ring), 3, wr_shape);

                    nb::list kv_list, idx_list, pid_list;
                    for (uint32_t s = 0u; s < kNumKvSrcLayers; ++s) {
                        const size_t kv_sh[2] = {static_cast<size_t>(r.kv_row_counts[s]), kCompRowBytes};
                        const size_t ix_sh[2] = {static_cast<size_t>(r.kv_row_counts[s]), kIdxRowBytes};
                        kv_list.append(wrap_u8(std::move(r.kv_rows[s]), 2, kv_sh));
                        idx_list.append(wrap_u8(std::move(r.idx_rows[s]), 2, ix_sh));
                        pid_list.append(r.page_ids[s]);
                    }
                    d["kv_rows"] = kv_list;
                    d["idx_rows"] = idx_list;

                    const size_t p_shape[3] = {kNumRatio2SrcLayers, static_cast<size_t>(r.partial_rows), kHeadDim};
                    d["partial_kv"] = wrap_f32(std::move(r.partial_kv), 3, p_shape);
                    d["partial_gate"] = wrap_f32(std::move(r.partial_gate), 3, p_shape);
                    d["engram_hist"] = wrap_i64(r.engram_hist);
                    d["page_ids"] = pid_list;
                }
                return d;
            },
            "slot_id"_a,
            "row_start_by_src"_a = nb::none(),
            "row_end_by_src"_a = nb::none())
        .def(
            "import_slot_state",
            [](v41::IntegratedForwardEngine& self,
               uint16_t slot_id,
               uint32_t token_count,
               nb::object win_ring,
               nb::object kv_rows,
               nb::object idx_rows,
               nb::object partial_kv,
               nb::object partial_gate,
               nb::object engram_hist) {
                nb::dict d;
                PyBufView b_wr, b_pkv, b_pgt, b_eh;
                std::array<PyBufView, kNumKvSrcLayers> b_kv, b_idx;
                std::vector<int64_t> eh_fallback;

                if (!b_wr.acquire(win_ring)) {
                    d["ok"] = false;
                    d["error"] = "import_slot_state: failed acquiring buffer for win_ring";
                    return d;
                }
                if (!b_pkv.acquire(partial_kv) || !b_pgt.acquire(partial_gate)) {
                    d["ok"] = false;
                    d["error"] = "import_slot_state: failed acquiring buffer for partial_kv/partial_gate";
                    return d;
                }
                if (!b_pkv.is_f32_or_raw_bytes() || !b_pgt.is_f32_or_raw_bytes()) {
                    d["ok"] = false;
                    d["error"] = "import_slot_state: partial_kv/partial_gate must be float32 (or raw uint8 bytes)";
                    return d;
                }
                if ((b_pkv.nbytes() % sizeof(float)) != 0u || (b_pgt.nbytes() % sizeof(float)) != 0u) {
                    d["ok"] = false;
                    d["error"] = "import_slot_state: partial_kv/partial_gate byte size not a multiple of 4";
                    return d;
                }

                nb::sequence kv_seq = nb::cast<nb::sequence>(kv_rows);
                nb::sequence idx_seq = nb::cast<nb::sequence>(idx_rows);
                if (nb::len(kv_seq) != kNumKvSrcLayers || nb::len(idx_seq) != kNumKvSrcLayers) {
                    d["ok"] = false;
                    d["error"] = "import_slot_state: kv_rows and idx_rows must each have 4 elements";
                    return d;
                }

                v41::SlotStateImportView iv{};
                iv.token_count = token_count;
                iv.win_ring_ptr = reinterpret_cast<const uint8_t*>(b_wr.ptr());
                iv.win_ring_bytes = b_wr.nbytes();
                for (uint32_t s = 0u; s < kNumKvSrcLayers; ++s) {
                    if (!b_kv[s].acquire(kv_seq[s]) || !b_idx[s].acquire(idx_seq[s])) {
                        d["ok"] = false;
                        d["error"] = "import_slot_state: failed acquiring kv_rows/idx_rows buffer for src " + std::to_string(s);
                        return d;
                    }
                    iv.kv_rows_ptr[s] = reinterpret_cast<const uint8_t*>(b_kv[s].ptr());
                    iv.kv_rows_bytes[s] = b_kv[s].nbytes();
                    iv.idx_rows_ptr[s] = reinterpret_cast<const uint8_t*>(b_idx[s].ptr());
                    iv.idx_rows_bytes[s] = b_idx[s].nbytes();
                }
                iv.partial_kv_ptr = reinterpret_cast<const float*>(b_pkv.ptr());
                iv.partial_kv_floats = b_pkv.nbytes() / sizeof(float);
                iv.partial_gate_ptr = reinterpret_cast<const float*>(b_pgt.ptr());
                iv.partial_gate_floats = b_pgt.nbytes() / sizeof(float);

                if (!engram_hist.is_none()) {
                    if (b_eh.acquire(engram_hist)) {
                        if (!b_eh.is_int64_buffer()) {
                            d["ok"] = false;
                            d["error"] = std::string("import_slot_state: engram_hist buffer must be int64 (got format='") +
                                         (b_eh.format() ? b_eh.format() : "null") + "', itemsize=" +
                                         std::to_string(b_eh.itemsize()) + ")";
                            return d;
                        }
                        if (b_eh.nbytes() != kEngramHistoryDepth * sizeof(int64_t)) {
                            d["ok"] = false;
                            d["error"] = "import_slot_state: engram_hist must have exactly 3 int64 elements";
                            return d;
                        }
                        iv.engram_hist_ptr = reinterpret_cast<const int64_t*>(b_eh.ptr());
                        iv.engram_hist_count = kEngramHistoryDepth;
                    } else {
                        eh_fallback = nb::cast<std::vector<int64_t>>(engram_hist);
                        iv.engram_hist_ptr = eh_fallback.data();
                        iv.engram_hist_count = eh_fallback.size();
                    }
                }

                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.import_slot_state(slot_id, iv, err);
                }
                d["ok"] = ok;
                d["error"] = err;
                return d;
            },
            "slot_id"_a,
            "token_count"_a,
            "win_ring"_a,
            "kv_rows"_a,
            "idx_rows"_a,
            "partial_kv"_a = nb::none(),
            "partial_gate"_a = nb::none(),
            "engram_hist"_a = nb::none())
        .def(
            "fork_slot_cow",
            [](v41::IntegratedForwardEngine& self,
               uint16_t src_slot,
               uint16_t dst_slot,
               uint32_t seq_len) {
                v41::SlotCowForkResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.fork_slot_cow(src_slot, dst_slot, seq_len);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["shared_pages"] = r.shared_pages;
                d["cloned_trailing_pages"] = r.cloned_trailing_pages;
                d["restored_odd_partials"] = r.restored_odd_partials;
                d["error"] = r.error;
                return d;
            },
            "src_slot"_a, "dst_slot"_a, "seq_len"_a)
        .def(
            "embed_gather",
            [extract_i32_vec](v41::IntegratedForwardEngine& self, nb::object input_ids_obj) {
                std::vector<int32_t> input_ids = extract_i32_vec(input_ids_obj, "input_ids");
                v41::IntegratedEmbedResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.embed_gather(input_ids);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                if (r.ok) {
                    const size_t shape[2] = {static_cast<size_t>(r.rows), static_cast<size_t>(r.cols)};
                    auto vec = std::make_unique<std::vector<uint16_t>>(std::move(r.embed_bf16));
                    if (vec->empty()) vec->reserve(1u);
                    uint16_t* data_ptr = vec->data();
                    nb::capsule owner(vec.get(), [](void* p) noexcept {
                        delete static_cast<std::vector<uint16_t>*>(p);
                    });
                    vec.release();
                    d["output_array"] = nb::ndarray<nb::numpy, uint16_t, nb::c_contig>(
                        data_ptr, 2, shape, owner);
                }
                return d;
            },
            "input_ids"_a)
        .def(
            "keep_warm_q4",
            [](v41::IntegratedForwardEngine& self) {
                nb::gil_scoped_release release;
                return self.keep_warm_q4();
            })
        .def(
            "project_lm_head",
            [](v41::IntegratedForwardEngine& self, nb::object hidden_u16_obj) {
                std::vector<uint16_t> owned_copy;
                const uint16_t* h_ptr = nullptr;
                uint32_t num_rows = 0u;

                nb::ndarray<const uint16_t, nb::c_contig, nb::device::cpu> arr;
                if (nb::try_cast<nb::ndarray<const uint16_t, nb::c_contig, nb::device::cpu>>(
                        hidden_u16_obj, arr)) {
                    if (arr.ndim() != 2u || arr.shape(1) != kDim) {
                        throw std::invalid_argument(
                            "project_lm_head: expected 2D contiguous uint16 array of shape [num_rows, 5120]");
                    }
                    if (arr.shape(0) > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                        throw std::invalid_argument("project_lm_head: num_rows exceeds uint32_t max");
                    }
                    num_rows = static_cast<uint32_t>(arr.shape(0));
                    h_ptr = arr.data();
                } else {
                    PyBufView bv;
                    if (!bv.acquire(hidden_u16_obj) ||
                        !bv.is_bf16_u16_or_raw_bytes() ||
                        (bv.nbytes() % (size_t(kDim) * sizeof(uint16_t))) != 0u) {
                        throw std::invalid_argument(
                            std::string("project_lm_head: expected contiguous 2D uint16 ndarray [num_rows, 5120] or raw BF16 bytes (got format='") +
                            (bv.format() ? bv.format() : "null") + "', itemsize=" +
                            std::to_string(bv.itemsize()) + ")");
                    }
                    const size_t n_u16 = bv.nbytes() / sizeof(uint16_t);
                    const size_t rows = n_u16 / size_t(kDim);
                    if (rows > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                        throw std::invalid_argument("project_lm_head: num_rows exceeds uint32_t max");
                    }
                    num_rows = static_cast<uint32_t>(rows);
                    if (n_u16 > 0u && bv.ptr() != nullptr) {
                        const auto* p = reinterpret_cast<const uint16_t*>(bv.ptr());
                        owned_copy.assign(p, p + n_u16);
                        h_ptr = owned_copy.data();
                    }
                }

                std::vector<float> logits_fp32;
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.project_lm_head(h_ptr, num_rows, logits_fp32, err);
                }
                nb::dict d;
                d["ok"] = ok;
                d["error"] = err;
                if (ok) {
                    const uint32_t vocab = self.topology().vocab_size;
                    const size_t shape[2] = {
                        static_cast<size_t>(num_rows),
                        static_cast<size_t>(vocab)
                    };
                    auto vec = std::make_unique<std::vector<float>>(std::move(logits_fp32));
                    if (vec->empty()) vec->reserve(1u);
                    float* data_ptr = vec->data();
                    nb::capsule owner(vec.get(), [](void* p) noexcept {
                        delete static_cast<std::vector<float>*>(p);
                    });
                    vec.release();
                    d["logits_array"] = nb::ndarray<nb::numpy, float, nb::c_contig>(
                        data_ptr, 2, shape, owner);
                }
                return d;
            },
            "hidden_u16_2d"_a)
        .def(
            "rollback_slot_verify",
            [extract_i32_vec](
                v41::IntegratedForwardEngine& self,
                uint16_t slot_id,
                uint32_t accepted,
                uint32_t num_drafts,
                nb::object accepted_tokens_obj) {
                std::vector<int32_t> accepted_tokens =
                    extract_i32_vec(accepted_tokens_obj, "accepted_tokens");
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.rollback_slot_verify(slot_id, accepted, num_drafts, accepted_tokens, err);
                }
                nb::dict d;
                d["ok"] = ok;
                d["error"] = err;
                return d;
            },
            "slot_id"_a,
            "accepted"_a,
            "num_drafts"_a,
            "accepted_tokens"_a)
        .def(
            "forward_step",
            [extract_i32_vec, extract_u8_vec, extract_u16_vec, extract_u32_vec](
               v41::IntegratedForwardEngine& self,
               nb::object input_ids_obj,
               bool is_prefill,
               bool skip_logits,
               bool last_token_only,
               nb::object active_slots_obj,
               nb::object image_mask_obj,
               nb::object seq_lens_obj,
               nb::object seq_start_pos_obj,
               nb::object seq_slot_ids_obj,
               nb::object emit_logit_mask_obj,
               nb::object inputs_embeds_bf16_obj,
               bool capture_dspark_taps,
               nb::object capture_layer_ids_obj,
               bool save_verify_state,
               bool is_verify,
               bool fused_argmax_lse,
               bool transactional_verify,
               nb::object tree_anc_masks_obj,
               nb::object tree_depths_obj,
               nb::object tree_parents_obj,
               uint32_t ced_tail_mode,
               uint32_t ced_total_prompt_len,
               uint32_t ced_tail_override,
               bool ced_forbid_skip_for_prefix_snapshot,
               std::optional<bool> opt_in_moe_k5_unnorm,
               std::optional<bool> opt_in_moe_k5_specdec,
               bool opt_in_nondet_moe_combine,
               bool opt_in_ane_late_dense,
               bool echo,
               bool ced_exact_invariance,
               bool allow_t0_k32_shortlist,
               float sampling_temperature,
               float sampling_top_p,
               float sampling_min_p,
               uint32_t sampling_top_k,
               bool request_prompt_logprobs,
               bool has_active_grammar,
               bool skip_kv_update,
               uint32_t stop_after_layer,
               nb::object engram_hist_override_l1_obj,
               nb::object engram_hist_override_l14_obj,
               bool layered_prefill_active,
               uint32_t layered_start_layer,
               uint32_t layered_end_layer_exclusive,
               uint32_t layered_group_size,
               bool layered_keep_l14_engram,
               bool layered_decode_waiting,
               bool enable_sme2_splite,
               uint32_t sme2_splite_e_cpu,
               uint32_t sme2_splite_threads,
               uint32_t sme2_splite_policy,
               uint32_t sme2_splite_affinity,
               int32_t engram_ssd_async_slot,
               bool fuse_dspark_append_context,
               bool zkc_c_enabled,
               uint32_t verify_pool_bf_rows_override,
               bool return_hidden_on_skip_logits,
               bool return_hidden,
               bool return_final_hidden,
               bool strict_bitwise_ced_invariance,
               nb::object dspark_tail_target_lens_obj,
               bool dspark_drain_to_ctx_ring,
               bool mode1_direct_paged_ready,
               nb::object seq_total_prompt_lens_obj,
               nb::object seq_forbid_ced_snapshot_obj,
               bool use_grammar_mask,
               uint64_t grammar_ring_idx,
               nb::object grammar_bitmask_u32_obj) {
                v41::ForwardStepRequest req{};
                req.is_prefill = is_prefill;
                req.is_verify = is_verify;
                req.fused_argmax_lse = fused_argmax_lse;
                req.transactional_verify = transactional_verify;
                req.allow_t0_k32_shortlist = allow_t0_k32_shortlist;
                req.sampling_temperature = sampling_temperature;
                req.sampling_top_p = sampling_top_p;
                req.sampling_min_p = sampling_min_p;
                req.sampling_top_k = sampling_top_k;
                req.request_prompt_logprobs = request_prompt_logprobs;
                req.has_active_grammar = has_active_grammar;
                req.skip_logits = skip_logits;
                req.last_token_only = last_token_only;
                req.ced_tail_mode = ced_tail_mode;
                req.ced_total_prompt_len = ced_total_prompt_len;
                req.ced_tail_override = ced_tail_override;
                req.ced_forbid_skip_for_prefix_snapshot = ced_forbid_skip_for_prefix_snapshot;
                req.use_grammar_mask = use_grammar_mask;
                req.grammar_ring_idx = grammar_ring_idx;
                if (!grammar_bitmask_u32_obj.is_none()) {
                    req.grammar_bitmask_words = extract_u32_vec(grammar_bitmask_u32_obj, "grammar_bitmask_u32");
                }
                req.opt_in_moe_k5_unnorm = opt_in_moe_k5_unnorm;
                req.opt_in_moe_k5_specdec = opt_in_moe_k5_specdec;
                req.opt_in_nondet_moe_combine = opt_in_nondet_moe_combine;
                req.opt_in_ane_late_dense = opt_in_ane_late_dense;
                req.echo = echo;
                req.ced_exact_invariance = ced_exact_invariance || self.ced_exact_invariance();
                req.skip_kv_update = skip_kv_update;
                req.stop_after_layer = stop_after_layer;
                auto parse_hist3 = [](const nb::object& obj, const char* name, std::array<int64_t, 3>& out) -> bool {
                    if (obj.is_none()) return false;
                    const auto v = nb::cast<std::vector<int64_t>>(obj);
                    if (v.size() != 3u) {
                        throw std::invalid_argument(std::string(name) + " must contain exactly 3 int64 elements");
                    }
                    out = {v[0], v[1], v[2]};
                    return true;
                };
                req.has_engram_hist_override_l1 = parse_hist3(
                    engram_hist_override_l1_obj, "engram_hist_override_l1", req.engram_hist_override_l1);
                req.has_engram_hist_override_l14 = parse_hist3(
                    engram_hist_override_l14_obj, "engram_hist_override_l14", req.engram_hist_override_l14);
                req.layered_prefill_active = layered_prefill_active;
                req.layered_start_layer = layered_start_layer;
                req.layered_end_layer_exclusive = layered_end_layer_exclusive;
                req.layered_group_size = layered_group_size;
                req.layered_keep_l14_engram = layered_keep_l14_engram;
                req.layered_decode_waiting = layered_decode_waiting;
                req.enable_sme2_splite = enable_sme2_splite;
                req.sme2_splite_e_cpu = sme2_splite_e_cpu;
                req.sme2_splite_threads = sme2_splite_threads;
                req.sme2_splite_policy = sme2_splite_policy;
                req.sme2_splite_affinity = sme2_splite_affinity;
                req.engram_ssd_async_slot = engram_ssd_async_slot;
                req.fuse_dspark_append_context = fuse_dspark_append_context;
                req.zkc_c_enabled = zkc_c_enabled;
                req.verify_pool_bf_rows_override = verify_pool_bf_rows_override;
                req.return_hidden_on_skip_logits = return_hidden_on_skip_logits;
                req.return_hidden = return_hidden;
                req.return_final_hidden = return_final_hidden;
                req.strict_bitwise_ced_invariance = strict_bitwise_ced_invariance;
                if (!dspark_tail_target_lens_obj.is_none()) {
                    req.dspark_tail_target_lens = extract_u32_vec(
                        dspark_tail_target_lens_obj, "dspark_tail_target_lens");
                }
                req.dspark_drain_to_ctx_ring = dspark_drain_to_ctx_ring;
                req.mode1_direct_paged_ready = mode1_direct_paged_ready;
                if (!seq_total_prompt_lens_obj.is_none()) {
                    req.seq_total_prompt_lens = extract_u32_vec(
                        seq_total_prompt_lens_obj, "seq_total_prompt_lens");
                }
                if (!seq_forbid_ced_snapshot_obj.is_none()) {
                    req.seq_forbid_ced_snapshot = extract_u8_vec(
                        seq_forbid_ced_snapshot_obj, "seq_forbid_ced_snapshot");
                }
                req.capture_dspark_taps = capture_dspark_taps;
                if (!capture_layer_ids_obj.is_none()) {
                    req.capture_layer_ids = extract_u32_vec(capture_layer_ids_obj, "capture_layer_ids");
                }
                req.save_verify_state = save_verify_state;
                req.input_ids = extract_i32_vec(input_ids_obj, "input_ids");
                req.image_mask = extract_u8_vec(image_mask_obj, "image_mask");
                req.active_slots = extract_u16_vec(active_slots_obj, "active_slots");
                if (!tree_anc_masks_obj.is_none()) {
                    req.tree_anc_masks = nb::cast<std::vector<uint64_t>>(tree_anc_masks_obj);
                }
                if (!tree_depths_obj.is_none()) {
                    req.tree_depths = extract_u16_vec(tree_depths_obj, "tree_depths");
                }
                if (!tree_parents_obj.is_none()) {
                    req.tree_parents = extract_u16_vec(tree_parents_obj, "tree_parents");
                }
                if (!inputs_embeds_bf16_obj.is_none()) {
                    nb::ndarray<const uint16_t, nb::c_contig, nb::device::cpu> emb_arr;
                    if (nb::try_cast<nb::ndarray<const uint16_t, nb::c_contig, nb::device::cpu>>(
                            inputs_embeds_bf16_obj, emb_arr)) {
                        const size_t n = emb_arr.size();
                        if (n > 0u && emb_arr.data() != nullptr) {
                            req.inputs_embeds_bf16.assign(emb_arr.data(), emb_arr.data() + n);
                        }
                    } else {
                        PyBufView emb_bv;
                        if (!emb_bv.acquire(inputs_embeds_bf16_obj) ||
                            !emb_bv.is_bf16_u16_or_raw_bytes() ||
                            (emb_bv.nbytes() % sizeof(uint16_t)) != 0u) {
                            throw std::invalid_argument(
                                std::string("inputs_embeds_bf16: expected contiguous uint16 ndarray or raw BF16 bytes (got format='") +
                                (emb_bv.format() ? emb_bv.format() : "null") + "', itemsize=" +
                                std::to_string(emb_bv.itemsize()) + ")");
                        }
                        const size_t n = emb_bv.nbytes() / sizeof(uint16_t);
                        const auto* p = reinterpret_cast<const uint16_t*>(emb_bv.ptr());
                        if (n > 0u && p != nullptr) {
                            req.inputs_embeds_bf16.assign(p, p + n);
                        }
                    }
                }
                const std::vector<uint32_t> seq_lens = extract_u32_vec(seq_lens_obj, "seq_lens");
                const std::vector<int32_t> seq_start_pos = extract_i32_vec(seq_start_pos_obj, "seq_start_pos");
                const std::vector<uint16_t> seq_slot_ids = extract_u16_vec(seq_slot_ids_obj, "seq_slot_ids");
                const std::vector<uint8_t> emit_logit_mask = extract_u8_vec(emit_logit_mask_obj, "emit_logit_mask");
                if ((is_prefill || is_verify) && !seq_lens.empty()) {
                    const uint32_t ns = static_cast<uint32_t>(seq_lens.size());
                    const uint32_t total = static_cast<uint32_t>(req.input_ids.size());
                    if (seq_start_pos.size() != ns || seq_slot_ids.size() != ns) {
                        throw std::runtime_error("MultiSeqMeta seq_lens/seq_start_pos/seq_slot_ids size mismatch");
                    }
                    if (!emit_logit_mask.empty() && emit_logit_mask.size() != ns) {
                        throw std::invalid_argument(
                            "MultiSeqMeta emit_logit_mask size (" + std::to_string(emit_logit_mask.size()) +
                            ") must be empty or match seq_lens size (" + std::to_string(ns) + ")");
                    }
                    const uint8_t* em = emit_logit_mask.empty() ? nullptr : emit_logit_mask.data();
                    if (!v41::p8::build_multiseq_meta(
                            req.multiseq_meta, seq_lens.data(), seq_start_pos.data(),
                            seq_slot_ids.data(), em, ns, std::max<uint32_t>(total, kDefaultPrefillChunk),
                            skip_logits, !req.image_mask.empty())) {
                        throw std::runtime_error("build_multiseq_meta failed");
                    }
                    req.has_multiseq_meta = true;
                }
                v41::ForwardStepResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.forward_step(req);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["num_layers_executed"] = r.num_layers_executed;
                d["output_rows"] = r.output_rows;
                d["output_cols"] = r.output_cols;
                d["output_is_bf16"] = r.output_is_bf16;
                d["single_cb_dispatches"] = r.single_cb_dispatches;
                d["disk_engram_ms"] = r.disk_engram_ms;
                d["gpu_ms"] = r.gpu_ms;
                d["wall_ms"] = r.wall_ms;
                d["dspark_capture_rows"] = r.dspark_capture_rows;
                d["dspark_capture_row_offset"] = r.dspark_capture_row_offset;
                d["dspark_capture_cols"] = r.dspark_capture_cols;
                d["ced_mode_applied"] = r.ced_mode_applied;
                d["ced_layers_skipped"] = r.ced_layers_skipped;
                d["ced_active_token_layers_l20_39"] = r.ced_active_token_layers_l20_39;
                d["ced_fallback_reason"] = r.ced_fallback_reason;
                d["moe_topk_applied"] = r.moe_topk_applied;
                d["tb4_atomic_w2_used"] = r.tb4_atomic_w2_used;
                d["tb4_atomic_w2_bands"] = r.tb4_atomic_w2_bands;
                d["tb4_ane_late_dense_active"] = r.tb4_ane_late_dense_active;
                d["tb4_ane_late_dense_dispatches"] = r.tb4_ane_late_dense_dispatches;
                d["tb4_ane_ms"] = r.tb4_ane_ms;
                d["tb4_ane_late_dense_reason"] = r.tb4_ane_late_dense_reason;
                d["layered_paused"] = r.layered_paused;
                d["layered_next_layer"] = r.layered_next_layer;
                d["layered_checkpoint_bytes"] = r.layered_checkpoint_bytes;
                d["splite_experts_offloaded"] = r.splite_experts_offloaded;
                d["splite_cpu_ms"] = r.splite_cpu_ms;
                d["splite_combine_ms"] = r.splite_combine_ms;
                d["dspark_ring_fused_in_cb"] = r.dspark_ring_fused_in_cb;
                if (r.ok) {
                    const size_t shape[2] = {
                        static_cast<size_t>(r.output_rows),
                        static_cast<size_t>(r.output_cols)
                    };
                    if (r.output_is_bf16) {
                        auto vec = std::make_unique<std::vector<uint16_t>>(std::move(r.hidden_bf16));
                        if (vec->empty()) vec->reserve(1u);
                        uint16_t* data_ptr = vec->data();
                        nb::capsule owner(vec.get(), [](void* p) noexcept {
                            delete static_cast<std::vector<uint16_t>*>(p);
                        });
                        vec.release();
                        d["output_array"] = nb::ndarray<nb::numpy, uint16_t, nb::c_contig>(
                            data_ptr, 2, shape, owner);
                    } else if (!r.argmax_tokens.empty()) {
                        d["output_array"] = nb::none();
                        d["argmax_tokens"] = r.argmax_tokens;
                        d["argmax_vals"] = r.argmax_vals;
                        d["lse_vals"] = r.lse_vals;
                    } else {
                        auto vec = std::make_unique<std::vector<float>>(std::move(r.logits_fp32));
                        if (vec->empty()) vec->reserve(1u);
                        float* data_ptr = vec->data();
                        nb::capsule owner(vec.get(), [](void* p) noexcept {
                            delete static_cast<std::vector<float>*>(p);
                        });
                        vec.release();
                        d["output_array"] = nb::ndarray<nb::numpy, float, nb::c_contig>(
                            data_ptr, 2, shape, owner);
                    }
                    if (r.dspark_capture_rows > 0u && r.dspark_capture_cols > 0u) {
                        const size_t cap_shape[2] = {
                            static_cast<size_t>(r.dspark_capture_rows),
                            static_cast<size_t>(r.dspark_capture_cols)
                        };
                        auto cvec = std::make_unique<std::vector<uint16_t>>(std::move(r.dspark_hidden_bf16));
                        if (cvec->empty()) cvec->reserve(1u);
                        uint16_t* cptr = cvec->data();
                        nb::capsule cowner(cvec.get(), [](void* p) noexcept {
                            delete static_cast<std::vector<uint16_t>*>(p);
                        });
                        cvec.release();
                        d["dspark_hidden_u16"] = nb::ndarray<nb::numpy, uint16_t, nb::c_contig>(
                            cptr, 2, cap_shape, cowner);
                    } else {
                        d["dspark_hidden_u16"] = nb::none();
                    }
                }
                return d;
            },
            "input_ids"_a,
            "is_prefill"_a = false,
            "skip_logits"_a = false,
            "last_token_only"_a = true,
            "active_slots"_a = nb::none(),
            "image_mask"_a = nb::none(),
            "seq_lens"_a = nb::none(),
            "seq_start_pos"_a = nb::none(),
            "seq_slot_ids"_a = nb::none(),
            "emit_logit_mask"_a = nb::none(),
            "inputs_embeds_bf16"_a = nb::none(),
            "capture_dspark_taps"_a = false,
            "capture_layer_ids"_a = nb::none(),
            "save_verify_state"_a = false,
            "is_verify"_a = false,
            "fused_argmax_lse"_a = false,
            "transactional_verify"_a = false,
            "tree_anc_masks"_a = nb::none(),
            "tree_depths"_a = nb::none(),
            "tree_parents"_a = nb::none(),
            "ced_tail_mode"_a = 0u,
            "ced_total_prompt_len"_a = 0u,
            "ced_tail_override"_a = 0u,
            "ced_forbid_skip_for_prefix_snapshot"_a = false,
            "opt_in_moe_k5_unnorm"_a = nb::none(),
            "opt_in_moe_k5_specdec"_a = nb::none(),
            "opt_in_nondet_moe_combine"_a = false,
            "opt_in_ane_late_dense"_a = false,
            "echo"_a = false,
            "ced_exact_invariance"_a = false,
            "allow_t0_k32_shortlist"_a = false,
            "sampling_temperature"_a = 0.0f,
            "sampling_top_p"_a = 1.0f,
            "sampling_min_p"_a = 0.0f,
            "sampling_top_k"_a = 0u,
            "request_prompt_logprobs"_a = false,
            "has_active_grammar"_a = false,
            "skip_kv_update"_a = false,
            "stop_after_layer"_a = 0xFFFFFFFFu,
            "engram_hist_override_l1"_a = nb::none(),
            "engram_hist_override_l14"_a = nb::none(),
            "layered_prefill_active"_a = false,
            "layered_start_layer"_a = 0u,
            "layered_end_layer_exclusive"_a = 0u,
            "layered_group_size"_a = 2u,
            "layered_keep_l14_engram"_a = true,
            "layered_decode_waiting"_a = false,
            "enable_sme2_splite"_a = false,
            "sme2_splite_e_cpu"_a = 0u,
            "sme2_splite_threads"_a = 12u,
            "sme2_splite_policy"_a = 0u,
            "sme2_splite_affinity"_a = 0u,
            "engram_ssd_async_slot"_a = -1,
            "fuse_dspark_append_context"_a = false,
            "zkc_c_enabled"_a = true,
            "verify_pool_bf_rows_override"_a = 0u,
            "return_hidden_on_skip_logits"_a = true,
            "return_hidden"_a = false,
            "return_final_hidden"_a = false,
            "strict_bitwise_ced_invariance"_a = false,
            "dspark_tail_target_lens"_a = nb::none(),
            "dspark_drain_to_ctx_ring"_a = false,
            "mode1_direct_paged_ready"_a = false,
            "seq_total_prompt_lens"_a = nb::none(),
            "seq_forbid_ced_snapshot"_a = nb::none(),
            "use_grammar_mask"_a = false,
            "grammar_ring_idx"_a = 0ULL,
            "grammar_bitmask_u32"_a = nb::none())
        .def("set_sz12_fused_topk_enabled",
             &v41::IntegratedForwardEngine::set_sz12_fused_topk_enabled,
             "enabled"_a, "top_k"_a = 20u)
        .def("sz12_fused_topk_enabled",
             &v41::IntegratedForwardEngine::sz12_fused_topk_enabled)
        .def("set_mhc_b1_mode", &v41::IntegratedForwardEngine::set_mhc_b1_mode, "mode"_a)
        .def("mhc_b1_mode", &v41::IntegratedForwardEngine::mhc_b1_mode)
        .def("set_mhc_m2_256_mode", &v41::IntegratedForwardEngine::set_mhc_m2_256_mode, "mode"_a)
        .def("mhc_m2_256_mode", &v41::IntegratedForwardEngine::mhc_m2_256_mode)
        .def("set_ced_exact_invariance", &v41::IntegratedForwardEngine::set_ced_exact_invariance, "enabled"_a)
        .def("ced_exact_invariance", &v41::IntegratedForwardEngine::ced_exact_invariance)
        .def("set_enable_fused_b2_attn_mid", &v41::IntegratedForwardEngine::set_enable_fused_b2_attn_mid, "enabled"_a)
        .def("enable_fused_b2_attn_mid", &v41::IntegratedForwardEngine::enable_fused_b2_attn_mid)
        .def("set_enable_a3_boundary_fusion", &v41::IntegratedForwardEngine::set_enable_a3_boundary_fusion, "enabled"_a)
        .def("enable_a3_boundary_fusion", &v41::IntegratedForwardEngine::enable_a3_boundary_fusion)
        .def("set_enable_w5_bf16_splitk", &v41::IntegratedForwardEngine::set_enable_w5_bf16_splitk, "enabled"_a)
        .def("enable_w5_bf16_splitk", &v41::IntegratedForwardEngine::enable_w5_bf16_splitk)
        .def(
            "abort_layered_prefill",
            [](v41::IntegratedForwardEngine& self, uint16_t slot_id, uint32_t rollback_to_pos) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.abort_layered_prefill(slot_id, rollback_to_pos, err);
                }
                nb::dict d;
                d["ok"] = ok;
                d["error"] = err;
                return d;
            },
            "slot_id"_a,
            "rollback_to_pos"_a)
        .def(
            "any_paused_layered_prefill",
            [](const v41::IntegratedForwardEngine& self) {
                return self.any_paused_layered_prefill();
            })
        .def(
            "is_slot_layered_dirty",
            [](const v41::IntegratedForwardEngine& self, uint16_t slot_id) {
                return self.is_slot_layered_dirty(slot_id);
            },
            "slot_id"_a)
        .def(
            "slot_in_flight_layer_cursor",
            [](const v41::IntegratedForwardEngine& self, uint16_t slot_id) {
                return self.slot_in_flight_layer_cursor(slot_id);
            },
            "slot_id"_a)
        .def(
            "submit_async_disk_engram_prefetch",
            [extract_i32_vec, extract_u8_vec](
               v41::IntegratedForwardEngine& self,
               uint32_t async_slot_idx,
               uint16_t kv_slot_id,
               nb::object input_ids_obj,
               nb::object image_mask_obj,
               nb::object engram_hist_override_obj) {
                const auto ids = extract_i32_vec(input_ids_obj, "input_ids");
                const auto img = extract_u8_vec(image_mask_obj, "image_mask");
                int64_t ovr[3] = {-1LL, -1LL, -1LL};
                const int64_t* ovr_ptr = nullptr;
                if (!engram_hist_override_obj.is_none()) {
                    const auto hv = nb::cast<std::vector<int64_t>>(engram_hist_override_obj);
                    if (hv.size() != 3u) {
                        throw std::invalid_argument("engram_hist_override must have exactly 3 int64 elements");
                    }
                    ovr[0] = hv[0]; ovr[1] = hv[1]; ovr[2] = hv[2];
                    ovr_ptr = ovr;
                }
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.submit_async_disk_engram_prefetch(
                        async_slot_idx, kv_slot_id, ids, img, ovr_ptr, err);
                }
                nb::dict d;
                d["ok"] = ok;
                d["error"] = err;
                return d;
            },
            "async_slot_idx"_a,
            "kv_slot_id"_a,
            "input_ids"_a,
            "image_mask"_a = nb::none(),
            "engram_hist_override"_a = nb::none())
        .def(
            "cancel_async_disk_engram_prefetches",
            [](v41::IntegratedForwardEngine& self) {
                nb::gil_scoped_release release;
                self.cancel_async_disk_engram_prefetches();
            })
        .def(
            "step_verify_tree_batch",
            [extract_i32_vec, extract_u8_vec, extract_u16_vec, extract_u32_vec](
               v41::IntegratedForwardEngine& self,
               nb::object input_ids_obj,
               nb::object seq_lens_obj,
               nb::object seq_start_pos_obj,
               nb::object seq_slot_ids_obj,
               bool fused_argmax_lse,
               bool transactional_verify,
               bool skip_logits,
               nb::object tree_anc_masks_obj,
               nb::object tree_depths_obj,
               nb::object tree_parents_obj,
               nb::object image_mask_obj,
               bool capture_dspark_taps,
               nb::object capture_layer_ids_obj,
               std::optional<bool> opt_in_moe_k5_unnorm,
               std::optional<bool> opt_in_moe_k5_specdec,
               bool allow_t0_k32_shortlist,
               float sampling_temperature,
               float sampling_top_p,
               float sampling_min_p,
               uint32_t sampling_top_k,
               bool request_prompt_logprobs,
               bool has_active_grammar,
               bool zkc_c_enabled,
               uint32_t verify_pool_bf_rows_override,
               bool use_grammar_mask,
               uint64_t grammar_ring_idx,
               nb::object grammar_bitmask_u32_obj) {
                v41::ForwardStepRequest req{};
                req.is_prefill = true;
                req.is_verify = true;
                req.fused_argmax_lse = fused_argmax_lse;
                req.transactional_verify = transactional_verify;
                req.allow_t0_k32_shortlist = allow_t0_k32_shortlist;
                req.sampling_temperature = sampling_temperature;
                req.sampling_top_p = sampling_top_p;
                req.sampling_min_p = sampling_min_p;
                req.sampling_top_k = sampling_top_k;
                req.request_prompt_logprobs = request_prompt_logprobs;
                req.has_active_grammar = has_active_grammar;
                req.skip_logits = skip_logits;
                req.last_token_only = false;
                req.zkc_c_enabled = zkc_c_enabled;
                req.verify_pool_bf_rows_override = verify_pool_bf_rows_override;
                req.capture_dspark_taps = capture_dspark_taps;
                req.use_grammar_mask = use_grammar_mask;
                req.grammar_ring_idx = grammar_ring_idx;
                if (!grammar_bitmask_u32_obj.is_none()) {
                    req.grammar_bitmask_words = extract_u32_vec(grammar_bitmask_u32_obj, "grammar_bitmask_u32");
                }
                req.opt_in_moe_k5_unnorm = opt_in_moe_k5_unnorm;
                req.opt_in_moe_k5_specdec = opt_in_moe_k5_specdec;
                if (!capture_layer_ids_obj.is_none()) {
                    req.capture_layer_ids = extract_u32_vec(capture_layer_ids_obj, "capture_layer_ids");
                }
                req.input_ids = extract_i32_vec(input_ids_obj, "input_ids");
                req.image_mask = extract_u8_vec(image_mask_obj, "image_mask");
                if (!tree_anc_masks_obj.is_none()) {
                    req.tree_anc_masks = nb::cast<std::vector<uint64_t>>(tree_anc_masks_obj);
                }
                if (!tree_depths_obj.is_none()) {
                    req.tree_depths = extract_u16_vec(tree_depths_obj, "tree_depths");
                }
                if (!tree_parents_obj.is_none()) {
                    req.tree_parents = extract_u16_vec(tree_parents_obj, "tree_parents");
                }
                const std::vector<uint32_t> seq_lens = extract_u32_vec(seq_lens_obj, "seq_lens");
                const std::vector<int32_t> seq_start_pos = extract_i32_vec(seq_start_pos_obj, "seq_start_pos");
                const std::vector<uint16_t> seq_slot_ids = extract_u16_vec(seq_slot_ids_obj, "seq_slot_ids");
                const uint32_t ns = static_cast<uint32_t>(seq_lens.size());
                if (ns == 0u || seq_start_pos.size() != ns || seq_slot_ids.size() != ns) {
                    throw std::invalid_argument("step_verify_tree_batch: seq_lens/seq_start_pos/seq_slot_ids mismatch");
                }
                if (!v41::p8::build_multiseq_meta(
                        req.multiseq_meta, seq_lens.data(), seq_start_pos.data(),
                        seq_slot_ids.data(), nullptr, ns,
                        std::max<uint32_t>(static_cast<uint32_t>(req.input_ids.size()), kDefaultPrefillChunk),
                        skip_logits, !req.image_mask.empty())) {
                    throw std::runtime_error("step_verify_tree_batch: build_multiseq_meta failed");
                }
                req.has_multiseq_meta = true;
                req.active_slots = seq_slot_ids; // NP-4 / RT1-D2-06: populate active_slots for fast_r1_decode
                v41::ForwardStepResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.step_verify_tree_batch(req);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["num_layers_executed"] = r.num_layers_executed;
                d["output_rows"] = r.output_rows;
                d["output_cols"] = r.output_cols;
                d["output_is_bf16"] = r.output_is_bf16;
                d["single_cb_dispatches"] = r.single_cb_dispatches;
                d["gpu_ms"] = r.gpu_ms;
                d["wall_ms"] = r.wall_ms;
                d["dspark_capture_rows"] = r.dspark_capture_rows;
                d["dspark_capture_row_offset"] = r.dspark_capture_row_offset;
                d["dspark_capture_cols"] = r.dspark_capture_cols;
                d["ced_mode_applied"] = r.ced_mode_applied;
                d["ced_layers_skipped"] = r.ced_layers_skipped;
                d["ced_active_token_layers_l20_39"] = r.ced_active_token_layers_l20_39;
                d["ced_fallback_reason"] = r.ced_fallback_reason;
                d["moe_topk_applied"] = r.moe_topk_applied;
                d["tb4_atomic_w2_used"] = r.tb4_atomic_w2_used;
                d["tb4_atomic_w2_bands"] = r.tb4_atomic_w2_bands;
                d["tb4_ane_late_dense_active"] = r.tb4_ane_late_dense_active;
                d["tb4_ane_late_dense_dispatches"] = r.tb4_ane_late_dense_dispatches;
                d["tb4_ane_ms"] = r.tb4_ane_ms;
                d["tb4_ane_late_dense_reason"] = r.tb4_ane_late_dense_reason;
                d["dspark_ring_fused_in_cb"] = r.dspark_ring_fused_in_cb;
                d["argmax_tokens"] = r.argmax_tokens;
                d["argmax_vals"] = r.argmax_vals;
                d["lse_vals"] = r.lse_vals;
                if (r.ok && r.argmax_tokens.empty()) {
                    if (r.output_is_bf16) {
                        const size_t shape[2] = {size_t(r.output_rows), size_t(r.output_cols)};
                        auto vec = std::make_unique<std::vector<uint16_t>>(std::move(r.hidden_bf16));
                        if (vec->empty()) vec->reserve(1u);
                        uint16_t* p = vec->data();
                        nb::capsule owner(vec.get(), [](void* ptr) noexcept { delete static_cast<std::vector<uint16_t>*>(ptr); });
                        vec.release();
                        d["output_array"] = nb::ndarray<nb::numpy, uint16_t, nb::c_contig>(p, 2, shape, owner);
                    } else if (!r.logits_fp32.empty()) {
                        const size_t shape[2] = {size_t(r.output_rows), size_t(r.output_cols)};
                        auto vec = std::make_unique<std::vector<float>>(std::move(r.logits_fp32));
                        float* p = vec->data();
                        nb::capsule owner(vec.get(), [](void* ptr) noexcept { delete static_cast<std::vector<float>*>(ptr); });
                        vec.release();
                        d["output_array"] = nb::ndarray<nb::numpy, float, nb::c_contig>(p, 2, shape, owner);
                    } else {
                        d["output_array"] = nb::none();
                    }
                } else {
                    d["output_array"] = nb::none();
                }
                if (r.ok && r.dspark_capture_rows > 0u && r.dspark_capture_cols > 0u) {
                    const size_t cap_shape[2] = {
                        static_cast<size_t>(r.dspark_capture_rows),
                        static_cast<size_t>(r.dspark_capture_cols)
                    };
                    auto cvec = std::make_unique<std::vector<uint16_t>>(std::move(r.dspark_hidden_bf16));
                    if (cvec->empty()) cvec->reserve(1u);
                    uint16_t* cptr = cvec->data();
                    nb::capsule cowner(cvec.get(), [](void* p) noexcept {
                        delete static_cast<std::vector<uint16_t>*>(p);
                    });
                    cvec.release();
                    d["dspark_hidden_u16"] = nb::ndarray<nb::numpy, uint16_t, nb::c_contig>(
                        cptr, 2, cap_shape, cowner);
                } else {
                    d["dspark_hidden_u16"] = nb::none();
                }
                return d;
            },
            "input_ids"_a, "seq_lens"_a, "seq_start_pos"_a, "seq_slot_ids"_a,
            "fused_argmax_lse"_a = true, "transactional_verify"_a = true, "skip_logits"_a = false,
            "tree_anc_masks"_a = nb::none(), "tree_depths"_a = nb::none(), "tree_parents"_a = nb::none(),
            "image_mask"_a = nb::none(), "capture_dspark_taps"_a = false, "capture_layer_ids"_a = nb::none(),
            "opt_in_moe_k5_unnorm"_a = nb::none(), "opt_in_moe_k5_specdec"_a = nb::none(),
            "allow_t0_k32_shortlist"_a = false,
            "sampling_temperature"_a = 0.0f,
            "sampling_top_p"_a = 1.0f,
            "sampling_min_p"_a = 0.0f,
            "sampling_top_k"_a = 0u,
            "request_prompt_logprobs"_a = false,
            "has_active_grammar"_a = false,
            "zkc_c_enabled"_a = true, "verify_pool_bf_rows_override"_a = 0u,
            "use_grammar_mask"_a = false, "grammar_ring_idx"_a = 0ULL, "grammar_bitmask_u32"_a = nb::none())
        .def(
            "commit_verify_accepted",
            [extract_u32_vec](
                v41::IntegratedForwardEngine& self,
                nb::object accepted_counts_obj,
                nb::object accepted_nodes_obj) {
                auto counts = extract_u32_vec(accepted_counts_obj, "accepted_counts");
                std::vector<std::vector<uint16_t>> nodes;
                if (!accepted_nodes_obj.is_none()) {
                    nodes = nb::cast<std::vector<std::vector<uint16_t>>>(accepted_nodes_obj);
                }
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.commit_verify_accepted(nodes, counts, err);
                }
                nb::dict d;
                d["ok"] = ok;
                d["error"] = err;
                return d;
            },
            "accepted_counts"_a, "accepted_nodes"_a = nb::none())
        .def(
            "load_dspark_mtp_from_safetensors",
            [](v41::IntegratedForwardEngine& self,
               const std::string& model_dir,
               uint32_t draft_head_mode,
               bool co_resident_set12) {
                v41::DsparkLoadResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.load_dspark_mtp_from_safetensors(
                        model_dir, draft_head_mode, co_resident_set12);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["loaded"] = r.loaded;
                d["set_id"] = r.set_id;
                d["bytes"] = r.bytes;
                d["set12_projected_bytes"] = r.set12_projected_bytes;
                d["mtp_scales_checked"] = r.mtp_scales_checked;
                d["escapes"] = r.escapes;
                d["woa_exact_layers"] = r.woa_exact_layers;
                d["draft_head_mode"] = r.draft_head_mode;
                d["markov_head_bytes"] = r.markov_head_bytes;
                d["elapsed_ms"] = r.elapsed_ms;
                d["error"] = r.error;
                return d;
            },
            "model_dir"_a,
            "draft_head_mode"_a = uint32_t(kDraftHeadQ4G32FullVocab),
            "co_resident_set12"_a = true)
        .def("dspark_has_native_mtp", &v41::IntegratedForwardEngine::dspark_has_native_mtp)
        .def(
            "init_up5_dfly2",
            [](v41::IntegratedForwardEngine& self, const std::string& shader_path) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.init_up5_dfly2(shader_path, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return true;
            },
            "shader_path"_a = "")
        .def("up5_dfly2_ready", &v41::IntegratedForwardEngine::up5_dfly2_ready)
        .def(
            "up5_dfly2_ensure_scratch",
            [](v41::IntegratedForwardEngine& self, uint32_t need_tokens) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.up5_dfly2_ensure_scratch(need_tokens, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return true;
            },
            "need_tokens"_a = 16u)
        .def("up5_dfly2_pool_bf_dirty", &v41::IntegratedForwardEngine::up5_dfly2_pool_bf_dirty)
        .def("up5_dfly2_set_pool_bf_dirty", &v41::IntegratedForwardEngine::up5_dfly2_set_pool_bf_dirty, "dirty"_a)
        .def("up5_dfly2_set_snapshot_dst_row_offset", &v41::IntegratedForwardEngine::up5_dfly2_set_snapshot_dst_row_offset, "off"_a)
        .def("up5_dfly2_set_default_cap_taps", &v41::IntegratedForwardEngine::up5_dfly2_set_default_cap_taps, "taps"_a)
        .def(
            "set_set12_head_option",
            &v41::IntegratedForwardEngine::set_set12_head_option,
            "option"_a, "tau"_a = 2.0f)
        .def("set12_head_option", &v41::IntegratedForwardEngine::set12_head_option)
        .def("t0_shortlist_group_size", &v41::IntegratedForwardEngine::t0_shortlist_group_size)
        .def("t0_shortlist_tau", &v41::IntegratedForwardEngine::t0_shortlist_tau)
        .def(
            "load_wo_b_lora_adapter",
            [](v41::IntegratedForwardEngine& self, const std::string& adapter_dir) {
                v41::WoBLoraLoadResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.load_wo_b_lora_adapter(adapter_dir);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["adapter_dir"] = r.adapter_dir;
                d["rank"] = r.rank;
                d["alpha"] = r.alpha;
                d["scale"] = r.scale;
                d["num_layers"] = r.num_layers;
                nb::list layers;
                for (uint32_t l : r.layers) layers.append(l);
                d["layers"] = layers;
                d["bytes"] = r.bytes;
                return d;
            },
            "adapter_dir"_a)
        .def(
            "clear_wo_b_lora_adapter",
            [](v41::IntegratedForwardEngine& self) {
                nb::gil_scoped_release release;
                self.clear_wo_b_lora_adapter();
            })
        .def(
            "wo_b_lora_info",
            [](const v41::IntegratedForwardEngine& self) {
                const v41::WoBLoraInfoResult r = self.wo_b_lora_info();
                nb::dict d;
                d["loaded"] = r.loaded;
                d["adapter_dir"] = r.adapter_dir;
                d["rank"] = r.rank;
                d["alpha"] = r.alpha;
                d["scale"] = r.scale;
                d["num_layers"] = r.num_layers;
                nb::list layers;
                for (uint32_t l : r.layers) layers.append(l);
                d["layers"] = layers;
                d["bytes"] = r.bytes;
                return d;
            })
        .def(
            "dspark_append_context",
            [extract_u16_vec, extract_u32_vec](
                v41::IntegratedForwardEngine& self,
                nb::object slots_obj,
                nb::object hidden_bf16_obj,
                uint32_t total_rows,
                uint32_t hidden_cols,
                nb::object row_lens_obj) {
                auto slots = extract_u16_vec(slots_obj, "slots");
                auto row_lens = extract_u32_vec(row_lens_obj, "row_lens");
                if (slots.size() != row_lens.size()) {
                    throw std::invalid_argument("dspark_append_context: slots and row_lens length mismatch");
                }
                if (hidden_cols != kHeadDim && hidden_cols != kDim && hidden_cols != (3u * kDim)) {
                    throw std::invalid_argument(
                        "dspark_append_context: hidden_cols must be 512, 5120, or 15360");
                }
                uint64_t sum_rows = 0ULL;
                for (uint32_t rl : row_lens) {
                    sum_rows += uint64_t(rl);
                }
                if (sum_rows != uint64_t(total_rows)) {
                    throw std::invalid_argument(
                        "dspark_append_context: sum(row_lens) != total_rows");
                }
                PyBufView bv;
                if (!bv.acquire(hidden_bf16_obj) || !bv.is_bf16_u16_or_raw_bytes() ||
                    (bv.nbytes() % sizeof(uint16_t)) != 0u) {
                    throw std::invalid_argument("dspark_append_context: hidden_bf16 must be uint16/raw BF16 buffer");
                }
                const uint64_t need_elems = uint64_t(total_rows) * uint64_t(hidden_cols);
                if (hidden_cols > 0u && (need_elems / uint64_t(hidden_cols)) != uint64_t(total_rows)) {
                    throw std::invalid_argument("dspark_append_context: total_rows * hidden_cols overflow");
                }
                const uint64_t n = static_cast<uint64_t>(bv.nbytes() / sizeof(uint16_t));
                if (n < need_elems) {
                    throw std::invalid_argument("dspark_append_context: hidden_bf16 too small");
                }
                std::vector<uint16_t> h_vec;
                if (need_elems > 0ULL && bv.ptr() != nullptr) {
                    const auto* p = reinterpret_cast<const uint16_t*>(bv.ptr());
                    h_vec.assign(p, p + static_cast<size_t>(need_elems));
                }
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.dspark_append_context(slots, h_vec.data(), total_rows, hidden_cols, row_lens, err);
                }
                if (!ok) throw std::runtime_error(err);
                return true;
            },
            "slots"_a, "hidden_bf16"_a, "total_rows"_a, "hidden_cols"_a, "row_lens"_a)
        .def(
            "dspark_reset_slot",
            [](v41::IntegratedForwardEngine& self, uint16_t slot_id, uint64_t philox_seed) {
                nb::gil_scoped_release release;
                self.dspark_reset_slot(slot_id, philox_seed);
            },
            "slot_id"_a, "philox_seed"_a = 0x9E3779B97F4A7C15ULL)
        .def(
            "set_reclaimable_gpu_pin_pages",
            [](v41::IntegratedForwardEngine& self, uint32_t n) {
                self.set_reclaimable_gpu_pin_pages(n);
            },
            "n"_a)
        .def(
            "release_sealed_kv_pages",
            [](v41::IntegratedForwardEngine& self, nb::object page_ids_obj) {
                std::vector<int32_t> ids;
                for (nb::handle item : page_ids_obj) {
                    ids.push_back(nb::cast<int32_t>(item));
                }
                nb::gil_scoped_release release;
                return self.release_sealed_kv_pages(ids);
            },
            "phys_pages"_a)
        .def(
            "step_speculative_verify_and_draft",
            [extract_i32_vec, extract_u16_vec, extract_u32_vec](
                v41::IntegratedForwardEngine& self,
                nb::object active_slots_obj,
                nb::object draft_tokens_obj,
                nb::object seq_lens_obj,
                nb::object seq_start_pos_obj,
                uint32_t k_draft,
                float temperature,
                float top_p,
                uint32_t top_k,
                float min_p,
                uint32_t min_tokens_to_keep,
                bool needs_kernel1b,
                int32_t eos_token_id,
                bool run_target_verify,
                bool sam_bypass,
                bool append_context,
                nb::object tree_anc_masks_obj,
                nb::object tree_depths_obj,
                nb::object tree_parents_obj,
                nb::object supplied_target_argmax_obj,
                nb::object supplied_target_lse_obj,
                nb::object supplied_hidden_bf16_obj,
                uint32_t supplied_hidden_cols,
                nb::object supplied_draft_logits_obj,
                nb::object supplied_draft_lse_obj,
                nb::object supplied_target_logits_obj,
                std::optional<bool> opt_in_moe_k5_unnorm,
                std::optional<bool> opt_in_moe_k5_specdec,
                bool grammar_active,
                nb::object grammar_bitmask_obj,
                nb::object grammar_row_active_obj,
                uint32_t reserve_ahead_tokens,
                bool force_append_context,
                bool use_grammar_mask,
                uint64_t grammar_ring_idx,
                nb::object grammar_bitmask_u32_obj,
                bool use_tier1_dfa,
                nb::object tier1_dfa_init_states_obj) {
                auto extract_f32_vec = [](nb::object obj, const char* name) -> std::vector<float> {
                    if (obj.is_none()) return {};
                    PyBufView bv;
                    if (bv.acquire(obj)) {
                        if (!bv.is_f32_or_raw_bytes() || (bv.nbytes() % sizeof(float)) != 0u) {
                            throw std::invalid_argument(std::string(name) + ": expected contiguous float32 buffer");
                        }
                        const size_t n = bv.nbytes() / sizeof(float);
                        const auto* p = reinterpret_cast<const float*>(bv.ptr());
                        return (n > 0u && p != nullptr) ? std::vector<float>(p, p + n) : std::vector<float>{};
                    }
                    return nb::cast<std::vector<float>>(obj);
                };
                v41::SpeculativeStepRequest sreq{};
                sreq.active_slots = extract_u16_vec(active_slots_obj, "active_slots");
                sreq.draft_tokens = extract_i32_vec(draft_tokens_obj, "draft_tokens");
                if (!seq_lens_obj.is_none()) {
                    sreq.seq_lens = extract_u32_vec(seq_lens_obj, "seq_lens");
                }
                if (!seq_start_pos_obj.is_none()) {
                    sreq.seq_start_pos = extract_i32_vec(seq_start_pos_obj, "seq_start_pos");
                }
                sreq.k_draft = k_draft;
                sreq.temperature = temperature;
                sreq.top_p = top_p;
                sreq.top_k = top_k;
                sreq.min_p = min_p;
                sreq.min_tokens_to_keep = std::max<uint32_t>(1u, min_tokens_to_keep);
                sreq.needs_kernel1b = needs_kernel1b;
                sreq.eos_token_id = eos_token_id;
                sreq.run_target_verify = run_target_verify;
                sreq.sam_bypass = sam_bypass;
                sreq.append_context = append_context;
                sreq.force_append_context = force_append_context;
                sreq.opt_in_moe_k5_unnorm = opt_in_moe_k5_unnorm;
                sreq.opt_in_moe_k5_specdec = opt_in_moe_k5_specdec;
                sreq.reserve_ahead_tokens = reserve_ahead_tokens;
                if (!tree_anc_masks_obj.is_none()) {
                    sreq.tree_anc_masks = nb::cast<std::vector<uint64_t>>(tree_anc_masks_obj);
                }
                if (!tree_depths_obj.is_none()) {
                    sreq.tree_depths = extract_u16_vec(tree_depths_obj, "tree_depths");
                }
                if (!tree_parents_obj.is_none()) {
                    sreq.tree_parents = extract_u16_vec(tree_parents_obj, "tree_parents");
                }
                if (!supplied_target_argmax_obj.is_none()) {
                    sreq.supplied_target_argmax = extract_u32_vec(supplied_target_argmax_obj, "supplied_target_argmax");
                }
                if (!supplied_target_lse_obj.is_none()) {
                    sreq.supplied_target_lse = extract_f32_vec(supplied_target_lse_obj, "supplied_target_lse");
                }
                if (!supplied_draft_logits_obj.is_none()) {
                    sreq.supplied_draft_logits = extract_f32_vec(supplied_draft_logits_obj, "supplied_draft_logits");
                }
                if (!supplied_draft_lse_obj.is_none()) {
                    sreq.supplied_draft_lse = extract_f32_vec(supplied_draft_lse_obj, "supplied_draft_lse");
                }
                if (!supplied_hidden_bf16_obj.is_none()) {
                    PyBufView hbv;
                    if (!hbv.acquire(supplied_hidden_bf16_obj) || !hbv.is_bf16_u16_or_raw_bytes() ||
                        (hbv.nbytes() % sizeof(uint16_t)) != 0u) {
                        throw std::invalid_argument("supplied_hidden_bf16: expected contiguous uint16/BF16 buffer");
                    }
                    const size_t hn = hbv.nbytes() / sizeof(uint16_t);
                    const auto* hp = reinterpret_cast<const uint16_t*>(hbv.ptr());
                    if (hn > 0u && hp != nullptr) {
                        sreq.supplied_hidden_bf16.assign(hp, hp + hn);
                    }
                    sreq.supplied_hidden_cols = supplied_hidden_cols;
                }
                if (!supplied_target_logits_obj.is_none()) {
                    sreq.supplied_target_logits = extract_f32_vec(supplied_target_logits_obj, "supplied_target_logits");
                }
                sreq.grammar_active = grammar_active;
                if (!grammar_bitmask_obj.is_none()) {
                    sreq.grammar_bitmask = extract_i32_vec(grammar_bitmask_obj, "grammar_bitmask");
                }
                if (!grammar_row_active_obj.is_none()) {
                    sreq.grammar_row_active = extract_u32_vec(grammar_row_active_obj, "grammar_row_active");
                }
                sreq.use_grammar_mask = use_grammar_mask;
                sreq.grammar_ring_idx = grammar_ring_idx;
                if (!grammar_bitmask_u32_obj.is_none()) {
                    sreq.grammar_bitmask_words = extract_u32_vec(grammar_bitmask_u32_obj, "grammar_bitmask_u32");
                }
                sreq.use_tier1_dfa = use_tier1_dfa;
                if (!tier1_dfa_init_states_obj.is_none()) {
                    sreq.tier1_dfa_init_states = extract_u32_vec(tier1_dfa_init_states_obj, "tier1_dfa_init_states");
                }
                v41::SpeculativeStepResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.step_speculative_verify_and_draft(sreq);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["cycle_id"] = r.cycle_id;
                d["accepted_counts"] = r.accepted_counts;
                d["emitted_tokens"] = r.emitted_tokens;
                d["conf_logits"] = r.conf_logits;
                d["next_draft_tokens"] = r.next_draft_tokens;
                d["slot_pos_after"] = r.slot_pos_after;
                d["gpu_ms"] = r.gpu_ms;
                d["cpu_gap_us"] = r.cpu_gap_us;
                d["kernel1b_fallback"] = r.kernel1b_fallback;
                d["overflow"] = r.overflow;
                d["moe_topk_applied"] = r.moe_topk_applied;
                d["empty_mask"] = r.empty_mask;
                d["readout_status_flags"] = r.readout_status_flags;
                return d;
            },
            "active_slots"_a, "draft_tokens"_a,
            "seq_lens"_a = nb::none(), "seq_start_pos"_a = nb::none(),
            "k_draft"_a = 5u, "temperature"_a = 0.0f,
            "top_p"_a = 1.0f, "top_k"_a = 0u, "min_p"_a = 0.0f, "min_tokens_to_keep"_a = 1u,
            "needs_kernel1b"_a = false, "eos_token_id"_a = -1,
            "run_target_verify"_a = true, "sam_bypass"_a = false,
            "append_context"_a = true,
            "tree_anc_masks"_a = nb::none(), "tree_depths"_a = nb::none(), "tree_parents"_a = nb::none(),
            "supplied_target_argmax"_a = nb::none(), "supplied_target_lse"_a = nb::none(),
            "supplied_hidden_bf16"_a = nb::none(), "supplied_hidden_cols"_a = 0u,
            "supplied_draft_logits"_a = nb::none(), "supplied_draft_lse"_a = nb::none(),
            "supplied_target_logits"_a = nb::none(),
            "opt_in_moe_k5_unnorm"_a = nb::none(), "opt_in_moe_k5_specdec"_a = nb::none(),
            "grammar_active"_a = false,
            "grammar_bitmask"_a = nb::none(),
            "grammar_row_active"_a = nb::none(),
            "reserve_ahead_tokens"_a = 0u,
            "force_append_context"_a = false,
            "use_grammar_mask"_a = false, "grammar_ring_idx"_a = 0ULL, "grammar_bitmask_u32"_a = nb::none(),
            "use_tier1_dfa"_a = false, "tier1_dfa_init_states"_a = nb::none())
        .def(
            "upload_verify_grammar_bitmask",
            [extract_u32_vec](
                v41::IntegratedForwardEngine& self,
                uint64_t cb_ring_idx,
                nb::object bitmask_u32_obj,
                uint32_t num_rows,
                uint32_t words_per_row) {
                std::vector<uint32_t> words;
                const uint32_t* ptr = nullptr;
                PyBufView bv;
                if (bv.acquire(bitmask_u32_obj) && bv.itemsize() == sizeof(uint32_t) &&
                    (bv.nbytes() % sizeof(uint32_t)) == 0u) {
                    const size_t n_words = bv.nbytes() / sizeof(uint32_t);
                    if (num_rows > 0u && n_words < size_t(num_rows) * size_t(words_per_row)) {
                        throw std::invalid_argument("upload_verify_grammar_bitmask: bitmask buffer smaller than num_rows * words_per_row");
                    }
                    ptr = reinterpret_cast<const uint32_t*>(bv.ptr());
                } else {
                    words = extract_u32_vec(bitmask_u32_obj, "bitmask_u32");
                    if (num_rows > 0u && words.size() < size_t(num_rows) * size_t(words_per_row)) {
                        throw std::invalid_argument("upload_verify_grammar_bitmask: bitmask sequence smaller than num_rows * words_per_row");
                    }
                    ptr = words.data();
                }
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.upload_verify_grammar_bitmask(cb_ring_idx, ptr, num_rows, words_per_row, err);
                }
                nb::dict d;
                d["ok"] = ok;
                d["error"] = err;
                d["ring_slot"] = cb_ring_idx % uint64_t(kNumDescriptorSlots);
                d["slot_gpu_addr"] = ok ? self.verify_grammar_bitmask_slot_gpu_addr(cb_ring_idx) : 0ULL;
                return d;
            },
            "cb_ring_idx"_a, "bitmask_u32"_a, "num_rows"_a,
            "words_per_row"_a = kP9GrammarWordsPerRow)
        .def(
            "verify_grammar_bitmask_ring_info",
            [](const v41::IntegratedForwardEngine& self) {
                nb::dict d;
                d["ring_slots"] = kNumDescriptorSlots;
                d["cap_rows"] = kVerifyStageCapM;
                d["words_per_row"] = kP9GrammarWordsPerRow;
                d["slot_stride_bytes"] = self.verify_grammar_bitmask_slot_stride_bytes();
                d["ring_bytes"] = self.verify_grammar_bitmask_ring_bytes();
                d["alignment_bytes"] = 256u;
                return d;
            })
        .def(
            "upload_tier1_dfa_table",
            [extract_u8_vec, extract_u16_vec, extract_u32_vec](
                v41::IntegratedForwardEngine& self,
                uint32_t num_states,
                nb::object state_bitmasks_obj,
                nb::object row_offsets_obj,
                nb::object trans_tok_ids_obj,
                nb::object trans_next_states_obj,
                nb::object default_next_obj,
                nb::object accepting_obj) {
                auto masks = extract_u32_vec(state_bitmasks_obj, "state_bitmasks");
                auto offs = extract_u32_vec(row_offsets_obj, "row_offsets");
                auto toks = extract_u32_vec(trans_tok_ids_obj, "trans_tok_ids");
                auto nxts = extract_u16_vec(trans_next_states_obj, "trans_next_states");
                auto defs = extract_u16_vec(default_next_obj, "default_next");
                auto accs = extract_u8_vec(accepting_obj, "accepting");
                if (toks.size() != nxts.size()) {
                    throw std::invalid_argument("upload_tier1_dfa_table: trans_tok_ids and trans_next_states length mismatch");
                }
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.upload_tier1_dfa_table(
                        num_states,
                        masks.data(), masks.size(),
                        offs.data(), offs.size(),
                        toks.data(), nxts.data(), toks.size(),
                        defs.data(), defs.size(),
                        accs.data(), accs.size(),
                        err);
                }
                nb::dict d;
                d["ok"] = ok;
                d["error"] = err;
                d["num_states"] = self.tier1_dfa_num_states();
                d["bitmask_bytes"] = kP9Tier1DfaBitmaskBytes;
                return d;
            },
            "num_states"_a, "state_bitmasks"_a, "row_offsets"_a,
            "trans_tok_ids"_a, "trans_next_states"_a, "default_next"_a, "accepting"_a)
        .def("clear_tier1_dfa_table", &v41::IntegratedForwardEngine::clear_tier1_dfa_table)
        .def("has_tier1_dfa_table", &v41::IntegratedForwardEngine::has_tier1_dfa_table)
        .def("tier1_dfa_num_states", &v41::IntegratedForwardEngine::tier1_dfa_num_states)
        .def(
            "set_tier1_dfa_slot_states",
            [extract_u16_vec, extract_u32_vec](
                v41::IntegratedForwardEngine& self,
                nb::object active_slots_obj,
                nb::object states_obj) {
                auto slots = extract_u16_vec(active_slots_obj, "active_slots");
                auto states = extract_u32_vec(states_obj, "states");
                if (slots.size() != states.size()) {
                    throw std::invalid_argument("set_tier1_dfa_slot_states: active_slots and states length mismatch");
                }
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.set_tier1_dfa_slot_states(slots.data(), states.data(), slots.size(), err);
                }
                if (!ok) throw std::runtime_error(err);
                return true;
            },
            "active_slots"_a, "states"_a)
        .def(
            "read_tier1_dfa_slot_states",
            [extract_u16_vec](
                const v41::IntegratedForwardEngine& self,
                nb::object active_slots_obj) {
                auto slots = extract_u16_vec(active_slots_obj, "active_slots");
                std::vector<uint32_t> states;
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.read_tier1_dfa_slot_states(slots.data(), slots.size(), states, err);
                }
                if (!ok) throw std::runtime_error(err);
                return states;
            },
            "active_slots"_a)
        .def(
            "submit_speculative_2deep_serial",
            [extract_i32_vec, extract_u16_vec, extract_u32_vec](
                v41::IntegratedForwardEngine& self,
                nb::object active_slots_obj,
                nb::object draft_tokens_obj,
                nb::object seq_lens_obj,
                nb::object seq_start_pos_obj,
                uint32_t k_draft,
                float temperature,
                float top_p,
                uint32_t top_k,
                float min_p,
                uint32_t min_tokens_to_keep,
                bool needs_kernel1b,
                int32_t eos_token_id,
                bool run_target_verify,
                bool sam_bypass,
                bool append_context,
                uint32_t reserve_ahead_tokens,
                bool enable_tpos_2deep_ring,
                nb::object supplied_target_argmax_obj,
                nb::object supplied_target_lse_obj,
                nb::object supplied_draft_logits_obj,
                nb::object supplied_draft_lse_obj,
                nb::object supplied_target_logits_obj,
                bool force_append_context) {
                auto extract_f32_vec = [](nb::object obj, const char* name) -> std::vector<float> {
                    if (obj.is_none()) return {};
                    PyBufView bv;
                    if (bv.acquire(obj)) {
                        if (!bv.is_f32_or_raw_bytes() || (bv.nbytes() % sizeof(float)) != 0u) {
                            throw std::invalid_argument(std::string(name) + ": expected contiguous float32 buffer");
                        }
                        const size_t n = bv.nbytes() / sizeof(float);
                        const auto* p = reinterpret_cast<const float*>(bv.ptr());
                        return (n > 0u && p != nullptr) ? std::vector<float>(p, p + n) : std::vector<float>{};
                    }
                    return nb::cast<std::vector<float>>(obj);
                };
                v41::SpeculativeStepRequest sreq{};
                sreq.active_slots = extract_u16_vec(active_slots_obj, "active_slots");
                sreq.draft_tokens = extract_i32_vec(draft_tokens_obj, "draft_tokens");
                if (!seq_lens_obj.is_none()) sreq.seq_lens = extract_u32_vec(seq_lens_obj, "seq_lens");
                if (!seq_start_pos_obj.is_none()) sreq.seq_start_pos = extract_i32_vec(seq_start_pos_obj, "seq_start_pos");
                sreq.k_draft = k_draft;
                sreq.temperature = temperature;
                sreq.top_p = top_p;
                sreq.top_k = top_k;
                sreq.min_p = min_p;
                sreq.min_tokens_to_keep = std::max<uint32_t>(1u, min_tokens_to_keep);
                sreq.needs_kernel1b = needs_kernel1b;
                sreq.eos_token_id = eos_token_id;
                sreq.run_target_verify = run_target_verify;
                sreq.sam_bypass = sam_bypass;
                sreq.append_context = append_context;
                sreq.force_append_context = force_append_context;
                sreq.reserve_ahead_tokens = reserve_ahead_tokens;
                sreq.enable_2deep_serial = true;
                sreq.enable_tpos_2deep_ring = enable_tpos_2deep_ring;
                if (!supplied_target_argmax_obj.is_none()) {
                    sreq.supplied_target_argmax = extract_u32_vec(supplied_target_argmax_obj, "supplied_target_argmax");
                }
                if (!supplied_target_lse_obj.is_none()) {
                    sreq.supplied_target_lse = extract_f32_vec(supplied_target_lse_obj, "supplied_target_lse");
                }
                if (!supplied_draft_logits_obj.is_none()) {
                    sreq.supplied_draft_logits = extract_f32_vec(supplied_draft_logits_obj, "supplied_draft_logits");
                }
                if (!supplied_draft_lse_obj.is_none()) {
                    sreq.supplied_draft_lse = extract_f32_vec(supplied_draft_lse_obj, "supplied_draft_lse");
                }
                if (!supplied_target_logits_obj.is_none()) {
                    sreq.supplied_target_logits = extract_f32_vec(supplied_target_logits_obj, "supplied_target_logits");
                }
                v41::Speculative2DeepHandle h{};
                {
                    nb::gil_scoped_release release;
                    h = self.submit_speculative_2deep_serial(sreq);
                }
                nb::dict d;
                d["ok"] = h.ok;
                d["error"] = h.error;
                d["cycle_id"] = h.cycle_id;
                d["cb_slot"] = h.cb_slot;
                d["signal_val"] = h.signal_val;
                d["drafted"] = h.drafted;
                d["is_stochastic"] = h.is_stochastic;
                d["batch_size"] = h.batch_size;
                d["k_steps"] = h.k_steps;
                d["active_slots"] = h.active_slots;
                return d;
            },
            "active_slots"_a, "draft_tokens"_a,
            "seq_lens"_a = nb::none(), "seq_start_pos"_a = nb::none(),
            "k_draft"_a = 5u, "temperature"_a = 0.0f,
            "top_p"_a = 1.0f, "top_k"_a = 0u, "min_p"_a = 0.0f, "min_tokens_to_keep"_a = 1u,
            "needs_kernel1b"_a = false, "eos_token_id"_a = -1,
            "run_target_verify"_a = true, "sam_bypass"_a = false,
            "append_context"_a = true, "reserve_ahead_tokens"_a = 0u,
            "enable_tpos_2deep_ring"_a = false,
            "supplied_target_argmax"_a = nb::none(), "supplied_target_lse"_a = nb::none(),
            "supplied_draft_logits"_a = nb::none(), "supplied_draft_lse"_a = nb::none(),
            "supplied_target_logits"_a = nb::none(),
            "force_append_context"_a = false)
        .def(
            "reap_speculative_2deep_serial",
            [](v41::IntegratedForwardEngine& self, const nb::dict& handle_dict, uint64_t timeout_ms) {
                v41::Speculative2DeepHandle h{};
                h.ok = nb::cast<bool>(handle_dict["ok"]);
                h.cycle_id = nb::cast<uint64_t>(handle_dict["cycle_id"]);
                h.cb_slot = nb::cast<uint32_t>(handle_dict["cb_slot"]);
                h.signal_val = nb::cast<uint64_t>(handle_dict["signal_val"]);
                h.drafted = nb::cast<bool>(handle_dict["drafted"]);
                h.is_stochastic = nb::cast<bool>(handle_dict["is_stochastic"]);
                h.batch_size = nb::cast<uint32_t>(handle_dict["batch_size"]);
                h.k_steps = nb::cast<uint32_t>(handle_dict["k_steps"]);
                h.active_slots = nb::cast<std::vector<uint16_t>>(handle_dict["active_slots"]);
                v41::SpeculativeStepResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.reap_speculative_2deep_serial(h, timeout_ms);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["cycle_id"] = r.cycle_id;
                d["cb_slot"] = r.cb_slot;
                d["signal_val"] = r.signal_val;
                d["accepted_counts"] = r.accepted_counts;
                d["emitted_tokens"] = r.emitted_tokens;
                d["conf_logits"] = r.conf_logits;
                d["next_draft_tokens"] = r.next_draft_tokens;
                d["slot_pos_after"] = r.slot_pos_after;
                d["gpu_ms"] = r.gpu_ms;
                d["cpu_gap_us"] = r.cpu_gap_us;
                d["kernel1b_fallback"] = r.kernel1b_fallback;
                d["overflow"] = r.overflow;
                d["deferred_admission_required"] = r.deferred_admission_required;
                return d;
            },
            "handle"_a, "timeout_ms"_a = 30000ULL)
        .def(
            "rollback_2deep_discarded_slots",
            [](v41::IntegratedForwardEngine& self, uint32_t cb_slot, uint32_t restore_slot_mask) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.rollback_2deep_discarded_slots(cb_slot, restore_slot_mask, err);
                }
                if (!ok) throw std::runtime_error(err);
                return true;
            },
            "cb_slot"_a, "restore_slot_mask"_a)
        .def(
            "drain_2deep_ring",
            [](v41::IntegratedForwardEngine& self, uint64_t timeout_ms) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.drain_2deep_ring(timeout_ms, err);
                }
                if (!ok) throw std::runtime_error(err);
                return true;
            },
            "timeout_ms"_a = 30000ULL)
        .def("in_flight_cb_count", [](const v41::IntegratedForwardEngine& self) {
            nb::gil_scoped_release release;
            return self.in_flight_cb_count();
        })
        .def("sample_clpc_energy_json", [](v41::IntegratedForwardEngine& self, uint32_t window_ms) {
            nb::gil_scoped_release release;
            return self.sample_clpc_energy_json(window_ms);
        }, "window_ms"_a = 50u)
        .def(
            "set_np3_mode1_active",
            [](v41::IntegratedForwardEngine& self, bool active) {
                nb::gil_scoped_release release;
                self.set_np3_mode1_active(active);
            },
            "active"_a)
        .def(
            "init_ane_bridge",
            [](v41::IntegratedForwardEngine& self,
               uint32_t num_slots,
               uint32_t in_channels,
               uint32_t out_channels,
               uint32_t seq_len,
               bool dual_die,
               bool np3_mode1_active,
               double base_wired_gib,
               double ring_gib,
               double extra_ane_gib,
               double vit_aned_fp16_gib) {
                v41::ane::AneRingConfig cfg{};
                cfg.num_slots = num_slots;
                cfg.in_channels = in_channels;
                cfg.out_channels = out_channels;
                cfg.seq_len = seq_len;
                cfg.dual_die = dual_die;
                cfg.ram_input.np3_mode1_active = np3_mode1_active;
                cfg.ram_input.base_wired_gib = base_wired_gib;
                cfg.ram_input.ring_gib = ring_gib;
                cfg.ram_input.extra_ane_gib = extra_ane_gib;
                cfg.ram_input.vit_aned_fp16_gib = vit_aned_fp16_gib;
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.init_ane_bridge(cfg, np3_mode1_active, err);
                }
                if (!ok) throw std::runtime_error(err);
                return true;
            },
            "num_slots"_a = v41::ane::kDefaultRingSlots,
            "in_channels"_a = 64u,
            "out_channels"_a = 64u,
            "seq_len"_a = 256u,
            "dual_die"_a = true,
            "np3_mode1_active"_a = false,
            "base_wired_gib"_a = 472.116,
            "ring_gib"_a = 0.3125,
            "extra_ane_gib"_a = 0.0,
            "vit_aned_fp16_gib"_a = v41::ane::kNp12VitAnedFp16GiB)
        .def(
            "drain_ane_bridge",
            [](v41::IntegratedForwardEngine& self, uint64_t timeout_ms) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.drain_ane_bridge(timeout_ms, err);
                }
                if (!ok) throw std::runtime_error(err);
                return true;
            },
            "timeout_ms"_a = uint64_t(v41::ane::kDefaultWatchdogMs))
        .def(
            "ane_bridge_status",
            [](const v41::IntegratedForwardEngine& self) {
                nb::dict d;
                d["initialized"] = self.ane_bridge_is_initialized();
                d["quarantined"] = self.ane_bridge_is_quarantined();
                d["fallback_to_cpu_wait"] = self.ane_bridge_fallback_to_cpu_wait();
                d["ring_bytes"] = self.ane_bridge_ring_bytes();
                return d;
            })
        .def(
            "set_ane_bank_w0_h4_gate",
            [](v41::IntegratedForwardEngine& self,
               bool ane_threshold_cleared,
               bool l14_engram_cleared,
               bool dual_die_non_aliasing_ok,
               bool r1_r5_zero_nan_ok,
               double measured_i1536_tflops,
               double measured_l14_tflops,
               double pair_over_solo_ratio,
               double clpc_soak_droop_pct) {
                v41::up3_p10::AneW0H4GateState st{};
                st.ane_threshold_cleared = ane_threshold_cleared;
                st.l14_engram_cleared = l14_engram_cleared;
                st.dual_die_non_aliasing_ok = dual_die_non_aliasing_ok;
                st.r1_r5_zero_nan_ok = r1_r5_zero_nan_ok;
                st.measured_i1536_tflops = measured_i1536_tflops;
                st.measured_l14_tflops = measured_l14_tflops;
                st.pair_over_solo_ratio = pair_over_solo_ratio;
                st.clpc_soak_droop_pct = clpc_soak_droop_pct;
                nb::gil_scoped_release release;
                self.set_ane_bank_w0_h4_gate(st);
            },
            "ane_threshold_cleared"_a = false,
            "l14_engram_cleared"_a = false,
            "dual_die_non_aliasing_ok"_a = false,
            "r1_r5_zero_nan_ok"_a = false,
            "measured_i1536_tflops"_a = 0.0,
            "measured_l14_tflops"_a = 0.0,
            "pair_over_solo_ratio"_a = 0.0,
            "clpc_soak_droop_pct"_a = 0.0)
        .def(
            "set_enable_coarse_armb",
            [](v41::IntegratedForwardEngine& self, bool enable) {
                nb::gil_scoped_release release;
                self.set_enable_coarse_armb(enable);
            },
            "enable"_a)
        .def(
            "ane_bank_status",
            [](const v41::IntegratedForwardEngine& self) {
                const auto st = self.ane_bank_w0_h4_gate();
                std::string budget_err;
                const bool budget_ok = self.validate_ane_primary_bank_budget(budget_err);
                nb::dict d;
                d["ane_threshold_cleared"] = st.ane_threshold_cleared;
                d["l14_engram_cleared"] = st.l14_engram_cleared;
                d["dual_die_non_aliasing_ok"] = st.dual_die_non_aliasing_ok;
                d["r1_r5_zero_nan_ok"] = st.r1_r5_zero_nan_ok;
                d["measured_i1536_tflops"] = st.measured_i1536_tflops;
                d["measured_l14_tflops"] = st.measured_l14_tflops;
                d["pair_over_solo_ratio"] = st.pair_over_solo_ratio;
                d["clpc_soak_droop_pct"] = st.clpc_soak_droop_pct;
                d["enable_coarse_armb"] = self.enable_coarse_armb();
                d["primary_bank_budget_ok"] = budget_ok;
                d["primary_bank_budget_error"] = budget_err;
                return d;
            })
        .def("start_residency_telemetry", [](v41::IntegratedForwardEngine& self, uint32_t interval_ms) {
            std::string err;
            bool ok = false;
            {
                nb::gil_scoped_release release;
                ok = self.start_residency_telemetry(interval_ms, &err);
            }
            if (!ok) throw std::runtime_error(err);
            return true;
        }, "interval_ms"_a = v41::kDefaultResidencyPollIntervalMs)
        .def("stop_residency_telemetry", [](v41::IntegratedForwardEngine& self) {
            nb::gil_scoped_release release;
            self.stop_residency_telemetry();
        })
        .def("latest_residency_telemetry_json", [](const v41::IntegratedForwardEngine& self) {
            nb::gil_scoped_release release;
            return self.latest_residency_telemetry_json();
        })
        .def(
            "grow_kv_slab_if_needed",
            [](v41::IntegratedForwardEngine& self) {
                v41::GrowKvSlabResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.grow_kv_slab_if_needed();
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["grew"] = r.grew;
                d["active_kv_slabs"] = r.active_kv_slabs;
                d["n_kv_pages_cap"] = r.n_kv_pages_cap;
                d["active_sets_on_queue"] = r.active_sets_on_queue;
                d["error"] = r.error;
                return d;
            })
        .def(
            "reservation_fcfs_enqueue",
            [](v41::IntegratedForwardEngine& self, uint64_t req_id,
               uint32_t prompt_pages, uint32_t decode_lease_pages) {
                nb::gil_scoped_release release;
                return self.reservation_fcfs_enqueue(req_id, prompt_pages, decode_lease_pages);
            },
            "req_id"_a, "prompt_pages"_a, "decode_lease_pages"_a = kDecodeLease2048Pages)
        .def(
            "reservation_fcfs_try_admit",
            [](v41::IntegratedForwardEngine& self, bool allow_easy_backfill) {
                uint64_t admitted_id = 0ULL;
                bool admitted = false;
                {
                    nb::gil_scoped_release release;
                    admitted = self.reservation_fcfs_try_admit(admitted_id, allow_easy_backfill);
                }
                nb::dict d;
                d["admitted"] = admitted;
                d["req_id"] = admitted_id;
                return d;
            },
            "allow_easy_backfill"_a = true)
        .def(
            "reservation_fcfs_consume",
            [](v41::IntegratedForwardEngine& self, uint64_t req_id, uint32_t pages_allocated) {
                nb::gil_scoped_release release;
                return self.reservation_fcfs_consume(req_id, pages_allocated);
            },
            "req_id"_a, "pages_allocated"_a)
        .def(
            "reservation_fcfs_release",
            [](v41::IntegratedForwardEngine& self, uint64_t req_id) {
                nb::gil_scoped_release release;
                return self.reservation_fcfs_release(req_id);
            },
            "req_id"_a)
        .def(
            "reservation_fcfs_reserve_decode_lease",
            [](v41::IntegratedForwardEngine& self, uint64_t req_id, uint32_t lease_pages) {
                nb::gil_scoped_release release;
                return self.reservation_fcfs_reserve_decode_lease(req_id, lease_pages);
            },
            "req_id"_a, "lease_pages"_a = kDecodeLease2048Pages)
        .def(
            "reservation_fcfs_stats",
            [](const v41::IntegratedForwardEngine& self) {
                v41::ReservationStatsResult s{};
                {
                    nb::gil_scoped_release release;
                    s = self.reservation_fcfs_stats();
                }
                nb::dict d;
                d["admission_page_limit"] = s.admission_page_limit;
                d["free_kv_pages"] = s.free_kv_pages;
                d["available_admission_pages"] = s.available_admission_pages;
                d["reserved_pages"] = s.reserved_pages;
                d["queued_reservations"] = s.queued_reservations;
                d["active_kv_slabs"] = s.active_kv_slabs;
                d["max_kv_slabs"] = s.max_kv_slabs;
                d["preemptions_performed"] = s.preemptions_performed;
                return d;
            })
        .def(
            "preempt_slot_to_host",
            [](v41::IntegratedForwardEngine& self, uint16_t slot_id) {
                uint64_t snap_id = 0ULL;
                uint32_t freed = 0u;
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.preempt_slot_to_host(slot_id, snap_id, freed, err);
                }
                nb::dict d;
                d["ok"] = ok;
                d["snapshot_id"] = snap_id;
                d["pages_freed"] = freed;
                d["error"] = err;
                return d;
            },
            "slot_id"_a)
        .def(
            "restore_preempted_slot",
            [](v41::IntegratedForwardEngine& self, uint16_t dst_slot, uint64_t snapshot_id) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.restore_preempted_slot(dst_slot, snapshot_id, err);
                }
                nb::dict d;
                d["ok"] = ok;
                d["error"] = err;
                return d;
            },
            "dst_slot"_a, "snapshot_id"_a)
        .def(
            "set_ksched1_enabled",
            [](v41::IntegratedForwardEngine& self, bool enabled) {
                self.set_ksched1_enabled(enabled);
            },
            "enabled"_a)
        .def(
            "ksched1_enabled",
            [](const v41::IntegratedForwardEngine& self) {
                return self.ksched1_enabled();
            })
        .def(
            "set_ksched1_t_gt0_enabled",
            [](v41::IntegratedForwardEngine& self, bool enabled) {
                self.set_ksched1_t_gt0_enabled(enabled);
            },
            "enabled"_a)
        .def(
            "ksched1_t_gt0_enabled",
            [](const v41::IntegratedForwardEngine& self) {
                return self.ksched1_t_gt0_enabled();
            })
        .def(
            "set_avail_clean_gib",
            [](v41::IntegratedForwardEngine& self, double avail_clean_gib) {
                self.set_avail_clean_gib(avail_clean_gib);
            },
            "avail_clean_gib"_a)
        .def(
            "set_cb_fence_state",
            [](v41::IntegratedForwardEngine& self, uint64_t submitted_cb_seq, uint64_t alloc_ev_seq) {
                self.set_cb_fence_state(submitted_cb_seq, alloc_ev_seq);
            },
            "submitted_cb_seq"_a, "alloc_ev_seq"_a)
        .def(
            "record_cb_fence_complete",
            [](v41::IntegratedForwardEngine& self, uint64_t alloc_ev_seq) {
                return self.record_cb_fence_complete(alloc_ev_seq);
            },
            "alloc_ev_seq"_a)
        .def(
            "note_freed_ring_signal",
            [](v41::IntegratedForwardEngine& self, uint32_t cb_slot, uint64_t cb_seq) {
                self.note_freed_ring_signal(cb_slot, cb_seq);
            },
            "cb_slot"_a, "cb_seq"_a)
        .def(
            "attach_case_c_reader",
            [](v41::IntegratedForwardEngine& self, uint16_t slot_id, uint64_t alloc_ev_seq, uint64_t cur_step) {
                return self.attach_case_c_reader(slot_id, alloc_ev_seq, cur_step);
            },
            "slot_id"_a, "alloc_ev_seq"_a, "cur_step"_a)
        .def(
            "detach_case_c_reader",
            [](v41::IntegratedForwardEngine& self, uint16_t slot_id) {
                return self.detach_case_c_reader(slot_id);
            },
            "slot_id"_a)
        .def(
            "release_frozen_slot",
            [](v41::IntegratedForwardEngine& self, uint16_t slot_id, uint64_t cur_cb_seq) {
                return self.release_frozen_slot(slot_id, cur_cb_seq);
            },
            "slot_id"_a, "cur_cb_seq"_a)
        .def(
            "begin_pre_staging",
            [](v41::IntegratedForwardEngine& self, const std::vector<uint32_t>& target_pages) {
                return self.begin_pre_staging(target_pages);
            },
            "target_pages"_a)
        .def(
            "mark_ready_to_admit",
            [](v41::IntegratedForwardEngine& self, uint16_t slot_id) {
                return self.mark_ready_to_admit(slot_id);
            },
            "slot_id"_a)
        .def(
            "promote_ready_to_active",
            [](v41::IntegratedForwardEngine& self, uint16_t slot_id) {
                return self.promote_ready_to_active(slot_id);
            },
            "slot_id"_a)
        .def(
            "abort_pre_staging",
            [](v41::IntegratedForwardEngine& self, uint16_t slot_id) {
                return self.abort_pre_staging(slot_id);
            },
            "slot_id"_a)
        .def(
            "writers_must_yield",
            [](const v41::IntegratedForwardEngine& self) {
                return self.writers_must_yield();
            })
        .def(
            "add_stop_table_global_eos",
            [](v41::IntegratedForwardEngine& self, uint32_t token_id) {
                self.add_stop_table_global_eos(token_id);
            },
            "token_id"_a)
        .def(
            "set_stop_table_slot_stops",
            [](v41::IntegratedForwardEngine& self,
               uint32_t slot_id,
               const std::vector<uint32_t>& stop_tokens,
               int32_t remaining_max_tokens) {
                return self.set_stop_table_slot_stops(slot_id, stop_tokens, remaining_max_tokens);
            },
            "slot_id"_a, "stop_tokens"_a, "remaining_max_tokens"_a)
        .def(
            "submit_persist_snapshot",
            [](v41::IntegratedForwardEngine& self, uint16_t slot_id, uint64_t cb_seq, bool release_after) {
                return self.submit_persist_snapshot(slot_id, cb_seq, release_after);
            },
            "slot_id"_a, "cb_seq"_a, "release_after"_a = false)
        .def(
            "persist_pool_completed_tasks",
            [](const v41::IntegratedForwardEngine& self) {
                return self.persist_pool_completed_tasks();
            })
        .def(
            "heartbeat_stats",
            [](const v41::IntegratedForwardEngine& self) {
                const auto h = self.heartbeat_stats();
                nb::dict d;
                d["running"] = h.running;
                d["refresh_count"] = h.refresh_count;
                d["skipped_busy_sets"] = h.skipped_busy_sets;
                d["skipped_pressure_count"] = h.skipped_pressure_count;
                d["last_duration_us"] = h.last_duration_us;
                d["memory_pressure_critical"] = h.memory_pressure_critical;
                d["recommended_max_working_set_bytes"] = h.recommended_max_working_set_bytes;
                return d;
            })
        .def(
            "residency_summary",
            [](const v41::IntegratedForwardEngine& self) {
                v41::ResidencySummaryResult s{};
                {
                    nb::gil_scoped_release release;
                    s = self.residency_summary();
                }
                nb::dict d;
                d["arena_stats"] = residency_stats_to_dict(s.arena_stats);
                d["recommended_max_working_set_bytes"] = s.recommended_max_working_set_bytes;
                d["current_allocated_bytes"] = s.current_allocated_bytes;
                d["engram_l1_slab_bytes"] = std::vector<uint64_t>(s.engram_l1_slab_bytes.begin(), s.engram_l1_slab_bytes.end());
                d["engram_l14_slab_bytes"] = std::vector<uint64_t>(s.engram_l14_slab_bytes.begin(), s.engram_l14_slab_bytes.end());
                d["engram_paired_set_bytes"] = std::vector<uint64_t>(s.engram_paired_set_bytes.begin(), s.engram_paired_set_bytes.end());
                d["engram_l1_total_bytes"] = s.engram_l1_total_bytes;
                d["engram_l1_meta_bytes"] = s.engram_l1_meta_bytes;
                d["engram_l14_total_bytes"] = s.engram_l14_total_bytes;
                d["engram_l14_meta_bytes"] = s.engram_l14_meta_bytes;
                d["engram_ecf4_total_bytes"] = s.engram_ecf4_total_bytes;
                d["dspark_set12_bytes"] = s.dspark_set12_bytes;
                d["dspark_residency_set_id"] = s.dspark_residency_set_id;
                d["active_kv_slabs"] = s.active_kv_slabs;
                d["max_kv_slabs"] = s.max_kv_slabs;
                d["n_kv_pages_cap"] = s.n_kv_pages_cap;
                d["kv_residency_set_count"] = s.kv_residency_set_count;
                d["idx_residency_set_count"] = s.idx_residency_set_count;
                d["cow_clones_performed"] = s.cow_clones_performed;
                d["gpu_freed_pages_drained"] = s.gpu_freed_pages_drained;
                d["scratch_set_bytes"] = s.scratch_set_bytes;
                return d;
            })
        .def("is_quarantined", &v41::IntegratedForwardEngine::is_quarantined)
        .def_static("quarantined_engine_count", &v41::IntegratedForwardEngine::quarantined_engine_count)
        .def("test_force_quarantine_next_close", &v41::IntegratedForwardEngine::test_force_quarantine_next_close, "enable"_a)
        .def(
            "verify_all_8_pillars_single_cb",
            [](v41::IntegratedForwardEngine& self) {
                v41::IntegratedSingleCbParityResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.verify_all_8_pillars_single_cb();
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["num_pillars_dispatched_single_cb"] = r.num_pillars_dispatched_single_cb;
                d["total_dispatches_in_single_cb"] = r.total_dispatches_in_single_cb;
                d["single_cb_gpu_ms"] = r.single_cb_gpu_ms;
                d["single_cb_wall_ms"] = r.single_cb_wall_ms;
                d["p7_embed_bit_mismatches"] = r.p7_embed_bit_mismatches;
                d["p7_engram_ecf4_bit_mismatches"] = r.p7_engram_ecf4_bit_mismatches;
                d["p8_mhc_neg0_preserved"] = r.p8_mhc_neg0_preserved;
                d["p8_mhc_h_max_bf16_ulp"] = r.p8_mhc_h_max_bf16_ulp;
                d["p8_mhc_h_max_abs_err"] = r.p8_mhc_h_max_abs_err;
                d["p8_mhc_pre_max_abs_err"] = r.p8_mhc_pre_max_abs_err;
                d["p8_mhc_post_max_abs_err"] = r.p8_mhc_post_max_abs_err;
                d["p8_mhc_comb_max_abs_err"] = r.p8_mhc_comb_max_abs_err;
                d["p4_wqa_rel_l2"] = r.p4_wqa_rel_l2;
                d["p4_wkv_rel_l2"] = r.p4_wkv_rel_l2;
                d["p5_idx_mismatches"] = r.p5_idx_mismatches;
                d["p2_attn_max_bf16_ulp"] = r.p2_attn_max_bf16_ulp;
                d["p2_attn_rel_l2"] = r.p2_attn_rel_l2;
                d["p6_csa2_epi_bit_mismatches"] = r.p6_csa2_epi_bit_mismatches;
                d["p6_csa2_epi_rel_l2"] = r.p6_csa2_epi_rel_l2;
                d["p8_gate_top6_mismatches"] = r.p8_gate_top6_mismatches;
                d["p8_gate_weight_max_err"] = r.p8_gate_weight_max_err;
                d["p8_csort_mismatches"] = r.p8_csort_mismatches;
                d["p3_moe_rel_l2"] = r.p3_moe_rel_l2;
                d["p7_head_rel_l2"] = r.p7_head_rel_l2;
                d["arena_active_sets"] = r.arena_active_sets;
                return d;
            })
        .def(
            "verify_hybrid_engram_callback_wiring",
            [](v41::IntegratedForwardEngine& self, uint64_t synthetic_slab_bytes) {
                v41::HybridCallbackWiringResult r{};
                {
                    nb::gil_scoped_release release;
                    r = self.verify_hybrid_engram_callback_wiring(synthetic_slab_bytes);
                }
                nb::dict d;
                d["ok"] = r.ok;
                d["error"] = r.error;
                d["initial_mode"] = r.initial_mode;
                d["after_promote_mode"] = r.after_promote_mode;
                d["after_kv_pressure_mode"] = r.after_kv_pressure_mode;
                d["peak_active_sets"] = r.peak_active_sets;
                d["detach_preceded_grow"] = r.detach_preceded_grow;
                d["callback_invoked_hybrid"] = r.callback_invoked_hybrid;
                d["callback_invoked_promote"] = r.callback_invoked_promote;
                return d;
            },
            "synthetic_slab_bytes"_a = 65536ULL)
        .def(
            "open_disk_engram_table",
            [](v41::IntegratedForwardEngine& self, uint32_t table_idx,
               const std::string& safetensors_path, const std::string& weight_key,
               const std::string& scale_key) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.open_disk_engram_table(
                        table_idx, safetensors_path, weight_key, scale_key, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return true;
            },
            "table_idx"_a, "safetensors_path"_a, "weight_key"_a, "scale_key"_a)
        .def(
            "gather_disk_engram_rows_bf16",
            [](const v41::IntegratedForwardEngine& self, uint32_t table_idx,
               const std::vector<uint32_t>& row_ids) {
                const uint32_t n = static_cast<uint32_t>(row_ids.size());
                std::string out_buf(size_t(n) * 256u * 2u, '\0');
                double elapsed_ms = 0.0;
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.gather_disk_engram_rows_bf16(
                        table_idx, row_ids.data(), n,
                        reinterpret_cast<uint16_t*>(out_buf.data()), elapsed_ms, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                nb::dict d;
                d["rows_bf16_bytes"] = nb::bytes(out_buf.data(), out_buf.size());
                d["num_rows"] = n;
                d["elapsed_ms"] = elapsed_ms;
                return d;
            },
            "table_idx"_a, "row_ids"_a)
        .def(
            "set_engram_mode_hybrid_ssd",
            [](v41::IntegratedForwardEngine& self) {
                self.set_engram_mode_hybrid_ssd();
            })
        .def(
            "set_tb3_opt_in_config",
            [](v41::IntegratedForwardEngine& self, uint32_t engram_codec_mode,
               uint32_t pq_code_bytes, bool moe_q3_g64) {
                self.set_tb3_opt_in_config(engram_codec_mode, pq_code_bytes, moe_q3_g64);
            },
            "engram_codec_mode"_a, "pq_code_bytes"_a = 16u, "moe_q3_g64"_a = false)
        .def(
            "tb3_opt_in_status",
            [](const v41::IntegratedForwardEngine& self) {
                nb::dict d;
                d["engram_codec_mode"] = self.tb3_engram_codec_mode();
                d["pq_code_bytes"] = self.tb3_pq_code_bytes();
                d["moe_q3_g64"] = self.tb3_moe_q3_g64_enabled();
                return d;
            })
        .def(
            "evaluate_engram_policy",
            [](v41::IntegratedForwardEngine& self, double disk_engram_ms,
               double bottleneck_threshold_ms, double active_kv_gib,
               bool allow_promote) {
                uint32_t mode_out = 0;
                bool transitioned = false;
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.evaluate_engram_policy(
                        disk_engram_ms, bottleneck_threshold_ms, active_kv_gib,
                        mode_out, transitioned, err, allow_promote);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return mode_out;
            },
            "disk_engram_ms"_a, "bottleneck_threshold_ms"_a, "active_kv_gib"_a,
            "allow_promote"_a = false)
        .def(
            "read_scratch_bytes",
            [](const v41::IntegratedForwardEngine& self, const std::string& name,
               uint64_t byte_offset, uint64_t byte_len) {
                std::vector<uint8_t> out;
                std::string err;
                bool ok = false;
                {
                    // NP-1 (RT1-D1-12): release GIL strictly around forward_mu + copy; construct nb::bytes WITH GIL held!
                    nb::gil_scoped_release release;
                    ok = self.read_scratch_bytes(name, byte_offset, byte_len, out, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return nb::bytes(reinterpret_cast<const char*>(out.data()), out.size());
            },
            "name"_a, "byte_offset"_a = 0ULL, "byte_len"_a = 0ULL)
        .def(
            "get_scratch_capacities",
            [](const v41::IntegratedForwardEngine& self) {
                const auto c = self.get_scratch_capacities();
                nb::dict d;
                d["cap_tokens"] = c.cap_tokens;
                d["cap_p6_pool_total"] = c.cap_p6_pool_total;
                d["verify_pool_bf_rows"] = c.verify_pool_bf_rows;
                d["verify_union_idx_rows"] = c.verify_union_idx_rows;
                d["p6_unpack_pool_bytes"] = c.p6_unpack_pool_bytes;
                d["verify_pool_bf_bytes"] = c.verify_pool_bf_bytes;
                return d;
            })
        .def(
            "profile_b1_stages",
            [](v41::IntegratedForwardEngine& self, uint16_t slot_id,
               uint32_t warmup_iters, uint32_t bench_iters) {
                std::vector<std::pair<std::string, double>> out_ms;
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.profile_b1_stages(slot_id, warmup_iters, bench_iters, out_ms, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                nb::list res;
                for (const auto& kv : out_ms) {
                    res.append(nb::make_tuple(kv.first, kv.second));
                }
                return res;
            },
            "slot_id"_a = 0, "warmup_iters"_a = 5, "bench_iters"_a = 20)
        .def(
            "configure_opt_in_moe_k5",
            [](v41::IntegratedForwardEngine& self, bool enabled, bool allow_specdec) {
                self.configure_opt_in_moe_k5(enabled, allow_specdec);
            },
            "enabled"_a = false, "allow_specdec"_a = false)
        .def("opt_in_moe_k5_unnorm_enabled", &v41::IntegratedForwardEngine::opt_in_moe_k5_unnorm_enabled)
        .def("opt_in_moe_k5_specdec_enabled", &v41::IntegratedForwardEngine::opt_in_moe_k5_specdec_enabled)
        .def(
            "init_up5_counter_heap",
            [](v41::IntegratedForwardEngine& self,
               bool prefer_gpu_resolve,
               bool precise_granularity) {
                std::string err;
                bool ok = self.init_up5_counter_heap(prefer_gpu_resolve, precise_granularity, err);
                nb::dict d;
                d["ok"] = ok;
                d["error"] = err;
                const auto st = self.up5_telemetry_stats();
                d["counter_heap_ready"] = st.counter_heap_ready;
                d["counter_heap_gpu_resolve"] = st.counter_heap_gpu_resolve;
                d["counter_heap_total_bytes"] = st.counter_heap_total_bytes;
                d["counter_heap_freq_hz"] = st.counter_heap_freq_hz;
                return d;
            },
            "prefer_gpu_resolve"_a = true, "precise_granularity"_a = false)
        .def(
            "start_up5_telemetry",
            [](v41::IntegratedForwardEngine& self,
               uint32_t mode,
               const std::string& output_dir,
               const std::string& tenant_whitelist_csv,
               uint32_t flush_interval_ms,
               uint64_t max_shard_bytes,
               uint64_t max_dir_bytes,
               uint64_t min_free_bytes) {
                std::string err;
                bool ok = self.start_up5_telemetry(
                    mode, output_dir, tenant_whitelist_csv, flush_interval_ms,
                    max_shard_bytes, max_dir_bytes, min_free_bytes, err);
                nb::dict d;
                d["ok"] = ok;
                d["error"] = err;
                d["allocated_bytes"] = self.up5_telemetry_stats().total_allocated_bytes;
                return d;
            },
            "mode"_a = 0u,
            "output_dir"_a = "",
            "tenant_whitelist_csv"_a = "",
            "flush_interval_ms"_a = 20u,
            "max_shard_bytes"_a = 64ULL * 1024ULL * 1024ULL,
            "max_dir_bytes"_a = 4ULL * 1024ULL * 1024ULL * 1024ULL,
            "min_free_bytes"_a = 10ULL * 1024ULL * 1024ULL * 1024ULL)
        .def(
            "stop_up5_telemetry",
            [](v41::IntegratedForwardEngine& self) {
                nb::gil_scoped_release release;
                self.stop_up5_telemetry();
            })
        .def(
            "up5_telemetry_stats",
            [](const v41::IntegratedForwardEngine& self) {
                const auto st = self.up5_telemetry_stats();
                nb::dict d;
                d["mode"] = st.mode;
                d["total_allocated_bytes"] = st.total_allocated_bytes;
                d["dropped_metrics_events"] = st.dropped_metrics_events;
                d["dropped_replay_events"] = st.dropped_replay_events;
                d["dropped_replay_chunks"] = st.dropped_replay_chunks;
                d["dropped_ineligible"] = st.dropped_ineligible;
                d["flushed_metrics_events"] = st.flushed_metrics_events;
                d["flushed_replay_chunks"] = st.flushed_replay_chunks;
                d["flusher_errors"] = st.flusher_errors;
                d["worker_qos_applied"] = st.worker_qos_applied;
                d["counter_heap_ready"] = st.counter_heap_ready;
                d["counter_heap_gpu_resolve"] = st.counter_heap_gpu_resolve;
                d["counter_heap_quarantined"] = st.counter_heap_quarantined;
                d["counter_heap_total_bytes"] = st.counter_heap_total_bytes;
                d["counter_heap_freq_hz"] = st.counter_heap_freq_hz;
                return d;
            })
        .def(
            "set_up5_replay_context",
            [](v41::IntegratedForwardEngine& self,
               uint64_t target_quant_id,
               uint16_t token_map_ver,
               const std::string& tenant_id,
               bool has_vl_bias_active,
               bool pii_clean_verified,
               uint8_t engram_mode,
               const nb::bytes& drafter_sha256) {
                const auto* ptr = reinterpret_cast<const uint8_t*>(drafter_sha256.c_str());
                std::vector<uint8_t> sha(ptr, ptr + drafter_sha256.size());
                self.set_up5_replay_context(
                    target_quant_id, token_map_ver, tenant_id,
                    has_vl_bias_active, pii_clean_verified, engram_mode, sha);
            },
            "target_quant_id"_a,
            "token_map_ver"_a,
            "tenant_id"_a = "",
            "has_vl_bias_active"_a = true,
            "pii_clean_verified"_a = false,
            "engram_mode"_a = 0u,
            "drafter_sha256"_a = nb::bytes("", 0))
        .def(
            "ensure_ssd_ring_buffer",
            [](v41::IntegratedForwardEngine& self) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.ensure_ssd_ring_buffer(err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return true;
            })
        .def("ssd_ring_buffer_bytes", &v41::IntegratedForwardEngine::ssd_ring_buffer_bytes)
        .def(
            "ssd_ring_read_nocache_4t",
            [](v41::IntegratedForwardEngine& self,
               const std::string& path,
               uint64_t kv_off, uint64_t kv_len, uint64_t ring_kv_off,
               uint64_t idx_off, uint64_t idx_len, uint64_t ring_idx_off,
               bool include_win_meta,
               uint64_t win_off, uint64_t win_len, uint64_t ring_win_off,
               uint32_t num_threads) {
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.ssd_ring_read_nocache_4t(
                        path,
                        kv_off, kv_len, ring_kv_off,
                        idx_off, idx_len, ring_idx_off,
                        include_win_meta,
                        win_off, win_len, ring_win_off,
                        num_threads,
                        err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return true;
            },
            "path"_a,
            "kv_off"_a, "kv_len"_a, "ring_kv_off"_a,
            "idx_off"_a, "idx_len"_a, "ring_idx_off"_a,
            "include_win_meta"_a = false,
            "win_off"_a = 0ULL, "win_len"_a = 0ULL, "ring_win_off"_a = 0ULL,
            "num_threads"_a = 4u)
        .def(
            "dispatch_ssd_ring_scatter",
            [](v41::IntegratedForwardEngine& self,
               nb::object ring_bytes_obj,
               uint64_t ring_bytes_len,
               nb::list records_py) {
                PyBufferGuard ring_guard;
                const void* ring_src = nullptr;
                uint64_t eff_len = ring_bytes_len;
                if (ring_guard.acquire(ring_bytes_obj, PyBUF_CONTIG_RO, "ring_bytes")) {
                    const uint64_t buf_len = static_cast<uint64_t>(ring_guard.view.len);
                    if (eff_len == 0ULL) eff_len = buf_len;
                    if (eff_len > buf_len) {
                        throw std::invalid_argument("ring_bytes_len exceeds buffer length");
                    }
                    ring_src = ring_guard.view.buf;
                }
                std::vector<V41SsdScatterRecord> records;
                records.reserve(nb::len(records_py));
                for (nb::handle item : records_py) {
                    nb::tuple t = nb::cast<nb::tuple>(item);
                    const size_t n = nb::len(t);
                    if (n != 6u) {
                        throw std::invalid_argument(
                            "each scatter record must be a 6-tuple "
                            "(ring_byte_offset, dst_phys_page, kv_src_idx, row_bytes, slab_shift, flags)");
                    }
                    V41SsdScatterRecord rec{};
                    rec.ring_byte_offset = nb::cast<uint32_t>(t[0]);
                    rec.dst_phys_page = nb::cast<uint32_t>(t[1]);
                    rec.kv_src_idx = nb::cast<uint16_t>(t[2]);
                    rec.row_bytes = nb::cast<uint16_t>(t[3]);
                    rec.slab_shift = nb::cast<uint16_t>(t[4]);
                    rec.flags = nb::cast<uint16_t>(t[5]);
                    records.push_back(rec);
                }
                std::string err;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.dispatch_ssd_ring_scatter(ring_src, eff_len, records, err);
                }
                if (!ok) {
                    throw std::runtime_error(err);
                }
                return true;
            },
            "ring_bytes"_a = nb::none(),
            "ring_bytes_len"_a = 0ULL,
            "records"_a = nb::list())
        .def("close", [](v41::IntegratedForwardEngine& self) {
            nb::gil_scoped_release release;
            self.close();
        });
    m.def(
        "ssd_format6_read_nocache_4t",
        [](const std::string& path,
           uint64_t kv_off, uint64_t kv_len, nb::object kv_dst_obj,
           uint64_t idx_off, uint64_t idx_len, nb::object idx_dst_obj,
           bool include_win_meta,
           uint64_t win_off, uint64_t win_len, nb::object win_dst_obj,
           uint32_t num_threads) {
            PyBufferGuard kv_guard, idx_guard, win_guard;
            void* kv_dst = nullptr;
            void* idx_dst = nullptr;
            void* win_dst = nullptr;
            if (kv_len > 0ULL) {
                if (!kv_guard.acquire(kv_dst_obj, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS, "kv_dst") ||
                    static_cast<uint64_t>(kv_guard.view.len) < kv_len) {
                    throw std::invalid_argument("kv_dst must be a writable contiguous buffer >= kv_len");
                }
                kv_dst = kv_guard.view.buf;
            }
            if (idx_len > 0ULL) {
                if (!idx_guard.acquire(idx_dst_obj, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS, "idx_dst") ||
                    static_cast<uint64_t>(idx_guard.view.len) < idx_len) {
                    throw std::invalid_argument("idx_dst must be a writable contiguous buffer >= idx_len");
                }
                idx_dst = idx_guard.view.buf;
            }
            if (include_win_meta && win_len > 0ULL) {
                if (!win_guard.acquire(win_dst_obj, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS, "win_dst") ||
                    static_cast<uint64_t>(win_guard.view.len) < win_len) {
                    throw std::invalid_argument("win_dst must be a writable contiguous buffer >= win_len");
                }
                win_dst = win_guard.view.buf;
            }
            std::string err;
            bool ok = false;
            {
                nb::gil_scoped_release release;
                ok = v41::IntegratedForwardEngine::ssd_format6_read_nocache_4t(
                    path,
                    kv_off, kv_len, kv_dst,
                    idx_off, idx_len, idx_dst,
                    include_win_meta,
                    win_off, win_len, win_dst,
                    num_threads,
                    err);
            }
            if (!ok) {
                throw std::runtime_error(err);
            }
            return true;
        },
        "path"_a,
        "kv_off"_a, "kv_len"_a, "kv_dst"_a,
        "idx_off"_a, "idx_len"_a, "idx_dst"_a,
        "include_win_meta"_a = false,
        "win_off"_a = 0ULL, "win_len"_a = 0ULL, "win_dst"_a = nb::none(),
        "num_threads"_a = 4u);
    m.def(
        "ssd_format6_write_nocache_4t",
        [](const std::string& path,
           nb::object header_src_obj, uint64_t header_len,
           nb::object kv_src_obj, uint64_t kv_len,
           nb::object idx_src_obj, uint64_t idx_len,
           nb::object win_src_obj, uint64_t win_len,
           uint32_t num_threads) {
            PyBufferGuard header_guard, kv_guard, idx_guard, win_guard;
            const void* header_src = nullptr;
            const void* kv_src = nullptr;
            const void* idx_src = nullptr;
            const void* win_src = nullptr;
            if (header_len > 0ULL) {
                if (!header_guard.acquire(header_src_obj, PyBUF_CONTIG_RO, "header_src") ||
                    static_cast<uint64_t>(header_guard.view.len) < header_len) {
                    throw std::invalid_argument("header_src must be a contiguous buffer >= header_len");
                }
                header_src = header_guard.view.buf;
            }
            if (kv_len > 0ULL) {
                if (!kv_guard.acquire(kv_src_obj, PyBUF_CONTIG_RO, "kv_src") ||
                    static_cast<uint64_t>(kv_guard.view.len) < kv_len) {
                    throw std::invalid_argument("kv_src must be a contiguous buffer >= kv_len");
                }
                kv_src = kv_guard.view.buf;
            }
            if (idx_len > 0ULL) {
                if (!idx_guard.acquire(idx_src_obj, PyBUF_CONTIG_RO, "idx_src") ||
                    static_cast<uint64_t>(idx_guard.view.len) < idx_len) {
                    throw std::invalid_argument("idx_src must be a contiguous buffer >= idx_len");
                }
                idx_src = idx_guard.view.buf;
            }
            if (win_len > 0ULL) {
                if (!win_guard.acquire(win_src_obj, PyBUF_CONTIG_RO, "win_src") ||
                    static_cast<uint64_t>(win_guard.view.len) < win_len) {
                    throw std::invalid_argument("win_src must be a contiguous buffer >= win_len");
                }
                win_src = win_guard.view.buf;
            }
            std::string err;
            bool ok = false;
            {
                nb::gil_scoped_release release;
                ok = v41::IntegratedForwardEngine::ssd_format6_write_nocache_4t(
                    path,
                    header_src, header_len,
                    kv_src, kv_len,
                    idx_src, idx_len,
                    win_src, win_len,
                    num_threads,
                    err);
            }
            if (!ok) {
                throw std::runtime_error(err);
            }
            return true;
        },
        "path"_a,
        "header_src"_a, "header_len"_a,
        "kv_src"_a, "kv_len"_a,
        "idx_src"_a, "idx_len"_a,
        "win_src"_a, "win_len"_a,
        "num_threads"_a = 4u);
    m.def(
        "compute_block_hash_v6_cc_sha256",
        [](const std::string& model_name,
           const std::string& cache_salt,
           nb::object parent_hash_obj,
           uint32_t block_size,
           bool is_tail,
           nb::object token_i4_obj,
           nb::object encoded_extra_obj,
           const std::string& tokenizer_fp,
           const std::string& numerics_rev,
           const std::string& payload_layout,
           const std::string& quant_cfg,
           const std::string& ced_mode) {
            const bool has_parent = !parent_hash_obj.is_none();
            PyBufferGuard parent_guard, tok_guard, extra_guard;
            const uint8_t* parent_ptr = nullptr;
            size_t parent_len = 0u;
            if (has_parent) {
                if (!parent_guard.acquire(parent_hash_obj, PyBUF_CONTIG_RO, "parent_hash")) {
                    throw std::invalid_argument("parent_hash must be a contiguous buffer or None");
                }
                parent_ptr = static_cast<const uint8_t*>(parent_guard.view.buf);
                parent_len = static_cast<size_t>(parent_guard.view.len);
            }
            if (!tok_guard.acquire(token_i4_obj, PyBUF_CONTIG_RO, "token_i4_bytes")) {
                throw std::invalid_argument("token_i4_bytes must support the contiguous buffer protocol");
            }
            const size_t n_bytes = static_cast<size_t>(tok_guard.view.len);
            if ((n_bytes % sizeof(int32_t)) != 0u) {
                throw std::invalid_argument("token_i4_bytes length must be a multiple of 4");
            }
            const int32_t* tok_ptr = reinterpret_cast<const int32_t*>(tok_guard.view.buf);
            const size_t n_tokens = n_bytes / sizeof(int32_t);
            const uint8_t* extra_ptr = nullptr;
            size_t extra_len = 0u;
            if (extra_guard.acquire(encoded_extra_obj, PyBUF_CONTIG_RO, "encoded_extra_bytes")) {
                extra_ptr = static_cast<const uint8_t*>(extra_guard.view.buf);
                extra_len = static_cast<size_t>(extra_guard.view.len);
            }
            uint8_t digest[32];
            std::string err;
            bool ok = false;
            {
                nb::gil_scoped_release release;
                ok = v41::IntegratedForwardEngine::compute_block_hash_v6_cc_sha256(
                    model_name,
                    cache_salt,
                    has_parent,
                    parent_ptr,
                    parent_len,
                    block_size,
                    is_tail,
                    tok_ptr,
                    n_tokens,
                    extra_ptr,
                    extra_len,
                    digest,
                    err,
                    tokenizer_fp,
                    numerics_rev,
                    payload_layout,
                    quant_cfg,
                    ced_mode);
            }
            if (!ok) {
                throw std::runtime_error(err);
            }
            return nb::bytes(reinterpret_cast<const char*>(digest), sizeof(digest));
        },
        "model_name"_a,
        "cache_salt"_a,
        "parent_hash"_a,
        "block_size"_a,
        "is_tail"_a,
        "token_i4_bytes"_a,
        "encoded_extra_bytes"_a = nb::bytes("", 0),
        "tokenizer_fp"_a = "",
        "numerics_rev"_a = "",
        "payload_layout"_a = "",
        "quant_cfg"_a = "",
        "ced_mode"_a = "");
    m.def(
        "read_clpc_power_snapshot",
        []() {
            v41::ClpcPowerSample s{};
            {
                nb::gil_scoped_release release;
                s = v41::read_clpc_power_snapshot();
            }
            nb::dict d;
            d["ok"] = s.ok;
            d["is_live"] = s.is_live;
            d["error"] = s.error;
            d["bundle_id"] = s.bundle_id;
            d["registry_entry_id"] = s.registry_entry_id;
            d["dt_s"] = s.dt_s;
            d["cpu_w"] = s.cpu_w;
            d["gpu_w"] = s.gpu_w;
            d["ane_w"] = s.ane_w;
            d["dram_w"] = s.dram_w;
            d["dcs_w"] = s.dcs_w;
            d["package_w"] = s.package_w;
            return d;
        },
        "Read one validated 6-channel AppleT6050dCLPC IOReport delta snapshot (pure-CPU, zero GPU).");
    m.def(
        "resolve_moe_topk_routing",
        [](uint32_t base_topk, bool is_prefill, bool is_verify_req,
           bool opt_in_moe_k5_unnorm, bool opt_in_moe_k5_specdec) {
            const auto plan = v41::p8::resolve_moe_topk_routing(
                base_topk, is_prefill, is_verify_req, opt_in_moe_k5_unnorm, opt_in_moe_k5_specdec);
            nb::dict d;
            d["emit_topk"] = plan.emit_topk;
            d["norm_ref_topk"] = plan.norm_ref_topk;
            d["tb1_active"] = plan.tb1_active;
            return d;
        },
        "base_topk"_a = kTopK,
        "is_prefill"_a = false,
        "is_verify_req"_a = false,
        "opt_in_moe_k5_unnorm"_a = false,
        "opt_in_moe_k5_specdec"_a = false);
    m.attr("V41IntegratedForward") = m.attr("IntegratedForwardEngine");

    // =========================================================================
    // TB-3 Strictly Opt-In Engram Codecs & MoE q3_g64 CPU/GPU Native Bindings
    // =========================================================================
    m.def(
        "tb3_engram_full_model_bytes",
        [](uint32_t codec_mode, uint32_t pq_code_bytes) {
            return omlx::v41::codecs::tb3_engram_full_model_bytes(codec_mode, pq_code_bytes);
        },
        "codec_mode"_a, "pq_code_bytes"_a = 16u);

    m.def(
        "tb3_moe_q3_g64_byte_accounting",
        []() {
            constexpr uint64_t kQ3Total = kTb3Q3G64Total40LBytes; // 237,817,036,800 B = 221.484375 GiB
            constexpr uint64_t kRawMxfp4 = 288777830400ULL;      // 268.9453125 GiB (4.25 b/wt)
            constexpr uint64_t kLive36B24C4 = 276462834752ULL;   // 257.476074... GiB
            constexpr uint64_t kTrackA2c = 276040886272ULL;      // 257.083090... GiB (2c default)
            constexpr uint64_t kTrackA36B14B2 = 274508963840ULL; // 255.656402... GiB
            constexpr uint64_t kTrackA40B1 = 274341314560ULL;    // 255.500259... GiB
            constexpr double kGiB = 1073741824.0;
            nb::dict d;
            d["tile_bytes"] = kTb3Q3G64TileBytes;
            d["w13_layer_bytes"] = kTb3Q3G64W13LayerBytes;
            d["w2_layer_bytes"] = kTb3Q3G64W2LayerBytes;
            d["total_40l_bytes"] = kQ3Total;
            d["total_40l_gib"] = double(kQ3Total) / kGiB;
            d["delta_vs_raw_mxfp4_gib"] = double(int64_t(kQ3Total) - int64_t(kRawMxfp4)) / kGiB;
            d["delta_vs_live_36b2_4c4_gib"] = double(int64_t(kQ3Total) - int64_t(kLive36B24C4)) / kGiB;
            d["delta_vs_2c_default_gib"] = double(int64_t(kQ3Total) - int64_t(kTrackA2c)) / kGiB;
            d["delta_vs_36b1_4b2_gib"] = double(int64_t(kQ3Total) - int64_t(kTrackA36B14B2)) / kGiB;
            d["delta_vs_40l_b1_gib"] = double(int64_t(kQ3Total) - int64_t(kTrackA40B1)) / kGiB;
            return d;
        });

    m.def(
        "tb3_engram_cpu_roundtrip",
        [](uint32_t codec_mode, nb::bytes w_fp8_bytes, nb::bytes s8_bytes, uint32_t num_rows, uint32_t pq_code_bytes) {
            if (w_fp8_bytes.size() != size_t(num_rows) * 256u || s8_bytes.size() != size_t(num_rows) * 8u) {
                throw std::invalid_argument("w_fp8_bytes / s8_bytes length mismatch with num_rows");
            }
            const auto* w_fp8 = reinterpret_cast<const uint8_t*>(w_fp8_bytes.c_str());
            const auto* s8 = reinterpret_cast<const uint8_t*>(s8_bytes.c_str());
            std::vector<uint16_t> dec(size_t(num_rows) * 256u, 0u);
            uint64_t packed_bytes = 0ULL;
            if (codec_mode == kTb3EngramCodecFp6E2m3Nz) {
                const auto pk = omlx::v41::codecs::pack_tb3_engram_fp6_e2m3_nz(w_fp8, s8, num_rows);
                packed_bytes = pk.fp6_pk.size() * 4ULL + pk.row_sc2.size();
                for (uint32_t r = 0u; r < num_rows; ++r) {
                    omlx::v41::codecs::unpack_tb3_engram_fp6_e2m3_nz_row(pk, r, dec.data() + size_t(r) * 256u);
                }
            } else if (codec_mode == kTb3EngramCodecL1LosslessL14Fp6Nz) {
                const uint32_t l1_n = num_rows / 2u;
                const uint32_t l14_n = num_rows - l1_n;
                const auto hyb = omlx::v41::codecs::pack_tb3_engram_l1_lossless_l14_fp6_nz(
                    w_fp8, s8, l1_n,
                    w_fp8 + size_t(l1_n) * 256u, s8 + size_t(l1_n) * 8u, l14_n);
                packed_bytes = omlx::v41::codecs::ecf_packed_footprint_bytes(hyb.l1_lossless)
                    + hyb.l14_fp6_nz.fp6_pk.size() * 4ULL + hyb.l14_fp6_nz.row_sc2.size();
                for (uint32_t r = 0u; r < l1_n; ++r) {
                    omlx::v41::codecs::unpack_tb3_engram_hybrid_row(hyb, 0u, r, dec.data() + size_t(r) * 256u);
                }
                for (uint32_t r = 0u; r < l14_n; ++r) {
                    omlx::v41::codecs::unpack_tb3_engram_hybrid_row(
                        hyb, 1u, r, dec.data() + size_t(l1_n + r) * 256u);
                }
            } else if (codec_mode == kTb3EngramCodecFp6Sc127) {
                const auto pk = omlx::v41::codecs::pack_tb3_engram_fp6_sc127(w_fp8, s8, num_rows);
                packed_bytes = pk.fp6_pk.size() * 4ULL;
                for (uint32_t r = 0u; r < num_rows; ++r) {
                    omlx::v41::codecs::unpack_tb3_engram_fp6_sc127_row(pk, r, dec.data() + size_t(r) * 256u);
                }
            } else if (codec_mode == kTb3EngramCodecQ5G256) {
                const auto pk = omlx::v41::codecs::pack_tb3_engram_q5_g256(w_fp8, s8, num_rows);
                packed_bytes = pk.q5_pk.size() * 4ULL + pk.sb_bf16.size() * 2ULL;
                for (uint32_t r = 0u; r < num_rows; ++r) {
                    omlx::v41::codecs::unpack_tb3_engram_q5_g256_row(pk, r, dec.data() + size_t(r) * 256u);
                }
            } else if (codec_mode == kTb3EngramCodecQ4G64) {
                const auto pk = omlx::v41::codecs::pack_tb3_engram_q4_g64(w_fp8, s8, num_rows);
                packed_bytes = pk.q4_pk.size() * 4ULL + pk.sb_bf16.size() * 2ULL;
                for (uint32_t r = 0u; r < num_rows; ++r) {
                    omlx::v41::codecs::unpack_tb3_engram_q4_g64_row(pk, r, dec.data() + size_t(r) * 256u);
                }
            } else if (codec_mode == kTb3EngramCodecM5engPq) {
                const auto pk = omlx::v41::codecs::pack_tb3_engram_m5eng_pq(w_fp8, s8, num_rows, pq_code_bytes, 6u);
                packed_bytes = pk.codes.size() + pk.cb0_bf16.size() * 2ULL + pk.cb1_bf16.size() * 2ULL;
                for (uint32_t r = 0u; r < num_rows; ++r) {
                    omlx::v41::codecs::unpack_tb3_engram_m5eng_pq_row(pk, r, dec.data() + size_t(r) * 256u);
                }
            } else {
                throw std::invalid_argument("Unsupported TB-3 Engram codec_mode");
            }
            const auto qm = omlx::v41::codecs::evaluate_tb3_engram_quality(
                w_fp8, s8, dec.data(), num_rows, packed_bytes);
            nb::dict d;
            d["sqnr_db"] = qm.sqnr_db;
            d["max_abs_err"] = qm.max_abs_err;
            d["exact_zero_underflow_count"] = qm.exact_zero_underflow_count;
            d["nonzero_input_count"] = qm.nonzero_input_count;
            d["packed_bytes"] = qm.packed_bytes;
            d["decoded_bf16"] = nb::bytes(reinterpret_cast<const char*>(dec.data()), dec.size() * sizeof(uint16_t));
            return d;
        },
        "codec_mode"_a, "w_fp8_bytes"_a, "s8_bytes"_a, "num_rows"_a, "pq_code_bytes"_a = 16u);

    m.def(
        "tb3_moe_q3_g64_cpu_roundtrip",
        [](bool is_w2, nb::bytes w_bf16_bytes) {
            const uint32_t n_rows = is_w2 ? kDim : (2u * kMoeInter);
            const uint32_t k_cols = is_w2 ? kMoeInter : kDim;
            if (w_bf16_bytes.size() != size_t(n_rows) * k_cols * sizeof(uint16_t)) {
                throw std::invalid_argument("w_bf16_bytes size mismatch for q3_g64 single expert");
            }
            const auto* w_in = reinterpret_cast<const uint16_t*>(w_bf16_bytes.c_str());
            const uint64_t packed_bytes = is_w2
                ? omlx::v41::moe::w2_q3_g64_packed_bytes(1u)
                : omlx::v41::moe::w13_q3_g64_packed_bytes(1u);
            std::vector<uint32_t> tiles(packed_bytes / 4ULL, 0u);
            std::vector<uint16_t> w_out(size_t(n_rows) * k_cols, 0u);
            if (is_w2) {
                omlx::v41::moe::pack_w2_q3_g64_bf16(1u, w_in, tiles.data());
                omlx::v41::moe::unpack_w2_q3_g64_bf16(1u, tiles.data(), w_out.data());
            } else {
                const uint16_t* w1 = w_in;
                const uint16_t* w3 = w_in + size_t(kMoeInter) * kDim;
                omlx::v41::moe::pack_w13_q3_g64_bf16(1u, w1, w3, tiles.data());
                omlx::v41::moe::unpack_w13_q3_g64_bf16(
                    1u, tiles.data(), w_out.data(), w_out.data() + size_t(kMoeInter) * kDim);
            }
            // Re-pack unpacked output and confirm 100% bit-exact idempotence (0 bit diffs).
            std::vector<uint32_t> tiles2(tiles.size(), 0u);
            std::vector<uint16_t> w_out2(w_out.size(), 0u);
            if (is_w2) {
                omlx::v41::moe::pack_w2_q3_g64_bf16(1u, w_out.data(), tiles2.data());
                omlx::v41::moe::unpack_w2_q3_g64_bf16(1u, tiles2.data(), w_out2.data());
            } else {
                omlx::v41::moe::pack_w13_q3_g64_bf16(
                    1u, w_out.data(), w_out.data() + size_t(kMoeInter) * kDim, tiles2.data());
                omlx::v41::moe::unpack_w13_q3_g64_bf16(
                    1u, tiles2.data(), w_out2.data(), w_out2.data() + size_t(kMoeInter) * kDim);
            }
            uint64_t idemp_mismatches = 0ULL;
            for (size_t i = 0; i < w_out.size(); ++i) {
                if (w_out[i] != w_out2[i]) idemp_mismatches++;
            }
            double sig2 = 0.0, err2 = 0.0, max_abs = 0.0;
            for (size_t i = 0; i < w_out.size(); ++i) {
                uint32_t u0 = uint32_t(w_in[i]) << 16u;
                uint32_t u1 = uint32_t(w_out[i]) << 16u;
                float f0 = 0.0f, f1 = 0.0f;
                std::memcpy(&f0, &u0, sizeof(f0));
                std::memcpy(&f1, &u1, sizeof(f1));
                const double d = double(f1) - double(f0);
                sig2 += double(f0) * double(f0);
                err2 += d * d;
                max_abs = std::max(max_abs, std::fabs(d));
            }
            const double sqnr_db = (err2 > 0.0)
                ? (sig2 > 0.0 ? (10.0 * std::log10(sig2 / err2)) : 0.0)
                : 999.0;
            nb::dict d;
            d["packed_bytes"] = packed_bytes;
            d["sqnr_db"] = sqnr_db;
            d["max_abs_err"] = max_abs;
            d["idempotent_bit_mismatches"] = idemp_mismatches;
            return d;
        },
        "is_w2"_a, "w_bf16_bytes"_a);

    m.def(
        "tb3_engram_gpu_verify",
        [](const std::string& shader_path,
           const std::string& abi_header_path,
           uint32_t codec_mode,
           nb::bytes w_fp8_bytes,
           nb::bytes s8_bytes,
           uint32_t num_rows,
           const std::vector<uint32_t>& row_ids,
           uint32_t pq_code_bytes) {
            if (w_fp8_bytes.size() != size_t(num_rows) * 256u || s8_bytes.size() != size_t(num_rows) * 8u) {
                throw std::invalid_argument("w_fp8_bytes / s8_bytes length mismatch with num_rows");
            }
            std::vector<uint16_t> gpu_out, cpu_out;
            double gpu_ms = 0.0;
            std::string err;
            bool ok = false;
            {
                nb::gil_scoped_release release;
                ok = omlx::v41::codecs::run_p7_tb3_engram_gather_gpu(
                    shader_path,
                    abi_header_path,
                    codec_mode,
                    reinterpret_cast<const uint8_t*>(w_fp8_bytes.c_str()),
                    reinterpret_cast<const uint8_t*>(s8_bytes.c_str()),
                    num_rows,
                    row_ids.data(),
                    static_cast<uint32_t>(row_ids.size()),
                    pq_code_bytes,
                    gpu_out,
                    cpu_out,
                    &gpu_ms,
                    &err);
            }
            if (!ok) {
                throw std::runtime_error(err);
            }
            if (gpu_out.size() != cpu_out.size()) {
                throw std::runtime_error("tb3_engram_gpu_verify: GPU/CPU output size mismatch");
            }
            uint64_t bit_mismatches = 0ULL;
            for (size_t i = 0; i < cpu_out.size(); ++i) {
                if (gpu_out[i] != cpu_out[i]) bit_mismatches++;
            }
            nb::dict d;
            d["bit_mismatches"] = bit_mismatches;
            d["total_elements"] = uint64_t(cpu_out.size());
            d["gpu_ms"] = gpu_ms;
            return d;
        },
        "shader_path"_a, "abi_header_path"_a, "codec_mode"_a, "w_fp8_bytes"_a,
        "s8_bytes"_a, "num_rows"_a, "row_ids"_a, "pq_code_bytes"_a = 16u);

    m.def(
        "tb3_moe_q3_g64_gpu_verify",
        [](const std::string& metal41_root_dir,
           bool is_w2,
           uint32_t M,
           nb::bytes w_bf16_bytes,
           nb::bytes x_bf16_bytes,
           const std::vector<float>& rw,
           float swiglu_limit) {
            const uint32_t n_rows = is_w2 ? kDim : (2u * kMoeInter);
            const uint32_t k_cols = is_w2 ? kMoeInter : kDim;
            if (w_bf16_bytes.size() != size_t(n_rows) * k_cols * sizeof(uint16_t)) {
                throw std::invalid_argument("w_bf16_bytes size mismatch");
            }
            if (x_bf16_bytes.size() != size_t(M) * k_cols * sizeof(uint16_t)) {
                throw std::invalid_argument("x_bf16_bytes size mismatch");
            }
            if (!rw.empty() && rw.size() != size_t(M)) {
                throw std::invalid_argument("rw size mismatch with M");
            }
            uint64_t unpack_bit_mismatches = 0ULL;
            double nax_rel_l2 = 0.0;
            double nax_max_abs = 0.0;
            double gpu_ms = 0.0;
            std::string err;
            bool ok = false;
            {
                nb::gil_scoped_release release;
                ok = omlx::v41::moe::run_tb3_q3_g64_gpu_verify(
                    metal41_root_dir,
                    is_w2,
                    M,
                    reinterpret_cast<const uint16_t*>(w_bf16_bytes.c_str()),
                    reinterpret_cast<const uint16_t*>(x_bf16_bytes.c_str()),
                    rw.empty() ? nullptr : rw.data(),
                    swiglu_limit,
                    unpack_bit_mismatches,
                    nax_rel_l2,
                    nax_max_abs,
                    gpu_ms,
                    err);
            }
            if (!ok) {
                throw std::runtime_error(err);
            }
            nb::dict d;
            d["unpack_bit_mismatches"] = unpack_bit_mismatches;
            d["nax_rel_l2"] = nax_rel_l2;
            d["nax_max_abs_err"] = nax_max_abs;
            d["gpu_ms"] = gpu_ms;
            return d;
        },
        "metal41_root_dir"_a, "is_w2"_a, "M"_a, "w_bf16_bytes"_a,
        "x_bf16_bytes"_a, "rw"_a = std::vector<float>{}, "swiglu_limit"_a = 10.0f);

    m.def(
        "tb3_engram_slab_bounds_cpu",
        [](uint32_t num_rows, uint32_t codec_mode) {
            const uint32_t ns = omlx::v41::codecs::tb3_engram_num_slabs_for_codec(codec_mode);
            std::vector<uint32_t> bounds;
            omlx::v41::codecs::compute_tb3_engram_slab_bounds(num_rows, ns, bounds);
            return bounds;
        },
        "num_rows"_a, "codec_mode"_a);

    m.def(
        "tb3_engram_m5eng_pq_twopass_cpu",
        [](nb::bytes sample_w_bytes, nb::bytes sample_s_bytes, uint32_t sample_rows,
           nb::bytes w_bytes, nb::bytes s_bytes, uint32_t num_rows, uint32_t pq_code_bytes) {
            if (pq_code_bytes != 8u && pq_code_bytes != 16u && pq_code_bytes != 24u) {
                throw std::invalid_argument("pq_code_bytes must be 8, 16, or 24");
            }
            if (sample_w_bytes.size() != size_t(sample_rows) * 256u || sample_s_bytes.size() != size_t(sample_rows) * 8u ||
                w_bytes.size() != size_t(num_rows) * 256u || s_bytes.size() != size_t(num_rows) * 8u) {
                throw std::invalid_argument("tb3_engram_m5eng_pq_twopass_cpu size mismatch");
            }
            std::vector<uint16_t> cb0, cb1;
            omlx::v41::codecs::fit_tb3_engram_m5eng_pq_codebooks(
                reinterpret_cast<const uint8_t*>(sample_w_bytes.c_str()),
                reinterpret_cast<const uint8_t*>(sample_s_bytes.c_str()),
                sample_rows, pq_code_bytes, 4u, cb0, cb1);
            std::vector<uint8_t> codes(size_t(num_rows) * pq_code_bytes, 0u);
            omlx::v41::codecs::encode_tb3_engram_m5eng_pq_chunk(
                reinterpret_cast<const uint8_t*>(w_bytes.c_str()),
                reinterpret_cast<const uint8_t*>(s_bytes.c_str()),
                num_rows, pq_code_bytes, cb0.data(), cb1.empty() ? nullptr : cb1.data(), codes.data(), 4u);
            omlx::v41::codecs::Tb3M5engPqEngramPacked pk{};
            pk.num_rows = num_rows;
            pk.code_bytes = pq_code_bytes;
            pk.stage0_nsub = (pq_code_bytes == 8u) ? 8u : 16u;
            pk.stage1_nsub = (pq_code_bytes == 24u) ? 8u : 0u;
            pk.codes = std::move(codes);
            pk.cb0_bf16 = std::move(cb0);
            pk.cb1_bf16 = std::move(cb1);
            std::vector<uint16_t> dec(size_t(num_rows) * 256u, 0u);
            for (uint32_t r = 0u; r < num_rows; ++r) {
                omlx::v41::codecs::unpack_tb3_engram_m5eng_pq_row(pk, r, dec.data() + size_t(r) * 256u);
            }
            const auto qm = omlx::v41::codecs::evaluate_tb3_engram_quality(
                reinterpret_cast<const uint8_t*>(w_bytes.c_str()),
                reinterpret_cast<const uint8_t*>(s_bytes.c_str()),
                dec.data(), num_rows,
                pk.codes.size() + pk.cb0_bf16.size() * 2ULL + pk.cb1_bf16.size() * 2ULL);
            nb::dict d;
            d["sqnr_db"] = qm.sqnr_db;
            d["packed_bytes"] = qm.packed_bytes;
            d["cb0_len"] = uint64_t(pk.cb0_bf16.size());
            d["cb1_len"] = uint64_t(pk.cb1_bf16.size());
            return d;
        },
        "sample_w_bytes"_a, "sample_s_bytes"_a, "sample_rows"_a,
        "w_bytes"_a, "s_bytes"_a, "num_rows"_a, "pq_code_bytes"_a = 16u);

    m.def(
        "tb3_moe_q3_g64_mxfp4_cpu_roundtrip",
        [](bool is_w2, nb::bytes w_fp4_bytes, nb::bytes s_u8_bytes, nb::bytes w3_fp4_bytes, nb::bytes s3_u8_bytes) {
            if (is_w2) {
                const size_t exp_w = size_t(kDim) * (kMoeInter / 2u);
                const size_t exp_s = size_t(kDim) * (kMoeInter / 32u);
                if (w_fp4_bytes.size() != exp_w || s_u8_bytes.size() != exp_s) {
                    throw std::invalid_argument("W2 MXFP4 size mismatch");
                }
                const uint64_t pb = omlx::v41::moe::w2_q3_g64_packed_bytes(1u);
                std::vector<uint32_t> tiles(pb / 4ULL, 0u);
                omlx::v41::moe::pack_w2_q3_g64_mxfp4(
                    1u,
                    reinterpret_cast<const uint8_t*>(w_fp4_bytes.c_str()),
                    reinterpret_cast<const uint8_t*>(s_u8_bytes.c_str()),
                    tiles.data(), 4u);
                std::vector<uint16_t> unp(size_t(kDim) * kMoeInter, 0u);
                omlx::v41::moe::unpack_w2_q3_g64_bf16(1u, tiles.data(), unp.data());
                std::vector<uint32_t> re_tiles(pb / 4ULL, 0u);
                omlx::v41::moe::pack_w2_q3_g64_bf16(1u, unp.data(), re_tiles.data());
                uint64_t diffs = 0ULL;
                for (size_t i = 0; i < tiles.size(); ++i) if (tiles[i] != re_tiles[i]) diffs++;
                nb::dict d;
                d["packed_bytes"] = pb;
                d["idempotent_word_diffs"] = diffs;
                return d;
            } else {
                const size_t exp_w = size_t(kMoeInter) * (kDim / 2u);
                const size_t exp_s = size_t(kMoeInter) * (kDim / 32u);
                if (w_fp4_bytes.size() != exp_w || s_u8_bytes.size() != exp_s ||
                    w3_fp4_bytes.size() != exp_w || s3_u8_bytes.size() != exp_s) {
                    throw std::invalid_argument("W13 MXFP4 size mismatch");
                }
                const uint64_t pb = omlx::v41::moe::w13_q3_g64_packed_bytes(1u);
                std::vector<uint32_t> tiles(pb / 4ULL, 0u);
                omlx::v41::moe::pack_w13_q3_g64_mxfp4(
                    1u,
                    reinterpret_cast<const uint8_t*>(w_fp4_bytes.c_str()),
                    reinterpret_cast<const uint8_t*>(s_u8_bytes.c_str()),
                    reinterpret_cast<const uint8_t*>(w3_fp4_bytes.c_str()),
                    reinterpret_cast<const uint8_t*>(s3_u8_bytes.c_str()),
                    tiles.data(), 4u);
                std::vector<uint16_t> u1(size_t(kMoeInter) * kDim, 0u), u3(size_t(kMoeInter) * kDim, 0u);
                omlx::v41::moe::unpack_w13_q3_g64_bf16(1u, tiles.data(), u1.data(), u3.data());
                std::vector<uint32_t> re_tiles(pb / 4ULL, 0u);
                omlx::v41::moe::pack_w13_q3_g64_bf16(1u, u1.data(), u3.data(), re_tiles.data());
                uint64_t diffs = 0ULL;
                for (size_t i = 0; i < tiles.size(); ++i) if (tiles[i] != re_tiles[i]) diffs++;
                nb::dict d;
                d["packed_bytes"] = pb;
                d["idempotent_word_diffs"] = diffs;
                return d;
            }
        },
        "is_w2"_a, "w_fp4_bytes"_a, "s_u8_bytes"_a,
        "w3_fp4_bytes"_a = nb::bytes("", 0), "s3_u8_bytes"_a = nb::bytes("", 0));

    m.def(
        "tb3_moe_q3_g64_build_m16_tiles_cpu",
        [](const std::vector<uint32_t>& expert_counts, uint32_t max_tiles) {
            std::vector<uint32_t> offsets(expert_counts.size(), 0u);
            uint32_t acc = 0u;
            for (size_t i = 0; i < expert_counts.size(); ++i) {
                offsets[i] = acc;
                acc += expert_counts[i];
            }
            std::vector<uint32_t> meta(size_t(max_tiles) * 4u, 0u);
            const uint32_t nt = omlx::v41::moe::cpu_ref_tb3_q3_g64_build_m16_tiles(
                expert_counts.data(), offsets.data(),
                static_cast<uint32_t>(expert_counts.size()), max_tiles, meta.data());
            nb::list tiles;
            for (uint32_t i = 0u; i < nt; ++i) {
                tiles.append(nb::make_tuple(
                    meta[i * 4u + 0u], meta[i * 4u + 1u], meta[i * 4u + 2u]));
            }
            return tiles;
        },
        "expert_counts"_a, "max_tiles"_a = 512u);

    m.def(
        "tb3_engram_multislab_gpu_verify",
        [](const std::string& shader_path,
           const std::string& abi_header_path,
           uint32_t codec_mode,
           nb::bytes w_fp8_bytes,
           nb::bytes s8_bytes,
           uint32_t num_rows,
           const std::vector<uint32_t>& row_ids,
           uint32_t pq_code_bytes) {
            if (w_fp8_bytes.size() != size_t(num_rows) * 256u || s8_bytes.size() != size_t(num_rows) * 8u) {
                throw std::invalid_argument("w_fp8_bytes / s8_bytes length mismatch with num_rows");
            }
            std::vector<uint16_t> gpu_out, cpu_out;
            double gpu_ms = 0.0;
            std::string err;
            bool ok = false;
            {
                nb::gil_scoped_release release;
                ok = omlx::v41::codecs::run_p7_tb3_engram_multislab_gpu_verify(
                    shader_path,
                    abi_header_path,
                    codec_mode,
                    reinterpret_cast<const uint8_t*>(w_fp8_bytes.c_str()),
                    reinterpret_cast<const uint8_t*>(s8_bytes.c_str()),
                    num_rows,
                    row_ids.data(),
                    static_cast<uint32_t>(row_ids.size()),
                    pq_code_bytes,
                    gpu_out,
                    cpu_out,
                    &gpu_ms,
                    &err);
            }
            if (!ok) {
                throw std::runtime_error(err);
            }
            if (gpu_out.size() != cpu_out.size()) {
                throw std::runtime_error("tb3_engram_multislab_gpu_verify: GPU/CPU output size mismatch");
            }
            uint64_t bit_mismatches = 0ULL;
            for (size_t i = 0; i < cpu_out.size(); ++i) {
                if (gpu_out[i] != cpu_out[i]) bit_mismatches++;
            }
            nb::dict d;
            d["bit_mismatches"] = bit_mismatches;
            d["total_elements"] = uint64_t(cpu_out.size());
            d["gpu_ms"] = gpu_ms;
            return d;
        },
        "shader_path"_a, "abi_header_path"_a, "codec_mode"_a, "w_fp8_bytes"_a,
        "s8_bytes"_a, "num_rows"_a, "row_ids"_a, "pq_code_bytes"_a = 16u);

    m.def(
        "tb3_moe_q3_g64_grouped_gpu_verify",
        [](const std::string& metal41_root_dir,
           uint32_t B,
           uint32_t num_experts,
           uint32_t topk,
           nb::bytes w1_bf16_bytes,
           nb::bytes w3_bf16_bytes,
           nb::bytes w2_bf16_bytes,
           nb::bytes x_bf16_bytes,
           const std::vector<uint32_t>& topk_ids,
           const std::vector<float>& topk_weights,
           float swiglu_limit) {
            const size_t exp_w13 = size_t(num_experts) * kMoeInter * kDim * sizeof(uint16_t);
            const size_t exp_w2 = size_t(num_experts) * kDim * kMoeInter * sizeof(uint16_t);
            const size_t exp_x = size_t(B) * kDim * sizeof(uint16_t);
            const size_t exp_slots = size_t(B) * topk;
            if (w1_bf16_bytes.size() != exp_w13 || w3_bf16_bytes.size() != exp_w13 ||
                w2_bf16_bytes.size() != exp_w2 || x_bf16_bytes.size() != exp_x ||
                topk_ids.size() != exp_slots || topk_weights.size() != exp_slots) {
                throw std::invalid_argument("tb3_moe_q3_g64_grouped_gpu_verify size mismatch");
            }
            double rel_l2 = 0.0;
            double max_abs = 0.0;
            double gpu_ms = 0.0;
            std::string err;
            bool ok = false;
            {
                nb::gil_scoped_release release;
                ok = omlx::v41::moe::run_tb3_q3_g64_grouped_gpu_verify(
                    metal41_root_dir,
                    B,
                    num_experts,
                    topk,
                    reinterpret_cast<const uint16_t*>(w1_bf16_bytes.c_str()),
                    reinterpret_cast<const uint16_t*>(w3_bf16_bytes.c_str()),
                    reinterpret_cast<const uint16_t*>(w2_bf16_bytes.c_str()),
                    reinterpret_cast<const uint16_t*>(x_bf16_bytes.c_str()),
                    topk_ids.data(),
                    topk_weights.data(),
                    swiglu_limit,
                    rel_l2,
                    max_abs,
                    gpu_ms,
                    err);
            }
            if (!ok) {
                throw std::runtime_error(err);
            }
            nb::dict d;
            d["rel_l2"] = rel_l2;
            d["max_abs_err"] = max_abs;
            d["gpu_ms"] = gpu_ms;
            return d;
        },
        "metal41_root_dir"_a, "B"_a, "num_experts"_a, "topk"_a,
        "w1_bf16_bytes"_a, "w3_bf16_bytes"_a, "w2_bf16_bytes"_a, "x_bf16_bytes"_a,
        "topk_ids"_a, "topk_weights"_a, "swiglu_limit"_a = 10.0f);

    // NP-11 (RT1-D1-22..26): Pure-CPU verification bindings for EOF-safe DMA, persistent pools,
    // pack_chunk_ecf4_neon_u64 vs scalar bit-exactness, M5PACKV3 disk gate, and HW CRC32C.
    m.def("np11_compute_eof_safe_dma_span", [](uint64_t abs_begin, uint64_t abs_end, uint64_t file_size) {
        const auto sp = v41::compute_eof_safe_dma_span(abs_begin, abs_end, file_size);
        nb::dict d;
        d["aligned_min"] = sp.aligned_min;
        d["tail_span"] = sp.tail_span;
        d["mapped_len"] = sp.mapped_len;
        d["head_pad"] = sp.head_pad;
        d["bulk_end"] = sp.bulk_end;
        d["bulk_len"] = sp.bulk_len;
        d["rem"] = sp.rem;
        d["read_len_roundup"] = sp.read_len_roundup;
        d["read_len_exact"] = sp.read_len_exact;
        d["valid"] = sp.valid;
        return d;
    }, "abs_begin"_a, "abs_end"_a, "file_size"_a);

    m.def("np11_pread_eof_safe_bytes", [](const std::string& path, uint64_t abs_begin, uint64_t abs_end, uint64_t file_size) {
        const auto sp = v41::compute_eof_safe_dma_span(abs_begin, abs_end, file_size);
        if (!sp.valid) {
            throw std::invalid_argument("invalid EOF-safe DMA span");
        }
        void* p = ::mmap(nullptr, static_cast<size_t>(sp.mapped_len), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) {
            throw std::runtime_error("mmap(MAP_PRIVATE | MAP_ANON) failed");
        }
        if (::minherit(p, static_cast<size_t>(sp.mapped_len), VM_INHERIT_NONE) != 0) {
            ::munmap(p, static_cast<size_t>(sp.mapped_len));
            throw std::runtime_error("minherit(VM_INHERIT_NONE) failed");
        }
        uint32_t chunks = 0u;
        std::string err;
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = v41::pread_nocache_8t_eof_safe(
                path, p, sp.mapped_len, sp.aligned_min, sp.tail_span,
                v41::kMaxStreamingChunkBytes, chunks, err);
        }
        if (!ok) {
            ::munmap(p, static_cast<size_t>(sp.mapped_len));
            throw std::runtime_error(err);
        }
        // Verify tail zeroing [tail_span, mapped_len)
        const auto* bp = static_cast<const uint8_t*>(p);
        uint64_t tail_nonzero = 0u;
        for (uint64_t i = sp.tail_span; i < sp.mapped_len; ++i) {
            if (bp[i] != 0u) ++tail_nonzero;
        }
        nb::bytes payload(reinterpret_cast<const char*>(bp + sp.head_pad), static_cast<size_t>(abs_end - abs_begin));
        ::munmap(p, static_cast<size_t>(sp.mapped_len));
        nb::dict d;
        d["payload"] = payload;
        d["chunks_used"] = chunks;
        d["tail_nonzero"] = tail_nonzero;
        d["mapped_len"] = sp.mapped_len;
        d["io_pool_spawns"] = v41::io_pool_spawn_count();
        d["io_pool_dispatches"] = v41::io_pool_dispatch_count();
        return d;
    }, "path"_a, "abs_begin"_a, "abs_end"_a, "file_size"_a);

    m.def("np11_verify_ecf4_neon_vs_scalar", [](nb::bytes w_bytes, nb::bytes s_bytes,
                                                uint32_t num_rows, uint8_t scale_lo, uint8_t scale_hi,
                                                uint32_t num_threads) {
        if (w_bytes.size() != size_t(num_rows) * 256u || s_bytes.size() != size_t(num_rows) * 8u) {
            throw std::invalid_argument("w_bytes must be num_rows*256 and s_bytes must be num_rows*8");
        }
        const auto* w_ptr = reinterpret_cast<const uint8_t*>(w_bytes.c_str());
        const auto* s_ptr = reinterpret_cast<const uint8_t*>(s_bytes.c_str());
        const auto htbl = omlx::v41::codecs::build_optimal_engram_huff_table();
        const size_t n_sb = (size_t(num_rows) + 63u) / 64u;
        const size_t hcap = size_t(num_rows) * 272u + 64u;

        std::vector<uint8_t> sm4_sc(size_t(num_rows) * 128u), sm4_ne(size_t(num_rows) * 128u);
        std::vector<uint8_t> s1_sc(num_rows), s1_ne(num_rows);
        std::vector<uint16_t> u15_sc(num_rows), u15_ne(num_rows);
        std::vector<uint8_t> huff_sc(hcap, 0u), huff_ne(hcap, 0u);
        std::vector<uint32_t> sb_sc(n_sb, 0u), sb_ne(n_sb, 0u);
        uint32_t hlen_sc = 0u, esc_r_sc = 0u, esc_s_sc = 0u;
        uint32_t hlen_ne = 0u, esc_r_ne = 0u, esc_s_ne = 0u;

        size_t decode_diffs = 0u;
        size_t mt_huff_diffs = 0u;
        {
            nb::gil_scoped_release release;
            omlx::v41::codecs::pack_chunk_ecf4_scalar(
                htbl, w_ptr, s_ptr, 0u, num_rows, scale_lo, scale_hi,
                sm4_sc.data(), s1_sc.data(), u15_sc.data(), huff_sc.data(), sb_sc.data(),
                hlen_sc, esc_r_sc, esc_s_sc);
            omlx::v41::codecs::pack_chunk_ecf4_neon_u64(
                htbl, w_ptr, s_ptr, 0u, num_rows, scale_lo, scale_hi,
                sm4_ne.data(), s1_ne.data(), u15_ne.data(), huff_ne.data(), sb_ne.data(),
                hlen_ne, esc_r_ne, esc_s_ne);
            auto packed = omlx::v41::codecs::pack_ecf_engram_rows(
                w_ptr, s_ptr, num_rows, kEngramEcf4BitPackRam, scale_lo, scale_hi, num_threads);
            decode_diffs = omlx::v41::codecs::verify_ecf_engram_exact(w_ptr, s_ptr, packed);
            if (packed.huff_stream.size() != size_t(hlen_sc) + 64u ||
                std::memcmp(packed.huff_stream.data(), huff_sc.data(), hlen_sc) != 0) {
                mt_huff_diffs += 1u;
            }
            if (packed.sm4_table != sm4_sc) mt_huff_diffs += 1u;
            if (packed.scales_1bit != s1_sc) mt_huff_diffs += 1u;
            if (packed.u15_deltas != u15_sc) mt_huff_diffs += 1u;
            if (packed.sb64_offsets.size() != n_sb + 1u ||
                packed.sb64_offsets[n_sb] != uint64_t(hlen_sc)) {
                mt_huff_diffs += 1u;
            } else {
                for (size_t b = 0u; b < n_sb; ++b) {
                    if (packed.sb64_offsets[b] != uint64_t(sb_sc[b])) {
                        mt_huff_diffs += 1u;
                        break;
                    }
                }
            }
        }

        size_t bit_diffs = 0u;
        if (hlen_sc != hlen_ne) bit_diffs += 1u;
        if (esc_r_sc != esc_r_ne) bit_diffs += 1u;
        if (esc_s_sc != esc_s_ne) bit_diffs += 1u;
        if (sm4_sc != sm4_ne) bit_diffs += 1u;
        if (s1_sc != s1_ne) bit_diffs += 1u;
        if (u15_sc != u15_ne) bit_diffs += 1u;
        if (sb_sc != sb_ne) bit_diffs += 1u;
        if (hlen_sc == hlen_ne && std::memcmp(huff_sc.data(), huff_ne.data(), hlen_sc) != 0) {
            bit_diffs += 1u;
        }
        nb::dict d;
        d["bit_diffs"] = bit_diffs;
        d["decode_diffs"] = decode_diffs;
        d["mt_huff_diffs"] = mt_huff_diffs;
        d["huff_len"] = hlen_ne;
        d["esc_rows"] = esc_r_ne;
        d["esc_scales"] = esc_s_ne;
        d["pack_pool_spawns"] = omlx::v41::codecs::ecf4_pack_pool_spawn_count();
        d["pack_pool_dispatches"] = omlx::v41::codecs::ecf4_pack_pool_dispatch_count();
        return d;
    }, "w_bytes"_a, "s_bytes"_a, "num_rows"_a, "scale_lo"_a = 119u, "scale_hi"_a = 120u, "num_threads"_a = 28u);

    m.def("np11_check_m5pack_disk_headroom", [](const std::string& dst_dir, uint64_t expected_pack_bytes) {
        uint64_t avail = 0ULL;
        std::string err;
        const bool ok = v41::check_m5pack_disk_headroom(dst_dir, expected_pack_bytes, avail, err);
        nb::dict d;
        d["ok"] = ok;
        d["avail_bytes"] = avail;
        d["error"] = err;
        return d;
    }, "dst_dir"_a, "expected_pack_bytes"_a);

    m.def("np11_crc32c_arm64", [](nb::bytes data, uint32_t init_crc) {
        return v41::crc32c_arm64(data.c_str(), data.size(), init_crc);
    }, "data"_a, "init_crc"_a = 0u);
}
