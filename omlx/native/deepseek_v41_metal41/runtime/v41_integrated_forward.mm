// SPDX-License-Identifier: MIT
// Unified 8-Pillar Metal 4.1 40-Layer Direct-Dispatch Integration Engine (v3/v4 Milestone C)

#import "v41_integrated_forward_impl.h"

#include <algorithm>
#include <fstream>
#include <mach/mach.h>
#include <numeric>
#include <random>
#include <sstream>
#include <utility>

namespace v41 {

namespace {

std::mutex& engine_quarantine_mutex() {
    static auto* m = new std::mutex();
    return *m;
}

std::vector<std::unique_ptr<void, void (*)(void*)>>& engine_quarantine_store() {
    static auto* v = new std::vector<std::unique_ptr<void, void (*)(void*)>>();
    return *v;
}

inline float e8m0_to_f32(uint8_t s) noexcept {
    if (s == 0xFFu) return std::numeric_limits<float>::quiet_NaN();
    if (s == 0u) return std::ldexp(1.0f, -127);
    uint32_t u = static_cast<uint32_t>(s) << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float fp8_e4m3_to_f32(uint8_t code) noexcept {
    const uint32_t a = code & 0x7Fu;
    const uint32_t exp = a >> 3;
    const uint32_t man = a & 7u;
    float v = 0.0f;
    if (exp == 0u) {
        v = static_cast<float>(man) * (1.0f / 512.0f);
    } else {
        uint32_t u = ((exp + 120u) << 23) | (man << 20);
        std::memcpy(&v, &u, 4);
    }
    return (code & 0x80u) ? -v : v;
}

inline float fp4_e2m1_to_f32(uint8_t code) noexcept {
    static constexpr float kTbl[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (code & 8u) ? -kTbl[code & 7u] : kTbl[code & 7u];
}

inline uint16_t bf16_ordered_exact_cpu(uint16_t bits) noexcept {
    if ((bits & 0x7FFFu) > 0x7F80u) return 0x007Fu;
    if ((bits & 0x7FFFu) == 0u) return 0x8000u;
    return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
}

inline float round_fp8_val_exp_cpu(float a, int sc_e, float scale_f) noexcept {
#pragma clang fp contract(off)
    // NP-5 P0 FTZ-immune 2-normal-factor ce == 127 fix + NaN preservation
    if (std::isnan(a)) return a;
    const int e_clamped = std::clamp(sc_e, -126, 127);
    const int e1 = (e_clamped > 126) ? 126 : e_clamped;
    const uint32_t s1_bits = static_cast<uint32_t>(127 - e1) << 23;
    float s1 = 0.0f;
    std::memcpy(&s1, &s1_bits, 4);
    const float s2 = (e_clamped == 127) ? 0.5f : 1.0f;
    const float sc_v = std::clamp((a * s1) * s2, -448.0f, 448.0f);
    const float b = std::min(std::fabs(sc_v), 448.0f);
    uint32_t bb = 0;
    std::memcpy(&bb, &b, 4);
    const int e = std::max(static_cast<int>((bb >> 23) & 255u) - 127 - 3, -9);
    uint32_t step_b = static_cast<uint32_t>(e + 127) << 23;
    uint32_t inv_step_b = static_cast<uint32_t>(127 - e) << 23;
    float step = 0.0f, inv_step = 0.0f;
    std::memcpy(&step, &step_b, 4);
    std::memcpy(&inv_step, &inv_step_b, 4);
    const float sgn = (sc_v > 0.0f) ? 1.0f : ((sc_v < 0.0f) ? -1.0f : 0.0f);
    return sgn * std::min(std::nearbyintf(b * inv_step) * step, 448.0f) * scale_f;
}

inline void quantize_group32_mxfp8_cpu(const float* in_32, uint16_t* out_bf16_32) noexcept {
#pragma clang fp contract(off)
    float amax = 1e-4f;
    for (uint32_t k = 0; k < 32u; ++k) {
        amax = std::max(amax, std::fabs(in_32[k]));
    }
    const float scaled = amax * (1.0f / 448.0f);
    uint32_t pb = 0;
    std::memcpy(&pb, &scaled, 4);
    const int e = std::clamp(
        static_cast<int>((pb >> 23) & 255u) - 127 + static_cast<int>((pb & 0x7FFFFFu) != 0u),
        -126, 127);
    uint32_t sc_b = static_cast<uint32_t>(e + 127) << 23;
    float sc = 0.0f;
    std::memcpy(&sc, &sc_b, 4);
    for (uint32_t k = 0; k < 32u; ++k) {
        out_bf16_32[k] = f32_to_bf16(round_fp8_val_exp_cpu(in_32[k], e, sc));
    }
}

inline double rel_l2_f64(const std::vector<double>& got, const std::vector<double>& ref) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num) / (std::sqrt(den) + 1e-12);
}

inline id<MTLBuffer> alloc_untracked_shared(
    id<MTLDevice> dev,
    size_t nbytes,
    std::vector<id<MTLBuffer>>& tracked)
{
    const size_t len = std::max<size_t>(nbytes, 64u);
    id<MTLBuffer> buf =
        [dev newBufferWithLength:len
                         options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
    if (buf != nil) {
        std::memset(buf.contents, 0, len);
        tracked.push_back(buf);
    }
    return buf;
}

} // namespace

IntegratedForwardEngine::IntegratedForwardEngine(
    Metal41Runtime* runtime,
    const std::string& native_root_dir)
    : impl_(std::make_unique<Impl>())
{
    impl_->runtime = runtime;
    impl_->native_root = native_root_dir;
}

IntegratedForwardEngine::~IntegratedForwardEngine() {
    close();
}

IntegratedInitSummary IntegratedForwardEngine::initialize(
    uint32_t n_kv_pages_cap,
    uint8_t opt_in_kv_codec,
    uint8_t opt_in_idx_codec,
    uint8_t opt_in_kv_rot_attn_mode) {
    IntegratedInitSummary s{};
    const double t0 = now_ms();
    @try {
    if (opt_in_kv_codec > kKvCodecTurboLloyd2BitUnbiased ||
        opt_in_idx_codec > kIdxCodecTurboLloyd2Bit ||
        opt_in_kv_rot_attn_mode > kKvRotAttnB2WoaAbsorbed) {
        s.error = "Invalid TB-2 opt-in codec/rot enum passed to initialize()";
        impl_->summary = s;
        return s;
    }
    if (opt_in_kv_codec == kKvCodecNativeFp4 &&
        opt_in_kv_rot_attn_mode == kKvRotAttnB2WoaAbsorbed) {
        s.error = "kKvRotAttnB2WoaAbsorbed requires an active opt_in_kv_codec (TQ3/TQ2)";
        impl_->summary = s;
        return s;
    }
    impl_->topo.opt_in_kv_codec = opt_in_kv_codec;
    impl_->topo.opt_in_idx_codec = opt_in_idx_codec;
    impl_->topo.opt_in_kv_rot_attn_mode = opt_in_kv_rot_attn_mode;
    if (!impl_->runtime || !impl_->runtime->is_ready()) {
        s.error = "P1 Metal41Runtime is not ready";
        impl_->summary = s;
        return s;
    }

    id<MTLDevice> dev = impl_->runtime->device();
    id<MTL4CommandQueue> q4 = impl_->runtime->queue4();
    id<MTL4Compiler> comp = impl_->runtime->compiler();
    if (dev == nil || q4 == nil || comp == nil) {
        s.error = "P1 Metal41Runtime missing device/queue4/compiler";
        impl_->summary = s;
        return s;
    }
    s.p1_ready = true;

    const std::string shaders_dir = impl_->native_root + "/shaders";
    const std::string abi_hdr = impl_->native_root + "/include/v41_metal41_abi.h";

    // 0. Compile P1 Single-CB 40-Layer Glue Kernels via shared MTL4Compiler + MTL4Archive
    //    (strict MTL4LibraryFunctionDescriptor + MTL4ComputePipelineDescriptor; ZERO Metal 3 PSO creation!)
    @autoreleasepool {
        const std::string p1_shader = shaders_dir + "/p1_barriers_common.metal";
        const std::string lib_name = "p1_barriers_common";
        const auto cm = impl_->runtime->compile_metal_file(
            p1_shader, lib_name, /*math_mode_safe=*/true, /*also_verify_device_library=*/false);
        if (!cm.ok) {
            s.error = "P1 glue shader MTL4Compiler compile failed: " + cm.error;
            impl_->summary = s;
            return s;
        }
        std::string last_pso_err;
        uint32_t expected_p1_psos = 0u;
        auto mk_pso = [&](const char* fn_name) -> id<MTLComputePipelineState> {
            expected_p1_psos += 1u;
            const auto pm = impl_->runtime->create_pipeline(
                lib_name, fn_name, fn_name, /*persistent=*/false);
            if (!pm.ok) {
                last_pso_err = std::string(fn_name) + ": " + pm.error;
                return nil;
            }
            id<MTLComputePipelineState> pso = impl_->runtime->get_pipeline(fn_name);
            if (pso != nil) impl_->p1_glue_pso_count += 1u;
            return pso;
        };
        impl_->p1_glue_pso_count = 0u;
        impl_->pso_init_h4 = mk_pso("v41_p1_init_h4_from_embed");
        impl_->pso_attn_mid = mk_pso("v41_p1_attn_mid_norm_rope_pack");
        impl_->pso_bf16_linear = mk_pso("v41_p1_bf16_linear");
        impl_->pso_bf16_linear_nax = mk_pso("v41_p1_bf16_linear_nax");
        impl_->pso_comp_pack_288 = mk_pso("v41_p1_comp_norm_rope_pack_288");
        impl_->pso_idx_q_rope_aq = mk_pso("v41_p1_idx_q_rope_fp4_aq");
        impl_->pso_quant_q_buf_mxfp8 = mk_pso("v41_p1_quant_q_buf_mxfp8_causal");
        impl_->pso_idx_k_pack_68 = mk_pso("v41_p1_idx_k_norm_rope_pack_68");
        impl_->pso_add_bf16 = mk_pso("v41_p1_add_bf16");
        impl_->pso_act_quant_mxfp8 = mk_pso("v41_p1_act_quant_mxfp8");
        impl_->pso_final_norm = mk_pso("v41_p1_final_hc_pre_rmsnorm");
        impl_->pso_prefill_append = mk_pso("v41_p1_prefill_append_pages");
        impl_->pso_prefill_gather_kv = mk_pso("v41_p1_prefill_gather_seq_kv");
        impl_->pso_wo_a_bf16_aq = mk_pso("v41_p1_wo_a_bf16_act_quant");
        impl_->pso_wo_a_bf16_nax_aq = mk_pso("v41_p1_wo_a_bf16_nax_aq");
        impl_->pso_fill_identity_topk = mk_pso("v41_p1_fill_identity_topk");
        impl_->pso_capture_h4_mean = mk_pso("v41_p1_capture_h4_mean_bf16");
        impl_->pso_capture_h4_mean_ms = mk_pso("v41_p1_capture_h4_mean_ms_bf16");
        impl_->pso_prefill_gather_topk_compact = mk_pso("v41_p1_prefill_gather_topk_compact");
        impl_->pso_copy_verify_kv_gate = mk_pso("v41_p1_copy_verify_kv_gate");
        impl_->pso_stage_verify_rows = mk_pso("v41_p1_stage_verify_rows");
        impl_->pso_tree_compress_r2 = mk_pso("v41_p1_tree_compress_r2");
        impl_->pso_dspark_prep_meta = mk_pso("v41_p1_dspark_prep_meta");
        impl_->pso_dspark_gather_3taps = mk_pso("v41_p1_dspark_gather_3taps");
        impl_->pso_rmsnorm_bf16 = mk_pso("v41_p1_rmsnorm_bf16");
        impl_->pso_logits_row_argmax_lse = mk_pso("v41_p1_logits_row_argmax_lse_fp32");
        impl_->pso_verify_merge_staged_idx = mk_pso("v41_p1_verify_merge_staged_idx");
        impl_->pso_comp_pack_turbo = mk_pso("v41_p1_comp_norm_rope_pack_turbo");
        impl_->pso_append_soa128 = mk_pso("v41_p1_append_soa128_pages");
        impl_->pso_rht512_bf16 = mk_pso("v41_p1_rht512_bf16");
        impl_->pso_idx_k_pack_turbo2 = mk_pso("v41_p1_idx_k_norm_rope_pack_turbo2");
        impl_->pso_turbo_b2_rope_aq = mk_pso("v41_p1_turbo_b2_rope_aq");
        impl_->pso_stage_turbo_verify_rows = mk_pso("v41_p1_stage_turbo_verify_rows");
        impl_->pso_build_compact_topk_ids = mk_pso("v41_p1_build_compact_topk_ids");
        impl_->pso_advance_decode_slot_pos = mk_pso("v41_p1_advance_decode_slot_pos");
        impl_->pso_delta_rollback_snapshot = mk_pso("v41_p1_delta_rollback_snapshot");
        impl_->pso_delta_rollback_restore = mk_pso("v41_p1_delta_rollback_restore");
        impl_->pso_zero_freed_pages = mk_pso("v41_p1_zero_freed_pages");
        impl_->pso_ssd_ring_scatter = mk_pso("v41_ssd_ring_scatter_pages");
        if (impl_->p1_glue_pso_count != expected_p1_psos) {
            s.error = "P1 glue shader MTL4Compiler PSO creation incomplete (got " +
                      std::to_string(impl_->p1_glue_pso_count) + "/" +
                      std::to_string(expected_p1_psos) +
                      (last_pso_err.empty() ? "" : ("; last error: " + last_pso_err)) + ")";
            impl_->summary = s;
            close();
            return s;
        }
        s.p1_glue_pso_count = impl_->p1_glue_pso_count;

        // UP6-P7 fused Split-K barrier-elimination PSOs (kept outside legacy 25-count gate)
        auto mk_fused_pso = [&](const char* fn_name) -> id<MTLComputePipelineState> {
            const auto pm = impl_->runtime->create_pipeline(
                lib_name, fn_name, fn_name, /*persistent=*/false);
            if (!pm.ok) {
                last_pso_err = std::string(fn_name) + ": " + pm.error;
                return nil;
            }
            return impl_->runtime->get_pipeline(fn_name);
        };
        impl_->pso_wqa_wkv_sk_attn_mid = mk_fused_pso("v41_p1_wqa_wkv_sk_attn_mid");
        impl_->pso_idx_q_sk_rope_fp4_aq = mk_fused_pso("v41_p1_idx_q_sk_rope_fp4_aq");
        if (!impl_->pso_wqa_wkv_sk_attn_mid || !impl_->pso_idx_q_sk_rope_fp4_aq) {
            s.error = "UP6-P7 fused P1 PSO creation failed: " + last_pso_err;
            impl_->summary = s;
            close();
            return s;
        }
        // UP5-P1 optional captured_topk snapshot PSO (wired whenever present in p1_barriers_common.metal).
        {
            const auto pm_snap = impl_->runtime->create_pipeline(
                lib_name, "v41_p1_up5_snapshot_topk", "v41_p1_up5_snapshot_topk", /*persistent=*/false);
            if (pm_snap.ok) {
                impl_->pso_up5_snapshot_topk = impl_->runtime->get_pipeline("v41_p1_up5_snapshot_topk");
            }
        }
    }

    // 1. Pillar 2: Unified inside P1's Design B ResidencyArena (24..25/32 sets, ZERO duplicate external P2 sets!)
    {
        omlx::v41::StatePoolConfig p2_cfg{};
        p2_cfg.max_slots = (impl_->topo.runtime_max_slots > 0u && impl_->topo.runtime_max_slots <= kMaxBatch)
            ? impl_->topo.runtime_max_slots : 32u;
        p2_cfg.n_kv_pages_cap = n_kv_pages_cap;
        p2_cfg.n_idx_pages_cap = n_kv_pages_cap;
        p2_cfg.kv_slab_shift = kDefaultKvSlabShift;   // 17u (131,072 pg/slab = 5.5625 GiB paired)
        p2_cfg.idx_slab_shift = kDefaultIdxSlabShift; // 17u (131,072 pg/slab; 5 slabs <= 8 via hi[4])
        p2_cfg.kv_codec_mode = impl_->topo.opt_in_kv_codec;
        p2_cfg.idx_codec_mode = impl_->topo.opt_in_idx_codec;
        p2_cfg.kv_rot_attn_mode = impl_->topo.opt_in_kv_rot_attn_mode;
        p2_cfg.max_kv_slabs = v41_max_kv_slabs_for_codec(impl_->topo.opt_in_kv_codec);
        p2_cfg.max_ref_pages = v41_max_ref_pages_for_codec(impl_->topo.opt_in_kv_codec);
        p2_cfg.create_private_residency_sets = false; // Unified in P1 ResidencyArena!
        std::string err;
        if (!impl_->p2_pool.init_with_device(p2_cfg, dev, &err)) {
            s.error = "P2 StatePoolManager::init_with_device failed: " + err;
            impl_->summary = s;
            return s;
        }
        // Allocate single resident 384 B Inline YaRN RoPE buffer (0 B dynamic RAM, unbounded ctx!)
        // + NP-1 per-CB-slot SPSC freed-pages rings [3] x 8192 (197,760 B total, 0 GPU atomics!) in Set 24.
        const V41InlineRopeParams init_rp = omlx::v41::dspark::build_inline_yarn_rope_params(
            impl_->topo.rope_theta,
            impl_->topo.compress_rope_theta,
            impl_->topo.original_seq_len,
            impl_->topo.rope_factor,
            impl_->topo.beta_fast,
            impl_->topo.beta_slow);
        impl_->buf_inline_rope_params = alloc_shared_untracked(dev, sizeof(V41InlineRopeParams), &init_rp);
        impl_->buf_hybrid_stop_table = alloc_shared_untracked(dev, sizeof(omlx::v41::HybridGpuStopTable));
        for (uint32_t rs = 0u; rs < kFreedPagesRingSlots; ++rs) {
            impl_->buf_freed_pages_hdrs[rs] = alloc_shared_untracked(dev, sizeof(V41GpuFreedPagesRingHeader));
            impl_->buf_freed_pages_entries_slots[rs] = alloc_shared_untracked(
                dev, size_t(kFreedPagesRingCap) * sizeof(V41FreedPageEntry));
            if (!impl_->buf_freed_pages_hdrs[rs] || !impl_->buf_freed_pages_entries_slots[rs]) {
                s.error = "Failed allocating NP-1 per-slot SPSC FreedPagesRing buffers";
                if (impl_) impl_->summary = s;
                close();
                return s;
            }
        }
        impl_->buf_freed_pages_hdr = impl_->buf_freed_pages_hdrs[0];
        impl_->buf_freed_pages_entries = impl_->buf_freed_pages_entries_slots[0];
        constexpr size_t kZeroPageIdsSlotBytes = 32768u * sizeof(uint32_t);
        bool zero_ring_ok = true;
        for (uint32_t zs = 0u; zs < kNumDescriptorSlots; ++zs) {
            impl_->buf_zero_page_ids[zs] = alloc_shared_untracked(dev, kZeroPageIdsSlotBytes);
            if (!impl_->buf_zero_page_ids[zs]) zero_ring_ok = false;
        }
        if (!impl_->buf_inline_rope_params || !impl_->buf_hybrid_stop_table || !zero_ring_ok) {
            s.error = "Failed allocating Inline YaRN RoPE, HybridGpuStopTable, or UP6 zero_page_ids buffers";
            if (impl_) impl_->summary = s;
            close();
            return s;
        }
        {
            auto* stop_tbl = reinterpret_cast<omlx::v41::HybridGpuStopTable*>(impl_->buf_hybrid_stop_table.contents);
            std::memset(stop_tbl, 0, sizeof(omlx::v41::HybridGpuStopTable));
            stop_tbl->clear();
        }
        impl_->global_ptrs.rope_cos_ptr = impl_->buf_inline_rope_params.gpuAddress;
        impl_->global_ptrs.rope_sin_ptr = 0ULL;
        impl_->global_ptrs.rope_mode = kRopeModeInlineYarn;
        impl_->global_ptrs.rope_max_pos = 0xFFFFFFFFu;
        for (uint32_t rs = 0u; rs < kFreedPagesRingSlots; ++rs) {
            auto* fhdr = reinterpret_cast<V41GpuFreedPagesRingHeader*>(impl_->buf_freed_pages_hdrs[rs].contents);
            auto* fents = reinterpret_cast<V41FreedPageEntry*>(impl_->buf_freed_pages_entries_slots[rs].contents);
            std::memset(fhdr, 0, sizeof(V41GpuFreedPagesRingHeader));
            fhdr->entries_ptr = impl_->buf_freed_pages_entries_slots[rs].gpuAddress;
            fhdr->capacity = kFreedPagesRingCap;
            fhdr->mask = kFreedPagesRingCap - 1u;
            impl_->p2_pool.bind_freed_pages_ring_slot(rs, fhdr, impl_->buf_freed_pages_hdrs[rs].gpuAddress, fents);
        }
        impl_->p2_pool.set_async_zero_enabled(true);

        auto& arena = impl_->runtime->arena();
        // NP-10 24/32 Residency Map (8 spare sets):
        //   Set 20 = KV slabs 0..2 (3x4.5G), Set 21 = KV slabs 3..4 (2x4.5G),
        //   Set 22' = Idx + StatePool merged (5.40G @ max_slots=32!), Set 23 inactive,
        //   Set 24 = Scratch + Inline RoPE + FreedRing + ZeroPageIds (separate from Set 22'!).
        const std::vector<id<MTLBuffer>> empty_extra;
        std::vector<id<MTLBuffer>> init_scratch = impl_->build_set24_scratch_buffers(empty_extra);
        // UP3-P10d (RT2-D4-11): embed ANE IOSurface buffers in Set 24 (0 extra sets; NEVER Set 25!).
        impl_->wait_for_ane_idle();
        init_scratch.insert(
            init_scratch.end(),
            impl_->ane_iosurface_buffers.begin(),
            impl_->ane_iosurface_buffers.end());
        if (!arena.register_slab_buffers(
                ResidencyArena::kScratchSetId,
                kSlabRoleRuntimeScratch,
                kStorageSharedUntracked,
                0u, kNumLayers,
                init_scratch,
                /*attach_immediately=*/true,
                err)) {
            s.error = "P2 Scratch unified arena registration failed: " + err;
            if (impl_) impl_->summary = s;
            close();
            return s;
        }
        if (!arena.register_design_b_kv_slabs(
                impl_->p2_pool.kv_slab_buffers(),
                impl_->p2_pool.idx_slab_buffers(),
                impl_->p2_pool.state_pool_buffers(),
                err)) {
            s.error = "P2 Design B grouped KV/Idx+StatePool (Set 22') registration failed: " + err;
            if (impl_) impl_->summary = s;
            close();
            return s;
        }
        if (!impl_->p2_attn.init_with_shared_runtime(
                &impl_->p2_pool, impl_->native_root, dev, q4, comp, &err)) {
            s.error = "P2 DecodeAttnDispatcher::init_with_shared_runtime failed: " + err;
            if (impl_) impl_->summary = s;
            close();
            return s;
        }
        s.p2_ready = true;
        s.p2_uses_shared_queue = impl_->p2_attn.uses_shared_queue();
        s.p2_uses_shared_compiler = impl_->p2_attn.uses_shared_compiler();
        s.p2_residency_sets_accounted = true;
        s.p2_unified_in_arena = true;
        s.p2_external_sets = 0u;
    }

    // 2. Pillar 3: MoE C4/B2 NAX Dispatcher
    {
        std::string err;
        if (!impl_->p3_moe.init(dev, impl_->native_root, err)) {
            s.error = "P3 MoeDispatcher::init failed: " + err;
            if (impl_) impl_->summary = s;
            close();
            return s;
        }
        s.p3_ready = true;
        s.p3_pso_count = impl_->p3_moe.num_psos_compiled();
        s.p3_pso_total_count = impl_->p3_moe.num_psos_total_compiled();
    }

    // 3. Pillar 4: Native 2D MXFP8 Dense Dispatcher
    {
        std::string err;
        const std::string p4_hdr = impl_->native_root + "/dense/dense_mxfp8_dispatch.h";
        const std::string p4_shader = shaders_dir + "/p4_dense_mxfp8_nax.metal";
        if (!impl_->p4_dense.initialize(dev, abi_hdr, p4_hdr, p4_shader, &err)) {
            s.error = "P4 DenseMxfp8Dispatcher::initialize failed: " + err;
            if (impl_) impl_->summary = s;
            close();
            return s;
        }
        s.p4_ready = true;
    }

    // 4. Pillar 5: W0-P1v2 Streaming Sparse Indexer Dispatcher
    {
        std::string err;
        const std::string p5_shader = shaders_dir + "/p5_indexer_w0p1v2.metal";
        if (!impl_->p5_indexer.initialize(dev, p5_shader, &err)) {
            s.error = "P5 Metal41P5IndexerDispatcher::initialize failed: " + err;
            if (impl_) impl_->summary = s;
            close();
            return s;
        }
        s.p5_ready = true;
        s.p5_pso_count = impl_->p5_indexer.compiled_pso_count();
    }

    // 5. Pillar 6: W0-P2v3 Flash-CSA2 + 0-ULP Epilogue Dispatcher
    {
        const std::string p6_shader = shaders_dir + "/p6_csa2_w0p2v3.metal";
        const auto rep = impl_->p6_csa2.initialize(dev, p6_shader);
        if (!rep.ok) {
            s.error = "P6 Csa2W0P2v3Dispatcher::initialize failed: " + rep.error;
            if (impl_) impl_->summary = s;
            close();
            return s;
        }
        // Track O URP: PSOs and the 273 MiB of pool scratch exist only when opted in. ensure_forward_scratch makes the
        // buffers resident: Shared ones in Set 24, Private ones in an external set.
        if (omlx::v41::urp::urp_enabled()) {
            omlx::v41::urp::O56UrpConfig urp_cfg{};
            urp_cfg.native_root = impl_->native_root;
            std::string urp_err;
            impl_->o56_urp = omlx::v41::urp::O56UrpDispatcher::create(dev, urp_cfg, &urp_err);
            if (impl_->o56_urp == nullptr) {
                s.error = "O56UrpDispatcher::create failed: " + urp_err;
                if (impl_) impl_->summary = s;
                close();
                return s;
            }
        }
        s.p6_ready = true;
    }

    // 6. Pillar 7: SplitZip-12b Head/Embed + ECF4 Engram + HybridEngramController -> P1 ResidencyArena
    {
        std::string err;
        const std::string p7_shader = shaders_dir + "/p7_head_embed_engram.metal";
        if (!impl_->p7_codecs.init(dev, p7_shader, abi_hdr, &err)) {
            s.error = "P7 P7MetalPipelines::init failed: " + err;
            if (impl_) impl_->summary = s;
            close();
            return s;
        }
        s.p7_ready = true;

        // Wire P7 HybridEngramController directly into P1 ResidencyArena transitions!
        // Canonical default per PREFERENCES_LOCKED_v12/v13 & BASELINE_LOCKED_option3b §2:
        // RAM ECF4 (`kEngramEcf4BitPackRam`), with automatic Un-map-Before-Grow SSD spill on KV > 42 GiB
        // and explicit SSD opt-out via `promote_engram_to_ram=false` / `engram_ssd_offload=True`.
        impl_->engram_controller = omlx::v41::codecs::HybridEngramController{};
        impl_->engram_controller.mode = kEngramEcf4BitPackRam;
        impl_->engram_controller.state = 0u;
        impl_->engram_controller.active_engram_sets = ResidencyArena::kEngramSetCount;
        impl_->engram_controller.active_kv_sets = 3u;
        impl_->engram_controller.ram_promoted_on_bottleneck = true;
        impl_->engram_controller.set_hybrid_transition_callback([this](ResidencySlabPlan* plan) -> bool {
            impl_->hybrid_cb_hit = true;
            impl_->last_cb_err.clear();
            auto& arena = impl_->runtime->arena();
            const auto st = arena.stats();
            if (st.moe_active_sets == 0u && st.engram_active_sets == 0u) {
                return true;
            }
            // W14-01: StatePoolManager owns usable KV slabs via Sets 20/21; pass empty extra_kv so
            // slots 25..30 are NOT allocated with 6 unused KV slabs on hybrid SSD transition.
            const bool ok = arena.transition_to_hybrid_ssd({}, impl_->last_cb_err);
            if (ok) {
                impl_->global_ptrs.engram_mode = kEngramHybridSsd;
                if (plan != nullptr) {
                    *plan = arena.plan();
                }
            }
            return ok;
        });
        impl_->engram_controller.set_ram_promotion_callback([this](ResidencySlabPlan* plan) -> bool {
            impl_->promote_cb_hit = true;
            impl_->last_cb_err.clear();
            auto& arena = impl_->runtime->arena();
            const auto st = arena.stats();
            const bool has_engram_src =
                impl_->host_engram[0].loaded || impl_->host_engram[1].loaded ||
                impl_->disk_engram_specs[0].valid || impl_->disk_engram_specs[1].valid;
            if (!has_engram_src && st.moe_active_sets == 0u && st.engram_active_sets == 0u) {
                return true;
            }
            bool newly_promoted_ecf4 = false;
            if (has_engram_src) {
                if (!impl_->promote_engram_tables_to_ram_ecf4(impl_->last_cb_err)) {
                    return false;
                }
                newly_promoted_ecf4 = true;
            }
            const bool ok = arena.transition_to_full_ram(impl_->last_cb_err);
            if (ok) {
                impl_->global_ptrs.engram_mode = kEngramEcf4BitPackRam;
                if (plan != nullptr) {
                    *plan = arena.plan();
                }
            } else if (newly_promoted_ecf4) {
                // Roll back newly registered Engram RAM slabs (slots 13..19) & reset ram_engram_ecf4!
                for (uint32_t s = 0u; s < ResidencyArena::kEngramSetCount; ++s) {
                    arena.release_slab(ResidencyArena::kEngramSetStart + s);
                }
                for (uint32_t ti = 0u; ti < kNumEngramLayers; ++ti) {
                    impl_->ram_engram_ecf4[ti].reset();
                }
                impl_->engram_controller.mode = kEngramHybridSsd;
                impl_->engram_controller.state = 2u;
                impl_->engram_controller.active_engram_sets = 0u;
                impl_->global_ptrs.engram_mode = kEngramHybridSsd;
                arena.set_engram_mode(kEngramHybridSsd);
            }
            return ok;
        });
        s.default_engram_mode = impl_->engram_controller.mode;
    }

    // 7. Pillar 8: W0-P3v2 Pure-GPU mHC + FP32 Gate + <15us CountingSort + MultiSeqMeta Dispatcher
    {
        std::string err;
        const std::string p8_shader = shaders_dir + "/p8_mhc_gate_w0p3v2.metal";
        if (!impl_->p8_mhc.initialize(dev, p8_shader.c_str(), &err)) {
            s.error = "P8 MhcGateMultiSeqDispatcher::initialize failed: " + err;
            if (impl_) impl_->summary = s;
            close();
            return s;
        }
        s.p8_ready = true;
        s.p8_pso_count = impl_->p8_mhc.compiled_pso_count();
    }

    // 8. NP-1 3-slot Metal 4.1 command allocator, command buffer, and 24-slot argument table ring [3]
    @autoreleasepool {
        for (uint32_t cs = 0u; cs < kNumDescriptorSlots; ++cs) {
            impl_->cmd_allocs[cs] = [dev newCommandAllocator];
            impl_->cmd_bufs[cs] = [dev newCommandBuffer];
            MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
            atd.maxBufferBindCount = kV41MaxBufferBindCount;
            NSError* at_err = nil;
            impl_->arg_tables[cs] = [dev newArgumentTableWithDescriptor:atd error:&at_err];
            if (impl_->cmd_allocs[cs] == nil || impl_->cmd_bufs[cs] == nil || impl_->arg_tables[cs] == nil) {
                s.error = "Failed allocating NP-1 3-slot MTL4 command allocator/buffer/argument table";
                if (impl_) impl_->summary = s;
                close();
                return s;
            }
            impl_->slot_flight[cs] = SlotFlightState{};
        }
        impl_->active_cb_slot = 0u;
        impl_->in_flight_cb_count = 0u;
        impl_->cmd_alloc = impl_->cmd_allocs[0];
        impl_->cmd_buf = impl_->cmd_bufs[0];
        impl_->arg_table = impl_->arg_tables[0];
        // NP-10: Side MTL4CommandQueue q_eng + MTLEvents for M <= 256 Engram gather overlap!
        NSError* qeng_err = nil;
        MTL4CommandQueueDescriptor* qed = [MTL4CommandQueueDescriptor new];
        qed.label = @"v41_q_eng_overlap";
        impl_->eng_queue4 = [dev newMTL4CommandQueueWithDescriptor:qed error:&qeng_err];
        impl_->eng_l1_alloc = [dev newCommandAllocator];
        impl_->eng_l1_cb = [dev newCommandBuffer];
        impl_->eng_l14_alloc = [dev newCommandAllocator];
        impl_->eng_l14_cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* eatd = [MTL4ArgumentTableDescriptor new];
        eatd.maxBufferBindCount = kV41MaxBufferBindCount;
        impl_->eng_arg_table = [dev newArgumentTableWithDescriptor:eatd error:&qeng_err];
        for (int k = 0; k < 3; ++k) {
            impl_->q4_split_alloc[k] = [dev newCommandAllocator];
            impl_->q4_split_cb[k] = [dev newCommandBuffer];
        }
        impl_->ev_hash = [dev newEvent];
        impl_->ev_eng_l1 = [dev newEvent];
        impl_->ev_eng_l14 = [dev newEvent];
        impl_->eng_ev_seq = 0ULL;
        if (impl_->eng_queue4 != nil) {
            impl_->runtime->arena().set_mirror_queue(
                impl_->eng_queue4, ResidencyArena::kDefaultEngramMirrorMask);
        }
    }

    const auto astats = impl_->runtime->arena().stats();
    s.arena_active_sets = astats.active_sets_on_queue;
    s.arena_external_sets = astats.external_active_sets;
    s.arena_max_sets = astats.max_residency_sets;
    s.init_ms = now_ms() - t0;
    s.ok = true;
    // Capture host vm_compressor & swapouts baseline at engine init so RAM-Engram promotion
    // enforces Turn 79 Option A / PREFERENCES_LOCKED_v18 (comp_delta <= 2 GiB && comp_abs <= 16 GiB
    // && swapouts_delta == 0), aligned identically with vm_watchdog.py!
    {
        vm_size_t page_sz = 16384u;
        host_page_size(mach_host_self(), &page_sz);
        vm_statistics64_data_t vm{};
        mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                              reinterpret_cast<host_info64_t>(&vm), &cnt) == KERN_SUCCESS) {
            impl_->init_compressor_bytes_ = uint64_t(vm.compressor_page_count) * uint64_t(page_sz);
            impl_->init_swapouts_ = uint64_t(vm.swapouts);
            impl_->init_compressor_captured_ = true;
        }
    }
    impl_->initialized = true;
    impl_->summary = s;
    // Defer starting the 1.0 s mlx#5138 heartbeat until finalize_loaded_weights() completes
    // so bulk 40L/MTP/Engram loading never contends with [rs requestResidency] ticks.
    return s;
    } @catch (NSException* ex) {
        s.ok = false;
        s.error = std::string("NSException in IntegratedForwardEngine::initialize: ") +
                  [[ex name] UTF8String] + " — " + [[ex reason] UTF8String];
        if (impl_) impl_->summary = s;
        close();
        return s;
    }
}

bool IntegratedForwardEngine::is_ready() const noexcept {
    return impl_ && impl_->initialized;
}

bool IntegratedForwardEngine::has_loaded_weights() const noexcept {
    return impl_ && impl_->weights_finalized;
}

uint32_t IntegratedForwardEngine::max_slots() const noexcept {
    if (impl_ && impl_->initialized) {
        return omlx::v41::effective_max_batch(impl_->p2_pool.abi().max_batch);
    }
    return kMaxBatch;
}

bool IntegratedForwardEngine::mode1_direct_paged_ready() const noexcept {
    // Truthful readiness: Csa2W0P2v3Dispatcher::initialize() compiles both MODE1 direct-paged
    // PSOs (p6_csa2_w0p2v3_64h_mode1_paged{,_epi}_bf16) before setting p6_csa2.is_ready(), and
    // v41_integrated_model_exec.mm wires MODE1 direct-paged multi-seq prefill whenever
    // !topo.opt_in_act_mxfp8_tierb (kP6FlagQMxfp8 has no MODE1 PSO).
    return impl_ && impl_->initialized && impl_->p6_csa2.is_ready() &&
           !impl_->topo.opt_in_act_mxfp8_tierb;
}

IntegratedInitSummary IntegratedForwardEngine::init_summary() const {
    return impl_ ? impl_->summary : IntegratedInitSummary{};
}

const ModelTopologyConfig& IntegratedForwardEngine::topology() const noexcept {
    static const ModelTopologyConfig kDefaultTopo = ModelTopologyConfig::canonical_40l();
    return impl_ ? impl_->topo : kDefaultTopo;
}

bool IntegratedForwardEngine::is_quarantined() const noexcept {
    return was_quarantined_;
}

size_t IntegratedForwardEngine::quarantined_engine_count() noexcept {
    std::lock_guard<std::mutex> lk(engine_quarantine_mutex());
    return engine_quarantine_store().size();
}

void IntegratedForwardEngine::test_force_quarantine_next_close(bool enable) noexcept {
    force_quarantine_on_close_ = enable;
}

HeartbeatStatsResult IntegratedForwardEngine::heartbeat_stats() const {
    HeartbeatStatsResult out{};
    if (!impl_ || !impl_->runtime || !impl_->runtime->is_ready()) return out;
    const auto st = impl_->runtime->arena().stats();
    out.running = st.heartbeat_running;
    out.refresh_count = st.heartbeat_refresh_count;
    out.skipped_busy_sets = st.heartbeat_skipped_busy_sets;
    out.skipped_pressure_count = st.heartbeat_skipped_pressure_count;
    out.last_duration_us = st.last_heartbeat_duration_us;
    out.memory_pressure_critical = st.memory_pressure_critical;
    out.recommended_max_working_set_bytes = st.recommended_max_working_set_bytes;
    return out;
}

ResidencySummaryResult IntegratedForwardEngine::residency_summary() const {
    ResidencySummaryResult out{};
    if (!impl_ || !impl_->runtime || !impl_->runtime->is_ready()) return out;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    out.arena_stats = impl_->runtime->arena().stats();
    out.recommended_max_working_set_bytes = impl_->runtime->arena().recommended_max_working_set_bytes();
    out.current_allocated_bytes = impl_->runtime->current_allocated_bytes();
    out.dspark_set12_bytes = impl_->dspark_total_bytes;
    out.scratch_set_bytes = impl_->runtime->arena().slot_total_bytes(ResidencyArena::kScratchSetId);
    out.dspark_residency_set_id = impl_->dspark_residency_set_id;
    const auto& arena = impl_->runtime->arena();
    const auto pm = impl_->p2_pool.metrics();
    out.active_kv_slabs = pm.active_kv_slabs;
    out.max_kv_slabs = impl_->p2_pool.max_kv_slab_count();
    out.n_kv_pages_cap = impl_->p2_pool.abi().n_kv_pages_cap;
    uint32_t arena_kv_sets =
        (arena.is_slab_attached(kLazyKvSet0Id) ? 1u : 0u) +
        (arena.is_slab_attached(kLazyKvSet1Id) ? 1u : 0u);
    for (uint32_t h = 0u; h < ResidencyArena::kHybridKvSetCount; ++h) {
        if (arena.is_slab_attached(ResidencyArena::kHybridKvSetStart + h)) {
            arena_kv_sets += 1u;
        }
    }
    const uint32_t arena_idx_sets =
        arena.is_slab_attached(ResidencyArena::kIdxSetId) ? 1u : 0u;
    out.kv_residency_set_count = pm.kv_residency_set_count + arena_kv_sets;
    out.idx_residency_set_count = pm.idx_residency_set_count + arena_idx_sets;
    out.cow_clones_performed = pm.cow_clones_performed;
    out.gpu_freed_pages_drained = pm.gpu_freed_pages_drained;

    // DEV-13 & S2-LOW-1: Exact per-table L1/L14/metadata/total ECF4 slab accounting!
    // Per-slab bytes include ONLY the 5 slab buffers (sm4, huff, sb64, u15, sc1);
    // huff_lut_buf is accounted solely in meta_bytes & total_bytes (ZERO double-counting!).
    for (uint32_t ti = 0u; ti < kNumEngramLayers; ++ti) {
        const auto& eb = impl_->ram_engram_ecf4[ti];
        if (!eb.is_ready()) continue;
        uint64_t tbl_slabs_total = 0ULL;
        const uint64_t lut_bytes = (eb.huff_lut_buf != nil) ? uint64_t(eb.huff_lut_buf.length) : 0ULL;
        uint64_t tbl_meta = lut_bytes;
        for (uint32_t s = 0u; s < std::min<uint32_t>(eb.num_slabs, kEngramTotalResidencySets); ++s) {
            const auto& sb = eb.slabs[s];
            const uint64_t b_sm4 = sb.sm4_table ? uint64_t(sb.sm4_table.length) : 0ULL;
            const uint64_t b_huf = sb.huff_stream ? uint64_t(sb.huff_stream.length) : 0ULL;
            const uint64_t b_sb64 = sb.sb64_offsets ? uint64_t(sb.sb64_offsets.length) : 0ULL;
            const uint64_t b_u15 = sb.u15_deltas ? uint64_t(sb.u15_deltas.length) : 0ULL;
            const uint64_t b_sc1 = sb.scales_1bit ? uint64_t(sb.scales_1bit.length) : 0ULL;
            const uint64_t slab_b = b_sm4 + b_huf + b_sb64 + b_u15 + b_sc1;
            const uint64_t meta_b = b_sb64 + b_u15 + b_sc1;
            tbl_slabs_total += slab_b;
            tbl_meta += meta_b;
            if (ti == 0u) out.engram_l1_slab_bytes[s] = slab_b;
            else          out.engram_l14_slab_bytes[s] = slab_b;
            out.engram_paired_set_bytes[s] += slab_b;
        }
        const uint64_t tbl_total = tbl_slabs_total + lut_bytes;
        if (ti == 0u) {
            out.engram_l1_total_bytes = tbl_total;
            out.engram_l1_meta_bytes = tbl_meta;
        } else {
            out.engram_l14_total_bytes = tbl_total;
            out.engram_l14_meta_bytes = tbl_meta;
        }
        out.engram_ecf4_total_bytes += tbl_total;
    }
    return out;
}

GrowKvSlabResult IntegratedForwardEngine::grow_kv_slab_if_needed() {
    GrowKvSlabResult out{};
    if (!impl_ || !impl_->initialized) {
        out.error = "IntegratedForwardEngine is not initialized";
        return out;
    }
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    impl_->ensure_statepool_drain_wired();
    const uint32_t before = impl_->p2_pool.active_kv_slab_count();
    if (before >= impl_->p2_pool.max_kv_slab_count()) {
        out.ok = true;
        out.grew = false;
        out.active_kv_slabs = before;
        out.n_kv_pages_cap = impl_->p2_pool.abi().n_kv_pages_cap;
        out.active_sets_on_queue = impl_->runtime->arena().stats().active_sets_on_queue;
        return out;
    }
    // S2-M3 FIX: Atomically grow lazy KV slab + register Design B sets with full rollback on failure!
    std::string err;
    auto& arena = impl_->runtime->arena();
    if (!impl_->p2_pool.grow_lazy_kv_slab_with_external_residency(
            [&arena](const std::vector<id<MTLBuffer>>& kv_s,
                     const std::vector<id<MTLBuffer>>& idx_s,
                     std::string& reg_err) -> bool {
                return arena.register_design_b_kv_slabs(kv_s, idx_s, reg_err);
            },
            &err)) {
        out.error = "grow_lazy_kv_slab failed: " + err;
        return out;
    }
    out.ok = true;
    out.grew = (impl_->p2_pool.active_kv_slab_count() > before);
    out.active_kv_slabs = impl_->p2_pool.active_kv_slab_count();
    out.n_kv_pages_cap = impl_->p2_pool.abi().n_kv_pages_cap;
    out.active_sets_on_queue = arena.stats().active_sets_on_queue;
    return out;
}

bool IntegratedForwardEngine::reservation_fcfs_enqueue(
    uint64_t req_id, uint32_t prompt_pages, uint32_t decode_lease_pages)
{
    if (!impl_ || !impl_->initialized) return false;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    return impl_->p2_pool.enqueue_reservation(req_id, prompt_pages, decode_lease_pages);
}

bool IntegratedForwardEngine::reservation_fcfs_try_admit(
    uint64_t& admitted_req_id_out, bool allow_easy_backfill)
{
    if (!impl_ || !impl_->initialized) return false;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    return impl_->p2_pool.try_admit_next(admitted_req_id_out, allow_easy_backfill);
}

bool IntegratedForwardEngine::reservation_fcfs_consume(uint64_t req_id, uint32_t pages_allocated) {
    if (!impl_ || !impl_->initialized) return false;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    return impl_->p2_pool.consume_reservation_pages(req_id, pages_allocated);
}

bool IntegratedForwardEngine::reservation_fcfs_release(uint64_t req_id) {
    if (!impl_ || !impl_->initialized) return false;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    return impl_->p2_pool.release_reservation(req_id);
}

bool IntegratedForwardEngine::reservation_fcfs_reserve_decode_lease(uint64_t req_id, uint32_t lease_pages) {
    if (!impl_ || !impl_->initialized) return false;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    return impl_->p2_pool.reserve_decode_lease(req_id, lease_pages);
}

ReservationStatsResult IntegratedForwardEngine::reservation_fcfs_stats() const {
    ReservationStatsResult out{};
    if (!impl_ || !impl_->initialized) return out;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    const auto pm = impl_->p2_pool.metrics();
    out.admission_page_limit = impl_->p2_pool.admission_page_limit();
    out.free_kv_pages = impl_->p2_pool.free_kv_pages_count();
    out.available_admission_pages = impl_->p2_pool.available_admission_pages();
    out.reserved_pages = pm.reserved_pages;
    out.queued_reservations = pm.queued_reservations;
    out.active_kv_slabs = pm.active_kv_slabs;
    out.max_kv_slabs = impl_->p2_pool.max_kv_slab_count();
    out.preemptions_performed = pm.preemptions_performed;
    return out;
}

bool IntegratedForwardEngine::preempt_slot_to_host(
    uint16_t slot_id, uint64_t& snapshot_id_out, uint32_t& pages_freed_out, std::string& error_out)
{
    snapshot_id_out = 0ULL;
    pages_freed_out = 0u;
    if (!impl_ || !impl_->initialized) {
        error_out = "IntegratedForwardEngine is not initialized";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    impl_->ensure_statepool_drain_wired();
    omlx::v41::PreemptedSlotSnapshot snap{};
    if (!impl_->p2_pool.preempt_slot_to_host(slot_id, snap, &error_out)) {
        return false;
    }
    const uint64_t sid = impl_->next_preempt_snapshot_id++;
    pages_freed_out = snap.pages_freed;
    impl_->preempted_snapshots[sid] = std::move(snap);
    snapshot_id_out = sid;
    return true;
}

bool IntegratedForwardEngine::restore_preempted_slot(
    uint16_t dst_slot, uint64_t snapshot_id, std::string& error_out)
{
    if (!impl_ || !impl_->initialized) {
        error_out = "IntegratedForwardEngine is not initialized";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    auto it = impl_->preempted_snapshots.find(snapshot_id);
    if (it == impl_->preempted_snapshots.end()) {
        error_out = "restore_preempted_slot: unknown snapshot_id " + std::to_string(snapshot_id);
        return false;
    }
    impl_->ensure_statepool_drain_wired();
    if (!impl_->p2_pool.restore_preempted_slot(dst_slot, it->second, &error_out)) {
        return false;
    }
    impl_->preempted_snapshots.erase(it);
    return true;
}

IntegratedSingleCbParityResult IntegratedForwardEngine::verify_all_8_pillars_single_cb() {
    IntegratedSingleCbParityResult res{};
    if (!impl_->initialized) {
        res.error = "IntegratedForwardEngine is not initialized";
        return res;
    }

    @autoreleasepool {
        id<MTLDevice> dev = impl_->runtime->device();
        id<MTL4CommandQueue> q4 = impl_->runtime->queue4();
        std::vector<id<MTLBuffer>> bufs;
        bufs.reserve(128);

        std::mt19937 rng(20261219u);
        std::uniform_real_distribution<float> u_small(-0.25f, 0.25f);
        std::uniform_int_distribution<int> u_byte(0, 255);

        // ====================================================================
        // PREPARE ALL 8 PILLAR INPUTS & INDEPENDENT FP64/EXACT CPU ORACLES
        // ====================================================================

        // --- A. Pillar 7 SplitZip-12b Embed (M=4, N=128, K=5120) ---
        constexpr uint32_t kEmbM = 4u;
        constexpr uint32_t kEmbN = 128u;
        std::vector<uint16_t> emb_w_bf16(size_t(kEmbN) * kDim);
        for (size_t i = 0; i < emb_w_bf16.size(); ++i) {
            emb_w_bf16[i] = f32_to_bf16(u_small(rng));
        }
        // Inject deliberate escape exponents (outside [112..126]) to test escape path!
        emb_w_bf16[3u * kDim + 7u] = f32_to_bf16(128.5f);
        emb_w_bf16[17u * kDim + 123u] = f32_to_bf16(-1e-6f);
        const auto emb_packed = omlx::v41::codecs::pack_splitzip12_bf16(
            emb_w_bf16.data(), kEmbN, kDim, kSplitZip12ExpBase, false, 4u);
        omlx::v41::codecs::P7SplitZip12DeviceBuffers emb_dev;
        if (!emb_dev.upload(dev, emb_packed)) {
            res.error = "P7 embed upload failed";
            return res;
        }
        bufs.push_back(emb_dev.sm_u8);
        bufs.push_back(emb_dev.exp4_pk);
        bufs.push_back(emb_dev.row_esc_off);
        bufs.push_back(emb_dev.esc_pos);
        bufs.push_back(emb_dev.esc_bf);
        const std::array<int32_t, kEmbM> emb_ids = {3, 17, 64, 127};
        id<MTLBuffer> b_emb_ids = alloc_untracked_shared(dev, sizeof(emb_ids), bufs);
        std::memcpy(b_emb_ids.contents, emb_ids.data(), sizeof(emb_ids));
        id<MTLBuffer> b_emb_out = alloc_untracked_shared(dev, size_t(kEmbM) * kDim * 2u, bufs);
        id<MTLBuffer> b_emb_par = alloc_untracked_shared(dev, sizeof(omlx::v41::codecs::P7EmbedParamsHost), bufs);
        omlx::v41::codecs::P7EmbedParamsHost emb_par{kEmbM, kEmbN, kDim, kSplitZip12ExpBase};
        std::memcpy(b_emb_par.contents, &emb_par, sizeof(emb_par));

        // --- B. Pillar 7 ECF4_BitPack Engram Gather (24 rows from 256-row table) ---
        constexpr uint32_t kEngTableRows = 256u;
        constexpr uint32_t kEngGatherRows = 24u;
        std::vector<uint8_t> eng_w_fp8(size_t(kEngTableRows) * 256u);
        std::vector<uint8_t> eng_s_u8(size_t(kEngTableRows) * 8u);
        for (size_t i = 0; i < eng_w_fp8.size(); ++i) {
            uint8_t b = static_cast<uint8_t>(u_byte(rng));
            if ((b & 0x7Fu) == 0x7Fu) b = 0x38u; // finite E4M3FN
            eng_w_fp8[i] = b;
        }
        for (size_t i = 0; i < eng_s_u8.size(); ++i) {
            eng_s_u8[i] = (i % 19u == 0u) ? 118u : ((i & 1u) ? 119u : 120u); // includes Format-A escapes!
        }
        const auto eng_packed = omlx::v41::codecs::pack_ecf_engram_rows(
            eng_w_fp8.data(), eng_s_u8.data(), kEngTableRows, kEngramEcf4BitPackRam, 119u, 120u, 4u);
        omlx::v41::codecs::P7EcfEngramDeviceBuffers eng_dev;
        if (!eng_dev.upload(dev, eng_packed)) {
            res.error = "P7 ECF4 upload failed";
            return res;
        }
        bufs.push_back(eng_dev.sm4_table);
        bufs.push_back(eng_dev.huff_stream);
        bufs.push_back(eng_dev.sb64_offsets);
        bufs.push_back(eng_dev.u15_deltas);
        bufs.push_back(eng_dev.scales_1bit);
        bufs.push_back(eng_dev.huff_lut_buf);
        std::vector<uint32_t> eng_row_ids(kEngGatherRows);
        for (uint32_t i = 0; i < kEngGatherRows; ++i) eng_row_ids[i] = (i * 11u + 5u) % kEngTableRows;
        id<MTLBuffer> b_eng_ids = alloc_untracked_shared(dev, kEngGatherRows * 4u, bufs);
        std::memcpy(b_eng_ids.contents, eng_row_ids.data(), kEngGatherRows * 4u);
        id<MTLBuffer> b_eng_out = alloc_untracked_shared(dev, size_t(kEngGatherRows) * 256u * 2u, bufs);
        id<MTLBuffer> b_eng_par = alloc_untracked_shared(dev, sizeof(omlx::v41::codecs::P7EngramGatherParamsHost), bufs);
        omlx::v41::codecs::P7EngramGatherParamsHost eng_par{kEngGatherRows, 0u, 119u, 120u};
        std::memcpy(b_eng_par.contents, &eng_par, sizeof(eng_par));

        // --- C. Pillar 8 W0-P3v2 Pure-GPU mHC (B=1, POST=true, NEED_X=true) ---
        const auto mhc_regime = v41::p8::select_mhc_regime(1u, /*is_prefill=*/false, /*layer=*/2u, /*is_ffn=*/true, /*skip=*/false);
        std::vector<uint16_t> mhc_h_old(4u * kDim), mhc_sub(kDim), mhc_norm_w(kDim);
        std::vector<float> mhc_post_in(4u), mhc_comb_in(16u), mhc_pre_in(4u);
        std::vector<float> mhc_fn_w(24u * 4u * kDim), mhc_scale_w(3u), mhc_base_w(24u);
        for (auto& v : mhc_h_old) v = f32_to_bf16(u_small(rng));
        for (auto& v : mhc_sub) v = f32_to_bf16(u_small(rng));
        // Explicit -0.0f (0x8000) adversarial group-32 probe at d=0..31:
        // verifies mHC K2 MXFP8 quant emits clean +0.0f (0x0000), never -0.0f/NaN!
        for (uint32_t d = 0u; d < 32u; ++d) {
            for (uint32_t i = 0; i < 4u; ++i) mhc_h_old[i * kDim + d] = 0x8000u;
            mhc_sub[d] = 0x8000u;
        }
        for (auto& v : mhc_norm_w) v = f32_to_bf16(0.8f + 0.4f * u_small(rng));
        for (uint32_t i = 0; i < 4u; ++i) {
            mhc_post_in[i] = 0.5f + 0.1f * float(i);
            mhc_pre_in[i] = 0.25f + 0.05f * float(i);
            for (uint32_t j = 0; j < 4u; ++j) mhc_comb_in[i * 4u + j] = (i == j) ? 0.7f : 0.1f;
        }
        for (auto& v : mhc_fn_w) v = u_small(rng) * 0.05f;
        mhc_scale_w = {0.5f, 0.5f, 0.5f};
        for (auto& v : mhc_base_w) v = u_small(rng) * 0.1f;

        // CPU exact oracle for P8 mHC (matches p8_mhc_k1_decode_b1 FP32 FMA + exact 20-iter Sinkhorn!)
        std::vector<uint16_t> ref_h_new_bf(4u * kDim);
        std::vector<double> ref_h_new(4u * kDim);
        std::vector<double> ref_pre_vec(kDim, 0.0);
        double h_sq_sum = 0.0;
        for (uint32_t d = 0; d < kDim; ++d) {
            const float res[4] = {
                bf16_to_f32(mhc_h_old[0u * kDim + d]),
                bf16_to_f32(mhc_h_old[1u * kDim + d]),
                bf16_to_f32(mhc_h_old[2u * kDim + d]),
                bf16_to_f32(mhc_h_old[3u * kDim + d]),
            };
            const float sv = bf16_to_f32(mhc_sub[d]);
            for (uint32_t s = 0; s < 4u; ++s) {
                float sm = 0.0f;
                for (uint32_t k = 0; k < 4u; ++k) {
                    sm = std::fma(mhc_comb_in[k * 4u + s], res[k], sm);
                }
                const float prod = mhc_post_in[s] * sv;
                const uint16_t h_bf_u16 = f32_to_bf16(prod + sm);
                ref_h_new_bf[s * kDim + d] = h_bf_u16;
                const float h_bf = bf16_to_f32(h_bf_u16);
                ref_h_new[s * kDim + d] = h_bf;
                h_sq_sum += double(h_bf) * double(h_bf);
                ref_pre_vec[d] += double(h_bf) * double(mhc_pre_in[s]);
            }
        }
        const double h_inv_rms = 1.0 / std::sqrt(h_sq_sum / double(4u * kDim) + 1e-20);
        std::array<double, 24> ref_mix{};
        for (uint32_t o = 0; o < 24u; ++o) {
            double dot = 0.0;
            for (uint32_t j = 0; j < 4u; ++j) {
                for (uint32_t d = 0; d < kDim; ++d) {
                    dot += ref_h_new[j * kDim + d] * double(mhc_fn_w[o * (4u * kDim) + j * kDim + d]);
                }
            }
            ref_mix[o] = dot * h_inv_rms;
        }
        std::array<double, 4> ref_pre_out{}, ref_post_out{};
        std::array<double, 16> ref_comb_out{};
        for (uint32_t i = 0; i < 4u; ++i) {
            ref_pre_out[i] = 1.0 / (1.0 + std::exp(-(ref_mix[i] * mhc_scale_w[0] + mhc_base_w[i]))) + 1e-6;
            ref_post_out[i] = 2.0 / (1.0 + std::exp(-(ref_mix[4u + i] * mhc_scale_w[1] + mhc_base_w[4u + i])));
        }
        for (uint32_t r = 0; r < 4u; ++r) {
            double mx_v = -1e30;
            for (uint32_t c = 0; c < 4u; ++c) {
                const double z = ref_mix[8u + r * 4u + c] * mhc_scale_w[2] + mhc_base_w[8u + r * 4u + c];
                ref_comb_out[r * 4u + c] = z;
                mx_v = std::max(mx_v, z);
            }
            double s = 0.0;
            for (uint32_t c = 0; c < 4u; ++c) {
                ref_comb_out[r * 4u + c] = std::exp(ref_comb_out[r * 4u + c] - mx_v);
                s += ref_comb_out[r * 4u + c];
            }
            for (uint32_t c = 0; c < 4u; ++c) ref_comb_out[r * 4u + c] = ref_comb_out[r * 4u + c] / s + 1e-6;
        }
        for (uint32_t it = 0; it < kHcSinkhornIters; ++it) {
            if (it > 0u) {
                for (uint32_t r = 0; r < 4u; ++r) {
                    double rs = 1e-6;
                    for (uint32_t c = 0; c < 4u; ++c) rs += ref_comb_out[r * 4u + c];
                    for (uint32_t c = 0; c < 4u; ++c) ref_comb_out[r * 4u + c] /= rs;
                }
            }
            for (uint32_t c = 0; c < 4u; ++c) {
                double cs = 1e-6;
                for (uint32_t r = 0; r < 4u; ++r) cs += ref_comb_out[r * 4u + c];
                for (uint32_t r = 0; r < 4u; ++r) ref_comb_out[r * 4u + c] /= cs;
            }
        }

        id<MTLBuffer> b_mhc_hold = alloc_untracked_shared(dev, mhc_h_old.size() * 2u, bufs);
        id<MTLBuffer> b_mhc_sub = alloc_untracked_shared(dev, mhc_sub.size() * 2u, bufs);
        id<MTLBuffer> b_mhc_pin = alloc_untracked_shared(dev, 16u, bufs);
        id<MTLBuffer> b_mhc_cin = alloc_untracked_shared(dev, 64u, bufs);
        id<MTLBuffer> b_mhc_prin = alloc_untracked_shared(dev, 16u, bufs);
        id<MTLBuffer> b_mhc_fn = alloc_untracked_shared(dev, mhc_fn_w.size() * 4u, bufs);
        id<MTLBuffer> b_mhc_nw = alloc_untracked_shared(dev, mhc_norm_w.size() * 2u, bufs);
        id<MTLBuffer> b_mhc_sw = alloc_untracked_shared(dev, 12u, bufs);
        id<MTLBuffer> b_mhc_bw = alloc_untracked_shared(dev, 96u, bufs);
        id<MTLBuffer> b_mhc_pbf = alloc_untracked_shared(dev, kDim * 2u, bufs);
        id<MTLBuffer> b_mhc_part = alloc_untracked_shared(dev, size_t(mhc_regime.n_tiles) * 26u * 4u, bufs);
        id<MTLBuffer> b_mhc_pout = alloc_untracked_shared(dev, 16u, bufs);
        id<MTLBuffer> b_mhc_postout = alloc_untracked_shared(dev, 16u, bufs);
        id<MTLBuffer> b_mhc_cout = alloc_untracked_shared(dev, 64u, bufs);
        id<MTLBuffer> b_mhc_xout = alloc_untracked_shared(dev, kDim * 2u, bufs);
        id<MTLBuffer> b_mhc_xqout = alloc_untracked_shared(dev, kDim * 2u, bufs);
        id<MTLBuffer> b_mhc_par = alloc_untracked_shared(dev, sizeof(P8MhcParams), bufs);
        std::memcpy(b_mhc_hold.contents, mhc_h_old.data(), mhc_h_old.size() * 2u);
        std::memcpy(b_mhc_sub.contents, mhc_sub.data(), mhc_sub.size() * 2u);
        std::memcpy(b_mhc_pin.contents, mhc_post_in.data(), 16u);
        std::memcpy(b_mhc_cin.contents, mhc_comb_in.data(), 64u);
        std::memcpy(b_mhc_prin.contents, mhc_pre_in.data(), 16u);
        std::memcpy(b_mhc_fn.contents, mhc_fn_w.data(), mhc_fn_w.size() * 4u);
        std::memcpy(b_mhc_nw.contents, mhc_norm_w.data(), mhc_norm_w.size() * 2u);
        std::memcpy(b_mhc_sw.contents, mhc_scale_w.data(), 12u);
        std::memcpy(b_mhc_bw.contents, mhc_base_w.data(), 96u);
        P8MhcParams mhc_par{};
        mhc_par.m_rows = 1u;
        mhc_par.d_dim = kDim;
        mhc_par.n_tiles = mhc_regime.n_tiles;
        mhc_par.sinkhorn_iters = kHcSinkhornIters;
        mhc_par.norm_eps = 1e-20f;
        mhc_par.hc_eps = 1e-6f;
        mhc_par.flags = (mhc_regime.post ? 1u : 0u) | (mhc_regime.need_x ? 2u : 0u) | 4u;
        std::memcpy(b_mhc_par.contents, &mhc_par, sizeof(mhc_par));

        // --- D. Pillar 4 Native 2D [32,32] MXFP8 Dense wq_a+wkv (B=1, N1=1280, N2=512, K=5120) ---
        constexpr uint32_t kP4N1 = 1280u;
        constexpr uint32_t kP4N2 = 512u;
        std::vector<uint16_t> p4_x_bf(kDim);
        for (auto& v : p4_x_bf) v = f32_to_bf16(u_small(rng));
        std::vector<uint8_t> p4_w1(size_t(kP4N1) * kDim), p4_s1(size_t(kP4N1 / 32u) * (kDim / 32u));
        std::vector<uint8_t> p4_w2(size_t(kP4N2) * kDim), p4_s2(size_t(kP4N2 / 32u) * (kDim / 32u));
        for (auto& b : p4_w1) { uint8_t v = static_cast<uint8_t>(u_byte(rng)); b = ((v & 0x7Fu) == 0x7Fu) ? 0x38u : v; }
        for (auto& b : p4_w2) { uint8_t v = static_cast<uint8_t>(u_byte(rng)); b = ((v & 0x7Fu) == 0x7Fu) ? 0x38u : v; }
        for (auto& b : p4_s1) b = static_cast<uint8_t>(120u + (u_byte(rng) % 7u));
        for (auto& b : p4_s2) b = static_cast<uint8_t>(120u + (u_byte(rng) % 7u));

        std::vector<double> ref_p4_y1(kP4N1, 0.0), ref_p4_y2(kP4N2, 0.0);
        for (uint32_t r = 0; r < kP4N1; ++r) {
            double acc = 0.0;
            for (uint32_t g = 0; g < kDim / 32u; ++g) {
                const double sc = e8m0_to_f32(p4_s1[(r >> 5) * (kDim / 32u) + g]);
                double ga = 0.0;
                for (uint32_t j = 0; j < 32u; ++j) {
                    ga += double(bf16_to_f32(p4_x_bf[g * 32u + j])) * double(fp8_e4m3_to_f32(p4_w1[size_t(r) * kDim + g * 32u + j]));
                }
                acc += ga * sc;
            }
            ref_p4_y1[r] = bf16_to_f32(f32_to_bf16(static_cast<float>(acc)));
        }
        for (uint32_t r = 0; r < kP4N2; ++r) {
            double acc = 0.0;
            for (uint32_t g = 0; g < kDim / 32u; ++g) {
                const double sc = e8m0_to_f32(p4_s2[(r >> 5) * (kDim / 32u) + g]);
                double ga = 0.0;
                for (uint32_t j = 0; j < 32u; ++j) {
                    ga += double(bf16_to_f32(p4_x_bf[g * 32u + j])) * double(fp8_e4m3_to_f32(p4_w2[size_t(r) * kDim + g * 32u + j]));
                }
                acc += ga * sc;
            }
            ref_p4_y2[r] = bf16_to_f32(f32_to_bf16(static_cast<float>(acc)));
        }
        id<MTLBuffer> b_p4_x = alloc_untracked_shared(dev, p4_x_bf.size() * 2u, bufs);
        id<MTLBuffer> b_p4_w1 = alloc_untracked_shared(dev, p4_w1.size(), bufs);
        id<MTLBuffer> b_p4_s1 = alloc_untracked_shared(dev, p4_s1.size(), bufs);
        id<MTLBuffer> b_p4_w2 = alloc_untracked_shared(dev, p4_w2.size(), bufs);
        id<MTLBuffer> b_p4_s2 = alloc_untracked_shared(dev, p4_s2.size(), bufs);
        id<MTLBuffer> b_p4_y1 = alloc_untracked_shared(dev, kP4N1 * 2u, bufs);
        id<MTLBuffer> b_p4_y2 = alloc_untracked_shared(dev, kP4N2 * 2u, bufs);
        id<MTLBuffer> b_p4_args = alloc_untracked_shared(dev, sizeof(P4DenseGemvArgs), bufs);
        std::memcpy(b_p4_x.contents, p4_x_bf.data(), p4_x_bf.size() * 2u);
        std::memcpy(b_p4_w1.contents, p4_w1.data(), p4_w1.size());
        std::memcpy(b_p4_s1.contents, p4_s1.data(), p4_s1.size());
        std::memcpy(b_p4_w2.contents, p4_w2.data(), p4_w2.size());
        std::memcpy(b_p4_s2.contents, p4_s2.data(), p4_s2.size());
        P4DenseGemvArgs p4_args{};
        p4_args.x_ptr = b_p4_x.gpuAddress;
        p4_args.w_ptr = b_p4_w1.gpuAddress;
        p4_args.s2d_ptr = b_p4_s1.gpuAddress;
        p4_args.w2_ptr = b_p4_w2.gpuAddress;
        p4_args.s2d_2_ptr = b_p4_s2.gpuAddress;
        p4_args.y_ptr = b_p4_y1.gpuAddress;
        p4_args.y2_ptr = b_p4_y2.gpuAddress;
        p4_args.B = 1u;
        p4_args.N = kP4N1 + kP4N2;
        p4_args.N1 = kP4N1;
        p4_args.K = kDim;
        p4_args.K_u4 = kDim / 16u;
        p4_args.K32 = kDim / 32u;
        p4_args.layer_idx = 2u;
        std::memcpy(b_p4_args.contents, &p4_args, sizeof(p4_args));

        // --- E. Pillar 5 W0-P1v2 Streaming Sparse Indexer (Decode B=1, P=1024, L2 ratio=2) ---
        constexpr int32_t kP5P = 1024;
        std::vector<uint16_t> p5_q(32u * 128u);
        std::vector<float> p5_w(32u);
        std::vector<uint8_t> p5_keys(size_t(kP5P) * kIdxRowBytes);
        for (auto& v : p5_q) v = f32_to_bf16(u_small(rng));
        for (auto& v : p5_w) v = 0.25f + std::fabs(u_small(rng));
        for (int32_t p = 0; p < kP5P; ++p) {
            uint8_t* row = p5_keys.data() + size_t(p) * kIdxRowBytes;
            for (uint32_t b = 0; b < 64u; ++b) row[b] = static_cast<uint8_t>(u_byte(rng));
            for (uint32_t g = 0; g < 4u; ++g) row[64u + g] = static_cast<uint8_t>(124u + ((p + int(g)) & 3));
        }
        // CPU exact oracle for P5 top-512 chronological indices matching DeepSeek-V4.1 reference
        // formula: sum_{h=0..31} bf16(relu(bf16(dot(q[h], k))) * w[h]) -> bf16_ordered_exact.
        // Also use distinct per-key scales so top-512 separation isn't drowned by identical-score ties.
        std::vector<std::pair<uint16_t, int32_t>> p5_scored(kP5P);
        for (int32_t p = 0; p < kP5P; ++p) {
            const uint8_t* row = p5_keys.data() + size_t(p) * kIdxRowBytes;
            float kd[128];
            for (uint32_t g = 0; g < 4u; ++g) {
                const float sc = e8m0_to_f32(row[64u + g]);
                for (uint32_t j = 0; j < 32u; ++j) {
                    const uint32_t d = g * 32u + j;
                    const uint8_t byte = row[d >> 1];
                    const uint8_t nib = (d & 1u) ? (byte >> 4) : (byte & 0xFu);
                    kd[d] = bf16_to_f32(f32_to_bf16(fp4_e2m1_to_f32(nib) * sc));
                }
            }
            float total = 0.0f;
            for (uint32_t h = 0; h < 32u; ++h) {
                double dot = 0.0;
                for (uint32_t d = 0; d < 128u; ++d) {
                    dot += double(bf16_to_f32(p5_q[h * 128u + d])) * double(kd[d]);
                }
                const float dot_bf = bf16_to_f32(f32_to_bf16(static_cast<float>(dot)));
                const float r = (dot_bf < 0.0f) ? 0.0f : dot_bf;
                total += bf16_to_f32(f32_to_bf16(r * p5_w[h]));
            }
            p5_scored[p] = {bf16_ordered_exact_cpu(f32_to_bf16(total)), p};
        }
        std::sort(p5_scored.begin(), p5_scored.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        std::vector<int32_t> ref_p5_idx(kIdxTopK);
        for (uint32_t i = 0; i < kIdxTopK; ++i) ref_p5_idx[i] = p5_scored[i].second;
        std::sort(ref_p5_idx.begin(), ref_p5_idx.end());

        const uint32_t p5_sk = omlx::v41::p5::select_decode_sk(1u);
        const uint32_t p5_mtgs = omlx::v41::p5::select_decode_merge_tgs(1u);
        id<MTLBuffer> b_p5_q = alloc_untracked_shared(dev, p5_q.size() * 2u, bufs);
        id<MTLBuffer> b_p5_keys = alloc_untracked_shared(dev, p5_keys.size(), bufs);
        id<MTLBuffer> b_p5_w = alloc_untracked_shared(dev, p5_w.size() * 4u, bufs);
        id<MTLBuffer> b_p5_vis = alloc_untracked_shared(dev, 4u, bufs);
        id<MTLBuffer> b_p5_scores = alloc_untracked_shared(dev, size_t(kP5P) * 2u, bufs);
        id<MTLBuffer> b_p5_shist = alloc_untracked_shared(dev, size_t(p5_sk) * 256u * 4u, bufs);
        id<MTLBuffer> b_p5_lhist = alloc_untracked_shared(dev, size_t(p5_mtgs) * 256u * 4u, bufs);
        id<MTLBuffer> b_p5_meta = alloc_untracked_shared(dev, 16u, bufs);
        id<MTLBuffer> b_p5_out = alloc_untracked_shared(dev, kIdxTopK * 4u, bufs);
        id<MTLBuffer> b_p5_par = alloc_untracked_shared(dev, 256u, bufs);
        std::memcpy(b_p5_q.contents, p5_q.data(), p5_q.size() * 2u);
        std::memcpy(b_p5_keys.contents, p5_keys.data(), p5_keys.size());
        std::memcpy(b_p5_w.contents, p5_w.data(), p5_w.size() * 4u);
        *reinterpret_cast<int32_t*>(b_p5_vis.contents) = kP5P;
        omlx::v41::p5::P5DecodeArgs p5_args{};
        p5_args.q_gpu_addr = b_p5_q.gpuAddress;
        p5_args.keys_gpu_addr = b_p5_keys.gpuAddress;
        p5_args.w_gpu_addr = b_p5_w.gpuAddress;
        p5_args.vis_per_req_addr = b_p5_vis.gpuAddress;
        p5_args.scores_u16_addr = b_p5_scores.gpuAddress;
        p5_args.split_hist_addr = b_p5_shist.gpuAddress;
        p5_args.lo_hists_addr = b_p5_lhist.gpuAddress;
        p5_args.meta_addr = b_p5_meta.gpuAddress;
        p5_args.out_idx_addr = b_p5_out.gpuAddress;
        p5_args.param_buf_gpu_addr = b_p5_par.gpuAddress;
        p5_args.param_buf_cpu_ptr = b_p5_par.contents;
        p5_args.layer_idx = 2u;
        p5_args.B = 1;
        p5_args.P_stride = kP5P;
        p5_args.ratio = 2;
        p5_args.kv_src_idx = 0u;
        p5_args.shared_kv = false;
        p5_args.paged = false;

        // --- F. Pillar 2 Decode Attention BK64 on P1's shared q4/compiler (B=1, L0 ratio=0, pos=31, do_epilogue=0) ---
        const int32_t p2_slot = impl_->p2_pool.allocate_slot();
        if (p2_slot < 0) {
            res.error = "P2 StatePoolManager::allocate_slot failed";
            return res;
        }
        const uint16_t slot_u16 = static_cast<uint16_t>(p2_slot);
        constexpr int32_t kP2Pos = 31;
        impl_->p2_pool.slot_pos_data()[slot_u16] = kP2Pos;
        std::vector<uint16_t> p2_q_bf(kNumHeads * kHeadDim);
        std::vector<float> p2_sink(kNumHeads);
        std::vector<float> p2_rcos(32u, 1.0f), p2_rsin(32u, 0.0f);
        for (auto& v : p2_q_bf) v = f32_to_bf16(u_small(rng));
        for (auto& v : p2_sink) v = u_small(rng) * 0.5f;
        // Fill 32 realistic RMSNorm'd window rows in StatePool win_ring[layer=0][slot][0..31]
        // (valid finite FP8 E4M3 codes matching test_v3_p2_statepool_decode_attn.py)
        static constexpr uint8_t kValidFp8[16] = {
            0x28u, 0x30u, 0x34u, 0x38u, 0x3Cu, 0x40u, 0x42u, 0x44u,
            0xA8u, 0xB0u, 0xB4u, 0xB8u, 0xBCu, 0xC0u, 0xC2u, 0xC4u,
        };
        std::vector<std::array<float, kHeadDim>> p2_win_f32(32u);
        uint8_t* wr_base = impl_->p2_pool.win_ring_data() + omlx::v41::win_ring_byte_offset(0u, slot_u16, 0u, impl_->p2_pool.max_slots());
        for (uint32_t j = 0; j < 32u; ++j) {
            uint8_t* row = wr_base + size_t(j) * kWinRowBytes;
            for (uint32_t g = 0; g < 16u; ++g) {
                const uint8_t sc = static_cast<uint8_t>(120u + ((j + g) & 3u));
                row[512u + g] = sc;
                const float sc_f = e8m0_to_f32(sc);
                for (uint32_t c = 0; c < 32u; ++c) {
                    const uint8_t code = kValidFp8[u_byte(rng) & 15u];
                    row[g * 32u + c] = code;
                    p2_win_f32[j][g * 32u + c] = bf16_to_f32(f32_to_bf16(fp8_e4m3_to_f32(code) * sc_f));
                }
            }
        }
        // CPU FP64 exact oracle for P2 DecodeAttn (L0 SWA-128, 32 window rows, exact FP32 attn_sink)
        std::vector<double> ref_p2_out(kNumHeads * kHeadDim, 0.0);
        const double inv_sqrt_d = 1.0 / std::sqrt(double(kHeadDim));
        for (uint32_t h = 0; h < kNumHeads; ++h) {
            double mx = double(p2_sink[h]);
            std::array<double, 32> sc_v{};
            for (uint32_t j = 0; j < 32u; ++j) {
                double dot = 0.0;
                for (uint32_t d = 0; d < kHeadDim; ++d) {
                    dot += double(bf16_to_f32(p2_q_bf[h * kHeadDim + d])) * double(p2_win_f32[j][d]);
                }
                sc_v[j] = dot * inv_sqrt_d;
                mx = std::max(mx, sc_v[j]);
            }
            double den = std::exp(double(p2_sink[h]) - mx);
            std::array<double, 32> probs{};
            for (uint32_t j = 0; j < 32u; ++j) {
                probs[j] = std::exp(sc_v[j] - mx);
                den += probs[j];
            }
            for (uint32_t d = 0; d < kHeadDim; ++d) {
                double acc = 0.0;
                for (uint32_t j = 0; j < 32u; ++j) {
                    const double p_bf = bf16_to_f32(f32_to_bf16(static_cast<float>(probs[j])));
                    acc += p_bf * double(p2_win_f32[j][d]);
                }
                ref_p2_out[h * kHeadDim + d] = bf16_to_f32(f32_to_bf16(static_cast<float>(acc / den)));
            }
        }
        id<MTLBuffer> b_p2_q = alloc_untracked_shared(dev, p2_q_bf.size() * 2u, bufs);
        id<MTLBuffer> b_p2_sink = alloc_untracked_shared(dev, p2_sink.size() * 4u, bufs);
        id<MTLBuffer> b_p2_cos = alloc_untracked_shared(dev, 32u * 4u, bufs);
        id<MTLBuffer> b_p2_sin = alloc_untracked_shared(dev, 32u * 4u, bufs);
        id<MTLBuffer> b_p2_slots = alloc_untracked_shared(dev, 2u, bufs);
        id<MTLBuffer> b_p2_out = alloc_untracked_shared(dev, kNumHeads * kHeadDim * 2u, bufs);
        id<MTLBuffer> b_p2_args = alloc_untracked_shared(dev, sizeof(V41DecodeAttnArgs), bufs);
        std::memcpy(b_p2_q.contents, p2_q_bf.data(), p2_q_bf.size() * 2u);
        std::memcpy(b_p2_sink.contents, p2_sink.data(), p2_sink.size() * 4u);
        std::memcpy(b_p2_cos.contents, p2_rcos.data(), 32u * 4u);
        std::memcpy(b_p2_sin.contents, p2_rsin.data(), 32u * 4u);
        *reinterpret_cast<uint16_t*>(b_p2_slots.contents) = slot_u16;
        const auto& sp_abi = impl_->p2_pool.abi();
        V41DecodeAttnArgs p2_args{};
        p2_args.Q = b_p2_q.gpuAddress;
        p2_args.win_ring = sp_abi.win_ring_ptr;
        for (int i = 0; i < 16; ++i) p2_args.kv_slabs[i] = sp_abi.kv_page_slab_ptrs[i];
        p2_args.page_table = sp_abi.page_table_ptr;
        p2_args.topk_idx = impl_->p2_pool.topk_idx_buffer().gpuAddress;
        p2_args.slot_pos = sp_abi.slot_pos_ptr;
        p2_args.active_slots = b_p2_slots.gpuAddress;
        p2_args.attn_sink = b_p2_sink.gpuAddress;
        p2_args.rope_cos = b_p2_cos.gpuAddress;
        p2_args.rope_sin = b_p2_sin.gpuAddress;
        p2_args.part_o = sp_abi.splitk_part_o_ptr;
        p2_args.part_m = sp_abi.splitk_part_m_ptr;
        p2_args.part_l = sp_abi.splitk_part_l_ptr;
        p2_args.out_bf = b_p2_out.gpuAddress;
        p2_args.B = 1u;
        p2_args.layer_idx = 0u;
        p2_args.kv_src_idx = 0xFFu;
        p2_args.ratio = 0u;
        p2_args.SK = omlx::v41::select_decode_attn_regime(1u, 0u, kP2Pos, true).sk;
        p2_args.do_epilogue = 0u;
        p2_args.kv_slab_shift = sp_abi.kv_slab_shift;
        p2_args.kv_slab_mask = sp_abi.kv_slab_mask;
        p2_args.n_kv_pages_cap = sp_abi.n_kv_pages_cap;
        std::memcpy(b_p2_args.contents, &p2_args, sizeof(p2_args));

        // --- G. Pillar 6 W0-P2v3 Flash-CSA2 + 0-ULP Fused Epilogue (L=8, H=64, D=512, ratio=0 SWA-128, FUSE_EPI=1) ---
        constexpr int32_t kP6L = 8;
        std::vector<uint16_t> p6_q(size_t(kP6L) * kNumHeads * kHeadDim);
        std::vector<uint8_t> p6_win(size_t(kP6L) * kWinRowBytes);
        std::vector<std::array<float, kHeadDim>> p6_win_f32(kP6L);
        std::vector<float> p6_sinks(kNumHeads);
        std::vector<float> p6_cos(size_t(kP6L) * 32u), p6_sin(size_t(kP6L) * 32u);
        for (auto& v : p6_q) v = f32_to_bf16(u_small(rng));
        for (auto& v : p6_sinks) v = u_small(rng) * 0.2f;
        omlx::v41::p4::build_layer_rope_tables(0u, uint32_t(kP6L), p6_cos.data(), p6_sin.data());
        for (int32_t t = 0; t < kP6L; ++t) {
            uint8_t* row = p6_win.data() + size_t(t) * kWinRowBytes;
            for (uint32_t g = 0; g < 16u; ++g) {
                const uint8_t sc = static_cast<uint8_t>(123u + ((t + int(g)) & 3));
                row[512u + g] = sc;
                const float sc_f = e8m0_to_f32(sc);
                for (uint32_t c = 0; c < 32u; ++c) {
                    uint8_t code = static_cast<uint8_t>(u_byte(rng));
                    if ((code & 0x7Fu) == 0x7Fu) code = 0x38u;
                    row[g * 32u + c] = code;
                    p6_win_f32[t][g * 32u + c] = fp8_e4m3_to_f32(code) * sc_f;
                }
            }
        }
        // CPU FP64 exact oracle for P6 Flash-CSA2 + inverse-RoPE (448..511) + o_groups=8 + MXFP8 act_quant
        std::vector<double> ref_p6_epi(size_t(kP6L) * kNumHeads * kHeadDim, 0.0);
        for (int32_t qi = 0; qi < kP6L; ++qi) {
            for (uint32_t h = 0; h < kNumHeads; ++h) {
                double mx = double(p6_sinks[h]);
                std::array<double, kP6L> sc_v{};
                for (int32_t kj = 0; kj <= qi; ++kj) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < kHeadDim; ++d) {
                        dot += double(bf16_to_f32(p6_q[(size_t(qi) * kNumHeads + h) * kHeadDim + d]))
                             * double(p6_win_f32[kj][d]);
                    }
                    sc_v[kj] = dot * inv_sqrt_d;
                    mx = std::max(mx, sc_v[kj]);
                }
                double den = std::exp(double(p6_sinks[h]) - mx);
                std::array<double, kP6L> probs{};
                for (int32_t kj = 0; kj <= qi; ++kj) {
                    probs[kj] = std::exp(sc_v[kj] - mx);
                    den += probs[kj];
                }
                float o_h[kHeadDim];
                for (uint32_t d = 0; d < kHeadDim; ++d) {
                    double acc = 0.0;
                    for (int32_t kj = 0; kj <= qi; ++kj) {
                        acc += double(bf16_to_f32(f32_to_bf16(static_cast<float>(probs[kj])))) * double(p6_win_f32[kj][d]);
                    }
                    o_h[d] = bf16_to_f32(f32_to_bf16(static_cast<float>(acc / den)));
                }
                // Inverse RoPE on tail 448..511
                for (uint32_t p = 0; p < 32u; ++p) {
                    const float c_v = p6_cos[size_t(qi) * 32u + p];
                    const float s_v = -p6_sin[size_t(qi) * 32u + p]; // conjugate!
                    const float a = o_h[448u + 2u * p];
                    const float b = o_h[448u + 2u * p + 1u];
                    o_h[448u + 2u * p] = bf16_to_f32(f32_to_bf16(a * c_v - b * s_v));
                    o_h[448u + 2u * p + 1u] = bf16_to_f32(f32_to_bf16(a * s_v + b * c_v));
                }
                // Group-32 MXFP8 act_quant into [1, L, 8, 4096] (same flat order as [1, L, 64, 512])
                for (uint32_t g = 0; g < 16u; ++g) {
                    uint16_t q32[32];
                    quantize_group32_mxfp8_cpu(o_h + g * 32u, q32);
                    for (uint32_t j = 0; j < 32u; ++j) {
                        ref_p6_epi[(size_t(qi) * kNumHeads + h) * kHeadDim + g * 32u + j] = bf16_to_f32(q32[j]);
                    }
                }
            }
        }
        id<MTLBuffer> b_p6_q = alloc_untracked_shared(dev, p6_q.size() * 2u, bufs);
        id<MTLBuffer> b_p6_win = alloc_untracked_shared(dev, p6_win.size(), bufs);
        id<MTLBuffer> b_p6_pool = alloc_untracked_shared(dev, kCompRowBytes, bufs);
        id<MTLBuffer> b_p6_topk = alloc_untracked_shared(dev, 64u, bufs);
        id<MTLBuffer> b_p6_sinks = alloc_untracked_shared(dev, p6_sinks.size() * 4u, bufs);
        id<MTLBuffer> b_p6_cos = alloc_untracked_shared(dev, p6_cos.size() * 4u, bufs);
        id<MTLBuffer> b_p6_sin = alloc_untracked_shared(dev, p6_sin.size() * 4u, bufs);
        id<MTLBuffer> b_p6_ovr = alloc_untracked_shared(dev, size_t(kP6L) * 4u, bufs);
        id<MTLBuffer> b_p6_out = alloc_untracked_shared(dev, size_t(kP6L) * kNumHeads * kHeadDim * 2u, bufs);
        id<MTLBuffer> b_p6_out_unfused = alloc_untracked_shared(dev, size_t(kP6L) * kNumHeads * kHeadDim * 2u, bufs);
        id<MTLBuffer> b_p6_sloc = alloc_untracked_shared(dev, size_t(kP6L) * kHeadDim * 2u, bufs);
        id<MTLBuffer> b_p6_spol = alloc_untracked_shared(dev, kHeadDim * 2u, bufs);
        id<MTLBuffer> b_p6_par = alloc_untracked_shared(dev, sizeof(P6Csa2Params), bufs);
        id<MTLBuffer> b_p6_par_unfused = alloc_untracked_shared(dev, sizeof(P6Csa2Params), bufs);
        id<MTLBuffer> b_p6_upar = alloc_untracked_shared(dev, sizeof(P6UnpackParams), bufs);
        std::memcpy(b_p6_q.contents, p6_q.data(), p6_q.size() * 2u);
        std::memcpy(b_p6_win.contents, p6_win.data(), p6_win.size());
        std::memcpy(b_p6_sinks.contents, p6_sinks.data(), p6_sinks.size() * 4u);
        std::memcpy(b_p6_cos.contents, p6_cos.data(), p6_cos.size() * 4u);
        std::memcpy(b_p6_sin.contents, p6_sin.data(), p6_sin.size() * 4u);
        P6Csa2Params p6_par{};
        p6_par.offset = 0;
        p6_par.window = int32_t(kWinSize);
        p6_par.ratio = 0;
        p6_par.num_pooled = 0;
        p6_par.num_window = kP6L;
        p6_par.seq_len = kP6L;
        p6_par.topk_k = 0;
        p6_par.num_heads = int32_t(kNumHeads);
        p6_par.rope_pos_offset = 0;
        p6_par.flags = kP6FlagFuseEpilogue | kP6FlagRope10k;
        p6_par.scale = static_cast<float>(inv_sqrt_d);
        p6_par.layer_idx = 0u;
        p6_par.rope_theta_kind = kP6RopeTheta10k;
        std::memcpy(b_p6_par.contents, &p6_par, sizeof(p6_par));
        P6Csa2Params p6_par_unfused = p6_par;
        p6_par_unfused.flags = kP6FlagRope10k;
        std::memcpy(b_p6_par_unfused.contents, &p6_par_unfused, sizeof(p6_par_unfused));
        P6UnpackParams p6_upar{uint32_t(kP6L), 0u, 0u, 0u};
        std::memcpy(b_p6_upar.contents, &p6_upar, sizeof(p6_upar));
        omlx::v41::csa2::Csa2GpuAddresses p6_addrs{};
        p6_addrs.q_bf16 = b_p6_q.gpuAddress;
        p6_addrs.window_packed = b_p6_win.gpuAddress;
        p6_addrs.pooled_packed = b_p6_pool.gpuAddress;
        p6_addrs.topk_u32 = b_p6_topk.gpuAddress;
        p6_addrs.attn_sinks_fp32 = b_p6_sinks.gpuAddress;
        p6_addrs.rope_cos_fp32 = b_p6_cos.gpuAddress;
        p6_addrs.rope_sin_fp32 = b_p6_sin.gpuAddress;
        p6_addrs.rope_pos_override = b_p6_ovr.gpuAddress;
        p6_addrs.out_bf16 = b_p6_out.gpuAddress;
        p6_addrs.scratch_local_bf = b_p6_sloc.gpuAddress;
        p6_addrs.scratch_pooled_bf = b_p6_spol.gpuAddress;
        p6_addrs.params_gpu = b_p6_par.gpuAddress;
        p6_addrs.unpack_params_gpu = b_p6_upar.gpuAddress;
        omlx::v41::csa2::Csa2GpuAddresses p6_addrs_unfused = p6_addrs;
        p6_addrs_unfused.out_bf16 = b_p6_out_unfused.gpuAddress;
        p6_addrs_unfused.params_gpu = b_p6_par_unfused.gpuAddress;

        // --- H. Pillar 8 Exact FP32 Gate + <15us Counting Sort (M=4, E=384, TopK=6) ---
        constexpr uint32_t kGateM = 4u;
        std::vector<uint16_t> g_x(size_t(kGateM) * kDim);
        std::vector<float> g_w(size_t(kNumExperts) * kDim), g_b(kNumExperts);
        for (auto& v : g_x) v = f32_to_bf16(u_small(rng));
        for (auto& v : g_w) v = u_small(rng) * 0.1f;
        for (auto& v : g_b) v = u_small(rng) * 0.05f;
        std::vector<int32_t> ref_g_idx(kGateM * kTopK);
        std::vector<float> ref_g_wt(kGateM * kTopK);
        for (uint32_t m = 0; m < kGateM; ++m) {
            std::vector<std::pair<double, int32_t>> cand(kNumExperts);
            std::vector<double> scores(kNumExperts);
            for (uint32_t e = 0; e < kNumExperts; ++e) {
                double dot = 0.0;
                for (uint32_t d = 0; d < kDim; ++d) dot += double(bf16_to_f32(g_x[m * kDim + d])) * double(g_w[e * kDim + d]);
                const double z = dot / 1.0;
                const double sp = (z > 20.0) ? z : std::log1p(std::exp(z));
                scores[e] = std::sqrt(sp);
                cand[e] = {scores[e] + double(g_b[e]), int32_t(e)};
            }
            std::partial_sort(cand.begin(), cand.begin() + kTopK, cand.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            double wsum = 0.0;
            for (uint32_t k = 0; k < kTopK; ++k) {
                ref_g_idx[m * kTopK + k] = cand[k].second;
                wsum += scores[cand[k].second];
            }
            for (uint32_t k = 0; k < kTopK; ++k) {
                ref_g_wt[m * kTopK + k] = static_cast<float>((scores[cand[k].second] / (wsum + 1e-20)) * 2.5);
            }
        }
        std::vector<uint32_t> ref_csort_counts(kNumExperts, 0u);
        for (int32_t e : ref_g_idx) ref_csort_counts[e]++;
        std::vector<uint32_t> ref_csort_offs(kNumExperts + 1u, 0u);
        for (uint32_t e = 0; e < kNumExperts; ++e) ref_csort_offs[e + 1u] = ref_csort_offs[e] + ref_csort_counts[e];

        id<MTLBuffer> b_gx = alloc_untracked_shared(dev, g_x.size() * 2u, bufs);
        id<MTLBuffer> b_gw = alloc_untracked_shared(dev, g_w.size() * 4u, bufs);
        id<MTLBuffer> b_gb = alloc_untracked_shared(dev, g_b.size() * 4u, bufs);
        id<MTLBuffer> b_glog = alloc_untracked_shared(dev, size_t(kGateM) * kNumExperts * 4u, bufs);
        id<MTLBuffer> b_gidx = alloc_untracked_shared(dev, kGateM * kTopK * 4u, bufs);
        id<MTLBuffer> b_gwt = alloc_untracked_shared(dev, kGateM * kTopK * 4u, bufs);
        id<MTLBuffer> b_gpar = alloc_untracked_shared(dev, sizeof(P8GateParams), bufs);
        std::memcpy(b_gx.contents, g_x.data(), g_x.size() * 2u);
        std::memcpy(b_gw.contents, g_w.data(), g_w.size() * 4u);
        std::memcpy(b_gb.contents, g_b.data(), g_b.size() * 4u);
        P8GateParams g_par{kGateM, kDim, kNumExperts, kTopK, kGateScoreSqrtSoftplus, 1u, 0u, 0u, 1.0f, 2.5f, 1e-20f, 0.0f};
        std::memcpy(b_gpar.contents, &g_par, sizeof(g_par));

        id<MTLBuffer> b_cs_cnt = alloc_untracked_shared(dev, 32u * kNumExperts * 4u, bufs);
        id<MTLBuffer> b_cs_off = alloc_untracked_shared(dev, (kNumExperts + 1u) * 4u, bufs);
        id<MTLBuffer> b_cs_cur = alloc_untracked_shared(dev, kNumExperts * 4u, bufs);
        id<MTLBuffer> b_cs_ord = alloc_untracked_shared(dev, kGateM * kTopK * 4u, bufs);
        id<MTLBuffer> b_cs_inv = alloc_untracked_shared(dev, kGateM * kTopK * 4u, bufs);
        id<MTLBuffer> b_cs_se = alloc_untracked_shared(dev, kGateM * kTopK * 4u, bufs);
        id<MTLBuffer> b_cs_st = alloc_untracked_shared(dev, kGateM * kTopK * 4u, bufs);
        id<MTLBuffer> b_cs_sw = alloc_untracked_shared(dev, kGateM * kTopK * 4u, bufs);
        id<MTLBuffer> b_cs_td = alloc_untracked_shared(dev, 1024u * sizeof(TileDesc), bufs);
        id<MTLBuffer> b_cs_tc = alloc_untracked_shared(dev, 16u, bufs);
        id<MTLBuffer> b_cs_par = alloc_untracked_shared(dev, sizeof(P8CountingSortParams), bufs);
        P8CountingSortParams cs_par{kGateM * kTopK, kNumExperts, kTopK, 1024u};
        std::memcpy(b_cs_par.contents, &cs_par, sizeof(cs_par));

        // --- I. Pillar 3 C4 MoE B=1 (E=8, 6 active routed experts, W13 + SwiGLU + W2) ---
        constexpr uint32_t kP3E = 8u;
        std::vector<uint8_t> p3_w1_fp4(size_t(kP3E) * kMoeInter * (kDim / 2u));
        std::vector<uint8_t> p3_s1_u8(size_t(kP3E) * kMoeInter * (kDim / 32u));
        std::vector<uint8_t> p3_w3_fp4(size_t(kP3E) * kMoeInter * (kDim / 2u));
        std::vector<uint8_t> p3_s3_u8(size_t(kP3E) * kMoeInter * (kDim / 32u));
        std::vector<uint8_t> p3_w2_fp4(size_t(kP3E) * kDim * (kMoeInter / 2u));
        std::vector<uint8_t> p3_s2_u8(size_t(kP3E) * kDim * (kMoeInter / 32u));
        for (auto& b : p3_w1_fp4) b = static_cast<uint8_t>(u_byte(rng));
        for (auto& b : p3_w3_fp4) b = static_cast<uint8_t>(u_byte(rng));
        for (auto& b : p3_w2_fp4) b = static_cast<uint8_t>(u_byte(rng));
        for (auto& b : p3_s1_u8) b = static_cast<uint8_t>(118u + (u_byte(rng) % 5u));
        for (auto& b : p3_s3_u8) b = static_cast<uint8_t>(118u + (u_byte(rng) % 5u));
        for (auto& b : p3_s2_u8) b = static_cast<uint8_t>(118u + (u_byte(rng) % 5u));

        const size_t w13_tile_bytes = size_t(kP3E) * kC4W13Nt * kC4W13Kt * kC4TileBytes;
        const size_t w2_tile_bytes = size_t(kP3E) * kC4W2_64Nt * kC4W2_64Kt * kC4TileBytes;
        id<MTLBuffer> b_p3_w13 = alloc_untracked_shared(dev, w13_tile_bytes, bufs);
        id<MTLBuffer> b_p3_w2 = alloc_untracked_shared(dev, w2_tile_bytes, bufs);
        omlx::v41::moe::pack_w13_c4(
            kP3E, p3_w1_fp4.data(), p3_s1_u8.data(), p3_w3_fp4.data(), p3_s3_u8.data(),
            reinterpret_cast<uint32_t*>(b_p3_w13.contents), kC4ExpBaseDefault);
        omlx::v41::moe::pack_w2_c4(
            kP3E, p3_w2_fp4.data(), p3_s2_u8.data(),
            reinterpret_cast<uint32_t*>(b_p3_w2.contents), kC4ExpBaseDefault);

        std::vector<uint16_t> p3_x(kDim);
        for (auto& v : p3_x) v = f32_to_bf16(u_small(rng));
        const std::array<uint32_t, kTopK> p3_chosen = {0u, 2u, 3u, 5u, 6u, 7u};
        const std::array<float, kTopK> p3_rw = {0.42f, 0.35f, 0.30f, 0.25f, 0.20f, 0.15f};
        // CPU FP64 exact oracle for P3 C4 MoE B=1
        std::vector<double> ref_p3_out(kDim, 0.0);
        for (uint32_t s = 0; s < kTopK; ++s) {
            const uint32_t e = p3_chosen[s];
            std::vector<float> h_f32(kMoeInter);
            for (uint32_t r = 0; r < kMoeInter; ++r) {
                double g_acc = 0.0, u_acc = 0.0;
                for (uint32_t gr = 0; gr < kDim / 32u; ++gr) {
                    const double sc1 = e8m0_to_f32(p3_s1_u8[(size_t(e) * kMoeInter + r) * (kDim / 32u) + gr]);
                    const double sc3 = e8m0_to_f32(p3_s3_u8[(size_t(e) * kMoeInter + r) * (kDim / 32u) + gr]);
                    double dg = 0.0, du = 0.0;
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const uint32_t c = gr * 32u + j;
                        const double xv = bf16_to_f32(p3_x[c]);
                        const uint8_t b1 = p3_w1_fp4[(size_t(e) * kMoeInter + r) * (kDim / 2u) + (c >> 1)];
                        const uint8_t b3 = p3_w3_fp4[(size_t(e) * kMoeInter + r) * (kDim / 2u) + (c >> 1)];
                        dg += xv * double(fp4_e2m1_to_f32((c & 1u) ? (b1 >> 4) : (b1 & 0xFu)));
                        du += xv * double(fp4_e2m1_to_f32((c & 1u) ? (b3 >> 4) : (b3 & 0xFu)));
                    }
                    g_acc += dg * sc1;
                    u_acc += du * sc3;
                }
                const float g_bf = std::min(bf16_to_f32(f32_to_bf16(static_cast<float>(g_acc))), 10.0f);
                const float u_bf = std::clamp(bf16_to_f32(f32_to_bf16(static_cast<float>(u_acc))), -10.0f, 10.0f);
                const float sw = (g_bf / (1.0f + std::exp(-g_bf))) * u_bf * p3_rw[s];
                h_f32[r] = bf16_to_f32(f32_to_bf16(sw));
            }
            std::vector<uint16_t> hq_bf(kMoeInter);
            for (uint32_t gr = 0; gr < kMoeInter / 32u; ++gr) {
                quantize_group32_mxfp8_cpu(h_f32.data() + gr * 32u, hq_bf.data() + gr * 32u);
            }
            for (uint32_t r = 0; r < kDim; ++r) {
                double acc = 0.0;
                for (uint32_t gr = 0; gr < kMoeInter / 32u; ++gr) {
                    const double sc2 = e8m0_to_f32(p3_s2_u8[(size_t(e) * kDim + r) * (kMoeInter / 32u) + gr]);
                    double d2 = 0.0;
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const uint32_t c = gr * 32u + j;
                        const uint8_t b2 = p3_w2_fp4[(size_t(e) * kDim + r) * (kMoeInter / 2u) + (c >> 1)];
                        d2 += double(bf16_to_f32(hq_bf[c])) * double(fp4_e2m1_to_f32((c & 1u) ? (b2 >> 4) : (b2 & 0xFu)));
                    }
                    acc += d2 * sc2;
                }
                ref_p3_out[r] += double(bf16_to_f32(f32_to_bf16(static_cast<float>(acc))));
            }
        }
        for (uint32_t r = 0; r < kDim; ++r) ref_p3_out[r] = bf16_to_f32(f32_to_bf16(static_cast<float>(ref_p3_out[r])));

        id<MTLBuffer> b_p3_x = alloc_untracked_shared(dev, kDim * 2u, bufs);
        id<MTLBuffer> b_p3_ch = alloc_untracked_shared(dev, kTopK * 4u, bufs);
        id<MTLBuffer> b_p3_rw = alloc_untracked_shared(dev, kTopK * 4u, bufs);
        id<MTLBuffer> b_p3_hq = alloc_untracked_shared(dev, (kTopK + 64u) * kMoeInter * 2u, bufs);
        id<MTLBuffer> b_p3_out = alloc_untracked_shared(dev, kDim * 2u, bufs);
        id<MTLBuffer> b_p3_routed = alloc_untracked_shared(dev, kDim * 4u, bufs);
        id<MTLBuffer> b_p3_dargs = alloc_untracked_shared(dev, 256u, bufs);
        std::memcpy(b_p3_x.contents, p3_x.data(), kDim * 2u);
        std::memcpy(b_p3_ch.contents, p3_chosen.data(), kTopK * 4u);
        std::memcpy(b_p3_rw.contents, p3_rw.data(), kTopK * 4u);
        LayerWeightPtrs p3_lwp{};
        p3_lwp.w13_moe_tiles = b_p3_w13.gpuAddress;
        p3_lwp.w2_moe_tiles = b_p3_w2.gpuAddress;
        p3_lwp.c4_exp_base = kC4ExpBaseDefault;
        p3_lwp.moe_scale_mode = kMoeScaleC4Inline4Bit;
        omlx::v41::moe::MoeScratchAddrs p3_scr{};
        p3_scr.hq_gpu = b_p3_hq.gpuAddress;
        p3_scr.b1_out_routed_gpu = b_p3_routed.gpuAddress;
        p3_scr.dispatch_args_gpu = b_p3_dargs.gpuAddress;
        p3_scr.dispatch_args_cpu = b_p3_dargs.contents;

        // --- J. Pillar 7 SplitZip-12b LM Head (B=1, N=256, K=5120 -> FP32 logits) ---
        constexpr uint32_t kHeadN = 256u;
        std::vector<uint16_t> head_w_bf(size_t(kHeadN) * kDim);
        for (size_t i = 0; i < head_w_bf.size(); ++i) head_w_bf[i] = f32_to_bf16(u_small(rng));
        head_w_bf[19u * kDim + 42u] = f32_to_bf16(64.25f); // escape test!
        const auto head_packed = omlx::v41::codecs::pack_splitzip12_bf16(
            head_w_bf.data(), kHeadN, kDim, kSplitZip12ExpBase, true, 4u);
        omlx::v41::codecs::P7SplitZip12DeviceBuffers head_dev;
        if (!head_dev.upload(dev, head_packed)) {
            res.error = "P7 head upload failed";
            return res;
        }
        bufs.push_back(head_dev.sm_u8);
        bufs.push_back(head_dev.exp4_pk);
        bufs.push_back(head_dev.row_esc_off);
        bufs.push_back(head_dev.esc_pos);
        bufs.push_back(head_dev.esc_bf);
        bufs.push_back(head_dev.tile_esc_off);
        bufs.push_back(head_dev.tile_esc_val);

        std::vector<uint16_t> head_x_bf(kDim);
        for (auto& v : head_x_bf) v = f32_to_bf16(u_small(rng));
        std::vector<double> ref_head_logits(kHeadN, 0.0);
        for (uint32_t r = 0; r < kHeadN; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0; c < kDim; ++c) {
                acc += double(bf16_to_f32(head_x_bf[c])) * double(bf16_to_f32(head_w_bf[size_t(r) * kDim + c]));
            }
            ref_head_logits[r] = acc;
        }
        id<MTLBuffer> b_head_x = alloc_untracked_shared(dev, kDim * 2u, bufs);
        id<MTLBuffer> b_head_y = alloc_untracked_shared(dev, kHeadN * 4u, bufs);
        id<MTLBuffer> b_head_par = alloc_untracked_shared(dev, sizeof(omlx::v41::codecs::P7HeadParamsHost), bufs);
        std::memcpy(b_head_x.contents, head_x_bf.data(), kDim * 2u);
        omlx::v41::codecs::P7HeadParamsHost head_par{1u, 1u, kHeadN, kDim, kSplitZip12ExpBase, 0u, 0u, 0u};
        std::memcpy(b_head_par.contents, &head_par, sizeof(head_par));

        // Populate canonical ModelGlobalWeightPtrs for P7 MTL4 encoders
        ModelGlobalWeightPtrs glob{};
        emb_dev.populate_embed_ptrs(glob);
        head_dev.populate_head_ptrs(glob);
        eng_dev.populate_table_ptrs(glob, 0u);
        glob.engram_mode = kEngramEcf4BitPackRam;

        // Register all temporary verification buffers in ONE MTLResidencySet accounted in P1 ResidencyArena!
        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = bufs.size() + 4u;
        NSError* rs_err = nil;
        id<MTLResidencySet> tmp_rs = [dev newResidencySetWithDescriptor:rsd error:&rs_err];
        if (tmp_rs == nil) {
            impl_->p2_pool.free_slot(slot_u16);
            res.error = "Failed to allocate verification MTLResidencySet";
            return res;
        }
        uint64_t tmp_bytes = 0;
        for (id<MTLBuffer> b : bufs) {
            [tmp_rs addAllocation:b];
            tmp_bytes += b.length;
        }
        [tmp_rs commit];
        std::string reg_err;
        if (!impl_->runtime->arena().reserve_external_set_slot(tmp_rs, tmp_bytes, /*count_commit=*/true, reg_err)) {
            impl_->p2_pool.free_slot(slot_u16);
            res.error = "ResidencyArena reserve_external_set_slot failed: " + reg_err;
            return res;
        }

        // ====================================================================
        // ENCODE ALL 8 PILLARS INTO ONE SINGLE MTL4CommandBuffer + ONE ENCODER
        // ====================================================================
        const double t_wall0 = now_ms();
        [impl_->cmd_alloc reset];
        [impl_->cmd_buf beginCommandBufferWithAllocator:impl_->cmd_alloc];
        id<MTL4ComputeCommandEncoder> enc4 = [impl_->cmd_buf computeCommandEncoder];

        uint32_t n_dispatches = 0u;
        // 1. P7 Embed (SplitZip-12b)
        omlx::v41::codecs::encode_p7_embed_gather_mtl4(
            enc4, impl_->arg_table, impl_->p7_codecs, glob,
            b_emb_ids.gpuAddress, b_emb_out.gpuAddress, b_emb_par.gpuAddress, kEmbM);
        n_dispatches += 1u;

        // 2. P7 Engram Gather (ECF4_BitPack)
        omlx::v41::codecs::encode_p7_engram_gather_mtl4(
            enc4, impl_->arg_table, impl_->p7_codecs, glob, 0u,
            eng_dev.sm4_table.gpuAddress, eng_dev.huff_stream.gpuAddress,
            b_eng_ids.gpuAddress, b_eng_out.gpuAddress, b_eng_par.gpuAddress, kEngGatherRows);
        n_dispatches += 1u;

        // 3. P8 W0-P3v2 Pure-GPU mHC (K1 + device barrier + K2, in-place h_io_addr)
        if (!impl_->p8_mhc.encode_mhc_fused_mtl4(
                enc4, impl_->arg_table, mhc_regime, 1u,
                b_mhc_hold.gpuAddress, b_mhc_sub.gpuAddress, b_mhc_pin.gpuAddress,
                b_mhc_cin.gpuAddress, b_mhc_prin.gpuAddress, b_mhc_fn.gpuAddress,
                b_mhc_nw.gpuAddress, b_mhc_sw.gpuAddress, b_mhc_bw.gpuAddress,
                b_mhc_pbf.gpuAddress, b_mhc_part.gpuAddress,
                b_mhc_pout.gpuAddress, b_mhc_postout.gpuAddress, b_mhc_cout.gpuAddress,
                b_mhc_xout.gpuAddress, b_mhc_xqout.gpuAddress, b_mhc_par.gpuAddress, 0u)) {
            [enc4 endEncoding];
            [impl_->cmd_buf endCommandBuffer];
            if (!impl_->runtime->arena().release_external_set_slot(tmp_rs, tmp_bytes)) {
                res.error = "P8 encode_mhc_fused_mtl4 failed (and release_external_set_slot timed out)";
                return res;
            }
            impl_->p2_pool.free_slot(slot_u16);
            res.error = "P8 encode_mhc_fused_mtl4 failed";
            return res;
        }
        n_dispatches += 2u;

        // 4. P4 Native 2D MXFP8 Dense (wq_a+wkv)
        n_dispatches += impl_->p4_dense.encode_dense_op(
            enc4, impl_->arg_table, omlx::v41::p4::DenseOpKind::kWqAWkv,
            1u, kP4N1 + kP4N2, kDim, b_p4_args.gpuAddress, 0ULL);

        // 5. P5 W0-P1v2 Streaming Sparse Indexer (Decode B=1)
        impl_->p5_indexer.encode_decode(enc4, impl_->arg_table, p5_args);
        n_dispatches += 4u;

        // 6. P2 Decode Attention BK64 (shared P1 q4 + compiler + StatePool)
        std::string p2_err;
        if (!impl_->p2_attn.encode_decode_attention(
                enc4, impl_->arg_table, b_p2_args.gpuAddress, p2_args, kP2Pos, /*all_c_len_zero=*/true,
                omlx::v41::DecodeAttnRegime::kAuto, 0u, &p2_err)) {
            [enc4 endEncoding];
            [impl_->cmd_buf endCommandBuffer];
            if (!impl_->runtime->arena().release_external_set_slot(tmp_rs, tmp_bytes)) {
                res.error = "P2 encode_decode_attention failed (and release_external_set_slot timed out): " + p2_err;
                return res;
            }
            impl_->p2_pool.free_slot(slot_u16);
            res.error = "P2 encode_decode_attention failed: " + p2_err;
            return res;
        }
        n_dispatches += 2u;

        // 7. P6 W0-P2v3 Flash-CSA2 + 0-ULP Fused Epilogue (plus unfused pass in same CB for 0-ULP diff!)
        impl_->p6_csa2.encode_mtl4(enc4, impl_->arg_table, p6_par, p6_addrs, /*emit_unpack_barrier=*/true);
        emit_device_barrier(enc4);
        impl_->p6_csa2.encode_mtl4(enc4, impl_->arg_table, p6_par_unfused, p6_addrs_unfused, /*emit_unpack_barrier=*/true);
        n_dispatches += 4u;

        // 8. P8 FP32 Gate -> device barrier -> <15us CountingSort
        if (!impl_->p8_mhc.encode_gate_fp32_mtl4(
                enc4, impl_->arg_table, g_par,
                b_gx.gpuAddress, b_gw.gpuAddress, b_gb.gpuAddress, 0ULL, 0ULL,
                b_glog.gpuAddress, b_gidx.gpuAddress, b_gwt.gpuAddress, b_gpar.gpuAddress,
                /*gate_weight_is_bf16=*/false)) {
            [enc4 endEncoding];
            [impl_->cmd_buf endCommandBuffer];
            if (!impl_->runtime->arena().release_external_set_slot(tmp_rs, tmp_bytes)) {
                res.error = "P8 encode_gate_fp32_mtl4 failed (and release_external_set_slot timed out)";
                return res;
            }
            impl_->p2_pool.free_slot(slot_u16);
            res.error = "P8 encode_gate_fp32_mtl4 failed";
            return res;
        }
        emit_device_barrier(enc4);
        if (!impl_->p8_mhc.encode_counting_sort_mtl4(
                enc4, impl_->arg_table, cs_par,
                b_gidx.gpuAddress, b_gwt.gpuAddress,
                b_cs_cnt.gpuAddress, b_cs_off.gpuAddress, b_cs_cur.gpuAddress,
                b_cs_ord.gpuAddress, b_cs_inv.gpuAddress, b_cs_se.gpuAddress,
                b_cs_st.gpuAddress, b_cs_sw.gpuAddress, b_cs_td.gpuAddress,
                b_cs_tc.gpuAddress, b_cs_par.gpuAddress)) {
            [enc4 endEncoding];
            [impl_->cmd_buf endCommandBuffer];
            if (!impl_->runtime->arena().release_external_set_slot(tmp_rs, tmp_bytes)) {
                res.error = "P8 encode_counting_sort_mtl4 failed (and release_external_set_slot timed out)";
                return res;
            }
            impl_->p2_pool.free_slot(slot_u16);
            res.error = "P8 encode_counting_sort_mtl4 failed";
            return res;
        }
        n_dispatches += 4u;

        // 9. P3 C4 MoE B=1 (W13 + SwiGLU + W2)
        impl_->p3_moe.encode_b1(
            enc4, impl_->arg_table, p3_lwp, p3_scr,
            b_p3_x.gpuAddress, b_p3_ch.gpuAddress, b_p3_rw.gpuAddress, b_p3_out.gpuAddress,
            /*run_shared_concurrent=*/false, 10.0f);
        n_dispatches += 2u;

        // 10. P7 SplitZip-12b LM Head (B=1 -> FP32 logits)
        if (!omlx::v41::codecs::encode_p7_lm_head_mtl4(
                enc4, impl_->arg_table, impl_->p7_codecs, glob,
                b_head_x.gpuAddress, b_head_y.gpuAddress, b_head_par.gpuAddress,
                1u, 1u, kHeadN)) {
            [enc4 endEncoding];
            [impl_->cmd_buf endCommandBuffer];
            if (!impl_->runtime->arena().release_external_set_slot(tmp_rs, tmp_bytes)) {
                res.error = "P7 encode_p7_lm_head_mtl4 failed (and release_external_set_slot timed out)";
                return res;
            }
            impl_->p2_pool.free_slot(slot_u16);
            res.error = "P7 encode_p7_lm_head_mtl4 failed";
            return res;
        }
        n_dispatches += 1u;

        [enc4 endEncoding];
        [impl_->cmd_buf endCommandBuffer];

        // Commit ONE SINGLE MTL4CommandBuffer onto P1's shared q4 and await completion via MTLSharedEvent!
        id<MTL4CommandBuffer> cbs[1] = {impl_->cmd_buf};
        const uint64_t ev_val = impl_->runtime->next_event_value();
        id<MTLSharedEvent> ev = impl_->runtime->shared_event();
        const double t_gpu0 = now_ms();
        MTL4CommitOptions* commit_opts = [[MTL4CommitOptions alloc] init];
        [q4 commit:cbs count:1 options:commit_opts];
        [q4 signalEvent:ev value:ev_val];
        impl_->runtime->record_queue4_signal(ev_val);
        const bool signaled = [ev waitUntilSignaledValue:ev_val timeoutMS:10000];
        const double t_end = now_ms();

        res.arena_active_sets = impl_->runtime->arena().stats().active_sets_on_queue;
        res.single_cb_gpu_ms = t_end - t_gpu0;
        res.single_cb_wall_ms = t_end - t_wall0;
        res.num_pillars_dispatched_single_cb = 8u;
        res.total_dispatches_in_single_cb = n_dispatches;

        if (!signaled) {
            // Do NOT release tmp_rs or free slot_u16 while the timed-out CB may still be in flight on q4!
            res.error = "Single MTL4CommandBuffer timed out on q4";
            return res;
        }

        // ====================================================================
        // VERIFY REAL NUMERICAL PARITY ON EVERY SINGLE PILLAR (ZERO SMOKE TESTS!)
        // ====================================================================

        // 1. P7 Embed: 0 bit mismatches
        {
            const uint16_t* got = reinterpret_cast<const uint16_t*>(b_emb_out.contents);
            uint64_t mm = 0;
            for (uint32_t m = 0; m < kEmbM; ++m) {
                const uint16_t* ref_row = emb_w_bf16.data() + size_t(emb_ids[m]) * kDim;
                for (uint32_t d = 0; d < kDim; ++d) {
                    if (got[size_t(m) * kDim + d] != ref_row[d]) ++mm;
                }
            }
            res.p7_embed_bit_mismatches = mm;
        }

        // 2. P7 ECF4 Engram Gather: 0 bit mismatches
        {
            const uint16_t* got = reinterpret_cast<const uint16_t*>(b_eng_out.contents);
            uint64_t mm = 0;
            for (uint32_t r = 0; r < kEngGatherRows; ++r) {
                const uint32_t rid = eng_row_ids[r];
                const uint8_t* wrow = eng_w_fp8.data() + size_t(rid) * 256u;
                const uint8_t* srow = eng_s_u8.data() + size_t(rid) * 8u;
                for (uint32_t g = 0; g < 8u; ++g) {
                    for (uint32_t c = 0; c < 32u; ++c) {
                        const uint16_t exp_bf = omlx::v41::codecs::fp8_e4m3_scaled_to_bf16_bits(wrow[g * 32u + c], srow[g]);
                        if (got[size_t(r) * 256u + g * 32u + c] != exp_bf) ++mm;
                    }
                }
            }
            res.p7_engram_ecf4_bit_mismatches = mm;
        }

        // 3. P8 W0-P3v2 mHC: exact 0-ULP in-place h_io + -0.0f adversarial xq_out cleanliness + pre/post/comb
        {
            const uint16_t* got_h = reinterpret_cast<const uint16_t*>(b_mhc_hold.contents);
            const uint16_t* got_xq = reinterpret_cast<const uint16_t*>(b_mhc_xqout.contents);
            const float* got_pre = reinterpret_cast<const float*>(b_mhc_pout.contents);
            const float* got_post = reinterpret_cast<const float*>(b_mhc_postout.contents);
            const float* got_comb = reinterpret_cast<const float*>(b_mhc_cout.contents);
            bool neg0_clean = true;
            for (uint32_t d = 0u; d < 32u; ++d) {
                if (got_xq[d] != 0x0000u) {
                    neg0_clean = false;
                    break;
                }
            }
            res.p8_mhc_neg0_preserved = neg0_clean;
            uint32_t max_h_ulp = 0u;
            for (size_t i = 0; i < ref_h_new_bf.size(); ++i) {
                max_h_ulp = std::max(max_h_ulp, bf16_ulp_diff(got_h[i], ref_h_new_bf[i]));
                res.p8_mhc_h_max_abs_err = std::max(res.p8_mhc_h_max_abs_err, std::fabs(double(bf16_to_f32(got_h[i])) - ref_h_new[i]));
            }
            res.p8_mhc_h_max_bf16_ulp = max_h_ulp;
            for (uint32_t i = 0; i < 4u; ++i) {
                res.p8_mhc_pre_max_abs_err = std::max(res.p8_mhc_pre_max_abs_err, std::fabs(double(got_pre[i]) - ref_pre_out[i]));
                res.p8_mhc_post_max_abs_err = std::max(res.p8_mhc_post_max_abs_err, std::fabs(double(got_post[i]) - ref_post_out[i]));
            }
            for (uint32_t i = 0; i < 16u; ++i) {
                res.p8_mhc_comb_max_abs_err = std::max(res.p8_mhc_comb_max_abs_err, std::fabs(double(got_comb[i]) - ref_comb_out[i]));
            }
        }

        // 4. P4 Native 2D MXFP8 Dense (wq_a+wkv): RelL2 vs BF16-rounded FP64 oracle (<= 1e-6 locked v3!)
        {
            const uint16_t* g1 = reinterpret_cast<const uint16_t*>(b_p4_y1.contents);
            const uint16_t* g2 = reinterpret_cast<const uint16_t*>(b_p4_y2.contents);
            std::vector<double> v1(kP4N1), v2(kP4N2);
            for (uint32_t i = 0; i < kP4N1; ++i) v1[i] = bf16_to_f32(g1[i]);
            for (uint32_t i = 0; i < kP4N2; ++i) v2[i] = bf16_to_f32(g2[i]);
            res.p4_wqa_rel_l2 = rel_l2_f64(v1, ref_p4_y1);
            res.p4_wkv_rel_l2 = rel_l2_f64(v2, ref_p4_y2);
        }

        // 5. P5 W0-P1v2 Indexer: 0 index mismatches vs exact top-512 chronological oracle
        {
            const int32_t* got = reinterpret_cast<const int32_t*>(b_p5_out.contents);
            uint32_t mm = 0;
            for (uint32_t i = 0; i < kIdxTopK; ++i) {
                if (got[i] != ref_p5_idx[i]) ++mm;
            }
            res.p5_idx_mismatches = mm;
        }

        // 6. P2 DecodeAttn BK64: <= 1 BF16 ULP on significant outputs (abs_err > 1e-3, matching P2 locked gate)
        {
            const uint16_t* got = reinterpret_cast<const uint16_t*>(b_p2_out.contents);
            std::vector<double> v(kNumHeads * kHeadDim);
            uint32_t max_ulp = 0u;
            for (size_t i = 0; i < v.size(); ++i) {
                v[i] = bf16_to_f32(got[i]);
                if (std::fabs(v[i] - ref_p2_out[i]) > 1e-3) {
                    const uint16_t exp_bf = f32_to_bf16(static_cast<float>(ref_p2_out[i]));
                    max_ulp = std::max(max_ulp, bf16_ulp_diff(got[i], exp_bf));
                }
            }
            res.p2_attn_max_bf16_ulp = max_ulp;
            res.p2_attn_rel_l2 = rel_l2_f64(v, ref_p2_out);
        }

        // 7. P6 W0-P2v3 Flash-CSA2 + 0-ULP Fused Epilogue: exact 0-bit-diff vs unfused P6 + epilogue!
        {
            const uint16_t* got_fused = reinterpret_cast<const uint16_t*>(b_p6_out.contents);
            const uint16_t* got_unfused = reinterpret_cast<const uint16_t*>(b_p6_out_unfused.contents);
            std::vector<double> v(size_t(kP6L) * kNumHeads * kHeadDim);
            uint64_t epi_bit_mm = 0u;
            for (int32_t qi = 0; qi < kP6L; ++qi) {
                for (uint32_t h = 0; h < kNumHeads; ++h) {
                    float o_h[kHeadDim];
                    for (uint32_t d = 0; d < kHeadDim; ++d) {
                        // Unfused P6 layout is [H, L, 512]
                        o_h[d] = bf16_to_f32(got_unfused[(size_t(h) * kP6L + qi) * kHeadDim + d]);
                    }
                    for (uint32_t p = 0; p < 32u; ++p) {
                        const float c_v = p6_cos[size_t(qi) * 32u + p];
                        const float s_v = -p6_sin[size_t(qi) * 32u + p];
                        const float a = o_h[448u + 2u * p];
                        const float b = o_h[448u + 2u * p + 1u];
                        o_h[448u + 2u * p] = bf16_to_f32(f32_to_bf16(a * c_v - b * s_v));
                        o_h[448u + 2u * p + 1u] = bf16_to_f32(f32_to_bf16(a * s_v + b * c_v));
                    }
                    for (uint32_t g = 0; g < 16u; ++g) {
                        uint16_t q32[32];
                        quantize_group32_mxfp8_cpu(o_h + g * 32u, q32);
                        for (uint32_t j = 0; j < 32u; ++j) {
                            const size_t idx = (size_t(qi) * kNumHeads + h) * kHeadDim + g * 32u + j;
                            v[idx] = bf16_to_f32(got_fused[idx]);
                            if (got_fused[idx] != q32[j]) ++epi_bit_mm;
                        }
                    }
                }
            }
            res.p6_csa2_epi_bit_mismatches = epi_bit_mm;
            res.p6_csa2_epi_rel_l2 = rel_l2_f64(v, ref_p6_epi);
        }

        // 8. P8 FP32 Gate + CountingSort: exact top-6 & exact sorted counts/offsets
        {
            const int32_t* g_idx = reinterpret_cast<const int32_t*>(b_gidx.contents);
            const float* g_wt = reinterpret_cast<const float*>(b_gwt.contents);
            uint32_t g_mm = 0;
            double w_err = 0.0;
            for (uint32_t i = 0; i < kGateM * kTopK; ++i) {
                if (g_idx[i] != ref_g_idx[i]) ++g_mm;
                w_err = std::max(w_err, std::fabs(double(g_wt[i]) - double(ref_g_wt[i])));
            }
            res.p8_gate_top6_mismatches = g_mm;
            res.p8_gate_weight_max_err = w_err;

            const uint32_t* got_off = reinterpret_cast<const uint32_t*>(b_cs_off.contents);
            const int32_t* got_se = reinterpret_cast<const int32_t*>(b_cs_se.contents);
            const int32_t* got_inv = reinterpret_cast<const int32_t*>(b_cs_inv.contents);
            const int32_t* got_ord = reinterpret_cast<const int32_t*>(b_cs_ord.contents);
            uint32_t cs_mm = 0;
            for (uint32_t e = 0; e <= kNumExperts; ++e) {
                if (got_off[e] != ref_csort_offs[e]) ++cs_mm;
            }
            for (uint32_t i = 0; i < kGateM * kTopK; ++i) {
                const int32_t orig = got_ord[i];
                if (orig < 0 || orig >= int32_t(kGateM * kTopK) || got_inv[orig] != int32_t(i) || got_se[i] != ref_g_idx[orig]) {
                    ++cs_mm;
                }
            }
            res.p8_csort_mismatches = cs_mm;
        }

        // 9. P3 C4 MoE B=1: RelL2 vs FP64 oracle
        {
            const uint16_t* got = reinterpret_cast<const uint16_t*>(b_p3_out.contents);
            std::vector<double> v(kDim);
            for (uint32_t i = 0; i < kDim; ++i) v[i] = bf16_to_f32(got[i]);
            res.p3_moe_rel_l2 = rel_l2_f64(v, ref_p3_out);
        }

        // 10. P7 SplitZip-12b LM Head: RelL2 vs FP64 FP32 logits oracle
        {
            const float* got = reinterpret_cast<const float*>(b_head_y.contents);
            std::vector<double> v(kHeadN);
            for (uint32_t i = 0; i < kHeadN; ++i) v[i] = double(got[i]);
            res.p7_head_rel_l2 = rel_l2_f64(v, ref_head_logits);
        }

        // Release temporary verification residency set & P2 test slot cleanly
        if (!impl_->runtime->arena().release_external_set_slot(tmp_rs, tmp_bytes)) {
            res.error = "release_external_set_slot failed during verify_all_pillars_single_cb teardown";
            return res;
        }
        impl_->p2_pool.free_slot(slot_u16);

        // Enforce LOCKED v3 numerical parity gates across ALL 8 Pillars (Blocking Defect 5 FIX)!
        const bool all_pass =
            (res.p7_embed_bit_mismatches == 0u) &&
            (res.p7_engram_ecf4_bit_mismatches == 0u) &&
            res.p8_mhc_neg0_preserved &&
            (res.p8_mhc_h_max_bf16_ulp == 0u) &&
            (res.p8_mhc_pre_max_abs_err <= 1e-5) &&
            (res.p8_mhc_post_max_abs_err <= 1e-5) &&
            (res.p8_mhc_comb_max_abs_err <= 1e-5) &&
            (res.p4_wqa_rel_l2 <= 1e-6) &&
            (res.p4_wkv_rel_l2 <= 1e-6) &&
            (res.p5_idx_mismatches == 0u) &&
            (res.p2_attn_max_bf16_ulp <= 1u) &&
            (res.p6_csa2_epi_bit_mismatches == 0u) &&
            (res.p8_gate_top6_mismatches == 0u) &&
            (res.p8_gate_weight_max_err <= 1e-5) &&
            (res.p8_csort_mismatches == 0u) &&
            (res.p3_moe_rel_l2 <= 1e-6) &&
            (res.p7_head_rel_l2 <= 1e-5) &&
            (res.arena_active_sets <= kMaxResidencySets);
        res.ok = all_pass;
        if (!all_pass) {
            res.error = "One or more locked v3 Pillar numerical parity bounds exceeded in single-CB verification";
        }
        return res;
    }
}

namespace {
struct ForwardScopedHbPauseGuard {
    ResidencyArena* arena = nullptr;
    explicit ForwardScopedHbPauseGuard(ResidencyArena* a) noexcept : arena(a) {
        if (arena != nullptr) arena->pause_heartbeat_ticks();
    }
    ~ForwardScopedHbPauseGuard() {
        if (arena != nullptr) arena->resume_heartbeat_ticks();
    }
    ForwardScopedHbPauseGuard(const ForwardScopedHbPauseGuard&) = delete;
    ForwardScopedHbPauseGuard& operator=(const ForwardScopedHbPauseGuard&) = delete;
};
} // namespace

HybridCallbackWiringResult IntegratedForwardEngine::verify_hybrid_engram_callback_wiring(
    uint64_t synthetic_slab_bytes)
{
    // UP7-P11 (Round-2 FIXABLE-01): Acquire L0 heartbeat pause strictly BEFORE forward_mu (L2)!
    ForwardScopedHbPauseGuard hb_pause(
        (impl_ && impl_->runtime && impl_->runtime->is_ready()) ? &impl_->runtime->arena() : nullptr);
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    HybridCallbackWiringResult out{};
    if (!impl_->initialized) {
        out.error = "IntegratedForwardEngine is not initialized";
        return out;
    }

    // Attach synthetic weight/engram slots (0..19) only — preserving P2's live unified Sets 20..24!
    {
        auto& arena = impl_->runtime->arena();
        const auto cur_st = arena.stats();
        if (cur_st.moe_active_sets == 0u && cur_st.engram_active_sets == 0u) {
            id<MTLDevice> dev = impl_->runtime->device();
            std::string reg_err;
            const uint64_t sz = std::max<uint64_t>(synthetic_slab_bytes, 4096ULL);
            for (uint32_t i = 0u; i < ResidencyArena::kMoeSetCount; ++i) {
                id<MTLBuffer> b = alloc_shared_untracked(dev, sz);
                if (!arena.register_slab_buffers(
                        ResidencyArena::kMoeSetStart + i, kSlabRoleMoeC4, kStorageSharedUntracked,
                        0u, kNumLayers, {b}, /*attach_immediately=*/true, reg_err)) {
                    out.error = "synthetic MoE set registration failed: " + reg_err;
                    return out;
                }
            }
            {
                id<MTLBuffer> b = alloc_shared_untracked(dev, sz);
                if (!arena.register_slab_buffers(
                        ResidencyArena::kDenseSetId, kSlabRoleDenseHeadEmb, kStorageSharedUntracked,
                        0u, kNumLayers, {b}, /*attach_immediately=*/true, reg_err)) {
                    out.error = "synthetic Dense set registration failed: " + reg_err;
                    return out;
                }
            }
            for (uint32_t i = 0u; i < ResidencyArena::kEngramSetCount; ++i) {
                id<MTLBuffer> b = alloc_shared_untracked(dev, sz);
                if (!arena.register_slab_buffers(
                        ResidencyArena::kEngramSetStart + i, kSlabRoleEngramEcf4, kStorageSharedUntracked,
                        (i < 4u) ? 1u : 14u, (i < 4u) ? 1u : 14u, {b}, /*attach_immediately=*/true, reg_err)) {
                    out.error = "synthetic Engram set registration failed: " + reg_err;
                    return out;
                }
            }
        }
    }

    // Start this transition test in disk-streamed opt-out (`kEngramHybridSsd`) after detaching 6 Engram sets onto hybrid SSD
    std::string err;
    if (impl_->runtime->arena().stats().engram_mode != kEngramHybridSsd) {
        const std::vector<uint64_t> extra_kv(6u, synthetic_slab_bytes);
        if (!impl_->runtime->arena().transition_to_hybrid_ssd(extra_kv, err)) {
            out.error = "initial transition_to_hybrid_ssd failed: " + err;
            return out;
        }
    }
    impl_->engram_controller.mode = kEngramHybridSsd;
    impl_->engram_controller.state = 2u;
    impl_->engram_controller.active_engram_sets = 1u;
    impl_->engram_controller.active_kv_sets = 9u;
    impl_->hybrid_cb_hit = false;
    impl_->promote_cb_hit = false;
    out.initial_mode = impl_->engram_controller.mode;

    ResidencySlabPlan plan = impl_->runtime->arena().plan();
    // 1. Simulate measured bottleneck (> 0.5 ms B=1) with low KV (10 GiB <= 36 GiB) -> promote to RAM!
    const bool promoted = impl_->engram_controller.promote_to_ram_if_bottleneck(
        /*disk_engram_ms=*/0.85, /*bottleneck_threshold_ms=*/0.50, /*active_kv_gib=*/10.0, &plan);
    out.after_promote_mode = impl_->engram_controller.mode;
    out.callback_invoked_promote = impl_->promote_cb_hit;
    if (!promoted || !impl_->promote_cb_hit || out.after_promote_mode != kEngramEcf4BitPackRam) {
        out.error = "HybridEngramController failed bottleneck-gated RAM promotion callback: " + impl_->last_cb_err;
        return out;
    }

    // 2. Simulate KV overflow (> 42 GiB) -> Un-map-Before-Grow callback to P1 ResidencyArena!
    const bool transitioned = impl_->engram_controller.update_kv_usage_gib(45.0, &plan);
    out.after_kv_pressure_mode = impl_->engram_controller.mode;
    out.callback_invoked_hybrid = impl_->hybrid_cb_hit;
    const auto st = impl_->runtime->arena().stats();
    out.peak_active_sets = st.peak_active_sets_observed;
    out.detach_preceded_grow = st.detach_preceded_grow;
    if (!transitioned || !impl_->hybrid_cb_hit || out.after_kv_pressure_mode != kEngramHybridSsd ||
        !out.detach_preceded_grow || out.peak_active_sets > kMaxResidencySets) {
        out.error = "HybridEngramController failed KV>42GiB Un-map-Before-Grow callback: " + impl_->last_cb_err;
        return out;
    }
    out.ok = true;
    return out;
}

bool IntegratedForwardEngine::open_disk_engram_table(
    uint32_t table_idx,
    const std::string& safetensors_path,
    const std::string& weight_key,
    const std::string& scale_key,
    std::string& error_out)
{
    if (table_idx >= kNumEngramLayers) {
        error_out = "table_idx must be 0 (L1) or 1 (L14)";
        return false;
    }
    if (!impl_->disk_engram[table_idx].open(safetensors_path, weight_key, scale_key, &error_out)) {
        return false;
    }
    impl_->disk_engram_specs[table_idx] = {true, safetensors_path, weight_key, scale_key};
    return true;
}

bool IntegratedForwardEngine::gather_disk_engram_rows_bf16(
    uint32_t table_idx,
    const uint32_t* row_ids,
    uint32_t n_rows,
    uint16_t* out_bf16,
    double& elapsed_ms_out,
    std::string& error_out) const
{
    if (table_idx >= kNumEngramLayers) {
        error_out = "table_idx must be 0 (L1) or 1 (L14)";
        return false;
    }
    return impl_->disk_engram[table_idx].gather_rows_bf16(
        row_ids, n_rows, out_bf16, &elapsed_ms_out, &error_out);
}

void IntegratedForwardEngine::set_engram_mode_hybrid_ssd() {
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    if (!impl_->initialized) return;
    impl_->engram_controller.mode = kEngramHybridSsd;
    impl_->engram_controller.state = 2u;
    impl_->engram_controller.active_engram_sets = 1u;
    impl_->engram_controller.active_kv_sets = 9u;
    impl_->engram_controller.ram_promoted_on_bottleneck = false;
    impl_->global_ptrs.engram_mode = kEngramHybridSsd;
    impl_->runtime->arena().set_engram_mode(kEngramHybridSsd);
}

void IntegratedForwardEngine::set_np3_mode1_active(bool active) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    impl_->np3_mode1_active = active;
}

bool IntegratedForwardEngine::init_ane_bridge(
    const ane::AneRingConfig& cfg,
    bool np3_mode1_active,
    std::string& error_out) {
    if (!impl_) {
        error_out = "IntegratedForwardEngine impl is null";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    if (!impl_->initialized || !impl_->runtime || !impl_->runtime->is_ready()) {
        error_out = "IntegratedForwardEngine is not initialized";
        return false;
    }
    impl_->np3_mode1_active = np3_mode1_active;
    ane::AneRingConfig effective = cfg;
    effective.ram_input.np3_mode1_active = np3_mode1_active;
    const auto adm = ane::check_ane_ram_admission(effective.ram_input);
    if (!adm.admitted) {
        error_out = "ANE bridge rejected by RAM admission guard: " + adm.reason;
        return false;
    }
    if (impl_->ane_bridge && impl_->ane_bridge->is_initialized()) {
        std::string drain_err;
        if (!impl_->runtime->wait_for_queue4_idle(5000ULL, &drain_err)) {
            error_out = "GPU q4 drain failed before ANE bridge re-init: " + drain_err;
            return false;
        }
        if (!impl_->ane_bridge->drain_ane_dma(ane::kDefaultWatchdogMs, drain_err)) {
            error_out = "ANE DMA drain failed before bridge re-init: " + drain_err;
            return false;
        }
        impl_->ane_bridge->shutdown();
    }
    auto bridge = std::make_unique<ane::AneMetal41Bridge>();
    id<MTLDevice> dev = impl_->runtime->device();
    if (!bridge->init(dev, effective, error_out)) {
        return false;
    }
    impl_->ane_bridge = std::move(bridge);
    // Register persistent ANE ring IOSurface MTLBuffers into existing Set 24 (+0 sets).
    if (!impl_->scratch.all_buffers.empty()) {
        std::string drain_err;
        if (!impl_->runtime->wait_for_queue4_idle(5000ULL, &drain_err)) {
            impl_->ane_bridge->shutdown();
            impl_->ane_bridge.reset();
            error_out = "GPU q4 drain failed before Set 24 ANE registration: " + drain_err;
            return false;
        }
        std::vector<id<MTLBuffer>> unified = impl_->build_set24_scratch_buffers(impl_->scratch.all_buffers);
        unified.insert(
            unified.end(),
            impl_->ane_iosurface_buffers.begin(),
            impl_->ane_iosurface_buffers.end());
        if (!impl_->runtime->arena().register_slab_buffers(
                ResidencyArena::kScratchSetId,
                kSlabRoleRuntimeScratch,
                kStorageSharedUntracked,
                0u, kNumLayers,
                unified,
                /*attach_immediately=*/true,
                error_out)) {
            impl_->ane_bridge->shutdown();
            impl_->ane_bridge.reset();
            return false;
        }
    }
    return true;
}

bool IntegratedForwardEngine::drain_ane_bridge(uint64_t timeout_ms, std::string& error_out) {
    if (!impl_) {
        error_out = "IntegratedForwardEngine impl is null";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    if (!impl_->ane_bridge || !impl_->ane_bridge->is_initialized()) {
        return true;
    }
    return impl_->ane_bridge->drain_ane_dma(timeout_ms, error_out);
}

bool IntegratedForwardEngine::ane_bridge_is_initialized() const noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    return impl_->ane_bridge && impl_->ane_bridge->is_initialized();
}

bool IntegratedForwardEngine::ane_bridge_is_quarantined() const noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    return impl_->ane_bridge && impl_->ane_bridge->is_quarantined();
}

bool IntegratedForwardEngine::ane_bridge_fallback_to_cpu_wait() const noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    return impl_->ane_bridge && impl_->ane_bridge->fallback_to_cpu_wait();
}

uint64_t IntegratedForwardEngine::ane_bridge_ring_bytes() const noexcept {
    if (!impl_) return 0ULL;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    return impl_->ane_bridge ? impl_->ane_bridge->total_ring_bytes() : 0ULL;
}

void IntegratedForwardEngine::set_ane_bank_w0_h4_gate(
    const up3_p10::AneW0H4GateState& state) noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    impl_->ane_bank.set_w0_h4_gate_result(state);
}

up3_p10::AneW0H4GateState IntegratedForwardEngine::ane_bank_w0_h4_gate() const noexcept {
    if (!impl_) return up3_p10::AneW0H4GateState{};
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    return impl_->ane_bank.gate_state();
}

void IntegratedForwardEngine::set_enable_coarse_armb(bool enable) noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    impl_->enable_coarse_armb = enable;
}

bool IntegratedForwardEngine::enable_coarse_armb() const noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    return impl_->enable_coarse_armb;
}

bool IntegratedForwardEngine::validate_ane_primary_bank_budget(std::string& error_out) const {
    return up3_p10::AneStaticBankController::validate_primary_bank_budget(&error_out);
}

bool IntegratedForwardEngine::init_up5_counter_heap(
    bool prefer_gpu_resolve,
    bool precise_granularity,
    std::string& error_out)
{
    if (!impl_) {
        error_out = "IntegratedForwardEngine is closed";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    if (!impl_->runtime || !impl_->runtime->is_ready() || impl_->runtime->device() == nil) {
        error_out = "init_up5_counter_heap: Metal41Runtime is not ready";
        return false;
    }
    // Wait for any in-flight GPU work before replacing/attaching Set 24 resolve buffer.
    std::string drain_err;
    if (!impl_->runtime->wait_for_queue4_idle(5000ULL, &drain_err)) {
        impl_->up5_counter_heap.quarantine_on_timeout();
        error_out = "init_up5_counter_heap: queue4 drain timed out: " + drain_err;
        return false;
    }
    impl_->up5_counter_heap.set_precise_granularity(precise_granularity);
    if (!impl_->up5_counter_heap.init(impl_->runtime->device(), prefer_gpu_resolve, error_out)) {
        return false;
    }
    if (impl_->up5_counter_heap.gpu_resolve_active() &&
        impl_->up5_counter_heap.resolve_buffer() != nil) {
        std::string res_err;
        if (!impl_->attach_up5_counter_heap_residency(impl_->scratch.all_buffers, res_err)) {
            // Fail closed to CPU @autoreleasepool resolveCounterRange: if Set 24 attachment fails.
            impl_->up5_counter_heap.disable_gpu_resolve();
            error_out = res_err;
            return false;
        }
    }
    if (impl_->dspark_loaded) {
        impl_->install_up5_counter_resolve_hook();
    }
    return true;
}

bool IntegratedForwardEngine::start_up5_telemetry(
    uint32_t mode,
    const std::string& output_dir,
    const std::string& tenant_whitelist_csv,
    uint32_t flush_interval_ms,
    uint64_t max_shard_bytes,
    uint64_t max_dir_bytes,
    uint64_t min_free_bytes,
    std::string& error_out)
{
    if (!impl_) {
        error_out = "IntegratedForwardEngine is closed";
        return false;
    }
    if (mode > 2u) {
        error_out = "start_up5_telemetry: mode must be 0 (Off), 1 (Metrics), or 2 (MetricsAndReplay)";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    omlx::v41::up5::Up5TelemetryConfig cfg{};
    cfg.mode = static_cast<omlx::v41::up5::Up5TelemetryMode>(mode);
    cfg.writer.output_dir = output_dir;
    cfg.writer.max_shard_bytes = max_shard_bytes;
    cfg.writer.max_dir_bytes = max_dir_bytes;
    cfg.writer.min_free_bytes = min_free_bytes;
    cfg.tenant_whitelist_csv = tenant_whitelist_csv;
    cfg.flush_interval_ms = flush_interval_ms;
    return impl_->up5_telemetry.start(cfg, error_out);
}

void IntegratedForwardEngine::stop_up5_telemetry() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    impl_->up5_telemetry.stop();
}

Up5TelemetryStatsResult IntegratedForwardEngine::up5_telemetry_stats() const {
    Up5TelemetryStatsResult res{};
    if (!impl_) return res;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    res.mode = static_cast<uint32_t>(impl_->up5_telemetry.mode());
    res.total_allocated_bytes = impl_->up5_telemetry.total_allocated_bytes();
    res.dropped_metrics_events = impl_->up5_telemetry.dropped_metrics_events();
    res.dropped_replay_events = impl_->up5_telemetry.dropped_replay_events();
    res.dropped_replay_chunks = impl_->up5_telemetry.dropped_replay_chunks();
    res.dropped_ineligible = impl_->up5_telemetry.dropped_ineligible();
    res.flushed_metrics_events = impl_->up5_telemetry.flushed_metrics_events();
    res.flushed_replay_chunks = impl_->up5_telemetry.flushed_replay_chunks();
    res.flusher_errors = impl_->up5_telemetry.flusher_errors();
    res.worker_qos_applied = impl_->up5_telemetry.last_worker_qos_applied();
    res.counter_heap_ready = impl_->up5_counter_heap.is_ready();
    res.counter_heap_gpu_resolve = impl_->up5_counter_heap.gpu_resolve_active();
    res.counter_heap_quarantined = impl_->up5_counter_heap.is_quarantined();
    res.counter_heap_total_bytes = impl_->up5_counter_heap.total_bytes();
    res.counter_heap_freq_hz = impl_->up5_counter_heap.timestamp_frequency_hz();
    return res;
}

void IntegratedForwardEngine::set_up5_replay_context(
    uint64_t target_quant_id,
    uint16_t token_map_ver,
    const std::string& tenant_id,
    bool has_vl_bias_active,
    bool pii_clean_verified,
    uint8_t engram_mode,
    const std::vector<uint8_t>& drafter_sha256)
{
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    impl_->up5_target_quant_id = target_quant_id;
    impl_->up5_token_map_ver = token_map_ver;
    impl_->up5_default_tenant_id = tenant_id;
    impl_->up5_has_vl_bias_active = has_vl_bias_active;
    impl_->up5_pii_clean_verified = pii_clean_verified;
    impl_->up5_engram_mode = engram_mode;
    impl_->up5_drafter_sha256.fill(0u);
    if (!drafter_sha256.empty()) {
        const size_t n = std::min<size_t>(drafter_sha256.size(), 32u);
        std::memcpy(impl_->up5_drafter_sha256.data(), drafter_sha256.data(), n);
    }
}

bool IntegratedForwardEngine::evaluate_engram_policy(
    double disk_engram_ms,
    double bottleneck_threshold_ms,
    double active_kv_gib,
    uint32_t& resulting_mode_out,
    bool& transitioned_out,
    std::string& error_out,
    bool allow_promote)
{
    // UP7-P11 (Round-2 FIXABLE-01): Acquire L0 heartbeat pause strictly BEFORE forward_mu (L2)!
    ForwardScopedHbPauseGuard hb_pause(
        (impl_ && impl_->runtime && impl_->runtime->is_ready()) ? &impl_->runtime->arena() : nullptr);
    std::lock_guard<std::mutex> lk(impl_->forward_mu);
    transitioned_out = false;
    if (!impl_->initialized) {
        error_out = "IntegratedForwardEngine is not initialized";
        return false;
    }
    impl_->last_cb_err.clear();
    ResidencySlabPlan plan = impl_->runtime->arena().plan();
    if (impl_->engram_controller.mode == kEngramHybridSsd) {
        if (!allow_promote) {
            resulting_mode_out = impl_->engram_controller.mode;
            return true;
        }
        const bool should_promote =
            (disk_engram_ms > bottleneck_threshold_ms) && (active_kv_gib <= 36.0);
        const bool ok = impl_->engram_controller.promote_to_ram_if_bottleneck(
            disk_engram_ms, bottleneck_threshold_ms, active_kv_gib, &plan);
        resulting_mode_out = impl_->engram_controller.mode;
        transitioned_out = ok;
        if (should_promote && !ok) {
            error_out = impl_->last_cb_err.empty()
                ? "Engram RAM promotion callback failed"
                : impl_->last_cb_err;
            return false;
        }
        return true;
    } else {
        const bool should_evict = (active_kv_gib > 42.0);
        const bool ok = impl_->engram_controller.update_kv_usage_gib(active_kv_gib, &plan);
        resulting_mode_out = impl_->engram_controller.mode;
        transitioned_out = ok;
        if (should_evict && !ok) {
            error_out = impl_->last_cb_err.empty()
                ? "Engram Hybrid-SSD Un-map-Before-Grow callback failed"
                : impl_->last_cb_err;
            return false;
        }
        return true;
    }
}

void IntegratedForwardEngine::set_mhc_b1_mode(uint32_t mode) {
    if (!impl_) return;
    impl_->mhc_b1_mode = (mode == 1u) ? v41::p8::MhcB1Mode::kSingleTg1024
                                      : v41::p8::MhcB1Mode::kPadded20Tg;
}
uint32_t IntegratedForwardEngine::mhc_b1_mode() const {
    return impl_ ? static_cast<uint32_t>(impl_->mhc_b1_mode) : 0u;
}
void IntegratedForwardEngine::set_mhc_m2_256_mode(uint32_t mode) {
    if (!impl_) return;
    switch (mode) {
        case 1u:  impl_->mhc_m2_256_mode = v41::p8::MhcM2To256Mode::kA2a80TgBd64; break;
        case 2u:  impl_->mhc_m2_256_mode = v41::p8::MhcM2To256Mode::kA2b160TgBd32; break;
        case 3u:  impl_->mhc_m2_256_mode = v41::p8::MhcM2To256Mode::kD4P3SplitOverlap; break;
        default:  impl_->mhc_m2_256_mode = v41::p8::MhcM2To256Mode::kNp5Bd256Rm32; break;
    }
}
uint32_t IntegratedForwardEngine::mhc_m2_256_mode() const {
    return impl_ ? static_cast<uint32_t>(impl_->mhc_m2_256_mode) : 0u;
}
void IntegratedForwardEngine::set_ced_exact_invariance(bool enabled) {
    if (impl_) impl_->ced_exact_invariance = enabled;
}
bool IntegratedForwardEngine::ced_exact_invariance() const {
    return impl_ ? impl_->ced_exact_invariance : false;
}
void IntegratedForwardEngine::set_enable_fused_b2_attn_mid(bool enabled) {
    if (impl_) impl_->enable_fused_b2_attn_mid = enabled;
}
bool IntegratedForwardEngine::enable_fused_b2_attn_mid() const {
    return impl_ ? impl_->enable_fused_b2_attn_mid : false;
}
void IntegratedForwardEngine::set_enable_a3_boundary_fusion(bool enabled) {
    if (impl_) impl_->enable_a3_boundary_fusion = enabled;
}
bool IntegratedForwardEngine::enable_a3_boundary_fusion() const {
    return impl_ ? impl_->enable_a3_boundary_fusion : false;
}
void IntegratedForwardEngine::set_enable_w5_bf16_splitk(bool enabled) {
    if (impl_) impl_->enable_w5_bf16_splitk = enabled;
}
bool IntegratedForwardEngine::enable_w5_bf16_splitk() const {
    return impl_ ? impl_->enable_w5_bf16_splitk : false;
}

void IntegratedForwardEngine::close() {
    if (!impl_) return;
    // S2-HIGH-2 FIX (6-level lock hierarchy): NEVER call arena().stop_heartbeat() (Level 1
    // lifecycle_mu) while holding forward_mu (Level 2)! First mark uninitialized & grab rt under
    // forward_mu, UNLOCK forward_mu, stop heartbeat, then re-lock forward_mu for q4 drain + teardown.
    // DEV-03 & DEV-04: Check the bool return of wait_for_queue4_idle(5000ULL, &err); on timeout,
    // QUARANTINE impl_ into a process-lifetime heap vector instead of tearing down live GPU buffers!
    Metal41Runtime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lk(impl_->forward_mu);
        impl_->initialized = false;
        impl_->weights_finalized = false;
        if (impl_->runtime && impl_->runtime->is_ready()) {
            rt = impl_->runtime;
        }
    }
    if (rt != nullptr) {
        rt->arena().stop_heartbeat();
    }
    std::unique_lock<std::mutex> lk(impl_->forward_mu);
    bool q4_idle = true;
    std::string drain_err;
    if (impl_->runtime && impl_->runtime->is_ready()) {
        q4_idle = impl_->runtime->wait_for_queue4_idle(5000ULL, &drain_err);
        if (q4_idle) {
            id<MTLSharedEvent> ev = impl_->runtime->shared_event();
            const uint64_t done_ev = (ev != nil) ? [ev signaledValue] : 0ULL;
            impl_->p2_pool.set_q4_signal_timeline(std::max(impl_->last_q4_signal_val, done_ev), done_ev);
            impl_->p2_pool.reap_completed_zero_batches(done_ev);
        }
    }
    // UP1-D2-SYNC: Also drain in-flight ANE DMA before Set 24 / scratch teardown!
    if (q4_idle && impl_->ane_bridge && impl_->ane_bridge->is_initialized()) {
        std::string ane_drain_err;
        if (!impl_->ane_bridge->drain_ane_dma(ane::kDefaultWatchdogMs, ane_drain_err)) {
            q4_idle = false;
            drain_err = "ANE DMA drain failed: " + ane_drain_err;
        }
    }
    if (force_quarantine_on_close_) {
        q4_idle = false;
        drain_err = "forced DEV-04 timeout-quarantine test hook";
    }
    if (!q4_idle) {
        if (impl_->runtime && impl_->runtime->is_ready()) {
            impl_->runtime->arena().set_dv_shadow_detach_callback(nullptr, nullptr);
            // D-0069 #2: NEVER call removeResidencySet: on mirror_queue4 mid-flight during timeout-quarantine!
            impl_->runtime->arena().quarantine_mirror_queue();
        }
        was_quarantined_ = true;
        impl_->up5_counter_heap.quarantine_on_timeout();
        impl_->up5_telemetry.stop();
        std::fprintf(
            stderr,
            "[v41] WARNING (DEV-04): IntegratedForwardEngine::close() q4 drain timed out (%s); "
            "quarantining live GPU buffers into process-lifetime store instead of tearing down!\n",
            drain_err.c_str());
        std::fflush(stderr);
        lk.unlock();
        Impl* raw_impl = impl_.release();
        std::lock_guard<std::mutex> qlk(engine_quarantine_mutex());
        engine_quarantine_store().emplace_back(
            raw_impl,
            [](void* /*p*/) { /* intentionally never freed: GPU commands may still reference buffers */ });
        return;
    }
    Impl::clear_dspark_counter_resolve_hook_if_supported(impl_->dspark);
    impl_->up5_counter_heap.close();
    impl_->up5_telemetry.stop();
    impl_->coop_scheduler.shutdown();
    impl_->tb4_ane.shutdown();
    impl_->residency_sampler.close();
    impl_->clpc_sampler.close();
    impl_->wo_b_lora.shutdown();
    impl_->dspark.close();
    impl_->dspark_loaded = false;
    impl_->dspark_set12_extra_bufs.clear();
    for (auto& dob : impl_->dspark_owned_layers) {
        dob = OwnedLayerBuffers{};
    }
    impl_->buf_dspark_main_proj_w = nil;
    impl_->buf_dspark_main_proj_s2d = nil;
    impl_->buf_dspark_main_norm = nil;
    impl_->buf_dspark_final_norm = nil;
    impl_->buf_dspark_layers_table = nil;
    impl_->buf_dspark_weights_desc = nil;
    impl_->preempted_snapshots.clear();
    for (auto& dr : impl_->disk_engram) {
        dr.close();
    }
    impl_->release_ssd_ring_locked();
    if (impl_->runtime && impl_->runtime->is_ready()) {
        impl_->runtime->arena().set_dv_shadow_detach_callback(nullptr, nullptr);
        impl_->runtime->arena().set_mirror_queue(nil, 0u);
    }
    impl_->eng_arg_table = nil;
    impl_->eng_l1_cb = nil;
    impl_->eng_l1_alloc = nil;
    impl_->eng_l14_cb = nil;
    impl_->eng_l14_alloc = nil;
    for (int k = 0; k < 3; ++k) {
        impl_->q4_split_cb[k] = nil;
        impl_->q4_split_alloc[k] = nil;
    }
    impl_->ev_hash = nil;
    impl_->ev_eng_l1 = nil;
    impl_->ev_eng_l14 = nil;
    impl_->eng_queue4 = nil;
    impl_->sz7_shadow_bufs.clear();
    impl_->huff8_embed = Impl::Np10Huff8EmbedBufs{};
    for (auto& tb : impl_->ram_engram_tans2s) tb = Impl::Np10Tans2sTableBufs{};
    for (auto& fb : impl_->ram_engram_fp6_nz) fb = Impl::Np10Fp6NzTableBufs{};
    impl_->p2_attn.shutdown();
    impl_->p2_pool.shutdown();
    impl_->wait_for_ane_idle();
    impl_->ane_iosurface_buffers.clear();
    impl_->armb_ring.release_all();
    for (uint32_t cs = 0u; cs < kNumDescriptorSlots; ++cs) {
        impl_->arg_tables[cs] = nil;
        impl_->cmd_bufs[cs] = nil;
        impl_->cmd_allocs[cs] = nil;
        impl_->slot_flight[cs] = SlotFlightState{};
    }
    impl_->in_flight_cb_count = 0u;
    impl_->arg_table = nil;
    impl_->cmd_buf = nil;
    impl_->cmd_alloc = nil;
    for (uint32_t rs = 0u; rs < kFreedPagesRingSlots; ++rs) {
        impl_->buf_freed_pages_hdrs[rs] = nil;
        impl_->buf_freed_pages_entries_slots[rs] = nil;
    }
    impl_->buf_freed_pages_hdr = nil;
    impl_->buf_freed_pages_entries = nil;
    impl_->pso_init_h4 = nil;
    impl_->pso_attn_mid = nil;
    impl_->pso_bf16_linear = nil;
    impl_->pso_bf16_linear_nax = nil;
    impl_->pso_comp_pack_288 = nil;
    impl_->pso_idx_q_rope_aq = nil;
    impl_->pso_quant_q_buf_mxfp8 = nil;
    impl_->pso_idx_k_pack_68 = nil;
    impl_->pso_add_bf16 = nil;
    impl_->pso_act_quant_mxfp8 = nil;
    impl_->pso_final_norm = nil;
    impl_->pso_prefill_append = nil;
    impl_->pso_prefill_gather_kv = nil;
    impl_->pso_wo_a_bf16_aq = nil;
    impl_->pso_wo_a_bf16_nax_aq = nil;
    impl_->pso_fill_identity_topk = nil;
    impl_->pso_capture_h4_mean = nil;
    impl_->pso_capture_h4_mean_ms = nil;
    impl_->pso_prefill_gather_topk_compact = nil;
    if (impl_->o56_urp_private_set != nil && impl_->runtime && impl_->runtime->is_ready()) {
        if (!impl_->runtime->arena().release_external_set_slot(
                impl_->o56_urp_private_set, impl_->o56_urp_private_set.allocatedSize)) {
            std::fprintf(stderr, "v41_integrated_forward: failed releasing o56_urp_private_set during close\n");
        }
    }
    impl_->o56_urp_private_set = nil;
    impl_->o56_urp.reset();
    impl_->pso_copy_verify_kv_gate = nil;
    impl_->pso_stage_verify_rows = nil;
    impl_->pso_tree_compress_r2 = nil;
    impl_->pso_dspark_prep_meta = nil;
    impl_->pso_dspark_gather_3taps = nil;
    impl_->pso_rmsnorm_bf16 = nil;
    impl_->pso_logits_row_argmax_lse = nil;
    impl_->pso_verify_merge_staged_idx = nil;
    impl_->pso_comp_pack_turbo = nil;
    impl_->pso_append_soa128 = nil;
    impl_->pso_rht512_bf16 = nil;
    impl_->pso_idx_k_pack_turbo2 = nil;
    impl_->pso_turbo_b2_rope_aq = nil;
    impl_->pso_stage_turbo_verify_rows = nil;
    impl_->pso_build_compact_topk_ids = nil;
    impl_->pso_advance_decode_slot_pos = nil;
    impl_->pso_delta_rollback_snapshot = nil;
    impl_->pso_delta_rollback_restore = nil;
    impl_->pso_wqa_wkv_sk_attn_mid = nil;
    impl_->pso_idx_q_sk_rope_fp4_aq = nil;
    impl_->pso_zero_freed_pages = nil;
    impl_->pso_up5_snapshot_topk = nil;
    impl_->pso_ssd_ring_scatter = nil;
    impl_->up5_dfly2.reset();
    impl_->pool_bf_dirty = false;
    impl_->win_ring20_stale_after_ced_skip = false;
    impl_->p1_glue_pso_count = 0u;
    impl_->p1_glue_lib = nil;
    for (auto& vs : impl_->verify_snapshots) {
        vs = VerifySlotSnapshot{};
    }
    impl_->moe_buffers_registered_incremental.clear();
    impl_->moe_set_registered.fill(false);
    for (auto& ob : impl_->owned_layers) {
        ob = OwnedLayerBuffers{};
    }
    impl_->sz12_embed = omlx::v41::codecs::P7SplitZip12DeviceBuffers{};
    impl_->sz12_head = omlx::v41::codecs::P7SplitZip12DeviceBuffers{};
    impl_->int8_head.reset();
    impl_->t0_shortlist.reset();
    impl_->lm_head_dual_sz12 = false;
    for (auto& re : impl_->ram_engram_ecf4) {
        re = omlx::v41::codecs::P7EcfEngramMultiSlabBuffers{};
    }
    for (auto& db : impl_->ram_engram_designb) {
        db.reset();
    }
    for (auto& tb : impl_->ram_engram_tb3) {
        tb.reset();
    }
    impl_->set12_tiny_heap = nil;
    impl_->flowprefill_ckpt = FlowPrefillSlotCheckpoint{};
    impl_->buf_final_norm = nil;
    impl_->buf_inline_rope_params = nil;
    impl_->buf_hybrid_stop_table = nil;
    impl_->buf_freed_pages_hdr = nil;
    impl_->buf_freed_pages_entries = nil;
    for (uint32_t zs = 0u; zs < kNumDescriptorSlots; ++zs) {
        impl_->buf_zero_page_ids[zs] = nil;
    }
    impl_->buf_engram_token_map = nil;
    impl_->buf_engram_mults = nil;
    impl_->buf_engram_mods = nil;
    impl_->buf_engram_offs = nil;
    // UP1-D2-SYNC: ANE DMA already drained above; shutdown bridge BEFORE clearing Set 24 / scratch!
    if (impl_->ane_bridge) {
        impl_->ane_bridge->shutdown();
        impl_->ane_bridge.reset();
    }
    impl_->scratch = ForwardScratchArena{};
    impl_->global_weights_loaded = false;
    impl_->initialized = false;
    impl_->init_compressor_captured_ = false;
    impl_->init_compressor_bytes_ = 0ULL;
    impl_->init_swapouts_ = 0ULL;
    impl_->weights_finalized = false;
}

} // namespace v41
