// SPDX-License-Identifier: MIT
// Pillar 1: Single-MTL4CommandBuffer Triple-Buffered StepDispatcher Implementation

#import "step_dispatcher.h"
#include "../csa2/o56_urp_dispatch.h"
#include "../indexer/indexer_w0p1v2_dispatch.h"
#include "../mhc/mhc_gate_multiseq_dispatch.h"
#include "../moe/moe_c4_b2_pack.h"
#include "../statepool/decode_attn_dispatch.h"
#include "../dspark/dspark_pack.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>

namespace v41 {

namespace {

double steady_now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

uint64_t align_up_128(uint64_t v) {
    return (v + 127ULL) & ~127ULL;
}

uint64_t align_up_256(uint64_t v) {
    return (v + 255ULL) & ~255ULL;
}

constexpr uint64_t phase_bit(uint32_t p) {
    return 1ULL << p;
}

constexpr uint64_t phase_range(uint32_t lo, uint32_t hi) {
    uint64_t m = 0ULL;
    for (uint32_t p = lo; p <= hi; ++p) m |= phase_bit(p);
    return m;
}

std::mutex& step_quarantine_mu() {
    static auto* m = new std::mutex();
    return *m;
}
std::vector<id>& step_quarantine_objs() {
    static auto* objs = new std::vector<id>();
    return *objs;
}
void quarantine_step_obj(id obj) {
    if (obj == nil) return;
    std::lock_guard<std::mutex> lk(step_quarantine_mu());
    step_quarantine_objs().push_back(obj);
}

struct StepVerifyReceiptH {
    uint64_t magic;
    uint64_t step_id;
    uint64_t io_ptrs_xor;
    uint32_t slot_idx;
    uint32_t batch_size_b;
    uint32_t total_tokens_m;
    uint32_t num_dynamic_ops;
    uint32_t op_checksum;
    uint32_t static_checksum;
    uint32_t dispatch_count;
    uint32_t engram_mode;
};
static_assert(sizeof(StepVerifyReceiptH) == 56, "StepVerifyReceiptH layout mismatch");

struct ResolvedDispatch {
    id<MTLComputePipelineState> pso = nil;
    MTLSize grid{};
    MTLSize tg{};
    uint32_t op_idx = 0;
    bool barrier_after = false;
    bool wait_fence = false;
    bool update_fence = false;
    bool persistent = false;
};

} // namespace

struct StepDispatcher::Impl {
    Metal41Runtime& runtime;
    mutable std::mutex mu;
    std::atomic<bool> ready{false};
    std::string init_error;

    // Separated CPU-written staging buffer vs GPU-written scratch buffer (MTLBuffer.h:28-31),
    // both pinned & registered in ResidencyArena Set 24!
    id<MTLBuffer> cpu_staging_buf = nil;
    id<MTLBuffer> unified_buf = nil;
    uint64_t off_step_desc_ring = 0;
    uint64_t off_static_ops = 0;
    uint64_t off_layer_ptrs = 0;
    uint64_t off_global_ptrs = 0;
    uint64_t off_state_pool = 0;
    uint64_t off_multiseq_meta = 0; // Triple-buffered: kNumDescriptorSlots * sizeof(UnifiedStepMeta) (MultiSeqMeta @ 0!)
    uint64_t off_op_idx_table = 0;
    uint64_t off_diag_receipts = 0;

    // Persistent O3B-P1 / O3B-P3 / O3B-P6 regions in Set 24 persistent_step:
    uint64_t off_freed_ring_hdr = 0;
    uint64_t off_freed_ring_entries = 0;
    uint64_t off_cycle_readout_ring = 0;
    uint64_t off_verify_stage_desc = 0;
    uint64_t off_verify_stage_slot_hdrs = 0;
    uint64_t off_verify_stage_win_ring = 0;
    uint64_t off_verify_stage_comp_kv = 0;
    uint64_t off_verify_stage_idx = 0;
    uint64_t off_verify_stage_partial_kv = 0;
    uint64_t off_verify_stage_partial_gate = 0;
    uint64_t off_verify_stage_engram_hist = 0;
    uint64_t off_verify_stage_acc_nodes = 0;
    uint64_t off_verify_stage_acc_counts = 0;
    uint64_t verify_stage_total_bytes = 0;

    uint64_t off_act_arena = 0;
    uint64_t act_arena_bytes = 0;

    // Host staging UnifiedStepMeta (embeds MultiSeqMeta at offset 0!) snapshotted on submit_step()
    std::unique_ptr<UnifiedStepMeta> staging_unified_meta = std::make_unique<UnifiedStepMeta>();

    // Triple-buffered Metal 4 command objects (kNumDescriptorSlots = 3)
    std::array<id<MTL4CommandBuffer>, kNumDescriptorSlots> cbs{};
    std::array<id<MTL4CommandAllocator>, kNumDescriptorSlots> allocators{};
    std::array<id<MTL4ArgumentTable>, kNumDescriptorSlots> arg_tables{};
    std::array<bool, kNumDescriptorSlots> slot_in_use{{false, false, false}};
    std::array<uint64_t, kNumDescriptorSlots> slot_signal_vals{{0, 0, 0}};
    std::array<bool, kNumDescriptorSlots> slot_poisoned{{false, false, false}};
    std::condition_variable slot_cv;
    uint32_t next_slot = 0;
    bool closing = false;
    bool benchmarking = false;

    std::vector<ResolvedDispatch> plan;

    explicit Impl(Metal41Runtime& rt) : runtime(rt) {
        std::memset(staging_unified_meta.get(), 0, sizeof(UnifiedStepMeta));
        staging_unified_meta->m_verify_cap = kVerifyMetaCapM;
    }

    uint8_t* cpu_staging_cpu() const {
        return cpu_staging_buf != nil ? static_cast<uint8_t*>(cpu_staging_buf.contents) : nullptr;
    }

    uint64_t cpu_staging_gpu() const {
        return cpu_staging_buf != nil ? static_cast<uint64_t>(cpu_staging_buf.gpuAddress) : 0ULL;
    }

    uint8_t* base_cpu() const {
        return unified_buf != nil ? static_cast<uint8_t*>(unified_buf.contents) : nullptr;
    }

    uint64_t base_gpu() const {
        return unified_buf != nil ? static_cast<uint64_t>(unified_buf.gpuAddress) : 0ULL;
    }

    bool add_dispatch_locked(const PlannedDispatch& op, std::string& error_out);
    StepSubmitResult submit_step_unlocked(
        const StepSubmitParams& params,
        std::unique_lock<std::mutex>& lk,
        bool allow_during_benchmark = false);
};

StepDispatcher::StepDispatcher(Metal41Runtime& runtime, uint64_t activation_scratch_bytes)
    : impl_(std::make_unique<Impl>(runtime)) {
    if (!runtime.is_ready()) {
        impl_->init_error = "Metal41Runtime is not ready: " + runtime.init_error();
        return;
    }

    @autoreleasepool {
        id<MTLDevice> dev = runtime.device();
        NSError* err = nil;

        // Compute 128-byte aligned layout across TWO separate MTLBuffers (MTLBuffer.h:28-31):
        //   1. cpu_staging_buf: ALL CPU-written control/descriptor/pointer tables
        //   2. unified_buf:     ALL GPU-written persistent/scratch regions (zero CPU-written tables!)
        uint64_t cpu_cur = 0;
        impl_->off_step_desc_ring = cpu_cur;
        cpu_cur = align_up_128(cpu_cur + uint64_t(kNumDescriptorSlots) * sizeof(StepDescriptor));

        impl_->off_static_ops = cpu_cur;
        cpu_cur = align_up_128(cpu_cur + sizeof(StaticOpArgsTable));

        impl_->off_layer_ptrs = cpu_cur;
        cpu_cur = align_up_128(cpu_cur + uint64_t(kNumLayers) * sizeof(LayerWeightPtrs));

        impl_->off_global_ptrs = cpu_cur;
        cpu_cur = align_up_128(cpu_cur + sizeof(ModelGlobalWeightPtrs));

        impl_->off_state_pool = cpu_cur;
        cpu_cur = align_up_128(cpu_cur + sizeof(BatchedV41StatePool));

        impl_->off_multiseq_meta = cpu_cur;
        cpu_cur = align_up_128(cpu_cur + uint64_t(kNumDescriptorSlots) * sizeof(UnifiedStepMeta));

        // 16-byte aligned dispatch op indices [0..4031] for constant [[buffer(6)]] binding
        impl_->off_op_idx_table = cpu_cur;
        cpu_cur = align_up_128(cpu_cur + uint64_t(kMaxDynamicOpsPerStep) * 16ULL);
        const uint64_t cpu_staging_total_bytes = cpu_cur;

        uint64_t cur = 0;
        impl_->off_diag_receipts = cur;
        cur = align_up_128(cur + uint64_t(kNumDescriptorSlots) * 128ULL);

        // Persistent O3B-P6 / NP-1 3-slot SPSC V41GpuFreedPagesRingHeader (384 B) + V41FreedPageEntry[8192] (64 KiB)
        // Total = kFreedPagesRingSlots * (384 + 8192 * 8) = 197,760 B (~193.1 KiB) matching v41_metal41_abi.h!
        impl_->off_freed_ring_hdr = cur;
        cur = align_up_128(cur + uint64_t(kFreedPagesRingSlots) * sizeof(V41GpuFreedPagesRingHeader));
        impl_->off_freed_ring_entries = cur;
        cur = align_up_128(
            cur + uint64_t(kFreedPagesRingSlots) * uint64_t(kFreedPagesRingCap) * sizeof(V41FreedPageEntry));

        // Persistent O3B-P3 / NP-9 3-slot V41CycleReadout ring (26,112 B = 3 * 8,704 B)
        impl_->off_cycle_readout_ring = cur;
        cur = align_up_128(cur + uint64_t(kNumDescriptorSlots) * sizeof(V41CycleReadout));

        // Persistent O3B-P1 VerifyStageBuffer (byte-for-byte matched to compute_verify_stage_buffer_bytes!)
        constexpr uint32_t kStageMaxSlots = kDefaultVerifyStageSlots;
        constexpr uint32_t kStageMaxRowsM = kDefaultVerifyStageRowsM;
        const uint64_t stage_begin = cur;
        impl_->off_verify_stage_desc = cur;
        cur = align_up_128(cur + sizeof(V41VerifyStageBufferDesc));
        impl_->off_verify_stage_slot_hdrs = cur;
        cur = align_up_128(cur + uint64_t(kStageMaxSlots) * sizeof(V41VerifyStageSlotHeader));
        impl_->off_verify_stage_win_ring = cur;
        cur = align_up_128(cur + uint64_t(kStageMaxRowsM) * kNumLayers * kWinRowBytes);
        impl_->off_verify_stage_comp_kv = cur;
        cur = align_up_128(cur + uint64_t(kNumKvSrcLayers) * kStageMaxRowsM * kCompRowBytes);
        impl_->off_verify_stage_idx = cur;
        cur = align_up_128(cur + uint64_t(kNumKvSrcLayers) * kStageMaxRowsM * kIdxRowBytes);
        const uint64_t partial_rows = std::max<uint64_t>(kStageMaxRowsM, uint64_t(kStageMaxSlots) * 2ULL);
        impl_->off_verify_stage_partial_kv = cur;
        cur = align_up_128(cur + partial_rows * kNumRatio2SrcLayers * kHeadDim * sizeof(float));
        impl_->off_verify_stage_partial_gate = cur;
        cur = align_up_128(cur + partial_rows * kNumRatio2SrcLayers * kHeadDim * sizeof(float));
        impl_->off_verify_stage_engram_hist = cur;
        cur = align_up_128(cur + uint64_t(kStageMaxSlots) * kEngramHistoryDepth * sizeof(int64_t));
        impl_->off_verify_stage_acc_nodes = cur;
        cur = align_up_128(cur + uint64_t(kStageMaxSlots) * kVerifyMaxTreeNodes * sizeof(uint16_t));
        impl_->off_verify_stage_acc_counts = cur;
        cur = align_up_128(cur + uint64_t(kStageMaxSlots) * sizeof(uint32_t));
        impl_->verify_stage_total_bytes = cur - stage_begin;

        impl_->off_act_arena = cur;
        impl_->act_arena_bytes = align_up_128(activation_scratch_bytes);
        const uint64_t total_bytes = cur + impl_->act_arena_bytes;
        if (cpu_staging_total_bytes + total_bytes > kMaxSetBytes) {
            impl_->init_error = "Runtime/Scratch buffers exceed kMaxSetBytes (23 GiB)";
            return;
        }

        const MTLResourceOptions opts =
            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        impl_->cpu_staging_buf =
            [dev newBufferWithLength:static_cast<NSUInteger>(cpu_staging_total_bytes) options:opts];
        impl_->unified_buf =
            [dev newBufferWithLength:static_cast<NSUInteger>(total_bytes) options:opts];
        if (impl_->cpu_staging_buf == nil || impl_->unified_buf == nil) {
            impl_->cpu_staging_buf = nil;
            impl_->unified_buf = nil;
            impl_->init_error = "failed to allocate separated CPU-staging / GPU Runtime/Scratch Metal buffers";
            return;
        }
        uint8_t* cpu_base = impl_->cpu_staging_cpu();
        uint8_t* gpu_base = impl_->base_cpu();
        if (cpu_base == nullptr || gpu_base == nullptr) {
            impl_->cpu_staging_buf = nil;
            impl_->unified_buf = nil;
            impl_->init_error = "StepDispatcher Metal buffer contents pointer is null";
            return;
        }
        std::memset(cpu_base, 0, static_cast<size_t>(cpu_staging_total_bytes));
        std::memset(gpu_base, 0, static_cast<size_t>(cur));

        // Populate immutable op_idx lookup table [0..4031] once at startup
        auto* op_tbl = cpu_base + impl_->off_op_idx_table;
        for (uint32_t i = 0; i < kMaxDynamicOpsPerStep; ++i) {
            *reinterpret_cast<uint32_t*>(op_tbl + uint64_t(i) * 16ULL) = i;
        }

        // Seed default ABI fields in LayerWeightPtrs[40], ModelGlobalWeightPtrs, BatchedV41StatePool
        auto* layers = layer_weight_ptrs();
        for (uint32_t l = 0; l < kNumLayers; ++l) {
            layers[l].layer_idx = l;
            layers[l].c4_exp_base = kC4ExpBaseDefault;
            layers[l].moe_scale_mode = kMoeScaleC4Inline4Bit;
            layers[l].hc_sinkhorn_iters = kHcSinkhornIters;
            layers[l].norm_eps = 1e-20f;
            layers[l].hc_eps = 1e-6f;
        }
        auto* glob = global_weight_ptrs();
        glob->head_sz12_exp_base = kSplitZip12ExpBase;
        glob->embed_sz12_exp_base = kSplitZip12ExpBase;
        glob->engram_mode = kEngramEcf4BitPackRam; // Canonical default: RAM ECF4 per PREFERENCES_LOCKED_v12/v13
        glob->engram_scale_base_lo = 119u;
        glob->engram_scale_base_hi = 120u;
        glob->engram_table_rows[0] = kEngramL1Rows;
        glob->engram_table_rows[1] = kEngramL14Rows;

        auto* sp = state_pool_header();
        sp->max_batch = 32u; // NP-10 runtime max_slots default=32 (resized live 32 <-> 256!)
        sp->max_pages_per_seq = kMaxPagesPerSeq;
        sp->page_rows = kPageRows;
        sp->win_size = kWinSize;
        sp->win_row_bytes = kWinRowBytes;
        sp->comp_row_bytes = kCompRowBytes;
        sp->idx_row_bytes = kIdxRowBytes;
        sp->kv_slab_shift = kDefaultKvSlabShift;
        sp->kv_slab_mask = kDefaultKvSlabMask;
        sp->idx_slab_shift = kDefaultIdxSlabShift;
        sp->idx_slab_mask = kDefaultIdxSlabMask;
        sp->n_max_ref_pages = kMaxRefPagesUpfront;
        sp->freed_pages_ring_ptr = impl_->base_gpu() + impl_->off_freed_ring_hdr;

        // Initialize persistent per-CB-slot SPSC V41GpuFreedPagesRingHeader[kFreedPagesRingSlots] in Set 24 persistent_step
        for (uint32_t s = 0; s < kFreedPagesRingSlots; ++s) {
            auto* fhdr = freed_pages_ring_header() + s;
            fhdr->gpu_write_head = 0u;
            fhdr->cpu_read_tail = 0u;
            fhdr->entries_ptr = impl_->base_gpu() + impl_->off_freed_ring_entries +
                                uint64_t(s) * uint64_t(kFreedPagesRingCap) * sizeof(V41FreedPageEntry);
            fhdr->capacity = kFreedPagesRingCap;
            fhdr->mask = kFreedPagesRingCap - 1u;
            fhdr->overflow_count = 0u;
        }

        // Initialize persistent V41VerifyStageBufferDesc in Set 24 persistent_step
        auto* vdesc = verify_stage_desc();
        vdesc->slot_hdrs_ptr = impl_->base_gpu() + impl_->off_verify_stage_slot_hdrs;
        vdesc->win_ring_stage_ptr = impl_->base_gpu() + impl_->off_verify_stage_win_ring;
        vdesc->comp_kv_stage_ptr = impl_->base_gpu() + impl_->off_verify_stage_comp_kv;
        vdesc->idx_stage_ptr = impl_->base_gpu() + impl_->off_verify_stage_idx;
        vdesc->partial_kv_stage_ptr = impl_->base_gpu() + impl_->off_verify_stage_partial_kv;
        vdesc->partial_gate_stage_ptr = impl_->base_gpu() + impl_->off_verify_stage_partial_gate;
        vdesc->engram_hist_stage_ptr = impl_->base_gpu() + impl_->off_verify_stage_engram_hist;
        vdesc->accepted_nodes_ptr = impl_->base_gpu() + impl_->off_verify_stage_acc_nodes;
        vdesc->accepted_counts_ptr = impl_->base_gpu() + impl_->off_verify_stage_acc_counts;
        vdesc->freed_pages_ring_ptr = impl_->base_gpu() + impl_->off_freed_ring_hdr;
        vdesc->max_slots = 32u;
        vdesc->max_rows_m = kVerifyStageCapM;
        vdesc->max_tree_nodes = kVerifyMaxTreeNodes;
        vdesc->total_stage_bytes = static_cast<uint32_t>(impl_->verify_stage_total_bytes);
        vdesc->flags = 1u; // bit0 = in_persistent_step

        // Register separate CPU-staging and GPU-written Runtime/Scratch buffers into
        // ResidencyArena Set 24 and pin both so IntegratedForwardEngine::init() /
        // ensure_forward_scratch_impl() NEVER evict them!
        runtime.arena().register_pinned_scratch_buffer(impl_->cpu_staging_buf);
        runtime.arena().register_pinned_scratch_buffer(impl_->unified_buf);
        std::vector<id<MTLBuffer>> scratch_bufs = {impl_->cpu_staging_buf, impl_->unified_buf};
        if (!runtime.arena().register_slab_buffers(
                ResidencyArena::kScratchSetId, kSlabRoleRuntimeScratch, kStorageSharedUntracked,
                0u, kNumLayers, scratch_bufs, true, impl_->init_error)) {
            runtime.arena().unregister_pinned_scratch_buffer(impl_->unified_buf);
            runtime.arena().unregister_pinned_scratch_buffer(impl_->cpu_staging_buf);
            impl_->cpu_staging_buf = nil;
            impl_->unified_buf = nil;
            return;
        }

        // Create triple-buffered MTL4CommandBuffer, MTL4CommandAllocator, and MTL4ArgumentTable!
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 8;
        atd.initializeBindings = YES;
        for (uint32_t s = 0; s < kNumDescriptorSlots; ++s) {
            impl_->cbs[s] = [dev newCommandBuffer];
            impl_->allocators[s] = [dev newCommandAllocator];
            impl_->arg_tables[s] = [dev newArgumentTableWithDescriptor:atd error:&err];
            if (impl_->cbs[s] == nil || impl_->allocators[s] == nil || impl_->arg_tables[s] == nil) {
                impl_->init_error =
                    err ? err.localizedDescription.UTF8String
                        : "failed creating triple-buffered MTL4 command/argument objects";
                return;
            }
            // Pre-bind immutable startup tables + per-slot triple-buffered StepDescriptor & MultiSeqMeta
            // from the separate CPU-staging MTLBuffer (MTLBuffer.h:28-31)!
            const uint64_t desc_addr =
                impl_->cpu_staging_gpu() + impl_->off_step_desc_ring + uint64_t(s) * sizeof(StepDescriptor);
            const uint64_t ms_meta_addr =
                impl_->cpu_staging_gpu() + impl_->off_multiseq_meta + uint64_t(s) * sizeof(UnifiedStepMeta);
            [impl_->arg_tables[s] setAddress:desc_addr atIndex:0];
            [impl_->arg_tables[s] setAddress:(impl_->cpu_staging_gpu() + impl_->off_static_ops) atIndex:1];
            [impl_->arg_tables[s] setAddress:(impl_->cpu_staging_gpu() + impl_->off_layer_ptrs) atIndex:2];
            [impl_->arg_tables[s] setAddress:(impl_->cpu_staging_gpu() + impl_->off_global_ptrs) atIndex:3];
            [impl_->arg_tables[s] setAddress:(impl_->cpu_staging_gpu() + impl_->off_state_pool) atIndex:4];
            [impl_->arg_tables[s] setAddress:ms_meta_addr atIndex:5];
            [impl_->arg_tables[s] setAddress:(impl_->cpu_staging_gpu() + impl_->off_op_idx_table) atIndex:6];
        }

        impl_->ready.store(true, std::memory_order_release);
    }
}

StepDispatcher::~StepDispatcher() {
    close();
}

bool StepDispatcher::is_ready() const {
    return impl_ && impl_->ready.load(std::memory_order_acquire);
}

std::string StepDispatcher::init_error() const {
    return impl_ ? impl_->init_error : "uninitialized";
}

bool StepDispatcher::configure_static_op(
    uint32_t layer_idx,
    uint32_t op_slot,
    const StaticOpArgs& args,
    std::string& error_out) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready.load(std::memory_order_acquire) || impl_->closing) {
        error_out = "StepDispatcher not ready";
        return false;
    }
    if (layer_idx >= kNumLayers || op_slot >= kMaxStaticOpsPerLayer) {
        error_out = "layer_idx or op_slot out of bounds";
        return false;
    }
    uint8_t* cpu_base = impl_->cpu_staging_cpu();
    if (cpu_base == nullptr) {
        error_out = "StepDispatcher cpu_staging_buf not allocated";
        return false;
    }
    auto* tbl = reinterpret_cast<StaticOpArgsTable*>(cpu_base + impl_->off_static_ops);
    tbl->ops[layer_idx][op_slot] = args;
    return true;
}

LayerWeightPtrs* StepDispatcher::layer_weight_ptrs() {
    uint8_t* base = impl_->cpu_staging_cpu();
    return base ? reinterpret_cast<LayerWeightPtrs*>(base + impl_->off_layer_ptrs) : nullptr;
}

ModelGlobalWeightPtrs* StepDispatcher::global_weight_ptrs() {
    uint8_t* base = impl_->cpu_staging_cpu();
    return base ? reinterpret_cast<ModelGlobalWeightPtrs*>(base + impl_->off_global_ptrs) : nullptr;
}

BatchedV41StatePool* StepDispatcher::state_pool_header() {
    uint8_t* base = impl_->cpu_staging_cpu();
    return base ? reinterpret_cast<BatchedV41StatePool*>(base + impl_->off_state_pool) : nullptr;
}

bool StepDispatcher::set_multiseq_meta(const MultiSeqMeta& meta, std::string& error_out) {
    if (!impl_) {
        error_out = "StepDispatcher not initialized";
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready.load(std::memory_order_acquire) || impl_->closing) {
        error_out = "StepDispatcher not ready";
        return false;
    }
    impl_->staging_unified_meta->base = meta;
    return true;
}

bool StepDispatcher::copy_multiseq_meta(MultiSeqMeta& out) const {
    if (!impl_) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready.load(std::memory_order_acquire) || impl_->closing) {
        return false;
    }
    out = impl_->staging_unified_meta->base;
    return true;
}

bool StepDispatcher::set_unified_step_meta(const UnifiedStepMeta& meta, std::string& error_out) {
    if (!impl_) {
        error_out = "StepDispatcher not initialized";
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready.load(std::memory_order_acquire) || impl_->closing) {
        error_out = "StepDispatcher not ready";
        return false;
    }
    *impl_->staging_unified_meta = meta;
    return true;
}

bool StepDispatcher::copy_unified_step_meta(UnifiedStepMeta& out) const {
    if (!impl_) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready.load(std::memory_order_acquire) || impl_->closing) {
        return false;
    }
    out = *impl_->staging_unified_meta;
    return true;
}

V41VerifyStageBufferDesc* StepDispatcher::verify_stage_desc() {
    uint8_t* base = impl_->base_cpu();
    return base ? reinterpret_cast<V41VerifyStageBufferDesc*>(base + impl_->off_verify_stage_desc) : nullptr;
}

uint64_t StepDispatcher::verify_stage_desc_gpu_ptr() const {
    const uint64_t base = impl_->base_gpu();
    return base ? (base + impl_->off_verify_stage_desc) : 0ULL;
}

uint64_t StepDispatcher::verify_stage_total_bytes() const {
    return impl_->verify_stage_total_bytes;
}

V41GpuFreedPagesRingHeader* StepDispatcher::freed_pages_ring_header() {
    uint8_t* base = impl_->base_cpu();
    return base ? reinterpret_cast<V41GpuFreedPagesRingHeader*>(base + impl_->off_freed_ring_hdr) : nullptr;
}

V41FreedPageEntry* StepDispatcher::freed_pages_entries() {
    uint8_t* base = impl_->base_cpu();
    return base ? reinterpret_cast<V41FreedPageEntry*>(base + impl_->off_freed_ring_entries) : nullptr;
}

uint64_t StepDispatcher::freed_pages_ring_gpu_ptr() const {
    const uint64_t base = impl_->base_gpu();
    return base ? (base + impl_->off_freed_ring_hdr) : 0ULL;
}

V41CycleReadout* StepDispatcher::cycle_readout_ring() {
    uint8_t* base = impl_->base_cpu();
    return base ? reinterpret_cast<V41CycleReadout*>(base + impl_->off_cycle_readout_ring) : nullptr;
}

uint64_t StepDispatcher::cycle_readout_ring_gpu_ptr() const {
    const uint64_t base = impl_->base_gpu();
    return base ? (base + impl_->off_cycle_readout_ring) : 0ULL;
}

Set24ScratchPlan StepDispatcher::active_set24_plan(uint32_t cap_m, uint32_t cap_emit, bool mode1_active) const {
    return compute_set24_graph_colored_plan(
        cap_m, cap_emit, kMaxRefPagesUpfront, /*split_p4_splitk=*/true,
        0ULL, 0ULL, false, kDefaultVerifyStageSlots, kDefaultVerifyStageRowsM,
        /*wqb_after_p5=*/(cap_m > 4096u),
        /*include_flowprefill_ckpt=*/false,
        FlowPrefillCheckpointTier::kFull40L37to39,
        kDefaultVerifyPoolRows,
        /*opt_in_act_mxfp8_tierb=*/false,
        mode1_active);
}

uint64_t StepDispatcher::activation_arena_gpu_ptr() const {
    const uint64_t base = impl_->base_gpu();
    return base ? (base + impl_->off_act_arena) : 0ULL;
}

uint64_t StepDispatcher::activation_arena_bytes() const {
    return impl_->act_arena_bytes;
}

uint64_t StepDispatcher::step_descriptor_ring_bytes() const {
    return uint64_t(kNumDescriptorSlots) * sizeof(StepDescriptor);
}

uint64_t StepDispatcher::static_ops_table_bytes() const {
    return sizeof(StaticOpArgsTable);
}

void StepDispatcher::clear_plan() {
    std::unique_lock<std::mutex> lock(impl_->mu);
    impl_->slot_cv.wait(lock, [&]() { return impl_->closing || !impl_->benchmarking; });
    if (impl_->closing) return;
    impl_->plan.clear();
}

bool StepDispatcher::Impl::add_dispatch_locked(const PlannedDispatch& op, std::string& error_out) {
    if (!ready.load(std::memory_order_acquire) || closing) {
        error_out = "StepDispatcher not ready";
        return false;
    }
    if (op.op_idx >= kMaxDynamicOpsPerStep) {
        error_out = "op_idx >= kMaxDynamicOpsPerStep (4032)";
        return false;
    }
    const uint64_t total_tgs = uint64_t(op.grid_x) * uint64_t(op.grid_y) * uint64_t(op.grid_z);
    if (op.persistent && total_tgs > kMaxPersistentTGs) {
        error_out =
            "HARD GUARD: persistent coherent(device) super-op grid exceeds kMaxPersistentTGs (160)";
        return false;
    }
    id<MTLComputePipelineState> pso = runtime.get_pipeline(op.pso_name);
    if (pso == nil) {
        error_out = "pipeline not found in Metal41Runtime: " + op.pso_name;
        return false;
    }
    ResolvedDispatch rd{};
    rd.pso = pso;
    rd.grid = MTLSizeMake(op.grid_x, op.grid_y, op.grid_z);
    rd.tg = MTLSizeMake(op.tg_x, op.tg_y, op.tg_z);
    rd.op_idx = op.op_idx;
    rd.barrier_after = op.barrier_after;
    rd.wait_fence = op.wait_fence;
    rd.update_fence = op.update_fence;
    rd.persistent = op.persistent;
    plan.push_back(rd);
    return true;
}

bool StepDispatcher::add_dispatch(const PlannedDispatch& op, std::string& error_out) {
    std::unique_lock<std::mutex> lock(impl_->mu);
    impl_->slot_cv.wait(lock, [&]() { return impl_->closing || !impl_->benchmarking; });
    return impl_->add_dispatch_locked(op, error_out);
}

size_t StepDispatcher::plan_size() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->plan.size();
}

StepSubmitResult StepDispatcher::submit_step(const StepSubmitParams& params) {
    std::unique_lock<std::mutex> lock(impl_->mu);
    return impl_->submit_step_unlocked(params, lock);
}

StepSubmitResult StepDispatcher::Impl::submit_step_unlocked(
    const StepSubmitParams& params,
    std::unique_lock<std::mutex>& lk,
    bool allow_during_benchmark) {
    StepSubmitResult res{};
    if (!ready.load(std::memory_order_acquire) || closing) {
        res.error = "StepDispatcher not ready";
        return res;
    }
    if (params.batch_size_b == 0 || params.batch_size_b > kMaxBatch) {
        res.error = "batch_size_b must be in 1..256";
        return res;
    }
    if (params.total_tokens_m == 0 || params.total_tokens_m > kMaxPrefillChunk) {
        res.error = "total_tokens_m must be in 1..8192";
        return res;
    }
    if (params.dynamic_ops.size() > kMaxDynamicOpsPerStep) {
        res.error = "dynamic_ops count exceeds kMaxDynamicOpsPerStep (4032)";
        return res;
    }

    // Snapshot staging_unified_meta under `mu` BEFORE releasing `mu` for any blocking GPU wait
    // so concurrent callers modifying staging_unified_meta cannot race with this submission!
    // Bind UnifiedStepMeta on prefill AND verify steps (never drop UnifiedStepMeta on verify!).
    const bool is_verify_step =
        params.is_verify || ((staging_unified_meta->unified_flags & 1u) != 0u);
    const bool use_unified_meta = params.is_prefill || is_verify_step;
    std::unique_ptr<UnifiedStepMeta> ms_snapshot;
    if (use_unified_meta) {
        ms_snapshot = std::make_unique<UnifiedStepMeta>();
        std::memcpy(ms_snapshot.get(), staging_unified_meta.get(), sizeof(UnifiedStepMeta));
    }

    @autoreleasepool {
        // Reserve the next triple-buffered ring slot atomically under `mu` (waiting for any
        // active benchmark_enqueue_latency plan swap to finish unless this is the benchmark itself).
        slot_cv.wait(lk, [&]() {
            return closing || !ready.load(std::memory_order_acquire) ||
                   (!slot_in_use[next_slot] && (allow_during_benchmark || !benchmarking));
        });
        if (closing || !ready.load(std::memory_order_acquire)) {
            res.error = "StepDispatcher is closing or not ready";
            return res;
        }
        const uint32_t slot = next_slot;
        res.slot_idx = slot;

        if (slot_poisoned[slot]) {
            res.error = "StepDispatcher ring slot " + std::to_string(slot) +
                        " is poisoned by a prior GPU wait timeout (refusing to reset allocator)";
            return res;
        }

        slot_in_use[slot] = true;
        next_slot = (slot + 1u) % kNumDescriptorSlots;
        const uint64_t prev_sig = slot_signal_vals[slot];

        struct SlotReleaseGuard {
            Impl* self;
            uint32_t slot_id;
            std::unique_lock<std::mutex>& lock;
            bool active = true;
            ~SlotReleaseGuard() {
                if (!active) return;
                if (!lock.owns_lock()) lock.lock();
                self->slot_in_use[slot_id] = false;
                self->slot_cv.notify_all();
            }
        } slot_guard{this, slot, lk, true};

        // Wait ONLY if this ring slot is still executing on GPU from 3 steps ago —
        // RELEASE `mu` across the blocking GPU wait so other slots/threads never stall!
        if (prev_sig != 0ULL) {
            id<MTLSharedEvent> ev = runtime.shared_event();
            lk.unlock();
            const BOOL signaled = [ev waitUntilSignaledValue:prev_sig timeoutMS:10000];
            lk.lock();
            if (!signaled) {
                slot_poisoned[slot] = true;
                res.error = "StepDispatcher timed out waiting for prior GPU step on ring slot " +
                            std::to_string(slot) + " (signal=" +
                            std::to_string(prev_sig) +
                            "; refusing to overwrite descriptor or reset allocator)";
                return res;
            }
            if (closing || !ready.load(std::memory_order_acquire)) {
                res.error = "StepDispatcher closed while waiting for ring slot " + std::to_string(slot);
                return res;
            }
        }

        // #4609 guard: refresh [rs requestResidency] ONLY if GPU idle >= 1.0 s!
        res.refreshed_residency_after_idle =
            runtime.arena().maybe_refresh_residency_if_idle(1.0);

        const double t_enq0 = steady_now_ms();

        uint8_t* cpu_base = cpu_staging_cpu();
        uint8_t* gpu_base = base_cpu();
        if (cpu_base == nullptr || gpu_base == nullptr) {
            res.error = "StepDispatcher staging/scratch buffers released";
            return res;
        }

        // Copy pre-snapshotted UnifiedStepMeta (MultiSeqMeta @ offset 0) into this slot's CPU-staging buffer
        const uint64_t slot_ms_meta_gpu =
            cpu_staging_gpu() + off_multiseq_meta + uint64_t(slot) * sizeof(UnifiedStepMeta);
        if (use_unified_meta && ms_snapshot) {
            auto* slot_ms_meta_cpu = reinterpret_cast<UnifiedStepMeta*>(
                cpu_base + off_multiseq_meta + uint64_t(slot) * sizeof(UnifiedStepMeta));
            std::memcpy(slot_ms_meta_cpu, ms_snapshot.get(), sizeof(UnifiedStepMeta));
        }

        // Write dynamic StepHeader + active prefix of OpArgs[0..N) into triple-buffered CPU-staging slot
        auto* desc = reinterpret_cast<StepDescriptor*>(
            cpu_base + off_step_desc_ring + uint64_t(slot) * sizeof(StepDescriptor));
        const uint64_t diag_gpu_ptr =
            base_gpu() + off_diag_receipts + uint64_t(slot) * 128ULL;
        auto* diag_cpu = reinterpret_cast<StepVerifyReceiptH*>(
            gpu_base + off_diag_receipts + uint64_t(slot) * 128ULL);
        std::memset(diag_cpu, 0, sizeof(StepVerifyReceiptH));

        auto& h = desc->header;
        h.step_id = params.step_id;
        h.layers_gpu_ptr = cpu_staging_gpu() + off_layer_ptrs;
        h.global_gpu_ptr = cpu_staging_gpu() + off_global_ptrs;
        h.state_pool_gpu_ptr = cpu_staging_gpu() + off_state_pool;
        h.static_ops_gpu_ptr = cpu_staging_gpu() + off_static_ops;
        h.multiseq_meta_gpu_ptr = use_unified_meta ? slot_ms_meta_gpu : 0ULL;
        h.act_arena_gpu_ptr = base_gpu() + off_act_arena;
        h.input_ids_gpu_ptr = params.input_ids_gpu_ptr;
        h.logits_out_gpu_ptr = params.logits_out_gpu_ptr;
        h.image_mask_gpu_ptr = params.image_mask_gpu_ptr;
        h.rope_pos_gpu_ptr = params.rope_pos_gpu_ptr;
        h.diag_canary_gpu_ptr = diag_gpu_ptr;
        h.diag_magic = kStepDiagMagic;
        h.batch_size_b = params.batch_size_b;
        h.total_tokens_m = params.total_tokens_m;
        const bool img_mask = params.has_image_mask || (params.image_mask_gpu_ptr != 0ULL);
        h.step_flags = (params.is_prefill ? 1u : 0u) | (img_mask ? 2u : 0u) | 4u |
                       (is_verify_step ? 8u : 0u);
        h.num_layers = kNumLayers;
        h.num_dynamic_ops = static_cast<uint32_t>(params.dynamic_ops.size());
        h.slot_idx = slot;
        h.lm_head_mode = params.lm_head_mode;
        h.engram_mode = params.engram_mode;
        h.last_token_only = params.last_token_only ? 1u : 0u;

        const size_t n_tok = std::min<size_t>(params.token_ids.size(), kMaxBatch);
        if (n_tok > 0) {
            std::memcpy(h.token_ids_step, params.token_ids.data(), n_tok * sizeof(int32_t));
        }
        const size_t n_slots = std::min<size_t>(params.active_slots.size(), kMaxBatch);
        if (n_slots > 0) {
            std::memcpy(h.active_slots, params.active_slots.data(), n_slots * sizeof(uint16_t));
        }
        const size_t n_emit = std::min<size_t>(params.emit_logit_step.size(), kMaxBatch);
        if (n_emit > 0) {
            std::memcpy(h.emit_logit_step, params.emit_logit_step.data(), n_emit * sizeof(uint8_t));
        }
        if (!params.dynamic_ops.empty()) {
            std::memcpy(
                desc->ops, params.dynamic_ops.data(), params.dynamic_ops.size() * sizeof(OpArgs));
        }

        // Single MTL4CommandBuffer + Single default-concurrent MTL4ComputeCommandEncoder
        id<MTL4CommandAllocator> al = allocators[slot];
        id<MTL4CommandBuffer> cb = cbs[slot];
        id<MTL4ArgumentTable> at = arg_tables[slot];
        id<MTLFence> fence = runtime.overlap_fence();

        [al reset];
        [cb beginCommandBufferWithAllocator:al];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];

        id<MTLComputePipelineState> last_pso = nil;
        const uint64_t op_tbl_base = cpu_staging_gpu() + off_op_idx_table;
        [enc setArgumentTable:at];

        for (const auto& d : plan) {
            if (d.wait_fence) {
                [enc waitForFence:fence beforeEncoderStages:MTLStageDispatch];
            }
            if (d.pso != last_pso) {
                [enc setComputePipelineState:d.pso];
                last_pso = d.pso;
            }
            [at setAddress:(op_tbl_base + uint64_t(d.op_idx) * 16ULL) atIndex:6];
            [enc dispatchThreadgroups:d.grid threadsPerThreadgroup:d.tg];
            if (d.update_fence) {
                [enc updateFence:fence afterEncoderStages:MTLStageDispatch];
            }
            if (d.barrier_after) {
                [enc barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
            }
        }

        [enc endEncoding];
        [cb endCommandBuffer];

        __block double gpu_ms = 0.0;
        dispatch_semaphore_t sem = nil;
        MTL4CommitOptions* co = nil;
        if (params.wait_for_completion && params.collect_gpu_timing) {
            sem = dispatch_semaphore_create(0);
            co = [MTL4CommitOptions new];
            [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                gpu_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
                dispatch_semaphore_signal(sem);
            }];
        }

        id<MTL4CommandBuffer> one[1] = {cb};
        const uint64_t sig = runtime.commit_and_signal_q4(one, 1u, co);
        if (sig == 0ULL) {
            res.error = "StepDispatcher commit_and_signal_q4 rejected (runtime closing or not ready)";
            return res;
        }
        slot_signal_vals[slot] = sig;

        res.enqueue_ms = steady_now_ms() - t_enq0;
        res.signal_val = sig;
        runtime.arena().note_gpu_activity();

        // RELEASE `mu` across blocking GPU completion wait while keeping `slot_in_use[slot]`
        // reserved so `diag_cpu` for this slot stays 100% protected from reuse!
        if (params.wait_for_completion) {
            id<MTLSharedEvent> ev = runtime.shared_event();
            lk.unlock();
            const BOOL signaled = [ev waitUntilSignaledValue:sig timeoutMS:10000];
            bool fb_ok = true;
            if (signaled && sem != nil) {
                fb_ok = (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC)) == 0);
            }
            lk.lock();
            if (!signaled) {
                slot_poisoned[slot] = true;
                res.error = "StepDispatcher timed out waiting for GPU step completion on ring slot " +
                            std::to_string(slot) + " (signal=" + std::to_string(sig) + ")";
                return res;
            }
            if (!fb_ok) {
                res.error = "StepDispatcher timed out waiting for GPU timing feedback handler";
                return res;
            }
            runtime.arena().note_gpu_activity();
            res.gpu_ms = gpu_ms;
            if (unified_buf != nil) {
                res.diag_magic = diag_cpu->magic;
                res.diag_step_id = diag_cpu->step_id;
                res.diag_io_ptrs_xor = diag_cpu->io_ptrs_xor;
                res.diag_slot_idx = diag_cpu->slot_idx;
                res.diag_num_ops = diag_cpu->num_dynamic_ops;
                res.diag_op_checksum = diag_cpu->op_checksum;
                res.diag_static_checksum = diag_cpu->static_checksum;
                res.diag_dispatch_count = diag_cpu->dispatch_count;
                res.diag_engram_mode = diag_cpu->engram_mode;
            }
        }

        res.ok = true;
        return res;
    }
}

bool StepDispatcher::wait_step(uint64_t signal_val, uint64_t timeout_ms) {
    if (!is_ready() || signal_val == 0ULL) {
        return true;
    }
    BOOL done = [impl_->runtime.shared_event() waitUntilSignaledValue:signal_val
                                                            timeoutMS:timeout_ms];
    if (done) {
        impl_->runtime.arena().note_gpu_activity();
    }
    return done == YES;
}

EnqueueBenchResult StepDispatcher::benchmark_enqueue_latency(
    uint32_t num_dispatches,
    uint32_t num_barriers,
    uint32_t iters) {
    std::unique_lock<std::mutex> lock(impl_->mu);
    EnqueueBenchResult res{};
    res.num_dispatches = num_dispatches;
    res.num_barriers = num_barriers;
    res.iters = iters;

    if (!impl_->ready.load(std::memory_order_acquire) || impl_->closing) {
        res.error = "StepDispatcher not ready";
        return res;
    }
    if (num_dispatches == 0 || num_dispatches > kMaxDynamicOpsPerStep) {
        res.error = "num_dispatches must be in 1..4032";
        return res;
    }
    if (iters == 0u) {
        res.error = "iters must be >= 1";
        return res;
    }

    // Serialize benchmark plan swap against concurrent submit_step / benchmark / close!
    impl_->slot_cv.wait(lock, [&]() {
        if (impl_->closing || !impl_->ready.load(std::memory_order_acquire)) return true;
        if (impl_->benchmarking) return false;
        for (uint32_t s = 0; s < kNumDescriptorSlots; ++s) {
            if (impl_->slot_in_use[s]) return false;
        }
        return true;
    });
    if (impl_->closing || !impl_->ready.load(std::memory_order_acquire)) {
        res.error = "StepDispatcher is closing or not ready";
        return res;
    }

    const auto saved_plan = impl_->plan;
    impl_->benchmarking = true;
    struct BenchmarkGuard {
        Impl* self;
        std::unique_lock<std::mutex>& lk;
        const std::vector<ResolvedDispatch>& saved;
        ~BenchmarkGuard() {
            if (!lk.owns_lock()) lk.lock();
            if (!self->closing && self->ready.load(std::memory_order_acquire)) {
                self->plan = saved;
            }
            self->benchmarking = false;
            self->slot_cv.notify_all();
        }
    } bench_guard{impl_.get(), lock, saved_plan};

    auto wait_unlocked = [&](uint64_t sig, std::string& werr) -> bool {
        if (sig == 0ULL) return true;
        lock.unlock();
        const bool ok = wait_step(sig, 10000ULL);
        lock.lock();
        if (impl_->closing || !impl_->ready.load(std::memory_order_acquire)) {
            werr = "benchmark_enqueue_latency: StepDispatcher closed during GPU wait";
            return false;
        }
        if (!ok) {
            werr = "benchmark_enqueue_latency: GPU wait timed out";
            return false;
        }
        return true;
    };

    // Install lightweight verification dispatch plan
    impl_->plan.clear();
    std::string err;
    for (uint32_t i = 0; i < num_dispatches; ++i) {
        PlannedDispatch op{};
        op.pso_name = "v41_p1_step_dispatch_verify";
        op.grid_x = 1;
        op.tg_x = 32;
        op.op_idx = i;
        op.barrier_after = (i < num_barriers);
        if (!impl_->add_dispatch_locked(op, err)) {
            res.error = err;
            return res;
        }
    }

    // Prepare compact 19.3 KiB dynamic OpArgs payload matching v3 Pillar 1 (300 ops x 64 B = 19.2 KiB)
    StepSubmitParams sp{};
    sp.batch_size_b = 1;
    sp.total_tokens_m = 1;
    sp.wait_for_completion = false;
    sp.collect_gpu_timing = false;
    sp.dynamic_ops.resize(std::min<uint32_t>(num_dispatches, 300u));
    for (size_t i = 0; i < sp.dynamic_ops.size(); ++i) {
        sp.dynamic_ops[i].m_or_b = 1u;
        sp.dynamic_ops[i].n_dim = kDim;
        sp.dynamic_ops[i].k_dim = kDim;
        sp.dynamic_ops[i].layer_idx = static_cast<uint32_t>(i % kNumLayers);
        sp.dynamic_ops[i].op_kind = static_cast<uint32_t>(i % kMaxStaticOpsPerLayer);
    }

    // Warmup 10 pipelined submissions
    uint64_t last_sig = 0;
    for (int w = 0; w < 10; ++w) {
        sp.step_id = static_cast<uint64_t>(w + 1);
        auto r = impl_->submit_step_unlocked(sp, lock, /*allow_during_benchmark=*/true);
        if (!r.ok) {
            res.error = r.error;
            return res;
        }
        last_sig = r.signal_val;
    }
    if (!wait_unlocked(last_sig, res.error)) {
        return res;
    }

    // Measure pure CPU enqueue_ms (pipelined across triple-buffered ring, syncing every 3 steps outside timer!)
    std::vector<double> samples;
    samples.reserve(iters);
    for (uint32_t it = 0; it < iters; ++it) {
        // Ensure next ring slot is already completed BEFORE starting the enqueue timer
        const uint32_t next_slot = impl_->next_slot;
        const uint64_t pending_sig = impl_->slot_signal_vals[next_slot];
        if (pending_sig != 0ULL) {
            if (!wait_unlocked(pending_sig, res.error)) {
                return res;
            }
        }
        sp.step_id = 100ULL + it;
        auto r = impl_->submit_step_unlocked(sp, lock, /*allow_during_benchmark=*/true);
        if (!r.ok) {
            res.error = r.error;
            return res;
        }
        samples.push_back(r.enqueue_ms);
        last_sig = r.signal_val;
    }
    if (!wait_unlocked(last_sig, res.error)) {
        return res;
    }

    std::sort(samples.begin(), samples.end());
    res.enqueue_min_ms = samples.front();
    res.enqueue_med_ms = samples[samples.size() / 2];
    const size_t p95_idx = std::min(samples.size() - 1, (samples.size() * 95) / 100);
    res.enqueue_p95_ms = samples[p95_idx];
    res.enqueue_mean_ms =
        std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
    res.ok = true;
    return res;
}

void StepDispatcher::close() {
    if (!impl_) {
        return;
    }
    std::unique_lock<std::mutex> lock(impl_->mu);
    impl_->closing = true;
    impl_->slot_cv.notify_all();
    impl_->slot_cv.wait(lock, [&]() {
        if (impl_->benchmarking) return false;
        for (uint32_t s = 0; s < kNumDescriptorSlots; ++s) {
            if (impl_->slot_in_use[s]) return false;
        }
        return true;
    });

    const auto sigs = impl_->slot_signal_vals;
    id<MTLSharedEvent> ev = impl_->runtime.is_ready() ? impl_->runtime.shared_event() : nil;
    std::array<bool, kNumDescriptorSlots> timed_out{{false, false, false}};
    if (ev != nil) {
        lock.unlock();
        for (uint32_t s = 0; s < kNumDescriptorSlots; ++s) {
            if (sigs[s] != 0ULL) {
                const BOOL signaled = [ev waitUntilSignaledValue:sigs[s] timeoutMS:5000];
                if (!signaled) timed_out[s] = true;
            }
        }
        lock.lock();
    }

    bool any_timed_out = false;
    for (uint32_t s = 0; s < kNumDescriptorSlots; ++s) {
        if (sigs[s] != 0ULL) {
            if (!timed_out[s]) {
                impl_->slot_signal_vals[s] = 0ULL;
            } else {
                any_timed_out = true;
                impl_->slot_poisoned[s] = true;
                std::fprintf(stderr,
                             "[StepDispatcher] close(): ring slot %u GPU wait timed out (signal=%llu) — quarantining!\n",
                             s, static_cast<unsigned long long>(sigs[s]));
            }
        }
        if (any_timed_out || timed_out[s]) {
            quarantine_step_obj(impl_->cbs[s]);
            quarantine_step_obj(impl_->allocators[s]);
            quarantine_step_obj(impl_->arg_tables[s]);
        }
        impl_->cbs[s] = nil;
        impl_->allocators[s] = nil;
        impl_->arg_tables[s] = nil;
    }
    impl_->plan.clear();
    if (impl_->cpu_staging_buf != nil) {
        impl_->runtime.arena().unregister_pinned_scratch_buffer(impl_->cpu_staging_buf);
    }
    if (impl_->unified_buf != nil) {
        impl_->runtime.arena().unregister_pinned_scratch_buffer(impl_->unified_buf);
    }
    if (any_timed_out) {
        quarantine_step_obj(impl_->cpu_staging_buf);
        quarantine_step_obj(impl_->unified_buf);
    }
    impl_->cpu_staging_buf = nil;
    impl_->unified_buf = nil;
    impl_->ready.store(false, std::memory_order_release);
}

uint64_t compute_verify_stage_buffer_bytes(
    uint32_t max_slots,
    uint32_t max_rows_m) noexcept {
    uint64_t cur = 0ULL;
    cur = align_up_128(cur + sizeof(V41VerifyStageBufferDesc));
    cur = align_up_128(cur + uint64_t(max_slots) * sizeof(V41VerifyStageSlotHeader));
    cur = align_up_128(cur + uint64_t(max_rows_m) * kNumLayers * kWinRowBytes);
    cur = align_up_128(cur + uint64_t(kNumKvSrcLayers) * max_rows_m * kCompRowBytes);
    cur = align_up_128(cur + uint64_t(kNumKvSrcLayers) * max_rows_m * kIdxRowBytes);
    // UP1-P11 + NP-3: standardized per-node VerifyStageBuffer layout [partial_rows, 3, 512] FP32
    const uint64_t partial_rows = std::max<uint64_t>(max_rows_m, uint64_t(max_slots) * 2ULL);
    cur = align_up_128(cur + partial_rows * kNumRatio2SrcLayers * kHeadDim * sizeof(float));
    cur = align_up_128(cur + partial_rows * kNumRatio2SrcLayers * kHeadDim * sizeof(float));
    cur = align_up_128(cur + uint64_t(max_slots) * kEngramHistoryDepth * sizeof(int64_t));
    cur = align_up_128(cur + uint64_t(max_slots) * kVerifyMaxTreeNodes * sizeof(uint16_t));
    cur = align_up_128(cur + uint64_t(max_slots) * sizeof(uint32_t));
    return cur;
}

// ============================================================================
// Option 3B v3 Graph-Colored Set 24 Interval Scratch Planner (RT2-D4-02)
// ============================================================================
const Set24BufferSlice* Set24ScratchPlan::find_slice(const std::string& name) const {
    for (const auto& s : slices) {
        if (s.name == name) return &s;
    }
    return nullptr;
}

const Set24BufferSlice* Set24ScratchPlan::find_cpu_staging_slice(const std::string& name) const {
    for (const auto& s : cpu_staging_slices) {
        if (s.name == name) return &s;
    }
    return nullptr;
}

bool Set24ScratchPlan::verify_zero_overlap(std::string* err_out) const {
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    auto check_arena = [&](const std::vector<Set24BufferSlice>& arena,
                           bool expect_cpu_written,
                           const char* arena_label) -> bool {
        const size_t n = arena.size();
        for (size_t i = 0; i < n; ++i) {
            const auto& a = arena[i];
            if (a.cpu_written != expect_cpu_written) {
                if (err_out) {
                    *err_out = std::string(arena_label) +
                               " contains slice with wrong cpu_written flag (MTLBuffer.h:28-31): " + a.name;
                }
                return false;
            }
            if ((a.offset & 255ULL) != 0ULL) {
                if (err_out) *err_out = std::string("Unaligned ") + arena_label + " slice offset: " + a.name;
                return false;
            }
            if (a.bytes > kMaxU64 - 255ULL) {
                if (err_out) *err_out = std::string(arena_label) + " slice bytes overflow: " + a.name;
                return false;
            }
            const uint64_t a_aligned = align_up_256(a.bytes);
            if (a_aligned > kMaxU64 - a.offset) {
                if (err_out) *err_out = std::string(arena_label) + " slice offset+bytes overflow: " + a.name;
                return false;
            }
            const uint64_t a_end = a.offset + a_aligned;
            for (size_t j = i + 1u; j < n; ++j) {
                const auto& b = arena[j];
                // Interfering iff both persistent or their phase bitmasks overlap
                const bool interferes = (a.persistent || b.persistent || ((a.phase_mask & b.phase_mask) != 0ULL));
                if (!interferes) continue;
                if (b.bytes > kMaxU64 - 255ULL) {
                    if (err_out) *err_out = std::string(arena_label) + " slice bytes overflow: " + b.name;
                    return false;
                }
                const uint64_t b_aligned = align_up_256(b.bytes);
                if (b_aligned > kMaxU64 - b.offset) {
                    if (err_out) *err_out = std::string(arena_label) + " slice offset+bytes overflow: " + b.name;
                    return false;
                }
                const uint64_t b_end = b.offset + b_aligned;
                if (!(a_end <= b.offset || b_end <= a.offset)) {
                    if (err_out) {
                        *err_out = std::string(arena_label) + " OVERLAP between " + a.name + " and " + b.name;
                    }
                    return false;
                }
            }
        }
        return true;
    };
    if (!check_arena(slices, false, "Set 24 GPU scratch") ||
        !check_arena(cpu_staging_slices, true, "Set 24 CPU staging")) {
        return false;
    }
    auto check_disjoint = [&](const char* na, const char* nb) -> bool {
        const Set24BufferSlice* sa = find_slice(na);
        const Set24BufferSlice* sb = find_slice(nb);
        if (!sa || !sb) return true;
        const uint64_t a_end = sa->offset + align_up_256(sa->bytes);
        const uint64_t b_end = sb->offset + align_up_256(sb->bytes);
        if (!(a_end <= sb->offset || b_end <= sa->offset)) {
            if (err_out) {
                *err_out = std::string("UP4-P5 BANNED ALIAS between ") + na + " and " + nb;
            }
            return false;
        }
        return true;
    };
    if (!check_disjoint("dspark_base_logits", "idx_scores_u16") ||
        !check_disjoint("dspark_draft_lse", "idx_scores_u16") ||
        !check_disjoint("dspark_conf_logits", "idx_scores_u16") ||
        !check_disjoint("dspark_conf_logits_ring", "idx_scores_u16") ||
        !check_disjoint("idx_prefill_ring", "verify_pool_bf")) {
        return false;
    }
    return true;
}

Set24ScratchPlan compute_set24_graph_colored_plan(
    uint32_t cap_m,
    uint32_t cap_emit,
    uint32_t n_kv_pages,
    bool split_p4_splitk,
    uint64_t p6_seq_pool_override_bytes,
    uint64_t p6_unpack_pool_override_bytes,
    bool force_p6_unpack_zero,
    uint32_t verify_stage_slots,
    uint32_t verify_stage_rows_m,
    bool wqb_after_p5,
    bool include_flowprefill_ckpt,
    FlowPrefillCheckpointTier flowprefill_tier,
    uint32_t verify_pool_rows,
    bool opt_in_act_mxfp8_tierb,
    bool mode1_active) {
    Set24ScratchPlan out{};
    out.cap_m = cap_m;
    out.cap_emit = cap_emit;
    out.n_kv_pages = n_kv_pages;
    out.idx_hist_total_bytes = kIdxHistTotalExactBytes;

    struct RawBufSpec {
        std::string name;
        uint64_t bytes;
        uint64_t mask;
        bool persistent;
        bool cpu_written;
    };

    const uint64_t all_phases = phase_range(0u, 32u);
    const bool ksdh = omlx::v41::urp::ksdh_active(mode1_active);
    const uint64_t pooled_phases = ksdh ? all_phases : phase_bit(22u);
    const uint64_t M = cap_m;
    const uint64_t cap_slots = M * 6ULL + 64ULL; // M_slots_padded = M*6 + 64
    const uint64_t cap_p6w = align_up_128(M + 128ULL);
    const uint64_t cap_p6_seq_pool = (p6_seq_pool_override_bytes > 0ULL)
        ? p6_seq_pool_override_bytes
        : 147456ULL;
    const uint64_t cap_p6_unpack_pool = force_p6_unpack_zero
        ? 0ULL
        : ((p6_unpack_pool_override_bytes > 0ULL)
               ? p6_unpack_pool_override_bytes
               : ((cap_m <= 512u) ? 0ULL : 524288ULL));
    const uint64_t cap_idx_scores = (128ULL << 20); // O3B-P1 capped <= 128 MiB, non-aliasing q_buf!
    const uint64_t verify_stage_bytes =
        compute_verify_stage_buffer_bytes(verify_stage_slots, verify_stage_rows_m);
    const uint64_t freed_ring_bytes =
        uint64_t(kFreedPagesRingSlots) *
        (align_up_128(sizeof(V41GpuFreedPagesRingHeader)) +
         align_up_128(uint64_t(kFreedPagesRingCap) * sizeof(V41FreedPageEntry)));

    out.verify_stage_bytes = verify_stage_bytes;
    out.freed_pages_ring_bytes = freed_ring_bytes;

    std::vector<RawBufSpec> specs;
    specs.reserve(160);
    auto add = [&](const char* nm, uint64_t sz, uint64_t msk, bool pers, bool cpu_wr = false) {
        if (sz == 0ULL) return;
        specs.push_back(RawBufSpec{nm, sz, msk, pers, cpu_wr});
    };

    // --- StatePool Set 24 buffers (6) ---
    add("p2.page_refcount",    uint64_t(n_kv_pages) * 4ULL,                all_phases, true);
    add("p2.topk_idx",         256ULL * 512ULL * 4ULL,                     phase_bit(21u), false);
    add("p2.candidates",       256ULL * 2048ULL * 4ULL,                    phase_bit(21u), false);
    add("p2.splitk_part_o",    128ULL * 64ULL * 512ULL * 4ULL,             phase_bit(21u), false);
    add("p2.splitk_part_m",    128ULL * 64ULL * 4ULL + 32768ULL,           all_phases, true);
    add("p2.splitk_part_l",    128ULL * 64ULL * 4ULL,                      phase_bit(21u), false);

    // --- Host-staged / persistent StepDispatcher control tables (separate CPU-written MTLBuffers per MTLBuffer.h:28-31!) ---
    add("arg_ring",            16ULL << 20,                                all_phases, true, true);
    add("step_desc_ring_x3",   uint64_t(kNumDescriptorSlots) * sizeof(StepDescriptor), all_phases, true, true);
    add("static_ops_tbl",      sizeof(StaticOpArgsTable),                  all_phases, true, true);
    add("layer_ptrs_tbl",      uint64_t(kNumLayers) * sizeof(LayerWeightPtrs), all_phases, true, true);
    add("global_ptrs_tbl",     sizeof(ModelGlobalWeightPtrs),              all_phases, true, true);
    add("state_pool_hdr",      sizeof(BatchedV41StatePool),                all_phases, true, true);
    add("ms_meta_x3",          uint64_t(kNumDescriptorSlots) * sizeof(UnifiedStepMeta), all_phases, true, true);
    add("op_idx_table",        uint64_t(kMaxDynamicOpsPerStep) * 16ULL,    all_phases, true, true);
    add("diag_receipts_x3",    uint64_t(kNumDescriptorSlots) * 128ULL,     all_phases, true, false);
    add("input_ids",           M * 4ULL,                                   all_phases, true, true);
    add("image_mask",          M * 1ULL,                                   all_phases, true, true);
    add("positions",           M * 4ULL,                                   all_phases, true, true);
    add("active_slots",        512ULL,                                     all_phases, true, true);
    add("emit_map",            M * 4ULL,                                   all_phases, true, true);
    // Note: dec_rope_* eliminated (0 B) under O3B-P0 Inline YaRN RoPE!

    // --- Core activations & mHC (Set24ScratchPlan S13, UP3-P1 / RT2-D5-02) ---
    // P-A5 role-split h4_attn_live (dead during MoE) / h4_ffn_live (dead during attn),
    // sub_out dead across Ph04..11, P-A1-slim mhc_partial (2,080 B/row transient!).
    add("embed_bf",            M * kDim * 2ULL,                            phase_range(0u, 2u), false);
    add("h4_a",                M * kHcMult * kDim * 2ULL,                  all_phases, true);
    add("pre_a",               M * kHcMult * 4ULL,                         all_phases, true);
    add("pre_b",               M * kHcMult * 4ULL,                         all_phases, true);
    add("post_a",              M * kHcMult * 4ULL,                         all_phases, true);
    add("post_b",              M * kHcMult * 4ULL,                         all_phases, true);
    add("comb_a",              M * 16ULL * 4ULL,                           all_phases, true);
    add("comb_b",              M * 16ULL * 4ULL,                           all_phases, true);
    add("mhc_pre_bf",          M * kDim * 2ULL,                            phase_bit(7u) | phase_bit(25u), false);
    add("mhc_partial",         std::max<uint64_t>({M * 20ULL * 104ULL, std::min<uint64_t>(M, 512ULL) * 40ULL * 104ULL, 64ULL * 160ULL * 104ULL}), all_phases, true); // UP6-P7 BD=128-safe dynamic sizing
    add("x_cur",               M * kDim * 2ULL,                            phase_range(7u, 11u) | phase_range(16u, 17u) | phase_range(25u, 26u), false);
    add("xq_cur",              M * kDim * 2ULL,                            phase_range(7u, 8u) | phase_range(25u, 27u), false);
    add("sub_out",             M * kDim * 2ULL,                            phase_bit(7u) | phase_range(24u, 25u) | phase_range(29u, 30u), false);

    // --- Attention & Dense (dead qr_norm deleted in NP-5; -210/-419 MB!) ---
    add("qr_raw",              M * kQLoraRank * 2ULL,                      phase_range(8u, 9u), false);
    add("kv_raw",              M * kHeadDim * 2ULL,                        phase_range(8u, 9u), false);
    add("qr_norm",             M * kQLoraRank * 2ULL,                      phase_bit(9u), false);
    add("qr_aq",               M * kQLoraRank * 2ULL,                      wqb_after_p5 ? phase_range(9u, 20u) : phase_range(9u, 19u), false);
    add("win_packed",          M * kWinRowBytes,                           phase_range(9u, 22u), false);
    // NP-7 (RT1-D2-17): Moving wq_b -> q_buf (512 MiB @ 8K) AFTER P5 (Phase 20 -> 22) removes 512 MiB
    // from Phase 18 peak clique (1.619 GiB Phase 18 w/ 214M ring)!
    // UP6-TB3 opt-in (OFF by default): causal per-32 MXFP8 q_buf (528 B/head).
    const uint64_t q_buf_bytes = opt_in_act_mxfp8_tierb
        ? std::max<uint64_t>(
              M * kNumHeads * 528ULL,
              uint64_t(std::min<uint32_t>(cap_m, 512u)) * kNumHeads * kHeadDim * 2ULL)
        : (M * kNumHeads * 2ULL * kHeadDim);
    add("q_buf",               q_buf_bytes,                                wqb_after_p5 ? phase_range(20u, 22u) : phase_range(10u, 22u), false);
    add("attn_grouped",        M * kNumHeads * kHeadDim * 2ULL,            phase_range(21u, 23u), false);
    add("wo_a_out",            M * kOGroups * kOLoraRank * 2ULL,           phase_range(23u, 24u), false);
    // NP-5: Dedicated 18.75 MiB engram_splitk (eliminates L1/L14 phase 4 collision on p4_splitk) +
    //       phase_bit(10) + 0 B sub-slice of 64 MiB p4_splitk into [0..48 MiB) pre_g + [48..64 MiB) idx_16m!
    add("engram_splitk",       19660800ULL,                                phase_bit(4u), false);
    if (split_p4_splitk) {
        // RT2-D4-02 K3 triangle breaker + NP-5 48M/16M sub-slice + NP-7 wqb_after_p5 (0 B extra!)
        add("p4_splitk_pre_g",   48ULL << 20,                              phase_bit(4u) | phase_bit(8u) | phase_bit(10u) | phase_bit(16u) | (wqb_after_p5 ? phase_bit(20u) : phase_range(18u, 19u)), false);
        add("p4_splitk_idx_16m", 16ULL << 20,                              phase_bit(10u) | phase_bit(16u), false);
        add("p4_splitk_post_g",  64ULL << 20,                              phase_range(23u, 24u) | phase_range(26u, 28u), false);
    } else {
        add("p4_splitk",         48ULL << 20,                              phase_bit(4u) | phase_bit(8u) | phase_bit(10u) | phase_bit(16u) | (wqb_after_p5 ? phase_bit(20u) : phase_range(18u, 19u)) | phase_range(23u, 24u) | phase_range(26u, 28u), false);
        add("p4_splitk_idx_16m", 16ULL << 20,                              phase_bit(10u) | phase_bit(16u), false);
    }
    add("b1_superop_scratch",  2048ULL,                                    all_phases, true);

    // --- Compressor & Indexer ---
    add("comp_kv_f32",         M * kHeadDim * 4ULL,                        phase_range(8u, 9u) | phase_range(11u, 13u), false);
    add("comp_gate_f32",       M * kHeadDim * 4ULL,                        phase_range(8u, 9u) | phase_range(11u, 12u), false);
    add("comp_pooled_f32",     M * kHeadDim * 4ULL,                        phase_range(9u, 10u) | phase_range(12u, 13u), false);
    add("comp_src_idx",        M * 4ULL,                                   phase_range(13u, 14u), false);
    add("comp_pos",            M * 4ULL,                                   phase_range(13u, 15u), false);
    add("comp_dest_slot",      M * 2ULL,                                   phase_range(14u, 15u), false);
    add("comp_dest_cidx",      M * 4ULL,                                   phase_range(14u, 15u), false);
    add("comp_latent_bf",      M * kHeadDim * 2ULL,                        phase_bit(10u) | phase_range(13u, 14u), false);
    add("comp_packed_288",     M * kCompRowBytes,                          phase_bit(10u) | phase_range(13u, 14u), false);
    add("idx_k_raw",           M * kIdxHeadDim * 2ULL,                     phase_range(14u, 15u), false);
    add("idx_k_packed_68",     M * kIdxRowBytes,                           phase_bit(8u) | phase_bit(15u), false);
    add("idx_q",               M * kIdxHeads * kIdxHeadDim * 2ULL,         phase_range(16u, 20u), false);
    add("idx_w_f32",           M * kIdxHeads * 4ULL,                       phase_range(17u, 20u), false);
    add("idx_vis",             512ULL * 4ULL,                              phase_bit(18u), false);
    add("idx_topk",            M * kIdxTopK * 4ULL,                        all_phases, true);
    add("idx_topk_compact",    M * kIdxTopK * 4ULL,                        pooled_phases, ksdh);
    // NP-2 compact ordered scores matching v41_integrated_model_exec.mm (512 KiB + 2 MiB @ M>=512)
    const uint64_t cap_sc_m = (M < 512ULL) ? M : 512ULL;
    add("idx_topk_sc_u16",     cap_sc_m * kIdxTopK * 2ULL,                 phase_bit(18u), false);
    add("idx_blocks_sc_u16",   cap_sc_m * kCandTopKBlocks * 2ULL,          all_phases, true);
    add("idx_blocks",          M * kCandTopKBlocks * 4ULL,                 all_phases, true);
    // UP4-P5: idx_scores_u16 (128 MiB) pinned unaliased in Set 24a (prevents decode-P5 GPU OOB @ B>=2, 1M!);
    // idx_prefill_ring strictly disjoint from verify_pool_bf (banned alias per RT1-UP4-D2-12 / RT1-UP4-D3-02).
    add("idx_scores_u16",      cap_idx_scores,                             all_phases, true);
    // RT2-D4-02 exact 1.00 MiB histfix (fixes 100x bloat: 80M + 20M -> 0.50M + 0.50M!)
    add("idx_split_hist",      kIdxSplitHistExactBytes,                    phase_bit(18u), false);
    add("idx_lo_hists",        kIdxLoHistsExactBytes,                      phase_bit(18u), false);
    add("idx_meta",            512ULL * 16ULL,                             phase_bit(18u), false);
    // NP-2 SLC-optimal 214 MiB P5 ring + NP-7 wqb_after_p5
    add("idx_prefill_ring",    omlx::v41::p5::kP5PrefillRingDefaultBytes, all_phases, true);

    // --- P6 CSA2 ---
    add("p6_seq_win",          cap_p6w * kWinRowBytes,                     phase_bit(22u), false);
    add("p6_seq_pool",         cap_p6_seq_pool,                            pooled_phases, ksdh);
    add("p6_unpack_loc",       cap_p6w * 1024ULL,                          phase_bit(22u), false);
    add("p6_unpack_pool",      cap_p6_unpack_pool,                         pooled_phases, ksdh);

    // --- Engram (cross-layer persistent L1 & L14 buffers: MUST NOT alias Phases 7..30 transients!) ---
    add("engram_rows_bf[0]",   M * kEngramWkvIn * 2ULL,                    all_phases, true);
    add("engram_rows_bf[1]",   M * kEngramWkvIn * 2ULL,                    all_phases, true);
    add("engram_row_ids[0]",   M * kEngramTotalHeads * 4ULL,               all_phases, true);
    add("engram_row_ids[1]",   M * kEngramTotalHeads * 4ULL,               all_phases, true);
    // Sync-ECF4-only L1/L14 hoist (UP2-P9: NEVER hoist under NP-10 q_eng or async Engram SSD!)
    add("engram_rows_aq",      M * kEngramWkvIn * 2ULL,                    phase_range(3u, 4u), false);
    add("engram_kv",           M * kEngramWkvOut * 2ULL,                   phase_range(4u, 5u), false);
    // UP3-P9 (RT2-D3-14): FP32 [2, 2, M, 32] m-indexed chunk RoPE table (2/4 MiB)
    add("wqb_rope_chunk_tbl",  4ULL * M * 32ULL * 4ULL,                    all_phases, true);

    // --- Gate, Shared FFN & P3 MoE ---
    add("gate_logits",         M * kNumExperts * 4ULL,                     phase_bit(26u), false);
    add("gate_done_cnt",       uint64_t(kNumLayers) * 128ULL,              all_phases, true);
    add("gate_topk_idx",       M * kTopK * 4ULL,                           phase_range(26u, 27u), false);
    add("gate_topk_wt",        M * kTopK * 4ULL,                           phase_range(26u, 27u) | phase_bit(29u), false);
    add("gate_f2b_done",       4096ULL,                                    all_phases, true);
    add("shared_mid",          M * kMoeInter * 2ULL,                       phase_range(26u, 28u), false);
    add("shared_out",          M * kDim * 2ULL,                            phase_range(27u, 29u), false);
    add("moe_x_sorted",        cap_slots * kDim * 2ULL,                    phase_bit(27u), false);
    add("moe_hq",              cap_slots * kMoeInter * 2ULL,               phase_range(27u, 28u), false);
    // S-0030#2: W2/combine shaders unconditionally write full BF16 rows (cap_slots * kDim * 2)
    (void)opt_in_act_mxfp8_tierb;
    const uint64_t moe_y_sorted_bytes = cap_slots * kDim * 2ULL;
    add("moe_y_sorted",        moe_y_sorted_bytes,                         phase_range(28u, 29u), false);
    add("moe_counts",          kNumExperts * 4ULL,                         phase_range(27u, 29u), false);
    add("moe_offsets",         (kNumExperts + 1u) * 4ULL,                  phase_range(27u, 29u), false);
    add("moe_cursor",          kNumExperts * 4ULL,                         phase_range(27u, 29u), false);
    add("moe_tok_sorted",      M * kTopK * 4ULL,                           phase_range(27u, 29u), false);
    add("moe_rw_sorted",       M * kTopK * 4ULL,                           phase_range(27u, 29u), false);
    add("moe_inv_order",       M * kTopK * 4ULL,                           phase_range(27u, 29u), false);
    add("moe_counts_32",       uint64_t(kP3Counts32Bytes), all_phases, true);
    add("moe_ext_tiles",       uint64_t(kP3ExtNumTilePools) * kP3MaxTilesPerBucket * sizeof(TileDesc), phase_range(27u, 28u), false);
    add("moe_ext_ind",         uint64_t(kP3ExtNumIndirectSlots) * kP3IndirectStrideU32 * 4ULL, phase_range(27u, 28u), false);
    add("moe_tiles_bucket",    uint64_t(kP3NumBuckets) * kP3MaxTilesPerBucket * sizeof(TileDesc), phase_range(27u, 28u), false);
    add("moe_indirect_args",   uint64_t(kP3IndAllocBytes), phase_range(27u, 28u), false);
    add("moe_tg_counts_u16",   384ULL * 32ULL * 2ULL,                      phase_range(27u, 28u), false);
    add("moe_ovf_flag",        16ULL,                                      phase_range(27u, 28u), false);
    add("moe_b1_out_routed",   kDim * 4ULL,                                phase_range(27u, 29u), false);
    add("moe_b1_sh_g",         2ULL * kMoeInter * 4ULL,                    phase_range(26u, 27u), false);
    add("moe_b1_sh_u",         2ULL * kMoeInter * 4ULL,                    phase_range(26u, 27u), false);
    add("moe_b1_sh_w2",        2ULL * kDim * 4ULL,                         phase_range(27u, 28u), false);

    // --- Final head, DSpark tap, VerifyStageBuffer, FreedPagesRing, & 3-slot Readout (persistent_step) ---
    add("final_h_bf",          M * kDim * 2ULL,                            all_phases, true);
    add("logits_fp32",         uint64_t(cap_emit) * kVocabSize * 4ULL,     all_phases, true);
    add("dspark_capture",      uint64_t(verify_stage_rows_m) * 3ULL * kDim * 2ULL, all_phases, true);
    add("VerifyStageBuffer",   verify_stage_bytes,                         all_phases, true);
    add("gpu_freed_pages_ring",freed_ring_bytes,                           all_phases, true);
    add("o3b_p3_out_ring_x3",  uint64_t(kNumDescriptorSlots) * sizeof(V41CycleReadout), all_phases, true);
    if (include_flowprefill_ckpt) {
        add("flowprefill_ckpt_dedicated",
            compute_flowprefill_checkpoint_bytes(cap_m, flowprefill_tier, 256u),
            all_phases, true);
    }

    // --- NP-3 RT1-D3-08 Sync: ALL 43 previously omitted exec.mm buffers + ZKC persistent pinning ---
    // Group A (2): verify_raw_{kv,gate} (exec.mm:595-596) -- persistent until save_verify_state copy
    const uint64_t v_cap_m = uint64_t(verify_stage_rows_m);
    const uint64_t v_max_b = uint64_t(verify_stage_slots);
    const uint64_t v_pool_rows = uint64_t(verify_pool_rows > 0u ? verify_pool_rows : kDefaultVerifyPoolRows);
    const uint64_t v_uidx_rows = std::max<uint64_t>(v_pool_rows, uint64_t(kDefaultVerifyUnionIdxRows));
    const uint64_t v_win_stride = uint64_t(kWinSize + kVerifyMaxTreeNodes); // 192
    const uint64_t v_meta_m = uint64_t(kVerifyMetaCapM);
    const uint64_t n_head_blks = (uint64_t(kVocabSize) + 63ULL) / 64ULL; // 2,020

    add("verify_raw_kv",          uint64_t(kNumRatio2SrcLayers) * v_cap_m * kHeadDim * sizeof(float), all_phases, true);
    add("verify_raw_gate",        uint64_t(kNumRatio2SrcLayers) * v_cap_m * kHeadDim * sizeof(float), all_phases, true);

    // Group B (15): verify_* buffers (exec.mm:603-615)
    //   11 cross-layer ZKC buffers strictly pinned persistent=true across all_phases!
    //   verify_union_idx kept unshrunk (>= 512 KiB) so ZKC-A stays active even under 32 MiB 2-MBs!
    //   4 transient p21..22 buffers (verify_union_qmask, verify_scratch_k/m, verify_vis_per_q) colored cleanly.
    add("verify_union_idx",       v_uidx_rows * sizeof(int32_t),                               all_phases, true);
    add("verify_union_qmask",     v_uidx_rows * sizeof(uint64_t),                              phase_range(21u, 22u), false);
    add("verify_union_cnt",       2ULL * v_max_b * sizeof(uint32_t),                           all_phases, true);
    add("verify_scratch_k",       2ULL * v_uidx_rows * sizeof(int32_t),                        phase_range(21u, 22u), false);
    add("verify_scratch_m",       2ULL * v_uidx_rows * sizeof(uint64_t),                       phase_range(21u, 22u), false);
    add("verify_win_bf",          v_max_b * v_win_stride * kHeadDim * sizeof(uint16_t),        all_phases, true);
    add("verify_pool_bf",         v_pool_rows * kHeadDim * sizeof(uint16_t),                   all_phases, true);
    add("verify_topk_u32",        v_meta_m * kIdxTopK * sizeof(uint32_t),                      all_phases, true);
    add("verify_tree_mask_u64",   v_meta_m * sizeof(uint64_t),                                 all_phases, true);
    add("verify_tree_depth_u16",  v_meta_m * sizeof(uint16_t),                                 all_phases, true);
    add("verify_seq_offsets",     uint64_t(kMaxBatch + 1u) * sizeof(uint32_t),                 all_phases, true);
    add("verify_seq_lens",        uint64_t(kMaxBatch) * sizeof(uint32_t),                      all_phases, true);
    add("verify_vis_per_q",       v_meta_m * sizeof(int32_t),                                  phase_range(21u, 22u), false);
    add("verify_union_base",      uint64_t(kVerifyZkcMaxMicrobatches + 1u) * uint64_t(kVerifyZkcBaseStride) * sizeof(uint32_t), all_phases, true);
    add("verify_zkc_ind",         align_up_256(uint64_t(kVerifyZkcIndSlots) * 3ULL * sizeof(uint32_t)), all_phases, true);

    // Group C (6): head_{blk_*, out_*} fused SplitZip-12b argmax+LSE buffers (exec.mm:630-635)
    add("head_blk_max_val",       v_cap_m * n_head_blks * sizeof(float),                       phase_bit(31u), false);
    add("head_blk_max_idx",       v_cap_m * n_head_blks * sizeof(uint32_t),                    phase_bit(31u), false);
    add("head_blk_sum_exp",       v_cap_m * n_head_blks * sizeof(float),                       phase_bit(31u), false);
    add("head_out_tok",           v_cap_m * sizeof(uint32_t),                                  all_phases, true);
    add("head_out_max",           v_cap_m * sizeof(float),                                     all_phases, true);
    add("head_out_lse",           v_cap_m * sizeof(float),                                     all_phases, true);
    // NP-6 / W10-01: 11 T=0 int4b K=32 shortlist scratch buffers
    add("t0_qa_i8",               256ULL * kDim * sizeof(int8_t),                              phase_bit(31u), false);
    add("t0_sa_kmaj",             160ULL * 256ULL * sizeof(float),                             phase_bit(31u), false);
    add("t0_sx_rmaj",             256ULL * 192ULL * sizeof(uint16_t),                          phase_bit(31u), false);
    add("t0_tile_top_val",        256ULL * n_head_blks * 5ULL * sizeof(float),                 phase_bit(31u), false);
    add("t0_tile_top_idx",        256ULL * n_head_blks * 4ULL * sizeof(uint32_t),              phase_bit(31u), false);
    add("t0_cand_ids",            256ULL * 32ULL * sizeof(uint32_t),                           phase_bit(31u), false);
    add("t0_cand_logits",         256ULL * 32ULL * sizeof(float),                              phase_bit(31u), false);
    add("t0_margin_out",          256ULL * sizeof(float),                                      phase_bit(31u), false);
    add("t0_margin_fail",         256ULL * sizeof(uint32_t),                                   phase_bit(31u), false);
    add("t0_fail_row_ids",        256ULL * sizeof(uint32_t),                                   phase_bit(31u), false);
    add("t0_fail_ind_args",       6ULL * sizeof(uint32_t),                                     phase_bit(31u), false);

    // Group D (20): ALL 20 dspark_* buffers (exec.mm:638-660, incl. the 7 missed by RT1 w03!)
    add("dspark_seed_toks",       v_max_b * sizeof(int32_t),                                   all_phases, true);
    add("dspark_draft_toks",      v_max_b * 8ULL * sizeof(int32_t),                            all_phases, true);
    add("dspark_draft_lse",       v_max_b * 8ULL * sizeof(float),                              all_phases, true);
    add("dspark_draft_logp",      v_max_b * 8ULL * sizeof(float),                              all_phases, true);
    add("dspark_mk_embed_hist",   v_max_b * 8ULL * kP9DsparkMarkovRank * sizeof(uint16_t),     all_phases, true);
    add("dspark_conf_logits",     uint64_t(kDsparkConfLogitsRingSlots) * kDsparkConfLogitsSlotBytes, all_phases, true);
    add("dspark_conf_probs",      v_max_b * kDsparkConfLogitsMaxK * sizeof(float),             all_phases, true);
    const uint64_t v_base_logits_rows = ((v_max_b * uint64_t(kDraftMaxNeural)) + 63ULL) & ~63ULL;
    add("dspark_base_logits",     v_base_logits_rows * kVocabSize * sizeof(float),           all_phases, true);
    add("dspark_draft_kv",        uint64_t(kDsparkMaxTokensTn) * kHeadDim * sizeof(uint16_t),  all_phases, true);
    add("dspark_main_in",         v_cap_m * 3ULL * kDim * sizeof(uint16_t),                    all_phases, true);
    add("dspark_main_x",          v_cap_m * kDim * sizeof(uint16_t),                           all_phases, true);
    add("dspark_main_kv",         uint64_t(kDsparkNumLayers) * v_cap_m * kHeadDim * sizeof(uint16_t), all_phases, true);
    add("dspark_row_offsets",     (v_max_b + 1ULL) * sizeof(uint32_t),                         all_phases, true);
    add("dspark_acc_src_mrow",    v_cap_m * sizeof(uint32_t),                                  all_phases, true);
    add("dspark_draft_tok_ids",   v_max_b * kDraftMaxNeural * sizeof(int32_t),                 all_phases, true);
    add("dspark_draft_row_offs",  (v_max_b + 1ULL) * sizeof(uint32_t),                         all_phases, true);
    add("dspark_tok_to_batch",    uint64_t(kDsparkMaxTokensTn) * sizeof(uint16_t),             all_phases, true);
    add("dspark_tok_pos",         uint64_t(kDsparkMaxTokensTn) * sizeof(int32_t),              all_phases, true);
    add("dspark_h_pre_bf",        uint64_t(kDsparkMaxTokensTn) * kDim * sizeof(uint16_t),      all_phases, true);
    add("dspark_h_norm_bf",       uint64_t(kDsparkMaxTokensTn) * kDim * sizeof(uint16_t),      all_phases, true);

    // Partition ALL cpu_written slices into a separate CPU-staging plan completely disjoint
    // from the flat GPU-written scratch slab (MTLBuffer.h:28-31)!
    std::vector<RawBufSpec> cpu_bufs;
    std::vector<RawBufSpec> pers_bufs;
    std::vector<RawBufSpec> trans_bufs;
    for (const auto& s : specs) {
        if (s.cpu_written) {
            cpu_bufs.push_back(s);
        } else {
            out.raw_bytes += s.bytes;
            if (s.persistent) pers_bufs.push_back(s);
            else trans_bufs.push_back(s);
        }
    }

    uint64_t cpu_cursor = 0ULL;
    out.cpu_staging_slices.reserve(cpu_bufs.size());
    for (const auto& c : cpu_bufs) {
        out.cpu_staging_slices.push_back(Set24BufferSlice{c.name, cpu_cursor, c.bytes, c.mask, c.persistent, true});
        cpu_cursor += align_up_256(c.bytes);
    }
    out.cpu_staging_bytes = cpu_cursor;

    // Place GPU-written persistent buffers sequentially at 256B alignment (zero cpu_written slices!)
    uint64_t pers_cursor = 0ULL;
    out.slices.reserve(pers_bufs.size() + trans_bufs.size());
    for (const auto& p : pers_bufs) {
        out.slices.push_back(Set24BufferSlice{p.name, pers_cursor, p.bytes, p.mask, true, false});
        pers_cursor += align_up_256(p.bytes);
    }
    out.persistent_bytes = pers_cursor;

    // Exact per-phase clique lower bound on transient buffers
    uint64_t clique_lb = 0ULL;
    for (uint32_t ph = 0u; ph <= 32u; ++ph) {
        uint64_t sum = 0ULL;
        const uint64_t bit = phase_bit(ph);
        for (const auto& t : trans_bufs) {
            if ((t.mask & bit) != 0ULL) sum += align_up_256(t.bytes);
        }
        if (sum > clique_lb) clique_lb = sum;
    }
    out.transient_clique_lb_bytes = clique_lb;

    // Build transient interference graph
    const size_t nt = trans_bufs.size();
    std::vector<std::vector<size_t>> adj(nt);
    for (size_t i = 0; i < nt; ++i) {
        for (size_t j = i + 1u; j < nt; ++j) {
            if ((trans_bufs[i].mask & trans_bufs[j].mask) != 0ULL) {
                adj[i].push_back(j);
                adj[j].push_back(i);
            }
        }
    }

    auto min_phase = [](uint64_t m) -> uint32_t {
        for (uint32_t p = 0u; p <= 32u; ++p) if (m & phase_bit(p)) return p;
        return 33u;
    };
    auto span_phase = [&](uint64_t m) -> uint32_t {
        uint32_t lo = 33u, hi = 0u;
        for (uint32_t p = 0u; p <= 32u; ++p) {
            if (m & phase_bit(p)) {
                if (p < lo) lo = p;
                if (p > hi) hi = p;
            }
        }
        return (lo <= hi) ? (hi - lo) : 0u;
    };

    std::vector<size_t> base_idx(nt);
    std::iota(base_idx.begin(), base_idx.end(), size_t(0));
    struct OrdDef {
        const char* name;
        std::vector<size_t> order;
    };
    std::vector<OrdDef> orders;
    {
        auto o1 = base_idx;
        std::sort(o1.begin(), o1.end(), [&](size_t a, size_t b) {
            if (trans_bufs[a].bytes != trans_bufs[b].bytes) return trans_bufs[a].bytes > trans_bufs[b].bytes;
            if (adj[a].size() != adj[b].size()) return adj[a].size() > adj[b].size();
            return a < b;
        });
        orders.push_back({"size_desc", std::move(o1)});

        auto o2 = base_idx;
        std::sort(o2.begin(), o2.end(), [&](size_t a, size_t b) {
            const uint64_t sa = trans_bufs[a].bytes * std::max<size_t>(1u, adj[a].size());
            const uint64_t sb = trans_bufs[b].bytes * std::max<size_t>(1u, adj[b].size());
            if (sa != sb) return sa > sb;
            if (trans_bufs[a].bytes != trans_bufs[b].bytes) return trans_bufs[a].bytes > trans_bufs[b].bytes;
            return a < b;
        });
        orders.push_back({"size_x_deg", std::move(o2)});

        auto o3 = base_idx;
        std::sort(o3.begin(), o3.end(), [&](size_t a, size_t b) {
            const uint32_t spa = span_phase(trans_bufs[a].mask), spb = span_phase(trans_bufs[b].mask);
            if (spa != spb) return spa > spb;
            if (trans_bufs[a].bytes != trans_bufs[b].bytes) return trans_bufs[a].bytes > trans_bufs[b].bytes;
            return a < b;
        });
        orders.push_back({"span_then_size", std::move(o3)});

        auto o4 = base_idx;
        std::sort(o4.begin(), o4.end(), [&](size_t a, size_t b) {
            const uint32_t ma = min_phase(trans_bufs[a].mask), mb = min_phase(trans_bufs[b].mask);
            if (ma != mb) return ma < mb;
            if (trans_bufs[a].bytes != trans_bufs[b].bytes) return trans_bufs[a].bytes > trans_bufs[b].bytes;
            return a < b;
        });
        orders.push_back({"start_then_size", std::move(o4)});

        auto o5 = base_idx;
        std::sort(o5.begin(), o5.end(), [&](size_t a, size_t b) {
            if (adj[a].size() != adj[b].size()) return adj[a].size() > adj[b].size();
            if (trans_bufs[a].bytes != trans_bufs[b].bytes) return trans_bufs[a].bytes > trans_bufs[b].bytes;
            return a < b;
        });
        orders.push_back({"deg_then_size", std::move(o5)});
    }

    // UP6-P12: Truly prime, odd, pairwise-coprime 256 B-aligned 2D skews mod 64 KiB (0xFFFF)
    // for conflict-prone Set 24 2D slices:
    //   q_buf        -> 211 * 256 = 0x0D300 (mod 4K = 0x300)
    //   attn_grouped -> 199 * 256 = 0x0C700 (mod 4K = 0x700)
    //   wo_a_out     -> 157 * 256 = 0x09D00 (mod 4K = 0xD00)
    // Total worst-case skew overhead <= 3 * 65,280 B = 0.187 MiB (within UP-6 v3 +0.118..0.398 MiB budget!).
    auto prime_skew_for_slice = [](const std::string& name) -> uint64_t {
        if (name == "q_buf")        return 211ULL * 256ULL; // 0x0D300
        if (name == "attn_grouped") return 199ULL * 256ULL; // 0x0C700
        if (name == "wo_a_out")     return 157ULL * 256ULL; // 0x09D00
        return 0ULL;
    };

    const uint64_t union_base = pers_cursor;
    auto apply_skew_mod64k = [union_base](uint64_t off, uint64_t target_skew) -> uint64_t {
        if (target_skew == 0ULL) return off;
        const uint64_t r = (union_base + off) & 0xFFFFULL;
        return off + ((r <= target_skew) ? (target_skew - r) : ((1ULL << 16) - r + target_skew));
    };

    auto run_pack_skewed = [&](const std::vector<size_t>& order, bool best_fit,
                               std::vector<uint64_t>& offs_out) -> uint64_t {
        std::vector<bool> placed(nt, false);
        offs_out.assign(nt, 0ULL);
        uint64_t peak = 0ULL;
        std::vector<std::pair<uint64_t, uint64_t>> forb;
        std::vector<std::pair<uint64_t, uint64_t>> merged;
        for (size_t i : order) {
            const uint64_t sz = align_up_256(trans_bufs[i].bytes);
            const uint64_t target_skew = prime_skew_for_slice(trans_bufs[i].name);
            forb.clear();
            for (size_t nb : adj[i]) {
                if (placed[nb]) {
                    forb.emplace_back(offs_out[nb], offs_out[nb] + align_up_256(trans_bufs[nb].bytes));
                }
            }
            std::sort(forb.begin(), forb.end());
            merged.clear();
            for (const auto& iv : forb) {
                if (!merged.empty() && iv.first <= merged.back().second) {
                    merged.back().second = std::max(merged.back().second, iv.second);
                } else {
                    merged.push_back(iv);
                }
            }
            uint64_t chosen = 0ULL;
            uint64_t best_waste = ~uint64_t(0ULL);
            bool found_gap = false;
            uint64_t cur = 0ULL;
            for (const auto& iv : merged) {
                const uint64_t cand = apply_skew_mod64k(cur, target_skew);
                if (iv.first >= cand + sz) {
                    const uint64_t waste = (iv.first - cand) - sz;
                    if (!best_fit) {
                        chosen = cand;
                        found_gap = true;
                        break;
                    }
                    if (!found_gap || waste < best_waste || (waste == best_waste && cand < chosen)) {
                        best_waste = waste;
                        chosen = cand;
                        found_gap = true;
                    }
                }
                cur = std::max(cur, iv.second);
            }
            if (!found_gap) {
                chosen = apply_skew_mod64k(cur, target_skew);
            }
            offs_out[i] = chosen;
            placed[i] = true;
            peak = std::max(peak, chosen + sz);
        }
        return peak;
    };

    uint64_t best_peak = ~uint64_t(0ULL);
    std::vector<uint64_t> best_offs;
    std::string best_algo;
    for (const auto& od : orders) {
        for (int bf = 0; bf <= 1; ++bf) {
            std::vector<uint64_t> cur_offs;
            const uint64_t pk = run_pack_skewed(od.order, bf == 1, cur_offs);
            if (pk < best_peak) {
                best_peak = pk;
                best_offs = std::move(cur_offs);
                best_algo = std::string(od.name) + (bf ? "+best_fit" : "+first_fit") + "+prime_skew";
            }
        }
    }

    for (size_t i = 0; i < nt; ++i) {
        out.slices.push_back(Set24BufferSlice{
            trans_bufs[i].name, union_base + best_offs[i], trans_bufs[i].bytes, trans_bufs[i].mask, false, false});
    }

    out.colored_union_bytes = best_peak;
    out.total_colored_bytes = pers_cursor + best_peak;
    out.best_algorithm = best_algo;
    out.zero_overlap_verified = out.verify_zero_overlap();
    out.ok = out.zero_overlap_verified;
    return out;
}

} // namespace v41
