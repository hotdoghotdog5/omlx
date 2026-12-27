// SPDX-License-Identifier: MIT
// UP1-P05 Track O: Union-Ranked Pool (URP) MTL4 dispatcher.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "o56_urp_dispatch.h"

#include "csa2_w0p2v3_dispatch.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string_view>
#include <utility>

namespace omlx::v41::urp {

static_assert(kO56CapRows == kP6LongContextThreshold, "URP pool cap must match the compact-attention row limit");

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kBitmapHalfBytes = uint64_t(kO56MaxPages) * 16u;
constexpr uint64_t kTopkRowBytes = uint64_t(kIdxTopK) * 4u;
constexpr uint32_t kStatusSlots = kNumDescriptorSlots * kMaxGroupsPerCommandBuffer;

bool fail(std::string* error, std::string message) {
    if (error != nullptr) {
        *error = "o56_urp: " + std::move(message);
    }
    return false;
}

std::string describe(NSError* error) {
    return error != nil ? std::string(error.localizedDescription.UTF8String) : std::string("unknown error");
}

// Libraries compiled from a source string have no include path, so quoted includes are inlined here, once each.
bool append_source(const fs::path& file, const fs::path& include_dir, std::set<fs::path>& seen, std::string& out,
                   std::string* error) {
    if (!seen.insert(fs::weakly_canonical(file)).second) {
        return true;
    }
    std::ifstream in(file);
    if (!in) {
        return fail(error, "cannot read " + file.string());
    }
    constexpr std::string_view kInclude = "#include \"";
    std::string line;
    while (std::getline(in, line)) {
        if (line.starts_with("#pragma once")) {
            continue;
        }
        if (line.starts_with(kInclude)) {
            const size_t end = line.find('"', kInclude.size());
            if (end == std::string::npos) {
                return fail(error, "malformed include in " + file.string());
            }
            const std::string name = line.substr(kInclude.size(), end - kInclude.size());
            const fs::path sibling = file.parent_path() / name;
            if (!append_source(fs::exists(sibling) ? sibling : include_dir / name, include_dir, seen, out, error)) {
                return false;
            }
            continue;
        }
        out += line;
        out += '\n';
    }
    return true;
}

} // namespace

struct O56UrpDispatcher::Impl {
    id<MTLComputePipelineState> clear = nil;
    id<MTLComputePipelineState> mark = nil;
    id<MTLComputePipelineState> rank = nil;
    id<MTLComputePipelineState> remap = nil;
    id<MTLComputePipelineState> decode = nil;
    id<MTL4ArgumentTable> table = nil;

    id<MTLBuffer> args_buf = nil;       // O56UrpArgs   [kStatusSlots]
    id<MTLBuffer> status_buf = nil;     // O56UrpStatus [kStatusSlots]
    id<MTLBuffer> bitmap_buf = nil;     // two halves: one in use, the other being cleared for the next group
    id<MTLBuffer> rank_buf = nil;
    id<MTLBuffer> work_words_buf = nil;
    id<MTLBuffer> remap_buf = nil;
    id<MTLBuffer> pool_buf = nil;

    uint32_t cap_rows = 0;
    uint32_t max_query_rows = 0;
    uint32_t bitmap_half = 0;
    bool bitmaps_clean = false;

    bool build_pipelines(id<MTLDevice> device, const std::string& native_root, std::string* error);
    bool allocate(id<MTLDevice> device, const O56UrpConfig& config, std::string* error);
    bool validate(uint32_t cb_slot, uint32_t group_idx, const O56UrpGroup& g, std::string* error) const;
};

bool O56UrpDispatcher::Impl::build_pipelines(id<MTLDevice> device, const std::string& native_root,
                                             std::string* error) {
    const fs::path root(native_root);
    std::string source;
    std::set<fs::path> seen;
    if (!append_source(root / "shaders" / "o56_urp_union_rank_pool.metal", root / "include", seen, source, error)) {
        return false;
    }

    NSError* err = nil;
    id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    if (compiler == nil) {
        return fail(error, "MTL4Compiler: " + describe(err));
    }

    MTLCompileOptions* options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion4_1;
    options.mathMode = MTLMathModeSafe;
    MTL4LibraryDescriptor* library_desc = [MTL4LibraryDescriptor new];
    library_desc.name = @"o56_urp_union_rank_pool";
    library_desc.source = [NSString stringWithUTF8String:source.c_str()];
    library_desc.options = options;
    id<MTLLibrary> library = [compiler newLibraryWithDescriptor:library_desc error:&err];
    if (library == nil) {
        return fail(error, "library: " + describe(err));
    }

    const auto build = [&](NSString* name, uint32_t threads, id<MTLComputePipelineState> __strong& out) {
        MTL4LibraryFunctionDescriptor* function = [MTL4LibraryFunctionDescriptor new];
        function.name = name;
        function.library = library;
        MTL4ComputePipelineDescriptor* desc = [MTL4ComputePipelineDescriptor new];
        desc.label = name;
        desc.computeFunctionDescriptor = function;
        desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        desc.maxTotalThreadsPerThreadgroup = threads;
        desc.requiredThreadsPerThreadgroup = MTLSizeMake(threads, 1, 1);
        NSError* pso_err = nil;
        out = [compiler newComputePipelineStateWithDescriptor:desc compilerTaskOptions:nil error:&pso_err];
        if (out == nil) {
            return fail(error, std::string(name.UTF8String) + ": " + describe(pso_err));
        }
        if (out.threadExecutionWidth != kO56SimdWidth || out.maxTotalThreadsPerThreadgroup < threads) {
            return fail(error, std::string(name.UTF8String) + ": unsupported SIMD width or threadgroup size");
        }
        return true;
    };
    if (!build(@"o56_urp_clear_bitmap", kO56ClearThreads, clear) ||
        !build(@"o56_urp_mark_union", kO56RowThreads, mark) ||
        !build(@"o56_urp_rank_256p", kO56RankThreads, rank) ||
        !build(@"o56_urp_remap_topk", kO56RowThreads, remap) ||
        !build(@"o56_urp_decode_union_bf16", kO56DecodeThreads, decode)) {
        return false;
    }
    if (rank.staticThreadgroupMemoryLength > kO56RankTgMemMax) {
        return fail(error, "o56_urp_rank_256p exceeds its threadgroup-memory budget");
    }

    MTL4ArgumentTableDescriptor* table_desc = [MTL4ArgumentTableDescriptor new];
    table_desc.maxBufferBindCount = kO56BufCount;
    table = [device newArgumentTableWithDescriptor:table_desc error:&err];
    return table != nil || fail(error, "argument table: " + describe(err));
}

bool O56UrpDispatcher::Impl::allocate(id<MTLDevice> device, const O56UrpConfig& config, std::string* error) {
    const MTLResourceOptions scratch =
        (config.host_visible_scratch ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate) |
        MTLResourceHazardTrackingModeUntracked;
    const MTLResourceOptions shared = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    const auto make = [&](NSString* label, uint64_t bytes, MTLResourceOptions mode, id<MTLBuffer> __strong& out) {
        out = [device newBufferWithLength:bytes options:mode];
        if (out == nil) {
            return fail(error, "allocation failed: " + std::string(label.UTF8String));
        }
        out.label = label;
        return true;
    };
    cap_rows = config.cap_rows;
    max_query_rows = config.max_query_rows;
    return make(@"o56_urp_args", kStatusSlots * sizeof(O56UrpArgs), shared, args_buf) &&
           make(@"o56_urp_status", kStatusSlots * sizeof(O56UrpStatus), shared, status_buf) &&
           make(@"o56_urp_bitmap", 2u * kBitmapHalfBytes, scratch, bitmap_buf) &&
           make(@"o56_urp_rank", (uint64_t(kO56MaxPages) + 1u) * 4u, scratch, rank_buf) &&
           make(@"o56_urp_work_words", uint64_t(kO56MaxWorkWords) * 4u, scratch, work_words_buf) &&
           make(@"o56_urp_remap", max_query_rows * kTopkRowBytes, scratch, remap_buf) &&
           make(@"o56_urp_pool", uint64_t(cap_rows) * kO56PoolRowBytes, scratch, pool_buf);
}

bool O56UrpDispatcher::Impl::validate(uint32_t cb_slot, uint32_t group_idx, const O56UrpGroup& g,
                                      std::string* error) const {
    if (cb_slot >= kNumDescriptorSlots || group_idx >= kMaxGroupsPerCommandBuffer) {
        return fail(error, "cb_slot or group_idx out of range");
    }
    if (g.topk_gpu_addr == 0 || g.topk_gpu_addr % 16u != 0 || g.page_table_gpu_addr == 0) {
        return fail(error, "topk or page table address missing or misaligned");
    }
    if (g.kv_slab_gpu_addrs == nullptr || g.num_kv_slabs == 0 || g.num_kv_slabs > kO56MaxKvSlabs) {
        return fail(error, "KV slab count must be 1..16");
    }
    if (g.M == 0 || g.M > max_query_rows) {
        return fail(error, "M must be 1..max_query_rows");
    }
    if (g.num_pooled == 0 || g.num_pooled > kO56MaxPages * kPageRows) {
        return fail(error, "num_pooled must be 1..2,097,152");
    }
    if (g.idx_src_idx >= kNumIdxSrcLayers || g.slot_id >= kMaxBatch || g.slab_shift >= 32u ||
        g.n_kv_pages_cap == 0) {
        return fail(error, "idx_src_idx, slot_id, slab_shift or n_kv_pages_cap out of range");
    }
    if (g.ratio != (kv_src_idx_for_idx_src(g.idx_src_idx) < kNumRatio2SrcLayers ? 2u : 1u)) {
        return fail(error, "ratio does not match the KV source layer");
    }
    return true;
}

O56UrpDispatcher::O56UrpDispatcher(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
O56UrpDispatcher::~O56UrpDispatcher() = default;

std::unique_ptr<O56UrpDispatcher> O56UrpDispatcher::create(id<MTLDevice> device, const O56UrpConfig& config,
                                                           std::string* error) {
    if (device == nil || ![device supportsFamily:MTLGPUFamilyMetal4]) {
        fail(error, "a Metal 4 device is required");
        return nullptr;
    }
    if (config.cap_rows == 0 || config.cap_rows > kO56CapRows || config.max_query_rows == 0 ||
        config.max_query_rows > kMaxPrefillChunk) {
        fail(error, "cap_rows must be 1..262,144 and max_query_rows 1..8,192");
        return nullptr;
    }
    auto impl = std::make_unique<Impl>();
    if (!impl->build_pipelines(device, config.native_root, error) || !impl->allocate(device, config, error)) {
        return nullptr;
    }
    return std::unique_ptr<O56UrpDispatcher>(new O56UrpDispatcher(std::move(impl)));
}

bool O56UrpDispatcher::accepts(uint32_t cb_slot, uint32_t group_idx, const O56UrpGroup& group) const {
    return worst_case_union_rows(group.M, group.num_pooled) <= impl_->cap_rows &&
           impl_->validate(cb_slot, group_idx, group, nullptr);
}

bool O56UrpDispatcher::encode_urp_mtl4(id<MTL4ComputeCommandEncoder> encoder, uint32_t cb_slot, uint32_t group_idx,
                                       const O56UrpGroup& group, O56UrpOutputs* outputs, std::string* error) {
    Impl& s = *impl_;
    if (encoder == nil || outputs == nullptr) {
        return fail(error, "encoder and outputs are required");
    }
    if (!s.validate(cb_slot, group_idx, group, error)) {
        return false;
    }

    const uint32_t slot = cb_slot * kMaxGroupsPerCommandBuffer + group_idx;
    const uint64_t args_addr = s.args_buf.gpuAddress + slot * sizeof(O56UrpArgs);
    const uint64_t status_addr = s.status_buf.gpuAddress + slot * sizeof(O56UrpStatus);
    const uint64_t bitmap_now = s.bitmap_buf.gpuAddress + s.bitmap_half * kBitmapHalfBytes;
    const uint64_t bitmap_next = s.bitmap_buf.gpuAddress + (s.bitmap_half ^ 1u) * kBitmapHalfBytes;

    O56UrpArgs args{};
    args.topk_ptr = group.topk_gpu_addr + group.q_off * kTopkRowBytes;
    args.bitmap_ptr = bitmap_now;
    args.rank_ptr = s.rank_buf.gpuAddress;
    args.remap_ptr = s.remap_buf.gpuAddress;
    args.pool_bf_ptr = s.pool_buf.gpuAddress;
    args.status_ptr = status_addr;
    args.page_table_ptr = group.page_table_gpu_addr;
    std::copy_n(group.kv_slab_gpu_addrs, group.num_kv_slabs, args.kv_slabs);
    args.M = group.M;
    args.K = kIdxTopK;
    args.num_pooled = group.num_pooled;
    args.ratio = group.ratio;
    args.start_pos = group.start_pos;
    const uint32_t eff_mb = (group.max_batch > 0u && group.max_batch <= kMaxBatch) ? group.max_batch : kMaxBatch;
    args.kv_src_idx = kv_src_idx_for_idx_src(group.idx_src_idx) | (eff_mb << 16);
    args.slot_id = group.slot_id;
    args.cap_rows = s.cap_rows;
    args.slab_shift = group.slab_shift;
    args.slab_mask = group.slab_mask;
    args.n_pages_cap = group.n_kv_pages_cap;
    args.n_pages = (group.num_pooled + kPageRows - 1u) / kPageRows;
    std::copy_n(group.attn_short_tgs, 3, args.attn_short_tgs);
    std::copy_n(group.attn_packed_tgs, 3, args.attn_packed_tgs);
    std::memcpy(static_cast<uint8_t*>(s.args_buf.contents) + slot * sizeof(O56UrpArgs), &args, sizeof(args));

    const auto barrier = [&] {
        [encoder barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
    };
    const auto clear_half = [&](uint64_t half_addr) {
        [s.table setAddress:half_addr atIndex:kO56BufClearTarget];
        [encoder setArgumentTable:s.table];
        [encoder setComputePipelineState:s.clear];
        [encoder dispatchThreadgroups:MTLSizeMake(kO56MaxPages / kO56ClearThreads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kO56ClearThreads, 1, 1)];
    };

    // The scratch is shared by all groups, so wait for the previous group's attention to finish reading it. Only the
    // first group after invalidate_bitmaps() can follow another command buffer; the rest follow a group in this encoder.
    if (!s.bitmaps_clean) {
        [encoder barrierAfterQueueStages:MTLStageDispatch
                            beforeStages:MTLStageDispatch
                       visibilityOptions:MTL4VisibilityOptionDevice];
    }
    barrier();

    [s.table setAddress:args_addr atIndex:kO56BufArgs];
    [s.table setAddress:s.work_words_buf.gpuAddress atIndex:kO56BufWorkWords];

    outputs->dispatches = 5u;
    if (!s.bitmaps_clean) {
        ++outputs->dispatches;
        clear_half(bitmap_now);
        barrier();
    }

    // The next group's half is cleared alongside this group's mark, so clearing adds no barrier of its own.
    clear_half(bitmap_next);
    [encoder setComputePipelineState:s.mark];
    [encoder dispatchThreadgroups:MTLSizeMake(group.M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kO56RowThreads, 1, 1)];
    barrier();

    [encoder setComputePipelineState:s.rank];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(kO56RankThreads, 1, 1)];
    barrier();

    [encoder setComputePipelineState:s.remap];
    [encoder dispatchThreadgroupsWithIndirectBuffer:status_addr + offsetof(O56UrpStatus, remap_tgs)
                              threadsPerThreadgroup:MTLSizeMake(kO56RowThreads, 1, 1)];
    [encoder setComputePipelineState:s.decode];
    [encoder dispatchThreadgroupsWithIndirectBuffer:status_addr + offsetof(O56UrpStatus, decode_tgs)
                              threadsPerThreadgroup:MTLSizeMake(kO56DecodeThreads, 1, 1)];
    barrier();

    s.bitmap_half ^= 1u;
    s.bitmaps_clean = true;

    outputs->pool_bf_gpu_addr = args.pool_bf_ptr;
    outputs->remap_gpu_addr = args.remap_ptr;
    outputs->status_gpu_addr = status_addr;
    outputs->attn_short_indirect_gpu_addr = status_addr + offsetof(O56UrpStatus, attn_short_tgs);
    outputs->attn_packed_indirect_gpu_addr = status_addr + offsetof(O56UrpStatus, attn_packed_tgs);
    outputs->cap_rows = s.cap_rows;
    return true;
}

std::optional<O56UrpStatus> O56UrpDispatcher::read_status(uint32_t cb_slot, uint32_t group_idx) const {
    if (cb_slot >= kNumDescriptorSlots || group_idx >= kMaxGroupsPerCommandBuffer) {
        return std::nullopt;
    }
    const uint32_t slot = cb_slot * kMaxGroupsPerCommandBuffer + group_idx;
    O56UrpStatus status;
    std::memcpy(&status, static_cast<const uint8_t*>(impl_->status_buf.contents) + slot * sizeof(O56UrpStatus),
                sizeof(status));
    return status;
}

void O56UrpDispatcher::invalidate_bitmaps() noexcept {
    impl_->bitmaps_clean = false;
}

std::vector<id<MTLBuffer>> O56UrpDispatcher::owned_residency_buffers() const {
    const Impl& s = *impl_;
    return {s.args_buf, s.status_buf, s.bitmap_buf, s.rank_buf, s.work_words_buf, s.remap_buf, s.pool_buf};
}

std::vector<id<MTLBuffer>> O56UrpDispatcher::shared_residency_buffers() const {
    std::vector<id<MTLBuffer>> buffers = owned_residency_buffers();
    std::erase_if(buffers, [](id<MTLBuffer> b) { return b.storageMode != MTLStorageModeShared; });
    return buffers;
}

std::vector<id<MTLBuffer>> O56UrpDispatcher::private_residency_buffers() const {
    std::vector<id<MTLBuffer>> buffers = owned_residency_buffers();
    std::erase_if(buffers, [](id<MTLBuffer> b) { return b.storageMode != MTLStorageModePrivate; });
    return buffers;
}

uint64_t O56UrpDispatcher::owned_bytes() const {
    uint64_t total = 0;
    for (id<MTLBuffer> buffer : owned_residency_buffers()) {
        total += buffer.length;
    }
    return total;
}

} // namespace omlx::v41::urp
