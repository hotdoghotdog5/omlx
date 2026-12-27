// Dumps exact C++20 sizeof, alignof, and key field offsetof values as JSON for
// cross-boundary M2K AIR-to-host ABI verification (formal/air/check_air_invariants.py).
//
// Pure CPU host utility — zero Metal/GPU runtime dependency.
// Build:
//   clang++ -std=c++20 -O2 \
//     -I omlx/native/deepseek_v41_metal41/include \
//     -I omlx/native/deepseek_v41_metal41 \
//     formal/air/dump_host_abi.cpp -o /tmp/dump_host_abi

#include <cstddef>
#include <cstdio>
#include <type_traits>

#include "include/v41_metal41_abi.h"
#include "include/o56_urp_abi.h"
#include "include/v41_turbo_kv_codec.h"
#include "include/v41_up5_dfly2_abi.h"
#include "moe/moe_c4_b2_pack.h"
#include "moe/tb3_moe_q3_g64.h"
#include "dense/dense_mxfp8_dispatch.h"
#include "indexer/indexer_w0p1v2_dispatch.h"
#include "csa2/csa2_w0p2v3_dispatch.h"
#include "dspark/dspark_pack.h"
#include "statepool/decode_attn_dispatch.h"

using namespace omlx::v41::p5;

static bool g_first_struct = true;

static void begin_struct(const char* name, std::size_t sz, std::size_t al) {
    if (!g_first_struct) std::printf(",\n");
    g_first_struct = false;
    std::printf("  \"%s\": {\"size\": %zu, \"align\": %zu, \"offsets\": {", name, sz, al);
}

static bool g_first_field = true;
static void emit_field(const char* field, std::size_t off) {
    if (!g_first_field) std::printf(", ");
    g_first_field = false;
    std::printf("\"%s\": %zu", field, off);
}

static void end_struct() {
    std::printf("}}");
    g_first_field = true;
}

#define ABI_STRUCT(T) \
    begin_struct(#T, sizeof(T), alignof(T));

#define ABI_FIELD(T, F) \
    emit_field(#F, offsetof(T, F));

#define ABI_END() \
    end_struct();

#define ABI_SIMPLE(T) \
    begin_struct(#T, sizeof(T), alignof(T)); end_struct();

int main() {
    std::printf("{\n");

    // include/v41_metal41_abi.h
    ABI_STRUCT(BatchedV41StatePool)
        ABI_FIELD(BatchedV41StatePool, slot_pos_ptr)
        ABI_FIELD(BatchedV41StatePool, page_table_ptr)
        ABI_FIELD(BatchedV41StatePool, kv_page_slab_ptrs)
        ABI_FIELD(BatchedV41StatePool, idx_page_slab_ptrs)
        ABI_FIELD(BatchedV41StatePool, max_batch)
        ABI_FIELD(BatchedV41StatePool, max_pages_per_seq)
    ABI_END()
    ABI_SIMPLE(HuffLut)
    ABI_SIMPLE(LayerWeightPtrs)
    ABI_SIMPLE(ModelGlobalWeightPtrs)
    ABI_SIMPLE(MultiSeqMeta)
    static_assert(sizeof(::P5Bw1Params) == sizeof(omlx::v41::p5::P5Bw1Params), "P5Bw1Params size drift between global ABI and p5 namespace");
    static_assert(sizeof(::P5MergePairParams) == sizeof(omlx::v41::p5::P5MergePairParams), "P5MergePairParams size drift between global ABI and p5 namespace");
    begin_struct("P5Bw1Params", sizeof(::P5Bw1Params), alignof(::P5Bw1Params));
        ABI_FIELD(::P5Bw1Params, M)
        ABI_FIELD(::P5Bw1Params, P_beg)
        ABI_FIELD(::P5Bw1Params, P_end)
        ABI_FIELD(::P5Bw1Params, K_val)
        ABI_FIELD(::P5Bw1Params, K_blk)
        ABI_FIELD(::P5Bw1Params, flags)
    ABI_END()
    begin_struct("P5MergePairParams", sizeof(::P5MergePairParams), alignof(::P5MergePairParams)); end_struct();
    ABI_SIMPLE(V41CycleReadout)
    ABI_SIMPLE(V41InlineRopeParams)
    ABI_SIMPLE(V41VerifyStageBufferDesc)
    ABI_SIMPLE(V41VerifyStageSlotHeader)
    ABI_SIMPLE(ResidencySlabEntry)
    ABI_SIMPLE(ResidencySlabPlan)
    ABI_SIMPLE(StepHeader)
    ABI_SIMPLE(StepDescriptor)
    ABI_SIMPLE(P6BatchedSeqEntry)
    ABI_SIMPLE(TopKLogprobEntry)
    ABI_SIMPLE(TopKLogprobRowHeader)
    ABI_SIMPLE(PrefixProvenanceKey)
    ABI_SIMPLE(V41SidecarTailHeader)
    ABI_SIMPLE(V41ShardHeader)
    ABI_SIMPLE(V41SsdScatterRecord)
    ABI_SIMPLE(V41SsdRingScatterArgs)
    ABI_SIMPLE(TileDesc)
    ABI_SIMPLE(B2KOuterDirHeader)
    ABI_SIMPLE(B2KOuterKgEntry)
    ABI_SIMPLE(B2SparseDirHeader)
    ABI_SIMPLE(B2SparseRowEntry)

    // include/o56_urp_abi.h
    ABI_SIMPLE(O56UrpArgs)
    ABI_SIMPLE(O56UrpStatus)

    // include/v41_turbo_kv_codec.h
    ABI_SIMPLE(V41TurboAppendSoaArgs)
    ABI_SIMPLE(V41TurboB2RopeAqArgs)
    ABI_SIMPLE(V41TurboCompactTopkArgs)
    ABI_SIMPLE(V41TurboDecodeAttnArgs)
    ABI_SIMPLE(V41TurboIdxPackArgs)
    ABI_SIMPLE(V41TurboIdxScoreArgs)
    ABI_SIMPLE(V41TurboKvPackArgs)
    ABI_SIMPLE(V41TurboRht512Args)
    ABI_SIMPLE(V41TurboStageVerifyArgs)
    ABI_SIMPLE(V41TurboUnpackSoaArgs)
    ABI_SIMPLE(V41TurboVerifyAttnArgs)

    // include/v41_up5_dfly2_abi.h
    ABI_SIMPLE(Up5Aff8GemmParams)
    ABI_SIMPLE(Up5BlockAttnParams)
    ABI_SIMPLE(Up5BlockGateParams)
    ABI_SIMPLE(Up5Dfly2MtpFuseParams)
    ABI_SIMPLE(Up5Dfly2StepScratch)
    ABI_SIMPLE(Up5Dfly2WeightPtrsV2)
    ABI_SIMPLE(Up5FilterLogitsFastParams)
    ABI_SIMPLE(Up5PostHeadParams)
    ABI_SIMPLE(Up5RmsNormParams)
    ABI_SIMPLE(Up5SnapshotTopkParams)
    ABI_SIMPLE(Up5TargetEntropyOut)
    ABI_SIMPLE(Up5VerifyRaggedPlanArgs)
    ABI_SIMPLE(Up5Wave33EParams)

    // moe/moe_c4_b2_pack.h
    ABI_STRUCT(P3Csort32TgArgs)
        ABI_FIELD(P3Csort32TgArgs, topk_ids_ptr)
        ABI_FIELD(P3Csort32TgArgs, overflow_flag_ptr)
        ABI_FIELD(P3Csort32TgArgs, M_slots)
        ABI_FIELD(P3Csort32TgArgs, num_experts)
        ABI_FIELD(P3Csort32TgArgs, topk)
        ABI_FIELD(P3Csort32TgArgs, flags)
    ABI_END()
    ABI_SIMPLE(P3B1DispatchArgs)
    ABI_SIMPLE(P3MoeDispatchArgs)

    // moe/tb3_moe_q3_g64.h
    ABI_SIMPLE(P3Tb3Q3G64DispatchArgs)
    ABI_SIMPLE(P3Tb3Q3G64GroupedArgs)

    // dense/dense_mxfp8_dispatch.h
    ABI_SIMPLE(P4ChunkRopePrecomputeArgs)
    ABI_SIMPLE(P4DenseGemmArgs)
    ABI_SIMPLE(P4DenseGemvArgs)
    ABI_SIMPLE(P4MhcNormPreHsqArgs)
    ABI_SIMPLE(P4SuperOpAttnArgs)
    ABI_SIMPLE(P4WoBHcPostArgs)

    // indexer/indexer_w0p1v2_dispatch.h
    ABI_SIMPLE(P5DecMergeParams)
    ABI_SIMPLE(P5DecodeParams)
    ABI_SIMPLE(P5MergeParams)
    ABI_SIMPLE(P5MergeV3Params)
    ABI_SIMPLE(P5OvfIndirectConfig)
    ABI_SIMPLE(P5PostCandParams)
    ABI_SIMPLE(P5PrefillParams)
    ABI_SIMPLE(P5QmaskGroupDesc)
    ABI_SIMPLE(P5Select512Params)
    ABI_SIMPLE(P5Select512V3Params)
    ABI_SIMPLE(P5StreamVerifyParams)
    ABI_SIMPLE(P5TauParams)
    ABI_SIMPLE(P5TauV3Params)
    ABI_SIMPLE(P5UnionParams)
    ABI_SIMPLE(P5VerifyIndexerParams)
    ABI_SIMPLE(P5VerifyPostCandParams)

    // csa2/csa2_w0p2v3_dispatch.h
    ABI_SIMPLE(P6Csa2Params)
    ABI_SIMPLE(P6Mode1DirectPagedDesc)
    ABI_SIMPLE(P6UnpackParams)

    // dspark/dspark_pack.h
    ABI_SIMPLE(O56ChunkHdr)
    ABI_SIMPLE(O56P9Params)
    ABI_SIMPLE(O56SparseSupport64)

    // statepool/decode_attn_dispatch.h
    ABI_SIMPLE(V41CompressorArgs)
    ABI_SIMPLE(V41DecodeAttnArgs)
    ABI_SIMPLE(V41EngramHistArgs)
    ABI_SIMPLE(V41Mode1AttnArgs)
    ABI_SIMPLE(V41Mode1BqR2PairUnionArgs)
    ABI_SIMPLE(V41PageAppendArgs)
    ABI_SIMPLE(V41PrefillWinWriteArgs)
    ABI_SIMPLE(V41VerifyCommitArgs)
    ABI_SIMPLE(V41VerifyFusedUnpackArgs)
    ABI_SIMPLE(V41VerifyUnionArgs)
    ABI_SIMPLE(V41VerifyUnionBaseArgs)
    ABI_SIMPLE(V41VerifyV3ShortParams)
    ABI_SIMPLE(V41VerifyV3ShortSkParams)
    ABI_SIMPLE(V41WinRingWriteArgs)

    std::printf("\n}\n");
    return 0;
}
