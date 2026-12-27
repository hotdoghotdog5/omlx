// SPDX-License-Identifier: MIT
// Pillar 2: Live-Proven W0-P2-NAX-BK64 Regime-Adaptive Decode Attention & StatePool Dispatcher
// Target: Apple M5 Ultra (Mac17,15), Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "decode_attn_dispatch.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace omlx::v41 {

static bool resolve_p4_verify_1x8() noexcept {
    const char* env = std::getenv("OMLX_V41_P4_VERIFY_1X8");
    return (env != nullptr && std::strcmp(env, "1") == 0);
}

static int32_t resolve_p2_b1_sk1_max_pos() noexcept {
    const char* env = std::getenv("OMLX_V41_P2_B1_SK1_MAX_POS");
    if (!env || env[0] == '\0') return kP2B1Sk1DefaultMaxPos;
    char* endp = nullptr;
    long parsed = std::strtol(env, &endp, 10);
    if (endp == env || *endp != '\0') return kP2B1Sk1DefaultMaxPos;
    return clamp_b1_sk1_max_pos(static_cast<int32_t>(parsed));
}

static bool read_file_to_string(const std::string& path, std::string& out, std::string* err_out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        if (err_out) *err_out = "Failed to open file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

struct DecodeAttnDispatcher::Impl {
    StatePoolManager*          pool = nullptr;
    id<MTLDevice>              device = nil;
    id<MTL4Compiler>           compiler = nil;
    id<MTLLibrary>             library = nil;
    id<MTL4CommandQueue>       queue = nil;
    id<MTL4CommandBuffer>      cmdBuf = nil;
    id<MTL4CommandAllocator>   cmdAlloc = nil;
    id<MTL4ArgumentTable>      argTable = nil;
    id<MTLSharedEvent>         event = nil;
    uint64_t                   eventVal = 0;

    // Decode attention PSOs
    id<MTLComputePipelineState> psoRegAluSk        = nil;
    id<MTLComputePipelineState> psoRegAluB1Sk1_8sg = nil;
    id<MTLComputePipelineState> psoRegAluB1Sk4Fused = nil;
    id<MTLComputePipelineState> psoBk16Hg4Swa      = nil;
    id<MTLComputePipelineState> psoNaxH64Bk64      = nil;
    id<MTLComputePipelineState> psoNaxH64Bk16_16sg = nil;
    id<MTLComputePipelineState> psoBk128VecSk1     = nil;
    id<MTLComputePipelineState> psoA1Bk64Sk1   = nil;
    id<MTLComputePipelineState> psoSplitkMerge = nil;
    // UP6-TB3 isolated opt-in PSOs (OFF by default; active iff tb3_flags != 0)
    id<MTLComputePipelineState> psoRegAluSkTb3        = nil;
    id<MTLComputePipelineState> psoRegAluB1Sk1_8sgTb3 = nil;
    id<MTLComputePipelineState> psoRegAluB1Sk4FusedTb3= nil;
    id<MTLComputePipelineState> psoBk16Hg4SwaTb3      = nil;
    id<MTLComputePipelineState> psoNaxH64Bk64Tb3      = nil;
    id<MTLComputePipelineState> psoSplitkMergeTb3     = nil;

    // StatePool maintenance PSOs
    id<MTLComputePipelineState> psoDecodeWinWrite  = nil;
    id<MTLComputePipelineState> psoPrefillWinWrite = nil;
    id<MTLComputePipelineState> psoCompRatio2      = nil;
    id<MTLComputePipelineState> psoEngramHistL0    = nil;
    id<MTLComputePipelineState> psoAppendPageRow   = nil;

    // Track B TB-2 Opt-In Rotated-Domain Decode/Verify Attention PSOs (0 B spill, default OFF)
    id<MTLComputePipelineState> psoTurboRotatedAttn       = nil;
    id<MTLComputePipelineState> psoTurboRotatedVerifyAttn = nil;
    // Option 3B / NP-3 Verify Attention & Transactional Commit PSOs (0 B AGX3 spill)
    id<MTLComputePipelineState> psoVerifyUnion          = nil;
    id<MTLComputePipelineState> psoVerifyUnionBase      = nil;
    id<MTLComputePipelineState> psoVerifyRemap          = nil;
    id<MTLComputePipelineState> psoVerifyFusedUnpack    = nil;
    id<MTLComputePipelineState> psoVerifyV3ShortEpi     = nil;
    id<MTLComputePipelineState> psoVerifyV3ShortRaw     = nil;
    id<MTLComputePipelineState> psoVerifyV3Short1x8Epi  = nil;
    id<MTLComputePipelineState> psoVerifyV3Short1x8Raw  = nil;
    id<MTLComputePipelineState> psoVerifyV3sBf16SkSd2       = nil;
    id<MTLComputePipelineState> psoVerifyV3sBf16SkSd2QMxfp8 = nil;
    id<MTLComputePipelineState> psoVerifyV3sSkMergeEpi  = nil;
    id<MTLComputePipelineState> psoVerifyCommit         = nil;
    // UP5-P2 Ragged U4 Plan / Scatter / Flat-1D Unpack PSOs
    id<MTLComputePipelineState> psoVerifyRaggedPlan     = nil;
    id<MTLComputePipelineState> psoVerifyRaggedScatter  = nil;
    id<MTLComputePipelineState> psoVerifyPoolUnpackFlat = nil;
    // UP7-P10 Wave 3 Global Dedup TTAS PSOs
    id<MTLComputePipelineState> psoRt3ZeroU32           = nil;
    id<MTLComputePipelineState> psoRt3InsertTtas        = nil;
    id<MTLComputePipelineState> psoRt3RemapGlobal       = nil;
    id<MTLComputePipelineState> psoRt3UnpackPersist     = nil;
    // Option 3B Verify Attention & Transactional Commit PSOs (0 B AGX3 spill)
    id<MTLComputePipelineState> psoVerifyV3ShortEpiQMxfp8 = nil;
    bool useVerify1x8 = false;

    // UP2-P6 Parts B & C PSOs
    id<MTLComputePipelineState> psoB1ShortT2Scalar     = nil;
    id<MTLComputePipelineState> psoB1Htg4SkFused       = nil;
    id<MTLComputePipelineState> psoNaxVariantB         = nil;
    id<MTLComputePipelineState> psoMode1OptionD        = nil;
    id<MTLComputePipelineState> psoMode1OptionC        = nil;
    id<MTLComputePipelineState> psoMode1BqR2PairUnion  = nil;

    // Standalone / bridge working buffers (registered in rsLocal)
    id<MTLBuffer> bQ           = nil; // [256, 64, 512] bf16 (16 MiB)
    id<MTLBuffer> bSink        = nil; // [64] fp32
    id<MTLBuffer> bCos         = nil; // [256, 32] fp32
    id<MTLBuffer> bSin         = nil; // [256, 32] fp32
    id<MTLBuffer> bActiveSlots = nil; // [256] uint16
    id<MTLBuffer> bOutBf       = nil; // [256, 64, 512] bf16 (16 MiB)
    id<MTLBuffer> bArgsRing    = nil; // 64 x sizeof(V41DecodeAttnArgs)
    id<MTLBuffer> bMiscIn      = nil; // 8192 x 528 B (~4.33 MiB for prefill win / comp / hist)
    id<MTLBuffer> bMiscAux     = nil; // 256 x 512 x 4 B (gate_in / pooled_out)
    id<MTLBuffer> bMiscOut     = nil; // 256 x 512 x 4 B (pooled_out)
    id<MTLBuffer> bMultiSeq    = nil; // sizeof(MultiSeqMeta)
    id<MTLResidencySet> rsLocal = nil;

    DecodeAttnPsoInfo psoInfo{};
    int32_t b1Sk1MaxPos    = kP2B1Sk1DefaultMaxPos;
    bool initialized       = false;
    bool sharedQueue       = false;
    bool sharedComp        = false;
    bool p2FastExp2Enabled = false;

    void release_all() {
        if (queue) {
            if (rsLocal) [queue removeResidencySet:rsLocal];
            if (pool && pool->is_initialized()) {
                pool->detach_from_queue(queue);
            }
        }
        if (rsLocal) { [rsLocal endResidency]; rsLocal = nil; }

        bQ = nil; bSink = nil; bCos = nil; bSin = nil; bActiveSlots = nil;
        bOutBf = nil; bArgsRing = nil; bMiscIn = nil; bMiscAux = nil; bMiscOut = nil; bMultiSeq = nil;

        psoRegAluSk = nil; psoRegAluB1Sk1_8sg = nil; psoRegAluB1Sk4Fused = nil; psoBk16Hg4Swa = nil;
        psoNaxH64Bk64 = nil; psoNaxH64Bk16_16sg = nil;
        psoBk128VecSk1 = nil; psoA1Bk64Sk1 = nil; psoSplitkMerge = nil;
        psoRegAluSkTb3 = nil; psoRegAluB1Sk1_8sgTb3 = nil; psoRegAluB1Sk4FusedTb3 = nil;
        psoBk16Hg4SwaTb3 = nil; psoNaxH64Bk64Tb3 = nil; psoSplitkMergeTb3 = nil;
        psoDecodeWinWrite = nil; psoPrefillWinWrite = nil; psoCompRatio2 = nil;
        psoEngramHistL0 = nil; psoAppendPageRow = nil;
        psoVerifyUnion = nil; psoVerifyRemap = nil; psoVerifyFusedUnpack = nil;
        psoVerifyV3ShortEpi = nil; psoVerifyV3ShortRaw = nil; psoVerifyCommit = nil;
        psoTurboRotatedAttn = nil;
        psoTurboRotatedVerifyAttn = nil;
        psoVerifyUnion = nil; psoVerifyUnionBase = nil; psoVerifyRemap = nil; psoVerifyFusedUnpack = nil;
        psoVerifyV3ShortEpi = nil; psoVerifyV3ShortRaw = nil;
        psoVerifyV3sBf16SkSd2 = nil; psoVerifyV3sBf16SkSd2QMxfp8 = nil; psoVerifyV3sSkMergeEpi = nil; psoVerifyCommit = nil;
        psoVerifyV3ShortEpi = nil; psoVerifyV3ShortRaw = nil; psoVerifyV3ShortEpiQMxfp8 = nil; psoVerifyCommit = nil;
        psoVerifyV3Short1x8Epi = nil; psoVerifyV3Short1x8Raw = nil;
        psoVerifyRaggedPlan = nil; psoVerifyRaggedScatter = nil; psoVerifyPoolUnpackFlat = nil;
        psoRt3ZeroU32 = nil; psoRt3InsertTtas = nil; psoRt3RemapGlobal = nil; psoRt3UnpackPersist = nil;
        useVerify1x8 = false;
        psoB1ShortT2Scalar = nil; psoB1Htg4SkFused = nil; psoNaxVariantB = nil;
        psoMode1OptionD = nil; psoMode1OptionC = nil; psoMode1BqR2PairUnion = nil;

        argTable = nil; cmdBuf = nil; cmdAlloc = nil; event = nil; queue = nil;
        library = nil; compiler = nil; device = nil;
        pool = nullptr;
        psoInfo = DecodeAttnPsoInfo{};
        b1Sk1MaxPos = kP2B1Sk1DefaultMaxPos;
        initialized = false;
        sharedQueue = false;
        sharedComp  = false;
        p2FastExp2Enabled = false;
    }

    void wait_queue_sync() {
        uint64_t target = ++eventVal;
        [queue signalEvent:event value:target];
        [event waitUntilSignaledValue:target timeoutMS:30000];
    }
};

DecodeAttnDispatcher::DecodeAttnDispatcher() : impl_(new Impl()) {}

DecodeAttnDispatcher::~DecodeAttnDispatcher() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

bool DecodeAttnDispatcher::init(StatePoolManager* pool, const std::string& shader_dir, std::string* err_out) {
    return init_with_shared_runtime(pool, shader_dir, nil, nil, nil, err_out);
}

bool DecodeAttnDispatcher::init_with_shared_runtime(
    StatePoolManager* pool,
    const std::string& shader_dir,
    id<MTLDevice> shared_device,
    id<MTL4CommandQueue> shared_queue,
    id<MTL4Compiler> shared_compiler,
    std::string* err_out,
    bool opt_in_p2_fast_exp2,
    bool ced_exact_invariance)
{
    @autoreleasepool {
        shutdown();
        if (opt_in_p2_fast_exp2 && ced_exact_invariance) {
            if (err_out) *err_out = "UP2-TB3 violation: --opt-in-p2-fast-exp2 requires ced_exact_invariance == false";
            return false;
        }
        const bool enable_tb3_exp2 = can_enable_p2_fast_exp2(opt_in_p2_fast_exp2, ced_exact_invariance);
        if (!pool || !pool->is_initialized()) {
            if (err_out) *err_out = "DecodeAttnDispatcher::init requires initialized StatePoolManager";
            return false;
        }
        impl_->pool = pool;
        id<MTLDevice> dev = shared_device ? shared_device : pool->device();
        if (!dev) {
            if (err_out) *err_out = "DecodeAttnDispatcher::init requires non-nil MTLDevice";
            return false;
        }
        impl_->device = dev;

        // Read single-source-of-truth ABI + OCP MX common + shared dispatch args + MSL 4.1 shader from disk
        // shader_dir points to omlx/native/deepseek_v41_metal41 (parent of include/, statepool/, shaders/)
        std::string abi_src, ocp_src, turbo_src, up5_src, args_src, shader_src;
        if (!read_file_to_string(shader_dir + "/include/v41_metal41_abi.h", abi_src, err_out)) return false;
        if (!read_file_to_string(shader_dir + "/include/v41_ocp_mx_common.h", ocp_src, err_out)) return false;
        if (!read_file_to_string(shader_dir + "/include/v41_turbo_kv_codec.h", turbo_src, err_out)) return false;
        if (!read_file_to_string(shader_dir + "/include/v41_up5_dfly2_abi.h", up5_src, err_out)) return false;
        if (!read_file_to_string(shader_dir + "/statepool/decode_attn_dispatch.h", args_src, err_out)) return false;
        if (!read_file_to_string(shader_dir + "/shaders/p2_decode_attn_bk64.metal", shader_src, err_out)) return false;
        auto strip_pragma_and_local_includes = [](std::string& s) {
            std::istringstream iss(s);
            std::ostringstream oss;
            std::string line;
            while (std::getline(iss, line)) {
                size_t p = line.find_first_not_of(" \t");
                if (p != std::string::npos &&
                    (line.compare(p, 12u, "#pragma once") == 0 ||
                     line.compare(p, 10u, "#include \"") == 0)) {
                    oss << "// stripped: " << line << "\n";
                } else {
                    oss << line << "\n";
                }
            }
            s = oss.str();
        };
        strip_pragma_and_local_includes(abi_src);
        strip_pragma_and_local_includes(ocp_src);
        strip_pragma_and_local_includes(turbo_src);
        strip_pragma_and_local_includes(up5_src);
        strip_pragma_and_local_includes(args_src);

        std::ostringstream full_src;
        full_src << "#define V41_ABI_PREINCLUDED 1\n"
                 << "#define V41_OCP_MX_COMMON_PRELOADED 1\n"
                 << "#define V41_TURBO_KV_CODEC_PREINCLUDED 1\n"
                 << "#define V41_UP5_ABI_PREINCLUDED 1\n"
                 << "#define V41_P2_ARGS_PREINCLUDED 1\n"
                 << "#define V41_P2_OPT_IN_FAST_EXP2 " << (enable_tb3_exp2 ? "1" : "0") << "\n"
                 << abi_src << "\n"
                 << ocp_src << "\n"
                 << turbo_src << "\n"
                 << up5_src << "\n"
                 << args_src << "\n"
                 << shader_src << "\n";
        std::string combined = full_src.str();

        NSError* err = nil;
        id<MTL4Compiler> comp = shared_compiler;
        if (comp) {
            impl_->sharedComp = true;
        } else {
            comp = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
            if (!comp) {
                if (err_out) *err_out = std::string("MTL4Compiler creation failed: ") + (err ? err.localizedDescription.UTF8String : "nil");
                return false;
            }
            impl_->sharedComp = false;
        }
        impl_->compiler = comp;

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;

        MTL4LibraryDescriptor* libDesc = [MTL4LibraryDescriptor new];
        libDesc.source = [NSString stringWithUTF8String:combined.c_str()];
        libDesc.options = opts;

        id<MTLLibrary> lib = [comp newLibraryWithDescriptor:libDesc error:&err];
        if (!lib) {
            if (err_out) *err_out = std::string("MSL 4.1 (MTLMathModeSafe) compile failed: ") +
                                    (err ? err.localizedDescription.UTF8String : "unknown");
            impl_->release_all();
            return false;
        }
        impl_->library = lib;

        auto build_pso = [&](NSString* fn_name, uint32_t req_threads) -> id<MTLComputePipelineState> {
            MTL4LibraryFunctionDescriptor* f = [MTL4LibraryFunctionDescriptor new];
            f.library = lib;
            f.name = fn_name;
            MTL4ComputePipelineDescriptor* p = [MTL4ComputePipelineDescriptor new];
            p.computeFunctionDescriptor = f;
            p.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            if (req_threads > 0u) {
                p.requiredThreadsPerThreadgroup = MTLSizeMake(req_threads, 1, 1);
            }
            NSError* pe = nil;
            id<MTLComputePipelineState> pso = [comp newComputePipelineStateWithDescriptor:p
                                                                      compilerTaskOptions:nil
                                                                                    error:&pe];
            if (!pso && err_out) {
                *err_out = std::string("Failed to build PSO '") + fn_name.UTF8String + "': " +
                           (pe ? pe.localizedDescription.UTF8String : "unknown");
            }
            return pso;
        };

        impl_->psoRegAluSk         = build_pso(@"v41_p2_reg_alu_sk", 128u);
        impl_->psoRegAluB1Sk1_8sg  = build_pso(@"v41_p2_reg_alu_b1_sk1_8sg", 256u);
        impl_->psoRegAluB1Sk4Fused = build_pso(@"v41_p2_reg_alu_b1_sk4_fused", 128u);
        impl_->psoBk16Hg4Swa       = build_pso(@"v41_p2_bk16_hg4_swa", 128u);
        impl_->psoNaxH64Bk64      = build_pso(@"v41_p2_nax_h64_bk64", 256u);
        impl_->psoNaxH64Bk16_16sg = build_pso(@"v41_p2_nax_h64_bk16_16sg", 512u);
        impl_->psoBk128VecSk1     = build_pso(@"v41_p2_bk128_vec_sk1", 256u);
        impl_->psoA1Bk64Sk1       = build_pso(@"v41_p2_a1_bk64_8sg_sk1", 256u);
        impl_->psoSplitkMerge     = build_pso(@"v41_p2_splitk_merge_fast", 32u);
        impl_->psoRegAluSkTb3         = build_pso(@"v41_p2_reg_alu_sk_tb3", 128u);
        impl_->psoRegAluB1Sk1_8sgTb3  = build_pso(@"v41_p2_reg_alu_b1_sk1_8sg_tb3", 256u);
        impl_->psoRegAluB1Sk4FusedTb3 = build_pso(@"v41_p2_reg_alu_b1_sk4_fused_tb3", 128u);
        impl_->psoBk16Hg4SwaTb3       = build_pso(@"v41_p2_bk16_hg4_swa_tb3", 128u);
        impl_->psoNaxH64Bk64Tb3       = build_pso(@"v41_p2_nax_h64_bk64_tb3", 256u);
        impl_->psoSplitkMergeTb3      = build_pso(@"v41_p2_splitk_merge_fast_tb3", 32u);
        impl_->psoDecodeWinWrite  = build_pso(@"v41_p2_decode_write_win_ring", 0u);
        impl_->psoPrefillWinWrite = build_pso(@"v41_p2_prefill_write_win_ring_guarded", 0u);
        impl_->psoCompRatio2      = build_pso(@"v41_p2_compressor_ratio2_fp32", 0u);
        impl_->psoEngramHistL0    = build_pso(@"v41_p2_update_engram_hist_l0", 0u);
        impl_->psoAppendPageRow   = build_pso(@"v41_p2_append_page_row", 0u);
        impl_->psoVerifyUnion       = build_pso(@"rt1_union_pairwise_merge_tree", 256u);
        impl_->psoVerifyUnionBase   = build_pso(@"rt2_compute_union_base", 32u);
        impl_->psoVerifyRemap       = build_pso(@"rt2_remap_topk_to_union", 256u);
        impl_->psoVerifyFusedUnpack = build_pso(@"rt2_fused_paged_dedup_unpack_bf16", 128u);
        impl_->psoVerifyV3ShortEpi  = build_pso(@"rt2_batched_v3_short_verify", 256u);
        impl_->psoVerifyV3ShortRaw  = build_pso(@"rt2_batched_v3_short_verify_raw", 256u);
        impl_->psoVerifyV3Short1x8Epi = build_pso(@"rt2_batched_v3_short_verify_1x8", 256u);
        impl_->psoVerifyV3Short1x8Raw = build_pso(@"rt2_batched_v3_short_verify_1x8_raw", 256u);
        impl_->psoVerifyV3ShortEpiQMxfp8 = build_pso(@"rt2_batched_v3_short_verify_qmxfp8", 256u);
        impl_->psoVerifyV3sBf16SkSd2       = build_pso(@"rt2_v3s_bf16_sk_sd2", 128u);
        impl_->psoVerifyV3sBf16SkSd2QMxfp8 = build_pso(@"rt2_v3s_bf16_sk_sd2_qmxfp8", 128u);
        impl_->psoVerifyV3sSkMergeEpi = build_pso(@"rt2_v3s_splitk_merge_epi", 256u);
        impl_->psoVerifyCommit      = build_pso(@"v41_p2_commit_verify_accepted", 256u);
        impl_->psoVerifyRaggedPlan     = build_pso(@"up5_p2_verify_ragged_plan", 1u);
        impl_->psoVerifyRaggedScatter  = build_pso(@"up5_p2_verify_ragged_scatter", 256u);
        impl_->psoVerifyPoolUnpackFlat = build_pso(@"up5_p2_verify_pool_unpack_flat1d", 128u);
        impl_->psoRt3ZeroU32           = build_pso(@"rt3_zero_u32", 256u);
        impl_->psoRt3InsertTtas        = build_pso(@"rt3_global_dedup_insert_phys_ttas", 256u);
        impl_->psoRt3RemapGlobal       = build_pso(@"rt3_remap_global", 256u);
        impl_->psoRt3UnpackPersist     = build_pso(@"rt3_unpack_global_persistent", 128u);
        impl_->psoTurboRotatedAttn       = build_pso(@"v41_p2_turbo_rotated_decode_attn", 32u);
        impl_->psoTurboRotatedVerifyAttn = build_pso(@"v41_p2_turbo_rotated_verify_attn", 32u);
        impl_->psoB1ShortT2Scalar    = build_pso(@"v41_p2_b1_short_t2_scalar", 128u);
        impl_->psoB1Htg4SkFused      = build_pso(@"v41_p2_b1_htg4_sk_fused", 128u);
        impl_->psoNaxVariantB        = build_pso(@"v41_p2_nax_variant_b", 128u);
        impl_->psoMode1OptionD       = build_pso(@"v41_p2_mode1_64h_option_d_bk64", 512u);
        impl_->psoMode1OptionC       = build_pso(@"v41_p2_mode1_64h_option_c_bk16_d256", 512u);
        impl_->psoMode1BqR2PairUnion = build_pso(@"v41_p2_mode1_bqr2_pair_union", 32u);

        if (!impl_->psoRegAluSk || !impl_->psoRegAluB1Sk1_8sg || !impl_->psoRegAluB1Sk4Fused || !impl_->psoBk16Hg4Swa ||
            !impl_->psoNaxH64Bk64 || !impl_->psoNaxH64Bk16_16sg ||
            !impl_->psoBk128VecSk1 || !impl_->psoA1Bk64Sk1 || !impl_->psoSplitkMerge ||
            !impl_->psoDecodeWinWrite || !impl_->psoPrefillWinWrite || !impl_->psoCompRatio2 ||
            !impl_->psoEngramHistL0 || !impl_->psoAppendPageRow ||
            !impl_->psoVerifyUnion ||
            !impl_->psoVerifyUnionBase ||
            !impl_->psoVerifyRemap ||
            !impl_->psoVerifyFusedUnpack ||
            !impl_->psoVerifyV3ShortEpi ||
            !impl_->psoVerifyV3ShortRaw ||
            !impl_->psoVerifyV3Short1x8Epi ||
            !impl_->psoVerifyV3Short1x8Raw ||
            !impl_->psoVerifyRaggedPlan ||
            !impl_->psoVerifyRaggedScatter ||
            !impl_->psoVerifyPoolUnpackFlat ||
            !impl_->psoRt3ZeroU32 ||
            !impl_->psoRt3InsertTtas ||
            !impl_->psoRt3RemapGlobal ||
            !impl_->psoRt3UnpackPersist ||
            !impl_->psoVerifyV3sBf16SkSd2 ||
            !impl_->psoVerifyV3sBf16SkSd2QMxfp8 ||
            !impl_->psoVerifyV3sSkMergeEpi ||
            !impl_->psoVerifyCommit ||
            !impl_->psoTurboRotatedAttn ||
            !impl_->psoTurboRotatedVerifyAttn ||
            !impl_->psoVerifyV3ShortEpiQMxfp8 ||
            !impl_->psoRegAluSkTb3 ||
            !impl_->psoRegAluB1Sk1_8sgTb3 ||
            !impl_->psoRegAluB1Sk4FusedTb3 ||
            !impl_->psoBk16Hg4SwaTb3 ||
            !impl_->psoNaxH64Bk64Tb3 ||
            !impl_->psoSplitkMergeTb3 ||

            !impl_->psoB1ShortT2Scalar || !impl_->psoB1Htg4SkFused || !impl_->psoNaxVariantB ||
            !impl_->psoMode1OptionD || !impl_->psoMode1OptionC || !impl_->psoMode1BqR2PairUnion) {
            impl_->release_all();
            return false;
        }
        impl_->p2FastExp2Enabled = enable_tb3_exp2;
        impl_->useVerify1x8 = resolve_p4_verify_1x8();
        impl_->b1Sk1MaxPos = resolve_p2_b1_sk1_max_pos();

        impl_->psoInfo.reg_alu_sk_tgmem_bytes    = static_cast<uint32_t>(impl_->psoRegAluSk.staticThreadgroupMemoryLength);
        impl_->psoInfo.bk16_hg4_swa_tgmem_bytes  = static_cast<uint32_t>(impl_->psoBk16Hg4Swa.staticThreadgroupMemoryLength);
        impl_->psoInfo.nax_h64_bk64_tgmem_bytes      = static_cast<uint32_t>(impl_->psoNaxH64Bk64.staticThreadgroupMemoryLength);
        impl_->psoInfo.nax_h64_bk16_16sg_tgmem_bytes = static_cast<uint32_t>(impl_->psoNaxH64Bk16_16sg.staticThreadgroupMemoryLength);
        impl_->psoInfo.bk128_vec_sk1_tgmem_bytes = static_cast<uint32_t>(impl_->psoBk128VecSk1.staticThreadgroupMemoryLength);
        impl_->psoInfo.a1_bk64_8sg_tgmem_bytes   = static_cast<uint32_t>(impl_->psoA1Bk64Sk1.staticThreadgroupMemoryLength);
        impl_->psoInfo.splitk_merge_tgmem_bytes  = static_cast<uint32_t>(impl_->psoSplitkMerge.staticThreadgroupMemoryLength);
        impl_->psoInfo.compiled_msl41_math_safe  = true;
        impl_->psoInfo.b1_sk1_max_pos            = impl_->b1Sk1MaxPos;

        // Metal 4.1 command queue (reuses injected Pillar 1 shared queue when provided!) + bridge buffers
        if (shared_queue) {
            impl_->queue = shared_queue;
            impl_->sharedQueue = true;
        } else {
            impl_->queue = [dev newMTL4CommandQueue];
            impl_->sharedQueue = false;
        }
        impl_->cmdBuf   = [dev newCommandBuffer];
        impl_->cmdAlloc = [dev newCommandAllocator];
        impl_->event    = [dev newSharedEvent];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 12;
        impl_->argTable = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!impl_->queue || !impl_->cmdBuf || !impl_->cmdAlloc || !impl_->event || !impl_->argTable) {
            if (err_out) *err_out = "Failed to create MTL4 command queue/buffer/allocator/argumentTable";
            impl_->release_all();
            return false;
        }

        constexpr MTLResourceOptions kShared = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        impl_->bQ           = [dev newBufferWithLength:static_cast<NSUInteger>(kMaxBatch) * kNumHeads * kHeadDim * 2u options:kShared];
        impl_->bSink        = [dev newBufferWithLength:kNumHeads * sizeof(float) options:kShared];
        impl_->bCos         = [dev newBufferWithLength:static_cast<NSUInteger>(kMaxBatch) * 32u * sizeof(float) options:kShared];
        impl_->bSin         = [dev newBufferWithLength:static_cast<NSUInteger>(kMaxBatch) * 32u * sizeof(float) options:kShared];
        impl_->bActiveSlots = [dev newBufferWithLength:kMaxBatch * sizeof(uint16_t) options:kShared];
        impl_->bOutBf       = [dev newBufferWithLength:static_cast<NSUInteger>(kMaxBatch) * kNumHeads * kHeadDim * 2u options:kShared];
        impl_->bArgsRing    = [dev newBufferWithLength:64u * sizeof(V41DecodeAttnArgs) options:kShared];
        impl_->bMiscIn      = [dev newBufferWithLength:static_cast<NSUInteger>(kMaxPrefillChunk) * kWinRowBytes options:kShared];
        impl_->bMiscAux     = [dev newBufferWithLength:static_cast<NSUInteger>(kMaxBatch) * kHeadDim * sizeof(float) options:kShared];
        impl_->bMiscOut     = [dev newBufferWithLength:static_cast<NSUInteger>(kMaxBatch) * kHeadDim * sizeof(float) options:kShared];
        impl_->bMultiSeq    = [dev newBufferWithLength:sizeof(MultiSeqMeta) options:kShared];

        if (!impl_->bQ || !impl_->bSink || !impl_->bCos || !impl_->bSin || !impl_->bActiveSlots ||
            !impl_->bOutBf || !impl_->bArgsRing || !impl_->bMiscIn || !impl_->bMiscAux ||
            !impl_->bMiscOut || !impl_->bMultiSeq) {
            if (err_out) *err_out = "Failed to allocate DecodeAttnDispatcher bridge buffers";
            impl_->release_all();
            return false;
        }

        // When P1 ResidencyArena owns all residency sets on a shared q4 (state_pool_residency_set == nil),
        // skip creating a private rsLocal residency set (ZERO un-accounted sets on q4!).
        if (!impl_->sharedQueue || pool->state_pool_residency_set() != nil) {
            MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
            rsd.initialCapacity = 16;
            impl_->rsLocal = [dev newResidencySetWithDescriptor:rsd error:&err];
            if (!impl_->rsLocal) {
                if (err_out) *err_out = "Failed to create local residency set";
                impl_->release_all();
                return false;
            }
            id<MTLBuffer> locals[] = {
                impl_->bQ, impl_->bSink, impl_->bCos, impl_->bSin, impl_->bActiveSlots,
                impl_->bOutBf, impl_->bArgsRing, impl_->bMiscIn, impl_->bMiscAux,
                impl_->bMiscOut, impl_->bMultiSeq
            };
            for (id<MTLBuffer> b : locals) [impl_->rsLocal addAllocation:b];
            [impl_->rsLocal commit];
            [impl_->rsLocal requestResidency];
        }

        if (!pool->attach_to_queue(impl_->queue, err_out)) {
            impl_->release_all();
            return false;
        }
        if (impl_->rsLocal != nil) {
            [impl_->queue addResidencySet:impl_->rsLocal];
        }

        impl_->initialized = true;
        return true;
    }
}

void DecodeAttnDispatcher::shutdown() {
    @autoreleasepool {
        if (impl_) impl_->release_all();
    }
}

bool DecodeAttnDispatcher::is_initialized() const noexcept {
    return impl_ && impl_->initialized;
}

bool DecodeAttnDispatcher::uses_shared_queue() const noexcept {
    return impl_ && impl_->sharedQueue;
}

bool DecodeAttnDispatcher::uses_shared_compiler() const noexcept {
    return impl_ && impl_->sharedComp;
}

DecodeAttnPsoInfo DecodeAttnDispatcher::pso_info() const noexcept {
    return impl_->psoInfo;
}

bool DecodeAttnDispatcher::is_p2_fast_exp2_enabled() const noexcept {
    return impl_ && impl_->p2FastExp2Enabled;
}

bool DecodeAttnDispatcher::encode_mode1_64h_attn(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t mode1_args_gpu_addr,
    uint32_t total_q,
    V41Mode1Variant variant)
{
    if (!is_initialized() || !enc || !arg_table || mode1_args_gpu_addr == 0ULL || total_q == 0u) {
        return false;
    }
    id<MTLComputePipelineState> pso = nil;
    if (variant == kMode1OptionD_Bk64) pso = impl_->psoMode1OptionD;
    else if (variant == kMode1OptionC_Bk16D256) pso = impl_->psoMode1OptionC;
    if (pso == nil) return false;
    [arg_table setAddress:mode1_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(total_q, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    return true;
}

bool DecodeAttnDispatcher::encode_mode1_bqr2_pair_union(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t pair_union_args_gpu_addr,
    uint32_t num_pairs)
{
    if (!is_initialized() || !enc || !arg_table || pair_union_args_gpu_addr == 0ULL || num_pairs == 0u) {
        return false;
    }
    [arg_table setAddress:pair_union_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoMode1BqR2PairUnion];
    [enc dispatchThreadgroups:MTLSizeMake(num_pairs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return true;
}

bool DecodeAttnDispatcher::encode_decode_attention(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t args_gpu_addr,
    const V41DecodeAttnArgs& host_args,
    int32_t max_pos,
    bool all_c_len_zero,
    DecodeAttnRegime override_regime,
    uint32_t override_sk,
    std::string* err_out)
{
    if (!is_initialized() || !enc || !arg_table) {
        if (err_out) *err_out = "DecodeAttnDispatcher not initialized or nil encoder/arg_table";
        return false;
    }
    const uint32_t ms = impl_->pool->max_slots();
    if (host_args.B == 0u || host_args.B > ms) {
        if (err_out) *err_out = "Invalid batch size B (exceeds runtime max_slots=" + std::to_string(ms) + ")";
        return false;
    }

    const DecodeAttnSelection sel = select_decode_attn_regime(
        host_args.B, host_args.ratio, max_pos, all_c_len_zero, override_regime, override_sk, impl_->b1Sk1MaxPos);

    if (sel.sk > 1u && host_args.B * sel.sk > impl_->pool->abi().splitk_max_sk) {
        if (err_out) {
            std::ostringstream oss;
            oss << "Split-K slice count B*SK=" << (host_args.B * sel.sk)
                << " exceeds splitk_max_sk=" << impl_->pool->abi().splitk_max_sk;
            *err_out = oss.str();
        }
        return false;
    }

    [arg_table setAddress:args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];

    if (host_args.tb3_flags != kP2Tb3FlagNone &&
        host_args.tb3_flags != (kP2Tb3FlagQMxfp8 | kP2Tb3FlagPartOBf16)) {
        if (err_out) {
            std::ostringstream oss;
            oss << "Invalid partial/unknown UP6-TB3 flags: 0x" << std::hex << host_args.tb3_flags
                << " (expected 0x0 or 0x" << (kP2Tb3FlagQMxfp8 | kP2Tb3FlagPartOBf16) << ")";
            *err_out = oss.str();
        }
        return false;
    }
    const bool use_tb3 = (host_args.tb3_flags == (kP2Tb3FlagQMxfp8 | kP2Tb3FlagPartOBf16));
    bool fused_sk_done = false;
    bool used_nax_tb3_fallback = false;
    switch (sel.regime) {
        case DecodeAttnRegime::kRegAluSk:
            if (sel.sk == 1u && host_args.B == 1u) {
                [enc setComputePipelineState:(use_tb3 ? impl_->psoRegAluB1Sk1_8sgTb3 : impl_->psoRegAluB1Sk1_8sg)];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, kNumHeads)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                fused_sk_done = true;
            } else if (sel.sk >= 2u && sel.sk <= 8u && host_args.B >= 1u && host_args.B <= 128u &&
                       (uint64_t(host_args.B) * uint64_t(sel.sk)) <= 128ULL &&
                       override_regime == DecodeAttnRegime::kAuto) {
                [enc setComputePipelineState:(use_tb3 ? impl_->psoRegAluB1Sk4FusedTb3 : impl_->psoRegAluB1Sk4Fused)];
                [enc dispatchThreadgroups:MTLSizeMake(sel.sk, host_args.B, kNumHeads)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                fused_sk_done = true;
            } else {
                [enc setComputePipelineState:(use_tb3 ? impl_->psoRegAluSkTb3 : impl_->psoRegAluSk)];
                [enc dispatchThreadgroups:MTLSizeMake(sel.sk, host_args.B, kNumHeads)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            break;
        case DecodeAttnRegime::kBk16Hg4Swa:
            [enc setComputePipelineState:(use_tb3 ? impl_->psoBk16Hg4SwaTb3 : impl_->psoBk16Hg4Swa)];
            [enc dispatchThreadgroups:MTLSizeMake(sel.sk, host_args.B, 4)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            break;
        case DecodeAttnRegime::kNaxH64Bk64:
            [enc setComputePipelineState:(use_tb3 ? impl_->psoNaxH64Bk64Tb3 : impl_->psoNaxH64Bk64)];
            [enc dispatchThreadgroups:MTLSizeMake(sel.sk, host_args.B, 2)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            break;
        case DecodeAttnRegime::kNaxH64Bk16_16sg: {
            // 27,564 B fast path (> 16 KiB); fall back to 13,236 B psoNaxH64Bk64 when MTL_SHADER_VALIDATION=1 or TB-3!
            const char* sv_env = std::getenv("MTL_SHADER_VALIDATION");
            const bool use_16k_fallback = use_tb3 || (sv_env != nullptr && sv_env[0] != '\0' && std::strcmp(sv_env, "0") != 0);
            if (use_16k_fallback) {
                [enc setComputePipelineState:(use_tb3 ? impl_->psoNaxH64Bk64Tb3 : impl_->psoNaxH64Bk64)];
                [enc dispatchThreadgroups:MTLSizeMake(sel.sk, host_args.B, 2)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (use_tb3) used_nax_tb3_fallback = true;
            } else {
                [enc setComputePipelineState:impl_->psoNaxH64Bk16_16sg];
                [enc dispatchThreadgroups:MTLSizeMake(sel.sk, host_args.B, 1)
                    threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            }
            break;
        }
        case DecodeAttnRegime::kBk128VecSk1:
            if (use_tb3) {
                if (sel.sk != 1u) {
                    if (err_out) {
                        std::ostringstream oss;
                        oss << "UP6-TB3 kBk128VecSk1 fallback requires sel.sk == 1, got " << sel.sk;
                        *err_out = oss.str();
                    }
                    return false;
                }
                [enc setComputePipelineState:impl_->psoNaxH64Bk64Tb3];
                [enc dispatchThreadgroups:MTLSizeMake(1, host_args.B, 2)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                used_nax_tb3_fallback = true;
            } else {
                [enc setComputePipelineState:impl_->psoBk128VecSk1];
                [enc dispatchThreadgroups:MTLSizeMake(1, host_args.B, 2)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            break;
        case DecodeAttnRegime::kB1ShortT2Scalar:
            if (host_args.B != 1u) {
                if (err_out) *err_out = "DecodeAttnRegime::kB1ShortT2Scalar requires B == 1";
                return false;
            }
            if (use_tb3) {
                if (sel.sk == 1u && impl_->psoRegAluB1Sk1_8sgTb3 != nil) {
                    [enc setComputePipelineState:impl_->psoRegAluB1Sk1_8sgTb3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, kNumHeads)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    fused_sk_done = true;
                } else if (sel.sk <= 8u) {
                    [enc setComputePipelineState:impl_->psoRegAluB1Sk4FusedTb3];
                    [enc dispatchThreadgroups:MTLSizeMake(sel.sk, 1, kNumHeads)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    fused_sk_done = true;
                } else {
                    [enc setComputePipelineState:impl_->psoRegAluSkTb3];
                    [enc dispatchThreadgroups:MTLSizeMake(sel.sk, 1, kNumHeads)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    used_nax_tb3_fallback = true;
                }
            } else {
                [enc setComputePipelineState:impl_->psoB1ShortT2Scalar];
                [enc dispatchThreadgroups:MTLSizeMake(sel.sk, 1, kNumHeads)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                fused_sk_done = true;
            }
            break;
        case DecodeAttnRegime::kB1Htg4SkFused:
            if (host_args.B != 1u) {
                if (err_out) *err_out = "DecodeAttnRegime::kB1Htg4SkFused requires B == 1";
                return false;
            }
            if (use_tb3) {
                if (sel.sk == 1u && impl_->psoRegAluB1Sk1_8sgTb3 != nil) {
                    [enc setComputePipelineState:impl_->psoRegAluB1Sk1_8sgTb3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, kNumHeads)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    fused_sk_done = true;
                } else if (sel.sk <= 8u) {
                    [enc setComputePipelineState:impl_->psoRegAluB1Sk4FusedTb3];
                    [enc dispatchThreadgroups:MTLSizeMake(sel.sk, 1, kNumHeads)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    fused_sk_done = true;
                } else {
                    [enc setComputePipelineState:impl_->psoRegAluSkTb3];
                    [enc dispatchThreadgroups:MTLSizeMake(sel.sk, 1, kNumHeads)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    used_nax_tb3_fallback = true;
                }
            } else {
                [enc setComputePipelineState:impl_->psoB1Htg4SkFused];
                [enc dispatchThreadgroups:MTLSizeMake(sel.sk, 1, 16)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                fused_sk_done = true;
            }
            break;
        case DecodeAttnRegime::kNaxVariantB:
            if (use_tb3) {
                [enc setComputePipelineState:impl_->psoNaxH64Bk64Tb3];
                [enc dispatchThreadgroups:MTLSizeMake(sel.sk, host_args.B, 2)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                used_nax_tb3_fallback = true;
            } else {
                [enc setComputePipelineState:impl_->psoNaxVariantB];
                [enc dispatchThreadgroups:MTLSizeMake(sel.sk, host_args.B, 4)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            break;
        case DecodeAttnRegime::kA1Bk64Sk1:
        default:
            if (use_tb3) {
                [enc setComputePipelineState:impl_->psoNaxH64Bk64Tb3];
                [enc dispatchThreadgroups:MTLSizeMake(sel.sk, host_args.B, 2)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                used_nax_tb3_fallback = true;
            } else {
                [enc setComputePipelineState:impl_->psoA1Bk64Sk1];
                [enc dispatchThreadgroups:MTLSizeMake(sel.sk, host_args.B, 2)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            break;
    }

    if (!fused_sk_done && sel.sk > 1u && (used_nax_tb3_fallback || sel.regime != DecodeAttnRegime::kBk128VecSk1)) {
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
        [enc setComputePipelineState:(use_tb3 ? impl_->psoSplitkMergeTb3 : impl_->psoSplitkMerge)];
        [enc dispatchThreadgroups:MTLSizeMake(2, kNumHeads, host_args.B)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    return true;
}

void DecodeAttnDispatcher::encode_decode_write_win_ring(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t args_gpu_addr,
    uint32_t B)
{
    [arg_table setAddress:args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoDecodeWinWrite];
    // 132 uints per 528-byte row -> 1 threadgroup of 160 (82.5% active, multiple of 32; was 2x128 = 48.4% idle)
    [enc dispatchThreadgroups:MTLSizeMake(1, B, 1)
        threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
}

void DecodeAttnDispatcher::encode_prefill_write_win_ring_guarded(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t args_gpu_addr,
    uint32_t total_tokens)
{
    [arg_table setAddress:args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoPrefillWinWrite];
    // 132 uints per 528-byte row -> 1 threadgroup of 160 (82.5% active, multiple of 32; was 2x128 = 48.4% idle)
    [enc dispatchThreadgroups:MTLSizeMake(1, total_tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
}

void DecodeAttnDispatcher::encode_compressor_ratio2_fp32(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t args_gpu_addr,
    uint32_t B)
{
    [arg_table setAddress:args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoCompRatio2];
    [enc dispatchThreadgroups:MTLSizeMake(2, B, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void DecodeAttnDispatcher::encode_update_engram_hist_l0(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t args_gpu_addr,
    uint32_t B)
{
    [arg_table setAddress:args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoEngramHistL0];
    const uint32_t tgs = (B + 31u) / 32u;
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void DecodeAttnDispatcher::encode_append_page_row(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t args_gpu_addr,
    uint32_t B,
    uint32_t row_bytes)
{
    [arg_table setAddress:args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoAppendPageRow];
    const uint32_t u_cnt = row_bytes >> 2;
    const uint32_t tg_x  = (u_cnt + 31u) / 32u;
    [enc dispatchThreadgroups:MTLSizeMake(tg_x, B, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void DecodeAttnDispatcher::encode_verify_union_remap(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t union_args_gpu_addr,
    uint64_t unpack_args_gpu_addr,
    uint32_t B,
    uint32_t total_q,
    bool skip_union_if_b_le_2)
{
    if (!is_initialized() || !enc || !arg_table || B == 0u || total_q == 0u) return;
    // B <= 2 direct skip-union fast path (caller sets kVerifyUnpackDirectBLe2 on unpack!)
    if (skip_union_if_b_le_2 && B <= 2u) return;
    if (union_args_gpu_addr == 0ULL || unpack_args_gpu_addr == 0ULL) return;

    [arg_table setAddress:union_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoVerifyUnion];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    const uint64_t total_items = static_cast<uint64_t>(total_q) * static_cast<uint64_t>(kIdxTopK);
    const uint32_t remap_tgs = static_cast<uint32_t>((total_items + 255ULL) / 256ULL);
    [arg_table setAddress:unpack_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoVerifyRemap];
    [enc dispatchThreadgroups:MTLSizeMake(remap_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void DecodeAttnDispatcher::encode_verify_compute_union_base(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t union_base_args_gpu_addr)
{
    if (!is_initialized() || !enc || !arg_table || union_base_args_gpu_addr == 0ULL) return;
    [arg_table setAddress:union_base_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoVerifyUnionBase];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void DecodeAttnDispatcher::encode_verify_bf16_sk_sd2(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t q_gpu_addr,
    uint64_t win_bf_gpu_addr,
    uint64_t pool_bf_gpu_addr,
    uint64_t topk_gpu_addr,
    uint64_t tree_mask_u64_gpu_addr,
    uint64_t part_o_gpu_addr,
    uint64_t part_m_gpu_addr,
    uint64_t part_l_gpu_addr,
    uint64_t sinks_gpu_addr,
    uint64_t inline_rope_gpu_addr,
    uint64_t out_bf_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t total_q,
    uint32_t eff_sk,
    bool q_mxfp8)
{
    if (!is_initialized() || !enc || !arg_table || total_q == 0u || eff_sk == 0u ||
        q_gpu_addr == 0ULL || win_bf_gpu_addr == 0ULL || part_o_gpu_addr == 0ULL ||
        part_m_gpu_addr == 0ULL || part_l_gpu_addr == 0ULL || sinks_gpu_addr == 0ULL ||
        inline_rope_gpu_addr == 0ULL || out_bf_gpu_addr == 0ULL || params_gpu_addr == 0ULL) {
        return;
    }
    // R10: NEVER pass 0ULL into any MTL4ArgumentTable slot!
    const uint64_t safe_pool_addr = (pool_bf_gpu_addr != 0ULL) ? pool_bf_gpu_addr : win_bf_gpu_addr;
    const uint64_t safe_topk_addr = (topk_gpu_addr != 0ULL) ? topk_gpu_addr : params_gpu_addr;
    const uint64_t safe_mask_addr = (tree_mask_u64_gpu_addr != 0ULL) ? tree_mask_u64_gpu_addr : params_gpu_addr;

    [arg_table setAddress:q_gpu_addr      atIndex:0];
    [arg_table setAddress:win_bf_gpu_addr atIndex:1];
    [arg_table setAddress:safe_pool_addr  atIndex:2];
    [arg_table setAddress:safe_topk_addr  atIndex:3];
    [arg_table setAddress:safe_mask_addr  atIndex:4];
    [arg_table setAddress:part_o_gpu_addr atIndex:5];
    [arg_table setAddress:part_m_gpu_addr atIndex:6];
    [arg_table setAddress:part_l_gpu_addr atIndex:7];
    [arg_table setAddress:params_gpu_addr atIndex:8];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:(q_mxfp8 ? impl_->psoVerifyV3sBf16SkSd2QMxfp8 : impl_->psoVerifyV3sBf16SkSd2)];
    [enc dispatchThreadgroups:MTLSizeMake(eff_sk, total_q, 8)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:part_o_gpu_addr      atIndex:0];
    [arg_table setAddress:part_m_gpu_addr      atIndex:1];
    [arg_table setAddress:part_l_gpu_addr      atIndex:2];
    [arg_table setAddress:sinks_gpu_addr       atIndex:3];
    [arg_table setAddress:inline_rope_gpu_addr atIndex:4];
    [arg_table setAddress:safe_mask_addr       atIndex:5];
    [arg_table setAddress:out_bf_gpu_addr      atIndex:6];
    [arg_table setAddress:params_gpu_addr      atIndex:7];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoVerifyV3sSkMergeEpi];
    [enc dispatchThreadgroups:MTLSizeMake(kNumHeads, total_q, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void DecodeAttnDispatcher::encode_verify_fused_dedup_unpack(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t unpack_args_gpu_addr,
    uint32_t B,
    uint32_t max_rows_per_seq)
{
    if (!is_initialized() || !enc || !arg_table || unpack_args_gpu_addr == 0ULL || B == 0u || max_rows_per_seq == 0u) {
        return;
    }
    [arg_table setAddress:unpack_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoVerifyFusedUnpack];
    // 4 SGs/TG x 1 row/SG -> dispatch ceil(max_rows_per_seq / 4) TGs along x!
    const uint32_t tg_x = (max_rows_per_seq + 3u) >> 2;
    [enc dispatchThreadgroups:MTLSizeMake(tg_x, B, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

bool DecodeAttnDispatcher::encode_verify_fused_dedup_unpack_indirect(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t unpack_args_gpu_addr,
    uint64_t indirect_triple_gpu_addr,
    uint32_t flags)
{
    // Indirect grid X is (max_u + 3u) >> 2 (pooled rows only): never allow window unpack here!
    if ((flags & kVerifyUnpackWin) != 0u) {
        return false;
    }
    if (!is_initialized() || !enc || !arg_table || unpack_args_gpu_addr == 0ULL || indirect_triple_gpu_addr == 0ULL) {
        return false;
    }
    [arg_table setAddress:unpack_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoVerifyFusedUnpack];
    [enc dispatchThreadgroupsWithIndirectBuffer:indirect_triple_gpu_addr
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

void DecodeAttnDispatcher::encode_verify_batched_tree_v3_short_epi_indirect(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t q_gpu_addr,
    uint64_t win_bf_gpu_addr,
    uint64_t pool_bf_gpu_addr,
    uint64_t topk_gpu_addr,
    uint64_t sinks_gpu_addr,
    uint64_t rope_cos_or_params_gpu_addr,
    uint64_t rope_sin_opt_gpu_addr,
    uint64_t tree_mask_u64_gpu_addr,
    uint64_t out_bf_gpu_addr,
    uint64_t params_gpu_addr,
    uint64_t indirect_triple_gpu_addr,
    bool fuse_epi,
    bool q_mxfp8)
{
    if (!is_initialized() || !enc || !arg_table || indirect_triple_gpu_addr == 0ULL ||
        q_gpu_addr == 0ULL || win_bf_gpu_addr == 0ULL || sinks_gpu_addr == 0ULL ||
        rope_cos_or_params_gpu_addr == 0ULL || out_bf_gpu_addr == 0ULL || params_gpu_addr == 0ULL) {
        return;
    }
    if (q_mxfp8 && !fuse_epi) {
        std::fprintf(
            stderr,
            "FATAL(omlx::v41::encode_verify_batched_tree_v3_short_epi_indirect): q_mxfp8=true requires fuse_epi=true!\n");
        std::abort();
    }
    const uint64_t safe_pool_addr = (pool_bf_gpu_addr != 0ULL) ? pool_bf_gpu_addr : win_bf_gpu_addr;
    const uint64_t safe_topk_addr = (topk_gpu_addr != 0ULL) ? topk_gpu_addr : params_gpu_addr;
    const uint64_t safe_sin_addr  = (rope_sin_opt_gpu_addr != 0ULL) ? rope_sin_opt_gpu_addr : rope_cos_or_params_gpu_addr;
    const uint64_t safe_mask_addr = (tree_mask_u64_gpu_addr != 0ULL) ? tree_mask_u64_gpu_addr : params_gpu_addr;

    [arg_table setAddress:q_gpu_addr                  atIndex:0];
    [arg_table setAddress:win_bf_gpu_addr             atIndex:1];
    [arg_table setAddress:safe_pool_addr              atIndex:2];
    [arg_table setAddress:safe_topk_addr              atIndex:3];
    [arg_table setAddress:sinks_gpu_addr              atIndex:4];
    [arg_table setAddress:rope_cos_or_params_gpu_addr atIndex:5];
    [arg_table setAddress:safe_sin_addr               atIndex:6];
    [arg_table setAddress:safe_mask_addr              atIndex:7];
    [arg_table setAddress:out_bf_gpu_addr             atIndex:8];
    [arg_table setAddress:params_gpu_addr             atIndex:9];
    [enc setArgumentTable:arg_table];
    id<MTLComputePipelineState> pso = q_mxfp8
        ? impl_->psoVerifyV3ShortEpiQMxfp8
        : (fuse_epi ? impl_->psoVerifyV3ShortEpi : impl_->psoVerifyV3ShortRaw);
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroupsWithIndirectBuffer:indirect_triple_gpu_addr
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void DecodeAttnDispatcher::encode_verify_batched_tree_v3_short_epi(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t q_gpu_addr,
    uint64_t win_bf_gpu_addr,
    uint64_t pool_bf_gpu_addr,
    uint64_t topk_gpu_addr,
    uint64_t sinks_gpu_addr,
    uint64_t rope_cos_or_params_gpu_addr,
    uint64_t rope_sin_opt_gpu_addr,
    uint64_t tree_mask_u64_gpu_addr,
    uint64_t out_bf_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t total_q,
    bool fuse_epi,
    bool q_mxfp8)
{
    if (!is_initialized() || !enc || !arg_table || total_q == 0u ||
        q_gpu_addr == 0ULL || win_bf_gpu_addr == 0ULL || sinks_gpu_addr == 0ULL ||
        rope_cos_or_params_gpu_addr == 0ULL || out_bf_gpu_addr == 0ULL || params_gpu_addr == 0ULL) {
        return;
    }
    if (q_mxfp8 && !fuse_epi) {
        std::fprintf(
            stderr,
            "FATAL(omlx::v41::encode_verify_batched_tree_v3_short_epi): q_mxfp8=true requires fuse_epi=true "
            "(silent BF16 PSO dispatch over 528 B/head MXFP8 q_buf forbidden!)\n");
        std::abort();
    }
    // R10: NEVER pass 0ULL into any MTL4ArgumentTable slot!
    const uint64_t safe_pool_addr = (pool_bf_gpu_addr != 0ULL) ? pool_bf_gpu_addr : win_bf_gpu_addr;
    const uint64_t safe_topk_addr = (topk_gpu_addr != 0ULL) ? topk_gpu_addr : params_gpu_addr;
    const uint64_t safe_sin_addr  = (rope_sin_opt_gpu_addr != 0ULL) ? rope_sin_opt_gpu_addr : rope_cos_or_params_gpu_addr;
    const uint64_t safe_mask_addr = (tree_mask_u64_gpu_addr != 0ULL) ? tree_mask_u64_gpu_addr : params_gpu_addr;

    [arg_table setAddress:q_gpu_addr                  atIndex:0];
    [arg_table setAddress:win_bf_gpu_addr             atIndex:1];
    [arg_table setAddress:safe_pool_addr              atIndex:2];
    [arg_table setAddress:safe_topk_addr              atIndex:3];
    [arg_table setAddress:sinks_gpu_addr              atIndex:4];
    [arg_table setAddress:rope_cos_or_params_gpu_addr atIndex:5];
    [arg_table setAddress:safe_sin_addr               atIndex:6];
    [arg_table setAddress:safe_mask_addr              atIndex:7];
    [arg_table setAddress:out_bf_gpu_addr             atIndex:8];
    [arg_table setAddress:params_gpu_addr             atIndex:9];
    [enc setArgumentTable:arg_table];
    if (!q_mxfp8 && impl_->useVerify1x8) {
        [enc setComputePipelineState:(fuse_epi ? impl_->psoVerifyV3Short1x8Epi : impl_->psoVerifyV3Short1x8Raw)];
        [enc dispatchThreadgroups:MTLSizeMake(4, total_q, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        id<MTLComputePipelineState> pso = q_mxfp8
            ? impl_->psoVerifyV3ShortEpiQMxfp8
            : (fuse_epi ? impl_->psoVerifyV3ShortEpi : impl_->psoVerifyV3ShortRaw);
        [enc setComputePipelineState:pso];
        [enc dispatchThreadgroups:MTLSizeMake(2, total_q, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void DecodeAttnDispatcher::encode_verify_ragged_union_plan_and_remap(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t union_args_gpu_addr,
    uint64_t plan_args_gpu_addr,
    uint64_t unpack_args_gpu_addr,
    uint32_t B,
    uint32_t total_q)
{
    if (!is_initialized() || !enc || !arg_table || B == 0u || total_q == 0u ||
        union_args_gpu_addr == 0ULL || plan_args_gpu_addr == 0ULL || unpack_args_gpu_addr == 0ULL) {
        return;
    }

    [arg_table setAddress:union_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoVerifyUnion];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:plan_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoVerifyRaggedPlan];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:plan_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoVerifyRaggedScatter];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    const uint64_t total_items = static_cast<uint64_t>(total_q) * static_cast<uint64_t>(kIdxTopK);
    const uint32_t remap_tgs = static_cast<uint32_t>((total_items + 255ULL) / 256ULL);
    [arg_table setAddress:unpack_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoVerifyRemap];
    [enc dispatchThreadgroups:MTLSizeMake(remap_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void DecodeAttnDispatcher::encode_verify_pool_unpack_flat1d_indirect(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t unpack_args_gpu_addr,
    uint64_t indirect_args_gpu_addr)
{
    if (!is_initialized() || !enc || !arg_table ||
        unpack_args_gpu_addr == 0ULL || indirect_args_gpu_addr == 0ULL) {
        return;
    }
    [arg_table setAddress:unpack_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoVerifyPoolUnpackFlat];
    [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args_gpu_addr
                           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

bool DecodeAttnDispatcher::encode_verify_rt3_global_dedup_wave1(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t rt3_args_gpu_addr,
    uint32_t B,
    uint64_t owner_tenant_mask,
    std::string* err_out)
{
    if (!is_initialized() || !enc || !arg_table || rt3_args_gpu_addr == 0ULL || B == 0u) {
        if (err_out) *err_out = "encode_verify_rt3_global_dedup_wave1: invalid args or uninitialized";
        return false;
    }
    if (!rt3_tenant_isolation_ok(owner_tenant_mask)) {
        if (err_out) {
            *err_out = "encode_verify_rt3_global_dedup_wave1: cross-tenant phys_page rejected (popcount != 1)";
        }
        return false;
    }
    [arg_table setAddress:rt3_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoRt3InsertTtas];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

void DecodeAttnDispatcher::encode_verify_rt3_global_dedup_wave2(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t rt3_args_gpu_addr,
    uint32_t total_q,
    uint32_t persistent_tgs)
{
    if (!is_initialized() || !enc || !arg_table || rt3_args_gpu_addr == 0ULL || total_q == 0u) {
        return;
    }
    [arg_table setAddress:rt3_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoRt3RemapGlobal];
    const uint64_t total_items = static_cast<uint64_t>(total_q) * static_cast<uint64_t>(kIdxTopK);
    const uint32_t remap_tgs = static_cast<uint32_t>((total_items + 255ULL) / 256ULL);
    [enc dispatchThreadgroups:MTLSizeMake(remap_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:impl_->psoRt3UnpackPersist];
    const uint32_t tgs = (persistent_tgs > 0u) ? persistent_tgs : 320u;
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DecodeAttnDispatcher::encode_rt3_zero_u32(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t dst_gpu_addr,
    uint64_t count_param_gpu_addr,
    uint32_t count_u32)
{
    if (!is_initialized() || !enc || !arg_table ||
        dst_gpu_addr == 0ULL || count_param_gpu_addr == 0ULL || count_u32 == 0u) {
        return;
    }
    [arg_table setAddress:dst_gpu_addr atIndex:0];
    [arg_table setAddress:count_param_gpu_addr atIndex:1];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoRt3ZeroU32];
    const uint32_t tgs = (count_u32 + 255u) >> 8;
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void DecodeAttnDispatcher::encode_verify_commit_accepted(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t commit_args_gpu_addr,
    uint32_t B)
{
    if (!is_initialized() || !enc || !arg_table || commit_args_gpu_addr == 0ULL || B == 0u) return;
    [arg_table setAddress:commit_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoVerifyCommit];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void DecodeAttnDispatcher::encode_turbo_rotated_decode_attention(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t turbo_args_gpu_addr,
    uint32_t B)
{
    if (!is_initialized() || !enc || !arg_table || turbo_args_gpu_addr == 0ULL || B == 0u ||
        !impl_->psoTurboRotatedAttn) {
        return;
    }
    [arg_table setAddress:turbo_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoTurboRotatedAttn];
    [enc dispatchThreadgroups:MTLSizeMake(B, kNumHeads, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void DecodeAttnDispatcher::encode_turbo_rotated_verify_attention(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t turbo_verify_args_gpu_addr,
    uint32_t total_q)
{
    if (!is_initialized() || !enc || !arg_table || turbo_verify_args_gpu_addr == 0ULL || total_q == 0u ||
        !impl_->psoTurboRotatedVerifyAttn) {
        return;
    }
    [arg_table setAddress:turbo_verify_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->psoTurboRotatedVerifyAttn];
    [enc dispatchThreadgroups:MTLSizeMake(total_q, kNumHeads, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static V41DecodeAttnArgs make_decode_args(
    const BatchedV41StatePool& sp_abi,
    uint64_t q_addr, uint64_t sink_addr, uint64_t cos_addr, uint64_t sin_addr,
    uint64_t active_slots_addr, uint64_t out_addr,
    uint32_t B, uint32_t layer_idx, uint32_t sk, bool do_epilogue)
{
    V41DecodeAttnArgs a{};
    std::memset(&a, 0, sizeof(a));
    a.Q              = q_addr;
    a.win_ring       = sp_abi.win_ring_ptr;
    for (int s = 0; s < 16; ++s) a.kv_slabs[s] = sp_abi.kv_page_slab_ptrs[s];
    a.page_table     = sp_abi.page_table_ptr;
    a.topk_idx       = 0; // filled by caller from pool->topk_idx_buffer().gpuAddress
    a.slot_pos       = sp_abi.slot_pos_ptr;
    a.active_slots   = active_slots_addr;
    a.attn_sink      = sink_addr;
    a.rope_cos       = cos_addr;
    a.rope_sin       = sin_addr;
    a.part_o         = sp_abi.splitk_part_o_ptr;
    a.part_m         = sp_abi.splitk_part_m_ptr;
    a.part_l         = sp_abi.splitk_part_l_ptr;
    a.out_bf         = out_addr;
    a.B              = B;
    a.layer_idx      = layer_idx;
    a.kv_src_idx     = layer_kv_src_idx(layer_idx);
    a.ratio          = layer_compress_ratio(layer_idx);
    a.SK             = sk;
    a.do_epilogue    = do_epilogue ? 1u : 0u;
    a.kv_slab_shift  = sp_abi.kv_slab_shift;
    a.kv_slab_mask   = sp_abi.kv_slab_mask;
    a.n_kv_pages_cap = sp_abi.n_kv_pages_cap;
    a.max_batch      = sp_abi.max_batch;
    return a;
}

bool DecodeAttnDispatcher::run_decode_attention_sync(
    const uint16_t* q_bf16,
    const float*    attn_sink,
    const float*    rope_cos,
    const float*    rope_sin,
    const uint16_t* active_slots,
    uint32_t        B,
    uint32_t        layer_idx,
    bool            do_epilogue,
    uint16_t*       out_bf16,
    DecodeAttnRegime override_regime,
    uint32_t        override_sk,
    std::string*    err_out)
{
    @autoreleasepool {
        if (!is_initialized() || !q_bf16 || !attn_sink || !rope_cos || !rope_sin || !out_bf16) {
            if (err_out) *err_out = "Invalid arguments or uninitialized DecodeAttnDispatcher";
            return false;
        }
        const uint32_t ms = impl_->pool->max_slots();
        if (B == 0u || B > ms || layer_idx >= kNumLayers) {
            if (err_out) *err_out = "B or layer_idx out of bounds (max_slots=" + std::to_string(ms) + ")";
            return false;
        }
        if (active_slots) {
            for (uint32_t b = 0u; b < B; ++b) {
                if (active_slots[b] >= ms) {
                    if (err_out) *err_out = "active_slots[" + std::to_string(b) + "] exceeds max_slots=" + std::to_string(ms);
                    return false;
                }
            }
        }

        std::memcpy(impl_->bQ.contents, q_bf16, static_cast<size_t>(B) * kNumHeads * kHeadDim * sizeof(uint16_t));
        std::memcpy(impl_->bSink.contents, attn_sink, kNumHeads * sizeof(float));
        std::memcpy(impl_->bCos.contents, rope_cos, static_cast<size_t>(B) * 32u * sizeof(float));
        std::memcpy(impl_->bSin.contents, rope_sin, static_cast<size_t>(B) * 32u * sizeof(float));

        uint64_t active_slots_addr = 0;
        const int32_t* sp_pos = impl_->pool->slot_pos_data();
        int32_t max_pos = -1;
        bool all_c_len_zero = true;
        const uint32_t ratio = layer_compress_ratio(layer_idx);
        if (active_slots) {
            std::memcpy(impl_->bActiveSlots.contents, active_slots, static_cast<size_t>(B) * sizeof(uint16_t));
            active_slots_addr = impl_->bActiveSlots.gpuAddress;
            for (uint32_t b = 0; b < B; ++b) {
                int32_t p = sp_pos[active_slots[b]];
                if (p > max_pos) max_pos = p;
                if (compute_c_len(p, ratio) > 0u) all_c_len_zero = false;
            }
        } else {
            for (uint32_t b = 0; b < B; ++b) {
                int32_t p = sp_pos[b];
                if (p > max_pos) max_pos = p;
                if (compute_c_len(p, ratio) > 0u) all_c_len_zero = false;
            }
        }

        const DecodeAttnSelection sel = select_decode_attn_regime(
            B, ratio, max_pos, all_c_len_zero, override_regime, override_sk, impl_->b1Sk1MaxPos);

        V41DecodeAttnArgs args = make_decode_args(
            impl_->pool->abi(),
            impl_->bQ.gpuAddress, impl_->bSink.gpuAddress, impl_->bCos.gpuAddress, impl_->bSin.gpuAddress,
            active_slots_addr, impl_->bOutBf.gpuAddress,
            B, layer_idx, sel.sk, do_epilogue);
        args.topk_idx = impl_->pool->topk_idx_buffer().gpuAddress;

        std::memcpy(impl_->bArgsRing.contents, &args, sizeof(args));
        std::memset(impl_->bOutBf.contents, 0, static_cast<size_t>(B) * kNumHeads * kHeadDim * sizeof(uint16_t));

        [impl_->cmdAlloc reset];
        [impl_->cmdBuf beginCommandBufferWithAllocator:impl_->cmdAlloc];
        id<MTL4ComputeCommandEncoder> enc = [impl_->cmdBuf computeCommandEncoder];
        bool ok = encode_decode_attention(enc, impl_->argTable, impl_->bArgsRing.gpuAddress, args,
                                          max_pos, all_c_len_zero, override_regime, override_sk, err_out);
        [enc endEncoding];
        [impl_->cmdBuf endCommandBuffer];
        if (!ok) return false;

        id<MTL4CommandBuffer> cbs[1] = {impl_->cmdBuf};
        [impl_->queue commit:cbs count:1];
        impl_->wait_queue_sync();

        std::memcpy(out_bf16, impl_->bOutBf.contents, static_cast<size_t>(B) * kNumHeads * kHeadDim * sizeof(uint16_t));
        return true;
    }
}

bool DecodeAttnDispatcher::run_prefill_win_ring_guarded_sync(
    const uint8_t*      packed_in,
    const MultiSeqMeta& meta,
    uint32_t            layer_idx,
    std::string*        err_out)
{
    @autoreleasepool {
        const uint32_t ms = impl_->pool->max_slots();
        if (!is_initialized() || !packed_in || meta.total_tokens == 0u ||
            meta.total_tokens > kMaxPrefillChunk || layer_idx >= kNumLayers ||
            meta.num_seqs > ms) {
            if (err_out) *err_out = "Invalid arguments to run_prefill_win_ring_guarded_sync";
            return false;
        }
        for (uint32_t s = 0u; s < meta.num_seqs; ++s) {
            if (meta.slot_id[s] >= ms) {
                if (err_out) *err_out = "meta.slot_id[" + std::to_string(s) + "] exceeds max_slots=" + std::to_string(ms);
                return false;
            }
        }
        std::memcpy(impl_->bMiscIn.contents, packed_in, static_cast<size_t>(meta.total_tokens) * kWinRowBytes);
        std::memcpy(impl_->bMultiSeq.contents, &meta, sizeof(MultiSeqMeta));

        V41PrefillWinWriteArgs args{};
        std::memset(&args, 0, sizeof(args));
        args.packed_in    = impl_->bMiscIn.gpuAddress;
        args.win_ring     = impl_->pool->abi().win_ring_ptr;
        args.meta         = impl_->bMultiSeq.gpuAddress;
        args.layer_idx    = layer_idx;
        args.total_tokens = meta.total_tokens;
        args.max_batch    = impl_->pool->abi().max_batch;
        std::memcpy(impl_->bArgsRing.contents, &args, sizeof(args));

        [impl_->cmdAlloc reset];
        [impl_->cmdBuf beginCommandBufferWithAllocator:impl_->cmdAlloc];
        id<MTL4ComputeCommandEncoder> enc = [impl_->cmdBuf computeCommandEncoder];
        encode_prefill_write_win_ring_guarded(enc, impl_->argTable, impl_->bArgsRing.gpuAddress, meta.total_tokens);
        [enc endEncoding];
        [impl_->cmdBuf endCommandBuffer];

        id<MTL4CommandBuffer> cbs[1] = {impl_->cmdBuf};
        [impl_->queue commit:cbs count:1];
        impl_->wait_queue_sync();
        return true;
    }
}

bool DecodeAttnDispatcher::run_decode_win_ring_write_sync(
    const uint8_t*  packed_in,
    const uint16_t* active_slots,
    uint32_t        B,
    uint32_t        layer_idx,
    std::string*    err_out)
{
    @autoreleasepool {
        const uint32_t ms = is_initialized() ? impl_->pool->max_slots() : 0u;
        if (!is_initialized() || !packed_in || B == 0u || B > ms || layer_idx >= kNumLayers) {
            if (err_out) *err_out = "Invalid arguments to run_decode_win_ring_write_sync";
            return false;
        }
        if (active_slots) {
            for (uint32_t b = 0u; b < B; ++b) {
                if (active_slots[b] >= ms) {
                    if (err_out) *err_out = "run_decode_win_ring_write_sync: active_slots out of bounds";
                    return false;
                }
            }
        }
        std::memcpy(impl_->bMiscIn.contents, packed_in, static_cast<size_t>(B) * kWinRowBytes);
        uint64_t active_slots_addr = 0;
        if (active_slots) {
            std::memcpy(impl_->bActiveSlots.contents, active_slots, static_cast<size_t>(B) * sizeof(uint16_t));
            active_slots_addr = impl_->bActiveSlots.gpuAddress;
        }

        V41WinRingWriteArgs args{};
        std::memset(&args, 0, sizeof(args));
        args.packed_in    = impl_->bMiscIn.gpuAddress;
        args.win_ring     = impl_->pool->abi().win_ring_ptr;
        args.slot_pos     = impl_->pool->abi().slot_pos_ptr;
        args.active_slots = active_slots_addr;
        args.B            = B;
        args.layer_idx    = layer_idx;
        args.max_batch    = impl_->pool->abi().max_batch;
        std::memcpy(impl_->bArgsRing.contents, &args, sizeof(args));

        [impl_->cmdAlloc reset];
        [impl_->cmdBuf beginCommandBufferWithAllocator:impl_->cmdAlloc];
        id<MTL4ComputeCommandEncoder> enc = [impl_->cmdBuf computeCommandEncoder];
        encode_decode_write_win_ring(enc, impl_->argTable, impl_->bArgsRing.gpuAddress, B);
        [enc endEncoding];
        [impl_->cmdBuf endCommandBuffer];

        id<MTL4CommandBuffer> cbs[1] = {impl_->cmdBuf};
        [impl_->queue commit:cbs count:1];
        impl_->wait_queue_sync();
        return true;
    }
}

bool DecodeAttnDispatcher::run_compressor_ratio2_sync(
    const float*    kv_in,
    const float*    gate_in,
    const uint16_t* active_slots,
    uint32_t        B,
    uint32_t        ratio2_idx,
    float*          pooled_out,
    std::string*    err_out)
{
    @autoreleasepool {
        const uint32_t ms = is_initialized() ? impl_->pool->max_slots() : 0u;
        if (!is_initialized() || !kv_in || !gate_in || !pooled_out ||
            B == 0u || B > ms || ratio2_idx >= kNumRatio2SrcLayers) {
            if (err_out) *err_out = "Invalid arguments to run_compressor_ratio2_sync";
            return false;
        }
        if (active_slots) {
            for (uint32_t b = 0u; b < B; ++b) {
                if (active_slots[b] >= ms) {
                    if (err_out) *err_out = "run_compressor_ratio2_sync: active_slots out of bounds";
                    return false;
                }
            }
        }
        const size_t bytes = static_cast<size_t>(B) * kHeadDim * sizeof(float);
        std::memcpy(impl_->bMiscIn.contents, kv_in, bytes);
        std::memcpy(impl_->bMiscAux.contents, gate_in, bytes);
        std::memset(impl_->bMiscOut.contents, 0, bytes);

        uint64_t active_slots_addr = 0;
        if (active_slots) {
            std::memcpy(impl_->bActiveSlots.contents, active_slots, static_cast<size_t>(B) * sizeof(uint16_t));
            active_slots_addr = impl_->bActiveSlots.gpuAddress;
        }

        V41CompressorArgs args{};
        std::memset(&args, 0, sizeof(args));
        args.kv_in        = impl_->bMiscIn.gpuAddress;
        args.gate_in      = impl_->bMiscAux.gpuAddress;
        args.partial_kv   = impl_->pool->abi().partial_kv_fp32_ptr;
        args.partial_gate = impl_->pool->abi().partial_gate_fp32_ptr;
        args.pooled_out   = impl_->bMiscOut.gpuAddress;
        args.slot_pos     = impl_->pool->abi().slot_pos_ptr;
        args.active_slots = active_slots_addr;
        args.B            = B;
        args.ratio2_idx   = static_cast<uint16_t>(ratio2_idx);
        args.max_batch    = static_cast<uint16_t>(ms);
        std::memcpy(impl_->bArgsRing.contents, &args, sizeof(args));

        [impl_->cmdAlloc reset];
        [impl_->cmdBuf beginCommandBufferWithAllocator:impl_->cmdAlloc];
        id<MTL4ComputeCommandEncoder> enc = [impl_->cmdBuf computeCommandEncoder];
        encode_compressor_ratio2_fp32(enc, impl_->argTable, impl_->bArgsRing.gpuAddress, B);
        [enc endEncoding];
        [impl_->cmdBuf endCommandBuffer];

        id<MTL4CommandBuffer> cbs[1] = {impl_->cmdBuf};
        [impl_->queue commit:cbs count:1];
        impl_->wait_queue_sync();

        std::memcpy(pooled_out, impl_->bMiscOut.contents, bytes);
        return true;
    }
}

bool DecodeAttnDispatcher::run_engram_hist_update_sync(
    const int64_t*  new_token_ids,
    const uint16_t* active_slots,
    uint32_t        B,
    std::string*    err_out)
{
    @autoreleasepool {
        const uint32_t ms = is_initialized() ? impl_->pool->max_slots() : 0u;
        if (!is_initialized() || !new_token_ids || B == 0u || B > ms) {
            if (err_out) *err_out = "Invalid arguments to run_engram_hist_update_sync";
            return false;
        }
        if (active_slots) {
            for (uint32_t b = 0u; b < B; ++b) {
                if (active_slots[b] >= ms) {
                    if (err_out) *err_out = "run_engram_hist_update_sync: active_slots out of bounds";
                    return false;
                }
            }
        }
        std::memcpy(impl_->bMiscIn.contents, new_token_ids, static_cast<size_t>(B) * sizeof(int64_t));
        uint64_t active_slots_addr = 0;
        if (active_slots) {
            std::memcpy(impl_->bActiveSlots.contents, active_slots, static_cast<size_t>(B) * sizeof(uint16_t));
            active_slots_addr = impl_->bActiveSlots.gpuAddress;
        }

        V41EngramHistArgs args{};
        std::memset(&args, 0, sizeof(args));
        args.engram_hist   = impl_->pool->abi().engram_hist_ptr;
        args.new_token_ids = impl_->bMiscIn.gpuAddress;
        args.active_slots  = active_slots_addr;
        args.B             = B;
        args.max_batch     = ms;
        std::memcpy(impl_->bArgsRing.contents, &args, sizeof(args));

        [impl_->cmdAlloc reset];
        [impl_->cmdBuf beginCommandBufferWithAllocator:impl_->cmdAlloc];
        id<MTL4ComputeCommandEncoder> enc = [impl_->cmdBuf computeCommandEncoder];
        encode_update_engram_hist_l0(enc, impl_->argTable, impl_->bArgsRing.gpuAddress, B);
        [enc endEncoding];
        [impl_->cmdBuf endCommandBuffer];

        id<MTL4CommandBuffer> cbs[1] = {impl_->cmdBuf};
        [impl_->queue commit:cbs count:1];
        impl_->wait_queue_sync();
        return true;
    }
}

DecodeAttnBenchResult DecodeAttnDispatcher::benchmark_40l_decode_attn(
    const uint16_t*  q_bf16,
    const float*     attn_sink,
    const float*     rope_cos,
    const float*     rope_sin,
    const uint16_t*  active_slots,
    uint32_t         B,
    bool             do_epilogue,
    int              warmup_iters,
    int              bench_iters,
    DecodeAttnRegime override_regime,
    uint32_t         override_sk)
{
    DecodeAttnBenchResult res{};
    @autoreleasepool {
        const uint32_t ms = is_initialized() ? impl_->pool->max_slots() : 0u;
        if (!is_initialized() || !q_bf16 || !attn_sink || !rope_cos || !rope_sin || B == 0u || B > ms) {
            res.error = "Invalid arguments or uninitialized DecodeAttnDispatcher";
            return res;
        }
        if (active_slots) {
            for (uint32_t b = 0u; b < B; ++b) {
                if (active_slots[b] >= ms) {
                    res.error = "benchmark_40l_decode_attn: active_slots out of bounds";
                    return res;
                }
            }
        }

        std::memcpy(impl_->bQ.contents, q_bf16, static_cast<size_t>(B) * kNumHeads * kHeadDim * sizeof(uint16_t));
        std::memcpy(impl_->bSink.contents, attn_sink, kNumHeads * sizeof(float));
        std::memcpy(impl_->bCos.contents, rope_cos, static_cast<size_t>(B) * 32u * sizeof(float));
        std::memcpy(impl_->bSin.contents, rope_sin, static_cast<size_t>(B) * 32u * sizeof(float));

        uint64_t active_slots_addr = 0;
        const int32_t* sp_pos = impl_->pool->slot_pos_data();
        int32_t max_pos = -1;
        if (active_slots) {
            std::memcpy(impl_->bActiveSlots.contents, active_slots, static_cast<size_t>(B) * sizeof(uint16_t));
            active_slots_addr = impl_->bActiveSlots.gpuAddress;
            for (uint32_t b = 0; b < B; ++b) {
                if (sp_pos[active_slots[b]] > max_pos) max_pos = sp_pos[active_slots[b]];
            }
        } else {
            for (uint32_t b = 0; b < B; ++b) {
                if (sp_pos[b] > max_pos) max_pos = sp_pos[b];
            }
        }

        auto* args_arr = static_cast<V41DecodeAttnArgs*>(impl_->bArgsRing.contents);
        bool all_zero_per_layer[kNumLayers];
        for (uint32_t l = 0; l < kNumLayers; ++l) {
            const uint32_t ratio = layer_compress_ratio(l);
            bool cz = true;
            for (uint32_t b = 0; b < B; ++b) {
                int32_t p = active_slots ? sp_pos[active_slots[b]] : sp_pos[b];
                if (compute_c_len(p, ratio) > 0u) { cz = false; break; }
            }
            all_zero_per_layer[l] = cz;
            DecodeAttnSelection sel = select_decode_attn_regime(
                B, ratio, max_pos, cz, override_regime, override_sk, impl_->b1Sk1MaxPos);
            if (l == 0u) { res.regime_l0 = static_cast<uint32_t>(sel.regime); res.sk_l0 = sel.sk; }
            if (l == 2u) { res.regime_l2 = static_cast<uint32_t>(sel.regime); res.sk_l2 = sel.sk; }
            args_arr[l] = make_decode_args(
                impl_->pool->abi(),
                impl_->bQ.gpuAddress, impl_->bSink.gpuAddress, impl_->bCos.gpuAddress, impl_->bSin.gpuAddress,
                active_slots_addr, impl_->bOutBf.gpuAddress,
                B, l, sel.sk, do_epilogue);
            args_arr[l].topk_idx = impl_->pool->topk_idx_buffer().gpuAddress;
        }

        const int warm = std::max(warmup_iters, 1);
        const int runs = std::max(bench_iters, 1);
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(runs));

        for (int it = -warm; it < runs; ++it) {
            [impl_->cmdAlloc reset];
            [impl_->cmdBuf beginCommandBufferWithAllocator:impl_->cmdAlloc];
            id<MTL4ComputeCommandEncoder> enc = [impl_->cmdBuf computeCommandEncoder];

            for (uint32_t l = 0; l < kNumLayers; ++l) {
                std::string err;
                const uint64_t addr = impl_->bArgsRing.gpuAddress + static_cast<uint64_t>(l) * sizeof(V41DecodeAttnArgs);
                if (!encode_decode_attention(enc, impl_->argTable, addr, args_arr[l],
                                             max_pos, all_zero_per_layer[l],
                                             override_regime, override_sk, &err)) {
                    [enc endEncoding];
                    [impl_->cmdBuf endCommandBuffer];
                    res.error = err;
                    return res;
                }
                if (l + 1u < kNumLayers) {
                    [enc barrierAfterEncoderStages:MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                }
            }
            [enc endEncoding];
            [impl_->cmdBuf endCommandBuffer];

            __block double gpu_ms = 0.0;
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            MTL4CommitOptions* co = [MTL4CommitOptions new];
            [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                gpu_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
                dispatch_semaphore_signal(sem);
            }];
            id<MTL4CommandBuffer> cbs[1] = {impl_->cmdBuf};
            [impl_->queue commit:cbs count:1 options:co];
            impl_->wait_queue_sync();
            dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5LL * NSEC_PER_SEC));

            if (it >= 0) samples.push_back(gpu_ms);
        }

        if (samples.empty()) {
            res.error = "benchmark_40l_decode_attn: zero timing samples collected";
            return res;
        }
        std::sort(samples.begin(), samples.end());
        res.gpu_40l_med_ms   = samples[samples.size() / 2];
        res.gpu_40l_min_ms   = samples.front();
        res.gpu_per_layer_us = (res.gpu_40l_med_ms * 1000.0) / static_cast<double>(kNumLayers);
        res.ok = true;
        return res;
    }
}

} // namespace omlx::v41

// ============================================================================
// EXTERN "C" IMPLEMENTATION FOR statepool_bridge.py
// ============================================================================

struct V41P2Handle {
    omlx::v41::StatePoolManager     pool;
    omlx::v41::DecodeAttnDispatcher disp;
};

static void write_err(char* buf, size_t len, const std::string& msg) {
    if (!buf || len == 0) return;
    std::snprintf(buf, len, "%s", msg.c_str());
}

extern "C" {

V41P2Handle* v41_p2_create(const char* shader_dir, uint32_t n_kv_pages_cap, uint32_t n_idx_pages_cap,
                           char* err_buf, size_t err_buf_len) {
    return v41_p2_create_ex(shader_dir, n_kv_pages_cap, n_idx_pages_cap,
                            kDefaultKvSlabShift, kDefaultIdxSlabShift,
                            err_buf, err_buf_len);
}

V41P2Handle* v41_p2_create_ex(const char* shader_dir, uint32_t n_kv_pages_cap, uint32_t n_idx_pages_cap,
                              uint32_t kv_slab_shift, uint32_t idx_slab_shift,
                              char* err_buf, size_t err_buf_len) {
    if (!shader_dir) {
        write_err(err_buf, err_buf_len, "shader_dir is null");
        return nullptr;
    }
    auto* h = new V41P2Handle();
    omlx::v41::StatePoolConfig cfg{};
    cfg.n_kv_pages_cap  = n_kv_pages_cap;
    cfg.n_idx_pages_cap = n_idx_pages_cap;
    cfg.kv_slab_shift   = kv_slab_shift;
    cfg.idx_slab_shift  = idx_slab_shift;
    std::string err;
    if (!h->pool.init(cfg, &err)) {
        write_err(err_buf, err_buf_len, err);
        delete h;
        return nullptr;
    }
    if (!h->disp.init(&h->pool, std::string(shader_dir), &err)) {
        write_err(err_buf, err_buf_len, err);
        delete h;
        return nullptr;
    }
    return h;
}

int v41_p2_get_slab_residency_counts(const V41P2Handle* h, uint32_t* kv_sets, uint32_t* idx_sets) {
    if (!h || !h->pool.is_initialized()) return -1;
    auto m = h->pool.metrics();
    if (kv_sets)  *kv_sets  = m.kv_residency_set_count;
    if (idx_sets) *idx_sets = m.idx_residency_set_count;
    return 0;
}

int v41_p2_verify_shared_runtime_injection(const char* shader_dir, char* err_buf, size_t err_buf_len) {
    @autoreleasepool {
        if (!shader_dir) {
            write_err(err_buf, err_buf_len, "shader_dir is null");
            return -1;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            write_err(err_buf, err_buf_len, "MTLCreateSystemDefaultDevice returned nil");
            return -1;
        }
        NSError* ns_err = nil;
        id<MTL4CommandQueue> shared_q = [dev newMTL4CommandQueue];
        id<MTL4Compiler>     shared_c = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&ns_err];
        if (!shared_q || !shared_c) {
            write_err(err_buf, err_buf_len, "Failed to create shared MTL4CommandQueue / MTL4Compiler");
            return -1;
        }

        omlx::v41::StatePoolManager pool;
        omlx::v41::StatePoolConfig cfg{};
        cfg.n_kv_pages_cap  = 512u;
        cfg.n_idx_pages_cap = 512u;
        cfg.kv_slab_shift   = 7u;  // 128 pages/slab -> 4 KV slabs -> Design B: 2 grouped KV MTLResidencySets (slabs 0..2, slab 3)!
        cfg.idx_slab_shift  = 8u;  // 256 pages/slab -> 2 Idx slabs -> Design B: 1 grouped Idx MTLResidencySet!
        std::string err;
        if (!pool.init_with_device(cfg, dev, &err)) {
            write_err(err_buf, err_buf_len, err);
            return -1;
        }
        const uint32_t n_slabs = static_cast<uint32_t>(pool.kv_slab_buffers().size());
        const uint64_t slab0_bytes = n_slabs > 0u ? static_cast<uint64_t>(pool.kv_slab_buffers()[0].length) : 0ULL;
        const uint32_t g0 = v41_kv_group0_slab_count(n_slabs, slab0_bytes);
        const size_t expected_kv_sets = (g0 < n_slabs) ? 2u : 1u;
        if (pool.kv_slab_residency_sets().size() != expected_kv_sets || pool.idx_slab_residency_sets().size() != 1u) {
            write_err(err_buf, err_buf_len, "Design B grouped MTLResidencySet count mismatch");
            return -1;
        }

        omlx::v41::DecodeAttnDispatcher disp;
        if (!disp.init_with_shared_runtime(&pool, std::string(shader_dir), dev, shared_q, shared_c, &err)) {
            write_err(err_buf, err_buf_len, err);
            return -1;
        }
        if (!disp.uses_shared_queue() || !disp.uses_shared_compiler()) {
            write_err(err_buf, err_buf_len, "Shared queue/compiler flags not set");
            return -1;
        }

        // Execute a real GPU dispatch on the injected shared queue (pos = -1 -> must zero out_bf cleanly!)
        std::vector<uint16_t> q(kNumHeads * kHeadDim, 0x3C00u);
        std::vector<float> sink(kNumHeads, 0.0f);
        std::vector<float> cos_v(32u, 1.0f), sin_v(32u, 0.0f);
        std::vector<uint16_t> out(kNumHeads * kHeadDim, 0xBEEFu);
        uint16_t slot0 = 0u;
        if (!disp.run_decode_attention_sync(
                q.data(), sink.data(), cos_v.data(), sin_v.data(), &slot0,
                1u, 0u, false, out.data(), omlx::v41::DecodeAttnRegime::kA1Bk64Sk1, 1u, &err)) {
            write_err(err_buf, err_buf_len, err);
            return -1;
        }
        for (uint16_t v : out) {
            if (v != 0u) {
                write_err(err_buf, err_buf_len, "Expected zeroed output on pos=-1 via shared queue");
                return -1;
            }
        }
        disp.shutdown();
        pool.shutdown();
        return 0;
    }
}

void v41_p2_destroy(V41P2Handle* h) {
    if (!h) return;
    h->disp.shutdown();
    h->pool.shutdown();
    delete h;
}

int v41_p2_get_metrics(const V41P2Handle* h,
                       uint64_t* state_pool_set_bytes,
                       uint64_t* kv_pool_bytes,
                       uint64_t* idx_pool_bytes,
                       uint64_t* scratch_set_bytes,
                       uint32_t* active_slots,
                       uint32_t* allocated_kv_pages,
                       uint32_t* cow_clones) {
    if (!h || !h->pool.is_initialized()) return -1;
    auto m = h->pool.metrics();
    if (state_pool_set_bytes) *state_pool_set_bytes = m.state_pool_set_bytes;
    if (kv_pool_bytes)        *kv_pool_bytes        = m.kv_pool_bytes;
    if (idx_pool_bytes)       *idx_pool_bytes       = m.idx_pool_bytes;
    if (scratch_set_bytes)    *scratch_set_bytes    = m.scratch_set_bytes;
    if (active_slots)         *active_slots         = m.active_slots;
    if (allocated_kv_pages)   *allocated_kv_pages   = m.allocated_kv_pages;
    if (cow_clones)           *cow_clones           = m.cow_clones_performed;
    return 0;
}

int v41_p2_get_pso_info(const V41P2Handle* h,
                        uint32_t* reg_alu_sk_tgmem,
                        uint32_t* bk16_hg4_tgmem,
                        uint32_t* nax_h64_tgmem,
                        uint32_t* bk128_vec_tgmem,
                        uint32_t* a1_bk64_tgmem,
                        uint32_t* merge_tgmem,
                        uint32_t* compiled_msl41_safe) {
    if (!h || !h->disp.is_initialized()) return -1;
    auto info = h->disp.pso_info();
    if (reg_alu_sk_tgmem)    *reg_alu_sk_tgmem    = info.reg_alu_sk_tgmem_bytes;
    if (bk16_hg4_tgmem)      *bk16_hg4_tgmem      = info.bk16_hg4_swa_tgmem_bytes;
    if (nax_h64_tgmem)       *nax_h64_tgmem       = info.nax_h64_bk64_tgmem_bytes;
    if (bk128_vec_tgmem)     *bk128_vec_tgmem     = info.bk128_vec_sk1_tgmem_bytes;
    if (a1_bk64_tgmem)       *a1_bk64_tgmem       = info.a1_bk64_8sg_tgmem_bytes;
    if (merge_tgmem)         *merge_tgmem         = info.splitk_merge_tgmem_bytes;
    if (compiled_msl41_safe) *compiled_msl41_safe = info.compiled_msl41_math_safe ? 1u : 0u;
    return 0;
}

uint32_t v41_p2_max_slots(const V41P2Handle* h) {
    return (h && h->pool.is_initialized()) ? h->pool.max_slots() : 0u;
}

int v41_p2_resize_max_slots(V41P2Handle* h, uint32_t target_slots, char* err_buf, size_t err_buf_len) {
    if (!h) { write_err(err_buf, err_buf_len, "null handle"); return -1; }
    std::string err;
    if (!h->pool.resize_max_slots(target_slots, &err)) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }
    return 0;
}

int32_t  v41_p2_allocate_slot(V41P2Handle* h)                       { return h ? h->pool.allocate_slot() : -1; }
int      v41_p2_free_slot(V41P2Handle* h, uint16_t slot_id)         { return (h && h->pool.free_slot(slot_id)) ? 0 : -1; }
int      v41_p2_reset_slot(V41P2Handle* h, uint16_t slot_id)        { return (h && h->pool.reset_slot(slot_id)) ? 0 : -1; }
int32_t  v41_p2_alloc_kv_page(V41P2Handle* h)                       { return h ? h->pool.alloc_kv_page() : -1; }
uint32_t v41_p2_kv_page_refcount(const V41P2Handle* h, int32_t p)   { return h ? h->pool.kv_page_refcount(p) : 0u; }

int v41_p2_set_page_table_entry(V41P2Handle* h, uint32_t kv_src_idx, uint16_t slot_id,
                                uint32_t logical_page, int32_t phys_page) {
    return (h && h->pool.set_page_table_entry(kv_src_idx, slot_id, logical_page, phys_page)) ? 0 : -1;
}

int32_t v41_p2_get_page_table_entry(const V41P2Handle* h, uint32_t kv_src_idx, uint16_t slot_id,
                                    uint32_t logical_page) {
    return h ? h->pool.get_page_table_entry(kv_src_idx, slot_id, logical_page) : -1;
}

int v41_p2_fork_slot_cow(V41P2Handle* h, uint16_t src_slot, uint16_t dst_slot, uint32_t seq_len,
                         uint32_t* out_shared_pages, uint32_t* out_cloned_pages,
                         uint32_t* out_restored_odd, char* err_buf, size_t err_buf_len) {
    if (!h) { write_err(err_buf, err_buf_len, "null handle"); return -1; }
    auto r = h->pool.fork_slot_cow(src_slot, dst_slot, seq_len);
    if (!r.ok) { write_err(err_buf, err_buf_len, r.error); return -1; }
    if (out_shared_pages) *out_shared_pages = r.shared_pages;
    if (out_cloned_pages) *out_cloned_pages = r.cloned_trailing_pages;
    if (out_restored_odd) *out_restored_odd = r.restored_odd_partials ? 1u : 0u;
    return 0;
}

int32_t*  v41_p2_slot_pos_ptr(V41P2Handle* h)                   { return h ? h->pool.slot_pos_data() : nullptr; }
int64_t*  v41_p2_engram_hist_ptr(V41P2Handle* h)                { return h ? h->pool.engram_hist_data() : nullptr; }
uint8_t*  v41_p2_win_ring_ptr(V41P2Handle* h)                   { return h ? h->pool.win_ring_data() : nullptr; }
int32_t*  v41_p2_page_table_ptr(V41P2Handle* h)                 { return h ? h->pool.page_table_data() : nullptr; }
float*    v41_p2_partial_kv_ptr(V41P2Handle* h)                 { return h ? h->pool.partial_kv_fp32_data() : nullptr; }
float*    v41_p2_partial_gate_ptr(V41P2Handle* h)               { return h ? h->pool.partial_gate_fp32_data() : nullptr; }
int32_t*  v41_p2_topk_idx_ptr(V41P2Handle* h)                   { return h ? h->pool.topk_idx_data() : nullptr; }
uint8_t*  v41_p2_kv_page_ptr(V41P2Handle* h, int32_t phys_page) { return h ? h->pool.kv_page_ptr(phys_page) : nullptr; }
uint8_t*  v41_p2_idx_page_ptr(V41P2Handle* h, int32_t phys_page){ return h ? h->pool.idx_page_ptr(phys_page) : nullptr; }

void v41_p2_reset_layer_stages(V41P2Handle* h) {
    if (h) h->pool.reset_layer_stages();
}

int v41_p2_begin_layer_stage(V41P2Handle* h, uint32_t layer_idx, uint8_t next_stage,
                             char* err_buf, size_t err_buf_len) {
    if (!h) { write_err(err_buf, err_buf_len, "null handle"); return -1; }
    std::string err;
    if (!h->pool.begin_layer_stage(layer_idx, static_cast<omlx::v41::LayerKvStage>(next_stage), &err)) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }
    return 0;
}

int v41_p2_run_decode_attn(V41P2Handle* h,
                           const uint16_t* q_bf16,
                           const float* attn_sink,
                           const float* rope_cos,
                           const float* rope_sin,
                           const uint16_t* active_slots,
                           uint32_t B,
                           uint32_t layer_idx,
                           uint32_t do_epilogue,
                           uint32_t override_regime,
                           uint32_t override_sk,
                           uint16_t* out_bf16,
                           char* err_buf, size_t err_buf_len) {
    if (!h) { write_err(err_buf, err_buf_len, "null handle"); return -1; }
    std::string err;
    bool ok = h->disp.run_decode_attention_sync(
        q_bf16, attn_sink, rope_cos, rope_sin, active_slots,
        B, layer_idx, do_epilogue != 0u, out_bf16,
        static_cast<omlx::v41::DecodeAttnRegime>(override_regime), override_sk, &err);
    if (!ok) { write_err(err_buf, err_buf_len, err); return -1; }
    return 0;
}

int v41_p2_run_prefill_win_ring_guarded(V41P2Handle* h,
                                        const uint8_t* packed_in,
                                        const MultiSeqMeta* meta,
                                        uint32_t layer_idx,
                                        char* err_buf, size_t err_buf_len) {
    if (!h || !meta) { write_err(err_buf, err_buf_len, "null handle or meta"); return -1; }
    std::string err;
    if (!h->disp.run_prefill_win_ring_guarded_sync(packed_in, *meta, layer_idx, &err)) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }
    return 0;
}

int v41_p2_run_decode_win_ring_write(V41P2Handle* h,
                                     const uint8_t* packed_in,
                                     const uint16_t* active_slots,
                                     uint32_t B,
                                     uint32_t layer_idx,
                                     char* err_buf, size_t err_buf_len) {
    if (!h) { write_err(err_buf, err_buf_len, "null handle"); return -1; }
    std::string err;
    if (!h->disp.run_decode_win_ring_write_sync(packed_in, active_slots, B, layer_idx, &err)) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }
    return 0;
}

int v41_p2_run_compressor_ratio2(V41P2Handle* h,
                                 const float* kv_in,
                                 const float* gate_in,
                                 const uint16_t* active_slots,
                                 uint32_t B,
                                 uint32_t ratio2_idx,
                                 float* pooled_out,
                                 char* err_buf, size_t err_buf_len) {
    if (!h) { write_err(err_buf, err_buf_len, "null handle"); return -1; }
    std::string err;
    if (!h->disp.run_compressor_ratio2_sync(kv_in, gate_in, active_slots, B, ratio2_idx, pooled_out, &err)) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }
    return 0;
}

int v41_p2_run_engram_hist_update(V41P2Handle* h,
                                  const int64_t* new_token_ids,
                                  const uint16_t* active_slots,
                                  uint32_t B,
                                  char* err_buf, size_t err_buf_len) {
    if (!h) { write_err(err_buf, err_buf_len, "null handle"); return -1; }
    std::string err;
    if (!h->disp.run_engram_hist_update_sync(new_token_ids, active_slots, B, &err)) {
        write_err(err_buf, err_buf_len, err);
        return -1;
    }
    return 0;
}

int v41_p2_benchmark_40l(V41P2Handle* h,
                         const uint16_t* q_bf16,
                         const float* attn_sink,
                         const float* rope_cos,
                         const float* rope_sin,
                         const uint16_t* active_slots,
                         uint32_t B,
                         uint32_t do_epilogue,
                         int warmup_iters,
                         int bench_iters,
                         uint32_t override_regime,
                         uint32_t override_sk,
                         double* out_med_ms,
                         double* out_min_ms,
                         double* out_per_layer_us,
                         uint32_t* out_regime_l0,
                         uint32_t* out_regime_l2,
                         char* err_buf, size_t err_buf_len) {
    if (!h) { write_err(err_buf, err_buf_len, "null handle"); return -1; }
    auto r = h->disp.benchmark_40l_decode_attn(
        q_bf16, attn_sink, rope_cos, rope_sin, active_slots,
        B, do_epilogue != 0u, warmup_iters, bench_iters,
        static_cast<omlx::v41::DecodeAttnRegime>(override_regime), override_sk);
    if (!r.ok) { write_err(err_buf, err_buf_len, r.error); return -1; }
    if (out_med_ms)       *out_med_ms       = r.gpu_40l_med_ms;
    if (out_min_ms)       *out_min_ms       = r.gpu_40l_min_ms;
    if (out_per_layer_us) *out_per_layer_us = r.gpu_per_layer_us;
    if (out_regime_l0)    *out_regime_l0    = r.regime_l0;
    if (out_regime_l2)    *out_regime_l2    = r.regime_l2;
    return 0;
}

} // extern "C"
