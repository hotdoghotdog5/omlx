// SPDX-License-Identifier: MIT
// Pillar 7: Metal 4.1 Dispatch & Residency Implementation (ObjC++20)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "head_embed_engram_dispatch.h"
#include "../include/v41_pack_threads.h"
#include "../runtime/mmap_arena_loader.h"

#include <algorithm>
#include <array>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <limits>
#include <mach/mach.h>
#include <mach/vm_inherit.h>
#include <malloc/malloc.h>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace omlx::v41::codecs {

namespace {

bool read_file_text(const std::string& path, std::string& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, const void* data, size_t nbytes) {
    const size_t alloc_bytes = std::max<size_t>(nbytes, 64u);
    id<MTLBuffer> buf = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
    if (!buf) {
        return nil;
    }
    if (data && nbytes > 0u) {
        std::memcpy(buf.contents, data, nbytes);
    }
    if (alloc_bytes > nbytes) {
        std::memset(static_cast<uint8_t*>(buf.contents) + nbytes, 0, alloc_bytes - nbytes);
    }
    return buf;
}

// Reference Raw BF16 Metal 4.1 NAX oracle (used strictly by A/B verification API, never stored in production!)
static const char* kRawBf16NaxOracleMetal = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct OracleParams {
    uint B_pad;
    uint N;
    uint K;
    uint _pad;
};

template <int BM, int BN, int NSG>
inline void raw_bf16_nax_impl(
    device bfloat* X,
    device bfloat* W,
    device float* Y,
    constant OracleParams& P,
    uint2 tgid)
{
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(W, dextents<int, 2>(int(P.K), int(P.N)));
    auto tC = tensor<device float,  dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(int(P.N), int(P.B_pad)));
    auto sA = tA.slice<dynamic_extent, BM>(0, int(tgid.y) * BM);
    auto sB = tB.slice<dynamic_extent, BN>(0, int(tgid.x) * BN);
    auto sC = tC.slice<BN, BM>(int(tgid.x) * BN, int(tgid.y) * BM);
    op.run(sA, sB, sC);
}

kernel void oracle_raw_nax_32x64(
    device bfloat* X [[buffer(0)]], device bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant OracleParams& P [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    raw_bf16_nax_impl<32, 64, 4>(X, W, Y, P, tgid);
}
kernel void oracle_raw_nax_64x64(
    device bfloat* X [[buffer(0)]], device bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant OracleParams& P [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    raw_bf16_nax_impl<64, 64, 4>(X, W, Y, P, tgid);
}
kernel void oracle_raw_nax_128x64(
    device bfloat* X [[buffer(0)]], device bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant OracleParams& P [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    raw_bf16_nax_impl<128, 64, 8>(X, W, Y, P, tgid);
}
)METAL";

} // namespace

bool P7MetalPipelines::init(
    id<MTLDevice> dev,
    const std::string& shader_path,
    const std::string& abi_header_path,
    std::string* err_out)
{
    @autoreleasepool {
        if (!dev) {
            if (err_out) *err_out = "No Metal device available";
            return false;
        }
        device = dev;
        queue = [dev newCommandQueue];
        if (!queue) {
            if (err_out) *err_out = "Failed to create MTLCommandQueue";
            return false;
        }

        std::string shader_src;
        if (!read_file_text(shader_path, shader_src)) {
            if (err_out) *err_out = "Failed to read Metal shader: " + shader_path;
            return false;
        }
        std::string abi_src;
        if (!read_file_text(abi_header_path, abi_src)) {
            if (err_out) *err_out = "Failed to read canonical ABI header: " + abi_header_path;
            return false;
        }

        // Inline canonical on-disk v41_metal41_abi.h and v41_ocp_mx_common.h at their #include sites.
        const std::string inc_directive = "#include \"../include/v41_metal41_abi.h\"";
        const size_t pos = shader_src.find(inc_directive);
        if (pos == std::string::npos) {
            if (err_out) *err_out = "Shader missing canonical #include \"../include/v41_metal41_abi.h\"";
            return false;
        }
        // Strip #pragma once from inlined copy so Metal compiler stays clean
        std::string abi_clean = abi_src;
        const size_t po = abi_clean.find("#pragma once");
        if (po != std::string::npos) {
            abi_clean.replace(po, 12u, "// #pragma once (inlined canonical ABI)");
        }
        std::string combined = shader_src.substr(0, pos) + abi_clean + shader_src.substr(pos + inc_directive.size());

        const std::string ocp_inc = "#include \"../include/v41_ocp_mx_common.h\"";
        const size_t ocp_pos = combined.find(ocp_inc);
        if (ocp_pos != std::string::npos) {
            std::string ocp_path;
            const size_t slash = abi_header_path.find_last_of('/');
            ocp_path = (slash != std::string::npos)
                ? (abi_header_path.substr(0, slash + 1) + "v41_ocp_mx_common.h")
                : std::string("v41_ocp_mx_common.h");
            std::string ocp_src;
            if (!read_file_text(ocp_path, ocp_src)) {
                if (err_out) *err_out = "Failed to read OCP MX common header: " + ocp_path;
                return false;
            }
            const size_t opo = ocp_src.find("#pragma once");
            if (opo != std::string::npos) {
                ocp_src.replace(opo, 12u, "// #pragma once (inlined OCP MX common)");
            }
            combined = combined.substr(0, ocp_pos) + ocp_src + combined.substr(ocp_pos + ocp_inc.size());
        }

        auto inline_abi_sibling = [&](const std::string& inc_str, const std::string& fname) -> bool {
            const size_t ipos = combined.find(inc_str);
            if (ipos == std::string::npos) return true;
            const size_t slash = abi_header_path.find_last_of('/');
            const std::string hpath = (slash != std::string::npos)
                ? (abi_header_path.substr(0, slash + 1) + fname)
                : fname;
            std::string hsrc;
            if (!read_file_text(hpath, hsrc)) {
                if (err_out) *err_out = "Failed to read sibling ABI header: " + hpath;
                return false;
            }
            const size_t ppos = hsrc.find("#pragma once");
            if (ppos != std::string::npos) {
                hsrc.replace(ppos, 12u, "// #pragma once (inlined sibling ABI)");
            }
            for (const std::string& nested : {
                     std::string("#include \"v41_metal41_abi.h\""),
                     std::string("#include \"v41_ocp_mx_common.h\""),
                 }) {
                const size_t npos = hsrc.find(nested);
                if (npos != std::string::npos) {
                    hsrc.replace(npos, nested.size(), "// (already inlined)");
                }
            }
            combined = combined.substr(0, ipos) + hsrc + combined.substr(ipos + inc_str.size());
            return true;
        };
        if (!inline_abi_sibling("#include \"../include/v41_up5_dfly2_abi.h\"", "v41_up5_dfly2_abi.h")) return false;
        if (!inline_abi_sibling("#include \"../include/v41_up5_controller_abi.h\"", "v41_up5_controller_abi.h")) return false;

        const std::string tb3_inc = "#include \"../codecs/tb3_engram_codecs.h\"";
        const size_t tb3_pos = combined.find(tb3_inc);
        if (tb3_pos != std::string::npos) {
            const size_t slash = shader_path.find_last_of('/');
            const std::string tb3_path = (slash != std::string::npos)
                ? (shader_path.substr(0, slash + 1) + "../codecs/tb3_engram_codecs.h")
                : std::string("../codecs/tb3_engram_codecs.h");
            std::string tb3_src;
            if (!read_file_text(tb3_path, tb3_src)) {
                if (err_out) *err_out = "Failed to read TB-3 Engram codec header: " + tb3_path;
                return false;
            }
            const size_t tpo = tb3_src.find("#pragma once");
            if (tpo != std::string::npos) {
                tb3_src.replace(tpo, 12u, "// #pragma once (inlined TB-3 Engram header)");
            }
            const std::string dup_abi = "#include \"../include/v41_metal41_abi.h\"";
            const size_t dpos = tb3_src.find(dup_abi);
            if (dpos != std::string::npos) {
                tb3_src.replace(dpos, dup_abi.size(), "// ABI already inlined above");
            }
            combined = combined.substr(0, tb3_pos) + tb3_src + combined.substr(tb3_pos + tb3_inc.size());
        }

        const std::string db_inc = "#include \"../codecs/engram_designb_pack.h\"";
        const size_t db_pos = combined.find(db_inc);
        if (db_pos != std::string::npos) {
            std::string db_path;
            const size_t slash = shader_path.find_last_of('/');
            db_path = (slash != std::string::npos)
                ? (shader_path.substr(0, slash + 1) + "../codecs/engram_designb_pack.h")
                : std::string("../codecs/engram_designb_pack.h");
            std::string db_src;
            if (!read_file_text(db_path, db_src)) {
                if (err_out) *err_out = "Failed to read Design B header: " + db_path;
                return false;
            }
            const size_t dpo = db_src.find("#pragma once");
            if (dpo != std::string::npos) {
                db_src.replace(dpo, 12u, "// #pragma once (inlined Design B)");
            }
            const std::string db_abi_inc = "#include \"../include/v41_metal41_abi.h\"";
            const size_t dap = db_src.find(db_abi_inc);
            if (dap != std::string::npos) {
                db_src.replace(dap, db_abi_inc.size(), "// ABI already inlined");
            }
            combined = combined.substr(0, db_pos) + db_src + combined.substr(db_pos + db_inc.size());
        }

        NSError* err = nil;
        MTL4CompilerDescriptor* cdesc = [MTL4CompilerDescriptor new];
        id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:cdesc error:&err];
        if (!compiler) {
            if (err_out) {
                *err_out = err ? std::string([[err localizedDescription] UTF8String])
                               : std::string("Failed to create MTL4Compiler");
            }
            return false;
        }

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;

        MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
        ldesc.source = [NSString stringWithUTF8String:combined.c_str()];
        ldesc.options = opts;
        library = [compiler newLibraryWithDescriptor:ldesc error:&err];
        if (!library) {
            if (err_out) {
                *err_out = err ? std::string([[err localizedDescription] UTF8String])
                               : std::string("Unknown Metal 4.1 MTL4Compiler compile error");
            }
            return false;
        }

        auto make_pso = [&](const char* name, bool mul32 = true) -> id<MTLComputePipelineState> {
            MTL4LibraryFunctionDescriptor* fd = [MTL4LibraryFunctionDescriptor new];
            fd.library = library;
            fd.name = [NSString stringWithUTF8String:name];
            MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
            pd.computeFunctionDescriptor = fd;
            pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = mul32 ? YES : NO;
            NSError* pe = nil;
            id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pd
                                                                          compilerTaskOptions:nil
                                                                                        error:&pe];
            if (!pso) {
                if (err_out) {
                    *err_out = std::string("MTL4 PSO compile failed for ") + name + ": "
                        + (pe ? std::string([[pe localizedDescription] UTF8String]) : "unknown");
                }
                return nil;
            }
            return pso;
        };

        head_gemv_b1       = make_pso("p7_head_sz12_gemv_b1");        if (!head_gemv_b1) return false;
        head_gemv_b2       = make_pso("p7_head_sz12_gemv_b2");        if (!head_gemv_b2) return false;
        head_gemv_b3       = make_pso("p7_head_sz12_gemv_b3");        if (!head_gemv_b3) return false;
        head_gemv_b4       = make_pso("p7_head_sz12_gemv_b4");        if (!head_gemv_b4) return false;
        head_gemv_b5       = make_pso("p7_head_sz12_gemv_b5");        if (!head_gemv_b5) return false;
        head_gemv_b6       = make_pso("p7_head_sz12_gemv_b6");        if (!head_gemv_b6) return false;
        head_gemv_b8       = make_pso("p7_head_sz12_gemv_b8");        if (!head_gemv_b8) return false;
        head_gemv_b16      = make_pso("p7_head_sz12_gemv_b16");       if (!head_gemv_b16) return false;
        head_gemv_var      = make_pso("p7_head_sz12_gemv_var");       if (!head_gemv_var) return false;
        head_nax_32x64     = make_pso("p7_head_sz12_nax_inline_32x64");  if (!head_nax_32x64) return false;
        head_nax_64x64     = make_pso("p7_head_sz12_nax_inline_64x64");  if (!head_nax_64x64) return false;
        head_nax_64x64_tail256 = make_pso("p7_head_sz12_nax_inline_64x64_tail256"); if (!head_nax_64x64_tail256) return false;
        head_nax_128x64    = make_pso("p7_head_sz12_nax_inline_128x64"); if (!head_nax_128x64) return false;

        for (uint32_t b = 1u; b <= 12u; ++b) {
            const std::string kname = "p7_head_sz12_gemv_b" + std::to_string(b) + "_argmax_lse";
            head_gemv_argmax_lse[b] = make_pso(kname.c_str());
            if (!head_gemv_argmax_lse[b]) return false;
        }

        head_bm64_8sg_mt1_fused    = make_pso("p7_head_sz12_bm64_8sg_mt1_fused");    if (!head_bm64_8sg_mt1_fused) return false;
        head_bm64_8sg_mt2_fused    = make_pso("p7_head_sz12_bm64_8sg_mt2_fused");    if (!head_bm64_8sg_mt2_fused) return false;
        head_bm64_8sg_mt3_fused    = make_pso("p7_head_sz12_bm64_8sg_mt3_fused");    if (!head_bm64_8sg_mt3_fused) return false;
        head_bm64_8sg_mt4_fused    = make_pso("p7_head_sz12_bm64_8sg_mt4_fused");    if (!head_bm64_8sg_mt4_fused) return false;
        head_bm128_8sg_1iter_fused = make_pso("p7_head_sz12_bm128_8sg_1iter_fused"); if (!head_bm128_8sg_1iter_fused) return false;
        head_bm128_64_asym_8sg_fused = make_pso("p7_head_sz12_bm128_64_asym_8sg_fused"); if (!head_bm128_64_asym_8sg_fused) return false;
        head_bm128_8sg_2iter_fused = make_pso("p7_head_sz12_bm128_8sg_2iter_fused"); if (!head_bm128_8sg_2iter_fused) return false;
        head_bm64_32_asym_8sg_dram = make_pso("p7_head_sz12_bm64_32_asym_8sg_dram"); if (!head_bm64_32_asym_8sg_dram) return false;
        head_bm128_32_asym_8sg_dram = make_pso("p7_head_sz12_bm128_32_asym_8sg_dram"); if (!head_bm128_32_asym_8sg_dram) return false;
        head_bm128_64_asym_8sg_dram = make_pso("p7_head_sz12_bm128_64_asym_8sg_dram"); if (!head_bm128_64_asym_8sg_dram) return false;
        head_bm128_8sg_2iter_dram  = make_pso("p7_head_sz12_bm128_8sg_2iter_dram");  if (!head_bm128_8sg_2iter_dram) return false;
        head_bm64_bn64_fused_topk  = make_pso("p7_head_sz12_bm64_bn64_fused_topk");  if (!head_bm64_bn64_fused_topk) return false;
        head_fused_topk_merge      = make_pso("p7_head_sz12_fused_topk_merge");      if (!head_fused_topk_merge) return false;
        head_argmax_lse_final      = make_pso("p7_head_sz12_argmax_lse_final");      if (!head_argmax_lse_final) return false;
        // UP4-P10: Grammar-masked fused SZ12 argmax+LSE PSOs
        head_bm64_8sg_mt1_fused_masked       = make_pso("p7_head_sz12_bm64_8sg_mt1_fused_masked");       if (!head_bm64_8sg_mt1_fused_masked) return false;
        head_bm64_8sg_mt2_fused_masked       = make_pso("p7_head_sz12_bm64_8sg_mt2_fused_masked");       if (!head_bm64_8sg_mt2_fused_masked) return false;
        head_bm64_8sg_mt3_fused_masked       = make_pso("p7_head_sz12_bm64_8sg_mt3_fused_masked");       if (!head_bm64_8sg_mt3_fused_masked) return false;
        head_bm64_8sg_mt4_fused_masked       = make_pso("p7_head_sz12_bm64_8sg_mt4_fused_masked");       if (!head_bm64_8sg_mt4_fused_masked) return false;
        head_bm128_8sg_1iter_fused_masked    = make_pso("p7_head_sz12_bm128_8sg_1iter_fused_masked");    if (!head_bm128_8sg_1iter_fused_masked) return false;
        head_bm128_64_asym_8sg_fused_masked  = make_pso("p7_head_sz12_bm128_64_asym_8sg_fused_masked");  if (!head_bm128_64_asym_8sg_fused_masked) return false;
        head_bm128_8sg_2iter_fused_masked    = make_pso("p7_head_sz12_bm128_8sg_2iter_fused_masked");    if (!head_bm128_8sg_2iter_fused_masked) return false;
        // UP5-P4: Streaming Shannon entropy H_1 fused SZ12 argmax+LSE PSOs
        head_bm64_8sg_mt1_fused_h1           = make_pso("p7_head_sz12_bm64_8sg_mt1_fused_h1");           if (!head_bm64_8sg_mt1_fused_h1) return false;
        head_bm64_8sg_mt2_fused_h1           = make_pso("p7_head_sz12_bm64_8sg_mt2_fused_h1");           if (!head_bm64_8sg_mt2_fused_h1) return false;
        head_bm64_8sg_mt3_fused_h1           = make_pso("p7_head_sz12_bm64_8sg_mt3_fused_h1");           if (!head_bm64_8sg_mt3_fused_h1) return false;
        head_bm64_8sg_mt4_fused_h1           = make_pso("p7_head_sz12_bm64_8sg_mt4_fused_h1");           if (!head_bm64_8sg_mt4_fused_h1) return false;
        head_bm128_8sg_1iter_fused_h1        = make_pso("p7_head_sz12_bm128_8sg_1iter_fused_h1");        if (!head_bm128_8sg_1iter_fused_h1) return false;
        head_bm128_64_asym_8sg_fused_h1      = make_pso("p7_head_sz12_bm128_64_asym_8sg_fused_h1");      if (!head_bm128_64_asym_8sg_fused_h1) return false;
        head_bm128_8sg_2iter_fused_h1        = make_pso("p7_head_sz12_bm128_8sg_2iter_fused_h1");        if (!head_bm128_8sg_2iter_fused_h1) return false;
        head_argmax_lse_h1_final             = make_pso("p7_head_sz12_argmax_lse_h1_final");             if (!head_argmax_lse_h1_final) return false;
        // UP5-P2: Pure-integer RNE _dram_bf16 SplitZip-12b lm_head twins
        head_gemv_var_dram_bf16              = make_pso("p7_head_sz12_gemv_var_dram_bf16");              if (!head_gemv_var_dram_bf16) return false;
        head_bm64_8sg_mt4_dram_bf16          = make_pso("p7_head_sz12_bm64_8sg_mt4_dram_bf16");          if (!head_bm64_8sg_mt4_dram_bf16) return false;
        head_bm64_8sg_2iter_dram_bf16        = make_pso("p7_head_sz12_bm64_8sg_2iter_dram_bf16");        if (!head_bm64_8sg_2iter_dram_bf16) return false;

        // NP-6: T=0 greedy K=32 zero-Z_tail56 256/256-thr top-4 NAX shortlist + fail-closed SZ12 fallback (0 B spill!)
        t0_quant_act_i8_g32  = make_pso("p7_t0_quant_act_i8_g32");  if (!t0_quant_act_i8_g32) return false;
        t0_quant_act_i8_g64  = make_pso("p7_t0_quant_act_i8_g64");  if (!t0_quant_act_i8_g64) return false;
        t0_quant_act_i8_g128 = make_pso("p7_t0_quant_act_i8_g128"); if (!t0_quant_act_i8_g128) return false;
        t0_sum_act_fp16_g32  = make_pso("p7_t0_sum_act_fp16_g32");  if (!t0_sum_act_fp16_g32) return false;
        t0_sum_act_fp16_g64  = make_pso("p7_t0_sum_act_fp16_g64");  if (!t0_sum_act_fp16_g64) return false;
        t0_sum_act_fp16_g128 = make_pso("p7_t0_sum_act_fp16_g128"); if (!t0_sum_act_fp16_g128) return false;
        t0_q4_gemv_b1_g32    = make_pso("p7_t0_q4_gemv_b1_g32");    if (!t0_q4_gemv_b1_g32) return false;
        t0_q4_gemv_b1_g64    = make_pso("p7_t0_q4_gemv_b1_g64");    if (!t0_q4_gemv_b1_g64) return false;
        t0_q4_gemv_b1_g128   = make_pso("p7_t0_q4_gemv_b1_g128");   if (!t0_q4_gemv_b1_g128) return false;
        t0_bm16_bn128_g32    = make_pso("p7_t0_bf16_i4b_bm16_bn128_g32");  if (!t0_bm16_bn128_g32) return false;
        t0_bm16_bn128_g64    = make_pso("p7_t0_bf16_i4b_bm16_bn128_g64");  if (!t0_bm16_bn128_g64) return false;
        t0_bm16_bn128_g128   = make_pso("p7_t0_bf16_i4b_bm16_bn128_g128"); if (!t0_bm16_bn128_g128) return false;
        t0_bm32_g32_mc1      = make_pso("p7_t0_bm32_g32_mc1");      if (!t0_bm32_g32_mc1) return false;
        t0_bm64_g32_mc1      = make_pso("p7_t0_bm64_g32_mc1");      if (!t0_bm64_g32_mc1) return false;
        t0_bm32_g64_mc1      = make_pso("p7_t0_bm32_g64_mc1");      if (!t0_bm32_g64_mc1) return false;
        t0_bm64_g64_mc1      = make_pso("p7_t0_bm64_g64_mc1");      if (!t0_bm64_g64_mc1) return false;
        t0_bm64_g64_mc2_seq  = make_pso("p7_t0_bm64_g64_mc2_seq");  if (!t0_bm64_g64_mc2_seq) return false;
        t0_bm64_g64_mc3_seq  = make_pso("p7_t0_bm64_g64_mc3_seq");  if (!t0_bm64_g64_mc3_seq) return false;
        t0_bm32_g128_mc1     = make_pso("p7_t0_bm32_g128_mc1");     if (!t0_bm32_g128_mc1) return false;
        t0_bm64_g128_mc1     = make_pso("p7_t0_bm64_g128_mc1");     if (!t0_bm64_g128_mc1) return false;
        t0_bm64_g128_mc2_seq = make_pso("p7_t0_bm64_g128_mc2_seq"); if (!t0_bm64_g128_mc2_seq) return false;
        t0_bm64_g128_mc3_seq = make_pso("p7_t0_bm64_g128_mc3_seq"); if (!t0_bm64_g128_mc3_seq) return false;
        t0_global_top32_merge = make_pso("p7_t0_global_top32_merge"); if (!t0_global_top32_merge) return false;
        t0_stage2_sz12_rescore32 = make_pso("p7_t0_stage2_sz12_rescore32"); if (!t0_stage2_sz12_rescore32) return false;
        t0_cand32_argmax     = make_pso("p7_t0_cand32_argmax");     if (!t0_cand32_argmax) return false;
        t0_margin_fail_sz12_block_max = make_pso("p7_t0_margin_fail_sz12_block_max"); if (!t0_margin_fail_sz12_block_max) return false;
        t0_margin_fail_sz12_row_reduce = make_pso("p7_t0_margin_fail_sz12_row_reduce"); if (!t0_margin_fail_sz12_row_reduce) return false;

        auto load_int8_set = [&](P7HeadInt8Psos& dst, const char* sfx) -> bool {
            const std::string pfx = std::string("p7_head_") + sfx + "_";
            dst.gemv_b1                = make_pso((pfx + "gemv_b1").c_str());                if (!dst.gemv_b1) return false;
            dst.gemv_b2                = make_pso((pfx + "gemv_b2").c_str());                if (!dst.gemv_b2) return false;
            dst.gemv_b3                = make_pso((pfx + "gemv_b3").c_str());                if (!dst.gemv_b3) return false;
            dst.gemv_b4                = make_pso((pfx + "gemv_b4").c_str());                if (!dst.gemv_b4) return false;
            dst.gemv_b5                = make_pso((pfx + "gemv_b5").c_str());                if (!dst.gemv_b5) return false;
            dst.gemv_b6                = make_pso((pfx + "gemv_b6").c_str());                if (!dst.gemv_b6) return false;
            dst.gemv_b8                = make_pso((pfx + "gemv_b8").c_str());                if (!dst.gemv_b8) return false;
            dst.gemv_b16               = make_pso((pfx + "gemv_b16").c_str());               if (!dst.gemv_b16) return false;
            dst.gemv_var               = make_pso((pfx + "gemv_var").c_str());               if (!dst.gemv_var) return false;
            dst.nax_32x64_dram         = make_pso((pfx + "nax_32x64_dram").c_str());         if (!dst.nax_32x64_dram) return false;
            dst.nax_64x64_dram         = make_pso((pfx + "nax_64x64_dram").c_str());         if (!dst.nax_64x64_dram) return false;
            dst.nax_128x64_dram        = make_pso((pfx + "nax_128x64_dram").c_str());        if (!dst.nax_128x64_dram) return false;
            dst.bm128_64_asym_8sg_dram = make_pso((pfx + "bm128_64_asym_8sg_dram").c_str()); if (!dst.bm128_64_asym_8sg_dram) return false;
            dst.bm128_8sg_2iter_dram   = make_pso((pfx + "bm128_8sg_2iter_dram").c_str());   if (!dst.bm128_8sg_2iter_dram) return false;
            dst.bm64_8sg_mt1_fused     = make_pso((pfx + "bm64_8sg_mt1_fused").c_str());     if (!dst.bm64_8sg_mt1_fused) return false;
            dst.bm64_8sg_mt2_fused     = make_pso((pfx + "bm64_8sg_mt2_fused").c_str());     if (!dst.bm64_8sg_mt2_fused) return false;
            dst.bm64_8sg_mt3_fused     = make_pso((pfx + "bm64_8sg_mt3_fused").c_str());     if (!dst.bm64_8sg_mt3_fused) return false;
            dst.bm64_8sg_mt4_fused     = make_pso((pfx + "bm64_8sg_mt4_fused").c_str());     if (!dst.bm64_8sg_mt4_fused) return false;
            dst.bm128_8sg_1iter_fused  = make_pso((pfx + "bm128_8sg_1iter_fused").c_str());  if (!dst.bm128_8sg_1iter_fused) return false;
            dst.bm128_64_asym_8sg_fused = make_pso((pfx + "bm128_64_asym_8sg_fused").c_str()); if (!dst.bm128_64_asym_8sg_fused) return false;
            dst.bm128_8sg_2iter_fused  = make_pso((pfx + "bm128_8sg_2iter_fused").c_str());  if (!dst.bm128_8sg_2iter_fused) return false;
            return true;
        };
        if (!load_int8_set(head_q80, "q80")) return false;
        if (!load_int8_set(head_int8_g64, "int8_g64")) return false;
        if (!load_int8_set(head_int8_row, "int8_row")) return false;

        embed_gather_sz12       = make_pso("p7_embed_gather_sz12");             if (!embed_gather_sz12) return false;
        engram_hash_decode      = make_pso("p7_engram_ngram_hash_decode");      if (!engram_hash_decode) return false;
        engram_hash_prefill     = make_pso("p7_engram_ngram_hash_prefill");     if (!engram_hash_prefill) return false;
        engram_hash_verify_tree = make_pso("p7_engram_ngram_hash_verify_tree"); if (!engram_hash_verify_tree) return false;
        engram_hist_commit  = make_pso("p7_engram_hist_commit_prefill");  if (!engram_hist_commit) return false;
        engram_gather_ecf4  = make_pso("p7_engram_gather_ecf4_bitpack", /*mul32=*/false);  if (!engram_gather_ecf4) return false;
        engram_gather_ecf4_multislab = make_pso("p7_engram_gather_ecf4_multislab", /*mul32=*/false); if (!engram_gather_ecf4_multislab) return false;
        engram_gather_ecf4_multislab_aq = make_pso("p7_engram_gather_ecf4_multislab_aq", /*mul32=*/false); if (!engram_gather_ecf4_multislab_aq) return false;
        engram_gather_designb_tans12_2s = make_pso("p7_engram_gather_designb_tans12_2s", /*mul32=*/false); if (!engram_gather_designb_tans12_2s) return false;
        engram_gather_ecf8  = make_pso("p7_engram_gather_ecf8_opt", /*mul32=*/false);      if (!engram_gather_ecf8) return false;
        engram_gather_tans12_2s_single = make_pso("p7_engram_gather_tans12_2s_single"); if (!engram_gather_tans12_2s_single) return false;
        engram_gather_tans12_2s_multislab = make_pso("p7_engram_gather_tans12_2s_multislab"); if (!engram_gather_tans12_2s_multislab) return false;
        engram_gather_tans12_2s_par_single = make_pso("p7_engram_gather_tans12_2s_par_single"); if (!engram_gather_tans12_2s_par_single) return false;
        engram_gather_tans12_2s_par_multislab = make_pso("p7_engram_gather_tans12_2s_par_multislab"); if (!engram_gather_tans12_2s_par_multislab) return false;
        embed_gather_huff8_u8len = make_pso("p7_embed_gather_huff8_u8len"); if (!embed_gather_huff8_u8len) return false;
        engram_gather_fp6_nz_single = make_pso("p7_engram_gather_fp6_e2m3_nz_single"); if (!engram_gather_fp6_nz_single) return false;
        engram_gather_fp6_nz_multislab = make_pso("p7_engram_gather_fp6_e2m3_nz_multislab"); if (!engram_gather_fp6_nz_multislab) return false;
        engram_gate_add     = make_pso("p7_engram_gate_add");             if (!engram_gate_add) return false;
        engram_gate_add_vec4 = make_pso("p7_engram_gate_add_256t_vec4");  if (!engram_gate_add_vec4) return false;
        engram_gate_add_splitd = make_pso("p7_engram_gate_add_256t_vec4_splitd"); if (!engram_gate_add_splitd) return false;

        tb3_engram_gather_fp6_e2m3_nz = make_pso("p7_tb3_engram_gather_fp6_e2m3_nz"); if (!tb3_engram_gather_fp6_e2m3_nz) return false;
        tb3_engram_gather_fp6_sc127   = make_pso("p7_tb3_engram_gather_fp6_sc127");   if (!tb3_engram_gather_fp6_sc127) return false;
        tb3_engram_gather_q5_g256     = make_pso("p7_tb3_engram_gather_q5_g256");     if (!tb3_engram_gather_q5_g256) return false;
        tb3_engram_gather_q4_g64      = make_pso("p7_tb3_engram_gather_q4_g64");      if (!tb3_engram_gather_q4_g64) return false;
        tb3_engram_gather_m5eng_pq    = make_pso("p7_tb3_engram_gather_m5eng_pq");    if (!tb3_engram_gather_m5eng_pq) return false;
        tb3_engram_gather_fp6_e2m3_nz_slabs = make_pso("p7_tb3_engram_gather_fp6_e2m3_nz_slabs"); if (!tb3_engram_gather_fp6_e2m3_nz_slabs) return false;
        tb3_engram_gather_fp6_sc127_slabs   = make_pso("p7_tb3_engram_gather_fp6_sc127_slabs");   if (!tb3_engram_gather_fp6_sc127_slabs) return false;
        tb3_engram_gather_q5_g256_slabs     = make_pso("p7_tb3_engram_gather_q5_g256_slabs");     if (!tb3_engram_gather_q5_g256_slabs) return false;
        tb3_engram_gather_q4_g64_slabs      = make_pso("p7_tb3_engram_gather_q4_g64_slabs");      if (!tb3_engram_gather_q4_g64_slabs) return false;
        tb3_engram_gather_m5eng_pq_slabs    = make_pso("p7_tb3_engram_gather_m5eng_pq_slabs");    if (!tb3_engram_gather_m5eng_pq_slabs) return false;

        return true;
    }
}

bool P7SplitZip12DeviceBuffers::upload(id<MTLDevice> dev, const SplitZip12Packed& packed) {
    n_rows = packed.n_rows;
    k_cols = packed.k_cols;
    exp_base = packed.exp_base;
    has_tile_index = packed.has_tile_index;
    footprint_bytes = packed_footprint_bytes(packed);
    tile_esc_off_count = uint32_t(packed.tile_esc_off.size());

    sm_u8       = make_shared_buf(dev, packed.sm_u8.data(),       packed.sm_u8.size());
    exp4_pk     = make_shared_buf(dev, packed.exp4_pk.data(),     packed.exp4_pk.size());
    row_esc_off = make_shared_buf(dev, packed.row_esc_off.data(), packed.row_esc_off.size() * sizeof(uint32_t));
    esc_pos     = make_shared_buf(dev, packed.esc_pos.data(),     packed.esc_pos.size() * sizeof(uint16_t));
    esc_bf      = make_shared_buf(dev, packed.esc_bf.data(),      packed.esc_bf.size() * sizeof(uint16_t));
    if (!sm_u8 || !exp4_pk || !row_esc_off || !esc_pos || !esc_bf) {
        return false;
    }
    if (has_tile_index) {
        tile_esc_off = make_shared_buf(dev, packed.tile_esc_off.data(), packed.tile_esc_off.size() * sizeof(uint32_t));
        tile_esc_val = make_shared_buf(dev, packed.tile_esc_val.data(), packed.tile_esc_val.size() * sizeof(uint32_t));
        if (!tile_esc_off || !tile_esc_val) {
            return false;
        }
    }
    return true;
}

void P7SplitZip12DeviceBuffers::populate_head_ptrs(ModelGlobalWeightPtrs& dst) const {
    dst.head_sz12_exp          = exp4_pk ? exp4_pk.gpuAddress : 0ULL;
    dst.head_sz12_mant         = sm_u8 ? sm_u8.gpuAddress : 0ULL;
    dst.head_sz12_esc_idx      = esc_pos ? esc_pos.gpuAddress : 0ULL;
    dst.head_sz12_esc_val      = esc_bf ? esc_bf.gpuAddress : 0ULL;
    dst.head_sz12_row_esc_off  = row_esc_off ? row_esc_off.gpuAddress : 0ULL;
    dst.head_sz12_tile_esc_off = tile_esc_off ? tile_esc_off.gpuAddress : 0ULL;
    dst.head_sz12_tile_esc_val = tile_esc_val ? tile_esc_val.gpuAddress : 0ULL;
    dst.head_sz12_exp_base     = exp_base;
}

void P7SplitZip12DeviceBuffers::populate_embed_ptrs(ModelGlobalWeightPtrs& dst) const {
    dst.embed_sz12_exp         = exp4_pk ? exp4_pk.gpuAddress : 0ULL;
    dst.embed_sz12_mant        = sm_u8 ? sm_u8.gpuAddress : 0ULL;
    dst.embed_sz12_esc_idx     = esc_pos ? esc_pos.gpuAddress : 0ULL;
    dst.embed_sz12_esc_val     = esc_bf ? esc_bf.gpuAddress : 0ULL;
    dst.embed_sz12_row_esc_off = row_esc_off ? row_esc_off.gpuAddress : 0ULL;
    dst.embed_sz12_exp_base    = exp_base;
}

bool P7T0ShortlistDeviceBuffers::upload(id<MTLDevice> dev, const Int4bShortlistPacked& packed) {
    reset();
    if (!dev || packed.n_rows == 0u || packed.k_cols == 0u ||
        (packed.group_size != 32u && packed.group_size != 64u && packed.group_size != 128u)) {
        return false;
    }
    w_int4b = make_shared_buf(dev, packed.w_int4b.data(), packed.w_int4b.size());
    sw_kmaj = make_shared_buf(dev, packed.sw_kmaj.data(), packed.sw_kmaj.size() * sizeof(uint16_t));
    bw_kmaj = make_shared_buf(dev, packed.bw_kmaj.data(), packed.bw_kmaj.size() * sizeof(uint16_t));
    bw_rmaj = make_shared_buf(dev, packed.bw_rmaj.data(), packed.bw_rmaj.size() * sizeof(uint16_t));
    if (!w_int4b || !sw_kmaj || !bw_kmaj || !bw_rmaj) {
        reset();
        return false;
    }
    n_rows = packed.n_rows;
    k_cols = packed.k_cols;
    group_size = packed.group_size;
    n_groups = packed.n_groups;
    g_pad = packed.g_pad;
    footprint_bytes = packed.total_bytes();
    return true;
}

void P7T0ShortlistDeviceBuffers::reset() {
    n_rows = 0u;
    k_cols = 0u;
    group_size = 0u;
    n_groups = 0u;
    g_pad = 0u;
    footprint_bytes = 0ULL;
    w_int4b = nil;
    sw_kmaj = nil;
    bw_kmaj = nil;
    bw_rmaj = nil;
}

bool P7LmHeadInt8DeviceBuffers::upload(id<MTLDevice> dev, const LmHeadInt8Packed& packed) {
    reset();
    if (!dev || packed.q_i8.empty() || packed.mode == kLmHeadInt8Off) return false;
    n_rows = packed.n_rows;
    k_cols = packed.k_cols;
    mode = packed.mode;
    group_size = packed.group_size;
    footprint_bytes = lm_head_int8_footprint_bytes(packed);

    q_i8 = make_shared_buf(dev, packed.q_i8.data(), packed.q_i8.size() * sizeof(int8_t));
    if (mode == kLmHeadInt8PerRow) {
        scales = make_shared_buf(dev, packed.scales_f32.data(), packed.scales_f32.size() * sizeof(float));
    } else {
        scales = make_shared_buf(dev, packed.scales_f16.data(), packed.scales_f16.size() * sizeof(uint16_t));
    }
    if (!q_i8 || !scales) {
        reset();
        return false;
    }
    return true;
}

void P7LmHeadInt8DeviceBuffers::populate_head_ptrs(ModelGlobalWeightPtrs& dst) const {
    dst.head_int8_q      = q_i8 ? q_i8.gpuAddress : 0ULL;
    dst.head_int8_scales = scales ? scales.gpuAddress : 0ULL;
    dst.head_int8_meta   = is_ready() ? v41_pack_head_int8_meta(mode, group_size) : 0ULL;
}

void P7LmHeadInt8DeviceBuffers::reset() {
    n_rows = 0u;
    k_cols = 0u;
    mode = kLmHeadInt8Off;
    group_size = 0u;
    footprint_bytes = 0ULL;
    q_i8 = nil;
    scales = nil;
}

bool P7EcfEngramDeviceBuffers::upload(id<MTLDevice> dev, const EcfEngramPacked& packed) {
    num_rows = packed.num_rows;
    mode = packed.mode;
    scale_lo = packed.scale_base_lo;
    scale_hi = packed.scale_base_hi;
    footprint_bytes = ecf_packed_footprint_bytes(packed);
    huff_lut = packed.huff_lut;

    sm4_table    = make_shared_buf(dev, packed.sm4_table.data(),    packed.sm4_table.size());
    huff_stream  = make_shared_buf(dev, packed.huff_stream.data(),  packed.huff_stream.size());
    sb64_offsets = make_shared_buf(dev, packed.sb64_offsets.data(), packed.sb64_offsets.size() * sizeof(uint64_t));
    u15_deltas   = make_shared_buf(dev, packed.u15_deltas.data(),   packed.u15_deltas.size() * sizeof(uint16_t));
    scales_1bit  = make_shared_buf(dev, packed.scales_1bit.data(),  packed.scales_1bit.size());
    huff_lut_buf = make_shared_buf(dev, &packed.huff_lut,           sizeof(HuffLut));
    return sm4_table && huff_stream && sb64_offsets && u15_deltas && scales_1bit && huff_lut_buf;
}

void P7EcfEngramDeviceBuffers::populate_table_ptrs(ModelGlobalWeightPtrs& dst, uint32_t table_idx) const {
    if (table_idx >= kNumEngramLayers) return;
    dst.engram_sb64_offsets[table_idx] = sb64_offsets ? sb64_offsets.gpuAddress : 0ULL;
    dst.engram_u15_deltas[table_idx]   = u15_deltas ? u15_deltas.gpuAddress : 0ULL;
    dst.engram_scales_1bit[table_idx]  = scales_1bit ? scales_1bit.gpuAddress : 0ULL;
    dst.engram_huff_lut_ptr[table_idx] = huff_lut_buf ? huff_lut_buf.gpuAddress : 0ULL;
    dst.engram_table_rows[table_idx]   = num_rows;
    dst.engram_mode                    = mode;
    dst.engram_scale_base_lo           = scale_lo;
    dst.engram_scale_base_hi           = scale_hi;
}

namespace {

// Tiny safetensors metadata reads use inline ::pread loops below (0 thread spawns, EINTR-safe).

// NP-11 (RT1-D1-22/26): Anonymous mmap staging buffer (MAP_PRIVATE | MAP_ANON + VM_INHERIT_NONE)
// with 16 KiB-aligned mapped_len so Engram streaming chunks use 100% direct EOF-safe DMA without libmalloc!
struct EngramAnonStageBuf {
    uint8_t* ptr = nullptr;
    size_t mapped_len = 0u;

    explicit EngramAnonStageBuf(size_t tail_span) {
        const size_t min_len = std::max<size_t>(tail_span, 64u);
        const size_t aligned = (min_len + size_t(16384u - 1u)) & ~size_t(16384u - 1u);
        if (aligned >= min_len) {
            void* p = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p != MAP_FAILED) {
                if (::minherit(p, aligned, VM_INHERIT_NONE) != 0) {
                    ::munmap(p, aligned);
                } else {
                    ptr = static_cast<uint8_t*>(p);
                    mapped_len = aligned;
                }
            }
        }
    }
    ~EngramAnonStageBuf() {
        if (ptr != nullptr && mapped_len > 0u) {
            ::munmap(ptr, mapped_len);
        }
    }
    EngramAnonStageBuf(const EngramAnonStageBuf&) = delete;
    EngramAnonStageBuf& operator=(const EngramAnonStageBuf&) = delete;
};

id<MTLBuffer> alloc_engram_nocopy_buf(id<MTLDevice> dev, size_t byte_len, std::string* err_out) {
    id<MTLBuffer> buf = nil;
    const auto res = ::v41::alloc_anon_mmap_nocopy_buffer(dev, uint64_t(byte_len), buf);
    if (!res.ok || buf == nil) {
        if (err_out) *err_out = "alloc_anon_mmap_nocopy_buffer failed: " + res.error;
        return nil;
    }
    return buf;
}

void compute_engram_slab_bounds(
    uint32_t n_rows,
    uint32_t& out_num_slabs,
    std::array<uint32_t, kEngramTotalResidencySets + 1u>& bounds)
{
    bounds.fill(n_rows);
    bounds[0] = 0u;
    const uint32_t total_sb = (n_rows + 63u) / 64u;
    out_num_slabs = std::max<uint32_t>(1u, std::min<uint32_t>(kEngramTotalResidencySets, total_sb));
    for (uint32_t s = 1u; s < out_num_slabs; ++s) {
        const uint32_t sb = static_cast<uint32_t>((uint64_t(total_sb) * s) / out_num_slabs);
        bounds[s] = std::min<uint32_t>(sb * 64u, n_rows);
    }
    bounds[out_num_slabs] = n_rows;
}

} // namespace

void P7EcfEngramMultiSlabBuffers::finish_streaming_from_disk() {
    if (stream_fd >= 0) {
        ::close(stream_fd);
        stream_fd = -1;
    }
    stream_w_off = 0ULL;
    stream_s_off = 0ULL;
    stream_path.clear();
}

void P7EcfEngramMultiSlabBuffers::reset() {
    finish_streaming_from_disk();
    num_rows = 0u;
    num_slabs = 0u;
    total_footprint_bytes = 0ULL;
    max_slab_bytes = 0ULL;
    huff_lut_buf = nil;
    row_bounds.fill(0u);
    for (auto& sl : slabs) {
        sl = SlabBufs{};
    }
}

bool P7EcfEngramMultiSlabBuffers::upload_from_host_chunked(
    id<MTLDevice> dev,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t n_rows,
    uint8_t slo,
    uint8_t shi,
    uint32_t num_threads,
    std::string* err_out)
{
    reset();
    if (!dev || !w_fp8 || !s8_ue8m0 || n_rows == 0u) {
        if (err_out) *err_out = "Invalid arguments to upload_from_host_chunked";
        return false;
    }
    // UP3-P9 (RT2-D3-18): Fail-closed load-time assert guaranteeing 0.0-error direct-BF16 Engram (no act_quant!).
    const uint64_t n_scales = uint64_t(n_rows) * uint64_t(kEngramHeadDim / 32u);
    for (uint64_t i = 0u; i < n_scales; ++i) {
        const uint8_t es = s8_ue8m0[i];
        if (es < 116u || es > 123u) {
            if (err_out) {
                *err_out = "UP3-P9 Engram scale invariant violated in upload_from_host_chunked: es=" +
                           std::to_string(es) + " outside [116, 123]";
            }
            return false;
        }
    }
    num_rows = n_rows;
    mode = kEngramEcf4BitPackRam;
    scale_lo = slo;
    scale_hi = shi;
    const CanonicalHuffTable htbl = build_optimal_engram_huff_table();
    huff_lut = htbl.lut;
    huff_lut_buf = make_shared_buf(dev, &huff_lut, sizeof(HuffLut));
    if (!huff_lut_buf) {
        if (err_out) *err_out = "Failed allocating HuffLut buffer";
        return false;
    }

    compute_engram_slab_bounds(n_rows, num_slabs, row_bounds);
    constexpr uint32_t kMaxChunkRows = 2097152u; // 512 MiB raw FP8 chunk (exact multiple of 64; < 1 GiB transient!)
    constexpr uint64_t kMaxSingleTableSlabBytes = kMaxSetBytes / 2ULL; // 11,776 MiB = 11.500 GiB (paired <= 23 GiB #4211!)

    // UP1-P13 / W11-18: Centralized cold-load packer thread resolver (clamps to 16 under VM pressure)
    const uint32_t eff_pack_threads = omlx::v41::resolve_v41_pack_threads(num_threads, n_rows);

    try {
    for (uint32_t s = 0u; s < num_slabs; ++s) {
        const uint32_t r_beg = row_bounds[s];
        const uint32_t r_end = row_bounds[s + 1u];
        const uint32_t slab_rows = r_end - r_beg;
        const size_t n_sb_total = (size_t(slab_rows) + 63u) / 64u + 1u;

        // Pre-allocate ALL slab Metal buffers via alloc_anon_mmap_nocopy_buffer (real munmap deallocator,
        // zero libmalloc contention, zero 4.6 GiB duplicate CPU vector!).
        const size_t prealloc_huff_cap = size_t(slab_rows) * 92u + 64u;
        auto& dst = slabs[s];
        dst.row_start = r_beg;
        dst.row_count = slab_rows;
        dst.sm4_table = alloc_engram_nocopy_buf(dev, size_t(slab_rows) * 128u, err_out);
        dst.sb64_offsets = alloc_engram_nocopy_buf(dev, n_sb_total * sizeof(uint64_t), err_out);
        dst.u15_deltas = alloc_engram_nocopy_buf(dev, size_t(slab_rows) * sizeof(uint16_t), err_out);
        dst.scales_1bit = alloc_engram_nocopy_buf(dev, size_t(slab_rows), err_out);
        dst.huff_stream = alloc_engram_nocopy_buf(dev, prealloc_huff_cap, err_out);
        if (!dst.sm4_table || !dst.sb64_offsets || !dst.u15_deltas || !dst.scales_1bit || !dst.huff_stream) {
            if (err_out && err_out->empty()) *err_out = "Failed pre-allocating ECF4 multi-slab NoCopy buffers for slab " + std::to_string(s);
            reset();
            return false;
        }
        uint8_t*  sm4_dst  = static_cast<uint8_t*>(dst.sm4_table.contents);
        uint64_t* sb64_dst = static_cast<uint64_t*>(dst.sb64_offsets.contents);
        uint16_t* u15_dst  = static_cast<uint16_t*>(dst.u15_deltas.contents);
        uint8_t*  s1_dst   = static_cast<uint8_t*>(dst.scales_1bit.contents);
        uint8_t*  huff_dst = static_cast<uint8_t*>(dst.huff_stream.contents);

        size_t huff_cursor = 0u;
        bool spilled = false;
        std::vector<uint8_t> spill_huff;
        size_t sb_cursor = 0u;

        for (uint32_t off = 0u; off < slab_rows; off += kMaxChunkRows) {
            const uint32_t c_rows = std::min<uint32_t>(kMaxChunkRows, slab_rows - off);
            const uint32_t abs_r = r_beg + off;
            const bool was_spilled = spilled;
            const Ecf4DirectPackStats st = pack_ecf4_direct_to_slab_neon_u64(
                htbl,
                w_fp8 + size_t(abs_r) * kEngramHeadDim,
                s8_ue8m0 + size_t(abs_r) * (kEngramHeadDim / 32u),
                c_rows, slo, shi,
                sm4_dst + size_t(off) * 128u,
                s1_dst + size_t(off),
                u15_dst + size_t(off),
                sb64_dst + sb_cursor,
                huff_dst, prealloc_huff_cap, huff_cursor, spilled, spill_huff, eff_pack_threads);
            if (!was_spilled && spilled) {
                dst.huff_stream = nil;
                huff_dst = nullptr;
            }
            sb_cursor += st.sb_written;
        }
        if (!spilled) {
            sb64_dst[sb_cursor] = huff_cursor;
            std::memset(huff_dst + huff_cursor, 0, 64u);
        } else {
            sb64_dst[sb_cursor] = spill_huff.size();
            spill_huff.resize(spill_huff.size() + 64u, 0u);
            dst.huff_stream = alloc_engram_nocopy_buf(dev, spill_huff.size(), err_out);
            if (!dst.huff_stream) {
                if (err_out && err_out->empty()) *err_out = "Failed allocating ECF4 huff_stream NoCopy buffer for slab " + std::to_string(s);
                reset();
                return false;
            }
            std::memcpy(dst.huff_stream.contents, spill_huff.data(), spill_huff.size());
            if (dst.huff_stream.length > spill_huff.size()) {
                std::memset(static_cast<uint8_t*>(dst.huff_stream.contents) + spill_huff.size(), 0,
                            size_t(dst.huff_stream.length) - spill_huff.size());
            }
            spill_huff.clear();
            spill_huff.shrink_to_fit();
        }
        dst.total_bytes = uint64_t(dst.sm4_table.length) + uint64_t(dst.huff_stream.length) +
                          uint64_t(dst.sb64_offsets.length) + uint64_t(dst.u15_deltas.length) +
                          uint64_t(dst.scales_1bit.length);
        if (std::getenv("V41_ECF4_TRACE")) {
            std::fprintf(stderr,
                "[ECF4-HOST-SLAB] slab=%u/%u rows=%u huff_used=%.3fG huff_cap=%.3fG spilled=%d slab_total=%.3fG mtl_alloc=%.2fG\n",
                s, num_slabs, slab_rows,
                double(spilled ? uint64_t(dst.huff_stream.length) : uint64_t(huff_cursor)) / double(1ULL << 30),
                double(prealloc_huff_cap) / double(1ULL << 30),
                spilled ? 1 : 0,
                double(dst.total_bytes) / double(1ULL << 30),
                double(dev.currentAllocatedSize) / double(1ULL << 30));
            std::fflush(stderr);
        }
        if (dst.total_bytes > kMaxSingleTableSlabBytes) {
            if (err_out) {
                *err_out = "ECF4 slab " + std::to_string(s) + " exceeded 11.500 GiB (kMaxSetBytes/2) cap (" +
                           std::to_string(dst.total_bytes) + " B)";
            }
            reset();
            return false;
        }
        total_footprint_bytes += dst.total_bytes;
        max_slab_bytes = std::max(max_slab_bytes, dst.total_bytes);
    }
    return true;
    } catch (const std::exception& ex) {
        if (err_out) *err_out = std::string("upload_from_host_chunked exception: ") + ex.what();
        reset();
        return false;
    } catch (...) {
        if (err_out) *err_out = "upload_from_host_chunked unknown exception";
        reset();
        return false;
    }
}

bool P7EcfEngramMultiSlabBuffers::prepare_streaming_from_disk(
    id<MTLDevice> dev,
    const std::string& safetensors_path,
    const std::string& weight_key,
    const std::string& scale_key,
    uint8_t slo,
    uint8_t shi,
    std::string* err_out)
{
    reset();
    if (!dev) {
        if (err_out) *err_out = "Null MTLDevice";
        return false;
    }
    const int fd = ::open(safetensors_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err_out) *err_out = "prepare_streaming_from_disk: open failed for " + safetensors_path;
        return false;
    }
#ifdef F_NOCACHE
    (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
    (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
    auto fail = [&](const std::string& msg) -> bool {
        ::close(fd);
        reset();
        if (err_out) *err_out = msg;
        return false;
    };

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 8) {
        return fail("prepare_streaming_from_disk: fstat failed or empty safetensors file");
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);

    uint64_t hdr_len = 0;
    {
        size_t got = 0u;
        while (got < sizeof(hdr_len)) {
            const ssize_t r = ::pread(fd, reinterpret_cast<uint8_t*>(&hdr_len) + got, sizeof(hdr_len) - got, static_cast<off_t>(got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return fail("prepare_streaming_from_disk: invalid safetensors header length");
            got += static_cast<size_t>(r);
        }
    }
    if (hdr_len == 0u || hdr_len > (128ULL << 20) || (8ULL + hdr_len) > file_size) {
        return fail("prepare_streaming_from_disk: invalid safetensors header length");
    }
    std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
    {
        size_t got = 0u;
        while (got < hdr_json.size()) {
            const ssize_t r = ::pread(fd, hdr_json.data() + got, hdr_json.size() - got, static_cast<off_t>(8ULL + got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return fail("prepare_streaming_from_disk: failed reading safetensors header");
            got += static_cast<size_t>(r);
        }
    }

    const uint64_t data_base = 8ULL + hdr_len;
    uint64_t w_off = 0ULL, s_off = 0ULL;
    uint32_t n_rows = 0u;
    @autoreleasepool {
        NSData* data = [NSData dataWithBytesNoCopy:hdr_json.data() length:hdr_json.size() freeWhenDone:NO];
        NSError* jerr = nil;
        id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jerr];
        if (![parsed isKindOfClass:[NSDictionary class]]) {
            return fail("prepare_streaming_from_disk: invalid JSON header");
        }
        NSDictionary* dict = (NSDictionary*)parsed;
        id wm_obj = [dict objectForKey:[NSString stringWithUTF8String:weight_key.c_str()]];
        id sm_obj = [dict objectForKey:[NSString stringWithUTF8String:scale_key.c_str()]];
        if (![wm_obj isKindOfClass:[NSDictionary class]] || ![sm_obj isKindOfClass:[NSDictionary class]]) {
            return fail("prepare_streaming_from_disk: missing weight_key or scale_key");
        }
        NSDictionary* wm = (NSDictionary*)wm_obj;
        NSDictionary* sm = (NSDictionary*)sm_obj;
        NSArray* wshape = [wm objectForKey:@"shape"];
        NSArray* sshape = [sm objectForKey:@"shape"];
        NSArray* woffs = [wm objectForKey:@"data_offsets"];
        NSArray* soffs = [sm objectForKey:@"data_offsets"];
        if (![wshape isKindOfClass:[NSArray class]] || ![sshape isKindOfClass:[NSArray class]] ||
            ![woffs isKindOfClass:[NSArray class]] || ![soffs isKindOfClass:[NSArray class]] ||
            wshape.count != 2 || sshape.count != 2 || woffs.count != 2 || soffs.count != 2 ||
            ![wshape[0] isKindOfClass:[NSNumber class]] || ![wshape[1] isKindOfClass:[NSNumber class]] ||
            ![sshape[0] isKindOfClass:[NSNumber class]] || ![sshape[1] isKindOfClass:[NSNumber class]] ||
            ![woffs[0] isKindOfClass:[NSNumber class]] || ![woffs[1] isKindOfClass:[NSNumber class]] ||
            ![soffs[0] isKindOfClass:[NSNumber class]] || ![soffs[1] isKindOfClass:[NSNumber class]]) {
            return fail("prepare_streaming_from_disk: malformed shape/offsets");
        }
        const uint64_t w_rows = [wshape[0] unsignedLongLongValue];
        const uint32_t w_cols = [wshape[1] unsignedIntValue];
        const uint64_t s_rows = [sshape[0] unsignedLongLongValue];
        const uint32_t s_cols = [sshape[1] unsignedIntValue];
        if (w_rows == 0ULL || w_rows > UINT32_MAX || w_rows != s_rows ||
            w_cols != kEngramHeadDim || s_cols != (kEngramHeadDim / 32u)) {
            return fail("prepare_streaming_from_disk: expected [N, 256] weights and [N, 8] scales");
        }
        const uint64_t w_b0 = [woffs[0] unsignedLongLongValue];
        const uint64_t w_b1 = [woffs[1] unsignedLongLongValue];
        const uint64_t s_b0 = [soffs[0] unsignedLongLongValue];
        const uint64_t s_b1 = [soffs[1] unsignedLongLongValue];
        if (w_b1 < w_b0 || (w_b1 - w_b0) != w_rows * uint64_t(kEngramHeadDim) ||
            s_b1 < s_b0 || (s_b1 - s_b0) != s_rows * uint64_t(kEngramHeadDim / 32u)) {
            return fail("prepare_streaming_from_disk: tensor byte size mismatch");
        }
        const uint64_t avail = file_size - data_base;
        if (w_b1 > avail || s_b1 > avail) {
            return fail("prepare_streaming_from_disk: tensor offsets exceed file size");
        }
        n_rows = static_cast<uint32_t>(w_rows);
        w_off = data_base + w_b0;
        s_off = data_base + s_b0;
    }

    num_rows = n_rows;
    mode = kEngramEcf4BitPackRam;
    huff_lut = build_optimal_engram_huff_table().lut;
    huff_lut_buf = make_shared_buf(dev, &huff_lut, sizeof(HuffLut));
    if (!huff_lut_buf) {
        return fail("Failed allocating HuffLut buffer");
    }

    compute_engram_slab_bounds(n_rows, num_slabs, row_bounds);

    // Auto-detect exact top-2 most frequent UE8M0 scales from chunk 0 when (slo==0 && shi==0) so 1-bit scale coding is 100% optimal!
    uint8_t eff_slo = slo;
    uint8_t eff_shi = shi;
    if (eff_slo == 0u && eff_shi == 0u) {
        const uint32_t sample_rows = std::min<uint32_t>(n_rows, 262144u);
        const size_t sample_bytes = size_t(sample_rows) * (kEngramHeadDim / 32u);
        const auto s_dma = ::v41::compute_eof_safe_dma_span(s_off, s_off + uint64_t(sample_bytes), file_size);
        EngramAnonStageBuf sample_stage(s_dma.valid ? static_cast<size_t>(s_dma.tail_span) : 0u);
        uint32_t s_chunks = 0u;
        std::string s_err;
        if (s_dma.valid && sample_stage.ptr != nullptr && sample_stage.mapped_len >= s_dma.mapped_len &&
            ::v41::pread_nocache_8t_eof_safe_fd(
                fd, file_size, sample_stage.ptr, sample_stage.mapped_len, s_dma.aligned_min,
                s_dma.tail_span, ::v41::kMaxStreamingChunkBytes, s_chunks, s_err)) {
            const uint8_t* sample_ptr = sample_stage.ptr + s_dma.head_pad;
            uint64_t hist[256] = {};
            for (size_t i = 0u; i < sample_bytes; ++i) hist[sample_ptr[i]]++;
            uint8_t top1 = 119u, top2 = 120u;
            uint64_t c1 = 0u, c2 = 0u;
            for (uint32_t v = 0u; v < 256u; ++v) {
                if (hist[v] > c1) { c2 = c1; top2 = top1; c1 = hist[v]; top1 = static_cast<uint8_t>(v); }
                else if (hist[v] > c2) { c2 = hist[v]; top2 = static_cast<uint8_t>(v); }
            }
            eff_slo = std::min(top1, top2);
            eff_shi = std::max(top1, top2);
            if (eff_slo == eff_shi) eff_shi = (eff_slo < 255u) ? uint8_t(eff_slo + 1u) : uint8_t(eff_slo - 1u);
        } else {
            eff_slo = 119u;
            eff_shi = 120u;
        }
    }
    scale_lo = eff_slo;
    scale_hi = eff_shi;
    stream_fd = fd;
    stream_w_off = w_off;
    stream_s_off = s_off;
    stream_path = safetensors_path;
    return true;
}

bool P7EcfEngramMultiSlabBuffers::upload_streaming_slab_from_disk(
    id<MTLDevice> dev,
    uint32_t s,
    uint32_t num_threads,
    std::string* err_out)
{
    if (!dev || stream_fd < 0 || s >= num_slabs) {
        if (err_out) *err_out = "upload_streaming_slab_from_disk: invalid state or slab index";
        return false;
    }
    struct stat st_stream{};
    if (::fstat(stream_fd, &st_stream) != 0 || st_stream.st_size < 0) {
        if (err_out) *err_out = "upload_streaming_slab_from_disk: fstat failed";
        reset();
        return false;
    }
    const uint64_t stream_file_size = static_cast<uint64_t>(st_stream.st_size);

    // Stream strictly <= 512 MiB raw FP8 + 16 MiB scales per chunk (< 1 GiB transient; ZERO OOM even atop 40L!)
    constexpr uint32_t kMaxChunkRows = 2097152u; // exact multiple of 64!
    constexpr uint64_t kMaxSingleTableSlabBytes = kMaxSetBytes / 2ULL; // 11,776 MiB = 11.500 GiB (paired <= 23 GiB #4211!)
    const CanonicalHuffTable htbl = build_optimal_engram_huff_table();

    const uint32_t r_beg = row_bounds[s];
    const uint32_t r_end = row_bounds[s + 1u];
    const uint32_t slab_rows = r_end - r_beg;
    // UP1-P13 / W11-18: Centralized cold-load packer thread resolver
    const uint32_t eff_pack_threads = omlx::v41::resolve_v41_pack_threads(num_threads, slab_rows);
    const size_t n_sb_total = (size_t(slab_rows) + 63u) / 64u + 1u;

    // Pre-allocate ALL slab Metal buffers via alloc_anon_mmap_nocopy_buffer (real munmap deallocator,
    // zero libmalloc contention, zero 4.6 GiB duplicate CPU vector!).
    const size_t prealloc_huff_cap = size_t(slab_rows) * 92u + 64u;
    auto& dst = slabs[s];
    dst.row_start = r_beg;
    dst.row_count = slab_rows;
    dst.sm4_table = alloc_engram_nocopy_buf(dev, size_t(slab_rows) * 128u, err_out);
    dst.sb64_offsets = alloc_engram_nocopy_buf(dev, n_sb_total * sizeof(uint64_t), err_out);
    dst.u15_deltas = alloc_engram_nocopy_buf(dev, size_t(slab_rows) * sizeof(uint16_t), err_out);
    dst.scales_1bit = alloc_engram_nocopy_buf(dev, size_t(slab_rows), err_out);
    dst.huff_stream = alloc_engram_nocopy_buf(dev, prealloc_huff_cap, err_out);
    if (!dst.sm4_table || !dst.sb64_offsets || !dst.u15_deltas || !dst.scales_1bit || !dst.huff_stream) {
        if (err_out && err_out->empty()) *err_out = "Failed pre-allocating ECF4 multi-slab NoCopy buffers on slab " + std::to_string(s);
        reset();
        return false;
    }
    uint8_t*  sm4_dst  = static_cast<uint8_t*>(dst.sm4_table.contents);
    uint64_t* sb64_dst = static_cast<uint64_t*>(dst.sb64_offsets.contents);
    uint16_t* u15_dst  = static_cast<uint16_t*>(dst.u15_deltas.contents);
    uint8_t*  s1_dst   = static_cast<uint8_t*>(dst.scales_1bit.contents);
    uint8_t*  huff_dst = static_cast<uint8_t*>(dst.huff_stream.contents);

    size_t huff_cursor = 0u;
    bool spilled = false;
    std::vector<uint8_t> spill_huff;
    size_t sb_cursor = 0u;

    for (uint32_t off = 0u; off < slab_rows; off += kMaxChunkRows) {
        const uint32_t c_rows = std::min<uint32_t>(kMaxChunkRows, slab_rows - off);
        const uint64_t abs_r = uint64_t(r_beg) + off;
        const uint64_t w_abs_beg = stream_w_off + abs_r * uint64_t(kEngramHeadDim);
        const uint64_t w_abs_end = w_abs_beg + uint64_t(c_rows) * uint64_t(kEngramHeadDim);
        const uint64_t s_abs_beg = stream_s_off + abs_r * uint64_t(kEngramHeadDim / 32u);
        const uint64_t s_abs_end = s_abs_beg + uint64_t(c_rows) * uint64_t(kEngramHeadDim / 32u);

        const auto w_dma = ::v41::compute_eof_safe_dma_span(w_abs_beg, w_abs_end, stream_file_size);
        const auto s_dma = ::v41::compute_eof_safe_dma_span(s_abs_beg, s_abs_end, stream_file_size);
        if (!w_dma.valid || !s_dma.valid) {
            reset();
            if (err_out) *err_out = "upload_streaming_slab_from_disk: EOF-safe DMA span validation failed on slab " + std::to_string(s);
            return false;
        }
        EngramAnonStageBuf raw_w(static_cast<size_t>(w_dma.tail_span));
        EngramAnonStageBuf raw_s(static_cast<size_t>(s_dma.tail_span));
        if (!raw_w.ptr || !raw_s.ptr || raw_w.mapped_len < w_dma.mapped_len || raw_s.mapped_len < s_dma.mapped_len) {
            reset();
            if (err_out) *err_out = "upload_streaming_slab_from_disk: anon mmap staging failed on slab " + std::to_string(s);
            return false;
        }
        uint32_t chunks_w = 0u, chunks_s = 0u;
        std::string io_err;
        if (!::v41::pread_nocache_8t_eof_safe_fd(
                stream_fd, stream_file_size, raw_w.ptr, raw_w.mapped_len, w_dma.aligned_min,
                w_dma.tail_span, ::v41::kMaxStreamingChunkBytes, chunks_w, io_err) ||
            !::v41::pread_nocache_8t_eof_safe_fd(
                stream_fd, stream_file_size, raw_s.ptr, raw_s.mapped_len, s_dma.aligned_min,
                s_dma.tail_span, ::v41::kMaxStreamingChunkBytes, chunks_s, io_err)) {
            reset();
            if (err_out) *err_out = "upload_streaming_slab_from_disk: 8T EOF-safe F_NOCACHE pread failed on slab " + std::to_string(s) + ": " + io_err;
            return false;
        }

        // UP3-P9 (S-0085#2): Enforce proven [116..123] UE8M0 scale invariant before NEON packing.
        const uint8_t* s_chunk = raw_s.ptr + s_dma.head_pad;
        const size_t n_sc = size_t(c_rows) * size_t(kEngramHeadDim / 32u);
        for (size_t si = 0u; si < n_sc; ++si) {
            const uint8_t es = s_chunk[si];
            if (es < 116u || es > 123u) {
                reset();
                if (err_out) {
                    *err_out = "upload_streaming_slab_from_disk: Engram UE8M0 scale " +
                               std::to_string(es) + " outside proven [116..123] range on slab " +
                               std::to_string(s);
                }
                return false;
            }
        }

        const bool was_spilled = spilled;
        const Ecf4DirectPackStats st = pack_ecf4_direct_to_slab_neon_u64(
            htbl,
            raw_w.ptr + w_dma.head_pad,
            raw_s.ptr + s_dma.head_pad,
            c_rows, scale_lo, scale_hi,
            sm4_dst + size_t(off) * 128u,
            s1_dst + size_t(off),
            u15_dst + size_t(off),
            sb64_dst + sb_cursor,
            huff_dst, prealloc_huff_cap, huff_cursor, spilled, spill_huff, eff_pack_threads);
        if (!was_spilled && spilled) {
            dst.huff_stream = nil;
            huff_dst = nullptr;
        }
        sb_cursor += st.sb_written;
    }
    if (!spilled) {
        sb64_dst[sb_cursor] = huff_cursor;
        std::memset(huff_dst + huff_cursor, 0, 64u);
    } else {
        sb64_dst[sb_cursor] = spill_huff.size();
        spill_huff.resize(spill_huff.size() + 64u, 0u);
        dst.huff_stream = alloc_engram_nocopy_buf(dev, spill_huff.size(), err_out);
        if (!dst.huff_stream) {
            reset();
            if (err_out && err_out->empty()) *err_out = "Failed allocating ECF4 huff_stream NoCopy buffer on slab " + std::to_string(s);
            return false;
        }
        std::memcpy(dst.huff_stream.contents, spill_huff.data(), spill_huff.size());
        if (dst.huff_stream.length > spill_huff.size()) {
            std::memset(static_cast<uint8_t*>(dst.huff_stream.contents) + spill_huff.size(), 0,
                        size_t(dst.huff_stream.length) - spill_huff.size());
        }
        spill_huff.clear();
        spill_huff.shrink_to_fit();
    }
    dst.total_bytes = uint64_t(dst.sm4_table.length) + uint64_t(dst.huff_stream.length) +
                      uint64_t(dst.sb64_offsets.length) + uint64_t(dst.u15_deltas.length) +
                      uint64_t(dst.scales_1bit.length);
    if (std::getenv("V41_ECF4_TRACE")) {
        mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
        vm_statistics64_data_t vm{};
        host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &cnt);
        task_vm_info_data_t tvm{};
        mach_msg_type_number_t tcnt = TASK_VM_INFO_COUNT;
        task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&tvm), &tcnt);
        const double pg = 16384.0 / double(1ULL << 30);
        const uint64_t final_huff_bytes = spilled ? uint64_t(dst.huff_stream.length) : uint64_t(huff_cursor);
        std::fprintf(stderr,
            "[ECF4-SLAB] file=%s slab=%u/%u huff=%.3f/%.3fG spilled=%d mtl=%.2fG phys=%.2fG wired=%.2fG free=%.2fG comp=%.2fG\n",
            stream_path.c_str(), s, num_slabs,
            double(final_huff_bytes) / double(1ULL << 30),
            double(prealloc_huff_cap) / double(1ULL << 30),
            spilled ? 1 : 0,
            double(dev.currentAllocatedSize) / double(1ULL << 30),
            double(tvm.phys_footprint) / double(1ULL << 30),
            double(vm.wire_count) * pg,
            double(vm.free_count) * pg,
            double(vm.compressor_page_count) * pg);
        std::fflush(stderr);
    }
    if (dst.total_bytes > kMaxSingleTableSlabBytes) {
        if (err_out) {
            *err_out = "ECF4 slab " + std::to_string(s) + " exceeded 11.500 GiB (kMaxSetBytes/2) cap (" +
                       std::to_string(dst.total_bytes) + " B)";
        }
        reset();
        return false;
    }
    total_footprint_bytes += dst.total_bytes;
    max_slab_bytes = std::max(max_slab_bytes, dst.total_bytes);
    return true;
}

bool P7EcfEngramMultiSlabBuffers::upload_streaming_from_disk(
    id<MTLDevice> dev,
    const std::string& safetensors_path,
    const std::string& weight_key,
    const std::string& scale_key,
    uint8_t slo,
    uint8_t shi,
    uint32_t num_threads,
    std::string* err_out)
{
    if (!prepare_streaming_from_disk(dev, safetensors_path, weight_key, scale_key, slo, shi, err_out)) {
        return false;
    }
    for (uint32_t s = 0u; s < num_slabs; ++s) {
        if (!upload_streaming_slab_from_disk(dev, s, num_threads, err_out)) {
            return false;
        }
    }
    finish_streaming_from_disk();
    return true;
}

void P7EcfEngramMultiSlabBuffers::populate_table_ptrs(ModelGlobalWeightPtrs& dst, uint32_t table_idx) const {
    if (table_idx >= kNumEngramLayers) return;
    dst.engram_huff_lut_ptr[table_idx] = huff_lut_buf ? huff_lut_buf.gpuAddress : 0ULL;
    dst.engram_table_rows[table_idx]   = num_rows;
    dst.engram_mode                    = mode;
    dst.engram_scale_base_lo           = scale_lo;
    dst.engram_scale_base_hi           = scale_hi;
    if (num_slabs > 0u) {
        dst.engram_sb64_offsets[table_idx] = slabs[0].sb64_offsets ? slabs[0].sb64_offsets.gpuAddress : 0ULL;
        dst.engram_u15_deltas[table_idx]   = slabs[0].u15_deltas ? slabs[0].u15_deltas.gpuAddress : 0ULL;
        dst.engram_scales_1bit[table_idx]  = slabs[0].scales_1bit ? slabs[0].scales_1bit.gpuAddress : 0ULL;
        if (table_idx == 0u) {
            for (uint32_t s = 0u; s < kEngramTotalResidencySets; ++s) {
                const uint32_t idx = std::min(s, num_slabs - 1u);
                dst.engram_ecf4_slabs[s] = slabs[idx].huff_stream ? slabs[idx].huff_stream.gpuAddress : 0ULL;
                dst.engram_sm4_slabs[s]  = slabs[idx].sm4_table ? slabs[idx].sm4_table.gpuAddress : 0ULL;
            }
            for (uint32_t i = 0u; i <= kEngramTotalResidencySets; ++i) {
                dst.engram_slab_row_start[i] = row_bounds[i];
            }
        }
    } else {
        dst.engram_sb64_offsets[table_idx] = 0ULL;
        dst.engram_u15_deltas[table_idx]   = 0ULL;
        dst.engram_scales_1bit[table_idx]  = 0ULL;
        if (table_idx == 0u) {
            for (uint32_t s = 0u; s < kEngramTotalResidencySets; ++s) {
                dst.engram_ecf4_slabs[s] = 0ULL;
                dst.engram_sm4_slabs[s]  = 0ULL;
            }
            for (uint32_t i = 0u; i <= kEngramTotalResidencySets; ++i) {
                dst.engram_slab_row_start[i] = 0u;
            }
        }
    }
}

void P7EcfEngramMultiSlabBuffers::populate_multislab_desc(
    P7Ecf4MultiSlabDescHost& desc, uint32_t n_total_rows) const
{
    std::memset(&desc, 0, sizeof(desc));
    desc.n_total_rows = n_total_rows;
    desc.num_slabs = num_slabs;
    desc.scale_lo = scale_lo;
    desc.scale_hi = scale_hi;
    for (uint32_t s = 0u; s < num_slabs; ++s) {
        desc.sm4_slabs[s] = slabs[s].sm4_table ? slabs[s].sm4_table.gpuAddress : 0ULL;
        desc.huff_slabs[s] = slabs[s].huff_stream ? slabs[s].huff_stream.gpuAddress : 0ULL;
        desc.sb64_slabs[s] = slabs[s].sb64_offsets ? slabs[s].sb64_offsets.gpuAddress : 0ULL;
        desc.u15_slabs[s] = slabs[s].u15_deltas ? slabs[s].u15_deltas.gpuAddress : 0ULL;
        desc.scales_1bit_slabs[s] = slabs[s].scales_1bit ? slabs[s].scales_1bit.gpuAddress : 0ULL;
    }
    for (uint32_t i = 0u; i <= kEngramTotalResidencySets; ++i) {
        desc.row_bounds[i] = row_bounds[i];
    }
}

std::vector<id<MTLBuffer>> P7EcfEngramMultiSlabBuffers::slab_buffers(uint32_t slab_idx) const {
    std::vector<id<MTLBuffer>> out;
    if (slab_idx >= num_slabs) return out;
    const auto& sl = slabs[slab_idx];
    if (sl.sm4_table)    out.push_back(sl.sm4_table);
    if (sl.huff_stream)  out.push_back(sl.huff_stream);
    if (sl.sb64_offsets) out.push_back(sl.sb64_offsets);
    if (sl.u15_deltas)   out.push_back(sl.u15_deltas);
    if (sl.scales_1bit)  out.push_back(sl.scales_1bit);
    if (slab_idx == 0u && huff_lut_buf) out.push_back(huff_lut_buf);
    return out;
}

namespace {
bool select_sz12_dram_pso(
    const P7MetalPipelines& p,
    uint32_t B,
    uint32_t B_pad,
    id<MTLComputePipelineState> __strong& out_pso,
    uint32_t& out_grid_y,
    uint32_t& out_nsg)
{
    if (B == 0u || B_pad < B) return false;
    // Fail-closed exact routing: ZERO silent fall-through to 32x64 grid_y=3/5!
    if (B_pad == 32u && B <= 32u) {
        out_pso = p.head_nax_32x64;
        out_grid_y = 1u;
        out_nsg = 4u;
    } else if (B_pad == 64u && B <= 64u) {
        out_pso = p.head_nax_64x64;
        out_grid_y = 1u;
        out_nsg = 8u;
    } else if (B_pad == 96u && B <= 96u) {
        out_pso = p.head_bm64_32_asym_8sg_dram;
        out_grid_y = 1u;
        out_nsg = 8u;
    } else if (B_pad == 128u && B <= 128u) {
        out_pso = p.head_nax_128x64;
        out_grid_y = 1u;
        out_nsg = 8u;
    } else if (B_pad == 160u && B <= 160u) {
        out_pso = p.head_bm128_32_asym_8sg_dram;
        out_grid_y = 1u;
        out_nsg = 8u;
    } else if (B_pad == 192u && B <= 192u) {
        out_pso = p.head_bm128_64_asym_8sg_dram;
        out_grid_y = 1u;
        out_nsg = 8u;
    } else if (B_pad == 256u && B <= 256u) {
        out_pso = p.head_bm128_8sg_2iter_dram;
        out_grid_y = 1u;
        out_nsg = 8u;
    } else if (B_pad > 256u && (B_pad % 128u) == 0u) {
        out_pso = p.head_nax_128x64;
        out_grid_y = B_pad / 128u;
        out_nsg = 8u;
    } else if (B_pad > 256u && (B_pad % 64u) == 0u) {
        out_pso = p.head_nax_64x64;
        out_grid_y = B_pad / 64u;
        out_nsg = 8u;
    } else {
        return false;
    }
    return out_pso != nil;
}
} // namespace

bool encode_p7_lm_head(
    id<MTLComputeCommandEncoder> enc,
    const P7MetalPipelines& p,
    const P7SplitZip12DeviceBuffers& head,
    id<MTLBuffer> x_bf16,
    id<MTLBuffer> y_fp32,
    uint32_t B,
    uint32_t B_pad,
    uint32_t flags)
{
    if (B == 0u || !enc || !x_bf16 || !y_fp32 || head.n_rows == 0u || (head.n_rows % 64u) != 0u) return false;
    P7HeadParamsHost params{B, B_pad, head.n_rows, head.k_cols, head.exp_base, 0u, flags, 0u};

    if (B <= 16u) {
        id<MTLComputePipelineState> pso = p.head_gemv_var;
        if (B == 1u)       pso = p.head_gemv_b1;
        else if (B == 2u)  pso = p.head_gemv_b2;
        else if (B == 3u)  pso = p.head_gemv_b3;
        else if (B == 4u)  pso = p.head_gemv_b4;
        else if (B == 5u)  pso = p.head_gemv_b5;
        else if (B == 6u)  pso = p.head_gemv_b6;
        else if (B == 8u)  pso = p.head_gemv_b8;
        else if (B == 16u) pso = p.head_gemv_b16;
        if (!pso) return false;

        [enc setComputePipelineState:pso];
        [enc setBuffer:x_bf16 offset:0 atIndex:0];
        [enc setBuffer:head.sm_u8 offset:0 atIndex:1];
        [enc setBuffer:head.exp4_pk offset:0 atIndex:2];
        [enc setBuffer:head.row_esc_off offset:0 atIndex:3];
        [enc setBuffer:head.esc_pos offset:0 atIndex:4];
        [enc setBuffer:head.esc_bf offset:0 atIndex:5];
        [enc setBuffer:y_fp32 offset:0 atIndex:6];
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        const uint32_t n_tg = (head.n_rows + 15u) / 16u;
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }
    if (B > 32u && (B_pad % 64u) != 0u && B_pad != 96u && B_pad != 160u) {
        std::fprintf(stderr,
            "FATAL(encode_p7_lm_head): B=%u requires B_pad %% 64 == 0 or 96/160 asym (got B_pad=%u); use select_sz12_dram_b_pad(B)\n",
            B, B_pad);
        std::abort();
    }
    if (B > 256u && B <= 320u && B_pad >= 320u && (head.n_rows % 64u) == 0u) {
        if (!p.head_bm128_8sg_2iter_dram || !p.head_nax_64x64_tail256) return false;
        // NP-6: 0 B spill 2-dispatch Wx=2 (1.990 GB vs 4.974 GB Wx=5; 1.49x win, 0-ULP parity!)
        // Dispatch 1: rows 0..255 via p7_head_sz12_bm128_8sg_2iter_dram
        [enc setComputePipelineState:p.head_bm128_8sg_2iter_dram];
        [enc setBuffer:x_bf16 offset:0 atIndex:0];
        [enc setBuffer:head.sm_u8 offset:0 atIndex:1];
        [enc setBuffer:head.exp4_pk offset:0 atIndex:2];
        [enc setBuffer:head.tile_esc_off offset:0 atIndex:3];
        [enc setBuffer:head.tile_esc_val offset:0 atIndex:4];
        [enc setBuffer:y_fp32 offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof(params) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(head.n_rows / 64u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Dispatch 2: rows 256..min(320, B_pad)-1 via p7_head_sz12_nax_inline_64x64_tail256
        [enc setComputePipelineState:p.head_nax_64x64_tail256];
        [enc setBuffer:x_bf16 offset:0 atIndex:0];
        [enc setBuffer:head.sm_u8 offset:0 atIndex:1];
        [enc setBuffer:head.exp4_pk offset:0 atIndex:2];
        [enc setBuffer:head.tile_esc_off offset:0 atIndex:3];
        [enc setBuffer:head.tile_esc_val offset:0 atIndex:4];
        [enc setBuffer:y_fp32 offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof(params) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(head.n_rows / 64u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    uint32_t grid_y = 1u;
    uint32_t NSG = 8u;
    id<MTLComputePipelineState> pso = nil;
    if (!select_sz12_dram_pso(p, B, B_pad, pso, grid_y, NSG)) {
        return false;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:x_bf16 offset:0 atIndex:0];
    [enc setBuffer:head.sm_u8 offset:0 atIndex:1];
    [enc setBuffer:head.exp4_pk offset:0 atIndex:2];
    [enc setBuffer:head.tile_esc_off offset:0 atIndex:3];
    [enc setBuffer:head.tile_esc_val offset:0 atIndex:4];
    [enc setBuffer:y_fp32 offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(head.n_rows / 64u, grid_y, 1)
        threadsPerThreadgroup:MTLSizeMake(32u * NSG, 1, 1)];
    return true;
}

void encode_p7_embed_gather(
    id<MTLComputeCommandEncoder> enc,
    const P7MetalPipelines& p,
    const P7SplitZip12DeviceBuffers& embed,
    id<MTLBuffer> token_ids_i32,
    id<MTLBuffer> out_bf16,
    uint32_t M)
{
    if (M == 0u) return;
    P7EmbedParamsHost params{M, embed.n_rows, embed.k_cols, embed.exp_base};
    [enc setComputePipelineState:p.embed_gather_sz12];
    [enc setBuffer:token_ids_i32 offset:0 atIndex:0];
    [enc setBuffer:embed.sm_u8 offset:0 atIndex:1];
    [enc setBuffer:embed.exp4_pk offset:0 atIndex:2];
    [enc setBuffer:embed.row_esc_off offset:0 atIndex:3];
    [enc setBuffer:embed.esc_pos offset:0 atIndex:4];
    [enc setBuffer:embed.esc_bf offset:0 atIndex:5];
    [enc setBuffer:out_bf16 offset:0 atIndex:6];
    [enc setBytes:&params length:sizeof(params) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void encode_p7_engram_gather(
    id<MTLComputeCommandEncoder> enc,
    const P7MetalPipelines& p,
    const P7EcfEngramDeviceBuffers& table,
    id<MTLBuffer> row_ids_u32,
    id<MTLBuffer> out_bf16,
    uint32_t n_total_rows,
    uint32_t table_idx)
{
    if (n_total_rows == 0u) return;
    P7EngramGatherParamsHost params{n_total_rows, table_idx, table.scale_lo, table.scale_hi};
    const bool is_ecf4 = (table.mode == kEngramEcf4BitPackRam);
    const uint32_t S = is_ecf4 ? 4u : 8u;
    id<MTLComputePipelineState> pso = is_ecf4 ? p.engram_gather_ecf4 : p.engram_gather_ecf8;

    [enc setComputePipelineState:pso];
    [enc setBuffer:row_ids_u32 offset:0 atIndex:0];
    [enc setBuffer:table.sm4_table offset:0 atIndex:1];
    [enc setBuffer:table.huff_stream offset:0 atIndex:2];
    [enc setBuffer:table.sb64_offsets offset:0 atIndex:3];
    [enc setBuffer:table.u15_deltas offset:0 atIndex:4];
    [enc setBuffer:table.scales_1bit offset:0 atIndex:5];
    [enc setBytes:&table.huff_lut length:sizeof(HuffLut) atIndex:6];
    [enc setBuffer:out_bf16 offset:0 atIndex:7];
    [enc setBytes:&params length:sizeof(params) atIndex:8];

    // UP2-P5 W1: Eliminate n_total_rows > 64 occupancy cliff (2..24 TGs -> >= 81 TGs for ALL M >= 4!).
    const uint32_t tpg = (n_total_rows <= 640u) ? S : ((n_total_rows <= 5120u) ? 32u : 256u);
    const uint32_t rows_per_tg = tpg / S;
    const uint32_t n_tg = (n_total_rows + rows_per_tg - 1u) / rows_per_tg;
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
}

void encode_p7_engram_gate_add(
    id<MTLComputeCommandEncoder> enc,
    const P7MetalPipelines& p,
    id<MTLBuffer> h_bf16,
    id<MTLBuffer> kv_bf16,
    id<MTLBuffer> qw_bf16,
    id<MTLBuffer> kw_bf16,
    id<MTLBuffer> image_mask_u8,
    id<MTLBuffer> out_bf16,
    uint32_t M,
    uint32_t hc_mult,
    uint32_t dim,
    float eps,
    bool has_image_mask)
{
    if (M == 0u || hc_mult == 0u) return;
    id<MTLBuffer> h_io = (out_bf16 != nil) ? out_bf16 : h_bf16;
    P7EngramGateParamsHost params{M, hc_mult, dim, has_image_mask ? 1u : 0u, eps, 0u, 0u, 0u};
    [enc setComputePipelineState:p.engram_gate_add];
    [enc setBuffer:h_io offset:0 atIndex:0];
    [enc setBuffer:kv_bf16 offset:0 atIndex:1];
    [enc setBuffer:qw_bf16 offset:0 atIndex:2];
    [enc setBuffer:kw_bf16 offset:0 atIndex:3];
    [enc setBuffer:(image_mask_u8 ? image_mask_u8 : h_bf16) offset:0 atIndex:4];
    [enc setBuffer:out_bf16 offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc setBuffer:h_bf16 offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1, M * hc_mult, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}

static const P7HeadInt8Psos* select_int8_head_psos(const P7MetalPipelines& p, uint32_t int8_mode) {
    if (int8_mode == kLmHeadInt8Q80G32)  return &p.head_q80;
    if (int8_mode == kLmHeadInt8G64Fp16) return &p.head_int8_g64;
    if (int8_mode == kLmHeadInt8PerRow)  return &p.head_int8_row;
    return nullptr;
}

bool encode_p7_lm_head_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint64_t x_bf16_gpu_addr,
    uint64_t y_fp32_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t B,
    uint32_t B_pad,
    uint32_t N,
    bool force_sz12)
{
    if (!enc4 || !arg_table || B == 0u || (N % 64u) != 0u ||
        x_bf16_gpu_addr == 0ULL || y_fp32_gpu_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    const uint32_t int8_mode = force_sz12 ? kLmHeadInt8Off : v41_unpack_head_int8_mode(glob.head_int8_meta);
    const P7HeadInt8Psos* i8 = (glob.head_int8_q != 0ULL && glob.head_int8_scales != 0ULL)
        ? select_int8_head_psos(p, int8_mode)
        : nullptr;

    if (i8 != nullptr) {
        if (B <= 16u) {
            id<MTLComputePipelineState> pso = i8->gemv_var;
            if (B == 1u)       pso = i8->gemv_b1;
            else if (B == 2u)  pso = i8->gemv_b2;
            else if (B == 3u)  pso = i8->gemv_b3;
            else if (B == 4u)  pso = i8->gemv_b4;
            else if (B == 5u)  pso = i8->gemv_b5;
            else if (B == 6u)  pso = i8->gemv_b6;
            else if (B == 8u)  pso = i8->gemv_b8;
            else if (B == 16u) pso = i8->gemv_b16;

            [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
            [arg_table setAddress:glob.head_int8_q atIndex:1];
            [arg_table setAddress:glob.head_int8_scales atIndex:2];
            [arg_table setAddress:y_fp32_gpu_addr atIndex:3];
            [arg_table setAddress:params_gpu_addr atIndex:4];
            [enc4 setArgumentTable:arg_table];
            [enc4 setComputePipelineState:pso];
            const uint32_t n_tg = (N + 15u) / 16u;
            [enc4 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            uint32_t grid_y = 1u;
            uint32_t NSG = 8u;
            id<MTLComputePipelineState> pso = i8->nax_64x64_dram;
            if (B > 192u && B <= 256u && B_pad >= 256u) {
                pso = i8->bm128_8sg_2iter_dram;
                grid_y = 1u;
                NSG = 8u;
            } else if (B > 128u && B <= 192u && B_pad >= 192u) {
                pso = i8->bm128_64_asym_8sg_dram;
                grid_y = 1u;
                NSG = 8u;
            } else if (B_pad >= 128u && (B_pad % 128u) == 0u) {
                pso = i8->nax_128x64_dram;
                grid_y = B_pad / 128u;
                NSG = 8u;
            } else if (B_pad >= 64u && (B_pad % 64u) == 0u) {
                pso = i8->nax_64x64_dram;
                grid_y = B_pad / 64u;
                NSG = 8u;
            } else {
                pso = i8->nax_32x64_dram;
                grid_y = B_pad / 32u;
                NSG = 4u;
            }
            [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
            [arg_table setAddress:glob.head_int8_q atIndex:1];
            [arg_table setAddress:glob.head_int8_scales atIndex:2];
            [arg_table setAddress:y_fp32_gpu_addr atIndex:3];
            [arg_table setAddress:params_gpu_addr atIndex:4];
            [enc4 setArgumentTable:arg_table];
            [enc4 setComputePipelineState:pso];
            [enc4 dispatchThreadgroups:MTLSizeMake(N / 64u, grid_y, 1)
                 threadsPerThreadgroup:MTLSizeMake(32u * NSG, 1, 1)];
        }
        return true;
    }
    if (N == 0u || (N % 64u) != 0u) return false;
    if (B <= 16u) {
        id<MTLComputePipelineState> pso = p.head_gemv_var;
        if (B == 1u)       pso = p.head_gemv_b1;
        else if (B == 2u)  pso = p.head_gemv_b2;
        else if (B == 3u)  pso = p.head_gemv_b3;
        else if (B == 4u)  pso = p.head_gemv_b4;
        else if (B == 5u)  pso = p.head_gemv_b5;
        else if (B == 6u)  pso = p.head_gemv_b6;
        else if (B == 8u)  pso = p.head_gemv_b8;
        else if (B == 16u) pso = p.head_gemv_b16;
        if (!pso) return false;

        [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
        [arg_table setAddress:glob.head_sz12_mant atIndex:1];
        [arg_table setAddress:glob.head_sz12_exp atIndex:2];
        [arg_table setAddress:glob.head_sz12_row_esc_off atIndex:3];
        [arg_table setAddress:glob.head_sz12_esc_idx atIndex:4];
        [arg_table setAddress:glob.head_sz12_esc_val atIndex:5];
        [arg_table setAddress:y_fp32_gpu_addr atIndex:6];
        [arg_table setAddress:params_gpu_addr atIndex:7];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:pso];
        const uint32_t n_tg = (N + 15u) / 16u;
        [enc4 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }
    if (B > 32u && (B_pad % 64u) != 0u && B_pad != 96u && B_pad != 160u) {
        std::fprintf(stderr,
            "FATAL(encode_p7_lm_head_mtl4): B=%u requires B_pad %% 64 == 0 or 96/160 asym (got B_pad=%u); use select_sz12_dram_b_pad(B)\n",
            B, B_pad);
        std::abort();
    }
    if (B > 256u && B <= 320u && B_pad >= 320u && (N % 64u) == 0u) {
        if (!p.head_bm128_8sg_2iter_dram || !p.head_nax_64x64_tail256) return false;
        // NP-6: 0 B spill 2-dispatch Wx=2 (1.990 GB vs 4.974 GB Wx=5; 1.49x win, 0-ULP parity!)
        [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
        [arg_table setAddress:glob.head_sz12_mant atIndex:1];
        [arg_table setAddress:glob.head_sz12_exp atIndex:2];
        [arg_table setAddress:glob.head_sz12_tile_esc_off atIndex:3];
        [arg_table setAddress:glob.head_sz12_tile_esc_val atIndex:4];
        [arg_table setAddress:y_fp32_gpu_addr atIndex:5];
        [arg_table setAddress:params_gpu_addr atIndex:6];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:p.head_bm128_8sg_2iter_dram];
        [enc4 dispatchThreadgroups:MTLSizeMake(N / 64u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc4 setComputePipelineState:p.head_nax_64x64_tail256];
        [enc4 dispatchThreadgroups:MTLSizeMake(N / 64u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    uint32_t grid_y = 1u;
    uint32_t NSG = 8u;
    id<MTLComputePipelineState> pso = nil;
    if (!select_sz12_dram_pso(p, B, B_pad, pso, grid_y, NSG)) {
        return false;
    }
    [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
    [arg_table setAddress:glob.head_sz12_mant atIndex:1];
    [arg_table setAddress:glob.head_sz12_exp atIndex:2];
    [arg_table setAddress:glob.head_sz12_tile_esc_off atIndex:3];
    [arg_table setAddress:glob.head_sz12_tile_esc_val atIndex:4];
    [arg_table setAddress:y_fp32_gpu_addr atIndex:5];
    [arg_table setAddress:params_gpu_addr atIndex:6];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:pso];
    [enc4 dispatchThreadgroups:MTLSizeMake(N / 64u, grid_y, 1)
         threadsPerThreadgroup:MTLSizeMake(32u * NSG, 1, 1)];
    return true;
}

bool encode_p7_lm_head_fused_topk_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint64_t x_bf16_gpu_addr,
    uint64_t dev_topk_keys_gpu_addr,
    uint64_t dev_topk_ids_gpu_addr,
    uint64_t dev_row_state_gpu_addr,
    uint64_t grammar_bitmask_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t B,
    uint32_t N,
    uint32_t grid_x,
    uint64_t out_topk_keys_gpu_addr,
    uint64_t out_topk_ids_gpu_addr,
    uint64_t out_tok_gpu_addr,
    uint64_t out_max_gpu_addr,
    uint64_t out_lse_gpu_addr,
    uint64_t merge_params_gpu_addr)
{
    if (!enc4 || !arg_table || !p.head_bm64_bn64_fused_topk ||
        B == 0u || B > 256u || N == 0u || (N % 64u) != 0u || grid_x == 0u ||
        x_bf16_gpu_addr == 0ULL || dev_topk_keys_gpu_addr == 0ULL ||
        dev_topk_ids_gpu_addr == 0ULL || dev_row_state_gpu_addr == 0ULL ||
        params_gpu_addr == 0ULL) {
        return false;
    }
    const uint32_t eff_gx = std::min<uint32_t>(grid_x, N / 64u);
    [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
    [arg_table setAddress:glob.head_sz12_mant atIndex:1];
    [arg_table setAddress:glob.head_sz12_exp atIndex:2];
    [arg_table setAddress:glob.head_sz12_tile_esc_off atIndex:3];
    [arg_table setAddress:glob.head_sz12_tile_esc_val atIndex:4];
    [arg_table setAddress:dev_topk_keys_gpu_addr atIndex:5];
    [arg_table setAddress:dev_topk_ids_gpu_addr atIndex:6];
    [arg_table setAddress:dev_row_state_gpu_addr atIndex:7];
    [arg_table setAddress:(grammar_bitmask_gpu_addr != 0ULL ? grammar_bitmask_gpu_addr : dev_topk_keys_gpu_addr) atIndex:8];
    [arg_table setAddress:params_gpu_addr atIndex:9];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.head_bm64_bn64_fused_topk];
    [enc4 dispatchThreadgroups:MTLSizeMake(eff_gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (out_topk_keys_gpu_addr != 0ULL && out_topk_ids_gpu_addr != 0ULL &&
        out_tok_gpu_addr != 0ULL && out_max_gpu_addr != 0ULL && out_lse_gpu_addr != 0ULL) {
        if (!p.head_fused_topk_merge) return false;
        [enc4 barrierAfterEncoderStages:MTLStageDispatch
                    beforeEncoderStages:MTLStageDispatch
                      visibilityOptions:MTL4VisibilityOptionDevice];
        [arg_table setAddress:dev_topk_keys_gpu_addr atIndex:0];
        [arg_table setAddress:dev_topk_ids_gpu_addr atIndex:1];
        [arg_table setAddress:dev_row_state_gpu_addr atIndex:2];
        [arg_table setAddress:out_topk_keys_gpu_addr atIndex:3];
        [arg_table setAddress:out_topk_ids_gpu_addr atIndex:4];
        [arg_table setAddress:out_tok_gpu_addr atIndex:5];
        [arg_table setAddress:out_max_gpu_addr atIndex:6];
        [arg_table setAddress:out_lse_gpu_addr atIndex:7];
        [arg_table setAddress:(merge_params_gpu_addr != 0ULL ? merge_params_gpu_addr : params_gpu_addr) atIndex:8];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:p.head_fused_topk_merge];
        [enc4 dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    return true;
}

bool encode_p7_lm_head_fused_argmax_lse_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint64_t x_bf16_gpu_addr,
    uint64_t blk_max_val_gpu_addr,
    uint64_t blk_max_idx_gpu_addr,
    uint64_t blk_sum_exp_gpu_addr,
    uint64_t out_tok_gpu_addr,
    uint64_t out_max_gpu_addr,
    uint64_t out_lse_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t B,
    uint32_t N,
    bool force_16k_fallback,
    uint64_t params_chunk0_gpu_addr,
    uint64_t params_chunk1_gpu_addr,
    uint32_t K,
    bool force_sz12,
    uint64_t grammar_bitmask_gpu_addr)
{
    if (!enc4 || !arg_table || B == 0u || B > kVerifyStageCapM || N == 0u || (N % 64u) != 0u ||
        K == 0u || (K % 64u) != 0u) {
        return false;
    }
    if (!p.head_argmax_lse_final) return false;

    const bool use_grammar_mask = (grammar_bitmask_gpu_addr != 0ULL);
    const uint32_t int8_mode = (force_sz12 || use_grammar_mask) ? kLmHeadInt8Off : v41_unpack_head_int8_mode(glob.head_int8_meta);
    const P7HeadInt8Psos* i8 = (glob.head_int8_q != 0ULL && glob.head_int8_scales != 0ULL)
        ? select_int8_head_psos(p, int8_mode)
        : nullptr;

    if (i8 == nullptr && !use_grammar_mask && B <= 12u) {
        // NP-6: 0 B spill streaming exact SZ12 GEMV (M=1..12: 1.10-1.66x vs bm64; b16 pruned!)
        if (glob.head_sz12_mant == 0ULL || glob.head_sz12_exp == 0ULL) return false;
        id<MTLComputePipelineState> pso = p.head_gemv_argmax_lse[B];
        if (!pso) return false;
        const uint32_t n_blocks = np6_streaming_gemv_n_blocks(B, N);
        [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
        [arg_table setAddress:glob.head_sz12_mant atIndex:1];
        [arg_table setAddress:glob.head_sz12_exp atIndex:2];
        [arg_table setAddress:glob.head_sz12_row_esc_off atIndex:3];
        [arg_table setAddress:glob.head_sz12_esc_idx atIndex:4];
        [arg_table setAddress:glob.head_sz12_esc_val atIndex:5];
        [arg_table setAddress:blk_max_val_gpu_addr atIndex:6];
        [arg_table setAddress:blk_max_idx_gpu_addr atIndex:7];
        [arg_table setAddress:blk_sum_exp_gpu_addr atIndex:8];
        [arg_table setAddress:params_gpu_addr atIndex:9];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:pso];
        [enc4 dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        const char* sv_env = std::getenv("MTL_SHADER_VALIDATION");
        const bool use_16k = force_16k_fallback ||
            (sv_env != nullptr && sv_env[0] != '\0' && std::strcmp(sv_env, "0") != 0);

        const uint32_t n_blocks = N / 64u;
        auto pick_i8_pso = [&](uint32_t chunk_b) -> id<MTLComputePipelineState> {
            if (chunk_b <= 64u) return i8->bm64_8sg_mt1_fused;
            if (chunk_b <= 128u) return use_16k ? i8->bm64_8sg_mt2_fused : i8->bm128_8sg_1iter_fused;
            if (chunk_b <= 192u) return use_16k ? i8->bm64_8sg_mt3_fused : i8->bm128_64_asym_8sg_fused;
            return use_16k ? i8->bm64_8sg_mt4_fused : i8->bm128_8sg_2iter_fused;
        };
        auto pick_sz12_pso = [&](uint32_t chunk_b) -> id<MTLComputePipelineState> {
            if (use_grammar_mask) {
                if (chunk_b <= 64u) return p.head_bm64_8sg_mt1_fused_masked;
                if (chunk_b <= 128u) return use_16k ? p.head_bm64_8sg_mt2_fused_masked : p.head_bm128_8sg_1iter_fused_masked;
                if (chunk_b <= 192u) return use_16k ? p.head_bm64_8sg_mt3_fused_masked : p.head_bm128_64_asym_8sg_fused_masked;
                return use_16k ? p.head_bm64_8sg_mt4_fused_masked : p.head_bm128_8sg_2iter_fused_masked;
            }
            if (chunk_b <= 64u) return p.head_bm64_8sg_mt1_fused;
            if (chunk_b <= 128u) return use_16k ? p.head_bm64_8sg_mt2_fused : p.head_bm128_8sg_1iter_fused;
            if (chunk_b <= 192u) return use_16k ? p.head_bm64_8sg_mt3_fused : p.head_bm128_64_asym_8sg_fused;
            return use_16k ? p.head_bm64_8sg_mt4_fused : p.head_bm128_8sg_2iter_fused;
        };

        auto emit_chunk = [&](uint32_t chunk_b, uint64_t x_addr, uint64_t mv_addr, uint64_t mi_addr,
                              uint64_t se_addr, uint64_t prm_addr, uint64_t gmask_addr) -> bool {
            if (i8 != nullptr) {
                id<MTLComputePipelineState> pso = pick_i8_pso(chunk_b);
                if (!pso) return false;
                [arg_table setAddress:x_addr atIndex:0];
                [arg_table setAddress:glob.head_int8_q atIndex:1];
                [arg_table setAddress:glob.head_int8_scales atIndex:2];
                [arg_table setAddress:mv_addr atIndex:3];
                [arg_table setAddress:mi_addr atIndex:4];
                [arg_table setAddress:se_addr atIndex:5];
                [arg_table setAddress:prm_addr atIndex:6];
                [enc4 setArgumentTable:arg_table];
                [enc4 setComputePipelineState:pso];
                [enc4 dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return true;
            }
            if (glob.head_sz12_mant == 0ULL || glob.head_sz12_exp == 0ULL) return false;
            id<MTLComputePipelineState> pso = pick_sz12_pso(chunk_b);
            if (!pso) return false;
            [arg_table setAddress:x_addr atIndex:0];
            [arg_table setAddress:glob.head_sz12_mant atIndex:1];
            [arg_table setAddress:glob.head_sz12_exp atIndex:2];
            [arg_table setAddress:glob.head_sz12_tile_esc_off atIndex:3];
            [arg_table setAddress:glob.head_sz12_tile_esc_val atIndex:4];
            [arg_table setAddress:mv_addr atIndex:5];
            [arg_table setAddress:mi_addr atIndex:6];
            [arg_table setAddress:se_addr atIndex:7];
            [arg_table setAddress:prm_addr atIndex:8];
            if (use_grammar_mask) {
                [arg_table setAddress:gmask_addr atIndex:9];
            }
            [enc4 setArgumentTable:arg_table];
            [enc4 setComputePipelineState:pso];
            [enc4 dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return true;
        };

        if (B <= 256u) {
            if (!emit_chunk(B, x_bf16_gpu_addr, blk_max_val_gpu_addr, blk_max_idx_gpu_addr,
                            blk_sum_exp_gpu_addr, params_gpu_addr, grammar_bitmask_gpu_addr)) {
                return false;
            }
        } else {
            // NP-3 RT1-D3-12 / W10-03: 2x256 chunked fused argmax+LSE up to kVerifyStageCapM (512)!
            if (params_chunk0_gpu_addr == 0ULL || params_chunk1_gpu_addr == 0ULL ||
                params_chunk0_gpu_addr == params_chunk1_gpu_addr) {
                return false;
            }
            const uint32_t b0 = 256u;
            const uint32_t b1 = B - 256u;
            if (!emit_chunk(b0, x_bf16_gpu_addr, blk_max_val_gpu_addr, blk_max_idx_gpu_addr,
                            blk_sum_exp_gpu_addr, params_chunk0_gpu_addr, grammar_bitmask_gpu_addr)) {
                return false;
            }
            const uint64_t x_off_b = uint64_t(b0) * uint64_t(K) * sizeof(uint16_t);
            const uint64_t blk_off_f = uint64_t(b0) * uint64_t(n_blocks) * sizeof(float);
            const uint64_t blk_off_u = uint64_t(b0) * uint64_t(n_blocks) * sizeof(uint32_t);
            const uint64_t gmask_off_b = use_grammar_mask
                ? (uint64_t(b0) * uint64_t((N + 31u) >> 5) * sizeof(uint32_t))
                : 0ULL;
            if (!emit_chunk(b1, x_bf16_gpu_addr + x_off_b,
                            blk_max_val_gpu_addr + blk_off_f,
                            blk_max_idx_gpu_addr + blk_off_u,
                            blk_sum_exp_gpu_addr + blk_off_f,
                            params_chunk1_gpu_addr,
                            grammar_bitmask_gpu_addr + gmask_off_b)) {
                return false;
            }
        }
    }

    [enc4 barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:blk_max_val_gpu_addr atIndex:0];
    [arg_table setAddress:blk_max_idx_gpu_addr atIndex:1];
    [arg_table setAddress:blk_sum_exp_gpu_addr atIndex:2];
    [arg_table setAddress:out_tok_gpu_addr atIndex:3];
    [arg_table setAddress:out_max_gpu_addr atIndex:4];
    [arg_table setAddress:out_lse_gpu_addr atIndex:5];
    [arg_table setAddress:params_gpu_addr atIndex:6];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.head_argmax_lse_final];
    [enc4 dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool encode_p7_lm_head_dram_bf16_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint64_t x_bf16_gpu_addr,
    uint64_t y_bf16_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t B,
    uint32_t N)
{
    if (enc4 == nil || arg_table == nil || B == 0u || B > 512u || N == 0u ||
        x_bf16_gpu_addr == 0ULL || y_bf16_gpu_addr == 0ULL || params_gpu_addr == 0ULL) {
        return false;
    }
    if (B <= 16u) {
        if (p.head_gemv_var_dram_bf16 == nil) return false;
        [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
        [arg_table setAddress:glob.head_sz12_mant atIndex:1];
        [arg_table setAddress:glob.head_sz12_exp atIndex:2];
        [arg_table setAddress:glob.head_sz12_row_esc_off atIndex:3];
        [arg_table setAddress:glob.head_sz12_esc_idx atIndex:4];
        [arg_table setAddress:glob.head_sz12_esc_val atIndex:5];
        [arg_table setAddress:y_bf16_gpu_addr atIndex:6];
        [arg_table setAddress:params_gpu_addr atIndex:7];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:p.head_gemv_var_dram_bf16];
        const uint32_t tgs = (N + 15u) / 16u;
        [enc4 dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }
    if ((N % 64u) != 0u) return false;
    id<MTLComputePipelineState> pso = (B <= 256u) ? p.head_bm64_8sg_mt4_dram_bf16
                                                  : p.head_bm64_8sg_2iter_dram_bf16;
    if (pso == nil) return false;
    [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
    [arg_table setAddress:glob.head_sz12_mant atIndex:1];
    [arg_table setAddress:glob.head_sz12_exp atIndex:2];
    [arg_table setAddress:glob.head_sz12_tile_esc_off atIndex:3];
    [arg_table setAddress:glob.head_sz12_tile_esc_val atIndex:4];
    [arg_table setAddress:y_bf16_gpu_addr atIndex:5];
    [arg_table setAddress:params_gpu_addr atIndex:6];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:pso];
    [enc4 dispatchThreadgroups:MTLSizeMake(N / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool encode_p7_lm_head_fused_argmax_lse_h1_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint64_t x_bf16_gpu_addr,
    uint64_t blk_max_val_gpu_addr,
    uint64_t blk_max_idx_gpu_addr,
    uint64_t blk_sum_exp_gpu_addr,
    uint64_t blk_sum_u_gpu_addr,
    uint64_t out_tok_gpu_addr,
    uint64_t out_max_gpu_addr,
    uint64_t out_lse_gpu_addr,
    uint64_t out_h1_gpu_addr,
    uint64_t out_entropy_gpu_addr,
    uint64_t params_chunk0_gpu_addr,
    uint64_t params_chunk1_gpu_addr,
    uint32_t B,
    uint32_t N,
    uint32_t hidden_k,
    bool force_16k_fallback)
{
    if (!enc4 || !arg_table || B == 0u || B > 512u || N == 0u || (N % 64u) != 0u) return false;
    if (!p.head_argmax_lse_h1_final || params_chunk0_gpu_addr == 0ULL) return false;
    if (B > 256u && params_chunk1_gpu_addr == 0ULL) return false;

    const char* sv_env = std::getenv("MTL_SHADER_VALIDATION");
    const bool use_16k = force_16k_fallback ||
        (sv_env != nullptr && sv_env[0] != '\0' && std::strcmp(sv_env, "0") != 0);
    const uint32_t n_blocks = N / 64u;
    const uint32_t n_chunks = (B > 256u) ? 2u : 1u;

    for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
        const uint32_t row_off = ci * 256u;
        const uint32_t m_c = (ci == 0u) ? ((B > 256u) ? 256u : B) : (B - 256u);
        const uint64_t pa = (ci == 0u) ? params_chunk0_gpu_addr : params_chunk1_gpu_addr;

        id<MTLComputePipelineState> pso = nil;
        if (m_c <= 64u) {
            pso = p.head_bm64_8sg_mt1_fused_h1;
        } else if (m_c <= 128u) {
            pso = use_16k ? p.head_bm64_8sg_mt2_fused_h1 : p.head_bm128_8sg_1iter_fused_h1;
        } else if (m_c <= 192u) {
            pso = use_16k ? p.head_bm64_8sg_mt3_fused_h1 : p.head_bm128_64_asym_8sg_fused_h1;
        } else {
            pso = use_16k ? p.head_bm64_8sg_mt4_fused_h1 : p.head_bm128_8sg_2iter_fused_h1;
        }
        if (!pso) return false;

        const uint64_t x_off   = uint64_t(row_off) * uint64_t(hidden_k) * sizeof(uint16_t);
        const uint64_t blk_off = uint64_t(row_off) * uint64_t(n_blocks) * sizeof(float);
        const uint64_t ent_off = uint64_t(row_off) * 16ULL;
        const uint64_t row_u32 = uint64_t(row_off) * sizeof(uint32_t);

        [arg_table setAddress:x_bf16_gpu_addr + x_off atIndex:0];
        [arg_table setAddress:glob.head_sz12_mant atIndex:1];
        [arg_table setAddress:glob.head_sz12_exp atIndex:2];
        [arg_table setAddress:glob.head_sz12_tile_esc_off atIndex:3];
        [arg_table setAddress:glob.head_sz12_tile_esc_val atIndex:4];
        [arg_table setAddress:blk_max_val_gpu_addr + blk_off atIndex:5];
        [arg_table setAddress:blk_max_idx_gpu_addr + blk_off atIndex:6];
        [arg_table setAddress:blk_sum_exp_gpu_addr + blk_off atIndex:7];
        [arg_table setAddress:blk_sum_u_gpu_addr + blk_off atIndex:8];
        [arg_table setAddress:pa atIndex:9];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:pso];
        [enc4 dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc4 barrierAfterEncoderStages:MTLStageDispatch
                    beforeEncoderStages:MTLStageDispatch
                      visibilityOptions:MTL4VisibilityOptionDevice];

        [arg_table setAddress:blk_max_val_gpu_addr + blk_off atIndex:0];
        [arg_table setAddress:blk_max_idx_gpu_addr + blk_off atIndex:1];
        [arg_table setAddress:blk_sum_exp_gpu_addr + blk_off atIndex:2];
        [arg_table setAddress:blk_sum_u_gpu_addr + blk_off atIndex:3];
        [arg_table setAddress:out_tok_gpu_addr + row_u32 atIndex:4];
        [arg_table setAddress:out_max_gpu_addr + row_u32 atIndex:5];
        [arg_table setAddress:out_lse_gpu_addr + row_u32 atIndex:6];
        [arg_table setAddress:out_h1_gpu_addr + row_u32 atIndex:7];
        [arg_table setAddress:out_entropy_gpu_addr + ent_off atIndex:8];
        [arg_table setAddress:pa atIndex:9];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:p.head_argmax_lse_h1_final];
        [enc4 dispatchThreadgroups:MTLSizeMake(m_c, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (ci + 1u < n_chunks) {
            [enc4 barrierAfterEncoderStages:MTLStageDispatch
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:MTL4VisibilityOptionDevice];
        }
    }
    return true;
}

bool encode_p7_lm_head_t0_k32_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    const P7T0ShortlistDeviceBuffers& t0_bufs,
    const P7T0ShortlistScratchAddrs& sc,
    uint64_t x_bf16_gpu_addr,
    uint64_t out_tok_gpu_addr,
    uint64_t out_max_gpu_addr,
    uint64_t out_lse_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t B,
    uint32_t N,
    uint32_t K,
    uint32_t* dispatches_added_out,
    bool force_sz12)
{
    // AST-26 + W10-01: When caller forces pure SZ12, reject int4b Stage-1 shortlist cleanly;
    // Stages 2 & 5 always require live SZ12 mant/exp tables!
    if (force_sz12 || glob.head_sz12_mant == 0ULL || glob.head_sz12_exp == 0ULL) {
        return false;
    }
    if (!enc4 || !arg_table || !t0_bufs.is_ready() || B == 0u || B > 256u ||
        N == 0u || (N % 128u) != 0u || K != kDim || K != t0_bufs.k_cols) {
        return false;
    }
    const uint32_t gs = t0_bufs.group_size;
    if (gs != 32u && gs != 64u && gs != 128u) return false;
    // Pruned g32 mc2/mc3: g32 is strictly M <= 64!
    if (gs == 32u && B > 64u) return false;

    if (sc.qa_i8 == 0ULL || sc.sa_kmaj == 0ULL || sc.sx_rmaj == 0ULL ||
        sc.tile_top_val == 0ULL || sc.tile_top_idx == 0ULL ||
        sc.cand_ids == 0ULL || sc.cand_logits == 0ULL ||
        sc.margin_out == 0ULL || sc.margin_fail == 0ULL ||
        sc.fail_row_ids == 0ULL || sc.fail_ind_args == 0ULL ||
        sc.fallback_blk_val == 0ULL || sc.fallback_blk_idx == 0ULL) {
        return false;
    }

    auto emit_dev_bar = [&]() {
        [enc4 barrierAfterEncoderStages:MTLStageDispatch
                    beforeEncoderStages:MTLStageDispatch
                      visibilityOptions:MTL4VisibilityOptionDevice];
    };

    uint32_t ndisp = 0u;
    const uint32_t g_pad = t0_bufs.g_pad;
    const uint32_t prep_tpg = (gs == 32u) ? 32u : 64u;

    // 1. Stage-1 Q4/int4b Shortlist (top-4/block, zero Z_tail56, 0 B spill)
    if (B == 1u) {
        id<MTLComputePipelineState> pso = (gs == 32u) ? p.t0_q4_gemv_b1_g32
                                        : ((gs == 64u) ? p.t0_q4_gemv_b1_g64 : p.t0_q4_gemv_b1_g128);
        if (!pso) return false;
        [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
        [arg_table setAddress:t0_bufs.w_int4b.gpuAddress atIndex:1];
        [arg_table setAddress:t0_bufs.sw_kmaj.gpuAddress atIndex:2];
        [arg_table setAddress:t0_bufs.bw_kmaj.gpuAddress atIndex:3];
        [arg_table setAddress:sc.tile_top_val atIndex:4];
        [arg_table setAddress:sc.tile_top_idx atIndex:5];
        [arg_table setAddress:params_gpu_addr atIndex:6];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:pso];
        [enc4 dispatchThreadgroups:MTLSizeMake(N / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ndisp += 1u;
    } else if (B <= 16u) {
        // M=2..16: sum_act_fp16 + BM=16 BN=128 BF16 x int4b NAX
        const uint32_t m_pad = 16u;
        id<MTLComputePipelineState> pso_sx = (gs == 32u) ? p.t0_sum_act_fp16_g32
                                           : ((gs == 64u) ? p.t0_sum_act_fp16_g64 : p.t0_sum_act_fp16_g128);
        id<MTLComputePipelineState> pso_mm = (gs == 32u) ? p.t0_bm16_bn128_g32
                                           : ((gs == 64u) ? p.t0_bm16_bn128_g64 : p.t0_bm16_bn128_g128);
        if (!pso_sx || !pso_mm) return false;
        [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
        [arg_table setAddress:sc.sx_rmaj atIndex:1];
        [arg_table setAddress:params_gpu_addr atIndex:2];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:pso_sx];
        [enc4 dispatchThreadgroups:MTLSizeMake(g_pad, m_pad, 1) threadsPerThreadgroup:MTLSizeMake(prep_tpg, 1, 1)];
        emit_dev_bar();

        [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
        [arg_table setAddress:sc.sx_rmaj atIndex:1];
        [arg_table setAddress:t0_bufs.w_int4b.gpuAddress atIndex:2];
        [arg_table setAddress:t0_bufs.sw_kmaj.gpuAddress atIndex:3];
        [arg_table setAddress:t0_bufs.bw_rmaj.gpuAddress atIndex:4];
        [arg_table setAddress:sc.tile_top_val atIndex:5];
        [arg_table setAddress:sc.tile_top_idx atIndex:6];
        [arg_table setAddress:params_gpu_addr atIndex:7];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:pso_mm];
        [enc4 dispatchThreadgroups:MTLSizeMake(N / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ndisp += 2u;
    } else {
        // M=17..256: quant_act_i8 + zero-Z_tail56 int8 x int4b NAX
        const uint32_t m_pad = (B <= 32u) ? 32u : (((B + 63u) / 64u) * 64u);
        id<MTLComputePipelineState> pso_q = (gs == 32u) ? p.t0_quant_act_i8_g32
                                          : ((gs == 64u) ? p.t0_quant_act_i8_g64 : p.t0_quant_act_i8_g128);
        id<MTLComputePipelineState> pso_mm = nil;
        uint32_t grid_y = 1u;
        if (B <= 32u) {
            pso_mm = (gs == 32u) ? p.t0_bm32_g32_mc1 : ((gs == 64u) ? p.t0_bm32_g64_mc1 : p.t0_bm32_g128_mc1);
            grid_y = 1u;
        } else if (B <= 64u) {
            pso_mm = (gs == 32u) ? p.t0_bm64_g32_mc1 : ((gs == 64u) ? p.t0_bm64_g64_mc1 : p.t0_bm64_g128_mc1);
            grid_y = 1u;
        } else if (B <= 128u) {
            pso_mm = (gs == 64u) ? p.t0_bm64_g64_mc2_seq : p.t0_bm64_g128_mc2_seq;
            grid_y = 1u;
        } else if (B <= 192u) {
            pso_mm = (gs == 64u) ? p.t0_bm64_g64_mc3_seq : p.t0_bm64_g128_mc3_seq;
            grid_y = 1u;
        } else {
            pso_mm = (gs == 64u) ? p.t0_bm64_g64_mc2_seq : p.t0_bm64_g128_mc2_seq;
            grid_y = 2u;
        }
        if (!pso_q || !pso_mm) return false;

        [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
        [arg_table setAddress:sc.qa_i8 atIndex:1];
        [arg_table setAddress:sc.sa_kmaj atIndex:2];
        [arg_table setAddress:sc.sx_rmaj atIndex:3];
        [arg_table setAddress:params_gpu_addr atIndex:4];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:pso_q];
        [enc4 dispatchThreadgroups:MTLSizeMake(g_pad, m_pad, 1) threadsPerThreadgroup:MTLSizeMake(prep_tpg, 1, 1)];
        emit_dev_bar();

        [arg_table setAddress:sc.qa_i8 atIndex:0];
        [arg_table setAddress:sc.sa_kmaj atIndex:1];
        [arg_table setAddress:sc.sx_rmaj atIndex:2];
        [arg_table setAddress:t0_bufs.w_int4b.gpuAddress atIndex:3];
        [arg_table setAddress:t0_bufs.sw_kmaj.gpuAddress atIndex:4];
        [arg_table setAddress:t0_bufs.bw_rmaj.gpuAddress atIndex:5];
        [arg_table setAddress:sc.tile_top_val atIndex:6];
        [arg_table setAddress:sc.tile_top_idx atIndex:7];
        [arg_table setAddress:params_gpu_addr atIndex:8];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:pso_mm];
        [enc4 dispatchThreadgroups:MTLSizeMake(N / 64u, grid_y, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ndisp += 2u;
    }
    emit_dev_bar();

    // 2. Exact tie-safe global top-32 merge + tau=2.0 margin certificate (0 exp!)
    [arg_table setAddress:sc.tile_top_val atIndex:0];
    [arg_table setAddress:sc.tile_top_idx atIndex:1];
    [arg_table setAddress:sc.cand_ids atIndex:2];
    [arg_table setAddress:sc.margin_out atIndex:3];
    [arg_table setAddress:sc.margin_fail atIndex:4];
    [arg_table setAddress:params_gpu_addr atIndex:5];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.t0_global_top32_merge];
    [enc4 dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    emit_dev_bar();

    // 3. Stage-2 exact SZ12 sparse rescore of the K=32 candidates
    [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
    [arg_table setAddress:glob.head_sz12_mant atIndex:1];
    [arg_table setAddress:glob.head_sz12_exp atIndex:2];
    [arg_table setAddress:glob.head_sz12_row_esc_off atIndex:3];
    [arg_table setAddress:glob.head_sz12_esc_idx atIndex:4];
    [arg_table setAddress:glob.head_sz12_esc_val atIndex:5];
    [arg_table setAddress:sc.cand_ids atIndex:6];
    [arg_table setAddress:sc.cand_logits atIndex:7];
    [arg_table setAddress:params_gpu_addr atIndex:8];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.t0_stage2_sz12_rescore32];
    [enc4 dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    emit_dev_bar();

    // 4. Argmax over K=32 + indirect fail-closed SZ12 dispatch argument builder
    [arg_table setAddress:sc.cand_ids atIndex:0];
    [arg_table setAddress:sc.cand_logits atIndex:1];
    [arg_table setAddress:sc.margin_fail atIndex:2];
    [arg_table setAddress:out_tok_gpu_addr atIndex:3];
    [arg_table setAddress:out_max_gpu_addr atIndex:4];
    [arg_table setAddress:out_lse_gpu_addr atIndex:5];
    [arg_table setAddress:sc.fail_row_ids atIndex:6];
    [arg_table setAddress:sc.fail_ind_args atIndex:7];
    [arg_table setAddress:params_gpu_addr atIndex:8];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.t0_cand32_argmax];
    [enc4 dispatchThreadgroups:MTLSizeMake((B + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    emit_dev_bar();

    // 5. Indirect fail-closed exact full-vocab SZ12 fallback ONLY for rows where margin < tau!
    //    When n_fail == 0 (99.99%+ of rows), grid = (0, 0, 1) -> zero TGs launched, zero host sync!
    [arg_table setAddress:x_bf16_gpu_addr atIndex:0];
    [arg_table setAddress:glob.head_sz12_mant atIndex:1];
    [arg_table setAddress:glob.head_sz12_exp atIndex:2];
    [arg_table setAddress:glob.head_sz12_row_esc_off atIndex:3];
    [arg_table setAddress:glob.head_sz12_esc_idx atIndex:4];
    [arg_table setAddress:glob.head_sz12_esc_val atIndex:5];
    [arg_table setAddress:sc.fail_row_ids atIndex:6];
    [arg_table setAddress:sc.fallback_blk_val atIndex:7];
    [arg_table setAddress:sc.fallback_blk_idx atIndex:8];
    [arg_table setAddress:params_gpu_addr atIndex:9];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.t0_margin_fail_sz12_block_max];
    [enc4 dispatchThreadgroupsWithIndirectBuffer:sc.fail_ind_args
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    emit_dev_bar();

    [arg_table setAddress:sc.fallback_blk_val atIndex:0];
    [arg_table setAddress:sc.fallback_blk_idx atIndex:1];
    [arg_table setAddress:sc.fail_row_ids atIndex:2];
    [arg_table setAddress:out_tok_gpu_addr atIndex:3];
    [arg_table setAddress:out_max_gpu_addr atIndex:4];
    [arg_table setAddress:out_lse_gpu_addr atIndex:5];
    [arg_table setAddress:params_gpu_addr atIndex:6];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.t0_margin_fail_sz12_row_reduce];
    [enc4 dispatchThreadgroupsWithIndirectBuffer:(sc.fail_ind_args + 12ULL)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    ndisp += 5u;
    if (dispatches_added_out) *dispatches_added_out = ndisp;
    return true;
}

void encode_p7_embed_gather_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint64_t token_ids_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t M)
{
    if (M == 0u) return;
    [arg_table setAddress:token_ids_gpu_addr atIndex:0];
    [arg_table setAddress:glob.embed_sz12_mant atIndex:1];
    [arg_table setAddress:glob.embed_sz12_exp atIndex:2];
    [arg_table setAddress:glob.embed_sz12_row_esc_off atIndex:3];
    [arg_table setAddress:glob.embed_sz12_esc_idx atIndex:4];
    [arg_table setAddress:glob.embed_sz12_esc_val atIndex:5];
    [arg_table setAddress:out_bf16_gpu_addr atIndex:6];
    [arg_table setAddress:params_gpu_addr atIndex:7];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.embed_gather_sz12];
    [enc4 dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void encode_p7_engram_gather_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    const ModelGlobalWeightPtrs& glob,
    uint32_t table_idx,
    uint64_t sm4_gpu_addr,
    uint64_t huff_stream_gpu_addr,
    uint64_t row_ids_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t n_total_rows)
{
    if (n_total_rows == 0u || table_idx >= kNumEngramLayers) return;
    const bool is_ecf4 = (glob.engram_mode != kEngramEcf8OptRam);
    const uint32_t S = is_ecf4 ? 4u : 8u;
    id<MTLComputePipelineState> pso = is_ecf4 ? p.engram_gather_ecf4 : p.engram_gather_ecf8;

    [arg_table setAddress:row_ids_gpu_addr atIndex:0];
    [arg_table setAddress:sm4_gpu_addr atIndex:1];
    [arg_table setAddress:huff_stream_gpu_addr atIndex:2];
    [arg_table setAddress:glob.engram_sb64_offsets[table_idx] atIndex:3];
    [arg_table setAddress:glob.engram_u15_deltas[table_idx] atIndex:4];
    [arg_table setAddress:glob.engram_scales_1bit[table_idx] atIndex:5];
    [arg_table setAddress:glob.engram_huff_lut_ptr[table_idx] atIndex:6];
    [arg_table setAddress:out_bf16_gpu_addr atIndex:7];
    [arg_table setAddress:params_gpu_addr atIndex:8];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:pso];

    // UP2-P5 W1: Eliminate n_total_rows > 64 occupancy cliff (2..24 TGs -> >= 81 TGs for ALL M >= 4!).
    const uint32_t tpg = (n_total_rows <= 640u) ? S : ((n_total_rows <= 5120u) ? 32u : 256u);
    const uint32_t rows_per_tg = tpg / S;
    const uint32_t n_tg = (n_total_rows + rows_per_tg - 1u) / rows_per_tg;
    [enc4 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
}

void encode_p7_engram_gather_multislab_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t row_ids_gpu_addr,
    uint64_t huff_lut_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t desc_gpu_addr,
    uint32_t n_total_rows)
{
    if (n_total_rows == 0u) return;
    constexpr uint32_t S = 4u;
    [arg_table setAddress:row_ids_gpu_addr atIndex:0];
    [arg_table setAddress:huff_lut_gpu_addr atIndex:1];
    [arg_table setAddress:out_bf16_gpu_addr atIndex:2];
    [arg_table setAddress:desc_gpu_addr atIndex:3];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.engram_gather_ecf4_multislab];
    // UP2-P5 W1: Eliminate n_total_rows > 64 occupancy cliff (2..24 TGs -> >= 81 TGs for ALL M >= 4!).
    const uint32_t tpg = (n_total_rows <= 640u) ? S : ((n_total_rows <= 5120u) ? 32u : 256u);
    const uint32_t rows_per_tg = tpg / S;
    const uint32_t n_tg = (n_total_rows + rows_per_tg - 1u) / rows_per_tg;
    [enc4 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
}

void encode_p7_engram_gather_tans12_2s_multislab_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    bool parallel_2t,
    uint64_t row_ids_gpu_addr,
    uint64_t tans_lut_gpu_addr,
    uint64_t mag_bf16_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t desc_gpu_addr,
    uint32_t n_total_rows)
{
    if (n_total_rows == 0u) return;
    [arg_table setAddress:row_ids_gpu_addr atIndex:0];
    [arg_table setAddress:tans_lut_gpu_addr atIndex:1];
    [arg_table setAddress:mag_bf16_gpu_addr atIndex:2];
    [arg_table setAddress:out_bf16_gpu_addr atIndex:3];
    [arg_table setAddress:desc_gpu_addr atIndex:4];
    [enc4 setArgumentTable:arg_table];
    id<MTLComputePipelineState> pso = parallel_2t
        ? p.engram_gather_tans12_2s_par_multislab
        : p.engram_gather_tans12_2s_multislab;
    [enc4 setComputePipelineState:pso];
    const uint32_t n_threads = parallel_2t ? (n_total_rows * 2u) : n_total_rows;
    const uint32_t tpg = (n_threads <= 64u) ? 32u : 256u;
    const uint32_t n_tg = (n_threads + tpg - 1u) / tpg;
    [enc4 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
}

void encode_p7_embed_gather_huff8_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t token_ids_gpu_addr,
    uint64_t sm_u8_gpu_addr,
    uint64_t huff_stream_gpu_addr,
    uint64_t row_off_f_gpu_addr,
    uint64_t huff_lut_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t M)
{
    if (M == 0u) return;
    [arg_table setAddress:token_ids_gpu_addr atIndex:0];
    [arg_table setAddress:sm_u8_gpu_addr atIndex:1];
    [arg_table setAddress:huff_stream_gpu_addr atIndex:2];
    [arg_table setAddress:row_off_f_gpu_addr atIndex:3];
    [arg_table setAddress:huff_lut_gpu_addr atIndex:4];
    [arg_table setAddress:out_bf16_gpu_addr atIndex:5];
    [arg_table setAddress:params_gpu_addr atIndex:6];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.embed_gather_huff8_u8len];
    [enc4 dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void encode_p7_engram_gather_fp6_nz_multislab_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t row_ids_gpu_addr,
    uint64_t mag_bf16_lut128_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t desc_gpu_addr,
    uint32_t n_total_rows)
{
    if (n_total_rows == 0u) return;
    [arg_table setAddress:row_ids_gpu_addr atIndex:0];
    [arg_table setAddress:mag_bf16_lut128_gpu_addr atIndex:1];
    [arg_table setAddress:out_bf16_gpu_addr atIndex:2];
    [arg_table setAddress:desc_gpu_addr atIndex:3];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.engram_gather_fp6_nz_multislab];
    const uint32_t n_threads = n_total_rows * 4u;
    const uint32_t tpg = (n_threads <= 64u) ? 32u : 256u;
    const uint32_t n_tg = (n_threads + tpg - 1u) / tpg;
    [enc4 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
}

void encode_p7_engram_gather_multislab_aq_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t row_ids_gpu_addr,
    uint64_t huff_lut_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t desc_gpu_addr,
    uint32_t n_total_rows)
{
    if (n_total_rows == 0u) return;
    constexpr uint32_t S = 4u;
    [arg_table setAddress:row_ids_gpu_addr atIndex:0];
    [arg_table setAddress:huff_lut_gpu_addr atIndex:1];
    [arg_table setAddress:out_bf16_gpu_addr atIndex:2];
    [arg_table setAddress:desc_gpu_addr atIndex:3];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.engram_gather_ecf4_multislab_aq];
    const uint32_t tpg = (n_total_rows <= 640u) ? S : ((n_total_rows <= 5120u) ? 32u : 256u);
    const uint32_t rows_per_tg = tpg / S;
    const uint32_t n_tg = (n_total_rows + rows_per_tg - 1u) / rows_per_tg;
    [enc4 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
}

bool P7DesignBEngramDeviceBuffers::upload_from_packed(
    id<MTLDevice> dev,
    const DesignBEngramPacked& packed)
{
    reset();
    if (!dev || packed.num_rows == 0u || packed.num_blocks == 0u || !designb_is_valid_k(packed.k_rows)) {
        return false;
    }
    num_rows = packed.num_rows;
    k_rows = packed.k_rows;
    mulhi_magic = packed.mulhi_magic;

    // Partition blocks evenly across up to 7 K-row-aligned slabs (14 primary buffers across L1+L14)
    num_slabs = std::max<uint32_t>(1u, std::min<uint32_t>(kEngramTotalResidencySets, packed.num_blocks));
    row_bounds.fill(num_rows);
    row_bounds[0] = 0u;
    total_primary_bytes = 0ULL;
    for (uint32_t s = 0u; s < num_slabs; ++s) {
        const uint32_t b0 = uint32_t((uint64_t(packed.num_blocks) * s) / num_slabs);
        const uint32_t b1 = uint32_t((uint64_t(packed.num_blocks) * (s + 1u)) / num_slabs);
        const uint32_t r1 = (s + 1u == num_slabs) ? num_rows : std::min<uint32_t>(b1 * k_rows, num_rows);
        row_bounds[s + 1u] = r1;
        const uint32_t nb = b1 - b0;
        const size_t payload_bytes = size_t(nb) * kDesignBBlockBytes;
        const size_t buf_bytes = payload_bytes + kDesignBSlabTailBytes;
        id<MTLBuffer> buf = [dev newBufferWithLength:buf_bytes options:MTLResourceStorageModeShared];
        if (!buf) {
            reset();
            return false;
        }
        std::memcpy(buf.contents, packed.blocks.data() + size_t(b0) * kDesignBBlockBytes, payload_bytes);
        std::memset(static_cast<uint8_t*>(buf.contents) + payload_bytes, 0, kDesignBSlabTailBytes);
        blocks_slabs[s] = buf;
        total_primary_bytes += uint64_t(buf_bytes);
    }

    lut_buf = make_shared_buf(dev, &packed.lut, sizeof(packed.lut));
    if (!lut_buf) {
        reset();
        return false;
    }
    if (!packed.ovf_offsets.empty()) {
        ovf_offsets_buf = make_shared_buf(dev, packed.ovf_offsets.data(),
                                          packed.ovf_offsets.size() * sizeof(uint64_t));
        ovf_pool_buf = make_shared_buf(dev, packed.ovf_pool.data(), packed.ovf_pool.size());
        if (!ovf_offsets_buf || !ovf_pool_buf) {
            reset();
            return false;
        }
        total_ovf_bytes = uint64_t(packed.ovf_offsets.size() * sizeof(uint64_t) + packed.ovf_pool.size());
    }
    return true;
}

void P7DesignBEngramDeviceBuffers::populate_desc(
    P7DesignBMultiSlabDescHost& desc,
    uint32_t n_total_rows) const
{
    std::memset(&desc, 0, sizeof(desc));
    for (uint32_t s = 0u; s < kEngramTotalResidencySets; ++s) {
        desc.blocks_slabs[s] = blocks_slabs[s] ? blocks_slabs[s].gpuAddress : 0ULL;
    }
    desc.ovf_offsets_buf = ovf_offsets_buf ? ovf_offsets_buf.gpuAddress : 0ULL;
    desc.ovf_pool_buf = ovf_pool_buf ? ovf_pool_buf.gpuAddress : 0ULL;
    desc.lut_buf = lut_buf ? lut_buf.gpuAddress : 0ULL;
    for (uint32_t s = 0u; s < kEngramTotalResidencySets + 1u; ++s) {
        desc.row_bounds[s] = row_bounds[s];
    }
    desc.n_total_rows = n_total_rows;
    desc.num_slabs = num_slabs;
    desc.k_rows = k_rows;
    desc.mulhi_magic = mulhi_magic;
}

std::vector<id<MTLBuffer>> P7DesignBEngramDeviceBuffers::primary_buffers() const {
    std::vector<id<MTLBuffer>> out;
    out.reserve(num_slabs);
    for (uint32_t s = 0u; s < num_slabs; ++s) {
        if (blocks_slabs[s]) out.push_back(blocks_slabs[s]);
    }
    return out;
}

void P7DesignBEngramDeviceBuffers::reset() {
    num_rows = 0u;
    num_slabs = 0u;
    total_primary_bytes = 0ULL;
    total_ovf_bytes = 0ULL;
    lut_buf = nil;
    ovf_offsets_buf = nil;
    ovf_pool_buf = nil;
    blocks_slabs.fill(nil);
    row_bounds.fill(0u);
}

void encode_p7_engram_gather_designb_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t row_ids_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t desc_gpu_addr,
    uint32_t n_total_rows,
    uint32_t tpg)
{
    if (n_total_rows == 0u || !p.engram_gather_designb_tans12_2s) return;
    const uint32_t eff_tpg = designb_is_valid_tpg(tpg) ? tpg : 4u;
    [arg_table setAddress:row_ids_gpu_addr atIndex:0];
    [arg_table setAddress:out_bf16_gpu_addr atIndex:1];
    [arg_table setAddress:desc_gpu_addr atIndex:2];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.engram_gather_designb_tans12_2s];
    const uint32_t n_tg = (n_total_rows + eff_tpg - 1u) / eff_tpg;
    [enc4 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(eff_tpg, 1, 1)];
}

void encode_p7_engram_gate_add_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t h_io_gpu_addr,
    uint64_t kv_gpu_addr,
    uint64_t qw_gpu_addr,
    uint64_t kw_gpu_addr,
    uint64_t image_mask_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t M,
    uint32_t hc_mult,
    uint32_t dim,
    uint64_t splitd_scratch_io_gpu_addr,
    uint64_t text_idx_gpu_addr)
{
    if (M == 0u || hc_mult == 0u) return;
    [arg_table setAddress:h_io_gpu_addr atIndex:0];
    [arg_table setAddress:kv_gpu_addr atIndex:1];
    [arg_table setAddress:qw_gpu_addr atIndex:2];
    [arg_table setAddress:kw_gpu_addr atIndex:3];
    [arg_table setAddress:(image_mask_gpu_addr ? image_mask_gpu_addr : h_io_gpu_addr) atIndex:4];
    [arg_table setAddress:h_io_gpu_addr atIndex:5];
    [arg_table setAddress:params_gpu_addr atIndex:6];
    if (text_idx_gpu_addr != 0ULL) {
        [arg_table setAddress:text_idx_gpu_addr atIndex:7];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:p.engram_gate_add];
        [enc4 dispatchThreadgroups:MTLSizeMake(1, M * hc_mult, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    } else if (dim == kDim && M <= 8u && splitd_scratch_io_gpu_addr != 0ULL && p.engram_gate_add_splitd != nil) {
        [arg_table setAddress:splitd_scratch_io_gpu_addr atIndex:7];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:p.engram_gate_add_splitd];
        [enc4 dispatchThreadgroups:MTLSizeMake(4u, M * hc_mult, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (dim == kDim && p.engram_gate_add_vec4 != nil) {
        // UP1-P02: 256-thread bfloat4 xr[5] kernel with exact 32-SG canonical FP32 reduction tree
        // (0-ULP bit-exact with canonical 1024-thread p7_engram_gate_add at full vec4 speed).
        [arg_table setAddress:h_io_gpu_addr atIndex:7];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:p.engram_gate_add_vec4];
        [enc4 dispatchThreadgroups:MTLSizeMake(1u, M * hc_mult, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [arg_table setAddress:h_io_gpu_addr atIndex:7];
        [enc4 setArgumentTable:arg_table];
        [enc4 setComputePipelineState:p.engram_gate_add];
        [enc4 dispatchThreadgroups:MTLSizeMake(1, M * hc_mult, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
}

void encode_p7_engram_hash_decode_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t input_ids_gpu_addr,
    uint64_t active_slots_gpu_addr,
    uint64_t engram_hist_gpu_addr,
    uint64_t image_mask_gpu_addr,
    uint64_t token_map_gpu_addr,
    uint64_t mults_gpu_addr,
    uint64_t primes_gpu_addr,
    uint64_t offsets_gpu_addr,
    uint64_t out_row_ids_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t B)
{
    if (B == 0u) return;
    [arg_table setAddress:input_ids_gpu_addr atIndex:0];
    [arg_table setAddress:active_slots_gpu_addr atIndex:1];
    [arg_table setAddress:engram_hist_gpu_addr atIndex:2];
    [arg_table setAddress:(image_mask_gpu_addr ? image_mask_gpu_addr : input_ids_gpu_addr) atIndex:3];
    [arg_table setAddress:token_map_gpu_addr atIndex:4];
    [arg_table setAddress:mults_gpu_addr atIndex:5];
    [arg_table setAddress:primes_gpu_addr atIndex:6];
    [arg_table setAddress:offsets_gpu_addr atIndex:7];
    [arg_table setAddress:out_row_ids_gpu_addr atIndex:8];
    [arg_table setAddress:params_gpu_addr atIndex:9];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.engram_hash_decode];
    [enc4 dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void encode_p7_engram_hash_prefill_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t input_ids_gpu_addr,
    uint64_t multiseq_meta_gpu_addr,
    uint64_t engram_hist_gpu_addr,
    uint64_t image_mask_gpu_addr,
    uint64_t token_map_gpu_addr,
    uint64_t mults_gpu_addr,
    uint64_t primes_gpu_addr,
    uint64_t offsets_gpu_addr,
    uint64_t out_row_ids_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t M)
{
    if (M == 0u) return;
    [arg_table setAddress:input_ids_gpu_addr atIndex:0];
    [arg_table setAddress:multiseq_meta_gpu_addr atIndex:1];
    [arg_table setAddress:engram_hist_gpu_addr atIndex:2];
    [arg_table setAddress:(image_mask_gpu_addr ? image_mask_gpu_addr : input_ids_gpu_addr) atIndex:3];
    [arg_table setAddress:token_map_gpu_addr atIndex:4];
    [arg_table setAddress:mults_gpu_addr atIndex:5];
    [arg_table setAddress:primes_gpu_addr atIndex:6];
    [arg_table setAddress:offsets_gpu_addr atIndex:7];
    [arg_table setAddress:out_row_ids_gpu_addr atIndex:8];
    [arg_table setAddress:params_gpu_addr atIndex:9];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.engram_hash_prefill];
    [enc4 dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void encode_p7_engram_hash_verify_tree_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t slot_hdrs_gpu_addr,
    uint64_t multiseq_meta_gpu_addr,
    uint64_t engram_hist_gpu_addr,
    uint64_t image_mask_gpu_addr,
    uint64_t token_map_gpu_addr,
    uint64_t mults_gpu_addr,
    uint64_t primes_gpu_addr,
    uint64_t offsets_gpu_addr,
    uint64_t out_row_ids_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t M)
{
    if (M == 0u) return;
    [arg_table setAddress:slot_hdrs_gpu_addr atIndex:0];
    [arg_table setAddress:multiseq_meta_gpu_addr atIndex:1];
    [arg_table setAddress:engram_hist_gpu_addr atIndex:2];
    [arg_table setAddress:(image_mask_gpu_addr ? image_mask_gpu_addr : slot_hdrs_gpu_addr) atIndex:3];
    [arg_table setAddress:token_map_gpu_addr atIndex:4];
    [arg_table setAddress:mults_gpu_addr atIndex:5];
    [arg_table setAddress:primes_gpu_addr atIndex:6];
    [arg_table setAddress:offsets_gpu_addr atIndex:7];
    [arg_table setAddress:out_row_ids_gpu_addr atIndex:8];
    [arg_table setAddress:params_gpu_addr atIndex:9];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.engram_hash_verify_tree];
    [enc4 dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void encode_p7_engram_hist_commit_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint64_t input_ids_gpu_addr,
    uint64_t multiseq_meta_gpu_addr,
    uint64_t engram_hist_gpu_addr,
    uint64_t image_mask_gpu_addr,
    uint64_t token_map_gpu_addr,
    uint64_t params_gpu_addr,
    uint32_t num_seqs)
{
    if (num_seqs == 0u) return;
    [arg_table setAddress:input_ids_gpu_addr atIndex:0];
    [arg_table setAddress:multiseq_meta_gpu_addr atIndex:1];
    [arg_table setAddress:engram_hist_gpu_addr atIndex:2];
    [arg_table setAddress:(image_mask_gpu_addr ? image_mask_gpu_addr : input_ids_gpu_addr) atIndex:3];
    [arg_table setAddress:token_map_gpu_addr atIndex:4];
    [arg_table setAddress:params_gpu_addr atIndex:5];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:p.engram_hist_commit];
    const uint32_t n_tg = (num_seqs + 31u) / 32u;
    [enc4 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// ============================================================================
// DiskStreamEngramReader: Native 16 KiB Page-Aligned pread + F_NOCACHE Reader
// ============================================================================
namespace {

constexpr uint64_t kDiskStreamPageAlign = 16384ULL;

struct AlignedPreadScratch {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    bool owns = true;

    AlignedPreadScratch() = default;
    AlignedPreadScratch(uint8_t* external_aligned_ptr, size_t external_cap) noexcept
        : ptr(external_aligned_ptr), cap(external_cap), owns(false) {}

    ~AlignedPreadScratch() {
        if (owns && ptr) {
            std::free(ptr);
        }
        ptr = nullptr;
        cap = 0;
    }

    bool ensure(size_t need) {
        if (need <= cap && ptr != nullptr) return true;
        const size_t new_cap =
            static_cast<size_t>((uint64_t(need) + kDiskStreamPageAlign - 1ULL) & ~(kDiskStreamPageAlign - 1ULL));
        void* raw = nullptr;
        if (::posix_memalign(&raw, static_cast<size_t>(kDiskStreamPageAlign), std::max<size_t>(new_cap, static_cast<size_t>(kDiskStreamPageAlign))) != 0 || !raw) {
            return false;
        }
        if (owns && ptr) std::free(ptr);
        ptr = static_cast<uint8_t*>(raw);
        cap = std::max<size_t>(new_cap, static_cast<size_t>(kDiskStreamPageAlign));
        owns = true;
        return true;
    }
};

// Apple Silicon XNU cluster_io ONLY takes the zero-UBC direct-DMA F_NOCACHE path when
// ALL THREE of (user_buf_ptr, file_offset, byte_len) are 16 KiB page-aligned!
bool pread_span_aligned_nocache(
    int fd,
    uint64_t file_size,
    uint64_t req_off,
    size_t req_len,
    AlignedPreadScratch& scratch,
    size_t& head_pad_out)
{
    if (req_len == 0u) {
        head_pad_out = 0u;
        return true;
    }
    if (req_off > file_size || req_len > file_size - req_off) {
        return false;
    }
    const uint64_t a_off = req_off & ~(kDiskStreamPageAlign - 1ULL);
    const size_t head_pad = static_cast<size_t>(req_off - a_off);
    const uint64_t raw_end = req_off + static_cast<uint64_t>(req_len);
    const uint64_t a_end = std::min<uint64_t>(
        file_size,
        (raw_end + kDiskStreamPageAlign - 1ULL) & ~(kDiskStreamPageAlign - 1ULL));
    const size_t a_len = static_cast<size_t>(a_end - a_off);
    if (!scratch.ensure(a_len)) {
        return false;
    }
    size_t done = 0u;
    while (done < a_len) {
        const ssize_t r = ::pread(
            fd, scratch.ptr + done, a_len - done,
            static_cast<off_t>(a_off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) {
            return false;
        }
        done += static_cast<size_t>(r);
    }
    head_pad_out = head_pad;
    return true;
}

bool pread_all_nocache_aligned(int fd, uint64_t file_size, void* dst, size_t nbytes, uint64_t offset) {
    if (nbytes == 0u) return true;
    if (offset > file_size || nbytes > file_size - offset) return false;
    constexpr size_t kStripeCap = 4ULL << 20; // 4 MiB aligned scratch
    AlignedPreadScratch scratch;
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t cur = 0u;
    while (cur < nbytes) {
        const size_t req_len = std::min<size_t>(kStripeCap, nbytes - cur);
        size_t head_pad = 0u;
        if (!pread_span_aligned_nocache(fd, file_size, offset + cur, req_len, scratch, head_pad)) {
            return false;
        }
        std::memcpy(out + cur, scratch.ptr + head_pad, req_len);
        cur += req_len;
    }
    return true;
}

bool pread_parallel_nocache_aligned(
    int fd,
    uint64_t file_size,
    void* dst,
    size_t nbytes,
    uint64_t offset,
    uint32_t num_threads)
{
    if (nbytes == 0u) return true;
    if (offset > file_size || nbytes > file_size - offset) return false;
    const uint32_t eff_thr = std::min<uint32_t>(std::max<uint32_t>(num_threads, 1u), 16u);
    if (eff_thr <= 1u || nbytes < (4ULL << 20)) {
        return pread_all_nocache_aligned(fd, file_size, dst, nbytes, offset);
    }
    const size_t chunk = (nbytes + eff_thr - 1u) / eff_thr;
    std::atomic<bool> ok{true};
    std::vector<std::thread> workers;
    workers.reserve(eff_thr);
    uint8_t* out = static_cast<uint8_t*>(dst);
    for (uint32_t t = 0u; t < eff_thr; ++t) {
        const size_t begin = size_t(t) * chunk;
        if (begin >= nbytes) break;
        const size_t len = std::min<size_t>(chunk, nbytes - begin);
        workers.emplace_back([&, begin, len]() {
            if (!pread_all_nocache_aligned(fd, file_size, out + begin, len, offset + begin)) {
                ok.store(false, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    return ok.load(std::memory_order_relaxed);
}

} // namespace

struct DiskStreamEngramReader::AsyncPrefetchState {
    struct Slot {
        // Lock ordering (deadlock-impossible): async_state_mu_ -> op_mu -> mu.
        // The background worker thread acquires ONLY `mu`, never `op_mu` or `async_state_mu_`.
        std::mutex op_mu;
        std::mutex mu;
        std::condition_variable cv;
        bool busy = false;
        bool ready = false;
        bool ok = false;
        uint32_t n_rows = 0u;
        double elapsed_ms = 0.0;
        std::string error;
        std::vector<uint32_t> row_ids;
        std::vector<uint16_t> out_bf16;
        std::thread worker;

        std::thread take_worker_locked() {
            std::lock_guard<std::mutex> lk(mu);
            return std::move(worker);
        }

        void join_if_needed() {
            std::lock_guard<std::mutex> op_lk(op_mu);
            std::thread to_join = take_worker_locked();
            if (to_join.joinable()) {
                to_join.join();
            }
            std::lock_guard<std::mutex> lk(mu);
            busy = false;
            ready = false;
            ok = false;
            n_rows = 0u;
            elapsed_ms = 0.0;
            error.clear();
        }

        ~Slot() {
            join_if_needed();
        }
    };

    Slot slots[DiskStreamEngramReader::kAsyncPrefetchSlots];
};

// UP3-P2 (RT2-D4-17): Persistent 16T worker pool + reusable 48 MiB staging buffer +
// decoupled w_page (row >> 6) & s_page (row >> 11) F_NOCACHE pread + exact E8M0 sc==0 -> 0x00400000u.
struct EngramWorkerPool {
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> threads;
    std::function<void(size_t tid, size_t n_threads)> task;
    uint64_t generation = 0ULL;
    size_t remaining = 0u;
    bool stopping = false;

    explicit EngramWorkerPool(size_t n_threads) {
        threads.reserve(n_threads);
        for (size_t t = 0; t < n_threads; ++t) {
            threads.emplace_back([this, t, n_threads]() {
                uint64_t seen_gen = 0ULL;
                for (;;) {
                    std::function<void(size_t, size_t)> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stopping || generation != seen_gen; });
                        if (stopping) return;
                        seen_gen = generation;
                        fn = task;
                    }
                    if (fn) fn(t, n_threads);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--remaining == 0u) {
                            cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    void run(const std::function<void(size_t, size_t)>& fn) {
        if (threads.empty()) {
            fn(0u, 1u);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            task = fn;
            remaining = threads.size();
            ++generation;
        }
        cv_work.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return remaining == 0u; });
        task = nullptr;
    }

    ~EngramWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stopping = true;
        }
        cv_work.notify_all();
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }
    }
};

namespace {
// Exact IEEE FP32 bit pattern for OCP MX E8M0 scale byte (fixes RT2-D4-17 sc==0 -> 2^-127 = 0x00400000u!).
inline uint32_t e8m0_to_f32_bits_exact(uint8_t sc) noexcept {
    if (sc == 0u) return 0x00400000u; // 2^-127 subnormal FP32 (NEVER 0.0f!)
    return uint32_t(sc) << 23;
}

inline uint16_t decode_e4m3_e8m0_to_bf16_exact(uint8_t w_fp8, uint8_t sc) noexcept {
    if (sc == 255u || (w_fp8 & 0x7Fu) == 0x7Fu) return 0x7FC0u; // OCP MX NaN
    if ((w_fp8 & 0x7Fu) == 0u) return uint16_t(uint32_t(w_fp8 & 0x80u) << 8); // exact signed zero
    if (sc == 0u) {
        // Exact E4M3 * 2^-127 using exact FP32 bit pattern 0x00400000u (falls back to table for <10u).
        return fp8_e4m3_scaled_to_bf16_bits(w_fp8, sc);
    }
    if (sc < 10u) {
        return fp8_e4m3_scaled_to_bf16_bits(w_fp8, sc);
    }
    float sf = 0.0f;
    const uint32_t sbits = e8m0_to_f32_bits_exact(sc);
    std::memcpy(&sf, &sbits, sizeof(float));
    // Fast LUT for E4M3FN byte -> float32 (exact IEEE values for all 256 codes).
    static const auto kE4m3Lut = []() {
        std::array<float, 256> lut{};
        for (uint32_t code = 0u; code < 256u; ++code) {
            const uint32_t sign = (code >> 7) & 1u;
            const uint32_t exp = (code >> 3) & 0xFu;
            const uint32_t man = code & 0x7u;
            float v = 0.0f;
            if (exp == 0u) {
                v = std::ldexp(float(man), -9);
            } else if (exp == 15u && man == 7u) {
                v = std::numeric_limits<float>::quiet_NaN();
            } else {
                v = std::ldexp(float(8u + man), int(exp) - 10);
            }
            lut[code] = sign ? -v : v;
        }
        return lut;
    }();
    const float prod = kE4m3Lut[w_fp8] * sf;
    uint32_t u = 0u;
    std::memcpy(&u, &prod, sizeof(float));
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounded = u + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

// Persistent 16T ARM64 NEON group-32 decoder: exact bit-for-bit parity with fp8_e4m3_scaled_to_bf16_bits
// across all 65,536 (w_fp8, sc) pairs, including sc==0 -> 2^-127 (0x00400000u) and NaN -> 0x7FC0u.
inline void decode_e4m3_group32_to_bf16_neon(const uint8_t* w32, uint8_t sc, uint16_t* dst32) noexcept {
    if (sc == 255u) {
#if defined(__ARM_NEON)
        const uint16x8_t qnan = vdupq_n_u16(0x7FC0u);
        vst1q_u16(dst32 + 0, qnan);
        vst1q_u16(dst32 + 8, qnan);
        vst1q_u16(dst32 + 16, qnan);
        vst1q_u16(dst32 + 24, qnan);
#else
        for (uint32_t c = 0u; c < 32u; ++c) dst32[c] = 0x7FC0u;
#endif
        return;
    }
    if (sc < 10u) {
        // Handles sc==0 (2^-127 = 0x00400000u exact, NEVER 0.0f!) and sc in [1..9] subnormals bit-exactly.
        for (uint32_t c = 0u; c < 32u; ++c) {
            dst32[c] = decode_e4m3_e8m0_to_bf16_exact(w32[c], sc);
        }
        return;
    }
#if defined(__ARM_NEON)
    static const auto kE4m3LutNeon = []() {
        std::array<float, 256> lut{};
        for (uint32_t code = 0u; code < 256u; ++code) {
            const uint32_t sign = (code >> 7) & 1u;
            const uint32_t exp = (code >> 3) & 0xFu;
            const uint32_t man = code & 0x7u;
            float v = 0.0f;
            if (exp == 0u) {
                v = std::ldexp(float(man), -9);
            } else if (exp == 15u && man == 7u) {
                v = std::numeric_limits<float>::quiet_NaN();
            } else {
                v = std::ldexp(float(8u + man), int(exp) - 10);
            }
            lut[code] = sign ? -v : v;
        }
        return lut;
    }();
    float sf = 0.0f;
    const uint32_t sbits = e8m0_to_f32_bits_exact(sc);
    std::memcpy(&sf, &sbits, sizeof(float));
    const float32x4_t vsf = vdupq_n_f32(sf);
    const uint32x4_t v7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t v1 = vdupq_n_u32(1u);
    const uint32x4_t vexp_mask = vdupq_n_u32(0x7FFFFFFFu);
    const uint32x4_t vinf = vdupq_n_u32(0x7F800000u);
    const uint32x4_t vqnan = vdupq_n_u32(0x7FC0u);
    for (uint32_t c = 0u; c < 32u; c += 4u) {
        const float tmp[4] = {
            kE4m3LutNeon[w32[c + 0u]],
            kE4m3LutNeon[w32[c + 1u]],
            kE4m3LutNeon[w32[c + 2u]],
            kE4m3LutNeon[w32[c + 3u]],
        };
        const float32x4_t prod = vmulq_f32(vld1q_f32(tmp), vsf);
        const uint32x4_t u = vreinterpretq_u32_f32(prod);
        const uint32x4_t is_nan = vcgtq_u32(vandq_u32(u, vexp_mask), vinf);
        const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), v1);
        const uint32x4_t rne = vshrq_n_u32(vaddq_u32(vaddq_u32(u, v7fff), lsb), 16);
        const uint32x4_t out32 = vbslq_u32(is_nan, vqnan, rne);
        vst1_u16(dst32 + c, vmovn_u32(out32));
    }
#else
    for (uint32_t c = 0u; c < 32u; ++c) {
        dst32[c] = decode_e4m3_e8m0_to_bf16_exact(w32[c], sc);
    }
#endif
}
} // namespace

void DiskStreamEngramReader::ensure_pool_and_stage() const {
    if (!stage_buf_) {
        void* raw = nullptr;
        if (posix_memalign(&raw, 16384u, kReusableStageBytes) == 0 && raw) {
            stage_buf_ = raw;
            stage_cap_ = kReusableStageBytes;
        }
    }
    if (!worker_scratch_buf_) {
        void* raw = nullptr;
        const size_t total_scratch = size_t(kPersistentPoolThreads) * kWorkerScratchBytes;
        if (posix_memalign(&raw, 16384u, total_scratch) == 0 && raw) {
            worker_scratch_buf_ = raw;
        }
    }
    if (!pool_) {
        pool_ = new EngramWorkerPool(kPersistentPoolThreads);
    }
}

void DiskStreamEngramReader::shutdown_pool() const {
    delete pool_;
    pool_ = nullptr;
    if (worker_scratch_buf_) {
        std::free(worker_scratch_buf_);
        worker_scratch_buf_ = nullptr;
    }
    if (stage_buf_) {
        std::free(stage_buf_);
        stage_buf_ = nullptr;
        stage_cap_ = 0u;
    }
}

DiskStreamEngramReader::~DiskStreamEngramReader() {
    close();
    AsyncPrefetchState* st = nullptr;
    {
        std::lock_guard<std::mutex> lk(async_state_mu_);
        st = async_state_;
        async_state_ = nullptr;
    }
    delete st;
}

void DiskStreamEngramReader::cancel_all_async_prefetches() {
    AsyncPrefetchState* st = nullptr;
    {
        std::lock_guard<std::mutex> lk(async_state_mu_);
        st = async_state_;
    }
    if (!st) return;
    for (uint32_t i = 0u; i < kAsyncPrefetchSlots; ++i) {
        st->slots[i].join_if_needed();
    }
}

void DiskStreamEngramReader::cancel_async_prefetch(uint32_t slot_idx) {
    if (slot_idx >= kAsyncPrefetchSlots) return;
    AsyncPrefetchState* st = nullptr;
    {
        std::lock_guard<std::mutex> lk(async_state_mu_);
        st = async_state_;
    }
    if (!st) return;
    st->slots[slot_idx].join_if_needed();
}

bool DiskStreamEngramReader::has_async_prefetch(uint32_t slot_idx) const noexcept {
    if (slot_idx >= kAsyncPrefetchSlots) return false;
    AsyncPrefetchState* st = nullptr;
    {
        std::lock_guard<std::mutex> lk(async_state_mu_);
        st = async_state_;
    }
    if (!st) return false;
    auto& s = st->slots[slot_idx];
    std::lock_guard<std::mutex> lk(s.mu);
    return s.busy || s.ready;
}

bool DiskStreamEngramReader::submit_async_prefetch(
    uint32_t slot_idx,
    const uint32_t* row_ids,
    uint32_t n_rows,
    std::string* err_out)
{
    if (fd_ < 0) {
        if (err_out) *err_out = "DiskStreamEngramReader::submit_async_prefetch: not open";
        return false;
    }
    if (slot_idx >= kAsyncPrefetchSlots) {
        if (err_out) *err_out = "DiskStreamEngramReader::submit_async_prefetch: slot_idx >= 2";
        return false;
    }
    if (n_rows > 0u && !row_ids) {
        if (err_out) *err_out = "DiskStreamEngramReader::submit_async_prefetch: null row_ids";
        return false;
    }
    AsyncPrefetchState* st = nullptr;
    {
        std::lock_guard<std::mutex> lk(async_state_mu_);
        if (!async_state_) {
            async_state_ = new AsyncPrefetchState();
        }
        st = async_state_;
    }
    auto& s = st->slots[slot_idx];
    std::lock_guard<std::mutex> op_lk(s.op_mu);
    {
        std::thread to_join = s.take_worker_locked();
        if (to_join.joinable()) {
            to_join.join();
        }
    }
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.busy = true;
        s.ready = false;
        s.ok = false;
        s.n_rows = n_rows;
        s.elapsed_ms = 0.0;
        s.error.clear();
        if (n_rows > 0u) {
            s.row_ids.assign(row_ids, row_ids + n_rows);
        } else {
            s.row_ids.clear();
        }
        s.out_bf16.resize(size_t(n_rows) * size_t(row_dim_));
        s.worker = std::thread([this, &s]() {
            double dt_ms = 0.0;
            std::string lerr;
            const bool ok = this->gather_rows_bf16(
                s.row_ids.data(), s.n_rows, s.out_bf16.data(), &dt_ms, &lerr);
            {
                std::lock_guard<std::mutex> wlk(s.mu);
                s.ok = ok;
                s.elapsed_ms = dt_ms;
                s.error = std::move(lerr);
                s.busy = false;
                s.ready = true;
            }
            s.cv.notify_all();
        });
    }
    return true;
}

bool DiskStreamEngramReader::wait_async_prefetch_into(
    uint32_t slot_idx,
    uint16_t* out_bf16,
    uint32_t expected_rows,
    double* elapsed_ms_out,
    std::string* err_out)
{
    if (slot_idx >= kAsyncPrefetchSlots) {
        if (err_out) *err_out = "DiskStreamEngramReader::wait_async_prefetch_into: invalid slot";
        return false;
    }
    AsyncPrefetchState* st = nullptr;
    {
        std::lock_guard<std::mutex> lk(async_state_mu_);
        st = async_state_;
    }
    if (!st) {
        if (err_out) *err_out = "DiskStreamEngramReader::wait_async_prefetch_into: invalid slot";
        return false;
    }
    auto& s = st->slots[slot_idx];
    std::lock_guard<std::mutex> op_lk(s.op_mu);
    {
        std::unique_lock<std::mutex> lk(s.mu);
        s.cv.wait(lk, [&]() { return !s.busy; });
        if (!s.ready) {
            if (err_out) *err_out = "DiskStreamEngramReader::wait_async_prefetch_into: slot not submitted";
            return false;
        }
    }
    {
        std::thread to_join = s.take_worker_locked();
        if (to_join.joinable()) {
            to_join.join();
        }
    }
    std::lock_guard<std::mutex> lk(s.mu);
    const bool ok = s.ok;
    const uint32_t got_rows = s.n_rows;
    const double dt_ms = s.elapsed_ms;
    const std::string err = s.error;
    s.ready = false;
    if (!ok) {
        if (err_out) *err_out = err.empty() ? "DiskStreamEngramReader async prefetch failed" : err;
        return false;
    }
    if (got_rows != expected_rows) {
        if (err_out) {
            *err_out = "DiskStreamEngramReader async prefetch row count mismatch (" +
                       std::to_string(got_rows) + " vs " + std::to_string(expected_rows) + ")";
        }
        return false;
    }
    if (expected_rows > 0u) {
        if (!out_bf16) {
            if (err_out) *err_out = "DiskStreamEngramReader::wait_async_prefetch_into: null out_bf16";
            return false;
        }
        std::memcpy(out_bf16, s.out_bf16.data(), size_t(expected_rows) * size_t(row_dim_) * sizeof(uint16_t));
    }
    if (elapsed_ms_out) *elapsed_ms_out = dt_ms;
    return true;
}

void DiskStreamEngramReader::close() {
    cancel_all_async_prefetches();
    std::lock_guard<std::mutex> gather_lk(gather_mu_);
    shutdown_pool();
    pinned_scales_.clear();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    path_.clear();
    file_size_ = 0;
    data_base_ = 0;
    weight_offset_ = 0;
    scale_offset_ = 0;
    num_rows_ = 0;
}

bool DiskStreamEngramReader::pin_scales_in_ram(std::string* err_out) {
    std::lock_guard<std::mutex> gather_lk(gather_mu_);
    if (fd_ < 0 || num_rows_ == 0u) {
        if (err_out) *err_out = "DiskStreamEngramReader::pin_scales_in_ram: not open";
        return false;
    }
    const size_t total_scale_bytes = static_cast<size_t>(num_rows_ * 8ULL);
    pinned_scales_.resize(total_scale_bytes);
    if (!pread_all_nocache_aligned(fd_, file_size_, pinned_scales_.data(), total_scale_bytes, scale_offset_)) {
        pinned_scales_.clear();
        if (err_out) *err_out = "DiskStreamEngramReader::pin_scales_in_ram: pread failed";
        return false;
    }
    return true;
}

bool DiskStreamEngramReader::open(
    const std::string& safetensors_path,
    const std::string& weight_key,
    const std::string& scale_key,
    std::string* err_out)
{
    close();
    const int fd = ::open(safetensors_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err_out) *err_out = "DiskStreamEngramReader: open failed for " + safetensors_path;
        return false;
    }
#ifdef F_NOCACHE
    (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
    (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 8) {
        ::close(fd);
        if (err_out) *err_out = "DiskStreamEngramReader: fstat failed or empty safetensors file";
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    uint64_t hdr_len = 0;
    if (!pread_all_nocache_aligned(fd, file_size, &hdr_len, 8u, 0ULL) ||
        hdr_len == 0 || hdr_len > (128ULL << 20) || (8ULL + hdr_len) > file_size) {
        ::close(fd);
        if (err_out) *err_out = "DiskStreamEngramReader: invalid safetensors header length";
        return false;
    }
    std::string hdr_bytes(static_cast<size_t>(hdr_len), '\0');
    if (!pread_all_nocache_aligned(fd, file_size, hdr_bytes.data(), static_cast<size_t>(hdr_len), 8ULL)) {
        ::close(fd);
        if (err_out) *err_out = "DiskStreamEngramReader: failed reading safetensors header";
        return false;
    }
    @autoreleasepool {
        NSData* data = [NSData dataWithBytesNoCopy:hdr_bytes.data()
                                            length:hdr_bytes.size()
                                      freeWhenDone:NO];
        NSError* json_err = nil;
        id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:&json_err];
        if (![parsed isKindOfClass:[NSDictionary class]]) {
            ::close(fd);
            if (err_out) *err_out = "DiskStreamEngramReader: invalid JSON safetensors header";
            return false;
        }
        NSDictionary* root = (NSDictionary*)parsed;
        NSDictionary* w_meta = root[[NSString stringWithUTF8String:weight_key.c_str()]];
        NSDictionary* s_meta = root[[NSString stringWithUTF8String:scale_key.c_str()]];
        if (![w_meta isKindOfClass:[NSDictionary class]] || ![s_meta isKindOfClass:[NSDictionary class]]) {
            ::close(fd);
            if (err_out) *err_out = "DiskStreamEngramReader: missing weight_key or scale_key in header";
            return false;
        }
        id w_dtype_obj = w_meta[@"dtype"];
        id s_dtype_obj = s_meta[@"dtype"];
        id w_shape_obj = w_meta[@"shape"];
        id s_shape_obj = s_meta[@"shape"];
        id w_offs_obj  = w_meta[@"data_offsets"];
        id s_offs_obj  = s_meta[@"data_offsets"];
        if (![w_dtype_obj isKindOfClass:[NSString class]] ||
            ![s_dtype_obj isKindOfClass:[NSString class]] ||
            ![w_shape_obj isKindOfClass:[NSArray class]] ||
            ![s_shape_obj isKindOfClass:[NSArray class]] ||
            ![w_offs_obj isKindOfClass:[NSArray class]] ||
            ![s_offs_obj isKindOfClass:[NSArray class]]) {
            ::close(fd);
            if (err_out) *err_out = "DiskStreamEngramReader: malformed weight/scale metadata types";
            return false;
        }
        NSString* w_dtype = (NSString*)w_dtype_obj;
        NSString* s_dtype = (NSString*)s_dtype_obj;
        NSArray* w_shape = (NSArray*)w_shape_obj;
        NSArray* s_shape = (NSArray*)s_shape_obj;
        NSArray* w_offs  = (NSArray*)w_offs_obj;
        NSArray* s_offs  = (NSArray*)s_offs_obj;
        auto is_nonneg_nonbool_num = [](id obj) -> bool {
            if (![obj isKindOfClass:[NSNumber class]]) return false;
            if (CFGetTypeID((__bridge CFTypeRef)obj) == CFBooleanGetTypeID()) return false;
            return [(NSNumber*)obj longLongValue] >= 0;
        };
        if (w_shape.count != 2 || s_shape.count != 2 ||
            w_offs.count != 2 || s_offs.count != 2 ||
            !is_nonneg_nonbool_num(w_shape[0]) ||
            !is_nonneg_nonbool_num(w_shape[1]) ||
            !is_nonneg_nonbool_num(s_shape[0]) ||
            !is_nonneg_nonbool_num(s_shape[1]) ||
            !is_nonneg_nonbool_num(w_offs[0]) ||
            !is_nonneg_nonbool_num(w_offs[1]) ||
            !is_nonneg_nonbool_num(s_offs[0]) ||
            !is_nonneg_nonbool_num(s_offs[1])) {
            ::close(fd);
            if (err_out) *err_out = "DiskStreamEngramReader: malformed weight/scale metadata";
            return false;
        }
        const bool w_ok = [w_dtype hasPrefix:@"F8_E4M3"] || [w_dtype isEqualToString:@"U8"];
        const bool s_ok = [s_dtype hasPrefix:@"F8_E8M0"] || [s_dtype isEqualToString:@"U8"];
        if (!w_ok || !s_ok) {
            ::close(fd);
            if (err_out) *err_out = "DiskStreamEngramReader: expected F8_E4M3 weights and F8_E8M0 scales";
            return false;
        }
        const uint64_t w_rows = [w_shape[0] unsignedLongLongValue];
        const uint64_t w_cols = [w_shape[1] unsignedLongLongValue];
        const uint64_t s_rows = [s_shape[0] unsignedLongLongValue];
        const uint64_t s_cols = [s_shape[1] unsignedLongLongValue];
        const uint64_t data_base = 8ULL + hdr_len;
        if (data_base > file_size ||
            w_rows == 0 || w_rows > UINT32_MAX ||
            w_rows != s_rows || w_cols != 256ULL || s_cols != 8ULL ||
            w_rows > (file_size - data_base) / 256ULL) {
            ::close(fd);
            if (err_out) *err_out = "DiskStreamEngramReader: expected [N, 256] weights and [N, 8] scales within file bounds";
            return false;
        }
        const uint64_t w_b0 = [w_offs[0] unsignedLongLongValue];
        const uint64_t w_b1 = [w_offs[1] unsignedLongLongValue];
        const uint64_t s_b0 = [s_offs[0] unsignedLongLongValue];
        const uint64_t s_b1 = [s_offs[1] unsignedLongLongValue];
        if (w_b1 < w_b0 || (w_b1 - w_b0) != w_rows * 256ULL ||
            s_b1 < s_b0 || (s_b1 - s_b0) != s_rows * 8ULL) {
            ::close(fd);
            if (err_out) *err_out = "DiskStreamEngramReader: tensor byte size mismatch";
            return false;
        }
        if (w_b1 > (file_size - data_base) || s_b1 > (file_size - data_base)) {
            ::close(fd);
            if (err_out) *err_out = "DiskStreamEngramReader: tensor offsets exceed file size";
            return false;
        }
        std::lock_guard<std::mutex> gather_lk(gather_mu_);
        shutdown_pool();
        pinned_scales_.clear();
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        fd_ = fd;
        path_ = safetensors_path;
        file_size_ = file_size;
        data_base_ = data_base;
        weight_offset_ = data_base_ + w_b0;
        scale_offset_ = data_base_ + s_b0;
        num_rows_ = w_rows;
        row_dim_ = static_cast<uint32_t>(w_cols);
        scale_cols_ = static_cast<uint32_t>(s_cols);
    }
    return true;
}

bool DiskStreamEngramReader::gather_rows_bf16(
    const uint32_t* row_ids,
    uint32_t n_rows,
    uint16_t* out_bf16,
    double* elapsed_ms_out,
    std::string* err_out) const
{
    std::lock_guard<std::mutex> gather_lk(gather_mu_);
    if (fd_ < 0) {
        if (err_out) *err_out = "DiskStreamEngramReader: not open";
        return false;
    }
    if (n_rows == 0u) {
        if (elapsed_ms_out) *elapsed_ms_out = 0.0;
        return true;
    }
    if (!row_ids || !out_bf16) {
        if (err_out) *err_out = "DiskStreamEngramReader: null row_ids or out_bf16";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < n_rows; ++i) {
        if (uint64_t(row_ids[i]) >= num_rows_) {
            if (err_out) *err_out = "DiskStreamEngramReader: row_id out of bounds";
            return false;
        }
    }

    // Deduplicate & sort unique row IDs so adjacent rows coalesce into <= 64 KiB gap runs.
    std::vector<uint32_t> order(n_rows);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return row_ids[a] < row_ids[b];
    });
    std::vector<uint32_t> uniq_rows;
    uniq_rows.reserve(n_rows);
    std::vector<uint32_t> inv_map(n_rows);
    for (uint32_t idx : order) {
        const uint32_t r = row_ids[idx];
        if (uniq_rows.empty() || uniq_rows.back() != r) {
            uniq_rows.push_back(r);
        }
        inv_map[idx] = static_cast<uint32_t>(uniq_rows.size() - 1u);
    }

    // D-0012 #1 & #2: Coalesce sorted unique rows by PHYSICAL 16 KiB file pages
    // (`file_off = base_off + row * row_bytes`, `pb = file_off >> 14`, `pe = (file_off + row_bytes - 1) >> 14`),
    // read directly into persistent per-worker 256 KiB 16 KiB-aligned scratch (zero per-call posix_memalign/free),
    // and stage ONLY compact 264 B/row (256 B weights + 8 B scales; 117x less RAM than full-page staging!).
    ensure_pool_and_stage();
    const uint32_t n_uniq = static_cast<uint32_t>(uniq_rows.size());
    constexpr uint64_t kPage16KShift = 14ULL;
    constexpr uint32_t kMaxRunPages = 16u; // 16 * 16 KiB = 256 KiB == kWorkerScratchBytes
    struct RowRun {
        uint32_t u_lo;
        uint32_t u_hi;
        uint64_t p_start;
        uint32_t p_count;
    };
    auto build_row_runs = [&](uint64_t base_off, uint64_t row_bytes) {
        std::vector<RowRun> out;
        if (n_uniq == 0u) return out;
        out.reserve(n_uniq);
        uint32_t u_lo = 0u;
        const uint64_t off0 = base_off + uint64_t(uniq_rows[0]) * row_bytes;
        uint64_t cur_p_start = off0 >> kPage16KShift;
        uint64_t cur_p_end = (off0 + row_bytes - 1ULL) >> kPage16KShift;
        for (uint32_t u = 1u; u < n_uniq; ++u) {
            const uint64_t off = base_off + uint64_t(uniq_rows[u]) * row_bytes;
            const uint64_t pb = off >> kPage16KShift;
            const uint64_t pe = (off + row_bytes - 1ULL) >> kPage16KShift;
            if (pb <= cur_p_end + 1ULL && (pe - cur_p_start + 1ULL) <= uint64_t(kMaxRunPages)) {
                if (pe > cur_p_end) cur_p_end = pe;
            } else {
                out.push_back(RowRun{u_lo, u, cur_p_start, static_cast<uint32_t>(cur_p_end - cur_p_start + 1ULL)});
                u_lo = u;
                cur_p_start = pb;
                cur_p_end = pe;
            }
        }
        out.push_back(RowRun{u_lo, n_uniq, cur_p_start, static_cast<uint32_t>(cur_p_end - cur_p_start + 1ULL)});
        return out;
    };
    const auto w_runs = build_row_runs(weight_offset_, 256ULL);
    const auto s_runs = pinned_scales_.empty() ? build_row_runs(scale_offset_, 8ULL) : std::vector<RowRun>{};

    // Partition reusable 48 MiB staging buffer into compact [n_uniq * 256 B] + [n_uniq * 8 B]
    // (fits up to ~190,650 unique rows / ~7,940 prefill tokens with zero overflow allocation).
    const size_t w_need_bytes = size_t(n_uniq) * 256u;
    const size_t s_need_bytes = pinned_scales_.empty() ? (size_t(n_uniq) * 8u) : 0u;
    const size_t total_need_bytes = w_need_bytes + s_need_bytes;
    std::unique_ptr<uint8_t[]> overflow_stage;
    uint8_t* w_stage = nullptr;
    uint8_t* s_stage = nullptr;
    if (stage_buf_ && total_need_bytes <= stage_cap_) {
        w_stage = static_cast<uint8_t*>(stage_buf_);
        s_stage = w_stage + w_need_bytes;
    } else {
        overflow_stage.reset(new uint8_t[total_need_bytes]);
        w_stage = overflow_stage.get();
        s_stage = w_stage + w_need_bytes;
    }

    std::atomic<bool> io_ok{true};
    // Phase 1: Parallel decoupled physical-16K-aligned F_NOCACHE pread using persistent per-worker 256 KiB scratch
    // routed through pread_span_aligned_nocache (zero per-call posix_memalign/free, 16 KiB aligned direct-DMA!).
    pool_->run([&](size_t tid, size_t n_workers) {
        uint8_t* ext_ptr = (worker_scratch_buf_ && tid < size_t(kPersistentPoolThreads))
            ? (static_cast<uint8_t*>(worker_scratch_buf_) + tid * kWorkerScratchBytes)
            : nullptr;
        AlignedPreadScratch scratch(ext_ptr, ext_ptr ? kWorkerScratchBytes : 0u);
        for (size_t ri = tid; ri < w_runs.size(); ri += n_workers) {
            if (!io_ok.load(std::memory_order_relaxed)) return;
            const RowRun r = w_runs[ri];
            const uint64_t a_off = r.p_start << kPage16KShift;
            if (a_off >= file_size_) {
                io_ok.store(false, std::memory_order_relaxed);
                return;
            }
            const size_t a_len = static_cast<size_t>(
                std::min<uint64_t>(uint64_t(r.p_count) << kPage16KShift, file_size_ - a_off));
            size_t head_pad = 0u;
            if (a_len > kWorkerScratchBytes ||
                !pread_span_aligned_nocache(fd_, file_size_, a_off, a_len, scratch, head_pad)) {
                io_ok.store(false, std::memory_order_relaxed);
                return;
            }
            for (uint32_t u = r.u_lo; u < r.u_hi; ++u) {
                const uint64_t file_off = weight_offset_ + uint64_t(uniq_rows[u]) * 256ULL;
                const size_t rel = head_pad + static_cast<size_t>(file_off - a_off);
                if (rel + 256u > head_pad + a_len) {
                    io_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                std::memcpy(w_stage + size_t(u) * 256u, scratch.ptr + rel, 256u);
            }
        }
        for (size_t ri = tid; ri < s_runs.size(); ri += n_workers) {
            if (!io_ok.load(std::memory_order_relaxed)) return;
            const RowRun r = s_runs[ri];
            const uint64_t a_off = r.p_start << kPage16KShift;
            if (a_off >= file_size_) {
                io_ok.store(false, std::memory_order_relaxed);
                return;
            }
            const size_t a_len = static_cast<size_t>(
                std::min<uint64_t>(uint64_t(r.p_count) << kPage16KShift, file_size_ - a_off));
            size_t head_pad = 0u;
            if (a_len > kWorkerScratchBytes ||
                !pread_span_aligned_nocache(fd_, file_size_, a_off, a_len, scratch, head_pad)) {
                io_ok.store(false, std::memory_order_relaxed);
                return;
            }
            for (uint32_t u = r.u_lo; u < r.u_hi; ++u) {
                const uint64_t file_off = scale_offset_ + uint64_t(uniq_rows[u]) * 8ULL;
                const size_t rel = head_pad + static_cast<size_t>(file_off - a_off);
                if (rel + 8u > head_pad + a_len) {
                    io_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                std::memcpy(s_stage + size_t(u) * 8u, scratch.ptr + rel, 8u);
            }
        }
    });

    if (!io_ok.load(std::memory_order_relaxed)) {
        if (err_out) *err_out = "DiskStreamEngramReader: decoupled pread I/O error";
        return false;
    }

    // Phase 2: Persistent 16T exact E4M3 * UE8M0 -> BF16 decode (sc==0 -> 0x00400000u exact!).
    std::vector<uint16_t> uniq_bf16(size_t(n_uniq) * 256u);
    pool_->run([&](size_t tid, size_t n_workers) {
        const size_t chunk = (size_t(n_uniq) + n_workers - 1u) / n_workers;
        const size_t lo = tid * chunk;
        const size_t hi = std::min<size_t>(lo + chunk, n_uniq);
        for (size_t u = lo; u < hi; ++u) {
            const uint32_t row = uniq_rows[u];
            const uint8_t* w_row = w_stage + u * 256u;
            const uint8_t* s_row = pinned_scales_.empty()
                ? (s_stage + u * 8u)
                : (pinned_scales_.data() + size_t(row) * 8u);
            uint16_t* dst = uniq_bf16.data() + u * 256u;
            for (uint32_t g = 0u; g < 8u; ++g) {
                decode_e4m3_group32_to_bf16_neon(w_row + g * 32u, s_row[g], dst + g * 32u);
            }
        }
    });

    for (uint32_t i = 0; i < n_rows; ++i) {
        std::memcpy(
            out_bf16 + size_t(i) * 256u,
            uniq_bf16.data() + size_t(inv_map[i]) * 256u,
            256u * sizeof(uint16_t));
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (elapsed_ms_out) {
        *elapsed_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return true;
}

void encode_p7_chunked_copy_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTLBuffer> src,
    uint64_t src_off,
    id<MTLBuffer> dst,
    uint64_t dst_off,
    uint64_t total_bytes)
{
    uint64_t copied = 0;
    while (copied < total_bytes) {
        const uint64_t chunk = std::min<uint64_t>(kMaxBlitChunkBytes, total_bytes - copied);
        [enc4 copyFromBuffer:src
                sourceOffset:NSUInteger(src_off + copied)
                    toBuffer:dst
           destinationOffset:NSUInteger(dst_off + copied)
                        size:NSUInteger(chunk)];
        copied += chunk;
    }
}

void encode_p7_chunked_blit_copy(
    id<MTLBlitCommandEncoder> blit,
    id<MTLBuffer> src,
    uint64_t src_off,
    id<MTLBuffer> dst,
    uint64_t dst_off,
    uint64_t total_bytes)
{
    uint64_t copied = 0;
    while (copied < total_bytes) {
        const uint64_t chunk = std::min<uint64_t>(kMaxBlitChunkBytes, total_bytes - copied);
        [blit copyFromBuffer:src
                sourceOffset:NSUInteger(src_off + copied)
                    toBuffer:dst
           destinationOffset:NSUInteger(dst_off + copied)
                        size:NSUInteger(chunk)];
        copied += chunk;
    }
}

void P7Tb3EngramMultiSlabBuffers::finish_streaming_from_disk() {
    if (stream_fd >= 0) {
        ::close(stream_fd);
        stream_fd = -1;
    }
    stream_w_off = 0ULL;
    stream_s_off = 0ULL;
    stream_path.clear();
}

bool P7Tb3EngramMultiSlabBuffers::upload_from_host(
    id<MTLDevice> dev,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t n_rows,
    uint32_t req_mode,
    uint32_t pq_bytes,
    uint32_t num_threads,
    std::string* err_out)
{
    reset();
    if (!dev || !w_fp8 || !s8_ue8m0 || n_rows == 0u ||
        req_mode == kTb3EngramCodecNone || req_mode > kTb3EngramCodecM5engPq) {
        if (err_out) *err_out = "TB-3 upload_from_host: invalid args";
        return false;
    }
    const uint32_t eff_mode = (req_mode == kTb3EngramCodecL1LosslessL14Fp6Nz)
        ? kTb3EngramCodecFp6E2m3Nz
        : req_mode;
    const uint32_t eff_thr = std::min<uint32_t>(std::max<uint32_t>(num_threads, 1u), 16u);
    codec_mode = eff_mode;
    pq_code_bytes = pq_bytes;
    num_rows = n_rows;
    num_slabs = tb3_engram_num_slabs_for_codec(eff_mode);
    compute_tb3_engram_slab_bounds(num_rows, num_slabs, row_bounds);
    const auto opts = (MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked);

    if (eff_mode == kTb3EngramCodecM5engPq) {
        const uint32_t sample_rows = std::min<uint32_t>(n_rows, 4096u);
        std::vector<uint8_t> sw(size_t(sample_rows) * kEngramHeadDim);
        std::vector<uint8_t> ss(size_t(sample_rows) * 8u);
        for (uint32_t i = 0u; i < sample_rows; ++i) {
            const uint32_t r = uint32_t((uint64_t(i) * uint64_t(n_rows)) / uint64_t(sample_rows));
            std::memcpy(sw.data() + size_t(i) * kEngramHeadDim, w_fp8 + size_t(r) * kEngramHeadDim, kEngramHeadDim);
            std::memcpy(ss.data() + size_t(i) * 8u, s8_ue8m0 + size_t(r) * 8u, 8u);
        }
        fit_tb3_engram_m5eng_pq_codebooks(sw.data(), ss.data(), sample_rows, pq_code_bytes, 6u, host_cb0, host_cb1);
        pq_cb0 = [dev newBufferWithBytes:host_cb0.data() length:host_cb0.size() * sizeof(uint16_t) options:opts];
        if (!pq_cb0) { reset(); if (err_out) *err_out = "TB-3 PQ cb0 alloc failed"; return false; }
        if (!host_cb1.empty()) {
            pq_cb1 = [dev newBufferWithBytes:host_cb1.data() length:host_cb1.size() * sizeof(uint16_t) options:opts];
            if (!pq_cb1) { reset(); if (err_out) *err_out = "TB-3 PQ cb1 alloc failed"; return false; }
        }
    }

    for (uint32_t s = 0u; s < num_slabs; ++s) {
        const uint32_t r_beg = row_bounds[s];
        const uint32_t sr = row_bounds[s + 1u] - r_beg;
        auto& dst = slabs[s];
        dst.row_start = r_beg;
        dst.row_count = sr;
        if (sr == 0u) {
            dst.data0 = [dev newBufferWithLength:64u options:opts];
            continue;
        }
        const uint8_t* rw = w_fp8 + size_t(r_beg) * kEngramHeadDim;
        const uint8_t* rs = s8_ue8m0 + size_t(r_beg) * 8u;
        if (eff_mode == kTb3EngramCodecFp6E2m3Nz || eff_mode == kTb3EngramCodecFp6Sc127) {
            dst.data0 = [dev newBufferWithLength:std::max<size_t>(size_t(sr) * kTb3Fp6RowBytes, 64u) options:opts];
            if (eff_mode == kTb3EngramCodecFp6E2m3Nz) {
                dst.data1 = [dev newBufferWithLength:std::max<size_t>((size_t(sr) + 3u) / 4u, 64u) options:opts];
            }
            if (!dst.data0 || (eff_mode == kTb3EngramCodecFp6E2m3Nz && !dst.data1)) {
                reset(); if (err_out) *err_out = "TB-3 FP6 slab alloc failed"; return false;
            }
            pack_tb3_engram_fp6_chunk(
                rw, rs, sr, eff_mode == kTb3EngramCodecFp6E2m3Nz,
                (eff_mode == kTb3EngramCodecFp6Sc127) ? 127u : kTb3Fp6ScaleBaseExp,
                static_cast<uint32_t*>(dst.data0.contents),
                dst.data1 ? static_cast<uint8_t*>(dst.data1.contents) : nullptr,
                eff_thr);
        } else if (eff_mode == kTb3EngramCodecQ5G256) {
            dst.data0 = [dev newBufferWithLength:std::max<size_t>(size_t(sr) * kTb3Q5G256CodeU32s * 4u, 64u) options:opts];
            dst.data1 = [dev newBufferWithLength:std::max<size_t>(size_t(sr) * 4u, 64u) options:opts];
            if (!dst.data0 || !dst.data1) { reset(); if (err_out) *err_out = "TB-3 Q5 slab alloc failed"; return false; }
            pack_tb3_engram_q5_g256_chunk(
                rw, rs, sr,
                static_cast<uint32_t*>(dst.data0.contents),
                static_cast<uint16_t*>(dst.data1.contents), eff_thr);
        } else if (eff_mode == kTb3EngramCodecQ4G64) {
            dst.data0 = [dev newBufferWithLength:std::max<size_t>(size_t(sr) * kTb3Q4G64CodeU32s * 4u, 64u) options:opts];
            dst.data1 = [dev newBufferWithLength:std::max<size_t>(size_t(sr) * kTb3Q4G64GroupsPerRow * 4u, 64u) options:opts];
            if (!dst.data0 || !dst.data1) { reset(); if (err_out) *err_out = "TB-3 Q4 slab alloc failed"; return false; }
            pack_tb3_engram_q4_g64_chunk(
                rw, rs, sr,
                static_cast<uint32_t*>(dst.data0.contents),
                static_cast<uint16_t*>(dst.data1.contents), eff_thr);
        } else if (eff_mode == kTb3EngramCodecM5engPq) {
            dst.data0 = [dev newBufferWithLength:std::max<size_t>(size_t(sr) * pq_code_bytes, 64u) options:opts];
            if (!dst.data0) { reset(); if (err_out) *err_out = "TB-3 PQ slab alloc failed"; return false; }
            encode_tb3_engram_m5eng_pq_chunk(
                rw, rs, sr, pq_code_bytes,
                host_cb0.data(), host_cb1.empty() ? nullptr : host_cb1.data(),
                static_cast<uint8_t*>(dst.data0.contents), eff_thr);
        }
    }
    return true;
}

void P7Tb3EngramMultiSlabBuffers::reset() {
    finish_streaming_from_disk();
    for (uint32_t s = 0u; s < kTb3MaxEngramSlabs; ++s) {
        slabs[s] = Slab{};
    }
    pq_cb0 = nil;
    pq_cb1 = nil;
    host_cb0.clear();
    host_cb1.clear();
    row_bounds.clear();
    codec_mode = kTb3EngramCodecNone;
    pq_code_bytes = 16u;
    num_rows = 0u;
    num_slabs = 0u;
}

uint64_t P7Tb3EngramMultiSlabBuffers::total_allocated_bytes() const noexcept {
    uint64_t tot = 0ULL;
    if (pq_cb0) tot += uint64_t(pq_cb0.length);
    if (pq_cb1) tot += uint64_t(pq_cb1.length);
    for (uint32_t s = 0u; s < num_slabs && s < kTb3MaxEngramSlabs; ++s) {
        if (slabs[s].data0) tot += uint64_t(slabs[s].data0.length);
        if (slabs[s].data1) tot += uint64_t(slabs[s].data1.length);
    }
    return tot;
}

std::vector<id<MTLBuffer>> P7Tb3EngramMultiSlabBuffers::slab_buffers(uint32_t s) const {
    std::vector<id<MTLBuffer>> out;
    if (s >= num_slabs || s >= kTb3MaxEngramSlabs) return out;
    if (slabs[s].data0) out.push_back(slabs[s].data0);
    if (slabs[s].data1) out.push_back(slabs[s].data1);
    if (s == 0u) {
        if (pq_cb0) out.push_back(pq_cb0);
        if (pq_cb1) out.push_back(pq_cb1);
    }
    return out;
}

void P7Tb3EngramMultiSlabBuffers::populate_slab_desc(P7Tb3EngramSlabDesc& desc, uint32_t n_total_rows) const {
    desc = P7Tb3EngramSlabDesc{};
    desc.num_slabs = std::min<uint32_t>(num_slabs, kTb3MaxEngramSlabs);
    desc.n_total_rows = n_total_rows;
    desc.num_rows_tbl = num_rows;
    desc.codec_mode = codec_mode;
    desc.scale_base_exp = (codec_mode == kTb3EngramCodecFp6Sc127) ? 127u : kTb3Fp6ScaleBaseExp;
    desc.pq_code_bytes = pq_code_bytes;
    desc.pq_stage0_nsub = (pq_code_bytes == 8u) ? 8u : 16u;
    desc.pq_stage1_nsub = (pq_code_bytes == 24u) ? 8u : 0u;
    desc.slab_cb1 = pq_cb1 ? pq_cb1.gpuAddress : 0ULL;
    for (uint32_t s = 0u; s < desc.num_slabs; ++s) {
        desc.slab_row_start[s] = slabs[s].row_start;
        desc.slab_row_end[s] = slabs[s].row_start + slabs[s].row_count;
        desc.slab_data0[s] = slabs[s].data0 ? slabs[s].data0.gpuAddress : 0ULL;
        if (codec_mode == kTb3EngramCodecM5engPq) {
            desc.slab_data1[s] = pq_cb0 ? pq_cb0.gpuAddress : 0ULL;
        } else {
            desc.slab_data1[s] = slabs[s].data1 ? slabs[s].data1.gpuAddress : 0ULL;
        }
    }
}

bool P7Tb3EngramMultiSlabBuffers::prepare_streaming_from_disk(
    id<MTLDevice> dev,
    const std::string& safetensors_path,
    const std::string& weight_key,
    const std::string& scale_key,
    uint32_t req_mode,
    uint32_t pq_bytes,
    std::string* err_out)
{
    reset();
    if (!dev || req_mode == kTb3EngramCodecNone || req_mode > kTb3EngramCodecM5engPq) {
        if (err_out) *err_out = "TB-3 prepare_streaming_from_disk: invalid device or codec mode";
        return false;
    }
    const uint32_t eff_mode = (req_mode == kTb3EngramCodecL1LosslessL14Fp6Nz)
        ? kTb3EngramCodecFp6E2m3Nz
        : req_mode;
    const int fd = ::open(safetensors_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err_out) *err_out = "TB-3 prepare_streaming_from_disk: open failed for " + safetensors_path;
        return false;
    }
    struct FdGuard {
        int fd = -1;
        explicit FdGuard(int f) noexcept : fd(f) {}
        ~FdGuard() { if (fd >= 0) ::close(fd); }
        FdGuard(const FdGuard&) = delete;
        FdGuard& operator=(const FdGuard&) = delete;
        int release() noexcept { const int out = fd; fd = -1; return out; }
    };
    FdGuard fd_guard(fd);
#ifdef F_NOCACHE
    (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
    (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
    auto fail = [&](const std::string& msg) -> bool {
        reset();
        if (err_out) *err_out = msg;
        return false;
    };
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 8) {
        return fail("TB-3 prepare_streaming_from_disk: fstat failed");
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    uint64_t hdr_len = 0ULL;
    if (!pread_parallel_nocache_aligned(fd, file_size, reinterpret_cast<uint8_t*>(&hdr_len), 8u, 0ULL, 1u) ||
        hdr_len == 0ULL || hdr_len > (128ULL << 20) || (8ULL + hdr_len) > file_size) {
        return fail("TB-3 prepare_streaming_from_disk: invalid safetensors header");
    }
    std::string hdr_bytes(static_cast<size_t>(hdr_len), '\0');
    if (!pread_parallel_nocache_aligned(fd, file_size, reinterpret_cast<uint8_t*>(hdr_bytes.data()), hdr_bytes.size(), 8ULL, 1u)) {
        return fail("TB-3 prepare_streaming_from_disk: failed reading header");
    }
    const uint64_t data_base = 8ULL + hdr_len;
    uint64_t w_off = 0ULL, s_off = 0ULL;
    uint32_t n_rows = 0u;
    @autoreleasepool {
        NSData* data = [NSData dataWithBytesNoCopy:hdr_bytes.data() length:hdr_bytes.size() freeWhenDone:NO];
        NSError* jerr = nil;
        id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jerr];
        if (![parsed isKindOfClass:[NSDictionary class]]) {
            return fail("TB-3 prepare_streaming_from_disk: invalid JSON header");
        }
        NSDictionary* dict = (NSDictionary*)parsed;
        id wm_obj = [dict objectForKey:[NSString stringWithUTF8String:weight_key.c_str()]];
        id sm_obj = [dict objectForKey:[NSString stringWithUTF8String:scale_key.c_str()]];
        if (![wm_obj isKindOfClass:[NSDictionary class]] || ![sm_obj isKindOfClass:[NSDictionary class]]) {
            return fail("TB-3 prepare_streaming_from_disk: missing weight_key or scale_key");
        }
        NSDictionary* wm = (NSDictionary*)wm_obj;
        NSDictionary* sm = (NSDictionary*)sm_obj;
        NSArray* wshape = [wm objectForKey:@"shape"];
        NSArray* sshape = [sm objectForKey:@"shape"];
        NSArray* woffs = [wm objectForKey:@"data_offsets"];
        NSArray* soffs = [sm objectForKey:@"data_offsets"];
        if (![wshape isKindOfClass:[NSArray class]] || ![sshape isKindOfClass:[NSArray class]] ||
            ![woffs isKindOfClass:[NSArray class]] || ![soffs isKindOfClass:[NSArray class]] ||
            wshape.count != 2 || sshape.count != 2 || woffs.count != 2 || soffs.count != 2 ||
            ![wshape[0] isKindOfClass:[NSNumber class]] || ![wshape[1] isKindOfClass:[NSNumber class]] ||
            ![sshape[0] isKindOfClass:[NSNumber class]] || ![sshape[1] isKindOfClass:[NSNumber class]] ||
            ![woffs[0] isKindOfClass:[NSNumber class]] || ![woffs[1] isKindOfClass:[NSNumber class]] ||
            ![soffs[0] isKindOfClass:[NSNumber class]] || ![soffs[1] isKindOfClass:[NSNumber class]]) {
            return fail("TB-3 prepare_streaming_from_disk: malformed shape/offsets");
        }
        const uint64_t w_rows = [wshape[0] unsignedLongLongValue];
        const uint32_t w_cols = [wshape[1] unsignedIntValue];
        const uint64_t s_rows = [sshape[0] unsignedLongLongValue];
        const uint32_t s_cols = [sshape[1] unsignedIntValue];
        if (w_rows == 0ULL || w_rows > UINT32_MAX || w_rows != s_rows ||
            w_cols != kEngramHeadDim || s_cols != (kEngramHeadDim / 32u)) {
            return fail("TB-3 prepare_streaming_from_disk: expected [N, 256] weights and [N, 8] scales");
        }
        const uint64_t w_b0 = [woffs[0] unsignedLongLongValue];
        const uint64_t w_b1 = [woffs[1] unsignedLongLongValue];
        const uint64_t s_b0 = [soffs[0] unsignedLongLongValue];
        const uint64_t s_b1 = [soffs[1] unsignedLongLongValue];
        const uint64_t avail = file_size - data_base;
        if (w_b1 < w_b0 || (w_b1 - w_b0) != w_rows * uint64_t(kEngramHeadDim) ||
            s_b1 < s_b0 || (s_b1 - s_b0) != s_rows * uint64_t(kEngramHeadDim / 32u) ||
            w_b1 > avail || s_b1 > avail) {
            return fail("TB-3 prepare_streaming_from_disk: tensor offsets/sizes out of range");
        }
        n_rows = static_cast<uint32_t>(w_rows);
        w_off = data_base + w_b0;
        s_off = data_base + s_b0;
    }

    codec_mode = eff_mode;
    pq_code_bytes = pq_bytes;
    num_rows = n_rows;
    num_slabs = tb3_engram_num_slabs_for_codec(eff_mode);
    compute_tb3_engram_slab_bounds(num_rows, num_slabs, row_bounds);

    // Pass 1 for M5ENG PQ: fit deterministic BF16 codebooks from strided real shard sample (1 MiB RAM).
    if (eff_mode == kTb3EngramCodecM5engPq) {
        const uint32_t sample_rows = std::min<uint32_t>(n_rows, 4096u);
        std::vector<uint8_t> sw(size_t(sample_rows) * kEngramHeadDim);
        std::vector<uint8_t> ss(size_t(sample_rows) * (kEngramHeadDim / 32u));
        for (uint32_t i = 0u; i < sample_rows; ++i) {
            const uint64_t r = (uint64_t(i) * uint64_t(n_rows)) / uint64_t(sample_rows);
            if (!pread_parallel_nocache_aligned(fd, file_size, sw.data() + size_t(i) * kEngramHeadDim, kEngramHeadDim, w_off + r * kEngramHeadDim, 1u) ||
                !pread_parallel_nocache_aligned(fd, file_size, ss.data() + size_t(i) * 8u, 8u, s_off + r * 8ULL, 1u)) {
                return fail("TB-3 m5eng_pq Pass-1 sample read failed");
            }
        }
        fit_tb3_engram_m5eng_pq_codebooks(sw.data(), ss.data(), sample_rows, pq_code_bytes, 6u, host_cb0, host_cb1);
        pq_cb0 = [dev newBufferWithBytes:host_cb0.data()
                                  length:host_cb0.size() * sizeof(uint16_t)
                                 options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
        if (!pq_cb0) return fail("TB-3 m5eng_pq failed allocating cb0 MTLBuffer");
        if (!host_cb1.empty()) {
            pq_cb1 = [dev newBufferWithBytes:host_cb1.data()
                                      length:host_cb1.size() * sizeof(uint16_t)
                                     options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
            if (!pq_cb1) return fail("TB-3 m5eng_pq failed allocating cb1 MTLBuffer");
        }
    }
    stream_fd = fd_guard.release();
    stream_w_off = w_off;
    stream_s_off = s_off;
    stream_path = safetensors_path;
    return true;
}

bool P7Tb3EngramMultiSlabBuffers::upload_streaming_slab_from_disk(
    id<MTLDevice> dev,
    uint32_t s,
    uint32_t num_threads,
    std::string* err_out)
{
    if (!dev || stream_fd < 0 || s >= num_slabs || s >= kTb3MaxEngramSlabs) {
        if (err_out) *err_out = "TB-3 upload_streaming_slab_from_disk: invalid state or slab index";
        return false;
    }
    struct stat stream_st{};
    if (::fstat(stream_fd, &stream_st) != 0 || stream_st.st_size <= 0) {
        if (err_out) *err_out = "TB-3 upload_streaming_slab_from_disk: fstat failed";
        return false;
    }
    const uint64_t stream_file_size = static_cast<uint64_t>(stream_st.st_size);
    constexpr uint32_t kMaxChunkRows = 262144u; // 64 MiB raw FP8 + 2 MiB scales (exact multiple of 64!)
    const uint32_t eff_thr = std::min<uint32_t>(std::max<uint32_t>(num_threads, 1u), 16u);
    const uint32_t r_beg = row_bounds[s];
    const uint32_t r_end = row_bounds[s + 1u];
    const uint32_t slab_rows = r_end - r_beg;
    auto& dst = slabs[s];
    dst.row_start = r_beg;
    dst.row_count = slab_rows;

    const auto opts = (MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked);
    if (codec_mode == kTb3EngramCodecFp6E2m3Nz || codec_mode == kTb3EngramCodecFp6Sc127) {
        dst.data0 = [dev newBufferWithLength:std::max<size_t>(size_t(slab_rows) * kTb3Fp6RowBytes, 64u) options:opts];
        if (codec_mode == kTb3EngramCodecFp6E2m3Nz) {
            dst.data1 = [dev newBufferWithLength:std::max<size_t>((size_t(slab_rows) + 3u) / 4u, 64u) options:opts];
        }
    } else if (codec_mode == kTb3EngramCodecQ5G256) {
        dst.data0 = [dev newBufferWithLength:std::max<size_t>(size_t(slab_rows) * kTb3Q5G256CodeU32s * 4u, 64u) options:opts];
        dst.data1 = [dev newBufferWithLength:std::max<size_t>(size_t(slab_rows) * 4u, 64u) options:opts];
    } else if (codec_mode == kTb3EngramCodecQ4G64) {
        dst.data0 = [dev newBufferWithLength:std::max<size_t>(size_t(slab_rows) * kTb3Q4G64CodeU32s * 4u, 64u) options:opts];
        dst.data1 = [dev newBufferWithLength:std::max<size_t>(size_t(slab_rows) * kTb3Q4G64GroupsPerRow * 4u, 64u) options:opts];
    } else if (codec_mode == kTb3EngramCodecM5engPq) {
        dst.data0 = [dev newBufferWithLength:std::max<size_t>(size_t(slab_rows) * pq_code_bytes, 64u) options:opts];
    }
    if (!dst.data0 || (codec_mode != kTb3EngramCodecFp6Sc127 && codec_mode != kTb3EngramCodecM5engPq && !dst.data1)) {
        if (err_out) *err_out = "TB-3 failed allocating slab Metal buffers for slab " + std::to_string(s);
        reset();
        return false;
    }

    std::vector<uint8_t> raw_w;
    std::vector<uint8_t> raw_s;
    for (uint32_t off = 0u; off < slab_rows; off += kMaxChunkRows) {
        const uint32_t c_rows = std::min<uint32_t>(kMaxChunkRows, slab_rows - off);
        const uint64_t abs_r = uint64_t(r_beg) + off;
        raw_w.resize(size_t(c_rows) * kEngramHeadDim);
        raw_s.resize(size_t(c_rows) * 8u);
        if (!pread_parallel_nocache_aligned(stream_fd, stream_file_size, raw_w.data(), raw_w.size(), stream_w_off + abs_r * kEngramHeadDim, eff_thr) ||
            !pread_parallel_nocache_aligned(stream_fd, stream_file_size, raw_s.data(), raw_s.size(), stream_s_off + abs_r * 8ULL, eff_thr)) {
            if (err_out) *err_out = "TB-3 Engram slab read failed at row " + std::to_string(abs_r);
            reset();
            return false;
        }
        // UP3-P9 (AST-21): Enforce proven [116..123] UE8M0 scale invariant on streaming TB-3 slabs.
        for (size_t si = 0u; si < raw_s.size(); ++si) {
            const uint8_t es = raw_s[si];
            if (es < 116u || es > 123u) {
                reset();
                if (err_out) {
                    *err_out = "TB-3 upload_streaming_slab_from_disk: Engram UE8M0 scale " +
                               std::to_string(es) + " outside proven [116..123] range on slab " +
                               std::to_string(s);
                }
                return false;
            }
        }
        if (codec_mode == kTb3EngramCodecFp6E2m3Nz) {
            uint32_t* d0 = static_cast<uint32_t*>(dst.data0.contents) + size_t(off) * kTb3Fp6RowU32s;
            uint8_t* d1 = static_cast<uint8_t*>(dst.data1.contents) + size_t(off >> 2u);
            pack_tb3_engram_fp6_chunk(raw_w.data(), raw_s.data(), c_rows, true, kTb3Fp6ScaleBaseExp, d0, d1, eff_thr);
        } else if (codec_mode == kTb3EngramCodecFp6Sc127) {
            uint32_t* d0 = static_cast<uint32_t*>(dst.data0.contents) + size_t(off) * kTb3Fp6RowU32s;
            pack_tb3_engram_fp6_chunk(raw_w.data(), raw_s.data(), c_rows, false, 127u, d0, nullptr, eff_thr);
        } else if (codec_mode == kTb3EngramCodecQ5G256) {
            uint32_t* d0 = static_cast<uint32_t*>(dst.data0.contents) + size_t(off) * kTb3Q5G256CodeU32s;
            uint16_t* d1 = static_cast<uint16_t*>(dst.data1.contents) + size_t(off) * 2u;
            pack_tb3_engram_q5_g256_chunk(raw_w.data(), raw_s.data(), c_rows, d0, d1, eff_thr);
        } else if (codec_mode == kTb3EngramCodecQ4G64) {
            uint32_t* d0 = static_cast<uint32_t*>(dst.data0.contents) + size_t(off) * kTb3Q4G64CodeU32s;
            uint16_t* d1 = static_cast<uint16_t*>(dst.data1.contents) + size_t(off) * (kTb3Q4G64GroupsPerRow * 2u);
            pack_tb3_engram_q4_g64_chunk(raw_w.data(), raw_s.data(), c_rows, d0, d1, eff_thr);
        } else if (codec_mode == kTb3EngramCodecM5engPq) {
            uint8_t* d0 = static_cast<uint8_t*>(dst.data0.contents) + size_t(off) * pq_code_bytes;
            encode_tb3_engram_m5eng_pq_chunk(
                raw_w.data(), raw_s.data(), c_rows, pq_code_bytes,
                host_cb0.data(), host_cb1.empty() ? nullptr : host_cb1.data(), d0, eff_thr);
        }
    }
    return true;
}

void encode_p7_tb3_engram_gather_multislab_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> arg_table,
    const P7MetalPipelines& p,
    uint32_t codec_mode,
    uint64_t row_ids_gpu_addr,
    uint64_t out_bf16_gpu_addr,
    uint64_t desc_gpu_addr,
    uint32_t n_total_rows)
{
    if (n_total_rows == 0u) return;
    id<MTLComputePipelineState> pso = nil;
    switch (codec_mode) {
        case kTb3EngramCodecFp6E2m3Nz:
        case kTb3EngramCodecL1LosslessL14Fp6Nz:
            pso = p.tb3_engram_gather_fp6_e2m3_nz_slabs; break;
        case kTb3EngramCodecFp6Sc127:
            pso = p.tb3_engram_gather_fp6_sc127_slabs; break;
        case kTb3EngramCodecQ5G256:
            pso = p.tb3_engram_gather_q5_g256_slabs; break;
        case kTb3EngramCodecQ4G64:
            pso = p.tb3_engram_gather_q4_g64_slabs; break;
        case kTb3EngramCodecM5engPq:
            pso = p.tb3_engram_gather_m5eng_pq_slabs; break;
        default:
            return;
    }
    [arg_table setAddress:row_ids_gpu_addr atIndex:0];
    [arg_table setAddress:out_bf16_gpu_addr atIndex:1];
    [arg_table setAddress:desc_gpu_addr atIndex:2];
    [enc4 setArgumentTable:arg_table];
    [enc4 setComputePipelineState:pso];
    const uint32_t total_threads = std::max<uint32_t>(1u, n_total_rows * 8u);
    const uint32_t tpg = (n_total_rows <= 8u) ? 64u : 256u;
    const uint32_t n_tg = (total_threads + tpg - 1u) / tpg;
    [enc4 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
}

bool run_p7_tb3_engram_multislab_gpu_verify(
    const std::string& shader_path,
    const std::string& abi_header_path,
    uint32_t codec_mode,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    const uint32_t* row_ids,
    uint32_t n_query,
    uint32_t pq_code_bytes,
    std::vector<uint16_t>& out_gpu_bf16,
    std::vector<uint16_t>& out_cpu_bf16,
    double* out_gpu_ms,
    std::string* err_out)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (err_out) *err_out = "No Metal device available";
            return false;
        }
        P7MetalPipelines pipes;
        if (!pipes.init(dev, shader_path, abi_header_path, err_out)) return false;

        P7Tb3EngramMultiSlabBuffers table;
        if (!table.upload_from_host(dev, w_fp8, s8_ue8m0, num_rows, codec_mode, pq_code_bytes, 4u, err_out)) {
            return false;
        }
        P7Tb3EngramSlabDesc desc{};
        table.populate_slab_desc(desc, n_query);

        out_cpu_bf16.assign(size_t(n_query) * 256u, 0u);
        out_gpu_bf16.assign(size_t(n_query) * 256u, 0u);
        if (table.codec_mode == kTb3EngramCodecFp6E2m3Nz) {
            const auto pk = pack_tb3_engram_fp6_e2m3_nz(w_fp8, s8_ue8m0, num_rows);
            for (uint32_t q = 0u; q < n_query; ++q) {
                unpack_tb3_engram_fp6_e2m3_nz_row(pk, row_ids[q], out_cpu_bf16.data() + size_t(q) * 256u);
            }
        } else if (table.codec_mode == kTb3EngramCodecFp6Sc127) {
            const auto pk = pack_tb3_engram_fp6_sc127(w_fp8, s8_ue8m0, num_rows);
            for (uint32_t q = 0u; q < n_query; ++q) {
                unpack_tb3_engram_fp6_sc127_row(pk, row_ids[q], out_cpu_bf16.data() + size_t(q) * 256u);
            }
        } else if (table.codec_mode == kTb3EngramCodecQ5G256) {
            const auto pk = pack_tb3_engram_q5_g256(w_fp8, s8_ue8m0, num_rows);
            for (uint32_t q = 0u; q < n_query; ++q) {
                unpack_tb3_engram_q5_g256_row(pk, row_ids[q], out_cpu_bf16.data() + size_t(q) * 256u);
            }
        } else if (table.codec_mode == kTb3EngramCodecQ4G64) {
            const auto pk = pack_tb3_engram_q4_g64(w_fp8, s8_ue8m0, num_rows);
            for (uint32_t q = 0u; q < n_query; ++q) {
                unpack_tb3_engram_q4_g64_row(pk, row_ids[q], out_cpu_bf16.data() + size_t(q) * 256u);
            }
        } else if (table.codec_mode == kTb3EngramCodecM5engPq) {
            Tb3M5engPqEngramPacked pk{};
            pk.num_rows = num_rows;
            pk.code_bytes = pq_code_bytes;
            pk.stage0_nsub = (pq_code_bytes == 8u) ? 8u : 16u;
            pk.stage1_nsub = (pq_code_bytes == 24u) ? 8u : 0u;
            pk.cb0_bf16 = table.host_cb0;
            pk.cb1_bf16 = table.host_cb1;
            const uint8_t* cptr = static_cast<const uint8_t*>(table.slabs[0].data0.contents);
            pk.codes.assign(cptr, cptr + size_t(num_rows) * pq_code_bytes);
            for (uint32_t q = 0u; q < n_query; ++q) {
                unpack_tb3_engram_m5eng_pq_row(pk, row_ids[q], out_cpu_bf16.data() + size_t(q) * 256u);
            }
        }

        NSError* err = nil;
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:[MTL4CommandQueueDescriptor new] error:&err];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = kV41MaxBufferBindCount;
        id<MTL4ArgumentTable> arg_table = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!q4 || !cb4 || !alloc4 || !arg_table) {
            if (err_out) *err_out = "Failed initializing Metal 4.1 queue/CB for TB-3 multislab verify";
            return false;
        }
        id<MTLBuffer> b_ids = make_shared_buf(dev, row_ids, size_t(n_query) * sizeof(uint32_t));
        id<MTLBuffer> b_out = make_shared_buf(dev, nullptr, size_t(n_query) * 256u * sizeof(uint16_t));
        id<MTLBuffer> b_desc = make_shared_buf(dev, &desc, sizeof(desc));
        if (!b_ids || !b_out || !b_desc) {
            if (err_out) *err_out = "Failed to allocate Metal buffers for TB-3 multislab verify";
            return false;
        }

        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) {
            if (err_out) *err_out = "Failed to create MTLResidencySet for TB-3 multislab verify";
            return false;
        }
        [rset addAllocation:b_ids];
        [rset addAllocation:b_out];
        [rset addAllocation:b_desc];
        for (uint32_t s = 0u; s < table.num_slabs; ++s) {
            for (id<MTLBuffer> b : table.slab_buffers(s)) [rset addAllocation:b];
        }
        [rset commit];
        [q4 addResidencySet:rset];

        [alloc4 reset];
        [cb4 beginCommandBufferWithAllocator:alloc4];
        id<MTL4ComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
        encode_p7_tb3_engram_gather_multislab_mtl4(
            enc4, arg_table, pipes, table.codec_mode,
            b_ids.gpuAddress, b_out.gpuAddress, b_desc.gpuAddress, n_query);
        [enc4 endEncoding];
        [cb4 endCommandBuffer];

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block double gpu_ms = 0.0;
        MTL4CommitOptions* co = [MTL4CommitOptions new];
        [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            gpu_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
            dispatch_semaphore_signal(sem);
        }];
        id<MTL4CommandBuffer> cbs[1] = {cb4};
        [q4 commit:cbs count:1 options:co];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

        std::memcpy(out_gpu_bf16.data(), b_out.contents, size_t(n_query) * 256u * sizeof(uint16_t));
        if (out_gpu_ms) *out_gpu_ms = gpu_ms;
        [q4 removeResidencySet:rset];
        return true;
    }
}

bool run_p7_tb3_engram_gather_gpu(
    const std::string& shader_path,
    const std::string& abi_header_path,
    uint32_t codec_mode,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    const uint32_t* row_ids,
    uint32_t n_query,
    uint32_t pq_code_bytes,
    std::vector<uint16_t>& out_gpu_bf16,
    std::vector<uint16_t>& out_cpu_bf16,
    double* out_gpu_ms,
    std::string* err_out)
{
    @autoreleasepool {
        if (codec_mode == kTb3EngramCodecNone || codec_mode > kTb3EngramCodecM5engPq) {
            if (err_out) *err_out = "Unsupported TB-3 Engram codec_mode";
            return false;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (err_out) *err_out = "No Metal device available";
            return false;
        }
        P7MetalPipelines pipes;
        if (!pipes.init(dev, shader_path, abi_header_path, err_out)) {
            return false;
        }

        NSError* err = nil;
        MTL4CommandQueueDescriptor* qd = [MTL4CommandQueueDescriptor new];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&err];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = kV41MaxBufferBindCount;
        id<MTL4ArgumentTable> arg_table = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!q4 || !cb4 || !alloc4 || !arg_table) {
            if (err_out) *err_out = "Failed to initialize Metal 4.1 queue/CB/arg_table";
            return false;
        }

        out_cpu_bf16.assign(size_t(n_query) * 256u, 0u);
        out_gpu_bf16.assign(size_t(n_query) * 256u, 0u);

        id<MTLBuffer> b_ids = make_shared_buf(dev, row_ids, size_t(n_query) * sizeof(uint32_t));
        id<MTLBuffer> b_out = make_shared_buf(dev, nullptr, size_t(n_query) * 256u * sizeof(uint16_t));
        P7Tb3EngramGatherParams params{};
        params.n_total_rows = n_query;
        params.num_rows_tbl = num_rows;
        params.codec_mode = codec_mode;
        params.scale_base_exp = (codec_mode == kTb3EngramCodecFp6Sc127) ? 127u : kTb3Fp6ScaleBaseExp;
        params.pq_code_bytes = pq_code_bytes;
        params.pq_stage0_nsub = (pq_code_bytes == 8u) ? 8u : 16u;
        params.pq_stage1_nsub = (pq_code_bytes == 24u) ? 8u : 0u;
        id<MTLBuffer> b_params = make_shared_buf(dev, &params, sizeof(params));

        id<MTLBuffer> b_data0 = nil;
        id<MTLBuffer> b_data1 = nil;
        id<MTLBuffer> b_data2 = nil;
        id<MTLComputePipelineState> pso = nil;
        uint32_t n_args = 0u;

        if (codec_mode == kTb3EngramCodecFp6E2m3Nz || codec_mode == kTb3EngramCodecL1LosslessL14Fp6Nz) {
            const auto pk = pack_tb3_engram_fp6_e2m3_nz(w_fp8, s8_ue8m0, num_rows);
            for (uint32_t q = 0u; q < n_query; ++q) {
                unpack_tb3_engram_fp6_e2m3_nz_row(pk, row_ids[q], out_cpu_bf16.data() + size_t(q) * 256u);
            }
            b_data0 = make_shared_buf(dev, pk.fp6_pk.data(), pk.fp6_pk.size() * sizeof(uint32_t));
            b_data1 = make_shared_buf(dev, pk.row_sc2.data(), pk.row_sc2.size());
            pso = pipes.tb3_engram_gather_fp6_e2m3_nz;
            n_args = 5u;
        } else if (codec_mode == kTb3EngramCodecFp6Sc127) {
            const auto pk = pack_tb3_engram_fp6_sc127(w_fp8, s8_ue8m0, num_rows);
            for (uint32_t q = 0u; q < n_query; ++q) {
                unpack_tb3_engram_fp6_sc127_row(pk, row_ids[q], out_cpu_bf16.data() + size_t(q) * 256u);
            }
            b_data0 = make_shared_buf(dev, pk.fp6_pk.data(), pk.fp6_pk.size() * sizeof(uint32_t));
            pso = pipes.tb3_engram_gather_fp6_sc127;
            n_args = 4u;
        } else if (codec_mode == kTb3EngramCodecQ5G256) {
            const auto pk = pack_tb3_engram_q5_g256(w_fp8, s8_ue8m0, num_rows);
            for (uint32_t q = 0u; q < n_query; ++q) {
                unpack_tb3_engram_q5_g256_row(pk, row_ids[q], out_cpu_bf16.data() + size_t(q) * 256u);
            }
            b_data0 = make_shared_buf(dev, pk.q5_pk.data(), pk.q5_pk.size() * sizeof(uint32_t));
            b_data1 = make_shared_buf(dev, pk.sb_bf16.data(), pk.sb_bf16.size() * sizeof(uint16_t));
            pso = pipes.tb3_engram_gather_q5_g256;
            n_args = 5u;
        } else if (codec_mode == kTb3EngramCodecQ4G64) {
            const auto pk = pack_tb3_engram_q4_g64(w_fp8, s8_ue8m0, num_rows);
            for (uint32_t q = 0u; q < n_query; ++q) {
                unpack_tb3_engram_q4_g64_row(pk, row_ids[q], out_cpu_bf16.data() + size_t(q) * 256u);
            }
            b_data0 = make_shared_buf(dev, pk.q4_pk.data(), pk.q4_pk.size() * sizeof(uint32_t));
            b_data1 = make_shared_buf(dev, pk.sb_bf16.data(), pk.sb_bf16.size() * sizeof(uint16_t));
            pso = pipes.tb3_engram_gather_q4_g64;
            n_args = 5u;
        } else if (codec_mode == kTb3EngramCodecM5engPq) {
            const auto pk = pack_tb3_engram_m5eng_pq(w_fp8, s8_ue8m0, num_rows, pq_code_bytes, 4u);
            for (uint32_t q = 0u; q < n_query; ++q) {
                unpack_tb3_engram_m5eng_pq_row(pk, row_ids[q], out_cpu_bf16.data() + size_t(q) * 256u);
            }
            b_data0 = make_shared_buf(dev, pk.codes.data(), pk.codes.size());
            b_data1 = make_shared_buf(dev, pk.cb0_bf16.data(), pk.cb0_bf16.size() * sizeof(uint16_t));
            b_data2 = pk.cb1_bf16.empty()
                ? b_data1
                : make_shared_buf(dev, pk.cb1_bf16.data(), pk.cb1_bf16.size() * sizeof(uint16_t));
            pso = pipes.tb3_engram_gather_m5eng_pq;
            n_args = 6u;
        }

        if (!b_ids || !b_out || !b_params || !b_data0 || !pso ||
            (n_args >= 5u && !b_data1) || (n_args >= 6u && !b_data2)) {
            if (err_out) *err_out = "Failed to allocate Metal buffers for TB-3 Engram GPU verify";
            return false;
        }

        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 8;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) {
            if (err_out) *err_out = "Failed to create MTLResidencySet";
            return false;
        }
        [rset addAllocation:b_ids];
        [rset addAllocation:b_out];
        [rset addAllocation:b_params];
        [rset addAllocation:b_data0];
        if (b_data1) [rset addAllocation:b_data1];
        if (b_data2 && b_data2 != b_data1) [rset addAllocation:b_data2];
        [rset commit];
        [q4 addResidencySet:rset];

        [alloc4 reset];
        [cb4 beginCommandBufferWithAllocator:alloc4];
        id<MTL4ComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
        [enc4 setComputePipelineState:pso];
        [arg_table setAddress:b_ids.gpuAddress atIndex:0];
        [arg_table setAddress:b_data0.gpuAddress atIndex:1];
        if (n_args == 4u) {
            [arg_table setAddress:b_out.gpuAddress atIndex:2];
            [arg_table setAddress:b_params.gpuAddress atIndex:3];
        } else if (n_args == 5u) {
            [arg_table setAddress:b_data1.gpuAddress atIndex:2];
            [arg_table setAddress:b_out.gpuAddress atIndex:3];
            [arg_table setAddress:b_params.gpuAddress atIndex:4];
        } else {
            [arg_table setAddress:b_data1.gpuAddress atIndex:2];
            [arg_table setAddress:b_data2.gpuAddress atIndex:3];
            [arg_table setAddress:b_out.gpuAddress atIndex:4];
            [arg_table setAddress:b_params.gpuAddress atIndex:5];
        }
        [enc4 setArgumentTable:arg_table];
        const uint32_t total_threads = std::max<uint32_t>(1u, n_query * 8u);
        const uint32_t tpg = 64u;
        const uint32_t n_tg = (total_threads + tpg - 1u) / tpg;
        [enc4 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        [enc4 endEncoding];
        [cb4 endCommandBuffer];

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block double gpu_ms = 0.0;
        MTL4CommitOptions* co = [MTL4CommitOptions new];
        [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            gpu_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
            dispatch_semaphore_signal(sem);
        }];
        id<MTL4CommandBuffer> cbs[1] = {cb4};
        [q4 commit:cbs count:1 options:co];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

        std::memcpy(out_gpu_bf16.data(), b_out.contents, size_t(n_query) * 256u * sizeof(uint16_t));
        if (out_gpu_ms) *out_gpu_ms = gpu_ms;
        [q4 removeResidencySet:rset];
        return true;
    }
}

} // namespace omlx::v41::codecs

// ============================================================================
// C ABI IMPLEMENTATION
// ============================================================================
using namespace omlx::v41::codecs;

struct V41P7Context {
    P7MetalPipelines pipelines;
    id<MTLLibrary> oracle_lib = nil;
    id<MTLComputePipelineState> oracle_raw_32 = nil;
    id<MTLComputePipelineState> oracle_raw_64 = nil;
    id<MTLComputePipelineState> oracle_raw_128 = nil;
    std::string last_error;

    bool ensure_oracle() {
        if (oracle_lib) return true;
        @autoreleasepool {
            NSError* err = nil;
            MTL4CompilerDescriptor* cdesc = [MTL4CompilerDescriptor new];
            id<MTL4Compiler> compiler = [pipelines.device newCompilerWithDescriptor:cdesc error:&err];
            if (!compiler) {
                last_error = err ? std::string([[err localizedDescription] UTF8String]) : "Oracle MTL4Compiler failed";
                return false;
            }
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion4_1;
            opts.mathMode = MTLMathModeSafe;
            MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
            ldesc.source = [NSString stringWithUTF8String:kRawBf16NaxOracleMetal];
            ldesc.options = opts;
            oracle_lib = [compiler newLibraryWithDescriptor:ldesc error:&err];
            if (!oracle_lib) {
                last_error = err ? std::string([[err localizedDescription] UTF8String]) : "Oracle MTL4 compile failed";
                return false;
            }
            auto mk = [&](const char* nm) -> id<MTLComputePipelineState> {
                MTL4LibraryFunctionDescriptor* fd = [MTL4LibraryFunctionDescriptor new];
                fd.library = oracle_lib;
                fd.name = [NSString stringWithUTF8String:nm];
                MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
                pd.computeFunctionDescriptor = fd;
                pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                NSError* pe = nil;
                return [compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&pe];
            };
            oracle_raw_32  = mk("oracle_raw_nax_32x64");
            oracle_raw_64  = mk("oracle_raw_nax_64x64");
            oracle_raw_128 = mk("oracle_raw_nax_128x64");
            return oracle_raw_32 && oracle_raw_64 && oracle_raw_128;
        }
    }
};

struct V41P7SplitZip12Handle {
    P7SplitZip12DeviceBuffers bufs;
};

struct V41P7EngramHandle {
    P7EcfEngramDeviceBuffers bufs;
};

extern "C" {

V41P7Context* v41_p7_ctx_create(const char* shader_path, const char* abi_header_path) {
    @autoreleasepool {
        auto* ctx = new V41P7Context();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!ctx->pipelines.init(dev, shader_path ? shader_path : "", abi_header_path ? abi_header_path : "", &ctx->last_error)) {
            // Keep ctx alive long enough for caller to inspect error if desired? Return nullptr on failure and log.
            std::fprintf(stderr, "[v41_p7_ctx_create] error: %s\n", ctx->last_error.c_str());
            delete ctx;
            return nullptr;
        }
        return ctx;
    }
}

void v41_p7_ctx_destroy(V41P7Context* ctx) {
    @autoreleasepool {
        delete ctx;
    }
}

const char* v41_p7_ctx_last_error(const V41P7Context* ctx) {
    return ctx ? ctx->last_error.c_str() : "null context";
}

V41P7SplitZip12Handle* v41_p7_head_create(
    V41P7Context* ctx,
    const uint16_t* w_bf16,
    uint32_t n_rows,
    uint32_t k_cols,
    uint8_t exp_base,
    int build_tile_index)
{
    if (!ctx || !w_bf16) return nullptr;
    @autoreleasepool {
        try {
            SplitZip12Packed packed = pack_splitzip12_bf16(
                w_bf16, n_rows, k_cols, exp_base, build_tile_index != 0);
            auto* h = new V41P7SplitZip12Handle();
            if (!h->bufs.upload(ctx->pipelines.device, packed)) {
                ctx->last_error = "Failed to allocate Metal buffers for SplitZip-12b";
                delete h;
                return nullptr;
            }
            return h;
        } catch (const std::exception& e) {
            ctx->last_error = e.what();
            return nullptr;
        }
    }
}

void v41_p7_head_destroy(V41P7SplitZip12Handle* h) {
    @autoreleasepool {
        delete h;
    }
}

uint64_t v41_p7_head_footprint_bytes(const V41P7SplitZip12Handle* h) {
    return h ? h->bufs.footprint_bytes : 0ULL;
}

uint32_t v41_p7_head_tile_esc_off_count(const V41P7SplitZip12Handle* h) {
    return h ? h->bufs.tile_esc_off_count : 0u;
}

int v41_p7_head_forward(
    V41P7Context* ctx,
    const V41P7SplitZip12Handle* head,
    const uint16_t* x_bf16,
    uint32_t B,
    float* y_fp32_out,
    double* out_gpu_ms)
{
    if (!ctx || !head || !x_bf16 || !y_fp32_out || B == 0u) return -1;
    @autoreleasepool {
        const uint32_t N = head->bufs.n_rows;
        const uint32_t K = head->bufs.k_cols;
        uint32_t B_pad = B;
        if (B > 16u) {
            if (!head->bufs.has_tile_index) {
                ctx->last_error = "SplitZip-12b NAX requires tile index (build_tile_index=1)";
                return -2;
            }
            B_pad = select_sz12_dram_b_pad(B);
        }
        id<MTLBuffer> buf_x = [ctx->pipelines.device newBufferWithLength:size_t(B_pad) * K * sizeof(uint16_t)
                                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y = [ctx->pipelines.device newBufferWithLength:size_t(B_pad) * N * sizeof(float)
                                                                 options:MTLResourceStorageModeShared];
        if (!buf_x || !buf_y) return -3;
        std::memcpy(buf_x.contents, x_bf16, size_t(B) * K * sizeof(uint16_t));
        if (B_pad > B) {
            std::memset(static_cast<uint16_t*>(buf_x.contents) + size_t(B) * K, 0,
                        size_t(B_pad - B) * K * sizeof(uint16_t));
        }

        id<MTLCommandBuffer> cb = [ctx->pipelines.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!encode_p7_lm_head(enc, ctx->pipelines, head->bufs, buf_x, buf_y, B, B_pad)) {
            [enc endEncoding];
            ctx->last_error = "encode_p7_lm_head fail-closed for B=" + std::to_string(B) + " B_pad=" + std::to_string(B_pad);
            return -5;
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            ctx->last_error = "Metal command buffer failed in v41_p7_head_forward";
            return -4;
        }
        std::memcpy(y_fp32_out, buf_y.contents, size_t(B) * N * sizeof(float));
        if (out_gpu_ms) {
            *out_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        }
        return 0;
    }
}

int v41_p7_verify_mtl4_head_dispatch(
    V41P7Context* ctx,
    const V41P7SplitZip12Handle* head,
    const uint16_t* x_bf16,
    uint32_t B,
    float* y_fp32_out)
{
    if (!ctx || !head || !x_bf16 || !y_fp32_out || B == 0u) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = ctx->pipelines.device;
        const uint32_t N = head->bufs.n_rows;
        const uint32_t K = head->bufs.k_cols;
        uint32_t B_pad = B;
        if (B > 16u) {
            if (!head->bufs.has_tile_index) return -2;
            B_pad = select_sz12_dram_b_pad(B);
        }

        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 16;
        NSError* err = nil;
        id<MTL4ArgumentTable> arg_table = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!q4 || !alloc4 || !cb4 || !arg_table) {
            ctx->last_error = "Failed to create Metal 4.1 queue/allocator/CB/argTable";
            return -3;
        }

        id<MTLBuffer> buf_x = [dev newBufferWithLength:size_t(B_pad) * K * sizeof(uint16_t)
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y = [dev newBufferWithLength:size_t(B_pad) * N * sizeof(float)
                                               options:MTLResourceStorageModeShared];
        const uint32_t p7_flags = (B < B_pad) ? kP7FlagGuardM : 0u;
        P7HeadParamsHost params{B, B_pad, N, K, head->bufs.exp_base, 0u, p7_flags, 0u};
        id<MTLBuffer> buf_p = make_shared_buf(dev, &params, sizeof(params));
        if (!buf_x || !buf_y || !buf_p) return -4;

        std::memcpy(buf_x.contents, x_bf16, size_t(B) * K * sizeof(uint16_t));
        if (B_pad > B) {
            std::memset(static_cast<uint16_t*>(buf_x.contents) + size_t(B) * K, 0,
                        size_t(B_pad - B) * K * sizeof(uint16_t));
        }

        // Attach residency set to MTL4CommandQueue (mandatory for MTL4 GPU-address bindings!)
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -5;
        [rset addAllocation:buf_x];
        [rset addAllocation:buf_y];
        [rset addAllocation:buf_p];
        [rset addAllocation:head->bufs.sm_u8];
        [rset addAllocation:head->bufs.exp4_pk];
        [rset addAllocation:head->bufs.row_esc_off];
        [rset addAllocation:head->bufs.esc_pos];
        [rset addAllocation:head->bufs.esc_bf];
        if (head->bufs.tile_esc_off) [rset addAllocation:head->bufs.tile_esc_off];
        if (head->bufs.tile_esc_val) [rset addAllocation:head->bufs.tile_esc_val];
        [rset commit];
        [q4 addResidencySet:rset];
        [rset requestResidency];

        ModelGlobalWeightPtrs glob{};
        head->bufs.populate_head_ptrs(glob);

        [cb4 beginCommandBufferWithAllocator:alloc4];
        id<MTL4ComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
        if (!encode_p7_lm_head_mtl4(
                enc4, arg_table, ctx->pipelines, glob,
                buf_x.gpuAddress, buf_y.gpuAddress, buf_p.gpuAddress,
                B, B_pad, N)) {
            [enc4 endEncoding];
            [cb4 endCommandBuffer];
            [q4 removeResidencySet:rset];
            ctx->last_error = "encode_p7_lm_head_mtl4 fail-closed for B=" + std::to_string(B) + " B_pad=" + std::to_string(B_pad);
            return -7;
        }
        [enc4 endEncoding];
        [cb4 endCommandBuffer];

        id<MTLSharedEvent> ev = [dev newSharedEvent];
        id<MTL4CommandBuffer> cbs[1] = {cb4};
        [q4 commit:cbs count:1];
        [q4 signalEvent:ev value:1ULL];
        if (![ev waitUntilSignaledValue:1ULL timeoutMS:30000ULL]) {
            ctx->last_error = "MTL4 shared event timed out in v41_p7_verify_mtl4_head_dispatch";
            [q4 removeResidencySet:rset];
            return -6;
        }
        [q4 removeResidencySet:rset];
        std::memcpy(y_fp32_out, buf_y.contents, size_t(B) * N * sizeof(float));
        return 0;
    }
}

int v41_p7_head_ab_verify_nax(
    V41P7Context* ctx,
    const uint16_t* w_bf16,
    const uint16_t* x_bf16,
    uint32_t B,
    uint32_t N,
    uint32_t K,
    uint8_t exp_base,
    int bench_iters,
    double* out_raw_ms,
    double* out_sz12_ms,
    double* out_max_abs_err,
    double* out_exact_pct)
{
    if (!ctx || !w_bf16 || !x_bf16 || B == 0u || (N % 64u) != 0u || (K % 64u) != 0u) return -1;
    @autoreleasepool {
        if (!ctx->ensure_oracle()) return -2;

        SplitZip12Packed packed = pack_splitzip12_bf16(w_bf16, N, K, exp_base, true);
        P7SplitZip12DeviceBuffers sz_bufs;
        if (!sz_bufs.upload(ctx->pipelines.device, packed)) return -3;

        const uint32_t bm = (B > 64u) ? 128u : ((B > 32u) ? 64u : 32u);
        const uint32_t B_pad = ((B + bm - 1u) / bm) * bm;
        const uint32_t raw_nsg = (bm == 128u) ? 8u : 4u;
        const uint32_t sz_nsg  = (bm >= 64u) ? 8u : 4u;

        id<MTLBuffer> buf_x = [ctx->pipelines.device newBufferWithLength:size_t(B_pad) * K * sizeof(uint16_t)
                                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_w = [ctx->pipelines.device newBufferWithLength:size_t(N) * K * sizeof(uint16_t)
                                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y_ref = [ctx->pipelines.device newBufferWithLength:size_t(B_pad) * N * sizeof(float)
                                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y_sz  = [ctx->pipelines.device newBufferWithLength:size_t(B_pad) * N * sizeof(float)
                                                                     options:MTLResourceStorageModeShared];
        if (!buf_x || !buf_w || !buf_y_ref || !buf_y_sz) return -4;

        std::memcpy(buf_x.contents, x_bf16, size_t(B) * K * sizeof(uint16_t));
        if (B_pad > B) {
            std::memset(static_cast<uint16_t*>(buf_x.contents) + size_t(B) * K, 0,
                        size_t(B_pad - B) * K * sizeof(uint16_t));
        }
        std::memcpy(buf_w.contents, w_bf16, size_t(N) * K * sizeof(uint16_t));

        id<MTLComputePipelineState> p_raw = (bm == 32u) ? ctx->oracle_raw_32
                                          : ((bm == 64u) ? ctx->oracle_raw_64 : ctx->oracle_raw_128);
        id<MTLComputePipelineState> p_sz  = (bm == 32u) ? ctx->pipelines.head_nax_32x64
                                          : ((bm == 64u) ? ctx->pipelines.head_nax_64x64 : ctx->pipelines.head_nax_128x64);

        struct { uint32_t B_pad, N, K, pad; } op = {B_pad, N, K, 0u};
        const uint32_t p7_flags = (B < B_pad) ? kP7FlagGuardM : 0u;
        P7HeadParamsHost sp{B, B_pad, N, K, exp_base, 0u, p7_flags, 0u};

        const int iters = std::max(1, bench_iters);
        const int chain = (iters > 1) ? 4 : 1;

        auto run_raw = [&]() -> double {
            id<MTLCommandBuffer> cb = [ctx->pipelines.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int c = 0; c < chain; ++c) {
                [enc setComputePipelineState:p_raw];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:buf_w offset:0 atIndex:1];
                [enc setBuffer:buf_y_ref offset:0 atIndex:2];
                [enc setBytes:&op length:sizeof(op) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64u, B_pad / bm, 1)
                    threadsPerThreadgroup:MTLSizeMake(32u * raw_nsg, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / double(chain);
        };

        auto run_sz = [&]() -> double {
            id<MTLCommandBuffer> cb = [ctx->pipelines.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int c = 0; c < chain; ++c) {
                [enc setComputePipelineState:p_sz];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:sz_bufs.sm_u8 offset:0 atIndex:1];
                [enc setBuffer:sz_bufs.exp4_pk offset:0 atIndex:2];
                [enc setBuffer:sz_bufs.tile_esc_off offset:0 atIndex:3];
                [enc setBuffer:sz_bufs.tile_esc_val offset:0 atIndex:4];
                [enc setBuffer:buf_y_sz offset:0 atIndex:5];
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64u, B_pad / bm, 1)
                    threadsPerThreadgroup:MTLSizeMake(32u * sz_nsg, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / double(chain);
        };

        // Steady-state GPU P-state warmup + consecutive timed passes
        if (iters > 1) {
            for (int w = 0; w < 4; ++w) {
                run_raw();
            }
        }
        std::vector<double> raw_times, sz_times;
        raw_times.reserve(size_t(iters));
        sz_times.reserve(size_t(iters));
        for (int i = 0; i < iters; ++i) {
            raw_times.push_back(run_raw());
        }
        if (iters > 1) {
            for (int w = 0; w < 4; ++w) {
                run_sz();
            }
        }
        for (int i = 0; i < iters; ++i) {
            sz_times.push_back(run_sz());
        }
        std::sort(raw_times.begin(), raw_times.end());
        std::sort(sz_times.begin(), sz_times.end());

        const float* yr = static_cast<const float*>(buf_y_ref.contents);
        const float* ys = static_cast<const float*>(buf_y_sz.contents);
        double max_err = 0.0;
        size_t exact_cnt = 0;
        const size_t total = size_t(B) * size_t(N);
        for (size_t i = 0; i < total; ++i) {
            const double diff = std::abs(double(yr[i]) - double(ys[i]));
            if (diff > max_err) max_err = diff;
            if (yr[i] == ys[i]) ++exact_cnt;
        }
        if (out_raw_ms) *out_raw_ms = raw_times[raw_times.size() / 2];
        if (out_sz12_ms) *out_sz12_ms = sz_times[sz_times.size() / 2];
        if (out_max_abs_err) *out_max_abs_err = max_err;
        if (out_exact_pct) *out_exact_pct = 100.0 * double(exact_cnt) / double(total);
        return 0;
    }
}

int v41_p7_embed_gather(
    V41P7Context* ctx,
    const V41P7SplitZip12Handle* embed,
    const int32_t* token_ids,
    uint32_t M,
    uint16_t* out_bf16,
    double* out_gpu_ms)
{
    if (!ctx || !embed || !token_ids || !out_bf16 || M == 0u) return -1;
    @autoreleasepool {
        id<MTLBuffer> buf_ids = make_shared_buf(ctx->pipelines.device, token_ids, size_t(M) * sizeof(int32_t));
        id<MTLBuffer> buf_out = [ctx->pipelines.device newBufferWithLength:size_t(M) * embed->bufs.k_cols * sizeof(uint16_t)
                                                                   options:MTLResourceStorageModeShared];
        if (!buf_ids || !buf_out) return -2;
        std::memset(buf_out.contents, 0xCC, size_t(M) * embed->bufs.k_cols * sizeof(uint16_t));

        id<MTLCommandBuffer> cb = [ctx->pipelines.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_p7_embed_gather(enc, ctx->pipelines, embed->bufs, buf_ids, buf_out, M);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        std::memcpy(out_bf16, buf_out.contents, size_t(M) * embed->bufs.k_cols * sizeof(uint16_t));
        if (out_gpu_ms) *out_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return 0;
    }
}

V41P7EngramHandle* v41_p7_engram_create(
    V41P7Context* ctx,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    uint8_t mode,
    uint8_t scale_lo,
    uint8_t scale_hi)
{
    if (!ctx || !w_fp8 || !s8_ue8m0 || num_rows == 0u) return nullptr;
    @autoreleasepool {
        try {
            EcfEngramPacked packed = pack_ecf_engram_rows(w_fp8, s8_ue8m0, num_rows, mode, scale_lo, scale_hi);
            auto* h = new V41P7EngramHandle();
            if (!h->bufs.upload(ctx->pipelines.device, packed)) {
                ctx->last_error = "Failed to allocate Metal buffers for ECF4 Engram";
                delete h;
                return nullptr;
            }
            return h;
        } catch (const std::exception& e) {
            ctx->last_error = e.what();
            return nullptr;
        }
    }
}

void v41_p7_engram_destroy(V41P7EngramHandle* h) {
    @autoreleasepool {
        delete h;
    }
}

uint64_t v41_p7_engram_footprint_bytes(const V41P7EngramHandle* h) {
    return h ? h->bufs.footprint_bytes : 0ULL;
}

int v41_p7_engram_gather(
    V41P7Context* ctx,
    const V41P7EngramHandle* table,
    const uint32_t* row_ids,
    uint32_t n_total_rows,
    uint32_t table_idx,
    uint16_t* out_bf16,
    double* out_gpu_ms)
{
    if (!ctx || !table || !row_ids || !out_bf16 || n_total_rows == 0u) return -1;
    @autoreleasepool {
        id<MTLBuffer> buf_ids = make_shared_buf(ctx->pipelines.device, row_ids, size_t(n_total_rows) * sizeof(uint32_t));
        id<MTLBuffer> buf_out = [ctx->pipelines.device newBufferWithLength:size_t(n_total_rows) * 256u * sizeof(uint16_t)
                                                                   options:MTLResourceStorageModeShared];
        if (!buf_ids || !buf_out) return -2;
        std::memset(buf_out.contents, 0xCC, size_t(n_total_rows) * 256u * sizeof(uint16_t));

        id<MTLCommandBuffer> cb = [ctx->pipelines.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_p7_engram_gather(enc, ctx->pipelines, table->bufs, buf_ids, buf_out, n_total_rows, table_idx);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        std::memcpy(out_bf16, buf_out.contents, size_t(n_total_rows) * 256u * sizeof(uint16_t));
        if (out_gpu_ms) *out_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return 0;
    }
}

int v41_p7_engram_ngram_hash_decode(
    V41P7Context* ctx,
    const int32_t* input_ids,
    const uint16_t* active_slots,
    int64_t* engram_hist,
    const uint8_t* image_mask,
    uint32_t has_image_mask,
    const uint32_t* token_map,
    uint32_t vocab_size,
    uint32_t pad_id,
    const int64_t* mults,
    const uint64_t* primes,
    const uint64_t* offsets,
    uint32_t B,
    uint32_t table_rows,
    uint32_t update_history,
    uint32_t* out_row_ids)
{
    if (!ctx || !input_ids || !active_slots || !engram_hist || !token_map || !mults || !primes || !offsets || !out_row_ids || B == 0u) {
        return -1;
    }
    @autoreleasepool {
        id<MTLBuffer> b_in   = make_shared_buf(ctx->pipelines.device, input_ids, size_t(B) * sizeof(int32_t));
        id<MTLBuffer> b_sl   = make_shared_buf(ctx->pipelines.device, active_slots, size_t(B) * sizeof(uint16_t));
        id<MTLBuffer> b_hist = make_shared_buf(ctx->pipelines.device, engram_hist, size_t(kMaxBatch) * 3u * sizeof(int64_t));
        id<MTLBuffer> b_img  = make_shared_buf(ctx->pipelines.device, has_image_mask ? image_mask : nullptr, size_t(B));
        id<MTLBuffer> b_map  = make_shared_buf(ctx->pipelines.device, token_map, size_t(vocab_size) * sizeof(uint32_t));
        id<MTLBuffer> b_mul  = make_shared_buf(ctx->pipelines.device, mults, 4u * sizeof(int64_t));
        id<MTLBuffer> b_pri  = make_shared_buf(ctx->pipelines.device, primes, kEngramTotalHeads * sizeof(uint64_t));
        id<MTLBuffer> b_off  = make_shared_buf(ctx->pipelines.device, offsets, kEngramTotalHeads * sizeof(uint64_t));
        id<MTLBuffer> b_out  = [ctx->pipelines.device newBufferWithLength:size_t(B) * kEngramTotalHeads * sizeof(uint32_t)
                                                                  options:MTLResourceStorageModeShared];
        if (!b_in || !b_sl || !b_hist || !b_img || !b_map || !b_mul || !b_pri || !b_off || !b_out) return -2;

        P7EngramHashParamsHost params{B, vocab_size, pad_id, has_image_mask, update_history, table_rows, 0u, 0u};
        id<MTLCommandBuffer> cb = [ctx->pipelines.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pipelines.engram_hash_decode];
        [enc setBuffer:b_in offset:0 atIndex:0];
        [enc setBuffer:b_sl offset:0 atIndex:1];
        [enc setBuffer:b_hist offset:0 atIndex:2];
        [enc setBuffer:b_img offset:0 atIndex:3];
        [enc setBuffer:b_map offset:0 atIndex:4];
        [enc setBuffer:b_mul offset:0 atIndex:5];
        [enc setBuffer:b_pri offset:0 atIndex:6];
        [enc setBuffer:b_off offset:0 atIndex:7];
        [enc setBuffer:b_out offset:0 atIndex:8];
        [enc setBytes:&params length:sizeof(params) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;

        std::memcpy(out_row_ids, b_out.contents, size_t(B) * kEngramTotalHeads * sizeof(uint32_t));
        if (update_history) {
            std::memcpy(engram_hist, b_hist.contents, size_t(kMaxBatch) * 3u * sizeof(int64_t));
        }
        return 0;
    }
}

int v41_p7_engram_ngram_hash_prefill(
    V41P7Context* ctx,
    const int32_t* input_ids,
    const MultiSeqMeta* meta,
    int64_t* engram_hist,
    const uint8_t* image_mask,
    uint32_t has_image_mask,
    const uint32_t* token_map,
    uint32_t vocab_size,
    uint32_t pad_id,
    const int64_t* mults,
    const uint64_t* primes,
    const uint64_t* offsets,
    uint32_t table_rows,
    uint32_t update_history,
    uint32_t* out_row_ids)
{
    if (!ctx || !input_ids || !meta || !engram_hist || !token_map || !mults || !primes || !offsets || !out_row_ids || meta->total_tokens == 0u) {
        return -1;
    }
    @autoreleasepool {
        const uint32_t M = meta->total_tokens;
        id<MTLBuffer> b_in   = make_shared_buf(ctx->pipelines.device, input_ids, size_t(M) * sizeof(int32_t));
        id<MTLBuffer> b_meta = make_shared_buf(ctx->pipelines.device, meta, sizeof(MultiSeqMeta));
        id<MTLBuffer> b_hist = make_shared_buf(ctx->pipelines.device, engram_hist, size_t(kMaxBatch) * 3u * sizeof(int64_t));
        id<MTLBuffer> b_img  = make_shared_buf(ctx->pipelines.device, has_image_mask ? image_mask : nullptr, size_t(M));
        id<MTLBuffer> b_map  = make_shared_buf(ctx->pipelines.device, token_map, size_t(vocab_size) * sizeof(uint32_t));
        id<MTLBuffer> b_mul  = make_shared_buf(ctx->pipelines.device, mults, 4u * sizeof(int64_t));
        id<MTLBuffer> b_pri  = make_shared_buf(ctx->pipelines.device, primes, kEngramTotalHeads * sizeof(uint64_t));
        id<MTLBuffer> b_off  = make_shared_buf(ctx->pipelines.device, offsets, kEngramTotalHeads * sizeof(uint64_t));
        id<MTLBuffer> b_out  = [ctx->pipelines.device newBufferWithLength:size_t(M) * kEngramTotalHeads * sizeof(uint32_t)
                                                                  options:MTLResourceStorageModeShared];
        if (!b_in || !b_meta || !b_hist || !b_img || !b_map || !b_mul || !b_pri || !b_off || !b_out) return -2;

        P7EngramHashParamsHost params{M, vocab_size, pad_id, has_image_mask, update_history, table_rows, 0u, 0u};
        id<MTLCommandBuffer> cb = [ctx->pipelines.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pipelines.engram_hash_prefill];
        [enc setBuffer:b_in offset:0 atIndex:0];
        [enc setBuffer:b_meta offset:0 atIndex:1];
        [enc setBuffer:b_hist offset:0 atIndex:2];
        [enc setBuffer:b_img offset:0 atIndex:3];
        [enc setBuffer:b_map offset:0 atIndex:4];
        [enc setBuffer:b_mul offset:0 atIndex:5];
        [enc setBuffer:b_pri offset:0 atIndex:6];
        [enc setBuffer:b_off offset:0 atIndex:7];
        [enc setBuffer:b_out offset:0 atIndex:8];
        [enc setBytes:&params length:sizeof(params) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (update_history) {
            [enc setComputePipelineState:ctx->pipelines.engram_hist_commit];
            [enc setBuffer:b_in offset:0 atIndex:0];
            [enc setBuffer:b_meta offset:0 atIndex:1];
            [enc setBuffer:b_hist offset:0 atIndex:2];
            [enc setBuffer:b_img offset:0 atIndex:3];
            [enc setBuffer:b_map offset:0 atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            const uint32_t n_tg = (meta->num_seqs + 31u) / 32u;
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;

        std::memcpy(out_row_ids, b_out.contents, size_t(M) * kEngramTotalHeads * sizeof(uint32_t));
        if (update_history) {
            std::memcpy(engram_hist, b_hist.contents, size_t(kMaxBatch) * 3u * sizeof(int64_t));
        }
        return 0;
    }
}

int v41_p7_engram_gate_add(
    V41P7Context* ctx,
    const uint16_t* h_bf16,
    const uint16_t* kv_bf16,
    const uint16_t* qw_bf16,
    const uint16_t* kw_bf16,
    const uint8_t* image_mask,
    uint32_t has_image_mask,
    uint32_t M,
    uint32_t hc_mult,
    uint32_t dim,
    float eps,
    uint16_t* out_bf16,
    double* out_gpu_ms)
{
    if (!ctx || !h_bf16 || !kv_bf16 || !qw_bf16 || !kw_bf16 || !out_bf16 || M == 0u) return -1;
    @autoreleasepool {
        id<MTLBuffer> b_h   = make_shared_buf(ctx->pipelines.device, h_bf16, size_t(M) * hc_mult * dim * sizeof(uint16_t));
        id<MTLBuffer> b_kv  = make_shared_buf(ctx->pipelines.device, kv_bf16, size_t(M) * (hc_mult + 1u) * dim * sizeof(uint16_t));
        id<MTLBuffer> b_qw  = make_shared_buf(ctx->pipelines.device, qw_bf16, size_t(hc_mult) * dim * sizeof(uint16_t));
        id<MTLBuffer> b_kw  = make_shared_buf(ctx->pipelines.device, kw_bf16, size_t(hc_mult) * dim * sizeof(uint16_t));
        id<MTLBuffer> b_img = make_shared_buf(ctx->pipelines.device, has_image_mask ? image_mask : nullptr, size_t(M));
        if (!b_h || !b_kv || !b_qw || !b_kw || !b_img) return -2;

        id<MTLCommandBuffer> cb = [ctx->pipelines.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_p7_engram_gate_add(
            enc, ctx->pipelines, b_h, b_kv, b_qw, b_kw, b_img, b_h,
            M, hc_mult, dim, eps, has_image_mask != 0u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;

        std::memcpy(out_bf16, b_h.contents, size_t(M) * hc_mult * dim * sizeof(uint16_t));
        if (out_gpu_ms) *out_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return 0;
    }
}

int v41_p7_test_hybrid_controller_rollback(void) {
    ResidencySlabPlan plan{};
    plan.num_sets = kDefaultResidencySets;
    plan.mode_flags = uint32_t(kEngramHybridSsd);
    plan.unmap_before_grow_state = 2u;
    for (uint32_t i = 0; i < kEngramTotalResidencySets; ++i) {
        plan.entries[13u + i].slab_id = 13u + i;
        plan.entries[13u + i].role = kSlabRoleEngramEcf4;
        plan.entries[13u + i].active_on_queue = (i == 0u) ? 1u : 0u;
    }

    HybridEngramController ctrl;
    // Verify canonical RAM ECF4 default before exercising explicit SSD opt-out -> promote -> rollback!
    if (ctrl.mode != kEngramEcf4BitPackRam || ctrl.state != 0u ||
        ctrl.active_engram_sets != kEngramTotalResidencySets || ctrl.active_kv_sets != 3u) {
        return 16;
    }
    ctrl.mode = kEngramHybridSsd;
    ctrl.state = 2u;
    ctrl.active_engram_sets = 1u;
    ctrl.active_kv_sets = 9u;
    ctrl.ram_promoted_on_bottleneck = false;
    // 1. Promote to RAM on measured disk bottleneck
    if (!ctrl.promote_to_ram_if_bottleneck(1.5, 0.5, 10.0, &plan)) return 1;
    if (ctrl.state != 0u || ctrl.active_engram_sets != 7u || ctrl.active_kv_sets != 3u) return 2;
    for (uint32_t i = 0; i < kEngramTotalResidencySets; ++i) {
        if (plan.entries[13u + i].active_on_queue != 1u) return 3;
    }

    // 2. Inject failing callback on KV > 42 GiB -> MUST roll back cleanly to state=0 and active_on_queue=1!
    uint32_t observed_mid_state = 99u;
    ctrl.set_hybrid_transition_callback([&](ResidencySlabPlan* p) -> bool {
        observed_mid_state = p ? p->unmap_before_grow_state : 98u;
        return false; // Simulate ResidencyArena detach failure
    });
    if (ctrl.update_kv_usage_gib(45.0, &plan) != false) return 4;
    if (observed_mid_state != 1u) return 5;
    if (ctrl.state != 0u || ctrl.mode != kEngramEcf4BitPackRam) return 6;
    if (ctrl.active_engram_sets != 7u || ctrl.active_kv_sets != 3u) return 7;
    if (plan.unmap_before_grow_state != 0u) return 8;
    for (uint32_t i = 0; i < kEngramTotalResidencySets; ++i) {
        if (plan.entries[13u + i].active_on_queue != 1u) return 9;
    }

    // 3. Succeeding callback -> cleanly transitions to state=2 (hybrid SSD, 1 Engram set, 9 KV sets)
    ctrl.set_hybrid_transition_callback([](ResidencySlabPlan*) -> bool { return true; });
    if (!ctrl.update_kv_usage_gib(45.0, &plan)) return 10;
    if (ctrl.state != 2u || ctrl.mode != kEngramHybridSsd) return 11;
    if (ctrl.active_engram_sets != 1u || ctrl.active_kv_sets != 9u) return 12;
    if (plan.unmap_before_grow_state != 2u) return 13;
    if (plan.entries[13u].active_on_queue != 1u) return 14;
    for (uint32_t i = 1u; i < kEngramTotalResidencySets; ++i) {
        if (plan.entries[13u + i].active_on_queue != 0u) return 15;
    }
    return 0;
}

int v41_p7_head_fused_argmax_lse(
    V41P7Context* ctx,
    const V41P7SplitZip12Handle* head,
    const uint16_t* x_bf16,
    uint32_t B,
    uint32_t force_16k_fallback,
    uint32_t* out_tok,
    float* out_max,
    float* out_lse,
    double* out_gpu_ms)
{
    if (!ctx || !head || !x_bf16 || !out_tok || !out_max || !out_lse || B == 0u || B > kVerifyStageCapM) return -1;
    if (!head->bufs.has_tile_index) {
        ctx->last_error = "SplitZip-12b fused argmax+LSE requires tile index (build_tile_index=1)";
        return -2;
    }
    @autoreleasepool {
        id<MTLDevice> dev = ctx->pipelines.device;
        const uint32_t N = head->bufs.n_rows;
        const uint32_t K = head->bufs.k_cols;
        if (N == 0u || (N % 64u) != 0u || K == 0u || (K % 64u) != 0u) {
            ctx->last_error = "SplitZip-12b fused argmax+LSE requires N>0, K>0, N%64==0, K%64==0";
            return -2;
        }
        const uint32_t n_blocks = (B <= 12u) ? np6_streaming_gemv_n_blocks(B, N) : (N / 64u);
        const uint32_t B_pad = (B <= 12u) ? B : (((B + 63u) / 64u) * 64u);

        id<MTLBuffer> buf_x = [dev newBufferWithLength:size_t(B_pad) * K * sizeof(uint16_t)
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_mv = [dev newBufferWithLength:size_t(B) * n_blocks * sizeof(float)
                                                options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_mi = [dev newBufferWithLength:size_t(B) * n_blocks * sizeof(uint32_t)
                                                options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_se = [dev newBufferWithLength:size_t(B) * n_blocks * sizeof(float)
                                                options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_tok = [dev newBufferWithLength:size_t(B) * sizeof(uint32_t)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_max = [dev newBufferWithLength:size_t(B) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_lse = [dev newBufferWithLength:size_t(B) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        P7HeadParamsHost params_arr[3] = {
            P7HeadParamsHost{B, B_pad, N, K, head->bufs.exp_base, n_blocks, 0u, 0u},
            P7HeadParamsHost{256u, 256u, N, K, head->bufs.exp_base, n_blocks, 0u, 0u},
            P7HeadParamsHost{(B > 256u) ? (B - 256u) : B, (B > 256u) ? (B_pad - 256u) : B_pad,
                             N, K, head->bufs.exp_base, n_blocks, 0u, 0u},
        };
        id<MTLBuffer> buf_p = [dev newBufferWithBytes:params_arr length:sizeof(params_arr)
                                              options:MTLResourceStorageModeShared];
        if (!buf_x || !buf_mv || !buf_mi || !buf_se || !buf_tok || !buf_max || !buf_lse || !buf_p) return -3;

        std::memcpy(buf_x.contents, x_bf16, size_t(B) * K * sizeof(uint16_t));
        if (B_pad > B) {
            std::memset(static_cast<uint16_t*>(buf_x.contents) + size_t(B) * K, 0,
                        size_t(B_pad - B) * K * sizeof(uint16_t));
        }

        NSError* err = nil;
        MTL4CommandQueueDescriptor* qd = [MTL4CommandQueueDescriptor new];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&err];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 12;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!q4 || !cb4 || !alloc4 || !at) return -4;

        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 20;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -4;
        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{
                buf_x, buf_mv, buf_mi, buf_se, buf_tok, buf_max, buf_lse, buf_p,
                head->bufs.sm_u8, head->bufs.exp4_pk, head->bufs.row_esc_off, head->bufs.esc_pos,
                head->bufs.esc_bf, head->bufs.tile_esc_off, head->bufs.tile_esc_val}) {
            if (b) [rset addAllocation:b];
        }
        [rset commit];
        [q4 addResidencySet:rset];
        [rset requestResidency];

        ModelGlobalWeightPtrs glob{};
        head->bufs.populate_head_ptrs(glob);

        [alloc4 reset];
        [cb4 beginCommandBufferWithAllocator:alloc4];
        id<MTL4ComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
        const uint64_t p_final_gpu = buf_p.gpuAddress;
        const uint64_t p_c0_gpu = (B > 256u) ? (buf_p.gpuAddress + sizeof(P7HeadParamsHost)) : 0ULL;
        const uint64_t p_c1_gpu = (B > 256u) ? (buf_p.gpuAddress + 2ULL * sizeof(P7HeadParamsHost)) : 0ULL;
        const bool enc_ok = encode_p7_lm_head_fused_argmax_lse_mtl4(
            enc4, at, ctx->pipelines, glob,
            buf_x.gpuAddress, buf_mv.gpuAddress, buf_mi.gpuAddress, buf_se.gpuAddress,
            buf_tok.gpuAddress, buf_max.gpuAddress, buf_lse.gpuAddress, p_final_gpu,
            B, N, force_16k_fallback != 0u, p_c0_gpu, p_c1_gpu, K);
        [enc4 endEncoding];
        [cb4 endCommandBuffer];
        if (!enc_ok) {
            [q4 removeResidencySet:rset];
            return -4;
        }

        __block double gpu_ms = 0.0;
        __block bool ok = true;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        MTL4CommitOptions* co = [MTL4CommitOptions new];
        [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            if (fb.error) ok = false;
            gpu_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
            dispatch_semaphore_signal(sem);
        }];
        id<MTL4CommandBuffer> cbs[1] = {cb4};
        [q4 commit:cbs count:1 options:co];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        [q4 removeResidencySet:rset];
        if (!ok) return -5;

        std::memcpy(out_tok, buf_tok.contents, size_t(B) * sizeof(uint32_t));
        std::memcpy(out_max, buf_max.contents, size_t(B) * sizeof(float));
        std::memcpy(out_lse, buf_lse.contents, size_t(B) * sizeof(float));
        if (out_gpu_ms) *out_gpu_ms = gpu_ms;
        return 0;
    }
}

int v41_p7_engram_ngram_hash_verify_tree(
    V41P7Context* ctx,
    const V41VerifyStageSlotHeader* slot_hdrs,
    uint32_t num_slots,
    const MultiSeqMeta* meta,
    const int64_t* engram_hist,
    const uint8_t* image_mask,
    uint32_t has_image_mask,
    const uint32_t* token_map,
    uint32_t vocab_size,
    uint32_t pad_id,
    const int64_t* mults,
    const uint64_t* primes,
    const uint64_t* offsets,
    uint32_t table_rows,
    uint32_t* out_row_ids)
{
    if (!ctx || !slot_hdrs || !meta || !engram_hist || !token_map || !mults || !primes || !offsets || !out_row_ids) return -1;
    const uint32_t M = meta->total_tokens;
    if (M == 0u || M > kMaxPrefillChunk || num_slots == 0u || vocab_size == 0u ||
        meta->num_seqs == 0u || meta->num_seqs > num_slots || meta->num_seqs > kMaxBatch) {
        return -1;
    }
    const uint32_t eff_has_img = (has_image_mask != 0u && image_mask != nullptr) ? 1u : 0u;
    @autoreleasepool {
        id<MTLDevice> dev = ctx->pipelines.device;
        id<MTLBuffer> bHdr  = [dev newBufferWithBytes:slot_hdrs length:size_t(num_slots) * sizeof(V41VerifyStageSlotHeader) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMeta = [dev newBufferWithBytes:meta length:sizeof(MultiSeqMeta) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bHist = [dev newBufferWithBytes:engram_hist length:size_t(kMaxBatch) * 3u * sizeof(int64_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bImg  = eff_has_img
            ? [dev newBufferWithBytes:image_mask length:size_t(M) options:MTLResourceStorageModeShared]
            : [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMap  = [dev newBufferWithBytes:token_map length:size_t(vocab_size) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMul  = [dev newBufferWithBytes:mults length:4u * sizeof(int64_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPri  = [dev newBufferWithBytes:primes length:size_t(kEngramTotalHeads) * sizeof(uint64_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOff  = [dev newBufferWithBytes:offsets length:size_t(kEngramTotalHeads) * sizeof(uint64_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut  = [dev newBufferWithLength:size_t(M) * kEngramTotalHeads * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        P7EngramHashParamsHost params{M, vocab_size, pad_id, eff_has_img, 0u, table_rows, 0u, 0u};
        id<MTLBuffer> bPar  = [dev newBufferWithBytes:&params length:sizeof(params) options:MTLResourceStorageModeShared];
        if (!bHdr || !bMeta || !bHist || !bImg || !bMap || !bMul || !bPri || !bOff || !bOut || !bPar) {
            return -2;
        }

        NSError* err = nil;
        MTL4CommandQueueDescriptor* qd = [MTL4CommandQueueDescriptor new];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&err];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 12;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!q4 || !cb4 || !alloc4 || !at) return -2;

        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -2;
        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{bHdr, bMeta, bHist, bImg, bMap, bMul, bPri, bOff, bOut, bPar}) {
            [rset addAllocation:b];
        }
        [rset commit];
        [q4 addResidencySet:rset];
        [rset requestResidency];

        [alloc4 reset];
        [cb4 beginCommandBufferWithAllocator:alloc4];
        id<MTL4ComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
        encode_p7_engram_hash_verify_tree_mtl4(
            enc4, at, ctx->pipelines,
            bHdr.gpuAddress, bMeta.gpuAddress, bHist.gpuAddress,
            eff_has_img ? bImg.gpuAddress : 0ull,
            bMap.gpuAddress, bMul.gpuAddress, bPri.gpuAddress, bOff.gpuAddress,
            bOut.gpuAddress, bPar.gpuAddress, M);
        [enc4 endEncoding];
        [cb4 endCommandBuffer];

        __block bool ok = true;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        MTL4CommitOptions* co = [MTL4CommitOptions new];
        [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            if (fb.error) ok = false;
            dispatch_semaphore_signal(sem);
        }];
        id<MTL4CommandBuffer> cbs[1] = {cb4};
        [q4 commit:cbs count:1 options:co];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        [q4 removeResidencySet:rset];
        if (!ok) return -3;

        std::memcpy(out_row_ids, bOut.contents, size_t(M) * kEngramTotalHeads * sizeof(uint32_t));
        return 0;
    }
}

struct V41P7T0ShortlistHandle {
    P7T0ShortlistDeviceBuffers bufs;
};

V41P7T0ShortlistHandle* v41_p7_t0_shortlist_create(
    V41P7Context* ctx,
    const uint16_t* w_bf16,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t group_size)
{
    if (!ctx || !w_bf16 || n_rows == 0u || k_cols != kDim ||
        (group_size != 32u && group_size != 64u && group_size != 128u)) {
        return nullptr;
    }
    @autoreleasepool {
        try {
            auto packed = pack_int4b_shortlist_bf16(w_bf16, n_rows, k_cols, group_size, 0u);
            auto* h = new V41P7T0ShortlistHandle();
            if (!h->bufs.upload(ctx->pipelines.device, packed)) {
                delete h;
                ctx->last_error = "Failed uploading T=0 shortlist int4b buffers";
                return nullptr;
            }
            return h;
        } catch (const std::exception& ex) {
            ctx->last_error = ex.what();
            return nullptr;
        }
    }
}

void v41_p7_t0_shortlist_destroy(V41P7T0ShortlistHandle* h) {
    delete h;
}

uint64_t v41_p7_t0_shortlist_footprint_bytes(const V41P7T0ShortlistHandle* h) {
    return h ? h->bufs.footprint_bytes : 0ULL;
}

int v41_p7_head_t0_k32_forward(
    V41P7Context* ctx,
    const V41P7SplitZip12Handle* head_sz12,
    const V41P7T0ShortlistHandle* t0_shortlist,
    const uint16_t* x_bf16,
    uint32_t B,
    float tau,
    uint32_t* out_tok,
    float* out_max,
    uint32_t* out_margin_fail,
    double* out_gpu_ms)
{
    if (!ctx || !head_sz12 || !t0_shortlist || !x_bf16 || !out_tok || !out_max ||
        B == 0u || B > 256u || !std::isfinite(tau) || tau < 0.0f) {
        return -1;
    }
    const uint32_t gs = t0_shortlist->bufs.group_size;
    if (gs == 32u && B > 64u) {
        ctx->last_error = "NP-6 g32 T=0 shortlist is strictly capped at M <= 64 (g32 mc2/mc3 pruned)";
        return -2;
    }
    @autoreleasepool {
        id<MTLDevice> dev = ctx->pipelines.device;
        const uint32_t N = head_sz12->bufs.n_rows;
        const uint32_t K = head_sz12->bufs.k_cols;
        if (N != t0_shortlist->bufs.n_rows || K != kDim || K != t0_shortlist->bufs.k_cols || (N % 128u) != 0u) {
            ctx->last_error = "Dimension mismatch between SZ12 head and T=0 shortlist (requires K == kDim == 5120)";
            return -2;
        }
        const uint32_t m_pad = (B == 1u) ? 1u
                             : ((B <= 16u) ? 16u
                                           : ((B <= 32u) ? 32u : (((B + 63u) / 64u) * 64u)));
        const uint32_t n_blocks = (B >= 2u && B <= 16u) ? (N / 128u) : (N / 64u);
        const uint32_t n_blks_64 = (N + 63u) >> 6;

        id<MTLBuffer> buf_x = [dev newBufferWithLength:size_t(m_pad) * K * sizeof(uint16_t)
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_qa = [dev newBufferWithLength:size_t(m_pad) * K
                                                options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_sa = [dev newBufferWithLength:size_t(t0_shortlist->bufs.n_groups) * m_pad * sizeof(float)
                                                options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_sx = [dev newBufferWithLength:size_t(m_pad) * t0_shortlist->bufs.g_pad * sizeof(uint16_t)
                                                options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_tv = [dev newBufferWithLength:size_t(B) * n_blocks * 5u * sizeof(float)
                                                options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_ti = [dev newBufferWithLength:size_t(B) * n_blocks * 4u * sizeof(uint32_t)
                                                options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_cid = [dev newBufferWithLength:size_t(B) * 32u * sizeof(uint32_t)
                                                 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_clog = [dev newBufferWithLength:size_t(B) * 32u * sizeof(float)
                                                  options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_marg = [dev newBufferWithLength:size_t(B) * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_mfail = [dev newBufferWithLength:size_t(B) * sizeof(uint32_t)
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_frows = [dev newBufferWithLength:size_t(B) * sizeof(uint32_t)
                                                   options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_find = [dev newBufferWithLength:6u * sizeof(uint32_t)
                                                  options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_fbv = [dev newBufferWithLength:size_t(B) * n_blks_64 * sizeof(float)
                                                 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_fbi = [dev newBufferWithLength:size_t(B) * n_blks_64 * sizeof(uint32_t)
                                                 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_tok = [dev newBufferWithLength:size_t(B) * sizeof(uint32_t)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_max = [dev newBufferWithLength:size_t(B) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_lse = [dev newBufferWithLength:size_t(B) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        P7T0ShortlistParamsHost params{B, m_pad, N, K, head_sz12->bufs.exp_base, n_blocks, 32u, tau};
        id<MTLBuffer> buf_p = [dev newBufferWithBytes:&params length:sizeof(params)
                                              options:MTLResourceStorageModeShared];
        if (!buf_x || !buf_qa || !buf_sa || !buf_sx || !buf_tv || !buf_ti || !buf_cid || !buf_clog ||
            !buf_marg || !buf_mfail || !buf_frows || !buf_find || !buf_fbv || !buf_fbi ||
            !buf_tok || !buf_max || !buf_lse || !buf_p) {
            return -3;
        }
        std::memcpy(buf_x.contents, x_bf16, size_t(B) * K * sizeof(uint16_t));
        if (m_pad > B) {
            std::memset(static_cast<uint16_t*>(buf_x.contents) + size_t(B) * K, 0,
                        size_t(m_pad - B) * K * sizeof(uint16_t));
        }

        NSError* err = nil;
        MTL4CommandQueueDescriptor* qd = [MTL4CommandQueueDescriptor new];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&err];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 12;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!q4 || !cb4 || !alloc4 || !at) return -4;

        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -4;
        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{
                buf_x, buf_qa, buf_sa, buf_sx, buf_tv, buf_ti, buf_cid, buf_clog,
                buf_marg, buf_mfail, buf_frows, buf_find, buf_fbv, buf_fbi,
                buf_tok, buf_max, buf_lse, buf_p,
                head_sz12->bufs.sm_u8, head_sz12->bufs.exp4_pk, head_sz12->bufs.row_esc_off,
                head_sz12->bufs.esc_pos, head_sz12->bufs.esc_bf,
                t0_shortlist->bufs.w_int4b, t0_shortlist->bufs.sw_kmaj,
                t0_shortlist->bufs.bw_kmaj, t0_shortlist->bufs.bw_rmaj}) {
            if (b) [rset addAllocation:b];
        }
        [rset commit];
        [rset requestResidency];
        [q4 addResidencySet:rset];

        ModelGlobalWeightPtrs glob{};
        head_sz12->bufs.populate_head_ptrs(glob);
        P7T0ShortlistScratchAddrs sc{};
        sc.qa_i8 = buf_qa.gpuAddress;
        sc.sa_kmaj = buf_sa.gpuAddress;
        sc.sx_rmaj = buf_sx.gpuAddress;
        sc.tile_top_val = buf_tv.gpuAddress;
        sc.tile_top_idx = buf_ti.gpuAddress;
        sc.cand_ids = buf_cid.gpuAddress;
        sc.cand_logits = buf_clog.gpuAddress;
        sc.margin_out = buf_marg.gpuAddress;
        sc.margin_fail = buf_mfail.gpuAddress;
        sc.fail_row_ids = buf_frows.gpuAddress;
        sc.fail_ind_args = buf_find.gpuAddress;
        sc.fallback_blk_val = buf_fbv.gpuAddress;
        sc.fallback_blk_idx = buf_fbi.gpuAddress;

        [alloc4 reset];
        [cb4 beginCommandBufferWithAllocator:alloc4];
        id<MTL4ComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
        const bool enc_ok = encode_p7_lm_head_t0_k32_mtl4(
            enc4, at, ctx->pipelines, glob, t0_shortlist->bufs, sc,
            buf_x.gpuAddress, buf_tok.gpuAddress, buf_max.gpuAddress, buf_lse.gpuAddress,
            buf_p.gpuAddress, B, N, K, nullptr);
        [enc4 endEncoding];
        [cb4 endCommandBuffer];
        if (!enc_ok) {
            [q4 removeResidencySet:rset];
            return -4;
        }

        __block double gpu_ms = 0.0;
        __block bool ok = true;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        MTL4CommitOptions* co = [MTL4CommitOptions new];
        [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            if (fb.error) ok = false;
            gpu_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
            dispatch_semaphore_signal(sem);
        }];
        id<MTL4CommandBuffer> cbs[1] = {cb4};
        [q4 commit:cbs count:1 options:co];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        [q4 removeResidencySet:rset];
        if (!ok) return -5;

        std::memcpy(out_tok, buf_tok.contents, size_t(B) * sizeof(uint32_t));
        std::memcpy(out_max, buf_max.contents, size_t(B) * sizeof(float));
        if (out_margin_fail) {
            std::memcpy(out_margin_fail, buf_mfail.contents, size_t(B) * sizeof(uint32_t));
        }
        if (out_gpu_ms) *out_gpu_ms = gpu_ms;
        return 0;
    }
}

} // extern "C"
