// SPDX-License-Identifier: MIT
// Pillar 3: Metal 4.1 Concurrent Specialized PSO MoE Dispatcher Implementation (ObjC++20).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "moe_dispatch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>

namespace omlx::v41::moe {

namespace {

bool read_file_to_string(const std::string& path, std::string& out, std::string& err) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        err = "Failed to open file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

// Inline local #include "../moe/moe_c4_b2_pack.h", "../include/v41_metal41_abi.h",
// and "../include/v41_ocp_mx_common.h" verbatim from disk so MTL4Compiler compiles
// the exact single-source-of-truth headers.
static bool preprocess_metal_source(const std::string& root_dir, std::string& out_src, std::string& err) {
    std::string abi_src, ocp_src, pack_src, tb3_src, tb2_src, metal_src;
    if (!read_file_to_string(root_dir + "/include/v41_metal41_abi.h", abi_src, err)) return false;
    if (!read_file_to_string(root_dir + "/include/v41_ocp_mx_common.h", ocp_src, err)) return false;
    if (!read_file_to_string(root_dir + "/moe/moe_c4_b2_pack.h", pack_src, err)) return false;
    if (!read_file_to_string(root_dir + "/moe/tb3_moe_q3_g64.h", tb3_src, err)) return false;
    if (!read_file_to_string(root_dir + "/moe/moe_tb2_pack.h", tb2_src, err)) return false;
    if (!read_file_to_string(root_dir + "/shaders/p3_moe_c4_b2_nax.metal", metal_src, err)) return false;

    // Strip #pragma once in inlined headers and substitute local includes verbatim
    auto strip_pragma_once = [](std::string& s) {
        const std::string needle = "#pragma once";
        size_t pos = s.find(needle);
        if (pos != std::string::npos) {
            s.replace(pos, needle.size(), "// [inlined pragma once]");
        }
    };
    strip_pragma_once(abi_src);
    strip_pragma_once(ocp_src);
    strip_pragma_once(pack_src);
    strip_pragma_once(tb3_src);

    strip_pragma_once(tb2_src);

    // Strip redundant includes inside moe_tb2_pack.h (already inlined via pack_src)
    auto strip_line = [](std::string& s, const std::string& line) {
        size_t pos = s.find(line);
        if (pos != std::string::npos) {
            s.replace(pos, line.size(), "// [inlined header]");
        }
    };
    strip_line(tb2_src, "#include \"../include/v41_metal41_abi.h\"");
    strip_line(tb2_src, "#include \"moe_c4_b2_pack.h\"");

    const std::string inc_abi = "#include \"../include/v41_metal41_abi.h\"";
    size_t p_abi = pack_src.find(inc_abi);
    if (p_abi == std::string::npos) {
        err = "moe_c4_b2_pack.h missing expected include of v41_metal41_abi.h";
        return false;
    }
    pack_src.replace(p_abi, inc_abi.size(), abi_src);

    size_t p_tb3_abi = tb3_src.find(inc_abi);
    if (p_tb3_abi != std::string::npos) {
        tb3_src.replace(p_tb3_abi, inc_abi.size(), "// ABI already inlined above");
    }

    const std::string inc_pack = "#include \"../moe/moe_c4_b2_pack.h\"";
    size_t p_pack = metal_src.find(inc_pack);
    if (p_pack == std::string::npos) {
        err = "p3_moe_c4_b2_nax.metal missing expected include of moe_c4_b2_pack.h";
        return false;
    }
    metal_src.replace(p_pack, inc_pack.size(), pack_src);

    const std::string inc_tb3 = "#include \"../moe/tb3_moe_q3_g64.h\"";
    size_t p_tb3 = metal_src.find(inc_tb3);
    if (p_tb3 == std::string::npos) {
        err = "p3_moe_c4_b2_nax.metal missing expected include of tb3_moe_q3_g64.h";
        return false;
    }
    metal_src.replace(p_tb3, inc_tb3.size(), tb3_src);

    const std::string inc_tb2 = "#include \"../moe/moe_tb2_pack.h\"";
    size_t p_tb2 = metal_src.find(inc_tb2);
    if (p_tb2 != std::string::npos) {
        metal_src.replace(p_tb2, inc_tb2.size(), tb2_src);
    }

    const std::string inc_ocp = "#include \"../include/v41_ocp_mx_common.h\"";
    size_t p_ocp = metal_src.find(inc_ocp);
    if (p_ocp != std::string::npos) {
        metal_src.replace(p_ocp, inc_ocp.size(), ocp_src);
    }

    out_src = std::move(metal_src);
    return true;
}

inline void encode_dispatch_barrier(id<MTL4ComputeCommandEncoder> enc) {
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
}

static inline int resolve_mode_single(uint8_t mode_val, uint32_t base_val) {
    if (mode_val == kMoeScaleB2Inline2BitSparseDir ||
        mode_val == kMoeScaleB2KOuter14K2) return 1;
    if (mode_val == kMoeScaleB2RegBmM2O1) return 3;
    if (mode_val == kMoeScaleB1RegBmM2O1) return 4;
    if (mode_val == kMoeScaleB2BaseNt) return 5;
    if (mode_val == kMoeScaleB2BaseRow2Bit) return 6;
    return (base_val >= 1u && base_val <= 223u) ? 0 : 2;
}

static inline int resolve_mode_w13(const LayerWeightPtrs& layer) {
    return resolve_mode_single(
        v41_resolve_layer_moe_scale_mode_w13(layer),
        layer.c4_exp_base);
}

static inline int resolve_mode_w2(const LayerWeightPtrs& layer) {
    const uint32_t b2 = (layer.c4_exp_base_w2 != 0u) ? layer.c4_exp_base_w2 : layer.c4_exp_base;
    return resolve_mode_single(
        v41_resolve_layer_moe_scale_mode_w2(layer),
        b2);
}

inline int pad_bk_to_idx(uint32_t pad_bk_w) {
    if (pad_bk_w == 66u) return 0;
    if (pad_bk_w == 68u) return 1;
    if (pad_bk_w == 72u) return 2;
    return -1;
}

inline int mode_to_b2_pad_idx(int mode) {
    if (mode == 1) return 0; // b2
    if (mode == 5) return 1; // b2_basent
    if (mode == 6) return 2; // b2_baser
    return -1;
}

inline uint8_t resolve_b2_or_c4_base(const LayerWeightPtrs& layer, bool is_w2) {
    const uint8_t m = is_w2
        ? v41_resolve_layer_moe_scale_mode_w2(layer)
        : v41_resolve_layer_moe_scale_mode_w13(layer);
    const uint8_t raw = static_cast<uint8_t>(
        (is_w2
            ? ((layer.c4_exp_base_w2 != 0u) ? layer.c4_exp_base_w2 : layer.c4_exp_base)
            : layer.c4_exp_base) & 0xFFu);
    if (m == kMoeScaleB2RegBmM2O1) {
        return (raw >= 119u && raw <= 249u) ? raw : kL39W2B2Base;
    }
    if (m == kMoeScaleB2Inline2BitSparseDir || m == kMoeScaleB2KOuter14K2 ||
        m == kMoeScaleB2BaseNt || m == kMoeScaleB2BaseRow2Bit) {
        if (raw == 0u || raw == kC4ExpBaseDefault) return kP3B2ScaleBase;
        return raw;
    }
    return raw;
}

inline uint32_t pack_layer_c4_base(const LayerWeightPtrs& layer, uint32_t topk, uint8_t flags_ext = 0u) {
    const uint8_t b13 = resolve_b2_or_c4_base(layer, false);
    const uint8_t b2  = resolve_b2_or_c4_base(layer, true);
    const uint8_t tk  = static_cast<uint8_t>(topk & 0xFFu);
    return v41_pack_c4_moe_base(b13, b2, tk, flags_ext);
}

std::vector<uint8_t> convert_b2_csr_to_sparse_dir(const std::vector<uint8_t>& csr_blob) {
    if (csr_blob.size() >= sizeof(B2SparseDirHeader)) {
        uint32_t magic = 0u;
        std::memcpy(&magic, csr_blob.data(), sizeof(magic));
        if (magic == kP3B2SparseDirMagic) return csr_blob;
    }
    if (csr_blob.size() < sizeof(B2DeltaCsrHeader)) return {};
    B2DeltaCsrHeader hdr{};
    std::memcpy(&hdr, csr_blob.data(), sizeof(hdr));
    const uint32_t E = hdr.num_experts;
    const uint32_t rows_per_exp = (E > 0u) ? (hdr.num_rows / E) : 0u;
    const uint32_t n_nt_words = (E * hdr.num_nt + 31u) / 32u;
    const uint32_t* nt_bm = reinterpret_cast<const uint32_t*>(csr_blob.data() + hdr.nt_bitmap_byte_off);
    const uint32_t* row_off = reinterpret_cast<const uint32_t*>(csr_blob.data() + hdr.row_off_byte_off);
    const uint16_t* row_val = reinterpret_cast<const uint16_t*>(csr_blob.data() + hdr.row_val_byte_off);

    std::vector<uint32_t> exp_off(size_t(E) + 1u, 0u);
    std::vector<B2SparseRowEntry> ents;
    for (uint32_t e = 0u; e < E; ++e) {
        exp_off[e] = static_cast<uint32_t>(ents.size());
        const uint32_t r_base = e * rows_per_exp;
        for (uint32_t lr = 0u; lr < rows_per_exp; ++lr) {
            const uint32_t rg = r_base + lr;
            const uint32_t i0 = row_off[rg];
            const uint32_t i1 = row_off[rg + 1u];
            const uint32_t cnt = i1 - i0;
            if (cnt > 0u) {
                if (cnt > 255u || i0 >= (1u << 24u)) {
                    return {};
                }
                B2SparseRowEntry ent{};
                ent.row_id      = rg;
                ent.esc_off_cnt = ((cnt & 0xFFu) << 24u) | (i0 & 0xFFFFFFu);
                ents.push_back(ent);
            }
        }
    }
    exp_off[E] = static_cast<uint32_t>(ents.size());
    const uint32_t num_nonempty = static_cast<uint32_t>(ents.size());
    if (ents.empty()) {
        B2SparseRowEntry dummy{};
        ents.push_back(dummy);
    }
    const uint32_t val_count = std::max<uint32_t>(1u, hdr.num_escapes);

    auto align64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
    const size_t bm_off  = align64(sizeof(B2SparseDirHeader));
    const size_t eo_off  = align64(bm_off + size_t(n_nt_words) * 4u);
    const size_t ent_off = align64(eo_off + exp_off.size() * 4u);
    const size_t val_off = align64(ent_off + ents.size() * sizeof(B2SparseRowEntry));
    const size_t tot     = align64(val_off + size_t(val_count) * 2u);

    std::vector<uint8_t> out(tot, 0u);
    B2SparseDirHeader sh{};
    sh.magic              = kP3B2SparseDirMagic;
    sh.num_experts        = E;
    sh.num_nt             = hdr.num_nt;
    sh.num_rows           = hdr.num_rows;
    sh.num_nonempty_rows  = num_nonempty;
    sh.num_escapes        = hdr.num_escapes;
    sh.nt_bitmap_byte_off = static_cast<uint32_t>(bm_off);
    sh.exp_off_byte_off   = static_cast<uint32_t>(eo_off);
    sh.row_ent_byte_off   = static_cast<uint32_t>(ent_off);
    sh.row_val_byte_off   = static_cast<uint32_t>(val_off);
    sh.total_bytes        = static_cast<uint32_t>(tot);

    std::memcpy(out.data(), &sh, sizeof(sh));
    std::memcpy(out.data() + bm_off, nt_bm, size_t(n_nt_words) * 4u);
    std::memcpy(out.data() + eo_off, exp_off.data(), exp_off.size() * 4u);
    std::memcpy(out.data() + ent_off, ents.data(), ents.size() * sizeof(B2SparseRowEntry));
    std::memcpy(out.data() + val_off, row_val, size_t(val_count) * 2u);
    return out;
}

} // namespace

MoeDispatcher::MoeDispatcher() = default;
MoeDispatcher::~MoeDispatcher() = default;

bool MoeDispatcher::init(id<MTLDevice> device, const std::string& metal41_root_dir, std::string& out_error) {
    @autoreleasepool {
        std::string full_src;
        if (!preprocess_metal_source(metal41_root_dir, full_src, out_error)) {
            return false;
        }

        NSError* err = nil;
        MTL4CompilerDescriptor* cdesc = [MTL4CompilerDescriptor new];
        id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:cdesc error:&err];
        if (!compiler) {
            out_error = err ? std::string([[err localizedDescription] UTF8String]) : "Failed to create MTL4Compiler";
            return false;
        }

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode        = MTLMathModeSafe;

        MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
        ldesc.source  = [NSString stringWithUTF8String:full_src.c_str()];
        ldesc.options = opts;

        id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:ldesc error:&err];
        if (!lib) {
            out_error = err ? std::string([[err localizedDescription] UTF8String]) : "MTL4 library compile failed";
            return false;
        }

        NSSet<NSString*>* lib_fns = [NSSet setWithArray:[lib functionNames]];
        auto make_pso = [&](const char* fn, id<MTLComputePipelineState> __strong & out_pso) -> bool {
            NSString* ns_fn = [NSString stringWithUTF8String:fn];
            if (![lib_fns containsObject:ns_fn]) {
                out_error = std::string("Missing Metal kernel function in p3 library: ") + fn;
                return false;
            }
            MTL4LibraryFunctionDescriptor* fd = [MTL4LibraryFunctionDescriptor new];
            fd.library = lib;
            fd.name    = ns_fn;
            MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
            pd.computeFunctionDescriptor = fd;
            pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            NSError* pe = nil;
            out_pso = [compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&pe];
            if (!out_pso) {
                out_error = std::string("PSO compile failed for ") + fn + ": "
                          + (pe ? std::string([[pe localizedDescription] UTF8String]) : "unknown");
                return false;
            }
            num_psos_++;
            num_psos_total_++;
            return true;
        };

        num_psos_ = 0u;
        num_psos_total_ = 0u;
        if (!make_pso("p3_moe_count_and_bucket_build", pso_count_bucket_))     return false;
        if (!make_pso("p3_moe_scatter_indices",        pso_scatter_))          return false;
        if (!make_pso("p3_moe_scatter_and_gather_x",   pso_scatter_gather_x_)) return false;
        if (!make_pso("p3_moe_combine_top6_vec",       pso_combine_))          return false;

        if (!make_pso("p3_b1_w13_c4",                  pso_b1_w13_[0]))    return false;
        if (!make_pso("p3_b1_w13_b2",                  pso_b1_w13_[1]))    return false;
        if (!make_pso("p3_b1_w2_c4_12sg",              pso_b1_w2_12sg_[0]))return false;
        if (!make_pso("p3_b1_w2_b2_12sg",              pso_b1_w2_12sg_[1]))return false;
        if (!make_pso("p3_b1_shared_w13_khalf",        pso_b1_sh_w13_))    return false;
        if (!make_pso("p3_b1_shared_w2_khalf_fused",   pso_b1_sh_w2_))     return false;
        if (!make_pso("p3_b1_final_add",               pso_b1_final_add_)) return false;

        const char* w13_names[5][kP3ActiveBuckets] = {
            {"p3_w13_mr4_c4",     "p3_w13_nax_c4_16",     "p3_w13_nax_c4_32",     "p3_w13_nax_c4_48",     "p3_w13_nax_c4_64",     "p3_w13_nax_c4_16_fast",     "p3_w13_mr1_c4"},
            {"p3_w13_mr4_b2",     "p3_w13_nax_b2_16",     "p3_w13_nax_b2_32",     "p3_w13_nax_b2_48",     "p3_w13_nax_b2_64",     "p3_w13_nax_b2_16_fast",     "p3_w13_mr1_b2"},
            {"p3_w13_mr4_c4_ext", "p3_w13_nax_c4_ext_16", "p3_w13_nax_c4_ext_32", "p3_w13_nax_c4_ext_48", "p3_w13_nax_c4_ext_64", "p3_w13_nax_c4_ext_16_fast", "p3_w13_mr1_c4_ext"},
            {"p3_w13_mr4_b2m2",   "p3_w13_nax_b2m2_16",   "p3_w13_nax_b2m2_32",   "p3_w13_nax_b2m2_48",   "p3_w13_nax_b2m2_64",   "p3_w13_nax_b2m2_16_fast",   "p3_w13_mr1_b2m2"},
            {"p3_w13_mr4_b1m2",   "p3_w13_nax_b1m2_16",   "p3_w13_nax_b1m2_32",   "p3_w13_nax_b1m2_48",   "p3_w13_nax_b1m2_64",   "p3_w13_nax_b1m2_16_fast",   "p3_w13_mr1_b1m2"},
        };
        const char* w2_names[5][kP3ActiveBuckets] = {
            {"p3_w2_mr4_c4",      "p3_w2_nax_c4_16",      "p3_w2_nax_c4_32",      "p3_w2_nax_c4_48",      "p3_w2_nax_c4_64",      "p3_w2_nax_c4_16_fast",      "p3_w2_mr1_c4"},
            {"p3_w2_mr4_b2",      "p3_w2_nax_b2_16",      "p3_w2_nax_b2_32",      "p3_w2_nax_b2_48",      "p3_w2_nax_b2_64",      "p3_w2_nax_b2_16_fast",      "p3_w2_mr1_b2"},
            {"p3_w2_mr4_c4_ext",  "p3_w2_nax_c4_ext_16",  "p3_w2_nax_c4_ext_32",  "p3_w2_nax_c4_ext_48",  "p3_w2_nax_c4_ext_64",  "p3_w2_nax_c4_ext_16_fast",  "p3_w2_mr1_c4_ext"},
            {"p3_w2_mr4_b2m2",    "p3_w2_nax_b2m2_16",    "p3_w2_nax_b2m2_32",    "p3_w2_nax_b2m2_48",    "p3_w2_nax_b2m2_64",    "p3_w2_nax_b2m2_16_fast",    "p3_w2_mr1_b2m2"},
            {"p3_w2_mr4_b1m2",    "p3_w2_nax_b1m2_16",    "p3_w2_nax_b1m2_32",    "p3_w2_nax_b1m2_48",    "p3_w2_nax_b1m2_64",    "p3_w2_nax_b1m2_16_fast",    "p3_w2_mr1_b1m2"},
        };
        const char* w13_fp32_names[5][kP3ActiveBuckets] = {
            {"p3_w13_mr4_c4_fp32",     "p3_w13_nax_c4_16_fp32",     "p3_w13_nax_c4_32_fp32",     "p3_w13_nax_c4_48_fp32",     "p3_w13_nax_c4_64_fp32",     "p3_w13_nax_c4_16_fast_fp32",     "p3_w13_mr1_c4_fp32"},
            {"p3_w13_mr4_b2_fp32",     "p3_w13_nax_b2_16_fp32",     "p3_w13_nax_b2_32_fp32",     "p3_w13_nax_b2_48_fp32",     "p3_w13_nax_b2_64_fp32",     "p3_w13_nax_b2_16_fast_fp32",     "p3_w13_mr1_b2_fp32"},
            {"p3_w13_mr4_c4_ext_fp32", "p3_w13_nax_c4_ext_16_fp32", "p3_w13_nax_c4_ext_32_fp32", "p3_w13_nax_c4_ext_48_fp32", "p3_w13_nax_c4_ext_64_fp32", "p3_w13_nax_c4_ext_16_fast_fp32", "p3_w13_mr1_c4_ext_fp32"},
            {"p3_w13_mr4_b2m2_fp32",   "p3_w13_nax_b2m2_16_fp32",   "p3_w13_nax_b2m2_32_fp32",   "p3_w13_nax_b2m2_48_fp32",   "p3_w13_nax_b2m2_64_fp32",   "p3_w13_nax_b2m2_16_fast_fp32",   "p3_w13_mr1_b2m2_fp32"},
            {"p3_w13_mr4_b1m2_fp32",   "p3_w13_nax_b1m2_16_fp32",   "p3_w13_nax_b1m2_32_fp32",   "p3_w13_nax_b1m2_48_fp32",   "p3_w13_nax_b1m2_64_fp32",   "p3_w13_nax_b1m2_16_fast_fp32",   "p3_w13_mr1_b1m2_fp32"},
        };
        const char* w2_fp32_names[5][kP3ActiveBuckets] = {
            {"p3_w2_mr4_c4_fp32",      "p3_w2_nax_c4_16_fp32",      "p3_w2_nax_c4_32_fp32",      "p3_w2_nax_c4_48_fp32",      "p3_w2_nax_c4_64_fp32",      "p3_w2_nax_c4_16_fast_fp32",      "p3_w2_mr1_c4_fp32"},
            {"p3_w2_mr4_b2_fp32",      "p3_w2_nax_b2_16_fp32",      "p3_w2_nax_b2_32_fp32",      "p3_w2_nax_b2_48_fp32",      "p3_w2_nax_b2_64_fp32",      "p3_w2_nax_b2_16_fast_fp32",      "p3_w2_mr1_b2_fp32"},
            {"p3_w2_mr4_c4_ext_fp32",  "p3_w2_nax_c4_ext_16_fp32",  "p3_w2_nax_c4_ext_32_fp32",  "p3_w2_nax_c4_ext_48_fp32",  "p3_w2_nax_c4_ext_64_fp32",  "p3_w2_nax_c4_ext_16_fast_fp32",  "p3_w2_mr1_c4_ext_fp32"},
            {"p3_w2_mr4_b2m2_fp32",    "p3_w2_nax_b2m2_16_fp32",    "p3_w2_nax_b2m2_32_fp32",    "p3_w2_nax_b2m2_48_fp32",    "p3_w2_nax_b2m2_64_fp32",    "p3_w2_nax_b2m2_16_fast_fp32",    "p3_w2_mr1_b2m2_fp32"},
            {"p3_w2_mr4_b1m2_fp32",    "p3_w2_nax_b1m2_16_fp32",    "p3_w2_nax_b1m2_32_fp32",    "p3_w2_nax_b1m2_48_fp32",    "p3_w2_nax_b1m2_64_fp32",    "p3_w2_nax_b1m2_16_fast_fp32",    "p3_w2_mr1_b1m2_fp32"},
        };
        const char* w2_atomic_names[5][kP3ActiveBuckets] = {
            {"p3_w2_mr4_c4_atomic",     "p3_w2_nax_c4_16_atomic",     "p3_w2_nax_c4_32_atomic",     "p3_w2_nax_c4_48_atomic",     "p3_w2_nax_c4_64_atomic",     "p3_w2_nax_c4_16_fast_atomic",     "p3_w2_mr1_c4_atomic"},
            {"p3_w2_mr4_b2_atomic",     "p3_w2_nax_b2_16_atomic",     "p3_w2_nax_b2_32_atomic",     "p3_w2_nax_b2_48_atomic",     "p3_w2_nax_b2_64_atomic",     "p3_w2_nax_b2_16_fast_atomic",     "p3_w2_mr1_b2_atomic"},
            {"p3_w2_mr4_c4_ext_atomic", "p3_w2_nax_c4_ext_16_atomic", "p3_w2_nax_c4_ext_32_atomic", "p3_w2_nax_c4_ext_48_atomic", "p3_w2_nax_c4_ext_64_atomic", "p3_w2_nax_c4_ext_16_fast_atomic", "p3_w2_mr1_c4_ext_atomic"},
            {"p3_w2_mr4_b2m2_atomic",   "p3_w2_nax_b2m2_16_atomic",   "p3_w2_nax_b2m2_32_atomic",   "p3_w2_nax_b2m2_48_atomic",   "p3_w2_nax_b2m2_64_atomic",   "p3_w2_nax_b2m2_16_fast_atomic",   "p3_w2_mr1_b2m2_atomic"},
            {"p3_w2_mr4_b1m2_atomic",   "p3_w2_nax_b1m2_16_atomic",   "p3_w2_nax_b1m2_32_atomic",   "p3_w2_nax_b1m2_48_atomic",   "p3_w2_nax_b1m2_64_atomic",   "p3_w2_nax_b1m2_16_fast_atomic",   "p3_w2_mr1_b1m2_atomic"},
        };
        for (int m = 0; m < 2; ++m) {
            for (int b = 0; b < 5; ++b) {
                if (!make_pso(w13_names[m][b], pso_w13_[m][b])) return false;
                if (!make_pso(w2_names[m][b],  pso_w2_[m][b]))  return false;
            }
        }
        const uint32_t prod_psos = num_psos_;
        // NP-4 buckets 5 (BM16_fast) & 6 (W13_mr1/W2_mr1) for C4 & B2
        for (int m = 0; m < 2; ++m) {
            for (uint32_t b = 5u; b < kP3ActiveBuckets; ++b) {
                if (!make_pso(w13_names[m][b], pso_w13_[m][b])) return false;
                if (!make_pso(w2_names[m][b],  pso_w2_[m][b]))  return false;
            }
        }
        // Extreme-scale C4 PSOs + RegBM_M2 (b2m2/b1m2) + 160-TG 6-SG W2 + FP32 verification PSOs
        if (!make_pso("p3_b1_w13_c4_ext",         pso_b1_w13_[2]))      return false;
        if (!make_pso("p3_b1_w13_b2m2",           pso_b1_w13_[3]))      return false;
        if (!make_pso("p3_b1_w13_b1m2",           pso_b1_w13_[4]))      return false;
        if (!make_pso("p3_b1_w2_c4_12sg_ext",     pso_b1_w2_12sg_[2]))  return false;
        if (!make_pso("p3_b1_w2_b2m2_12sg",       pso_b1_w2_12sg_[3]))  return false;
        if (!make_pso("p3_b1_w2_b1m2_12sg",       pso_b1_w2_12sg_[4]))  return false;
        if (!make_pso("p3_b1_w2_c4_6sg_160tg",    pso_b1_w2_160_[0]))   return false;
        if (!make_pso("p3_b1_w2_b2_6sg_160tg",    pso_b1_w2_160_[1]))   return false;
        if (!make_pso("p3_b1_w2_c4_6sg_160tg_ext",pso_b1_w2_160_[2]))   return false;
        if (!make_pso("p3_b1_w2_b2m2_6sg_160tg",  pso_b1_w2_160_[3]))   return false;
        if (!make_pso("p3_b1_w2_b1m2_6sg_160tg",  pso_b1_w2_160_[4]))   return false;
        for (int m = 2; m < 5; ++m) {
            for (uint32_t b = 0u; b < kP3ActiveBuckets; ++b) {
                if (!make_pso(w13_names[m][b], pso_w13_[m][b])) return false;
                if (!make_pso(w2_names[m][b],  pso_w2_[m][b]))  return false;
            }
        }
        if (!make_pso("p3_moe_direct_m16_build",  pso_direct_m16_build_)) return false;
        if (!make_pso("p3_w13_nax_b2_64_rf2x",    pso_w13_b2_64_rf2x_))   return false;
        if (!make_pso("p3_w2_nax_b2_64_rf2x",     pso_w2_b2_64_rf2x_))    return false;
        if (!make_pso("p3_moe_scatter_hq",        pso_scatter_hq_))       return false;
        if (!make_pso("p3_moe_poison_inv",        pso_poison_inv_))     return false;
        if (!make_pso("p3_moe_unsort_w13_fp32",   pso_unsort_w13_fp32_))return false;
        if (!make_pso("p3_moe_combine_top6_fp32", pso_combine_fp32_))   return false;
        for (int m = 0; m < 5; ++m) {
            for (uint32_t b = 0u; b < kP3ActiveBuckets; ++b) {
                if (!make_pso(w13_fp32_names[m][b], pso_w13_fp32_[m][b])) return false;
                if (!make_pso(w2_fp32_names[m][b],  pso_w2_fp32_[m][b]))  return false;
                if (!make_pso(w2_atomic_names[m][b], pso_w2_atomic_[m][b])) return false;
            }
        }
        if (!make_pso("p3_tb3_q3_g64_unpack_tile_bf16", pso_tb3_q3_unpack_))      return false;
        if (!make_pso("p3_tb3_q3_g64_nax_w13",          pso_tb3_q3_nax_w13_))     return false;
        if (!make_pso("p3_tb3_q3_g64_nax_w2",           pso_tb3_q3_nax_w2_))      return false;
        if (!make_pso("p3_tb3_q3_g64_scatter_all_x",    pso_tb3_q3_scatter_all_)) return false;
        if (!make_pso("p3_tb3_q3_g64_build_m16_tiles",  pso_tb3_q3_build_tiles_)) return false;
        if (!make_pso("p3_tb3_q3_g64_w13_grouped",      pso_tb3_q3_w13_grouped_)) return false;
        if (!make_pso("p3_tb3_q3_g64_w2_grouped",       pso_tb3_q3_w2_grouped_))  return false;
        if (!make_pso("p3_moe_atomic_zero_band", pso_atomic_zero_band_)) return false;
        if (!make_pso("p3_moe_atomic_cast_band", pso_atomic_cast_band_)) return false;

        // UP6-P3: base_nt (mode=5) & base_r (mode=6) PSOs + padded BK=64 warp-coalesced remap + SLC thrash
        if (!make_pso("p3_b1_w13_b2_basent",          pso_b1_w13_[5]))     return false;
        if (!make_pso("p3_b1_w13_b2_baser",           pso_b1_w13_[6]))     return false;
        if (!make_pso("p3_b1_w2_b2_12sg_basent",      pso_b1_w2_12sg_[5])) return false;
        if (!make_pso("p3_b1_w2_b2_12sg_baser",       pso_b1_w2_12sg_[6])) return false;
        if (!make_pso("p3_b1_w2_b2_6sg_160tg_basent", pso_b1_w2_160_[5]))  return false;
        if (!make_pso("p3_b1_w2_b2_6sg_160tg_baser",  pso_b1_w2_160_[6]))  return false;
        const char* w13_base_names[2][5] = {
            {"p3_w13_mr4_b2_basent", "p3_w13_nax_b2_basent_16", "p3_w13_nax_b2_basent_32", "p3_w13_nax_b2_basent_48", "p3_w13_nax_b2_basent_64"},
            {"p3_w13_mr4_b2_baser",  "p3_w13_nax_b2_baser_16",  "p3_w13_nax_b2_baser_32",  "p3_w13_nax_b2_baser_48",  "p3_w13_nax_b2_baser_64"},
        };
        const char* w2_base_names[2][5] = {
            {"p3_w2_mr4_b2_basent", "p3_w2_nax_b2_basent_16", "p3_w2_nax_b2_basent_32", "p3_w2_nax_b2_basent_48", "p3_w2_nax_b2_basent_64"},
            {"p3_w2_mr4_b2_baser",  "p3_w2_nax_b2_baser_16",  "p3_w2_nax_b2_baser_32",  "p3_w2_nax_b2_baser_48",  "p3_w2_nax_b2_baser_64"},
        };
        const char* w13_base_fp32_names[2][5] = {
            {"p3_w13_mr4_b2_basent_fp32", "p3_w13_nax_b2_basent_16_fp32", "p3_w13_nax_b2_basent_32_fp32", "p3_w13_nax_b2_basent_48_fp32", "p3_w13_nax_b2_basent_64_fp32"},
            {"p3_w13_mr4_b2_baser_fp32",  "p3_w13_nax_b2_baser_16_fp32",  "p3_w13_nax_b2_baser_32_fp32",  "p3_w13_nax_b2_baser_48_fp32",  "p3_w13_nax_b2_baser_64_fp32"},
        };
        const char* w2_base_fp32_names[2][5] = {
            {"p3_w2_mr4_b2_basent_fp32", "p3_w2_nax_b2_basent_16_fp32", "p3_w2_nax_b2_basent_32_fp32", "p3_w2_nax_b2_basent_48_fp32", "p3_w2_nax_b2_basent_64_fp32"},
            {"p3_w2_mr4_b2_baser_fp32",  "p3_w2_nax_b2_baser_16_fp32",  "p3_w2_nax_b2_baser_32_fp32",  "p3_w2_nax_b2_baser_48_fp32",  "p3_w2_nax_b2_baser_64_fp32"},
        };
        for (int k = 0; k < 2; ++k) {
            for (int b = 0; b < 5; ++b) {
                if (!make_pso(w13_base_names[k][b],      pso_w13_[5 + k][b]))      return false;
                if (!make_pso(w2_base_names[k][b],       pso_w2_[5 + k][b]))       return false;
                if (!make_pso(w13_base_fp32_names[k][b], pso_w13_fp32_[5 + k][b])) return false;
                if (!make_pso(w2_base_fp32_names[k][b],  pso_w2_fp32_[5 + k][b]))  return false;
            }
        }
        const char* b2_pad_tags[3] = {"b2", "b2_basent", "b2_baser"};
        const char* pad_vals[3]    = {"66", "68", "72"};
        const char* pad_bm_strs[3] = {"32", "48", "64"};
        for (int bm_m = 0; bm_m < 3; ++bm_m) {
            for (int pi = 0; pi < 3; ++pi) {
                for (int bi = 0; bi < 3; ++bi) {
                    const std::string n13 = std::string("p3_w13_nax_") + b2_pad_tags[bm_m] + "_" + pad_bm_strs[bi] + "_pad" + pad_vals[pi];
                    const std::string n2  = std::string("p3_w2_nax_")  + b2_pad_tags[bm_m] + "_" + pad_bm_strs[bi] + "_pad" + pad_vals[pi];
                    if (!make_pso(n13.c_str(), pso_w13_pad_[bm_m][pi][bi])) return false;
                    if (!make_pso(n2.c_str(),  pso_w2_pad_[bm_m][pi][bi]))  return false;
                }
            }
        }
        if (!make_pso("p3_bench_slc_thrash_ro",    pso_slc_thrash_ro_))    return false;
        if (!make_pso("p3_bench_slc_thrash_dirty", pso_slc_thrash_dirty_)) return false;

        // UP6-TB3: MXFP8 y_sorted waiver W2 PSOs
        const char* w2_mxfp8_names[3][5] = {
            {"p3_w2_mr4_c4_mxfp8",     "p3_w2_nax_c4_16_mxfp8",     "p3_w2_nax_c4_32_mxfp8",     "p3_w2_nax_c4_48_mxfp8",     "p3_w2_nax_c4_64_mxfp8"},
            {"p3_w2_mr4_b2_mxfp8",     "p3_w2_nax_b2_16_mxfp8",     "p3_w2_nax_b2_32_mxfp8",     "p3_w2_nax_b2_48_mxfp8",     "p3_w2_nax_b2_64_mxfp8"},
            {"p3_w2_mr4_c4_ext_mxfp8", "p3_w2_nax_c4_ext_16_mxfp8", "p3_w2_nax_c4_ext_32_mxfp8", "p3_w2_nax_c4_ext_48_mxfp8", "p3_w2_nax_c4_ext_64_mxfp8"},
        };
        for (int m = 0; m < 3; ++m) {
            for (int b = 0; b < 5; ++b) {
                if (!make_pso(w2_mxfp8_names[m][b], pso_w2_mxfp8_[m][b])) return false;
            }
        }

        // UP6-P4 K-outer W2 + base_nt_1b + 14K2 PSOs
        if (!make_pso("p3_b1_w2_kouter_160tg_6sg_fused",       pso_p4_b1_160tg_[0]))    return false;
        if (!make_pso("p3_b1_w2_kouter_160tg_6sg_fused_optin", pso_p4_b1_160tg_[1]))    return false;
        if (!make_pso("p3_b1_w2_kouter_20_1cl_120tg",          pso_p4_b1_120tg_[0]))    return false;
        if (!make_pso("p3_b1_w2_kouter_20_1cl_120tg_optin",    pso_p4_b1_120tg_[1]))    return false;
        if (!make_pso("p3_b1_w2_kouter_reduce_bf16",           pso_p4_b1_reduce_bf16_)) return false;
        if (!make_pso("p3_moe_count_and_bucket_build_p4",      pso_p4_count_bucket_))   return false;
        if (!make_pso("p3_w2_kouter_14k2_m2_b2",               pso_p4_w2_m2_[0]))       return false;
        if (!make_pso("p3_w2_kouter_14k2_m2_b2_optin",         pso_p4_w2_m2_[1]))       return false;
        const char* p4_w2_nax_names[4] = {
            "p3_w2_kouter_nax_16", "p3_w2_kouter_nax_32", "p3_w2_kouter_nax_48", "p3_w2_kouter_nax_64"
        };
        const char* p4_w2_nax_fp32_names[4] = {
            "p3_w2_kouter_nax_16_fp32", "p3_w2_kouter_nax_32_fp32", "p3_w2_kouter_nax_48_fp32", "p3_w2_kouter_nax_64_fp32"
        };
        const char* p4_w13_split_names[4] = {
            "p3_w13_split_nax_b2_16", "p3_w13_split_nax_b2_32", "p3_w13_split_nax_b2_48", "p3_w13_split_nax_b2_64"
        };
        for (int b = 0; b < 4; ++b) {
            if (!make_pso(p4_w2_nax_names[b],      pso_p4_w2_nax_[b]))       return false;
            if (!make_pso(p4_w2_nax_fp32_names[b], pso_p4_w2_nax_fp32_[b]))  return false;
            if (!make_pso(p4_w13_split_names[b],   pso_p4_w13_split_b2_[b])) return false;
        }
        if (!make_pso("p3_w2_kouter_active_k_po_d2_4", pso_p4_active_k_)) return false;

        // UP6-TB2 Track B Opt-In PSOs
        if (!make_pso("p3_b1_w13_tb2_p11_shuffle",          pso_b1_w13_tb2_p11_[0]))    return false;
        if (!make_pso("p3_b1_w13_tb2_p11_h2lut",            pso_b1_w13_tb2_p11_[1]))    return false;
        if (!make_pso("p3_b1_w2_tb2_p11_shuffle_6sg_160tg", pso_b1_w2_tb2_p11_160_[0])) return false;
        if (!make_pso("p3_b1_w2_tb2_p11_h2lut_6sg_160tg",   pso_b1_w2_tb2_p11_160_[1])) return false;
        if (!make_pso("p3_b1_w13_tb2_p12_60cl",             pso_b1_w13_tb2_p12_))       return false;
        if (!make_pso("p3_b1_w2_tb2_p12_60cl_6sg_160tg",    pso_b1_w2_tb2_p12_160_))    return false;
        if (!make_pso("p3_w13_mr4_tb2_p11_shuffle",         pso_w13_mr4_tb2_p11_[0]))   return false;
        if (!make_pso("p3_w13_mr4_tb2_p11_h2lut",           pso_w13_mr4_tb2_p11_[1]))   return false;
        if (!make_pso("p3_w2_mr4_tb2_p11_shuffle",          pso_w2_mr4_tb2_p11_[0]))    return false;
        if (!make_pso("p3_w2_mr4_tb2_p11_h2lut",            pso_w2_mr4_tb2_p11_[1]))    return false;
        if (!make_pso("p3_w13_mr4_tb2_p12_60cl",            pso_w13_mr4_tb2_p12_))      return false;
        if (!make_pso("p3_w2_mr4_tb2_p12_60cl",             pso_w2_mr4_tb2_p12_))       return false;

        // UP2-P01: Full-K shared B=1 & 320-TG / 640-TG routed W2 B=1 PSOs
        if (!make_pso("p3_b1_shared_w13_fullk_288tg", pso_b1_sh_w13_fullk_)) return false;
        if (!make_pso("p3_b1_shared_w2_fullk_160tg",  pso_b1_sh_w2_fullk_))  return false;
        if (!make_pso("p3_b1_w2_c4_320tg",            pso_b1_w2_320_[0]))    return false;
        if (!make_pso("p3_b1_w2_b2_320tg",            pso_b1_w2_320_[1]))    return false;
        if (!make_pso("p3_b1_w2_c4_320tg_ext",        pso_b1_w2_320_[2]))    return false;
        if (!make_pso("p3_b1_w2_c4_640tg",            pso_b1_w2_640_[0]))    return false;
        if (!make_pso("p3_b1_w2_b2_640tg",            pso_b1_w2_640_[1]))    return false;
        if (!make_pso("p3_b1_w2_c4_640tg_ext",        pso_b1_w2_640_[2]))    return false;

        // UP2-P02 & UP2-P03: MR2, Persistent W2, 32-TG hist/scan_scatter, BM8, tail64_nsg8, 2x(BN=64), bf4, bf16xi8, mHC combine
        if (!make_pso("p3_moe_hist_32tg_counts32",                 pso_hist_32tg_))             return false;
        if (!make_pso("p3_moe_scan_scatter_gather_x_32tg",         pso_scan_scatter_32tg_))     return false;
        if (!make_pso("p3_moe_combine_top6_mhc_post_only",         pso_combine_mhc_post_only_)) return false;
        if (!make_pso("p3_moe_combine_top6_mhc_norm_only_batched", pso_combine_mhc_norm_only_)) return false;
        const char* m3_tags[3] = {"c4", "b2", "c4_ext"};
        const char* bm32_64[3] = {"32", "48", "64"};
        for (int m = 0; m < 3; ++m) {
            if (!make_pso((std::string("p3_w13_mr2_") + m3_tags[m]).c_str(),              pso_w13_mr2_[m]))             return false;
            if (!make_pso((std::string("p3_w2_mr2_") + m3_tags[m]).c_str(),               pso_w2_mr2_[m]))              return false;
            if (!make_pso((std::string("p3_w2_persist_mr1_only_") + m3_tags[m]).c_str(),  pso_w2_persist_mr1_[m]))      return false;
            if (!make_pso((std::string("p3_w2_persist_mixed_c4_") + m3_tags[m]).c_str(),  pso_w2_persist_mixed_c4_[m])) return false;
            if (!make_pso((std::string("p3_w2_persist_mixed_c8_") + m3_tags[m]).c_str(),  pso_w2_persist_mixed_c8_[m])) return false;
            if (!make_pso((std::string("p3_w13_nax_") + m3_tags[m] + "_8_bk32").c_str(),  pso_w13_bm8_bk32_[m]))        return false;
            if (!make_pso((std::string("p3_w2_nax_")  + m3_tags[m] + "_8_bk32").c_str(),  pso_w2_bm8_bk32_[m]))         return false;
            if (!make_pso((std::string("p3_w13_nax_") + m3_tags[m] + "_8_bk64").c_str(),  pso_w13_bm8_bk64_[m]))        return false;
            if (!make_pso((std::string("p3_w2_nax_")  + m3_tags[m] + "_8_bk64").c_str(),  pso_w2_bm8_bk64_[m]))         return false;
            if (!make_pso((std::string("p3_w13_nax_") + m3_tags[m] + "_64_tail64_nsg8").c_str(), pso_w13_tail64_nsg8_[m])) return false;
            if (!make_pso((std::string("p3_w2_nax_")  + m3_tags[m] + "_64_tail64_nsg8").c_str(), pso_w2_tail64_nsg8_[m]))  return false;
            if (!make_pso((std::string("p3_w13_nax_") + m3_tags[m] + "_32_bk32").c_str(), pso_w13_bm32_bk32_[m]))       return false;
            if (!make_pso((std::string("p3_w2_nax_")  + m3_tags[m] + "_32_bk32").c_str(), pso_w2_bm32_bk32_[m]))        return false;
            for (int k = 0; k < 3; ++k) {
                if (!make_pso((std::string("p3_w13_nax_") + m3_tags[m] + "_" + bm32_64[k] + "_2bn64").c_str(), pso_w13_2bn64_[m][k])) return false;
                if (!make_pso((std::string("p3_w2_nax_")  + m3_tags[m] + "_" + bm32_64[k] + "_2bn64").c_str(), pso_w2_2bn64_[m][k]))  return false;
                if (!make_pso((std::string("p3_w13_nax_") + m3_tags[m] + "_" + bm32_64[k] + "_bf4").c_str(),   pso_w13_bf4_[m][k]))   return false;
                if (!make_pso((std::string("p3_w2_nax_")  + m3_tags[m] + "_" + bm32_64[k] + "_bf4").c_str(),   pso_w2_bf4_[m][k]))    return false;
            }
        }
        for (int k = 0; k < 3; ++k) {
            if (!make_pso((std::string("p3_w13_b2_bf16_i8_") + bm32_64[k]).c_str(),              pso_w13_bf16_i8_[k]))         return false;
            if (!make_pso((std::string("p3_w2_b2_bf16_i8_")  + bm32_64[k]).c_str(),              pso_w2_bf16_i8_[k]))          return false;
            if (!make_pso((std::string("p3_w2_b2_bf16_i8_")  + bm32_64[k] + "_bfstage").c_str(), pso_w2_bf16_i8_bfstage_[k]))  return false;
        }
        fallback_ext_args_buf_ = [device newBufferWithLength:sizeof(P3MoeExtArgs) options:MTLResourceStorageModeShared];
        if (!fallback_ext_args_buf_) {
            out_error = "Failed to allocate fallback P3MoeExtArgs buffer";
            return false;
        }
        std::memset(fallback_ext_args_buf_.contents, 0, sizeof(P3MoeExtArgs));

        // UP1-P06/P07/P08/P10/P12: HyTiS W13, Direct-X W13, B2->i8 TGMem, D4-3/SoA, Coop
        if (!make_pso("p3_moe_count_and_bucket_build_coop", pso_count_bucket_coop_)) return false;
        if (!make_pso("p3_moe_ring_doorbell",               pso_ring_doorbell_))     return false;
        if (!make_pso("p3_d43_verify_lane_map",             pso_d43_verify_map_))    return false;
        const char* bm16_64[4] = {"16", "32", "48", "64"};
        for (int m = 0; m < 3; ++m) {
            for (int bi = 0; bi < 4; ++bi) {
                if (!make_pso((std::string("p3_w13_hytis_bulk_") + m3_tags[m] + "_" + bm16_64[bi]).c_str(), pso_w13_hytis_bulk_[m][bi])) return false;
            }
            if (!make_pso((std::string("p3_w13_hytis_res_") + m3_tags[m]).c_str(),               pso_w13_hytis_res_[m])) return false;
            if (!make_pso((std::string("p3_w13_nax_") + m3_tags[m] + "_16_dx").c_str(),          pso_w13_dx_[m][0]))     return false;
            if (!make_pso((std::string("p3_w13_nax_") + m3_tags[m] + "_32_dx").c_str(),          pso_w13_dx_[m][1]))     return false;
            if (!make_pso((std::string("p3_w13_nax_") + m3_tags[m] + "_64_d43").c_str(),         pso_w13_d43_[m]))       return false;
            if (!make_pso((std::string("p3_w13_nax_") + m3_tags[m] + "_64_d43_soa").c_str(),     pso_w13_d43_soa_[m]))   return false;
            if (!make_pso((std::string("p3_w2_nax_")  + m3_tags[m] + "_64_optc_soa").c_str(),    pso_w2_optc_soa_[m]))   return false;
        }
        for (int bi = 0; bi < 4; ++bi) {
            if (!make_pso((std::string("p3_w13_nax_b2_i8_") + bm16_64[bi]).c_str(), pso_w13_b2_i8_[bi + 1])) return false;
            if (!make_pso((std::string("p3_w2_nax_b2_i8_")  + bm16_64[bi]).c_str(), pso_w2_b2_i8_[bi + 1]))  return false;
        }
        const char* b2_i8_env = std::getenv("OMLX_V41_P3_B2_TGMEM_I8");
        use_b2_tgmem_i8_ = (b2_i8_env != nullptr && b2_i8_env[0] == '1' && b2_i8_env[1] == '\0');

        // UP3-P8: B2-folded g64+BF16 (+ opt-in g128+BF16) INT8 NAX PSOs
        num_int8_psos_ = 0u;
        const uint32_t before_i8 = num_psos_total_;
        if (!make_pso("p3_int8_stage_a_g64_bf16",  pso_i8_stage_a_g64_))  return false;
        if (!make_pso("p3_int8_stage_a_g128_bf16", pso_i8_stage_a_g128_)) return false;
        const char* i8_suf[4] = {"_b1", "_b2", "_b3", ""};
        for (int bi = 0; bi < 4; ++bi) {
            if (!make_pso((std::string("p3_w13_int8_b2_g64bf16_bk64_nsg8")      + i8_suf[bi]).c_str(), pso_i8_w13_bk64_[bi]))     return false;
            if (!make_pso((std::string("p3_w2_int8_b2_g64bf16_bk64_nsg8")       + i8_suf[bi]).c_str(), pso_i8_w2_bk64_[bi]))      return false;
            if (!make_pso((std::string("p3_w13_int8_b2_g64bf16_bk32_tga_nsg8")  + i8_suf[bi]).c_str(), pso_i8_w13_bk32_tga_[bi])) return false;
            if (!make_pso((std::string("p3_w2_int8_b2_g64bf16_bk32_tga_nsg8")   + i8_suf[bi]).c_str(), pso_i8_w2_bk32_tga_[bi]))  return false;
            if (!make_pso((std::string("p3_w13_int8_b2_g128bf16_bk64_nsg8")     + i8_suf[bi]).c_str(), pso_i8_w13_g128_[bi]))     return false;
            if (!make_pso((std::string("p3_w2_int8_b2_g128bf16_bk64_nsg8")      + i8_suf[bi]).c_str(), pso_i8_w2_g128_[bi]))      return false;
        }
        if (!make_pso("p3_w13_int8_b2_g64bf16_mreuse2_bm128_nsg8", pso_i8_w13_mreuse2_)) return false;
        if (!make_pso("p3_w13_mr4_int8_b2_g64bf16",                pso_i8_w13_mr4_))     return false;
        if (!make_pso("p3_w2_mr4_int8_b2_g64bf16",                 pso_i8_w2_mr4_))      return false;
        num_int8_psos_ = num_psos_total_ - before_i8;

        num_psos_ = prod_psos; // Report exact 31 core production PSOs
        return true;
    }
}

void MoeDispatcher::encode_b1(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    uint64_t x_gpu,
    uint64_t chosen_gpu,
    uint64_t rw_gpu,
    uint64_t out_gpu,
    bool run_shared_concurrent,
    float swiglu_limit,
    uint32_t topk,
    uint32_t num_experts) const
{
    const int mode_w13 = resolve_mode_w13(layer);
    const int mode_w2  = resolve_mode_w2(layer);
    const uint32_t tk = (topk > 0u) ? topk : kTopK;

    P3B1DispatchArgs args{};
    args.x_ptr            = x_gpu;
    args.w13_tiles_ptr    = layer.w13_moe_tiles;
    args.w2_tiles_ptr     = layer.w2_moe_tiles;
    args.w13_b2_csr_ptr   = layer.w13_b2_delta_csr;
    args.w2_b2_csr_ptr    = layer.w2_b2_delta_csr;
    args.chosen_ptr       = chosen_gpu;
    args.rw_ptr           = rw_gpu;
    args.hq_ptr           = scratch.hq_gpu;
    args.out_routed_ptr   = scratch.b1_out_routed_gpu;
    args.shared_w1_w      = layer.shared_w1_w;
    args.shared_w3_w      = layer.shared_w3_w;
    args.shared_w2_w      = layer.shared_w2_w;
    args.shared_w1_s2d    = layer.shared_w1_s2d;
    args.shared_w3_s2d    = layer.shared_w3_s2d;
    args.shared_w2_s2d    = layer.shared_w2_s2d;
    args.sh_part_g_ptr    = scratch.b1_sh_part_g_gpu;
    args.sh_part_u_ptr    = scratch.b1_sh_part_u_gpu;
    args.sh_w2_part_ptr   = scratch.b1_sh_w2_part_gpu;
    args.out_ptr          = out_gpu;
    args.c4_exp_base      = pack_layer_c4_base(layer, tk);
    args.has_shared       = run_shared_concurrent ? 1u : 0u;
    args.swiglu_limit     = swiglu_limit;
    args.num_experts      = num_experts;
    args.scale_mode_w13   = v41_resolve_layer_moe_scale_mode_w13(layer);
    args.scale_mode_w2    = v41_resolve_layer_moe_scale_mode_w2(layer);
    args.w13_base_tbl_ptr   = v41_layer_w13_base_tbl(layer);
    args.w2_base_tbl_ptr    = v41_layer_w2_base_tbl(layer);
    args.hq_active_mask_ptr = scratch.hq_active_mask_gpu;
    args.flags              = (scratch.hq_active_mask_gpu != 0ull) ? kP3FlagHqActiveMask : 0u;
    const uint8_t m13 = v41_resolve_layer_moe_scale_mode_w13(layer);
    const uint8_t m2  = v41_resolve_layer_moe_scale_mode_w2(layer);
    const int lut_idx = tb2_p11_h2_lut_enabled_ ? 1 : 0;
    if (tb2_p11_h2_lut_enabled_) args.flags |= kP3FlagTb2P11H2Lut;
    if (m13 == kMoeScaleP12_11b && m2 != kMoeScaleP12_11b) args.flags |= kP3FlagTb2P12MidW13;
    id<MTLComputePipelineState> w13_pso =
        (m13 == kMoeScaleP11_7b)  ? pso_b1_w13_tb2_p11_[lut_idx] :
        (m13 == kMoeScaleP12_11b) ? pso_b1_w13_tb2_p12_ :
                                    pso_b1_w13_[mode_w13];

    std::memcpy(scratch.dispatch_args_cpu, &args, sizeof(args));

    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [arg_table setAddress:(scratch.hq_active_mask_gpu != 0ull ? scratch.hq_active_mask_gpu : scratch.dispatch_args_gpu) atIndex:1];
    [enc setArgumentTable:arg_table];

    // Phase 1: Routed W13 (72*topk TGs) CONCURRENT with Coalesced K-halved Shared W13 (576 TGs) — ZERO inter-op barrier!
    [enc setComputePipelineState:w13_pso];
    [enc dispatchThreadgroups:MTLSizeMake(kC4W13Nt, tk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (run_shared_concurrent) {
        [enc setComputePipelineState:pso_b1_sh_w13_];
        [enc dispatchThreadgroups:MTLSizeMake(kMoeInter / 8u, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    encode_dispatch_barrier(enc);

    // Phase 2: Routed W2+Combine (160 TGs) CONCURRENT with Coalesced Fused-SwiGLU Shared W2 (1280 TGs)
    if (m2 == kMoeScaleP11_7b || m2 == kMoeScaleP12_11b) {
        id<MTLComputePipelineState> w2_pso =
            (m2 == kMoeScaleP11_7b) ? pso_b1_w2_tb2_p11_160_[lut_idx] : pso_b1_w2_tb2_p12_160_;
        [enc setComputePipelineState:w2_pso];
        [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(tk * 32u, 1, 1)];
    } else {
        [enc setComputePipelineState:pso_b1_w2_12sg_[mode_w2]];
        [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(tk * 64u, 1, 1)];
    }
    if (run_shared_concurrent) {
        [enc setComputePipelineState:pso_b1_sh_w2_];
        [enc dispatchThreadgroups:MTLSizeMake(kDim / 8u, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_dispatch_barrier(enc);

        [enc setComputePipelineState:pso_b1_final_add_];
        [enc dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void MoeDispatcher::prepare_b1_args(
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    uint64_t x_gpu,
    uint64_t chosen_gpu,
    uint64_t rw_gpu,
    uint64_t out_gpu,
    uint32_t has_shared_mode,
    float swiglu_limit,
    uint32_t topk,
    uint32_t num_experts) const
{
    const uint32_t tk = (topk > 0u) ? topk : kTopK;
    P3B1DispatchArgs args{};
    args.x_ptr          = x_gpu;
    args.w13_tiles_ptr  = layer.w13_moe_tiles;
    args.w2_tiles_ptr   = layer.w2_moe_tiles;
    args.w13_b2_csr_ptr = layer.w13_b2_delta_csr;
    args.w2_b2_csr_ptr  = layer.w2_b2_delta_csr;
    args.chosen_ptr     = chosen_gpu;
    args.rw_ptr         = rw_gpu;
    args.hq_ptr         = scratch.hq_gpu;
    args.out_routed_ptr = scratch.b1_out_routed_gpu;
    args.shared_w1_w    = layer.shared_w1_w;
    args.shared_w3_w    = layer.shared_w3_w;
    args.shared_w2_w    = layer.shared_w2_w;
    args.shared_w1_s2d  = layer.shared_w1_s2d;
    args.shared_w3_s2d  = layer.shared_w3_s2d;
    args.shared_w2_s2d  = layer.shared_w2_s2d;
    args.sh_part_g_ptr  = scratch.b1_sh_part_g_gpu;
    args.sh_part_u_ptr  = scratch.b1_sh_part_u_gpu;
    args.sh_w2_part_ptr = scratch.b1_sh_w2_part_gpu;
    args.out_ptr        = out_gpu;
    args.c4_exp_base      = pack_layer_c4_base(layer, tk);
    args.has_shared       = has_shared_mode;
    args.swiglu_limit     = swiglu_limit;
    args.num_experts      = num_experts;
    args.scale_mode_w13   = v41_resolve_layer_moe_scale_mode_w13(layer);
    args.scale_mode_w2    = v41_resolve_layer_moe_scale_mode_w2(layer);
    args.w13_base_tbl_ptr   = v41_layer_w13_base_tbl(layer);
    args.w2_base_tbl_ptr    = v41_layer_w2_base_tbl(layer);
    args.hq_active_mask_ptr = scratch.hq_active_mask_gpu;
    args.flags              = (scratch.hq_active_mask_gpu != 0ull) ? kP3FlagHqActiveMask : 0u;
    if (tb2_p11_h2_lut_enabled_) args.flags |= kP3FlagTb2P11H2Lut;
    if (args.scale_mode_w13 == kMoeScaleP12_11b && args.scale_mode_w2 != kMoeScaleP12_11b) {
        args.flags |= kP3FlagTb2P12MidW13;
    }
    std::memcpy(scratch.dispatch_args_cpu, &args, sizeof(args));
}

void MoeDispatcher::encode_b1_shared_w13(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const MoeScratchAddrs& scratch) const
{
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_b1_sh_w13_];
    [enc dispatchThreadgroups:MTLSizeMake(kMoeInter / 8u, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void MoeDispatcher::encode_b1_shared_w2(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const MoeScratchAddrs& scratch) const
{
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_b1_sh_w2_];
    [enc dispatchThreadgroups:MTLSizeMake(kDim / 8u, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void MoeDispatcher::encode_b1_shared_w13_fullk_288tg(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const MoeScratchAddrs& scratch) const
{
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_b1_sh_w13_fullk_];
    [enc dispatchThreadgroups:MTLSizeMake(kMoeInter / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void MoeDispatcher::encode_b1_shared_w2_fullk_160tg(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const MoeScratchAddrs& scratch) const
{
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_b1_sh_w2_fullk_];
    [enc dispatchThreadgroups:MTLSizeMake(kDim / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void MoeDispatcher::encode_b1_routed_fused_add(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    uint32_t topk) const
{
    const int mode_w13 = resolve_mode_w13(layer);
    const int mode_w2  = resolve_mode_w2(layer);
    const uint8_t m13  = v41_resolve_layer_moe_scale_mode_w13(layer);
    const uint8_t m2   = v41_resolve_layer_moe_scale_mode_w2(layer);
    const int lut_idx  = tb2_p11_h2_lut_enabled_ ? 1 : 0;
    const uint32_t tk = (topk > 0u) ? topk : kTopK;
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [arg_table setAddress:(scratch.hq_active_mask_gpu != 0ull ? scratch.hq_active_mask_gpu : scratch.dispatch_args_gpu) atIndex:1];
    [enc setArgumentTable:arg_table];
    id<MTLComputePipelineState> w13_pso =
        (m13 == kMoeScaleP11_7b)  ? pso_b1_w13_tb2_p11_[lut_idx] :
        (m13 == kMoeScaleP12_11b) ? pso_b1_w13_tb2_p12_ :
                                    pso_b1_w13_[mode_w13];
    [enc setComputePipelineState:w13_pso];
    [enc dispatchThreadgroups:MTLSizeMake(kC4W13Nt, tk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_dispatch_barrier(enc);

    if (m2 == kMoeScaleP11_7b || m2 == kMoeScaleP12_11b) {
        id<MTLComputePipelineState> w2_pso =
            (m2 == kMoeScaleP11_7b) ? pso_b1_w2_tb2_p11_160_[lut_idx] : pso_b1_w2_tb2_p12_160_;
        [enc setComputePipelineState:w2_pso];
        [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(tk * 32u, 1, 1)];
    } else {
        [enc setComputePipelineState:pso_b1_w2_12sg_[mode_w2]];
        [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(tk * 64u, 1, 1)];
    }
}

void MoeDispatcher::encode_b1_w13_only(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    uint32_t topk) const
{
    const int mode_w13 = resolve_mode_w13(layer);
    const uint8_t m13  = v41_resolve_layer_moe_scale_mode_w13(layer);
    const int lut_idx  = tb2_p11_h2_lut_enabled_ ? 1 : 0;
    const uint32_t tk = (topk > 0u) ? topk : kTopK;
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [arg_table setAddress:(scratch.hq_active_mask_gpu != 0ull ? scratch.hq_active_mask_gpu : scratch.dispatch_args_gpu) atIndex:1];
    [enc setArgumentTable:arg_table];
    id<MTLComputePipelineState> w13_pso =
        (m13 == kMoeScaleP11_7b)  ? pso_b1_w13_tb2_p11_[lut_idx] :
        (m13 == kMoeScaleP12_11b) ? pso_b1_w13_tb2_p12_ :
                                    pso_b1_w13_[mode_w13];
    [enc setComputePipelineState:w13_pso];
    [enc dispatchThreadgroups:MTLSizeMake(kC4W13Nt, tk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void MoeDispatcher::encode_b1_w2_160tg_6sg_fused_add(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    uint32_t topk) const
{
    const int mode_w2 = resolve_mode_w2(layer);
    const uint8_t m2  = v41_resolve_layer_moe_scale_mode_w2(layer);
    const int lut_idx = tb2_p11_h2_lut_enabled_ ? 1 : 0;
    const uint32_t tk = (topk > 0u) ? topk : kTopK;
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    id<MTLComputePipelineState> w2_pso =
        (m2 == kMoeScaleP11_7b)  ? pso_b1_w2_tb2_p11_160_[lut_idx] :
        (m2 == kMoeScaleP12_11b) ? pso_b1_w2_tb2_p12_160_ :
                                   pso_b1_w2_160_[mode_w2];
    [enc setComputePipelineState:w2_pso];
    [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(tk * 32u, 1, 1)];
}

void MoeDispatcher::encode_b1_w2_320tg_fused_add(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    uint32_t topk) const
{
    const int mode_w2 = resolve_mode_w2(layer);
    const uint32_t tk = (topk > 0u) ? topk : kTopK;
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    if (mode_w2 >= 0 && mode_w2 < 3) {
        [enc setComputePipelineState:pso_b1_w2_320_[mode_w2]];
        [enc dispatchThreadgroups:MTLSizeMake(320, 1, 1) threadsPerThreadgroup:MTLSizeMake(tk * 32u, 1, 1)];
    } else {
        [enc setComputePipelineState:pso_b1_w2_160_[mode_w2]];
        [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(tk * 32u, 1, 1)];
    }
}

void MoeDispatcher::encode_b1_w2_640tg_fused_add(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    uint32_t topk) const
{
    const int mode_w2 = resolve_mode_w2(layer);
    const uint32_t tk = (topk > 0u) ? topk : kTopK;
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    if (mode_w2 >= 0 && mode_w2 < 3) {
        [enc setComputePipelineState:pso_b1_w2_640_[mode_w2]];
        [enc dispatchThreadgroups:MTLSizeMake(640, 1, 1) threadsPerThreadgroup:MTLSizeMake(tk * 32u, 1, 1)];
    } else {
        [enc setComputePipelineState:pso_b1_w2_160_[mode_w2]];
        [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(tk * 32u, 1, 1)];
    }
}

void MoeDispatcher::encode_kouter_b1(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    const MoeSparsePtrs& sparse_ptrs,
    const MoeSparseConfig& cfg,
    uint64_t x_gpu,
    uint64_t chosen_gpu,
    uint64_t rw_gpu,
    uint64_t out_gpu,
    uint32_t has_shared_mode,
    float swiglu_limit,
    uint32_t topk,
    uint32_t num_experts) const
{
    if (!v41_p4_layer_allows_kouter(layer.layer_idx) ||
        sparse_ptrs.w2_kouter_tiles == 0ull ||
        sparse_ptrs.w2_kouter_scales == 0ull ||
        cfg.sparse_ptrs_gpu == 0ull ||
        cfg.sparse_ptrs_cpu == nullptr) {
        if (layer.moe_scale_mode == kMoeScaleB2KOuter14K2 || layer.w2_moe_tiles == 0ull) {
            std::fprintf(stderr,
                         "[v41/p3] fail-closed: encode_kouter_b1 fallback missing N-outer w2_moe_tiles (layer=%u mode=%u)\n",
                         layer.layer_idx, static_cast<unsigned>(layer.moe_scale_mode));
            return;
        }
        if (has_shared_mode == 2u || has_shared_mode == 3u) {
            prepare_b1_args(layer, scratch, x_gpu, chosen_gpu, rw_gpu, out_gpu,
                            has_shared_mode, swiglu_limit, topk, num_experts);
            encode_b1_w13_only(enc, arg_table, layer, scratch, topk);
            encode_dispatch_barrier(enc);
            encode_b1_w2_160tg_6sg_fused_add(enc, arg_table, layer, scratch, topk);
        } else {
            encode_b1(enc, arg_table, layer, scratch, x_gpu, chosen_gpu, rw_gpu, out_gpu,
                      has_shared_mode != 0u, swiglu_limit, topk, num_experts);
        }
        return;
    }

    const int mode = resolve_mode_w13(layer);
    const uint32_t tk = std::min<uint32_t>((topk > 0u) ? topk : kTopK, kTopK);
    const bool allow_skip = cfg.opt_in_moe_w32_skip && (cfg.tau_layer > 0.0f);
    const int skip_idx = allow_skip ? 1 : 0;

    P3B1DispatchArgs args{};
    args.x_ptr          = x_gpu;
    args.w13_tiles_ptr  = layer.w13_moe_tiles;
    args.w2_tiles_ptr   = layer.w2_moe_tiles;
    args.w13_b2_csr_ptr = layer.w13_b2_delta_csr;
    args.w2_b2_csr_ptr  = layer.w2_b2_delta_csr;
    args.chosen_ptr     = chosen_gpu;
    args.rw_ptr         = rw_gpu;
    args.hq_ptr         = scratch.hq_gpu;
    args.out_routed_ptr = scratch.b1_out_routed_gpu;
    args.shared_w1_w    = layer.shared_w1_w;
    args.shared_w3_w    = layer.shared_w3_w;
    args.shared_w2_w    = layer.shared_w2_w;
    args.shared_w1_s2d  = layer.shared_w1_s2d;
    args.shared_w3_s2d  = layer.shared_w3_s2d;
    args.shared_w2_s2d  = layer.shared_w2_s2d;
    args.sh_part_g_ptr  = scratch.b1_sh_part_g_gpu;
    args.sh_part_u_ptr  = scratch.b1_sh_part_u_gpu;
    args.sh_w2_part_ptr = scratch.b1_sh_w2_part_gpu;
    args.out_ptr        = out_gpu;
    args.c4_exp_base    = pack_layer_c4_base(layer, tk);
    args.has_shared     = has_shared_mode;
    args.swiglu_limit   = swiglu_limit;
    args.num_experts    = num_experts;
    std::memcpy(scratch.dispatch_args_cpu, &args, sizeof(args));

    MoeSparsePtrs sp = sparse_ptrs;
    sp.tau_layer = allow_skip ? cfg.tau_layer : 0.0f;
    sp.sparse_flags &= ~(kP4SparseFlagOptInW32Skip | kP4SparseFlagTier0HqZero);
    if (cfg.tier0_hq_zero) sp.sparse_flags |= kP4SparseFlagTier0HqZero;
    if (allow_skip) sp.sparse_flags |= kP4SparseFlagOptInW32Skip;
    sp.sparse_flags |= kP4SparseFlagW2_14K2;
    if (sp.w2_base_nt_1b_ptr != 0ull || sp.w2_14k2_dir_ptr != 0ull) {
        sp.sparse_flags |= kP4SparseFlagW2BaseNt1b;
    }
    sp.n_split_mode = cfg.n_split_mode;
    sp.m_cap_max = std::min(cfg.m_cap_max, kP4MCapHardMax);
    std::memcpy(cfg.sparse_ptrs_cpu, &sp, sizeof(sp));

    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [arg_table setAddress:cfg.sparse_ptrs_gpu atIndex:1];
    [enc setArgumentTable:arg_table];

    [enc setComputePipelineState:pso_b1_w13_[mode]];
    [enc dispatchThreadgroups:MTLSizeMake(kC4W13Nt, tk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_dispatch_barrier(enc);

    if (cfg.n_split_mode == kP4NSplit20_1CL_120tg && sp.b1_partials_ptr != 0ull) {
        [enc setComputePipelineState:pso_p4_b1_120tg_[skip_idx]];
        [enc dispatchThreadgroups:MTLSizeMake(20, tk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_dispatch_barrier(enc);
        [enc setComputePipelineState:pso_p4_b1_reduce_bf16_];
        [enc dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:pso_p4_b1_160tg_[skip_idx]];
        [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(tk * 32u, 1, 1)];
    }
}

void MoeDispatcher::encode_kouter_batched(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    const MoeSparsePtrs& sparse_ptrs,
    const MoeSparseConfig& cfg,
    uint32_t B,
    uint32_t num_experts,
    uint64_t x_gpu,
    uint64_t topk_ids_gpu,
    uint64_t topk_weights_gpu,
    uint64_t out_gpu,
    uint64_t shared_out_gpu,
    float swiglu_limit,
    uint32_t topk) const
{
    // Preserve L0..L2 & L38..L39 (tau_l == 0) in live N-outer B2!
    if (!v41_p4_layer_allows_kouter(layer.layer_idx) ||
        sparse_ptrs.w2_kouter_tiles == 0ull ||
        sparse_ptrs.w2_kouter_scales == 0ull ||
        cfg.sparse_ptrs_gpu == 0ull ||
        cfg.sparse_ptrs_cpu == nullptr) {
        if (layer.moe_scale_mode == kMoeScaleB2KOuter14K2 || layer.w2_moe_tiles == 0ull) {
            std::fprintf(stderr,
                         "[v41/p3] fail-closed: encode_kouter_batched fallback missing N-outer w2_moe_tiles (layer=%u mode=%u)\n",
                         layer.layer_idx, static_cast<unsigned>(layer.moe_scale_mode));
            return;
        }
        encode_batched(enc, arg_table, layer, scratch, B, num_experts,
                       x_gpu, topk_ids_gpu, topk_weights_gpu, out_gpu,
                       shared_out_gpu, swiglu_limit, false, topk);
        return;
    }

    const int mode = resolve_mode_w13(layer);
    const uint32_t tk = (topk > 0u) ? topk : kTopK;
    const uint32_t M_slots = B * tk;
    const bool allow_skip = cfg.opt_in_moe_w32_skip && (cfg.tau_layer > 0.0f);
    const int skip_idx = allow_skip ? 1 : 0;
    const uint32_t m_cap = std::min(cfg.m_cap_max, kP4MCapHardMax);

    P3MoeDispatchArgs args{};
    args.x_ptr              = x_gpu;
    args.x_sorted_ptr       = scratch.x_sorted_gpu;
    args.w13_tiles_ptr      = layer.w13_moe_tiles;
    args.w2_tiles_ptr       = layer.w2_moe_tiles;
    args.w13_b2_csr_ptr     = layer.w13_b2_delta_csr;
    args.w2_b2_csr_ptr      = layer.w2_b2_delta_csr;
    args.topk_ids_ptr       = topk_ids_gpu;
    args.topk_weights_ptr   = topk_weights_gpu;
    args.expert_counts_ptr  = scratch.expert_counts_gpu;
    args.expert_offsets_ptr = scratch.expert_offsets_gpu;
    args.expert_cursor_ptr  = scratch.expert_cursor_gpu;
    args.tok_sorted_ptr     = scratch.tok_sorted_gpu;
    args.rw_sorted_ptr      = scratch.rw_sorted_gpu;
    args.inv_order_ptr      = scratch.inv_order_gpu;
    args.tiles_bucket_ptr   = scratch.tiles_bucket_gpu;
    args.indirect_args_ptr  = scratch.indirect_args_gpu;
    args.hq_ptr             = scratch.hq_gpu;
    args.y_sorted_ptr       = scratch.y_sorted_gpu;
    args.out_ptr            = out_gpu;
    args.shared_out_ptr     = shared_out_gpu;
    args.B                  = B;
    args.M_slots            = M_slots;
    args.M_slots_padded     = M_slots + 64u;
    args.bucket_tile_stride = kP3MaxTilesPerBucket;
    args.c4_exp_base        = pack_layer_c4_base(layer, tk);
    args.num_experts        = num_experts;
    args.flags              = (shared_out_gpu != 0ull) ? kP3FlagAddSharedOut : 0u;
    args.swiglu_limit       = swiglu_limit;
    std::memcpy(scratch.dispatch_args_cpu, &args, sizeof(args));

    MoeSparsePtrs sp = sparse_ptrs;
    sp.tau_layer = allow_skip ? cfg.tau_layer : 0.0f;
    sp.sparse_flags &= ~(kP4SparseFlagOptInW32Skip | kP4SparseFlagTier0HqZero | kP4SparseFlagMLe2Only | kP4SparseFlagMLe1Only);
    if (cfg.tier0_hq_zero) sp.sparse_flags |= kP4SparseFlagTier0HqZero;
    if (allow_skip) sp.sparse_flags |= kP4SparseFlagOptInW32Skip;
    sp.sparse_flags |= kP4SparseFlagW2_14K2;
    if (sp.w2_base_nt_1b_ptr != 0ull || sp.w2_14k2_dir_ptr != 0ull) {
        sp.sparse_flags |= kP4SparseFlagW2BaseNt1b;
    }
    if (m_cap == 1u) sp.sparse_flags |= kP4SparseFlagMLe1Only;
    else if (m_cap == 2u) sp.sparse_flags |= kP4SparseFlagMLe2Only;
    sp.m_cap_max = m_cap;
    std::memcpy(cfg.sparse_ptrs_cpu, &sp, sizeof(sp));

    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [arg_table setAddress:cfg.sparse_ptrs_gpu atIndex:1];
    [enc setArgumentTable:arg_table];

    // 1. M_cap(beta) bucket builder: m_e in {1..m_cap<=2} -> bucket 0; ALL m_e >= 3 -> dense NAX buckets 1..4!
    [enc setComputePipelineState:pso_p4_count_bucket_];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
    encode_dispatch_barrier(enc);

    // 2. Scatter indices + gather X -> X_sorted
    [enc setComputePipelineState:pso_scatter_gather_x_];
    [enc dispatchThreadgroups:MTLSizeMake(M_slots, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_dispatch_barrier(enc);

    // 3. W13 dense (or optional dual-ptr exec_w13_split_nax with W1 BK=512 = 65 exact CLs!)
    const bool use_split_w13 = cfg.use_split_w13_nax &&
                               (sp.w1_tiles_split != 0ull) &&
                               (sp.w3_tiles_split != 0ull) &&
                               (sp.w3_scales_split != 0ull);
    for (int b = 4; b >= 0; --b) {
        const uint64_t ind_addr = scratch.indirect_args_gpu + uint64_t(b) * 12ull;
        if (b == 0) {
            [enc setComputePipelineState:pso_w13_[mode][0]];
            [enc dispatchThreadgroupsWithIndirectBuffer:ind_addr threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:(use_split_w13 ? pso_p4_w13_split_b2_[b - 1] : pso_w13_[mode][b])];
            [enc dispatchThreadgroupsWithIndirectBuffer:ind_addr threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
    encode_dispatch_barrier(enc);

    // Optional PO-D2-4 active-k index compaction when caller provides w2_kouter_active_k_ptr.
    if (sp.w2_kouter_active_k_ptr != 0ull && pso_p4_active_k_ != nil) {
        [enc setComputePipelineState:pso_p4_active_k_];
        [enc dispatchThreadgroups:MTLSizeMake(M_slots, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_dispatch_barrier(enc);
    }

    // 4. W2 K-outer:
    //   - Bucket 0 (m_e in {1,2}): single-pass die-proof 20-TG (128 B CL/row) sparse K-outer W2!
    //   - Buckets 1..4 (m_e >= 3): legal (64,128,32,8) K-outer W2 NAX (256 thr, <= 32 KiB TGMem, 0 B spill)!
    for (int b = 4; b >= 1; --b) {
        const uint64_t ind_addr = scratch.indirect_args_gpu + uint64_t(kP3W2IndBase + uint32_t(b)) * 12ull;
        [enc setComputePipelineState:pso_p4_w2_nax_[b - 1]];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_addr threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (m_cap > 0u) {
        const uint64_t ind_addr = scratch.indirect_args_gpu + uint64_t(kP3W2IndBase) * 12ull;
        [enc setComputePipelineState:pso_p4_w2_m2_[skip_idx]];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_addr threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    encode_dispatch_barrier(enc);

    // 5. Vectorized deterministic top-K combine
    [enc setComputePipelineState:pso_combine_];
    [enc dispatchThreadgroups:MTLSizeMake((B * 1280u + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void MoeDispatcher::encode_batched(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    uint32_t B,
    uint32_t num_experts,
    uint64_t x_gpu,
    uint64_t topk_ids_gpu,
    uint64_t topk_weights_gpu,
    uint64_t out_gpu,
    uint64_t shared_out_gpu,
    float swiglu_limit,
    bool poison_inv,
    uint32_t topk,
    bool allow_direct_m16,
    bool unique_topk_per_tok,
    bool opt_in_nondet_moe_combine,
    uint32_t forced_atomic_bands,
    bool force_nax_no_mr4,
    uint32_t pad_bk_w,
    bool mxfp8_y_sorted_waiver) const
{
    encode_batched_with_shared_w2(
        enc, arg_table, layer, scratch,
        B, num_experts,
        x_gpu, topk_ids_gpu, topk_weights_gpu,
        out_gpu, shared_out_gpu,
        nullptr,
        swiglu_limit, poison_inv, topk, allow_direct_m16, unique_topk_per_tok,
        opt_in_nondet_moe_combine, forced_atomic_bands, force_nax_no_mr4,
        pad_bk_w, nullptr, mxfp8_y_sorted_waiver);
}

uint32_t MoeDispatcher::encode_batched_with_shared_w2(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    uint32_t B,
    uint32_t num_experts,
    uint64_t x_gpu,
    uint64_t topk_ids_gpu,
    uint64_t topk_weights_gpu,
    uint64_t out_gpu,
    uint64_t shared_out_gpu,
    const std::function<void(id<MTL4ComputeCommandEncoder>)>& emit_shared_w2_fn,
    float swiglu_limit,
    bool poison_inv,
    uint32_t topk,
    bool allow_direct_m16,
    bool unique_topk_per_tok,
    bool opt_in_nondet_moe_combine,
    uint32_t forced_atomic_bands,
    bool force_nax_no_mr4,
    uint32_t pad_bk_w,
    const std::function<void(id<MTL4ComputeCommandEncoder>)>& emit_post_w2_fused_combine_fn,
    bool mxfp8_y_sorted_waiver) const
{
    uint32_t routed_dispatches = 0u;
    const int mode_w13 = resolve_mode_w13(layer);
    const int mode_w2  = resolve_mode_w2(layer);
    const int pad_idx  = pad_bk_to_idx(pad_bk_w);
    const int b2_pad_m13 = mode_to_b2_pad_idx(mode_w13);
    const int b2_pad_m2  = mode_to_b2_pad_idx(mode_w2);
    const uint8_t m13 = v41_resolve_layer_moe_scale_mode_w13(layer);
    const uint8_t m2  = v41_resolve_layer_moe_scale_mode_w2(layer);
    const bool is_tb2_w13 = (m13 == kMoeScaleP11_7b || m13 == kMoeScaleP12_11b);
    const bool is_tb2_w2  = (m2 == kMoeScaleP11_7b || m2 == kMoeScaleP12_11b);
    const int lut_idx = tb2_p11_h2_lut_enabled_ ? 1 : 0;
    const bool has_base_tbl_mode = (mode_w13 >= 5 || mode_w2 >= 5);
    const uint32_t tk = (topk > 0u) ? topk : kTopK;
    const uint32_t M_slots = B * tk;
    // Modes 5/6 (b2_basent/b2_baser) only define buckets 0..4 (no BM16_fast/MR1/atomic), so force NAX buckets 1..4 safely.
    const bool eff_force_nax_no_mr4 = force_nax_no_mr4 || has_base_tbl_mode;
    // NP-5: force_nax_no_mr4 disables direct_m16 (MR4 path) and routes c<=4 to BM16 NAX!
    const bool use_direct_m16 = !eff_force_nax_no_mr4 && allow_direct_m16 && (B <= 16u) && (M_slots <= 96u);
    if ((is_tb2_w13 || is_tb2_w2) && !use_direct_m16) {
        std::fprintf(stderr,
            "UP6-TB2 error: P11-7b/P12-11b currently supports B<=16 (M<=96) MR4/B=1 decode only (got B=%u, M_slots=%u)\n",
            B, M_slots);
        return 0u;
    }
    uint32_t dispatches_emitted = 0u;

    // TB-4 strictly opt-in (OFF by default): resolve N-band count (B_n=1 for M<=1024, B_n=2 for M<=4096, B_n=4 for M<=8192).
    const uint32_t atomic_bands =
        (forced_atomic_bands == 1u || forced_atomic_bands == 2u || forced_atomic_bands == 4u)
            ? forced_atomic_bands
            : p3_select_atomic_w2_num_bands(B);
    const uint32_t band_nt = kC4W2_64Nt / atomic_bands;
    const size_t band_fp32_bytes = size_t(B) * size_t(band_nt) * 64u * sizeof(float);
    const size_t y_sorted_cap_bytes = size_t(M_slots + 64u) * size_t(kDim) * sizeof(uint16_t);
    const bool use_atomic_w2 = opt_in_nondet_moe_combine
        && !has_base_tbl_mode
        && !mxfp8_y_sorted_waiver
        && (B >= 2u)
        && (tk >= 2u)
        && (B <= kMaxPrefillChunk)
        && (scratch.dispatch_args_cpu != nullptr)
        && (scratch.dispatch_args_slots >= atomic_bands)
        && (band_fp32_bytes <= y_sorted_cap_bytes);

    // UP6-P6 strict guard: fused post-W2 kSharedW2 + Combine requires B >= 512 && !direct_m16 && !use_atomic_w2.
    const bool use_fused_post_w2_combine =
        (emit_post_w2_fused_combine_fn != nullptr) && !use_atomic_w2 && !use_direct_m16 && (B >= 512u);
    if (emit_post_w2_fused_combine_fn != nullptr && !use_fused_post_w2_combine) {
        std::fprintf(stderr,
            "[UP6-P6] ERROR: emit_post_w2_fused_combine_fn ignored for B=%u (requires B>=512 && !direct_m16 && !atomic_w2)\n",
            B);
    }

    // UP2-P3 optional side-channel (active only when caller populates ext_args_gpu/ext_args_cpu and !use_atomic_w2)
    const bool has_ext = !use_atomic_w2 && !has_base_tbl_mode &&
        (scratch.ext_args_gpu != 0ull && scratch.ext_args_cpu != nullptr);
    const bool has_ext_tiles = has_ext && (scratch.ext_tiles_gpu != 0ull && scratch.ext_ind_gpu != 0ull);
    P3MoeExtArgs ext{};
    if (has_ext) {
        ext.counts_32_ptr     = scratch.counts_32_gpu;
        ext.ext_tiles_ptr     = scratch.ext_tiles_gpu;
        ext.ext_ind_ptr       = scratch.ext_ind_gpu;
        ext.h_old_ptr         = scratch.mhc_h_old_gpu;
        ext.post_in_ptr       = scratch.mhc_post_in_gpu;
        ext.comb_in_ptr       = scratch.mhc_comb_in_gpu;
        ext.h_new_ptr         = scratch.mhc_h_new_gpu;
        ext.pre_in_ptr        = scratch.mhc_pre_in_gpu;
        ext.norm_w_ptr        = scratch.mhc_norm_w_gpu;
        ext.x_out_ptr         = scratch.mhc_x_out_gpu;
        ext.xq_out_ptr        = scratch.mhc_xq_out_gpu;
        ext.norm_partial_ptr  = 0ull;
        ext.ext_flags         = scratch.ext_flags;
        if (has_ext_tiles && !use_direct_m16) {
            const bool wants_1x_override =
                ((scratch.ext_flags & (kP3ExtFlagUseBf16I8Nax | kP3ExtFlagUseD3Bf4 | kP3ExtFlagUseBm32Bk32)) != 0u);
            ext.ext_flags |= kP3ExtFlagEnableBm8 | kP3ExtFlagEnableBm64Tail64;
            if (!wants_1x_override) {
                ext.ext_flags |= kP3ExtFlagEnable2Bn64;
            }
        }
        if (scratch.counts_32_gpu != 0ull && B >= 17u) {
            ext.ext_flags |= kP3ExtFlagZeroCounts32;
        }
        ext.ext_tile_stride   = kP3MaxTilesPerBucket;
        ext.two_bn64_min_nt_b = (scratch.two_bn64_min_nt_b > 0u) ? scratch.two_bn64_min_nt_b : kP3TwoBn64MinNtBDefault;
        ext.norm_eps          = scratch.mhc_norm_eps;
        ext.mhc_flags         = scratch.mhc_flags;
        std::memcpy(scratch.ext_args_cpu, &ext, sizeof(ext));
    }

    const uint32_t base_flags =
        ((shared_out_gpu != 0ull) ? kP3FlagAddSharedOut : 0u)
        | (use_direct_m16 ? kP3FlagDirectM16 : 0u)
        | (eff_force_nax_no_mr4 ? kP3FlagForceNaxNoMr4 : 0u)
        | ((scratch.hq_active_mask_gpu != 0ull) ? kP3FlagHqActiveMask : 0u)
        | (mxfp8_y_sorted_waiver ? kP3FlagMxfp8YSortedWaiver : 0u)
        | (tb2_p11_h2_lut_enabled_ ? kP3FlagTb2P11H2Lut : 0u);

    P3MoeDispatchArgs args{};
    args.x_ptr              = x_gpu;
    args.x_sorted_ptr       = scratch.x_sorted_gpu;
    args.w13_tiles_ptr      = layer.w13_moe_tiles;
    args.w2_tiles_ptr       = layer.w2_moe_tiles;
    args.w13_b2_csr_ptr     = layer.w13_b2_delta_csr;
    args.w2_b2_csr_ptr      = layer.w2_b2_delta_csr;
    args.topk_ids_ptr       = topk_ids_gpu;
    args.topk_weights_ptr   = topk_weights_gpu;
    args.expert_counts_ptr  = scratch.expert_counts_gpu;
    args.expert_offsets_ptr = scratch.expert_offsets_gpu;
    args.expert_cursor_ptr  = scratch.expert_cursor_gpu;
    args.tok_sorted_ptr     = scratch.tok_sorted_gpu;
    args.rw_sorted_ptr      = scratch.rw_sorted_gpu;
    args.inv_order_ptr      = scratch.inv_order_gpu;
    args.tiles_bucket_ptr   = scratch.tiles_bucket_gpu;
    args.indirect_args_ptr  = scratch.indirect_args_gpu;
    args.hq_ptr             = scratch.hq_gpu;
    args.y_sorted_ptr       = scratch.y_sorted_gpu;
    args.out_ptr            = out_gpu;
    args.shared_out_ptr     = shared_out_gpu;
    args.B                  = B;
    args.M_slots            = M_slots;
    args.M_slots_padded     = M_slots + 64u;
    args.bucket_tile_stride = kP3MaxTilesPerBucket;
    args.c4_exp_base        = pack_layer_c4_base(layer, tk, scratch.b2_flags_ext);
    args.num_experts        = num_experts;
    args.flags              = use_atomic_w2
        ? p3_pack_atomic_band_flags(base_flags, 0u, band_nt, atomic_bands > 1u)
        : base_flags;
    args.swiglu_limit       = swiglu_limit;
    args.w13_base_tbl_ptr   = v41_layer_w13_base_tbl(layer);
    args.w2_base_tbl_ptr    = v41_layer_w2_base_tbl(layer);
    args.hq_active_mask_ptr = scratch.hq_active_mask_gpu;
    args.scale_mode_w13     = m13;
    args.scale_mode_w2      = m2;
    args.pad_bk_w           = (pad_idx >= 0) ? pad_bk_w : 64u;

    if (use_atomic_w2) {
        auto* dst_base = static_cast<uint8_t*>(scratch.dispatch_args_cpu);
        for (uint32_t band = 0u; band < atomic_bands; ++band) {
            P3MoeDispatchArgs band_args = args;
            band_args.flags = p3_pack_atomic_band_flags(
                base_flags,
                band * band_nt,
                band_nt,
                (band + 1u) < atomic_bands);
            std::memcpy(dst_base + size_t(band) * sizeof(P3MoeDispatchArgs), &band_args, sizeof(P3MoeDispatchArgs));
        }
    } else {
        std::memcpy(scratch.dispatch_args_cpu, &args, sizeof(args));
    }

    auto bind_args = [&]() {
        [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
        const uint64_t buf1 = has_ext
            ? scratch.ext_args_gpu
            : (fallback_ext_args_buf_ ? fallback_ext_args_buf_.gpuAddress : scratch.dispatch_args_gpu);
        [arg_table setAddress:buf1 atIndex:1];
        [enc setArgumentTable:arg_table];
    };
    bind_args();

    auto emit_combine = [&]() {
        if (use_fused_post_w2_combine) {
            emit_post_w2_fused_combine_fn(enc);
            bind_args();
            return;
        }
        const bool fuse_mhc_post = has_ext &&
            (ext.h_old_ptr != 0ull && ext.post_in_ptr != 0ull && ext.comb_in_ptr != 0ull && ext.h_new_ptr != 0ull);
        const bool fuse_mhc_norm = fuse_mhc_post &&
            (ext.pre_in_ptr != 0ull && ext.norm_w_ptr != 0ull && (ext.mhc_flags & 3u) != 0u);
        if (fuse_mhc_norm && pso_combine_mhc_norm_only_ != nil) {
            [enc setComputePipelineState:pso_combine_mhc_norm_only_];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (fuse_mhc_post && pso_combine_mhc_post_only_ != nil) {
            [enc setComputePipelineState:pso_combine_mhc_post_only_];
            [enc dispatchThreadgroups:MTLSizeMake((B * 1280u + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_combine_];
            [enc dispatchThreadgroups:MTLSizeMake((B * 1280u + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        dispatches_emitted += 1u;
    };

    if (poison_inv) {
        [enc setComputePipelineState:pso_poison_inv_];
        [enc dispatchThreadgroups:MTLSizeMake((M_slots + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        dispatches_emitted += 1u;
        encode_dispatch_barrier(enc);
    }

    // NP-7 (RT1-D2-19): Route B2_rf2x_naive strictly to B2 (mode==1) at M >= 8192 burst (pruned at M=4096!).
    const int mode = (mode_w13 == mode_w2) ? mode_w13 : -1;
    const bool use_b2_rf2x_m8k = (mode == 1 && B >= 8192u && pad_idx < 0 && !mxfp8_y_sorted_waiver &&
        !has_ext && pso_w13_b2_64_rf2x_ != nil && pso_w2_b2_64_rf2x_ != nil);
    static const char* dx_env    = std::getenv("OMLX_V41_P3_DIRECT_X");
    static const char* hytis_env = std::getenv("OMLX_V41_P3_HYTIS");
    const bool use_dx_bm32  = (dx_env != nullptr && dx_env[0] == '1' && dx_env[1] == '\0') && (mode_w13 < 3) && (pad_idx < 0);
    const bool use_hytis_w13_env = (hytis_env != nullptr && hytis_env[0] == '1' && hytis_env[1] == '\0');
    const bool use_w13_b2_i8 = (mode_w13 == 1 && use_b2_tgmem_i8_ && pad_idx < 0);
    const bool use_w2_b2_i8  = (mode_w2 == 1 && use_b2_tgmem_i8_ && pad_idx < 0 && !mxfp8_y_sorted_waiver);

    auto pick_w13_pso = [&](uint32_t b) -> id<MTLComputePipelineState> {
        if (b >= kP3ActiveBuckets) return nil;
        if (b == kP3BucketMr4 && is_tb2_w13) {
            return (m13 == kMoeScaleP11_7b) ? pso_w13_mr4_tb2_p11_[lut_idx] : pso_w13_mr4_tb2_p12_;
        }
        if (pad_idx >= 0 && b >= kP3BucketBm32 && b <= kP3BucketBm64 && b2_pad_m13 >= 0) {
            return pso_w13_pad_[b2_pad_m13][pad_idx][b - kP3BucketBm32];
        }
        if (has_ext && mode_w13 < 3 && b >= kP3BucketBm32 && b <= kP3BucketBm64) {
            const uint32_t k = b - kP3BucketBm32;
            if ((ext.ext_flags & kP3ExtFlagUseBf16I8Nax) != 0u && mode_w13 == 1 && pso_w13_bf16_i8_[k] != nil) {
                return pso_w13_bf16_i8_[k];
            }
            if ((ext.ext_flags & kP3ExtFlagUseD3Bf4) != 0u && pso_w13_bf4_[mode_w13][k] != nil) {
                return pso_w13_bf4_[mode_w13][k];
            }
            if (b == kP3BucketBm32 && (ext.ext_flags & kP3ExtFlagUseBm32Bk32) != 0u && pso_w13_bm32_bk32_[mode_w13] != nil) {
                return pso_w13_bm32_bk32_[mode_w13];
            }
        }
        if (use_w13_b2_i8 && b >= 1u && b <= 4u && pso_w13_b2_i8_[b] != nil) {
            return pso_w13_b2_i8_[b];
        }
        if (use_dx_bm32 && (b == 1u || b == 2u) && pso_w13_dx_[mode_w13][b - 1u] != nil) {
            return pso_w13_dx_[mode_w13][b - 1u];
        }
        if (b == 4u && use_b2_rf2x_m8k) {
            return pso_w13_b2_64_rf2x_;
        }
        return pso_w13_[mode_w13][b];
    };

    auto pick_w2_pso = [&](uint32_t b) -> id<MTLComputePipelineState> {
        if (b >= kP3ActiveBuckets) return nil;
        if (b == kP3BucketMr4 && is_tb2_w2) {
            return (m2 == kMoeScaleP11_7b) ? pso_w2_mr4_tb2_p11_[lut_idx] : pso_w2_mr4_tb2_p12_;
        }
        if (mxfp8_y_sorted_waiver && mode_w2 < 3 && b <= 4u && pso_w2_mxfp8_[mode_w2][b] != nil) {
            return pso_w2_mxfp8_[mode_w2][b];
        }
        if (pad_idx >= 0 && b >= kP3BucketBm32 && b <= kP3BucketBm64 && b2_pad_m2 >= 0) {
            return pso_w2_pad_[b2_pad_m2][pad_idx][b - kP3BucketBm32];
        }
        if (has_ext && mode_w2 < 3 && b >= kP3BucketBm32 && b <= kP3BucketBm64) {
            const uint32_t k = b - kP3BucketBm32;
            if ((ext.ext_flags & kP3ExtFlagUseBf16I8Nax) != 0u && mode_w2 == 1) {
                const bool use_bfs = (ext.ext_flags & kP3ExtFlagUseBf16I8BfStage) != 0u;
                id<MTLComputePipelineState> cand = use_bfs ? pso_w2_bf16_i8_bfstage_[k] : pso_w2_bf16_i8_[k];
                if (cand != nil) return cand;
            }
            if ((ext.ext_flags & kP3ExtFlagUseD3Bf4) != 0u && pso_w2_bf4_[mode_w2][k] != nil) {
                return pso_w2_bf4_[mode_w2][k];
            }
            if (b == kP3BucketBm32 && (ext.ext_flags & kP3ExtFlagUseBm32Bk32) != 0u && pso_w2_bm32_bk32_[mode_w2] != nil) {
                return pso_w2_bm32_bk32_[mode_w2];
            }
        }
        if (use_w2_b2_i8 && b >= 1u && b <= 4u && pso_w2_b2_i8_[b] != nil) {
            return pso_w2_b2_i8_[b];
        }
        if (b == 4u && use_b2_rf2x_m8k) {
            return pso_w2_b2_64_rf2x_;
        }
        return pso_w2_[mode_w2][b];
    };

    auto dispatch_w13_bucket = [&](uint32_t b) {
        id<MTLComputePipelineState> w13_pso = pick_w13_pso(b);
        if (!w13_pso) return;
        const uint64_t ind_addr = scratch.indirect_args_gpu + uint64_t(b) * 12ull;
        const NSUInteger tg_thr = (b == kP3BucketMr4 || b == kP3BucketBm16Fast || b == kP3BucketDirectM16) ? 256u : 128u;
        [enc setComputePipelineState:w13_pso];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_addr threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
        routed_dispatches += 1u;
        dispatches_emitted += 1u;
    };
    auto dispatch_w2_bucket = [&](uint32_t b) {
        id<MTLComputePipelineState> w2_pso = pick_w2_pso(b);
        if (!w2_pso) return;
        const uint64_t ind_addr = scratch.indirect_args_gpu + uint64_t(kP3W2IndBase + uint32_t(b)) * 12ull;
        const NSUInteger tg_thr = (b == kP3BucketMr4 || b == kP3BucketDirectM16) ? 192u
                                : ((b == kP3BucketBm16Fast) ? 256u : 128u);
        [enc setComputePipelineState:w2_pso];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_addr threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
        routed_dispatches += 1u;
        dispatches_emitted += 1u;
    };
    auto dispatch_w2_atomic_bucket = [&](uint32_t b) {
        if (b >= kP3ActiveBuckets || mode_w2 >= 5) return;
        id<MTLComputePipelineState> w2_pso = pso_w2_atomic_[mode_w2][b];
        if (!w2_pso) return;
        const uint64_t ind_addr = scratch.indirect_args_gpu + uint64_t(kP3W2IndBase + b) * 12ull;
        const NSUInteger tg_thr = (b == kP3BucketMr4 || b == kP3BucketDirectM16) ? 192u
                                : ((b == kP3BucketBm16Fast) ? 256u : 128u);
        [enc setComputePipelineState:w2_pso];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_addr threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
    };

    if (use_direct_m16) {
        // NP-4 Direct Zero-Sort M_slots <= 96 MoE v2 (ALL 5 RT1-D2-11 hazards fixed!):
        //   1. Single-TG in-SRAM count + MR4(0)/BM16_std(1)/BM16_fast(5) tile build + indirect args
        //      + scatter + coalesced X_sorted for c>=5
        [enc setComputePipelineState:pso_direct_m16_build_];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        dispatches_emitted += 1u;
        encode_dispatch_barrier(enc);

        //   2. Indirect W13 MR4(0) + BM16_std(1) + BM16_fast(5) matching direct_m16_build v2
        //      CONCURRENT with SharedW2 SK=1 (and Band-0 zero if atomic).
        dispatch_w13_bucket(kP3BucketMr4);
        dispatch_w13_bucket(kP3BucketBm16Std);
        dispatch_w13_bucket(kP3BucketBm16Fast);
        if (use_atomic_w2) {
            const uint32_t band_d4 = band_nt * 16u;
            [enc setComputePipelineState:pso_atomic_zero_band_];
            [enc dispatchThreadgroups:MTLSizeMake((B * band_d4 + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (emit_shared_w2_fn) {
            emit_shared_w2_fn(enc);
            bind_args();
        }
        encode_dispatch_barrier(enc); // Single producer->consumer barrier W13 (+SharedW2/+zero) -> W2

        if (use_atomic_w2) {
            const uint32_t band_d4 = band_nt * 16u;
            for (uint32_t band = 0u; band < atomic_bands; ++band) {
                const uint64_t band_args_gpu =
                    scratch.dispatch_args_gpu + uint64_t(band) * sizeof(P3MoeDispatchArgs);
                [arg_table setAddress:band_args_gpu atIndex:0];
                [enc setArgumentTable:arg_table];
                dispatch_w2_atomic_bucket(kP3BucketMr4);
                dispatch_w2_atomic_bucket(kP3BucketBm16Std);
                dispatch_w2_atomic_bucket(kP3BucketBm16Fast);
                encode_dispatch_barrier(enc);

                [enc setComputePipelineState:pso_atomic_cast_band_];
                [enc dispatchThreadgroups:MTLSizeMake((B * band_d4 + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (band + 1u < atomic_bands) {
                    encode_dispatch_barrier(enc);
                }
            }
            return dispatches_emitted;
        }

        //   3. Indirect W2 MR4(0) + BM16_std(1) + BM16_fast(5)
        dispatch_w2_bucket(kP3BucketMr4);
        dispatch_w2_bucket(kP3BucketBm16Std);
        dispatch_w2_bucket(kP3BucketBm16Fast);
        encode_dispatch_barrier(enc);

        //   4. Vectorized deterministic top-K combine (fuses shared_out_gpu / mHC add!)
        emit_combine();
        return dispatches_emitted;
    }

    // 1 & 2. Counting-sort + tile bucket build + scatter/gather X:
    //   Optional UP2-P3 32-TG hist + fused scan_scatter_gather_x when caller provides counts_32_gpu & ext_args_gpu.
    const bool use_scan32 = has_ext && (scratch.counts_32_gpu != 0ull) &&
        ((B >= kP3Scan32MinMDefault) || ((ext.ext_flags & kP3ExtFlagForceScan32) != 0u));
    if (use_scan32) {
        if (!scratch.counts_32_ready) {
            [enc setComputePipelineState:pso_hist_32tg_];
            [enc dispatchThreadgroups:MTLSizeMake(kP3Counts32Tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
            dispatches_emitted += 1u;
            encode_dispatch_barrier(enc);
        }
        [enc setComputePipelineState:pso_scan_scatter_32tg_];
        [enc dispatchThreadgroups:MTLSizeMake(kP3Counts32Tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        dispatches_emitted += 1u;
        encode_dispatch_barrier(enc);
    } else {
        [enc setComputePipelineState:pso_count_bucket_];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        dispatches_emitted += 1u;
        encode_dispatch_barrier(enc);

        [enc setComputePipelineState:pso_scatter_gather_x_];
        [enc dispatchThreadgroups:MTLSizeMake(M_slots, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        dispatches_emitted += 1u;
        encode_dispatch_barrier(enc);
    }

    // O3B-P2 / NP-4: Skip guaranteed-empty BM64 (b=4, c>48) and BM48 (b=3, c>32).
    const uint32_t max_c_bound = unique_topk_per_tok ? B : M_slots;
    const int top_bucket = (max_c_bound <= 32u) ? 2 : ((max_c_bound <= 48u) ? 3 : 4);
    const int bot_bucket = eff_force_nax_no_mr4 ? 1 : 0;
    const bool enable_mr1_decouple = (!eff_force_nax_no_mr4) && (B >= 16u);
    const bool enable_bm16_fast    = (!eff_force_nax_no_mr4);
    const bool enable_ext_bm8      = use_scan32 && has_ext_tiles && mode_w13 < 3 && mode_w2 < 3 &&
        ((ext.ext_flags & kP3ExtFlagEnableBm8) != 0u);
    const bool enable_ext_tail64   = use_scan32 && has_ext_tiles && mode_w13 < 3 && mode_w2 < 3 &&
        ((ext.ext_flags & kP3ExtFlagEnableBm64Tail64) != 0u) && (max_c_bound > 64u);
    const bool enable_ext_2bn64    = use_scan32 && has_ext_tiles && mode_w13 < 3 && mode_w2 < 3 &&
        ((ext.ext_flags & kP3ExtFlagEnable2Bn64) != 0u);
    const bool use_bm8_bk64        = (ext.ext_flags & kP3ExtFlagUseBm8Bk64) != 0u;
    const bool use_hytis_w13       = use_hytis_w13_env && !use_scan32 && !enable_mr1_decouple &&
        !use_b2_rf2x_m8k && !use_dx_bm32 && !use_w13_b2_i8 && (pad_idx < 0) && (mode_w13 < 3);

    // 3. Active W13 bucket PSOs (NSG=4 BM16..64 128-thr + MR4 256-thr + optional HyTiS / UP2-P3 ext) CONCURRENT with SharedW2 SK=1
    if (use_hytis_w13) {
        const uint64_t hytis_ind_base =
            scratch.tiles_bucket_gpu + uint64_t(kP3BucketDirectM16) * uint64_t(kP3MaxTilesPerBucket) * sizeof(TileDesc);
        for (int b = top_bucket; b >= 1; --b) {
            const uint64_t bulk_ind_addr = hytis_ind_base + uint64_t(b - 1) * 12ull;
            [enc setComputePipelineState:pso_w13_hytis_bulk_[mode_w13][b - 1]];
            [enc dispatchThreadgroupsWithIndirectBuffer:bulk_ind_addr threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            routed_dispatches += 1u;
            dispatches_emitted += 1u;
        }
        const uint64_t res_ind_addr = hytis_ind_base + uint64_t(kP3HytisResIndSlot) * 12ull;
        [enc setComputePipelineState:pso_w13_hytis_res_[mode_w13]];
        [enc dispatchThreadgroupsWithIndirectBuffer:res_ind_addr threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        routed_dispatches += 1u;
        dispatches_emitted += 1u;
        if (bot_bucket == 0) dispatch_w13_bucket(kP3BucketMr4);
    } else {
        if (enable_ext_tail64) {
            const uint64_t eind_addr = scratch.ext_ind_gpu + uint64_t(kP3ExtSlotBm64Tail64) * 12ull;
            [enc setComputePipelineState:pso_w13_tail64_nsg8_[mode_w13]];
            [enc dispatchThreadgroupsWithIndirectBuffer:eind_addr threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            routed_dispatches += 1u;
            dispatches_emitted += 1u;
        }
        for (int b = top_bucket; b >= bot_bucket; --b) {
            dispatch_w13_bucket(uint32_t(b));
            if (enable_ext_2bn64 && b >= int(kP3BucketBm32) && b <= int(kP3BucketBm64)) {
                const int k = b - int(kP3BucketBm32);
                const uint64_t eind_addr = scratch.ext_ind_gpu + uint64_t(kP3ExtSlotBm32_2bn64 + uint32_t(k)) * 12ull;
                const NSUInteger tg_thr_2bn = (k == 0) ? 128u : 256u;
                [enc setComputePipelineState:pso_w13_2bn64_[mode_w13][k]];
                [enc dispatchThreadgroupsWithIndirectBuffer:eind_addr threadsPerThreadgroup:MTLSizeMake(tg_thr_2bn, 1, 1)];
                routed_dispatches += 1u;
                dispatches_emitted += 1u;
            }
        }
        if (enable_ext_bm8) {
            const uint64_t eind_addr = scratch.ext_ind_gpu + uint64_t(kP3ExtSlotBm8) * 12ull;
            [enc setComputePipelineState:(use_bm8_bk64 ? pso_w13_bm8_bk64_[mode_w13] : pso_w13_bm8_bk32_[mode_w13])];
            [enc dispatchThreadgroupsWithIndirectBuffer:eind_addr threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            routed_dispatches += 1u;
            dispatches_emitted += 1u;
        }
    }
    if (use_atomic_w2) {
        const uint32_t band_d4 = band_nt * 16u;
        [enc setComputePipelineState:pso_atomic_zero_band_];
        [enc dispatchThreadgroups:MTLSizeMake((B * band_d4 + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (enable_bm16_fast)    dispatch_w13_bucket(kP3BucketBm16Fast);
    if (enable_mr1_decouple) dispatch_w13_bucket(kP3BucketDirectM16);
    if (!use_fused_post_w2_combine && emit_shared_w2_fn) {
        emit_shared_w2_fn(enc);
        bind_args();
    }
    encode_dispatch_barrier(enc); // Single producer->consumer barrier W13 (+SharedW2/+zero) -> W2

    if (use_atomic_w2) {
        // TB-4 N-Band-Ordered Atomic W2 (RT1-D2-23): disjoint W2 column bands (0 extra W2 weight reads, <=40 MiB SLC)
        const uint32_t band_d4 = band_nt * 16u;
        for (uint32_t band = 0u; band < atomic_bands; ++band) {
            const uint64_t band_args_gpu =
                scratch.dispatch_args_gpu + uint64_t(band) * sizeof(P3MoeDispatchArgs);
            [arg_table setAddress:band_args_gpu atIndex:0];
            [enc setArgumentTable:arg_table];
            for (int b = top_bucket; b >= bot_bucket; --b) {
                dispatch_w2_atomic_bucket(uint32_t(b));
            }
            if (enable_bm16_fast)    dispatch_w2_atomic_bucket(kP3BucketBm16Fast);
            if (enable_mr1_decouple) dispatch_w2_atomic_bucket(kP3BucketDirectM16);
            encode_dispatch_barrier(enc); // W2_atomic(band) -> cast_band(band)

            [enc setComputePipelineState:pso_atomic_cast_band_];
            [enc dispatchThreadgroups:MTLSizeMake((B * band_d4 + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (band + 1u < atomic_bands) {
                encode_dispatch_barrier(enc); // cast_and_rezero(band) -> W2_atomic(band + 1)
            }
        }
        return dispatches_emitted;
    }

    // 4. Active W2 bucket PSOs (NSG=4 BM16..64 128-thr + 6-SG MR4 192-thr + BM16_fast/DirectM16 + optional UP2-P3 ext)
    if (enable_ext_tail64) {
        const uint64_t eind_addr = scratch.ext_ind_gpu + uint64_t(kP3ExtW2IndBase + kP3ExtSlotBm64Tail64) * 12ull;
        [enc setComputePipelineState:pso_w2_tail64_nsg8_[mode_w2]];
        [enc dispatchThreadgroupsWithIndirectBuffer:eind_addr threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        routed_dispatches += 1u;
        dispatches_emitted += 1u;
    }
    for (int b = top_bucket; b >= bot_bucket; --b) {
        dispatch_w2_bucket(uint32_t(b));
        if (enable_ext_2bn64 && b >= int(kP3BucketBm32) && b <= int(kP3BucketBm64)) {
            const int k = b - int(kP3BucketBm32);
            const uint64_t eind_addr = scratch.ext_ind_gpu + uint64_t(kP3ExtW2IndBase + kP3ExtSlotBm32_2bn64 + uint32_t(k)) * 12ull;
            const NSUInteger tg_thr_2bn = (k == 0) ? 128u : 256u;
            [enc setComputePipelineState:pso_w2_2bn64_[mode_w2][k]];
            [enc dispatchThreadgroupsWithIndirectBuffer:eind_addr threadsPerThreadgroup:MTLSizeMake(tg_thr_2bn, 1, 1)];
            routed_dispatches += 1u;
            dispatches_emitted += 1u;
        }
    }
    if (enable_ext_bm8) {
        const uint64_t eind_addr = scratch.ext_ind_gpu + uint64_t(kP3ExtW2IndBase + kP3ExtSlotBm8) * 12ull;
        [enc setComputePipelineState:(use_bm8_bk64 ? pso_w2_bm8_bk64_[mode_w2] : pso_w2_bm8_bk32_[mode_w2])];
        [enc dispatchThreadgroupsWithIndirectBuffer:eind_addr threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        routed_dispatches += 1u;
        dispatches_emitted += 1u;
    }
    if (enable_bm16_fast)    dispatch_w2_bucket(kP3BucketBm16Fast);
    if (enable_mr1_decouple) dispatch_w2_bucket(kP3BucketDirectM16);
    encode_dispatch_barrier(enc); // Single producer->consumer barrier W2 -> Combine / Fused SharedW2+Combine

    // 6. Vectorized deterministic top-K combine (OR UP6-P6 fused SharedW2+Combine OR UP2-P3 fused mHC combine)
    if (use_fused_post_w2_combine) {
        emit_post_w2_fused_combine_fn(enc);
        bind_args();
    } else {
        emit_combine();
    }
    return dispatches_emitted;
}

void MoeDispatcher::encode_coop_layer_moe(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    uint32_t B,
    uint32_t num_experts,
    uint64_t x_gpu,
    uint64_t topk_ids_gpu,
    uint64_t topk_weights_gpu,
    uint64_t out_gpu,
    uint64_t shared_out_gpu,
    uint64_t cpu_mask_gpu,
    uint64_t doorbell_gpu,
    uint64_t doorbell_args_gpu,
    void*    doorbell_args_cpu,
    uint32_t step_seq,
    const std::function<void(id<MTL4ComputeCommandEncoder>)>& emit_shared_w2_fn,
    float swiglu_limit,
    uint32_t topk,
    bool unique_topk_per_tok) const
{
    const int mode_w13 = resolve_mode_w13(layer);
    const int mode_w2  = resolve_mode_w2(layer);
    const uint32_t tk = (topk > 0u) ? topk : kTopK;
    const uint32_t M_slots = B * tk;

    P3MoeDispatchArgs args{};
    args.x_ptr              = x_gpu;
    args.x_sorted_ptr       = scratch.x_sorted_gpu;
    args.w13_tiles_ptr      = layer.w13_moe_tiles;
    args.w2_tiles_ptr       = layer.w2_moe_tiles;
    args.w13_b2_csr_ptr     = layer.w13_b2_delta_csr;
    args.w2_b2_csr_ptr      = layer.w2_b2_delta_csr;
    args.topk_ids_ptr       = topk_ids_gpu;
    args.topk_weights_ptr   = topk_weights_gpu;
    args.expert_counts_ptr  = scratch.expert_counts_gpu;
    args.expert_offsets_ptr = scratch.expert_offsets_gpu;
    args.expert_cursor_ptr  = scratch.expert_cursor_gpu;
    args.tok_sorted_ptr     = scratch.tok_sorted_gpu;
    args.rw_sorted_ptr      = scratch.rw_sorted_gpu;
    args.inv_order_ptr      = scratch.inv_order_gpu;
    args.tiles_bucket_ptr   = scratch.tiles_bucket_gpu;
    args.indirect_args_ptr  = scratch.indirect_args_gpu;
    args.hq_ptr             = scratch.hq_gpu;
    args.y_sorted_ptr       = scratch.y_sorted_gpu;
    args.out_ptr            = out_gpu;
    args.shared_out_ptr     = shared_out_gpu;
    args.B                  = B;
    args.M_slots            = M_slots;
    args.M_slots_padded     = M_slots + 64u;
    args.bucket_tile_stride = kP3MaxTilesPerBucket;
    args.c4_exp_base        = pack_layer_c4_base(layer, tk, scratch.b2_flags_ext);
    args.num_experts        = num_experts;
    args.flags              = (shared_out_gpu != 0ull) ? kP3FlagAddSharedOut : 0u;
    args.swiglu_limit       = swiglu_limit;
    args.w13_base_tbl_ptr   = v41_layer_w13_base_tbl(layer);
    args.w2_base_tbl_ptr    = v41_layer_w2_base_tbl(layer);
    args.scale_mode_w13     = v41_resolve_layer_moe_scale_mode_w13(layer);
    args.scale_mode_w2      = v41_resolve_layer_moe_scale_mode_w2(layer);

    std::memcpy(scratch.dispatch_args_cpu, &args, sizeof(args));
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [arg_table setAddress:cpu_mask_gpu atIndex:1];
    [enc setArgumentTable:arg_table];

    [enc setComputePipelineState:pso_count_bucket_coop_];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
    encode_dispatch_barrier(enc);

    [enc setComputePipelineState:pso_scatter_gather_x_];
    [enc dispatchThreadgroups:MTLSizeMake(M_slots, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];

    struct CoopDoorbellArgsHost {
        uint64_t doorbell_ptr;
        uint32_t step_seq;
        uint32_t _pad;
    };
    CoopDoorbellArgsHost db_args{doorbell_gpu, step_seq, 0u};
    std::memcpy(doorbell_args_cpu, &db_args, sizeof(db_args));
    [arg_table setAddress:doorbell_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_ring_doorbell_];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];

    const uint32_t max_c_bound = unique_topk_per_tok ? B : M_slots;
    const int top_bucket = (max_c_bound <= 32u) ? 2 : ((max_c_bound <= 48u) ? 3 : 4);
    for (int b = top_bucket; b >= 0; --b) {
        const uint64_t ind_addr = scratch.indirect_args_gpu + uint64_t(b) * 12ull;
        const NSUInteger tg_thr = (b == 0) ? 256u : 128u;
        [enc setComputePipelineState:pso_w13_[mode_w13][b]];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_addr threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
    }
    if (emit_shared_w2_fn) {
        emit_shared_w2_fn(enc);
        [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
        [enc setArgumentTable:arg_table];
    }
    encode_dispatch_barrier(enc);

    for (int b = top_bucket; b >= 0; --b) {
        const uint64_t ind_addr = scratch.indirect_args_gpu + uint64_t(kP3W2IndBase + uint32_t(b)) * 12ull;
        const NSUInteger tg_thr = (b == 0) ? 192u : 128u;
        [enc setComputePipelineState:pso_w2_[mode_w2][b]];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_addr threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
    }
}

void MoeDispatcher::encode_coop_combine_top6(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t dispatch_args_gpu,
    uint32_t B) const
{
    [arg_table setAddress:dispatch_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_combine_];
    [enc dispatchThreadgroups:MTLSizeMake((B * 1280u + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void MoeDispatcher::encode_batched_int8_nax(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    const MoeInt8ScratchAddrs& i8_scratch,
    uint32_t B,
    uint32_t num_experts,
    uint64_t x_bf16_gpu,
    uint64_t topk_ids_gpu,
    uint64_t topk_weights_gpu,
    uint64_t out_gpu,
    uint64_t shared_out_gpu,
    bool pre_quantized_x_i8,
    uint32_t i8_flags,
    float swiglu_limit,
    uint32_t topk) const
{
    const uint32_t tk = (topk > 0u) ? topk : kTopK;
    const uint32_t M_slots = B * tk;
    const bool use_g128       = (i8_flags & kP3Int8FlagOptInG128Bf16) != 0u;
    const bool use_bk32       = (i8_flags & kP3Int8FlagBk32TgA) != 0u;
    const bool use_mreuse2    = (i8_flags & kP3Int8FlagMReuse2) != 0u;
    const bool use_unsorted_x = !use_g128 && (use_bk32 || use_mreuse2);
    const bool no_mr4         = (i8_flags & kP3Int8FlagForceNaxNoMr4) != 0u;
    const uint32_t gs         = use_g128 ? 128u : 64u;
    const uint32_t packed_base = pack_layer_c4_base(layer, tk, scratch.b2_flags_ext);

    if (pre_quantized_x_i8 && !use_unsorted_x) {
        std::fprintf(stderr,
            "[v41_p3] FATAL: pre_quantized_x_i8 requires (kP3Int8FlagBk32TgA || kP3Int8FlagMReuse2) and g64\n");
        return;
    }

    P3MoeDispatchArgs args{};
    args.x_ptr              = x_bf16_gpu;
    args.x_sorted_ptr       = scratch.x_sorted_gpu;
    args.w13_tiles_ptr      = layer.w13_moe_tiles;
    args.w2_tiles_ptr       = layer.w2_moe_tiles;
    args.w13_b2_csr_ptr     = layer.w13_b2_delta_csr;
    args.w2_b2_csr_ptr      = layer.w2_b2_delta_csr;
    args.topk_ids_ptr       = topk_ids_gpu;
    args.topk_weights_ptr   = topk_weights_gpu;
    args.expert_counts_ptr  = scratch.expert_counts_gpu;
    args.expert_offsets_ptr = scratch.expert_offsets_gpu;
    args.expert_cursor_ptr  = scratch.expert_cursor_gpu;
    args.tok_sorted_ptr     = scratch.tok_sorted_gpu;
    args.rw_sorted_ptr      = scratch.rw_sorted_gpu;
    args.inv_order_ptr      = scratch.inv_order_gpu;
    args.tiles_bucket_ptr   = scratch.tiles_bucket_gpu;
    args.indirect_args_ptr  = scratch.indirect_args_gpu;
    args.hq_ptr             = scratch.hq_gpu;
    args.y_sorted_ptr       = scratch.y_sorted_gpu;
    args.out_ptr            = out_gpu;
    args.shared_out_ptr     = shared_out_gpu;
    args.B                  = B;
    args.M_slots            = M_slots;
    args.M_slots_padded     = M_slots + 64u;
    args.bucket_tile_stride = kP3MaxTilesPerBucket;
    args.c4_exp_base        = packed_base;
    args.num_experts        = num_experts;
    // Always set ForceNaxNoMr4 when no_mr4 is true so count_bucket routes c<=4 to bucket 1;
    // also note INT8 NAX buckets cover 1..4 (plus bucket 0 MR4 when !no_mr4).
    args.flags              = kP3FlagB2Int8Nax
                            | ((shared_out_gpu != 0ull) ? kP3FlagAddSharedOut : 0u)
                            | (no_mr4 ? kP3FlagForceNaxNoMr4 : 0u);
    args.swiglu_limit       = swiglu_limit;
    std::memcpy(scratch.dispatch_args_cpu, &args, sizeof(args));

    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_count_bucket_];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
    encode_dispatch_barrier(enc);

    [enc setComputePipelineState:pso_scatter_gather_x_];
    [enc dispatchThreadgroups:MTLSizeMake(M_slots, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_dispatch_barrier(enc);

    id<MTLComputePipelineState> pso_sa = use_g128 ? pso_i8_stage_a_g128_ : pso_i8_stage_a_g64_;
    if (!pre_quantized_x_i8) {
        P3Int8StageAArgs sa{};
        sa.x_bf16_ptr = use_unsorted_x ? x_bf16_gpu : scratch.x_sorted_gpu;
        sa.x_i8_ptr   = i8_scratch.x_i8_gpu;
        sa.x_sc_ptr   = i8_scratch.x_sc_gpu;
        sa.M          = use_unsorted_x ? B : M_slots;
        sa.K          = kDim;
        sa.group_size = gs;
        sa.scale_mode = use_g128 ? kP3Int8ScaleG128Bf16 : kP3Int8ScaleG64Bf16;
        std::memcpy(i8_scratch.stage_a_args_cpu, &sa, sizeof(sa));
        [arg_table setAddress:i8_scratch.stage_a_args_gpu atIndex:0];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_sa];
        const uint32_t total_g = sa.M * (kDim / gs);
        [enc dispatchThreadgroups:MTLSizeMake((total_g + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_dispatch_barrier(enc);
    }

    const uint32_t effective_i8_flags = use_unsorted_x
        ? i8_flags
        : (i8_flags & ~(kP3Int8FlagBk32TgA | kP3Int8FlagMReuse2));
    P3Int8NaxArgs na{};
    na.x_i8_ptr           = i8_scratch.x_i8_gpu;
    na.x_sc_ptr           = i8_scratch.x_sc_gpu;
    na.hq_i8_ptr          = i8_scratch.hq_i8_gpu;
    na.hq_sc_ptr          = i8_scratch.hq_sc_gpu;
    na.x_bf16_ptr         = use_unsorted_x ? x_bf16_gpu : scratch.x_sorted_gpu;
    na.hq_bf16_ptr        = scratch.hq_gpu;
    na.w13_tiles_ptr      = layer.w13_moe_tiles;
    na.w2_tiles_ptr       = layer.w2_moe_tiles;
    na.w13_b2_csr_ptr     = layer.w13_b2_delta_csr;
    na.w2_b2_csr_ptr      = layer.w2_b2_delta_csr;
    na.tok_sorted_ptr     = scratch.tok_sorted_gpu;
    na.rw_sorted_ptr      = scratch.rw_sorted_gpu;
    na.tiles_bucket_ptr   = scratch.tiles_bucket_gpu;
    na.y_sorted_ptr       = scratch.y_sorted_gpu;
    na.M_slots            = M_slots;
    na.M_slots_padded     = M_slots + 64u;
    na.bucket_tile_stride = kP3MaxTilesPerBucket;
    na.c4_exp_base        = packed_base;
    na.num_experts        = num_experts;
    na.group_size         = gs;
    na.scale_mode         = use_g128 ? kP3Int8ScaleG128Bf16 : kP3Int8ScaleG64Bf16;
    na.flags              = effective_i8_flags;
    na.swiglu_limit       = swiglu_limit;
    std::memcpy(i8_scratch.nax_args_cpu, &na, sizeof(na));

    [arg_table setAddress:i8_scratch.nax_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    for (uint32_t bi = 0u; bi < 4u; ++bi) {
        const uint32_t bucket_id = bi + 1u;
        id<MTLComputePipelineState> pso_w13_i8 =
            use_g128 ? pso_i8_w13_g128_[bi]
                     : ((use_mreuse2 && bucket_id == 4u) ? pso_i8_w13_mreuse2_
                     : (use_unsorted_x ? pso_i8_w13_bk32_tga_[bi] : pso_i8_w13_bk64_[bi]));
        const uint64_t ind_w13 = scratch.indirect_args_gpu + uint64_t(bucket_id) * 12ull;
        [enc setComputePipelineState:pso_w13_i8];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_w13 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (!no_mr4) {
        const uint64_t ind_w13_b0 = scratch.indirect_args_gpu + uint64_t(kP3BucketMr4) * 12ull;
        [enc setComputePipelineState:pso_i8_w13_mr4_];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_w13_b0 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    encode_dispatch_barrier(enc);

    {
        P3Int8StageAArgs sah{};
        sah.x_bf16_ptr = scratch.hq_gpu;
        sah.x_i8_ptr   = i8_scratch.hq_i8_gpu;
        sah.x_sc_ptr   = i8_scratch.hq_sc_gpu;
        sah.M          = M_slots;
        sah.K          = kMoeInter;
        sah.group_size = gs;
        sah.scale_mode = use_g128 ? kP3Int8ScaleG128Bf16 : kP3Int8ScaleG64Bf16;
        std::memcpy(i8_scratch.stage_a_args_cpu, &sah, sizeof(sah));
        [arg_table setAddress:i8_scratch.stage_a_args_gpu atIndex:0];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_sa];
        const uint32_t total_gh = M_slots * (kMoeInter / gs);
        [enc dispatchThreadgroups:MTLSizeMake((total_gh + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    encode_dispatch_barrier(enc);

    [arg_table setAddress:i8_scratch.nax_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    for (uint32_t bi = 0u; bi < 4u; ++bi) {
        const uint32_t bucket_id = bi + 1u;
        id<MTLComputePipelineState> pso_w2_i8 =
            use_g128 ? pso_i8_w2_g128_[bi]
                     : (use_bk32 ? pso_i8_w2_bk32_tga_[bi] : pso_i8_w2_bk64_[bi]);
        const uint64_t ind_w2 = scratch.indirect_args_gpu + uint64_t(kP3W2IndBase + bucket_id) * 12ull;
        [enc setComputePipelineState:pso_w2_i8];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_w2 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (!no_mr4) {
        const uint64_t ind_w2_b0 = scratch.indirect_args_gpu + uint64_t(kP3W2IndBase + kP3BucketMr4) * 12ull;
        [enc setComputePipelineState:pso_i8_w2_mr4_];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_w2_b0 threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
    }
    encode_dispatch_barrier(enc);

    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_combine_];
    [enc dispatchThreadgroups:MTLSizeMake((B * 1280u + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void MoeDispatcher::encode_w13_fp32_verify(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    uint32_t B,
    uint32_t num_experts,
    uint64_t x_gpu,
    uint64_t topk_ids_gpu,
    uint64_t topk_weights_gpu,
    uint64_t h_sorted_fp32_gpu,
    uint64_t out_fp32_gpu,
    uint32_t topk) const
{
    const int mode_w13 = resolve_mode_w13(layer);
    const uint32_t tk = (topk > 0u) ? topk : kTopK;
    const uint32_t M_slots = B * tk;

    P3MoeDispatchArgs args{};
    args.x_ptr              = x_gpu;
    args.x_sorted_ptr       = scratch.x_sorted_gpu;
    args.w13_tiles_ptr      = layer.w13_moe_tiles;
    args.w13_b2_csr_ptr     = layer.w13_b2_delta_csr;
    args.topk_ids_ptr       = topk_ids_gpu;
    args.topk_weights_ptr   = topk_weights_gpu;
    args.expert_counts_ptr  = scratch.expert_counts_gpu;
    args.expert_offsets_ptr = scratch.expert_offsets_gpu;
    args.expert_cursor_ptr  = scratch.expert_cursor_gpu;
    args.tok_sorted_ptr     = scratch.tok_sorted_gpu;
    args.rw_sorted_ptr      = scratch.rw_sorted_gpu;
    args.inv_order_ptr      = scratch.inv_order_gpu;
    args.tiles_bucket_ptr   = scratch.tiles_bucket_gpu;
    args.indirect_args_ptr  = scratch.indirect_args_gpu;
    args.hq_ptr             = h_sorted_fp32_gpu;
    args.out_ptr            = out_fp32_gpu;
    args.B                  = B;
    args.M_slots            = M_slots;
    args.M_slots_padded     = M_slots + 64u;
    args.bucket_tile_stride = kP3MaxTilesPerBucket;
    args.c4_exp_base        = pack_layer_c4_base(layer, tk);
    args.num_experts        = num_experts;
    args.w13_base_tbl_ptr   = v41_layer_w13_base_tbl(layer);
    args.w2_base_tbl_ptr    = v41_layer_w2_base_tbl(layer);
    args.scale_mode_w13     = v41_resolve_layer_moe_scale_mode_w13(layer);
    args.scale_mode_w2      = v41_resolve_layer_moe_scale_mode_w2(layer);
    args.flags              = (mode_w13 >= 5) ? kP3FlagForceNaxNoMr4 : 0u;

    std::memcpy(scratch.dispatch_args_cpu, &args, sizeof(args));
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:1];
    [enc setArgumentTable:arg_table];

    [enc setComputePipelineState:pso_poison_inv_];
    [enc dispatchThreadgroups:MTLSizeMake((M_slots + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_dispatch_barrier(enc);

    [enc setComputePipelineState:pso_count_bucket_];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
    encode_dispatch_barrier(enc);

    [enc setComputePipelineState:pso_scatter_gather_x_];
    [enc dispatchThreadgroups:MTLSizeMake(M_slots, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_dispatch_barrier(enc);

    for (uint32_t b = 0u; b < kP3ActiveBuckets; ++b) {
        id<MTLComputePipelineState> pso = pso_w13_fp32_[mode_w13][b];
        if (!pso) continue;
        const uint64_t ind_addr = scratch.indirect_args_gpu + uint64_t(b) * 12ull;
        const NSUInteger tg_thr = (b == kP3BucketMr4 || b == kP3BucketBm16Fast || b == kP3BucketDirectM16) ? 256u : 128u;
        [enc setComputePipelineState:pso];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_addr threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
    }
    encode_dispatch_barrier(enc);

    const uint32_t cols_f4 = (2u * kMoeInter) / 4u;
    [enc setComputePipelineState:pso_unsort_w13_fp32_];
    [enc dispatchThreadgroups:MTLSizeMake((cols_f4 + 31u) / 32u, (M_slots + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
}

void MoeDispatcher::encode_w2_fp32_verify(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    uint32_t B,
    uint32_t num_experts,
    uint64_t hq_unsorted_gpu,
    uint64_t topk_ids_gpu,
    uint64_t topk_weights_gpu,
    uint64_t y_sorted_fp32_gpu,
    uint64_t out_fp32_gpu,
    uint32_t topk) const
{
    const int mode_w2 = resolve_mode_w2(layer);
    const uint32_t tk = (topk > 0u) ? topk : kTopK;
    const uint32_t M_slots = B * tk;

    P3MoeDispatchArgs args{};
    args.x_ptr              = hq_unsorted_gpu;
    args.w2_tiles_ptr       = layer.w2_moe_tiles;
    args.w2_b2_csr_ptr      = layer.w2_b2_delta_csr;
    args.topk_ids_ptr       = topk_ids_gpu;
    args.topk_weights_ptr   = topk_weights_gpu;
    args.expert_counts_ptr  = scratch.expert_counts_gpu;
    args.expert_offsets_ptr = scratch.expert_offsets_gpu;
    args.expert_cursor_ptr  = scratch.expert_cursor_gpu;
    args.tok_sorted_ptr     = scratch.tok_sorted_gpu;
    args.rw_sorted_ptr      = scratch.rw_sorted_gpu;
    args.inv_order_ptr      = scratch.inv_order_gpu;
    args.tiles_bucket_ptr   = scratch.tiles_bucket_gpu;
    args.indirect_args_ptr  = scratch.indirect_args_gpu;
    args.hq_ptr             = scratch.hq_gpu;
    args.y_sorted_ptr       = y_sorted_fp32_gpu;
    args.out_ptr            = out_fp32_gpu;
    args.B                  = B;
    args.M_slots            = M_slots;
    args.M_slots_padded     = M_slots + 64u;
    args.bucket_tile_stride = kP3MaxTilesPerBucket;
    args.c4_exp_base        = pack_layer_c4_base(layer, tk);
    args.num_experts        = num_experts;
    args.w13_base_tbl_ptr   = v41_layer_w13_base_tbl(layer);
    args.w2_base_tbl_ptr    = v41_layer_w2_base_tbl(layer);
    args.scale_mode_w13     = v41_resolve_layer_moe_scale_mode_w13(layer);
    args.scale_mode_w2      = v41_resolve_layer_moe_scale_mode_w2(layer);
    args.flags              = (mode_w2 >= 5) ? kP3FlagForceNaxNoMr4 : 0u;

    std::memcpy(scratch.dispatch_args_cpu, &args, sizeof(args));
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:1];
    [enc setArgumentTable:arg_table];

    [enc setComputePipelineState:pso_poison_inv_];
    [enc dispatchThreadgroups:MTLSizeMake((M_slots + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_dispatch_barrier(enc);

    [enc setComputePipelineState:pso_count_bucket_];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
    encode_dispatch_barrier(enc);

    [enc setComputePipelineState:pso_scatter_];
    [enc dispatchThreadgroups:MTLSizeMake((M_slots + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_dispatch_barrier(enc);

    [enc setComputePipelineState:pso_scatter_hq_];
    [enc dispatchThreadgroups:MTLSizeMake((288u + 31u) / 32u, (M_slots + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    encode_dispatch_barrier(enc);

    for (uint32_t b = 0u; b < kP3ActiveBuckets; ++b) {
        id<MTLComputePipelineState> pso = pso_w2_fp32_[mode_w2][b];
        if (!pso) continue;
        const uint64_t ind_addr = scratch.indirect_args_gpu + uint64_t(kP3W2IndBase + b) * 12ull;
        const NSUInteger tg_thr = (b == kP3BucketMr4 || b == kP3BucketDirectM16) ? 192u
                                : ((b == kP3BucketBm16Fast) ? 256u : 128u);
        [enc setComputePipelineState:pso];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_addr threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
    }
    encode_dispatch_barrier(enc);

    [enc setComputePipelineState:pso_combine_fp32_];
    [enc dispatchThreadgroups:MTLSizeMake((B * kDim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

id<MTLBuffer> MoeDispatcher::copy_to_private_chunked(
    id<MTLDevice> device,
    id<MTLCommandQueue> blit_queue,
    id<MTLBuffer> src)
{
    id<MTLBuffer> dst = [device newBufferWithLength:src.length options:MTLResourceStorageModePrivate];
    if (!dst) return nil;
    id<MTLCommandBuffer> cb = [blit_queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    const size_t total = src.length;
    for (size_t off = 0; off < total; off += kMaxBlitChunkBytes) {
        const size_t len = std::min<size_t>(kMaxBlitChunkBytes, total - off);
        [blit copyFromBuffer:src sourceOffset:off toBuffer:dst destinationOffset:off size:len];
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return dst;
}

void MoeDispatcher::encode_tb3_q3_g64_unpack(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t args_gpu,
    uint32_t Nt,
    uint32_t Kt) const
{
    [arg_table setAddress:args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_tb3_q3_unpack_];
    [enc dispatchThreadgroups:MTLSizeMake(Nt, Kt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void MoeDispatcher::encode_tb3_q3_g64_nax_w13(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t args_gpu,
    uint32_t M) const
{
    const uint32_t m_tiles = (M + 15u) / 16u;
    [arg_table setAddress:args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_tb3_q3_nax_w13_];
    [enc dispatchThreadgroups:MTLSizeMake(kC4W13Nt, m_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void MoeDispatcher::encode_tb3_q3_g64_nax_w2(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t args_gpu,
    uint32_t M) const
{
    const uint32_t m_tiles = (M + 15u) / 16u;
    [arg_table setAddress:args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_tb3_q3_nax_w2_];
    [enc dispatchThreadgroups:MTLSizeMake(kC4W2_64Nt, m_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void MoeDispatcher::encode_tb3_q3_g64_batched_with_shared_w2(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const LayerWeightPtrs& layer,
    const MoeScratchAddrs& scratch,
    uint64_t grouped_args_gpu,
    uint8_t* grouped_args_cpu,
    uint32_t B,
    uint32_t num_experts,
    uint64_t x_gpu,
    uint64_t topk_ids_gpu,
    uint64_t topk_weights_gpu,
    uint64_t out_gpu,
    uint64_t shared_out_gpu,
    const std::function<void(id<MTL4ComputeCommandEncoder>)>& emit_shared_w2_fn,
    float swiglu_limit,
    uint32_t topk) const
{
    const uint32_t tk = (topk > 0u) ? topk : kTopK;
    const uint32_t M_slots = B * tk;

    P3MoeDispatchArgs args{};
    args.x_ptr              = x_gpu;
    args.x_sorted_ptr       = scratch.x_sorted_gpu;
    args.w13_tiles_ptr      = layer.w13_moe_tiles;
    args.w2_tiles_ptr       = layer.w2_moe_tiles;
    args.topk_ids_ptr       = topk_ids_gpu;
    args.topk_weights_ptr   = topk_weights_gpu;
    args.expert_counts_ptr  = scratch.expert_counts_gpu;
    args.expert_offsets_ptr = scratch.expert_offsets_gpu;
    args.expert_cursor_ptr  = scratch.expert_cursor_gpu;
    args.tok_sorted_ptr     = scratch.tok_sorted_gpu;
    args.rw_sorted_ptr      = scratch.rw_sorted_gpu;
    args.inv_order_ptr      = scratch.inv_order_gpu;
    args.tiles_bucket_ptr   = scratch.tiles_bucket_gpu;
    args.indirect_args_ptr  = scratch.indirect_args_gpu;
    args.hq_ptr             = scratch.hq_gpu;
    args.y_sorted_ptr       = scratch.y_sorted_gpu;
    args.out_ptr            = out_gpu;
    args.shared_out_ptr     = shared_out_gpu;
    args.B                  = B;
    args.M_slots            = M_slots;
    args.M_slots_padded     = M_slots + 64u;
    args.bucket_tile_stride = kP3MaxTilesPerBucket;
    args.c4_exp_base        = pack_layer_c4_base(layer, tk);
    args.num_experts        = num_experts;
    args.flags              = (shared_out_gpu != 0ull) ? kP3FlagAddSharedOut : 0u;
    args.swiglu_limit       = swiglu_limit;
    std::memcpy(scratch.dispatch_args_cpu, &args, sizeof(args));

    P3Tb3Q3G64GroupedArgs gargs{};
    gargs.x_sorted_ptr       = scratch.x_sorted_gpu;
    gargs.w13_tiles_ptr      = layer.w13_moe_tiles;
    gargs.w2_tiles_ptr       = layer.w2_moe_tiles;
    gargs.expert_counts_ptr  = scratch.expert_counts_gpu;
    gargs.expert_offsets_ptr = scratch.expert_offsets_gpu;
    gargs.rw_sorted_ptr      = scratch.rw_sorted_gpu;
    gargs.hq_ptr             = scratch.hq_gpu;
    gargs.y_sorted_ptr       = scratch.y_sorted_gpu;
    gargs.tile_meta_ptr      = scratch.tiles_bucket_gpu;
    gargs.indirect_args_ptr  = scratch.indirect_args_gpu;
    gargs.num_experts        = num_experts;
    gargs.M_slots            = M_slots;
    gargs.max_tiles          = uint32_t(uint64_t(kP3NumBuckets) * kP3MaxTilesPerBucket);
    gargs.swiglu_limit       = swiglu_limit;
    std::memcpy(grouped_args_cpu, &gargs, sizeof(gargs));

    // 1. Reuse existing GPU counting-sort to build expert_counts/offsets/cursor.
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_count_bucket_];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
    encode_dispatch_barrier(enc);

    // 2. Unconditional scatter + uint4 X-gather for ALL M_slots rows + flat BM=16 tile build!
    [enc setComputePipelineState:pso_tb3_q3_scatter_all_];
    [enc dispatchThreadgroups:MTLSizeMake(M_slots, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [arg_table setAddress:grouped_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_tb3_q3_build_tiles_];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    encode_dispatch_barrier(enc);

    // 3. Grouped q3_g64 W13 NAX (CONCURRENT with SharedW2 if supplied!)
    [enc setComputePipelineState:pso_tb3_q3_w13_grouped_];
    [enc dispatchThreadgroupsWithIndirectBuffer:scratch.indirect_args_gpu
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (emit_shared_w2_fn) {
        emit_shared_w2_fn(enc);
        [arg_table setAddress:grouped_args_gpu atIndex:0];
        [enc setArgumentTable:arg_table];
    }
    encode_dispatch_barrier(enc);

    // 4. Grouped q3_g64 W2 NAX
    [enc setComputePipelineState:pso_tb3_q3_w2_grouped_];
    [enc dispatchThreadgroupsWithIndirectBuffer:scratch.indirect_args_gpu + 12ull
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    encode_dispatch_barrier(enc);

    // 5. Reuse existing deterministic top-K combine (+ fused shared_out add!)
    [arg_table setAddress:scratch.dispatch_args_gpu atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_combine_];
    [enc dispatchThreadgroups:MTLSizeMake((B * 1280u + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

bool run_tb3_q3_g64_grouped_gpu_verify(
    const std::string& metal41_root_dir,
    uint32_t B,
    uint32_t num_experts,
    uint32_t topk,
    const uint16_t* w1_bf16,
    const uint16_t* w3_bf16,
    const uint16_t* w2_bf16,
    const uint16_t* x_bf16,
    const uint32_t* topk_ids,
    const float* topk_weights,
    float swiglu_limit,
    double& out_rel_l2,
    double& out_max_abs_err,
    double& out_gpu_ms,
    std::string& out_error)
{
    @autoreleasepool {
        if (B == 0u || num_experts == 0u || num_experts > kNumExperts || topk == 0u || topk > kTopK) {
            out_error = "Invalid geometry for run_tb3_q3_g64_grouped_gpu_verify";
            return false;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            out_error = "MTLCreateSystemDefaultDevice() returned nil";
            return false;
        }
        MoeDispatcher disp;
        if (!disp.init(dev, metal41_root_dir, out_error)) return false;

        const uint32_t M_slots = B * topk;
        const uint64_t w13_bytes = w13_q3_g64_packed_bytes(num_experts);
        const uint64_t w2_bytes = w2_q3_g64_packed_bytes(num_experts);
        std::vector<uint32_t> w13_tiles(w13_bytes / 4ULL, 0u);
        std::vector<uint32_t> w2_tiles(w2_bytes / 4ULL, 0u);
        pack_w13_q3_g64_bf16(num_experts, w1_bf16, w3_bf16, w13_tiles.data());
        pack_w2_q3_g64_bf16(num_experts, w2_bf16, w2_tiles.data());

        // CPU reference: per-token top-k routed W13 SwiGLU -> W2 -> sum in exact j=0..topk-1 order.
        auto bf_to_f = [](uint16_t b) {
            uint32_t u = uint32_t(b) << 16u;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        };
        std::vector<double> ref_out(size_t(B) * kDim, 0.0);
        std::vector<uint16_t> hq1(kMoeInter, 0u), y1(kDim, 0u);
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t j = 0u; j < topk; ++j) {
                const uint32_t e = topk_ids[size_t(b) * topk + j];
                if (e >= num_experts) continue;
                const float rw = topk_weights[size_t(b) * topk + j];
                cpu_ref_q3_g64_w13_swiglu(w13_tiles.data(), e, x_bf16 + size_t(b) * kDim, &rw, 1u, swiglu_limit, hq1.data());
                cpu_ref_q3_g64_w2(w2_tiles.data(), e, hq1.data(), 1u, y1.data());
                for (uint32_t d = 0u; d < kDim; ++d) ref_out[size_t(b) * kDim + d] += double(bf_to_f(y1[d]));
            }
        }

        NSError* err = nil;
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:[MTL4CommandQueueDescriptor new] error:&err];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> arg_table = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!q4 || !cb4 || !alloc4 || !arg_table) {
            out_error = "Failed initializing Metal 4.1 objects for grouped q3_g64 verify";
            return false;
        }
        const auto opts = MTLResourceStorageModeShared;
        id<MTLBuffer> b_w13 = [dev newBufferWithBytes:w13_tiles.data() length:size_t(w13_bytes) options:opts];
        id<MTLBuffer> b_w2  = [dev newBufferWithBytes:w2_tiles.data() length:size_t(w2_bytes) options:opts];
        id<MTLBuffer> b_x   = [dev newBufferWithBytes:x_bf16 length:size_t(B) * kDim * 2u options:opts];
        id<MTLBuffer> b_ids = [dev newBufferWithBytes:topk_ids length:size_t(M_slots) * 4u options:opts];
        id<MTLBuffer> b_wts = [dev newBufferWithBytes:topk_weights length:size_t(M_slots) * 4u options:opts];
        id<MTLBuffer> b_xs  = [dev newBufferWithLength:size_t(M_slots + 64u) * kDim * 2u options:opts];
        id<MTLBuffer> b_hq  = [dev newBufferWithLength:size_t(M_slots + 64u) * kMoeInter * 2u options:opts];
        id<MTLBuffer> b_ys  = [dev newBufferWithLength:size_t(M_slots + 64u) * kDim * 2u options:opts];
        id<MTLBuffer> b_out = [dev newBufferWithLength:size_t(B) * kDim * 2u options:opts];
        id<MTLBuffer> b_cnt = [dev newBufferWithLength:size_t(kNumExperts) * 4u options:opts];
        id<MTLBuffer> b_off = [dev newBufferWithLength:size_t(kNumExperts + 1u) * 4u options:opts];
        id<MTLBuffer> b_cur = [dev newBufferWithLength:size_t(kNumExperts) * 4u options:opts];
        id<MTLBuffer> b_ts  = [dev newBufferWithLength:size_t(M_slots) * 4u options:opts];
        id<MTLBuffer> b_rw  = [dev newBufferWithLength:size_t(M_slots) * 4u options:opts];
        id<MTLBuffer> b_inv = [dev newBufferWithLength:size_t(M_slots) * 4u options:opts];
        id<MTLBuffer> b_tb  = [dev newBufferWithLength:size_t(kP3NumBuckets) * kP3MaxTilesPerBucket * sizeof(TileDesc) options:opts];
        id<MTLBuffer> b_ind = [dev newBufferWithLength:size_t(kP3NumIndirectSlots) * kP3IndirectStrideU32 * 4u options:opts];
        id<MTLBuffer> b_da  = [dev newBufferWithLength:256u options:opts];
        id<MTLBuffer> b_ga  = [dev newBufferWithLength:sizeof(P3Tb3Q3G64GroupedArgs) options:opts];

        if (!b_w13 || !b_w2 || !b_x || !b_ids || !b_wts || !b_xs || !b_hq || !b_ys || !b_out ||
            !b_cnt || !b_off || !b_cur || !b_ts || !b_rw || !b_inv || !b_tb || !b_ind || !b_da || !b_ga) {
            out_error = "Failed to allocate Metal buffers for grouped q3_g64 verify";
            return false;
        }

        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 24;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) {
            out_error = "Failed to create MTLResidencySet for grouped q3_g64 verify";
            return false;
        }
        for (id<MTLBuffer> b in @[b_w13, b_w2, b_x, b_ids, b_wts, b_xs, b_hq, b_ys, b_out,
                                  b_cnt, b_off, b_cur, b_ts, b_rw, b_inv, b_tb, b_ind, b_da, b_ga]) {
            [rset addAllocation:b];
        }
        [rset commit];
        [q4 addResidencySet:rset];

        LayerWeightPtrs lwp{};
        lwp.moe_scale_mode = kMoeScaleC4Inline4Bit;
        lwp.c4_exp_base = kC4ExpBaseDefault;
        lwp.c4_exp_base_w2 = kC4ExpBaseDefault;
        lwp.w13_moe_tiles = b_w13.gpuAddress;
        lwp.w2_moe_tiles = b_w2.gpuAddress;

        MoeScratchAddrs scr{};
        scr.x_sorted_gpu = b_xs.gpuAddress;
        scr.hq_gpu = b_hq.gpuAddress;
        scr.y_sorted_gpu = b_ys.gpuAddress;
        scr.expert_counts_gpu = b_cnt.gpuAddress;
        scr.expert_offsets_gpu = b_off.gpuAddress;
        scr.expert_cursor_gpu = b_cur.gpuAddress;
        scr.tok_sorted_gpu = b_ts.gpuAddress;
        scr.rw_sorted_gpu = b_rw.gpuAddress;
        scr.inv_order_gpu = b_inv.gpuAddress;
        scr.tiles_bucket_gpu = b_tb.gpuAddress;
        scr.indirect_args_gpu = b_ind.gpuAddress;
        scr.dispatch_args_gpu = b_da.gpuAddress;
        scr.dispatch_args_cpu = static_cast<uint8_t*>(b_da.contents);

        [alloc4 reset];
        [cb4 beginCommandBufferWithAllocator:alloc4];
        id<MTL4ComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
        disp.encode_tb3_q3_g64_batched_with_shared_w2(
            enc4, arg_table, lwp, scr, b_ga.gpuAddress, static_cast<uint8_t*>(b_ga.contents),
            B, num_experts, b_x.gpuAddress, b_ids.gpuAddress, b_wts.gpuAddress,
            b_out.gpuAddress, 0ull, nullptr, swiglu_limit, topk);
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

        const uint16_t* got = static_cast<const uint16_t*>(b_out.contents);
        double err2 = 0.0, ref2 = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            const double gv = double(bf_to_f(got[i]));
            const double d = gv - ref_out[i];
            err2 += d * d;
            ref2 += ref_out[i] * ref_out[i];
            max_abs = std::max(max_abs, std::fabs(d));
        }
        out_rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
        out_max_abs_err = max_abs;
        out_gpu_ms = gpu_ms;
        [q4 removeResidencySet:rset];
        return true;
    }
}

bool run_tb3_q3_g64_gpu_verify(
    const std::string& metal41_root_dir,
    bool is_w2,
    uint32_t M,
    const uint16_t* w_bf16,
    const uint16_t* x_bf16,
    const float* rw,
    float swiglu_limit,
    uint64_t& out_unpack_bit_mismatches,
    double& out_nax_rel_l2,
    double& out_nax_max_abs_err,
    double& out_gpu_ms,
    std::string& out_error)
{
    @autoreleasepool {
        if (M == 0u || M > 64u) {
            out_error = "run_tb3_q3_g64_gpu_verify requires 1 <= M <= 64";
            return false;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            out_error = "MTLCreateSystemDefaultDevice() returned nil";
            return false;
        }
        MoeDispatcher disp;
        if (!disp.init(dev, metal41_root_dir, out_error)) {
            return false;
        }

        NSError* err = nil;
        MTL4CommandQueueDescriptor* qd = [MTL4CommandQueueDescriptor new];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&err];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> arg_table = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!q4 || !cb4 || !alloc4 || !arg_table) {
            out_error = "Failed to initialize Metal 4.1 queue/CB/arg_table";
            return false;
        }

        const uint32_t M_pad = ((M + 15u) / 16u) * 16u;
        const uint32_t Nt = is_w2 ? kC4W2_64Nt : kC4W13Nt;
        const uint32_t Kt = is_w2 ? kC4W2_64Kt : kC4W13Kt;
        const uint32_t K  = is_w2 ? kMoeInter : kDim;
        const uint32_t N_out = is_w2 ? kDim : kMoeInter;
        const uint32_t N_unp = is_w2 ? kDim : (2u * kMoeInter);
        const size_t tiles_u32s = size_t(Nt) * Kt * kTb3Q3G64TileU32s;

        std::vector<uint32_t> tiles(tiles_u32s, 0u);
        std::vector<uint16_t> cpu_unpacked(size_t(N_unp) * K, 0u);
        std::vector<uint16_t> cpu_out(size_t(M) * N_out, 0u);
        if (is_w2) {
            pack_w2_q3_g64_bf16(1u, w_bf16, tiles.data());
            unpack_w2_q3_g64_bf16(1u, tiles.data(), cpu_unpacked.data());
            cpu_ref_q3_g64_w2(tiles.data(), 0u, x_bf16, M, cpu_out.data());
        } else {
            const uint16_t* w1 = w_bf16;
            const uint16_t* w3 = w_bf16 + size_t(kMoeInter) * kDim;
            pack_w13_q3_g64_bf16(1u, w1, w3, tiles.data());
            unpack_w13_q3_g64_bf16(1u, tiles.data(), cpu_unpacked.data(), cpu_unpacked.data() + size_t(kMoeInter) * kDim);
            cpu_ref_q3_g64_w13_swiglu(tiles.data(), 0u, x_bf16, rw, M, swiglu_limit, cpu_out.data());
        }

        id<MTLBuffer> b_tiles = [dev newBufferWithBytes:tiles.data()
                                                 length:tiles.size() * sizeof(uint32_t)
                                                options:MTLResourceStorageModeShared];
        std::vector<uint16_t> x_pad(size_t(M_pad) * K, 0u);
        std::memcpy(x_pad.data(), x_bf16, size_t(M) * K * sizeof(uint16_t));
        id<MTLBuffer> b_x = [dev newBufferWithBytes:x_pad.data()
                                             length:x_pad.size() * sizeof(uint16_t)
                                            options:MTLResourceStorageModeShared];
        std::vector<float> rw_vec(M_pad, 1.0f);
        if (rw) {
            std::memcpy(rw_vec.data(), rw, size_t(M) * sizeof(float));
        }
        id<MTLBuffer> b_rw = [dev newBufferWithBytes:rw_vec.data()
                                              length:rw_vec.size() * sizeof(float)
                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_unp = [dev newBufferWithLength:size_t(N_unp) * K * sizeof(uint16_t)
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out = [dev newBufferWithLength:size_t(M_pad) * N_out * sizeof(uint16_t)
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_args_unp = [dev newBufferWithLength:sizeof(P3Tb3Q3G64DispatchArgs)
                                                    options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_args_nax = [dev newBufferWithLength:sizeof(P3Tb3Q3G64DispatchArgs)
                                                    options:MTLResourceStorageModeShared];
        if (!b_tiles || !b_x || !b_rw || !b_unp || !b_out || !b_args_unp || !b_args_nax) {
            out_error = "Failed to allocate Metal buffers for q3_g64 GPU verify";
            return false;
        }

        P3Tb3Q3G64DispatchArgs a_unp{};
        a_unp.x_ptr       = b_x.gpuAddress;
        a_unp.w_tiles_ptr = b_tiles.gpuAddress;
        a_unp.out_ptr     = b_unp.gpuAddress;
        a_unp.rw_ptr      = b_rw.gpuAddress;
        a_unp.expert_id   = 0u;
        a_unp.num_experts = 1u;
        a_unp.M           = M;
        a_unp.M_pad       = M_pad;
        a_unp.Nt          = Nt;
        a_unp.Kt          = Kt;
        a_unp.is_w2       = is_w2 ? 1u : 0u;
        a_unp.swiglu_limit = swiglu_limit;
        std::memcpy(b_args_unp.contents, &a_unp, sizeof(a_unp));

        P3Tb3Q3G64DispatchArgs a_nax = a_unp;
        a_nax.out_ptr = b_out.gpuAddress;
        std::memcpy(b_args_nax.contents, &a_nax, sizeof(a_nax));

        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 8;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) {
            out_error = "Failed to create MTLResidencySet";
            return false;
        }
        [rset addAllocation:b_tiles];
        [rset addAllocation:b_x];
        [rset addAllocation:b_rw];
        [rset addAllocation:b_unp];
        [rset addAllocation:b_out];
        [rset addAllocation:b_args_unp];
        [rset addAllocation:b_args_nax];
        [rset commit];
        [q4 addResidencySet:rset];

        [alloc4 reset];
        [cb4 beginCommandBufferWithAllocator:alloc4];
        id<MTL4ComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
        disp.encode_tb3_q3_g64_unpack(enc4, arg_table, b_args_unp.gpuAddress, Nt, Kt);
        encode_dispatch_barrier(enc4);
        if (is_w2) {
            disp.encode_tb3_q3_g64_nax_w2(enc4, arg_table, b_args_nax.gpuAddress, M);
        } else {
            disp.encode_tb3_q3_g64_nax_w13(enc4, arg_table, b_args_nax.gpuAddress, M);
        }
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

        const uint16_t* gpu_unp = static_cast<const uint16_t*>(b_unp.contents);
        uint64_t mismatches = 0ULL;
        for (size_t i = 0; i < cpu_unpacked.size(); ++i) {
            if (gpu_unp[i] != cpu_unpacked[i]) {
                mismatches++;
            }
        }
        out_unpack_bit_mismatches = mismatches;

        const uint16_t* gpu_out = static_cast<const uint16_t*>(b_out.contents);
        double err2 = 0.0;
        double ref2 = 0.0;
        double max_abs = 0.0;
        for (size_t i = 0; i < cpu_out.size(); ++i) {
            uint32_t u_ref = uint32_t(cpu_out[i]) << 16u;
            uint32_t u_got = uint32_t(gpu_out[i]) << 16u;
            float f_ref = 0.0f, f_got = 0.0f;
            std::memcpy(&f_ref, &u_ref, sizeof(f_ref));
            std::memcpy(&f_got, &u_got, sizeof(f_got));
            const double d = double(f_got) - double(f_ref);
            err2 += d * d;
            ref2 += double(f_ref) * double(f_ref);
            max_abs = std::max(max_abs, std::fabs(d));
        }
        out_nax_rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
        out_nax_max_abs_err = max_abs;
        out_gpu_ms = gpu_ms;
        [q4 removeResidencySet:rset];
        return true;
    }
}

} // namespace omlx::v41::moe

// ============================================================================
// C ABI IMPLEMENTATION (libomlx_v41_p3_moe.dylib)
// ============================================================================

struct V41P3Context {
    id<MTLDevice>            device    = nil;
    id<MTLCommandQueue>      q3        = nil;
    id<MTL4CommandQueue>     q4        = nil;
    id<MTL4CommandBuffer>    cb4       = nil;
    id<MTL4CommandAllocator> alloc4    = nil;
    id<MTL4ArgumentTable>    arg_table = nil;
    omlx::v41::moe::MoeDispatcher dispatcher;
};

namespace {

double commit_wait_cb4(V41P3Context* ctx) {
    __block double gpu_ms = 0.0;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    MTL4CommitOptions* co = [MTL4CommitOptions new];
    [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        if (fb.error) {
            std::fprintf(stderr, "[v41_p3] MTL4 commit error: %s\n", fb.error.localizedDescription.UTF8String);
        }
        gpu_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
        dispatch_semaphore_signal(sem);
    }];
    id<MTL4CommandBuffer> cbs[1] = {ctx->cb4};
    [ctx->q4 commit:cbs count:1 options:co];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    return gpu_ms;
}

void gen_zipf_routing(
    uint32_t B,
    double alpha,
    uint32_t seed,
    std::vector<uint32_t>& ids,
    std::vector<float>& rw,
    uint32_t& out_unique)
{
    std::mt19937 rng(seed);
    constexpr uint32_t E = kNumExperts;
    ids.resize(size_t(B) * kTopK);
    rw.resize(size_t(B) * kTopK);

    std::vector<double> logw(E);
    for (uint32_t e = 0; e < E; ++e) {
        logw[e] = (alpha == 0.0) ? 0.0 : (-alpha * std::log(double(e + 1u)));
    }
    std::uniform_real_distribution<double> uni(1e-9, 1.0 - 1e-9);
    std::vector<uint32_t> counts(E, 0u);
    std::vector<std::pair<double, uint32_t>> sc(E);

    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t e = 0; e < E; ++e) {
            sc[e] = {logw[e] - std::log(-std::log(uni(rng))), e};
        }
        std::nth_element(sc.begin(), sc.begin() + kTopK, sc.end(),
                         [](const auto& a, const auto& c) { return a.first > c.first; });
        for (uint32_t k = 0; k < kTopK; ++k) {
            ids[size_t(b) * kTopK + k] = sc[k].second;
            rw[size_t(b) * kTopK + k]  = 0.25f;
            counts[sc[k].second]++;
        }
    }
    out_unique = 0u;
    for (uint32_t e = 0; e < E; ++e) {
        if (counts[e] > 0u) out_unique++;
    }
}

struct ScopedScratchBuffers {
    id<MTLBuffer> bXSort   = nil;
    id<MTLBuffer> bHq      = nil;
    id<MTLBuffer> bYSort   = nil;
    id<MTLBuffer> bCounts  = nil;
    id<MTLBuffer> bOffsets = nil;
    id<MTLBuffer> bCursor  = nil;
    id<MTLBuffer> bTokS    = nil;
    id<MTLBuffer> bRWS     = nil;
    id<MTLBuffer> bInv     = nil;
    id<MTLBuffer> bTiles   = nil;
    id<MTLBuffer> bInd     = nil;
    id<MTLBuffer> bArgs    = nil;
    id<MTLBuffer> bB1OutR  = nil;
    id<MTLBuffer> bShPG     = nil;
    id<MTLBuffer> bShPU     = nil;
    id<MTLBuffer> bShW2P    = nil;
    id<MTLBuffer> bCounts32 = nil;
    id<MTLBuffer> bExtTiles = nil;
    id<MTLBuffer> bExtInd   = nil;
    id<MTLBuffer> bExtArgs  = nil;

    omlx::v41::moe::MoeScratchAddrs addrs{};

    bool alloc(id<MTLDevice> dev, uint32_t max_B, uint32_t args_slots = 1u) {
        const size_t max_slots = size_t(max_B) * kTopK;
        bXSort   = [dev newBufferWithLength:(max_slots + 64u) * kDim * 2u         options:MTLResourceStorageModePrivate];
        bHq      = [dev newBufferWithLength:(max_slots + 64u) * kMoeInter * 2u    options:MTLResourceStorageModePrivate];
        bYSort   = [dev newBufferWithLength:(max_slots + 64u) * kDim * 2u         options:MTLResourceStorageModePrivate];
        bCounts  = [dev newBufferWithLength:kNumExperts * 4u                      options:MTLResourceStorageModePrivate];
        bOffsets = [dev newBufferWithLength:kNumExperts * 4u                      options:MTLResourceStorageModePrivate];
        bCursor  = [dev newBufferWithLength:kNumExperts * 4u                      options:MTLResourceStorageModePrivate];
        bTokS    = [dev newBufferWithLength:max_slots * 4u                        options:MTLResourceStorageModePrivate];
        bRWS     = [dev newBufferWithLength:max_slots * 4u                        options:MTLResourceStorageModePrivate];
        bInv     = [dev newBufferWithLength:max_slots * 4u                        options:MTLResourceStorageModePrivate];
        bTiles   = [dev newBufferWithLength:size_t(kP3NumBuckets) * kP3MaxTilesPerBucket * sizeof(TileDesc) options:MTLResourceStorageModePrivate];
        bInd     = [dev newBufferWithLength:kP3NumIndirectSlots * 12u             options:MTLResourceStorageModePrivate];
        bArgs    = [dev newBufferWithLength:size_t(args_slots) * 256u            options:MTLResourceStorageModeShared];
        bB1OutR  = [dev newBufferWithLength:kDim * 4u                             options:MTLResourceStorageModePrivate];
        bShPG    = [dev newBufferWithLength:2u * kMoeInter * 4u                   options:MTLResourceStorageModePrivate];
        bShPU    = [dev newBufferWithLength:2u * kMoeInter * 4u                   options:MTLResourceStorageModePrivate];
        bShW2P   = [dev newBufferWithLength:2u * kDim * 4u                        options:MTLResourceStorageModePrivate];
        bCounts32= [dev newBufferWithLength:kP3Counts32Bytes                      options:MTLResourceStorageModePrivate];
        bExtTiles= [dev newBufferWithLength:size_t(kP3ExtNumTilePools) * kP3MaxTilesPerBucket * sizeof(TileDesc) options:MTLResourceStorageModePrivate];
        bExtInd  = [dev newBufferWithLength:kP3ExtNumIndirectSlots * 12u          options:MTLResourceStorageModePrivate];
        bExtArgs = [dev newBufferWithLength:size_t(args_slots) * sizeof(P3MoeExtArgs) options:MTLResourceStorageModeShared];

        if (!bXSort || !bHq || !bYSort || !bCounts || !bOffsets || !bCursor || !bTokS || !bRWS ||
            !bInv || !bTiles || !bInd || !bArgs || !bB1OutR || !bShPG || !bShPU || !bShW2P ||
            !bCounts32 || !bExtTiles || !bExtInd || !bExtArgs) {
            return false;
        }
        addrs.x_sorted_gpu       = bXSort.gpuAddress;
        addrs.hq_gpu             = bHq.gpuAddress;
        addrs.y_sorted_gpu       = bYSort.gpuAddress;
        addrs.expert_counts_gpu  = bCounts.gpuAddress;
        addrs.expert_offsets_gpu = bOffsets.gpuAddress;
        addrs.expert_cursor_gpu  = bCursor.gpuAddress;
        addrs.tok_sorted_gpu     = bTokS.gpuAddress;
        addrs.rw_sorted_gpu      = bRWS.gpuAddress;
        addrs.inv_order_gpu      = bInv.gpuAddress;
        addrs.tiles_bucket_gpu   = bTiles.gpuAddress;
        addrs.indirect_args_gpu  = bInd.gpuAddress;
        addrs.dispatch_args_gpu  = bArgs.gpuAddress;
        addrs.dispatch_args_cpu  = bArgs.contents;
        addrs.dispatch_args_slots = args_slots;
        addrs.b1_out_routed_gpu  = bB1OutR.gpuAddress;
        addrs.b1_sh_part_g_gpu   = bShPG.gpuAddress;
        addrs.b1_sh_part_u_gpu   = bShPU.gpuAddress;
        addrs.b1_sh_w2_part_gpu  = bShW2P.gpuAddress;
        addrs.counts_32_gpu      = bCounts32.gpuAddress;
        addrs.ext_tiles_gpu      = bExtTiles.gpuAddress;
        addrs.ext_ind_gpu        = bExtInd.gpuAddress;
        addrs.ext_args_gpu       = bExtArgs.gpuAddress;
        addrs.ext_args_cpu       = bExtArgs.contents;
        return true;
    }

    void add_to_residency_set(id<MTLResidencySet> rset, const omlx::v41::moe::MoeDispatcher* dispatcher = nullptr) const {
        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{
            bXSort, bHq, bYSort, bCounts, bOffsets, bCursor, bTokS, bRWS,
            bInv, bTiles, bInd, bArgs, bB1OutR, bShPG, bShPU, bShW2P,
            bCounts32, bExtTiles, bExtInd, bExtArgs}) {
            if (b) [rset addAllocation:b];
        }
        if (dispatcher != nullptr) {
            dispatcher->register_internal_allocations(rset);
        }
    }
};

} // namespace

extern "C" {

V41P3Context* v41_p3_create(const char* metal41_root_dir, char* err_buf, size_t err_buf_len) {
    @autoreleasepool {
        auto set_err = [&](const std::string& msg) {
            if (err_buf && err_buf_len > 0) {
                std::snprintf(err_buf, err_buf_len, "%s", msg.c_str());
            }
        };
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            set_err("MTLCreateSystemDefaultDevice() returned nil");
            return nullptr;
        }
        auto* ctx = new V41P3Context();
        ctx->device = dev;
        ctx->q3 = [dev newCommandQueue];
        NSError* err = nil;
        MTL4CommandQueueDescriptor* qd = [MTL4CommandQueueDescriptor new];
        ctx->q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&err];
        if (!ctx->q4) {
            set_err(err ? std::string([[err localizedDescription] UTF8String]) : "Failed to create MTL4CommandQueue");
            delete ctx;
            return nullptr;
        }
        ctx->cb4    = [dev newCommandBuffer];
        ctx->alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        ctx->arg_table = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!ctx->cb4 || !ctx->alloc4 || !ctx->arg_table) {
            set_err("Failed to create MTL4 command buffer / allocator / argument table");
            delete ctx;
            return nullptr;
        }

        std::string init_err;
        if (!ctx->dispatcher.init(dev, metal41_root_dir ? metal41_root_dir : "", init_err)) {
            set_err(init_err);
            delete ctx;
            return nullptr;
        }
        return ctx;
    }
}

void v41_p3_destroy(V41P3Context* ctx) {
    @autoreleasepool {
        delete ctx;
    }
}

uint32_t v41_p3_pso_count(const V41P3Context* ctx) {
    return ctx ? ctx->dispatcher.num_psos_compiled() : 0u;
}

uint32_t v41_p3_pso_total_count(const V41P3Context* ctx) {
    return ctx ? ctx->dispatcher.num_psos_total_compiled() : 0u;
}

void v41_p3_analyze_scales(
    const uint8_t* scales,
    size_t count,
    uint8_t c4_exp_base,
    uint8_t high_kv_mode,
    struct V41P3ScaleStatsC* out_stats)
{
    if (!out_stats) return;
    const auto st = omlx::v41::moe::analyze_moe_scales(scales, count, c4_exp_base, high_kv_mode != 0u);
    out_stats->total_scales      = st.total_scales;
    out_stats->c4_outside_count  = st.c4_outside_count;
    out_stats->b2_escape_count   = st.b2_escape_count;
    out_stats->min_sc            = st.min_sc;
    out_stats->max_sc            = st.max_sc;
    out_stats->distinct_count    = st.distinct_count;
    out_stats->tgbf16_safe_2_252 = st.tgbf16_safe_2_252;
    out_stats->recommended_mode  = static_cast<uint8_t>(st.recommended_mode);
}

uint64_t v41_p3_pack_w13_c4(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    uint8_t c4_exp_base)
{
    return omlx::v41::moe::pack_w13_c4(num_experts, w1_fp4, s1_u8, w3_fp4, s3_u8, out_tiles, c4_exp_base);
}

uint64_t v41_p3_pack_w2_c4(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    uint8_t c4_exp_base)
{
    return omlx::v41::moe::pack_w2_c4(num_experts, w2_fp4, s2_u8, out_tiles, c4_exp_base);
}

void v41_p3_unpack_w13_c4(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8,
    uint8_t c4_exp_base)
{
    omlx::v41::moe::unpack_w13_c4(num_experts, in_tiles, out_w1_fp4, out_s1_u8, out_w3_fp4, out_s3_u8, c4_exp_base);
}

void v41_p3_unpack_w2_c4(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8,
    uint8_t c4_exp_base)
{
    omlx::v41::moe::unpack_w2_c4(num_experts, in_tiles, out_w2_fp4, out_s2_u8, c4_exp_base);
}

uint64_t v41_p3_pack_w13_b2(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    uint8_t** out_csr_ptr,
    size_t* out_csr_bytes)
{
    std::vector<uint8_t> blob;
    const uint64_t esc = omlx::v41::moe::pack_w13_b2(num_experts, w1_fp4, s1_u8, w3_fp4, s3_u8, out_tiles, blob);
    uint8_t* raw = static_cast<uint8_t*>(std::malloc(blob.size()));
    if (raw) std::memcpy(raw, blob.data(), blob.size());
    if (out_csr_ptr)   *out_csr_ptr   = raw;
    if (out_csr_bytes) *out_csr_bytes = blob.size();
    return esc;
}

uint64_t v41_p3_pack_w2_b2(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    uint8_t** out_csr_ptr,
    size_t* out_csr_bytes)
{
    std::vector<uint8_t> blob;
    const uint64_t esc = omlx::v41::moe::pack_w2_b2(num_experts, w2_fp4, s2_u8, out_tiles, blob);
    uint8_t* raw = static_cast<uint8_t*>(std::malloc(blob.size()));
    if (raw) std::memcpy(raw, blob.data(), blob.size());
    if (out_csr_ptr)   *out_csr_ptr   = raw;
    if (out_csr_bytes) *out_csr_bytes = blob.size();
    return esc;
}

uint64_t v41_p3_pack_w13_b2_sparse_dir(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    uint8_t** out_dir_ptr,
    size_t* out_dir_bytes)
{
    std::vector<uint8_t> csr_blob;
    const uint64_t esc = omlx::v41::moe::pack_w13_b2(num_experts, w1_fp4, s1_u8, w3_fp4, s3_u8, out_tiles, csr_blob);
    std::vector<uint8_t> dir_blob = omlx::v41::moe::convert_b2_csr_to_sparse_dir(csr_blob);
    if (dir_blob.empty()) {
        if (out_dir_ptr)   *out_dir_ptr   = nullptr;
        if (out_dir_bytes) *out_dir_bytes = 0u;
        return kP3C4InvalidExpBase;
    }
    uint8_t* raw = static_cast<uint8_t*>(std::malloc(dir_blob.size()));
    if (!raw) {
        if (out_dir_ptr)   *out_dir_ptr   = nullptr;
        if (out_dir_bytes) *out_dir_bytes = 0u;
        return kP3C4InvalidExpBase;
    }
    std::memcpy(raw, dir_blob.data(), dir_blob.size());
    if (out_dir_ptr)   *out_dir_ptr   = raw;
    if (out_dir_bytes) *out_dir_bytes = dir_blob.size();
    return esc;
}

uint64_t v41_p3_pack_w2_b2_sparse_dir(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    uint8_t** out_dir_ptr,
    size_t* out_dir_bytes)
{
    return v41_p3_pack_w2_b2_sparse_dir_base(
        num_experts, w2_fp4, s2_u8, out_tiles, out_dir_ptr, out_dir_bytes, kP3B2ScaleBase);
}

uint8_t v41_p3_select_optimal_b2_base(
    const uint8_t* scales,
    size_t count,
    uint8_t min_base,
    uint8_t max_base)
{
    return omlx::v41::moe::select_optimal_b2_base(scales, count, min_base, max_base);
}

uint64_t v41_p3_pack_w13_b2_sparse_dir_base(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    uint8_t** out_dir_ptr,
    size_t* out_dir_bytes,
    uint8_t scale_base)
{
    std::vector<uint8_t> csr_blob;
    const uint64_t esc = omlx::v41::moe::pack_w13_b2(
        num_experts, w1_fp4, s1_u8, w3_fp4, s3_u8, out_tiles, csr_blob, 0u, scale_base);
    std::vector<uint8_t> dir_blob = omlx::v41::moe::convert_b2_csr_to_sparse_dir(csr_blob);
    if (dir_blob.empty()) {
        if (out_dir_ptr)   *out_dir_ptr   = nullptr;
        if (out_dir_bytes) *out_dir_bytes = 0u;
        return kP3C4InvalidExpBase;
    }
    uint8_t* raw = static_cast<uint8_t*>(std::malloc(dir_blob.size()));
    if (!raw) {
        if (out_dir_ptr)   *out_dir_ptr   = nullptr;
        if (out_dir_bytes) *out_dir_bytes = 0u;
        return kP3C4InvalidExpBase;
    }
    std::memcpy(raw, dir_blob.data(), dir_blob.size());
    if (out_dir_ptr)   *out_dir_ptr   = raw;
    if (out_dir_bytes) *out_dir_bytes = dir_blob.size();
    return esc;
}

uint64_t v41_p3_pack_w2_b2_sparse_dir_base(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    uint8_t** out_dir_ptr,
    size_t* out_dir_bytes,
    uint8_t scale_base)
{
    std::vector<uint8_t> csr_blob;
    const uint64_t esc = omlx::v41::moe::pack_w2_b2(
        num_experts, w2_fp4, s2_u8, out_tiles, csr_blob, 0u, scale_base);
    std::vector<uint8_t> dir_blob = omlx::v41::moe::convert_b2_csr_to_sparse_dir(csr_blob);
    if (dir_blob.empty()) {
        if (out_dir_ptr)   *out_dir_ptr   = nullptr;
        if (out_dir_bytes) *out_dir_bytes = 0u;
        return kP3C4InvalidExpBase;
    }
    uint8_t* raw = static_cast<uint8_t*>(std::malloc(dir_blob.size()));
    if (!raw) {
        if (out_dir_ptr)   *out_dir_ptr   = nullptr;
        if (out_dir_bytes) *out_dir_bytes = 0u;
        return kP3C4InvalidExpBase;
    }
    std::memcpy(raw, dir_blob.data(), dir_blob.size());
    if (out_dir_ptr)   *out_dir_ptr   = raw;
    if (out_dir_bytes) *out_dir_bytes = dir_blob.size();
    return esc;
}

void v41_p3_unpack_w13_b2_base(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8,
    uint8_t scale_base)
{
    omlx::v41::moe::unpack_w13_b2(
        num_experts, in_tiles, in_csr_blob, out_w1_fp4, out_s1_u8, out_w3_fp4, out_s3_u8, scale_base);
}

void v41_p3_unpack_w2_b2_base(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8,
    uint8_t scale_base)
{
    omlx::v41::moe::unpack_w2_b2(num_experts, in_tiles, in_csr_blob, out_w2_fp4, out_s2_u8, scale_base);
}

int v41_p3_run_single_layer_up2(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint32_t topk,
    uint8_t scale_mode,
    uint8_t c4_exp_base_w13,
    uint8_t c4_exp_base_w2,
    uint32_t ext_flags,
    uint32_t two_bn64_min_nt_b,
    uint8_t allow_direct_m16,
    uint8_t unique_topk_per_tok,
    float swiglu_limit,
    const uint16_t* x_bf16,
    const uint32_t* topk_ids,
    const float* topk_w,
    const uint32_t* w13_tiles, size_t w13_tiles_bytes,
    const uint8_t*  w13_csr,   size_t w13_csr_bytes,
    const uint32_t* w2_tiles,  size_t w2_tiles_bytes,
    const uint8_t*  w2_csr,    size_t w2_csr_bytes,
    const uint16_t* shared_out_bf16,
    const uint16_t* mhc_h_old_bf16,
    const float*    mhc_post_in,
    const float*    mhc_comb_in,
    uint16_t* out_bf16,
    uint16_t* out_mhc_h_new_bf16,
    uint32_t* out_counts32_u32,
    double* out_gpu_ms)
{
    if (!ctx || B == 0u || B > kMaxPrefillChunk || num_experts == 0u || num_experts > kNumExperts || topk == 0u || topk > kTopK) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = ctx->device;
        id<MTLBuffer> bX     = [dev newBufferWithBytes:x_bf16 length:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIds   = [dev newBufferWithBytes:topk_ids length:size_t(B) * topk * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWts   = [dev newBufferWithBytes:topk_w length:size_t(B) * topk * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW13   = [dev newBufferWithBytes:w13_tiles length:w13_tiles_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW2    = [dev newBufferWithBytes:w2_tiles  length:w2_tiles_bytes  options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC13   = (w13_csr && w13_csr_bytes > 0u)
            ? [dev newBufferWithBytes:w13_csr length:w13_csr_bytes options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bC2    = (w2_csr && w2_csr_bytes > 0u)
            ? [dev newBufferWithBytes:w2_csr length:w2_csr_bytes options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bShOut = (shared_out_bf16 != nullptr)
            ? [dev newBufferWithBytes:shared_out_bf16 length:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bOut   = [dev newBufferWithLength:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];

        const bool want_mhc = (mhc_h_old_bf16 != nullptr && mhc_post_in != nullptr &&
                               mhc_comb_in != nullptr && out_mhc_h_new_bf16 != nullptr);
        id<MTLBuffer> bHOld = want_mhc
            ? [dev newBufferWithBytes:mhc_h_old_bf16 length:size_t(B) * 4u * kDim * 2u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bPost = want_mhc
            ? [dev newBufferWithBytes:mhc_post_in length:size_t(B) * 4u * 4u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bComb = want_mhc
            ? [dev newBufferWithBytes:mhc_comb_in length:size_t(B) * 16u * 4u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bHNew = want_mhc
            ? [dev newBufferWithLength:size_t(B) * 4u * kDim * 2u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bC32Read = (out_counts32_u32 != nullptr)
            ? [dev newBufferWithLength:kP3Counts32Bytes options:MTLResourceStorageModeShared] : nil;

        ScopedScratchBuffers scratch;
        if (!scratch.alloc(dev, B, 1u)) return -2;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 40;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -3;
        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{bX, bIds, bWts, bW13, bW2, bC13, bC2, bShOut, bOut, bHOld, bPost, bComb, bHNew, bC32Read}) {
            if (b) [rset addAllocation:b];
        }
        scratch.add_to_residency_set(rset, &ctx->dispatcher);
        [rset commit];
        [ctx->q4 addResidencySet:rset];

        auto sc = scratch.addrs;
        sc.ext_flags = ext_flags;
        sc.two_bn64_min_nt_b = (two_bn64_min_nt_b > 0u) ? two_bn64_min_nt_b : kP3TwoBn64MinNtBDefault;
        if (bC32Read != nil) {
            std::memset(bC32Read.contents, 0x5A, kP3Counts32Bytes);
            sc.counts_32_gpu = bC32Read.gpuAddress;
        }
        if (want_mhc) {
            sc.mhc_h_old_gpu = bHOld.gpuAddress;
            sc.mhc_post_in_gpu = bPost.gpuAddress;
            sc.mhc_comb_in_gpu = bComb.gpuAddress;
            sc.mhc_h_new_gpu = bHNew.gpuAddress;
        }

        LayerWeightPtrs layer{};
        layer.w13_moe_tiles    = bW13.gpuAddress;
        layer.w2_moe_tiles     = bW2.gpuAddress;
        layer.w13_b2_delta_csr = bC13 ? bC13.gpuAddress : 0ull;
        layer.w2_b2_delta_csr  = bC2  ? bC2.gpuAddress  : 0ull;
        layer.c4_exp_base      = c4_exp_base_w13;
        layer.c4_exp_base_w2   = c4_exp_base_w2;
        layer.moe_scale_mode   = scale_mode;

        [ctx->alloc4 reset];
        [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
        id<MTL4ComputeCommandEncoder> enc = [ctx->cb4 computeCommandEncoder];
        ctx->dispatcher.encode_batched_with_shared_w2(
            enc, ctx->arg_table, layer, sc,
            B, num_experts,
            bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOut.gpuAddress,
            bShOut ? bShOut.gpuAddress : 0ull,
            nullptr, swiglu_limit, /*poison_inv=*/false, topk,
            allow_direct_m16 != 0u, unique_topk_per_tok != 0u);
        [enc endEncoding];
        [ctx->cb4 endCommandBuffer];
        const double ms = commit_wait_cb4(ctx);
        [ctx->q4 removeResidencySet:rset];

        if (out_bf16) std::memcpy(out_bf16, bOut.contents, size_t(B) * kDim * 2u);
        if (want_mhc) std::memcpy(out_mhc_h_new_bf16, bHNew.contents, size_t(B) * 4u * kDim * 2u);
        if (bC32Read != nil) std::memcpy(out_counts32_u32, bC32Read.contents, kP3Counts32Bytes);
        if (out_gpu_ms) *out_gpu_ms = ms;
        return 0;
    }
}

int v41_p3_run_single_layer_ext(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint32_t topk,
    uint8_t scale_mode,
    uint8_t c4_exp_base_w13,
    uint8_t c4_exp_base_w2,
    uint8_t allow_direct_m16,
    uint8_t use_b1_160tg,
    float swiglu_limit,
    const uint16_t* x_bf16,
    const uint32_t* topk_ids,
    const float* topk_w,
    const uint32_t* w13_tiles, size_t w13_tiles_bytes,
    const uint8_t*  w13_csr,   size_t w13_csr_bytes,
    const uint32_t* w2_tiles,  size_t w2_tiles_bytes,
    const uint8_t*  w2_csr,    size_t w2_csr_bytes,
    const uint16_t* shared_out_bf16,
    uint16_t* out_bf16,
    double* out_gpu_ms)
{
    if (!ctx || B == 0u || B > kMaxPrefillChunk || num_experts == 0u || num_experts > kNumExperts || topk == 0u || topk > kTopK) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = ctx->device;
        id<MTLBuffer> bX    = [dev newBufferWithBytes:x_bf16 length:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIds  = [dev newBufferWithBytes:topk_ids length:size_t(B) * topk * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWts  = [dev newBufferWithBytes:topk_w length:size_t(B) * topk * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW13  = [dev newBufferWithBytes:w13_tiles length:w13_tiles_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW2   = [dev newBufferWithBytes:w2_tiles  length:w2_tiles_bytes  options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC13  = (w13_csr && w13_csr_bytes > 0u)
            ? [dev newBufferWithBytes:w13_csr length:w13_csr_bytes options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bC2   = (w2_csr && w2_csr_bytes > 0u)
            ? [dev newBufferWithBytes:w2_csr length:w2_csr_bytes options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bShOut = (shared_out_bf16 != nullptr)
            ? [dev newBufferWithBytes:shared_out_bf16 length:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bOut  = [dev newBufferWithLength:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];

        ScopedScratchBuffers scratch;
        if (!scratch.alloc(dev, B, 1u)) return -2;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -3;

        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{bX, bIds, bWts, bW13, bW2, bC13, bC2, bShOut, bOut}) {
            if (b) [rset addAllocation:b];
        }
        scratch.add_to_residency_set(rset);
        [rset commit];
        [ctx->q4 addResidencySet:rset];

        LayerWeightPtrs layer{};
        layer.w13_moe_tiles    = bW13.gpuAddress;
        layer.w2_moe_tiles     = bW2.gpuAddress;
        layer.w13_b2_delta_csr = bC13 ? bC13.gpuAddress : 0ull;
        layer.w2_b2_delta_csr  = bC2  ? bC2.gpuAddress  : 0ull;
        layer.c4_exp_base      = c4_exp_base_w13;
        layer.c4_exp_base_w2   = c4_exp_base_w2;
        layer.moe_scale_mode   = scale_mode;

        [ctx->alloc4 reset];
        [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
        id<MTL4ComputeCommandEncoder> enc = [ctx->cb4 computeCommandEncoder];
        if (B == 1u) {
            if (use_b1_160tg != 0u) {
                auto sc = scratch.addrs;
                if (bShOut) sc.b1_sh_w2_part_gpu = bShOut.gpuAddress;
                ctx->dispatcher.prepare_b1_args(
                    layer, sc,
                    bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOut.gpuAddress,
                    bShOut ? 3u : 0u, swiglu_limit, topk, num_experts);
                ctx->dispatcher.encode_b1_w13_only(enc, ctx->arg_table, layer, sc, topk);
                [enc barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
                ctx->dispatcher.encode_b1_w2_160tg_6sg_fused_add(enc, ctx->arg_table, layer, sc, topk);
            } else {
                auto sc = scratch.addrs;
                if (bShOut) {
                    sc.b1_sh_w2_part_gpu = bShOut.gpuAddress;
                    ctx->dispatcher.prepare_b1_args(
                        layer, sc,
                        bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOut.gpuAddress,
                        3u, swiglu_limit, topk, num_experts);
                    ctx->dispatcher.encode_b1_routed_fused_add(enc, ctx->arg_table, layer, sc, topk);
                } else {
                    ctx->dispatcher.encode_b1(
                        enc, ctx->arg_table, layer, sc,
                        bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOut.gpuAddress,
                        false, swiglu_limit, topk, num_experts);
                }
            }
        } else {
            ctx->dispatcher.encode_batched(
                enc, ctx->arg_table, layer, scratch.addrs,
                B, num_experts,
                bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOut.gpuAddress,
                bShOut ? bShOut.gpuAddress : 0ull,
                swiglu_limit, /*poison_inv=*/true, topk, allow_direct_m16 != 0u);
        }
        [enc endEncoding];
        [ctx->cb4 endCommandBuffer];

        const double ms = commit_wait_cb4(ctx);
        [ctx->q4 removeResidencySet:rset];

        std::memcpy(out_bf16, bOut.contents, size_t(B) * kDim * 2u);
        if (out_gpu_ms) *out_gpu_ms = ms;
        return 0;
    }
}

void v41_p3_free_buf(void* ptr) {
    std::free(ptr);
}

void v41_p3_unpack_w13_b2(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8)
{
    omlx::v41::moe::unpack_w13_b2(num_experts, in_tiles, in_csr_blob, out_w1_fp4, out_s1_u8, out_w3_fp4, out_s3_u8);
}

void v41_p3_unpack_w2_b2(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8)
{
    omlx::v41::moe::unpack_w2_b2(num_experts, in_tiles, in_csr_blob, out_w2_fp4, out_s2_u8);
}

int v41_p3_run_single_layer(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint8_t scale_mode,
    uint8_t c4_exp_base,
    float swiglu_limit,
    const uint16_t* x_bf16,
    const uint32_t* topk_ids,
    const float* topk_w,
    const uint32_t* w13_tiles, size_t w13_tiles_bytes,
    const uint8_t*  w13_csr,   size_t w13_csr_bytes,
    const uint32_t* w2_tiles,  size_t w2_tiles_bytes,
    const uint8_t*  w2_csr,    size_t w2_csr_bytes,
    const uint8_t*  sh_w1_fp8, const uint8_t* sh_s1_2d,
    const uint8_t*  sh_w3_fp8, const uint8_t* sh_s3_2d,
    const uint8_t*  sh_w2_fp8, const uint8_t* sh_s2_2d,
    uint16_t* out_bf16,
    double* out_gpu_ms)
{
    if (!ctx || B == 0u || B > kMaxPrefillChunk || num_experts == 0u || num_experts > kNumExperts) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = ctx->device;
        id<MTLBuffer> bX    = [dev newBufferWithBytes:x_bf16 length:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIds  = [dev newBufferWithBytes:topk_ids length:size_t(B) * kTopK * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWts  = [dev newBufferWithBytes:topk_w length:size_t(B) * kTopK * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW13  = [dev newBufferWithBytes:w13_tiles length:w13_tiles_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW2   = [dev newBufferWithBytes:w2_tiles  length:w2_tiles_bytes  options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC13  = (w13_csr && w13_csr_bytes > 0u)
            ? [dev newBufferWithBytes:w13_csr length:w13_csr_bytes options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bC2   = (w2_csr && w2_csr_bytes > 0u)
            ? [dev newBufferWithBytes:w2_csr length:w2_csr_bytes options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bOut  = [dev newBufferWithLength:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];

        const bool has_shared = (B == 1u && sh_w1_fp8 && sh_s1_2d && sh_w3_fp8 && sh_s3_2d && sh_w2_fp8 && sh_s2_2d);
        id<MTLBuffer> bSh1 = nil, bSh3 = nil, bSh2 = nil, bS1 = nil, bS3 = nil, bS2 = nil;
        if (has_shared) {
            const size_t sh_w_bytes = size_t(kMoeInter) * kDim;
            bSh1 = [dev newBufferWithBytes:sh_w1_fp8 length:sh_w_bytes options:MTLResourceStorageModeShared];
            bSh3 = [dev newBufferWithBytes:sh_w3_fp8 length:sh_w_bytes options:MTLResourceStorageModeShared];
            bSh2 = [dev newBufferWithBytes:sh_w2_fp8 length:sh_w_bytes options:MTLResourceStorageModeShared];
            bS1  = [dev newBufferWithBytes:sh_s1_2d  length:72u * 160u options:MTLResourceStorageModeShared];
            bS3  = [dev newBufferWithBytes:sh_s3_2d  length:72u * 160u options:MTLResourceStorageModeShared];
            bS2  = [dev newBufferWithBytes:sh_s2_2d  length:160u * 72u options:MTLResourceStorageModeShared];
        }

        ScopedScratchBuffers scratch;
        if (!scratch.alloc(dev, B, 1u)) return -2;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -3;

        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{
            bX, bIds, bWts, bW13, bW2, bC13, bC2, bOut, bSh1, bSh3, bSh2, bS1, bS3, bS2}) {
            if (b) [rset addAllocation:b];
        }
        scratch.add_to_residency_set(rset);
        [rset commit];
        [ctx->q4 addResidencySet:rset];

        LayerWeightPtrs layer{};
        layer.w13_moe_tiles    = bW13.gpuAddress;
        layer.w2_moe_tiles     = bW2.gpuAddress;
        layer.w13_b2_delta_csr = bC13 ? bC13.gpuAddress : 0ull;
        layer.w2_b2_delta_csr  = bC2  ? bC2.gpuAddress  : 0ull;
        layer.c4_exp_base      = c4_exp_base;
        layer.moe_scale_mode   = scale_mode;
        if (has_shared) {
            layer.shared_w1_w   = bSh1.gpuAddress;
            layer.shared_w3_w   = bSh3.gpuAddress;
            layer.shared_w2_w   = bSh2.gpuAddress;
            layer.shared_w1_s2d = bS1.gpuAddress;
            layer.shared_w3_s2d = bS3.gpuAddress;
            layer.shared_w2_s2d = bS2.gpuAddress;
        }

        [ctx->alloc4 reset];
        [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
        id<MTL4ComputeCommandEncoder> enc = [ctx->cb4 computeCommandEncoder];
        if (B == 1u) {
            ctx->dispatcher.encode_b1(
                enc, ctx->arg_table, layer, scratch.addrs,
                bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOut.gpuAddress,
                has_shared, swiglu_limit);
        } else {
            ctx->dispatcher.encode_batched(
                enc, ctx->arg_table, layer, scratch.addrs,
                B, num_experts,
                bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOut.gpuAddress,
                0ull, swiglu_limit, /*poison_inv=*/true);
        }
        [enc endEncoding];
        [ctx->cb4 endCommandBuffer];

        const double ms = commit_wait_cb4(ctx);
        [ctx->q4 removeResidencySet:rset];

        std::memcpy(out_bf16, bOut.contents, size_t(B) * kDim * 2u);
        if (out_gpu_ms) *out_gpu_ms = ms;
        return 0;
    }
}

int v41_p3_run_w13_fp32(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint8_t scale_mode,
    uint8_t c4_exp_base,
    const uint16_t* x_bf16,
    const uint32_t* topk_ids,
    const uint32_t* w13_tiles, size_t w13_tiles_bytes,
    const uint8_t*  w13_csr,   size_t w13_csr_bytes,
    float* out_fp32)
{
    if (!ctx || B == 0u || B > kMaxPrefillChunk || num_experts == 0u || num_experts > kNumExperts) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = ctx->device;
        const size_t M_slots = size_t(B) * kTopK;
        id<MTLBuffer> bX    = [dev newBufferWithBytes:x_bf16 length:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIds  = [dev newBufferWithBytes:topk_ids length:M_slots * 4u options:MTLResourceStorageModeShared];
        std::vector<float> dummy_w(M_slots, 1.0f);
        id<MTLBuffer> bWts  = [dev newBufferWithBytes:dummy_w.data() length:M_slots * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW13  = [dev newBufferWithBytes:w13_tiles length:w13_tiles_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC13  = (w13_csr && w13_csr_bytes > 0u)
            ? [dev newBufferWithBytes:w13_csr length:w13_csr_bytes options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bHFP32   = [dev newBufferWithLength:(M_slots + 64u) * 2u * kMoeInter * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bOutFP32 = [dev newBufferWithLength:M_slots * 2u * kMoeInter * 4u options:MTLResourceStorageModeShared];

        ScopedScratchBuffers scratch;
        if (!scratch.alloc(dev, B, 1u)) return -2;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{bX, bIds, bWts, bW13, bC13, bHFP32, bOutFP32}) {
            if (b) [rset addAllocation:b];
        }
        scratch.add_to_residency_set(rset);
        [rset commit];
        [ctx->q4 addResidencySet:rset];

        LayerWeightPtrs layer{};
        layer.w13_moe_tiles    = bW13.gpuAddress;
        layer.w13_b2_delta_csr = bC13 ? bC13.gpuAddress : 0ull;
        layer.c4_exp_base      = c4_exp_base;
        layer.moe_scale_mode   = scale_mode;

        [ctx->alloc4 reset];
        [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
        id<MTL4ComputeCommandEncoder> enc = [ctx->cb4 computeCommandEncoder];
        ctx->dispatcher.encode_w13_fp32_verify(
            enc, ctx->arg_table, layer, scratch.addrs,
            B, num_experts,
            bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress,
            bHFP32.gpuAddress, bOutFP32.gpuAddress);
        [enc endEncoding];
        [ctx->cb4 endCommandBuffer];

        commit_wait_cb4(ctx);
        [ctx->q4 removeResidencySet:rset];

        std::memcpy(out_fp32, bOutFP32.contents, M_slots * 2u * kMoeInter * 4u);
        return 0;
    }
}

int v41_p3_run_w2_fp32(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint8_t scale_mode,
    uint8_t c4_exp_base,
    const uint16_t* hq_bf16,
    const uint32_t* topk_ids,
    const uint32_t* w2_tiles, size_t w2_tiles_bytes,
    const uint8_t*  w2_csr,   size_t w2_csr_bytes,
    float* out_fp32)
{
    if (!ctx || B == 0u || B > kMaxPrefillChunk || num_experts == 0u || num_experts > kNumExperts) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = ctx->device;
        const size_t M_slots = size_t(B) * kTopK;
        id<MTLBuffer> bHqIn = [dev newBufferWithBytes:hq_bf16 length:M_slots * kMoeInter * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIds  = [dev newBufferWithBytes:topk_ids length:M_slots * 4u options:MTLResourceStorageModeShared];
        std::vector<float> dummy_w(M_slots, 1.0f);
        id<MTLBuffer> bWts  = [dev newBufferWithBytes:dummy_w.data() length:M_slots * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW2   = [dev newBufferWithBytes:w2_tiles length:w2_tiles_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC2   = (w2_csr && w2_csr_bytes > 0u)
            ? [dev newBufferWithBytes:w2_csr length:w2_csr_bytes options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bYFP32   = [dev newBufferWithLength:(M_slots + 64u) * kDim * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bOutFP32 = [dev newBufferWithLength:size_t(B) * kDim * 4u options:MTLResourceStorageModeShared];

        ScopedScratchBuffers scratch;
        if (!scratch.alloc(dev, B, 1u)) return -2;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{bHqIn, bIds, bWts, bW2, bC2, bYFP32, bOutFP32}) {
            if (b) [rset addAllocation:b];
        }
        scratch.add_to_residency_set(rset);
        [rset commit];
        [ctx->q4 addResidencySet:rset];

        LayerWeightPtrs layer{};
        layer.w2_moe_tiles    = bW2.gpuAddress;
        layer.w2_b2_delta_csr = bC2 ? bC2.gpuAddress : 0ull;
        layer.c4_exp_base     = c4_exp_base;
        layer.moe_scale_mode  = scale_mode;

        [ctx->alloc4 reset];
        [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
        id<MTL4ComputeCommandEncoder> enc = [ctx->cb4 computeCommandEncoder];
        ctx->dispatcher.encode_w2_fp32_verify(
            enc, ctx->arg_table, layer, scratch.addrs,
            B, num_experts,
            bHqIn.gpuAddress, bIds.gpuAddress, bWts.gpuAddress,
            bYFP32.gpuAddress, bOutFP32.gpuAddress);
        [enc endEncoding];
        [ctx->cb4 endCommandBuffer];

        commit_wait_cb4(ctx);
        [ctx->q4 removeResidencySet:rset];

        std::memcpy(out_fp32, bOutFP32.contents, size_t(B) * kDim * 4u);
        return 0;
    }
}

int v41_p3_bench_b1_cold40l(
    V41P3Context* ctx,
    uint8_t with_shared_concurrent,
    struct V41P3BenchResultC* out_res)
{
    if (!ctx || !out_res) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = ctx->device;
        const size_t w13_bytes = omlx::v41::moe::w13_c4_packed_bytes(kNumExperts); // 4,671,406,080 B
        const size_t w2_bytes  = omlx::v41::moe::w2_c4_packed_bytes(kNumExperts);  // 2,335,703,040 B

        uint32_t st = 0xCAFE1234u;
        auto xs = [&]() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };

        id<MTLBuffer> sW13 = [dev newBufferWithLength:w13_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> sW2  = [dev newBufferWithLength:w2_bytes  options:MTLResourceStorageModeShared];
        if (!sW13 || !sW2) return -2;
        {
            auto* p1 = static_cast<uint32_t*>(sW13.contents);
            for (size_t i = 0; i < w13_bytes / 4u; ++i) p1[i] = ((i % kC4TileU32s) < 32u) ? 0x78777877u : xs(); // 113+7/8 -> 120/121
            auto* p2 = static_cast<uint32_t*>(sW2.contents);
            for (size_t i = 0; i < w2_bytes / 4u; ++i)  p2[i] = ((i % kC4TileU32s) < 32u) ? 0x78777877u : xs();
        }
        id<MTLBuffer> bW13 = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sW13); sW13 = nil;
        id<MTLBuffer> bW2  = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sW2);  sW2  = nil;

        const size_t sh_1l = size_t(kMoeInter) * kDim;
        id<MTLBuffer> sSh1 = [dev newBufferWithLength:kNumLayers * sh_1l options:MTLResourceStorageModeShared];
        id<MTLBuffer> sSh3 = [dev newBufferWithLength:kNumLayers * sh_1l options:MTLResourceStorageModeShared];
        id<MTLBuffer> sSh2 = [dev newBufferWithLength:kNumLayers * sh_1l options:MTLResourceStorageModeShared];
        id<MTLBuffer> sS1  = [dev newBufferWithLength:kNumLayers * 72u * 160u options:MTLResourceStorageModeShared];
        id<MTLBuffer> sS3  = [dev newBufferWithLength:kNumLayers * 72u * 160u options:MTLResourceStorageModeShared];
        id<MTLBuffer> sS2  = [dev newBufferWithLength:kNumLayers * 160u * 72u options:MTLResourceStorageModeShared];
        for (size_t i = 0; i < (kNumLayers * sh_1l) / 4u; ++i) {
            static_cast<uint32_t*>(sSh1.contents)[i] = xs() & 0x7E7E7E7Eu;
            static_cast<uint32_t*>(sSh3.contents)[i] = xs() & 0x7E7E7E7Eu;
            static_cast<uint32_t*>(sSh2.contents)[i] = xs() & 0x7E7E7E7Eu;
        }
        std::memset(sS1.contents, 120, sS1.length);
        std::memset(sS3.contents, 120, sS3.length);
        std::memset(sS2.contents, 120, sS2.length);
        id<MTLBuffer> bSh1 = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sSh1); sSh1 = nil;
        id<MTLBuffer> bSh3 = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sSh3); sSh3 = nil;
        id<MTLBuffer> bSh2 = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sSh2); sSh2 = nil;
        id<MTLBuffer> bS1  = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sS1);  sS1  = nil;
        id<MTLBuffer> bS3  = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sS3);  sS3  = nil;
        id<MTLBuffer> bS2  = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sS2);  sS2  = nil;

        id<MTLBuffer> bX    = [dev newBufferWithLength:kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCh40 = [dev newBufferWithLength:kNumLayers * kTopK * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bRW   = [dev newBufferWithLength:kTopK * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut  = [dev newBufferWithLength:kDim * 2u options:MTLResourceStorageModeShared];
        for (uint32_t i = 0; i < kDim; ++i) {
            float v = float(int(xs() & 255u) - 128) / 128.0f;
            uint32_t u; std::memcpy(&u, &v, 4);
            static_cast<uint16_t*>(bX.contents)[i] = uint16_t(u >> 16);
        }
        for (uint32_t l = 0; l < kNumLayers; ++l) {
            for (uint32_t k = 0; k < kTopK; ++k) {
                static_cast<uint32_t*>(bCh40.contents)[l * kTopK + k] = (l * kTopK + k) % kNumExperts;
            }
        }
        for (uint32_t k = 0; k < kTopK; ++k) static_cast<float*>(bRW.contents)[k] = 0.25f;

        ScopedScratchBuffers scratch;
        if (!scratch.alloc(dev, 1u, kNumLayers)) return -3;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{
            bW13, bW2, bSh1, bSh3, bSh2, bS1, bS3, bS2, bX, bCh40, bRW, bOut}) {
            if (b) [rset addAllocation:b];
        }
        scratch.add_to_residency_set(rset);
        [rset commit];
        [ctx->q4 addResidencySet:rset];

        auto run_40l = [&]() -> double {
            [ctx->alloc4 reset];
            [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
            id<MTL4ComputeCommandEncoder> enc = [ctx->cb4 computeCommandEncoder];
            for (uint32_t l = 0; l < kNumLayers; ++l) {
                LayerWeightPtrs lw{};
                lw.w13_moe_tiles = bW13.gpuAddress;
                lw.w2_moe_tiles  = bW2.gpuAddress;
                lw.shared_w1_w   = bSh1.gpuAddress + l * sh_1l;
                lw.shared_w3_w   = bSh3.gpuAddress + l * sh_1l;
                lw.shared_w2_w   = bSh2.gpuAddress + l * sh_1l;
                lw.shared_w1_s2d = bS1.gpuAddress  + l * 72u * 160u;
                lw.shared_w3_s2d = bS3.gpuAddress  + l * 72u * 160u;
                lw.shared_w2_s2d = bS2.gpuAddress  + l * 160u * 72u;
                lw.c4_exp_base   = kC4ExpBaseDefault;
                lw.moe_scale_mode = kMoeScaleC4Inline4Bit;

                auto sc = scratch.addrs;
                sc.dispatch_args_gpu = scratch.bArgs.gpuAddress + uint64_t(l) * 256ull;
                sc.dispatch_args_cpu = static_cast<uint8_t*>(scratch.bArgs.contents) + size_t(l) * 256u;

                ctx->dispatcher.encode_b1(
                    enc, ctx->arg_table, lw, sc,
                    bX.gpuAddress, bCh40.gpuAddress + l * kTopK * 4u, bRW.gpuAddress, bOut.gpuAddress,
                    with_shared_concurrent != 0u, 10.0f);
                [enc barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
            }
            [enc endEncoding];
            [ctx->cb4 endCommandBuffer];
            return commit_wait_cb4(ctx);
        };

        // Steady-state P0 GPU clock warmup (~210 ms) before timing 17 cold-40L sweeps
        for (int w = 0; w < 30; ++w) run_40l();
        std::vector<double> ts;
        ts.reserve(17);
        for (int i = 0; i < 17; ++i) ts.push_back(run_40l());
        std::sort(ts.begin(), ts.end());

        [ctx->q4 removeResidencySet:rset];

        const double routed_gb = double(kNumLayers) * double(kTopK) * (double(w13_bytes + w2_bytes) / double(kNumExperts)) / 1e9;
        const double shared_gb = double(kNumLayers) * (3.0 * double(sh_1l) + 2.0 * 72.0 * 160.0 + 160.0 * 72.0) / 1e9;
        const double tot_gb    = routed_gb + (with_shared_concurrent ? shared_gb : 0.0);

        out_res->median_40l_ms    = ts[8];
        out_res->min_40l_ms       = ts[0];
        out_res->median_1l_ms     = ts[8] / double(kNumLayers);
        out_res->min_1l_ms        = ts[0] / double(kNumLayers);
        out_res->effective_gbps   = tot_gb / (ts[8] * 1e-3);
        out_res->effective_tflops = 0.0;
        out_res->unique_experts   = 240u;
        out_res->status           = 0u;
        return 0;
    }
}

int v41_p3_bench_zipfian_ex(
    V41P3Context* ctx,
    uint32_t B,
    double zipf_alpha,
    uint8_t scale_mode,
    uint32_t pad_bk_w,
    uint32_t slc_thrash_mode,
    uint32_t seed,
    struct V41P3BenchResultC* out_res)
{
    if (!ctx || !out_res || B < 2u || B > kMaxPrefillChunk) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = ctx->device;
        const bool is_b2 = (scale_mode == kMoeScaleB2Inline2BitSparseDir ||
                            scale_mode == kMoeScaleB2BaseNt ||
                            scale_mode == kMoeScaleB2BaseRow2Bit);
        const size_t w13_bytes = is_b2 ? omlx::v41::moe::w13_b2_packed_bytes(kNumExperts)
                                       : omlx::v41::moe::w13_c4_packed_bytes(kNumExperts);
        const size_t w2_bytes  = is_b2 ? omlx::v41::moe::w2_b2_packed_bytes(kNumExperts)
                                       : omlx::v41::moe::w2_c4_packed_bytes(kNumExperts);

        uint32_t st = 0xCAFE5678u;
        auto xs = [&]() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };

        id<MTLBuffer> sW13 = [dev newBufferWithLength:w13_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> sW2  = [dev newBufferWithLength:w2_bytes  options:MTLResourceStorageModeShared];
        if (!sW13 || !sW2) return -2;

        id<MTLBuffer> bC13 = nil, bC2 = nil;
        id<MTLBuffer> bBT13 = nil, bBT2 = nil;
        if (!is_b2) {
            auto* p1 = static_cast<uint32_t*>(sW13.contents);
            for (size_t i = 0; i < w13_bytes / 4u; ++i) p1[i] = ((i % kC4TileU32s) < 32u) ? 0x78777877u : xs();
            auto* p2 = static_cast<uint32_t*>(sW2.contents);
            for (size_t i = 0; i < w2_bytes / 4u; ++i)  p2[i] = ((i % kC4TileU32s) < 32u) ? 0x78777877u : xs();
        } else {
            auto* p1 = static_cast<uint32_t*>(sW13.contents);
            for (size_t i = 0; i < w13_bytes / 4u; ++i) p1[i] = ((i % kP3B2TileU32s) < 32u) ? 0x55555555u : xs(); // {base+1,...}
            auto* p2 = static_cast<uint32_t*>(sW2.contents);
            for (size_t i = 0; i < w2_bytes / 4u; ++i)  p2[i] = ((i % kP3B2TileU32s) < 32u) ? 0x55555555u : xs();
            // Build realistic 14S2 2-level sparse dir matching W0-P7 0.005425% escape rate (upgraded from legacy 14B2!):
            auto make_sparse_dir_14s2 = [&](uint32_t num_nt, uint32_t num_rows, uint32_t max_kg, uint32_t row_stride) -> id<MTLBuffer> {
                const uint32_t n_nt_tot = kNumExperts * num_nt;
                std::vector<uint32_t> nt_bm((n_nt_tot + 31u) / 32u, 0u);
                std::vector<uint32_t> row_off(size_t(num_rows) + 1u, 0u);
                std::vector<uint16_t> row_val;
                for (uint32_t r = 0; r < num_rows; ++r) {
                    row_off[r] = uint32_t(row_val.size());
                    if ((xs() % row_stride) == 0u) {
                        const uint32_t kg = xs() % max_kg;
                        row_val.push_back(uint16_t((uint16_t(123u) << 8u) | kg));
                        const uint32_t e = (num_nt == kC4W13Nt) ? (r / (2u * kMoeInter)) : (r / kDim);
                        const uint32_t local_r = (num_nt == kC4W13Nt) ? ((r % kMoeInter) / 32u) : ((r % kDim) / 64u);
                        const uint32_t nt_id = e * num_nt + local_r;
                        nt_bm[nt_id >> 5u] |= (1u << (nt_id & 31u));
                    }
                }
                row_off[num_rows] = uint32_t(row_val.size());
                if (row_val.empty()) row_val.push_back(0u);

                auto align64 = [](size_t v) { return (v + 63u) & ~size_t(63u); };
                const size_t bm_off  = align64(sizeof(B2DeltaCsrHeader));
                const size_t off_off = align64(bm_off + nt_bm.size() * 4u);
                const size_t val_off = align64(off_off + row_off.size() * 4u);
                const size_t tot     = align64(val_off + row_val.size() * 2u);
                std::vector<uint8_t> csr_blob(tot, 0u);
                B2DeltaCsrHeader hdr{};
                hdr.magic              = kP3B2CsrMagic;
                hdr.num_experts        = kNumExperts;
                hdr.num_nt             = num_nt;
                hdr.num_rows           = num_rows;
                hdr.num_escapes        = row_off[num_rows];
                hdr.nt_bitmap_byte_off = uint32_t(bm_off);
                hdr.row_off_byte_off   = uint32_t(off_off);
                hdr.row_val_byte_off   = uint32_t(val_off);
                hdr.total_bytes        = uint32_t(tot);
                std::memcpy(csr_blob.data(), &hdr, sizeof(hdr));
                std::memcpy(csr_blob.data() + bm_off, nt_bm.data(), nt_bm.size() * 4u);
                std::memcpy(csr_blob.data() + off_off, row_off.data(), row_off.size() * 4u);
                std::memcpy(csr_blob.data() + val_off, row_val.data(), row_val.size() * 2u);
                std::vector<uint8_t> s2_blob = omlx::v41::moe::convert_b2_csr_to_sparse_dir(csr_blob);
                if (s2_blob.empty()) return nil;
                id<MTLBuffer> tmp = [dev newBufferWithBytes:s2_blob.data() length:s2_blob.size() options:MTLResourceStorageModeShared];
                return omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, tmp);
            };
            bC13 = make_sparse_dir_14s2(kC4W13Nt, kNumExperts * 2u * kMoeInter, 160u, 115u);
            bC2  = make_sparse_dir_14s2(kC4W2_64Nt, kNumExperts * kDim, 72u, 256u);
            if (!bC13 || !bC2) return -4;

            if (scale_mode == kMoeScaleB2BaseNt || scale_mode == kMoeScaleB2BaseRow2Bit) {
                const size_t bt13_sz = (scale_mode == kMoeScaleB2BaseNt)
                    ? omlx::v41::moe::w13_b2_base_nt_bytes(kNumExperts)
                    : omlx::v41::moe::w13_b2_base_row_bytes(kNumExperts);
                const size_t bt2_sz = (scale_mode == kMoeScaleB2BaseNt)
                    ? omlx::v41::moe::w2_b2_base_nt_bytes(kNumExperts)
                    : omlx::v41::moe::w2_b2_base_row_bytes(kNumExperts);
                id<MTLBuffer> sBT13 = [dev newBufferWithLength:bt13_sz options:MTLResourceStorageModeShared];
                id<MTLBuffer> sBT2  = [dev newBufferWithLength:bt2_sz  options:MTLResourceStorageModeShared];
                std::memset(sBT13.contents, 0, bt13_sz);
                std::memset(sBT2.contents, 0, bt2_sz);
                bBT13 = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sBT13);
                bBT2  = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sBT2);
            }
        }

        id<MTLBuffer> bW13 = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sW13); sW13 = nil;
        id<MTLBuffer> bW2  = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sW2);  sW2  = nil;

        id<MTLBuffer> bThrash = nil, bThrashSink = nil, bThrashN = nil;
        constexpr size_t kThrashBytes = 96ULL << 20;
        const uint32_t thrash_n_u4 = uint32_t(kThrashBytes / 16ULL);
        if (slc_thrash_mode == 1u || slc_thrash_mode == 2u) {
            bThrash     = [dev newBufferWithLength:kThrashBytes options:MTLResourceStorageModePrivate];
            bThrashSink = [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
            bThrashN    = [dev newBufferWithBytes:&thrash_n_u4 length:sizeof(thrash_n_u4) options:MTLResourceStorageModeShared];
            if (!bThrash || !bThrashSink || !bThrashN) return -5;
        }

        std::vector<uint32_t> ids;
        std::vector<float> rw;
        uint32_t uniq = 0u;
        gen_zipf_routing(B, zipf_alpha, seed, ids, rw, uniq);

        id<MTLBuffer> bX   = [dev newBufferWithLength:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIds = [dev newBufferWithBytes:ids.data() length:ids.size() * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWts = [dev newBufferWithBytes:rw.data()  length:rw.size()  * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [dev newBufferWithLength:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];
        for (size_t i = 0; i < size_t(B) * kDim; ++i) {
            float v = float(int(xs() & 255u) - 128) / 128.0f;
            uint32_t u; std::memcpy(&u, &v, 4);
            static_cast<uint16_t*>(bX.contents)[i] = uint16_t(u >> 16);
        }

        ScopedScratchBuffers scratch;
        if (!scratch.alloc(dev, B, 1u)) return -3;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{bW13, bW2, bC13, bC2, bBT13, bBT2, bThrash, bThrashSink, bThrashN, bX, bIds, bWts, bOut}) {
            if (b) [rset addAllocation:b];
        }
        scratch.add_to_residency_set(rset);
        [rset commit];
        [ctx->q4 addResidencySet:rset];

        LayerWeightPtrs lw{};
        lw.w13_moe_tiles    = bW13.gpuAddress;
        lw.w2_moe_tiles     = bW2.gpuAddress;
        lw.w13_b2_delta_csr = bC13 ? bC13.gpuAddress : 0ull;
        lw.w2_b2_delta_csr  = bC2  ? bC2.gpuAddress  : 0ull;
        lw.c4_exp_base      = is_b2 ? kP3B2ScaleBase : kC4ExpBaseDefault;
        lw.c4_exp_base_w2   = is_b2 ? kP3B2ScaleBase : kC4ExpBaseDefault;
        lw.moe_scale_mode   = scale_mode;
        lw.moe_scale_mode_w2 = 0u;
        lw._reserved[1]     = bBT13 ? bBT13.gpuAddress : 0ull;
        lw._reserved[2]     = bBT2  ? bBT2.gpuAddress  : 0ull;

        auto run_thrash = [&]() {
            if (slc_thrash_mode == 0u || !bThrash) return;
            [ctx->alloc4 reset];
            [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
            id<MTL4ComputeCommandEncoder> enc = [ctx->cb4 computeCommandEncoder];
            if (slc_thrash_mode == 1u) {
                [ctx->arg_table setAddress:bThrash.gpuAddress atIndex:0];
                [ctx->arg_table setAddress:bThrashSink.gpuAddress atIndex:1];
                [ctx->arg_table setAddress:bThrashN.gpuAddress atIndex:2];
                [enc setArgumentTable:ctx->arg_table];
                [enc setComputePipelineState:ctx->dispatcher.pso_slc_thrash_ro()];
            } else {
                [ctx->arg_table setAddress:bThrash.gpuAddress atIndex:0];
                [ctx->arg_table setAddress:bThrashN.gpuAddress atIndex:1];
                [enc setArgumentTable:ctx->arg_table];
                [enc setComputePipelineState:ctx->dispatcher.pso_slc_thrash_dirty()];
            }
            [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [ctx->cb4 endCommandBuffer];
            commit_wait_cb4(ctx);
        };

        auto run_1l = [&]() -> double {
            run_thrash();
            [ctx->alloc4 reset];
            [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
            id<MTL4ComputeCommandEncoder> enc = [ctx->cb4 computeCommandEncoder];
            ctx->dispatcher.encode_batched(
                enc, ctx->arg_table, lw, scratch.addrs,
                B, kNumExperts,
                bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOut.gpuAddress,
                0ull, 10.0f, false, kTopK, true, true,
                /*opt_in_nondet_moe_combine=*/false,
                /*forced_atomic_bands=*/0u,
                /*force_nax_no_mr4=*/false,
                pad_bk_w);
            [enc endEncoding];
            [ctx->cb4 endCommandBuffer];
            return commit_wait_cb4(ctx);
        };

        // Steady-state P0 GPU clock warmup (~200 ms) after CPU weight buffer fill
        const int warmups = (B <= 256u) ? 40 : 6;
        for (int w = 0; w < warmups; ++w) run_1l();
        const int iters = (B <= 256u) ? 15 : 9;
        std::vector<double> ts;
        ts.reserve(size_t(iters));
        for (int i = 0; i < iters; ++i) ts.push_back(run_1l());
        std::sort(ts.begin(), ts.end());

        [ctx->q4 removeResidencySet:rset];

        const double med = ts[size_t(iters) / 2u];
        const double flops_1l = 2.0 * double(B) * double(kTopK) * 3.0 * double(kMoeInter) * double(kDim);
        const double gb_1l = double(uniq) * (double(w13_bytes + w2_bytes) / double(kNumExperts)) / 1e9;

        out_res->median_1l_ms     = med;
        out_res->min_1l_ms        = ts[0];
        out_res->median_40l_ms    = med * double(kNumLayers);
        out_res->min_40l_ms       = ts[0] * double(kNumLayers);
        out_res->effective_gbps   = gb_1l / (med * 1e-3);
        out_res->effective_tflops = flops_1l / (med * 1e-3) / 1e12;
        out_res->unique_experts   = uniq;
        out_res->status           = 0u;
        return 0;
    }
}

int v41_p3_run_single_layer_tb4(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint32_t topk,
    uint8_t scale_mode,
    uint8_t c4_exp_base_w13,
    uint8_t c4_exp_base_w2,
    uint8_t allow_direct_m16,
    uint8_t opt_in_nondet_moe_combine,
    uint32_t forced_atomic_bands,
    float swiglu_limit,
    const uint16_t* x_bf16,
    const uint32_t* topk_ids,
    const float* topk_w,
    const uint32_t* w13_tiles, size_t w13_tiles_bytes,
    const uint8_t*  w13_csr,   size_t w13_csr_bytes,
    const uint32_t* w2_tiles,  size_t w2_tiles_bytes,
    const uint8_t*  w2_csr,    size_t w2_csr_bytes,
    const uint16_t* shared_out_bf16,
    uint16_t* out_bf16,
    double* out_gpu_ms,
    uint32_t* out_bands_used)
{
    @autoreleasepool {
        if (!ctx || !x_bf16 || !topk_ids || !topk_w || !w13_tiles || !w2_tiles || !out_bf16 || B < 2u || B > kMaxPrefillChunk || topk == 0u || topk > kTopK) {
            return -1;
        }
        id<MTLDevice> dev = ctx->device;
        id<MTLBuffer> bX    = [dev newBufferWithBytes:x_bf16    length:size_t(B) * kDim * 2u      options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIds  = [dev newBufferWithBytes:topk_ids  length:size_t(B) * topk * 4u      options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWts  = [dev newBufferWithBytes:topk_w    length:size_t(B) * topk * 4u      options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW13  = [dev newBufferWithBytes:w13_tiles length:w13_tiles_bytes            options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW2   = [dev newBufferWithBytes:w2_tiles  length:w2_tiles_bytes             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC13  = (w13_csr && w13_csr_bytes > 0u)
            ? [dev newBufferWithBytes:w13_csr length:w13_csr_bytes options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bC2   = (w2_csr && w2_csr_bytes > 0u)
            ? [dev newBufferWithBytes:w2_csr length:w2_csr_bytes options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bShOut = (shared_out_bf16 != nullptr)
            ? [dev newBufferWithBytes:shared_out_bf16 length:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bOut  = [dev newBufferWithLength:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];

        ScopedScratchBuffers scratch;
        if (!scratch.alloc(dev, B, 4u)) return -2;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -3;

        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{bX, bIds, bWts, bW13, bW2, bC13, bC2, bShOut, bOut}) {
            if (b) [rset addAllocation:b];
        }
        scratch.add_to_residency_set(rset);
        [rset commit];
        [ctx->q4 addResidencySet:rset];

        LayerWeightPtrs layer{};
        layer.w13_moe_tiles    = bW13.gpuAddress;
        layer.w2_moe_tiles     = bW2.gpuAddress;
        layer.w13_b2_delta_csr = bC13 ? bC13.gpuAddress : 0ull;
        layer.w2_b2_delta_csr  = bC2  ? bC2.gpuAddress  : 0ull;
        layer.c4_exp_base      = c4_exp_base_w13;
        layer.c4_exp_base_w2   = c4_exp_base_w2;
        layer.moe_scale_mode   = scale_mode;

        const bool use_atomic = (opt_in_nondet_moe_combine != 0u);
        const uint32_t bands = use_atomic
            ? ((forced_atomic_bands == 1u || forced_atomic_bands == 2u || forced_atomic_bands == 4u)
                ? forced_atomic_bands
                : p3_select_atomic_w2_num_bands(B))
            : 0u;

        [ctx->alloc4 reset];
        [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
        id<MTL4ComputeCommandEncoder> enc = [ctx->cb4 computeCommandEncoder];
        ctx->dispatcher.encode_batched(
            enc, ctx->arg_table, layer, scratch.addrs,
            B, num_experts,
            bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOut.gpuAddress,
            bShOut ? bShOut.gpuAddress : 0ull,
            swiglu_limit, /*poison_inv=*/true, topk, allow_direct_m16 != 0u,
            /*unique_topk_per_tok=*/true, use_atomic, forced_atomic_bands);
        [enc endEncoding];
        [ctx->cb4 endCommandBuffer];

        const double ms = commit_wait_cb4(ctx);
        [ctx->q4 removeResidencySet:rset];

        std::memcpy(out_bf16, bOut.contents, size_t(B) * kDim * 2u);
        if (out_gpu_ms) *out_gpu_ms = ms;
        if (out_bands_used) *out_bands_used = bands;
        return 0;
    }
}

int v41_p3_bench_atomic_w2_slc_ab(
    V41P3Context* ctx,
    uint32_t num_experts,
    uint32_t B,
    uint32_t topk,
    uint8_t scale_mode,
    uint8_t c4_exp_base_w13,
    uint8_t c4_exp_base_w2,
    float swiglu_limit,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    uint32_t seed,
    const uint16_t* x_bf16,
    const uint32_t* topk_ids,
    const float* topk_w,
    const uint32_t* w13_tiles, size_t w13_tiles_bytes,
    const uint8_t*  w13_csr,   size_t w13_csr_bytes,
    const uint32_t* w2_tiles,  size_t w2_tiles_bytes,
    const uint8_t*  w2_csr,    size_t w2_csr_bytes,
    const uint16_t* shared_out_bf16,
    struct V41P3Tb4SlcAbResultC* out_res)
{
    @autoreleasepool {
        if (!ctx || !out_res || !x_bf16 || !topk_ids || !topk_w || !w13_tiles || !w2_tiles || B < 2u || B > kMaxPrefillChunk || topk < 2u || topk > kTopK) {
            return -1;
        }
        std::memset(out_res, 0, sizeof(*out_res));
        id<MTLDevice> dev = ctx->device;

        id<MTLBuffer> sW13 = [dev newBufferWithBytes:w13_tiles length:w13_tiles_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> sW2  = [dev newBufferWithBytes:w2_tiles  length:w2_tiles_bytes  options:MTLResourceStorageModeShared];
        if (!sW13 || !sW2) return -2;
        id<MTLBuffer> bW13 = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sW13); sW13 = nil;
        id<MTLBuffer> bW2  = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sW2);  sW2  = nil;
        id<MTLBuffer> bC13 = nil;
        id<MTLBuffer> bC2  = nil;
        if (w13_csr && w13_csr_bytes > 0u) {
            id<MTLBuffer> tmp = [dev newBufferWithBytes:w13_csr length:w13_csr_bytes options:MTLResourceStorageModeShared];
            bC13 = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, tmp);
        }
        if (w2_csr && w2_csr_bytes > 0u) {
            id<MTLBuffer> tmp = [dev newBufferWithBytes:w2_csr length:w2_csr_bytes options:MTLResourceStorageModeShared];
            bC2 = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, tmp);
        }
        if (!bW13 || !bW2) return -3;

        id<MTLBuffer> bX    = [dev newBufferWithBytes:x_bf16   length:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIds  = [dev newBufferWithBytes:topk_ids length:size_t(B) * topk * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWts  = [dev newBufferWithBytes:topk_w   length:size_t(B) * topk * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bShOut = (shared_out_bf16 != nullptr)
            ? [dev newBufferWithBytes:shared_out_bf16 length:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bOutDet  = [dev newBufferWithLength:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutDet2 = [dev newBufferWithLength:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutB1   = [dev newBufferWithLength:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutB2   = [dev newBufferWithLength:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];

        // 96 MiB x 2 Private buffers initialized with non-zero bytes for real 192 MiB DRAM
        // cold-SLC eviction between every randomized trial (defeats zero-page elision).
        constexpr uint64_t kFlushBytes = 96ULL << 20;
        id<MTLBuffer> bFlushDst = [dev newBufferWithLength:kFlushBytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bFlushSrc = nil;
        {
            id<MTLBuffer> sFlush = [dev newBufferWithLength:kFlushBytes options:MTLResourceStorageModeShared];
            if (!sFlush) return -4;
            auto* p = static_cast<uint64_t*>(sFlush.contents);
            const size_t n64 = static_cast<size_t>(kFlushBytes / sizeof(uint64_t));
            uint64_t st = 0x9E3779B97F4A7C15ULL ^ (uint64_t(seed ? seed : 20261225u) << 17u);
            for (size_t i = 0u; i < n64; ++i) {
                st ^= st >> 12u;
                st ^= st << 25u;
                st ^= st >> 27u;
                p[i] = st * 0x2545F4914F6CDD1DULL;
            }
            bFlushSrc = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, ctx->q3, sFlush);
        }
        if (!bX || !bIds || !bWts || !bOutDet || !bOutDet2 || !bOutB1 || !bOutB2 || !bFlushSrc || !bFlushDst) {
            return -4;
        }

        ScopedScratchBuffers scratch;
        if (!scratch.alloc(dev, B, 4u)) return -5;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 48;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -6;
        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{
            bW13, bW2, bC13, bC2, bX, bIds, bWts, bShOut, bOutDet, bOutDet2, bOutB1, bOutB2}) {
            if (b) [rset addAllocation:b];
        }
        scratch.add_to_residency_set(rset);
        [rset commit];
        [ctx->q4 addResidencySet:rset];

        LayerWeightPtrs lw{};
        lw.w13_moe_tiles    = bW13.gpuAddress;
        lw.w2_moe_tiles     = bW2.gpuAddress;
        lw.w13_b2_delta_csr = bC13 ? bC13.gpuAddress : 0ull;
        lw.w2_b2_delta_csr  = bC2  ? bC2.gpuAddress  : 0ull;
        lw.c4_exp_base      = c4_exp_base_w13;
        lw.c4_exp_base_w2   = c4_exp_base_w2;
        lw.moe_scale_mode   = scale_mode;

        auto flush_slc = [&]() {
            id<MTLCommandBuffer> cb3 = [ctx->q3 commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb3 blitCommandEncoder];
            uint64_t off = 0ULL;
            while (off < kFlushBytes) {
                const uint64_t chunk_bytes = std::min<uint64_t>(kMaxBlitChunkBytes, kFlushBytes - off);
                [blit copyFromBuffer:bFlushSrc sourceOffset:off toBuffer:bFlushDst destinationOffset:off size:chunk_bytes];
                off += chunk_bytes;
            }
            [blit endEncoding];
            [cb3 commit];
            [cb3 waitUntilCompleted];
            std::swap(bFlushSrc, bFlushDst);
        };

        auto run_mode = [&](bool atomic_on, uint32_t forced_bands, id<MTLBuffer> out_buf) -> double {
            [ctx->alloc4 reset];
            [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
            id<MTL4ComputeCommandEncoder> enc = [ctx->cb4 computeCommandEncoder];
            ctx->dispatcher.encode_batched(
                enc, ctx->arg_table, lw, scratch.addrs,
                B, num_experts,
                bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, out_buf.gpuAddress,
                bShOut ? bShOut.gpuAddress : 0ull,
                swiglu_limit, /*poison_inv=*/false, topk, /*allow_direct_m16=*/true,
                /*unique_topk_per_tok=*/true, atomic_on, forced_bands);
            [enc endEncoding];
            [ctx->cb4 endCommandBuffer];
            return commit_wait_cb4(ctx);
        };

        // 1. Parity & bit-exact determinism verification (2x deterministic runs + B_n=1 + B_n=2)
        run_mode(false, 0u, bOutDet);
        run_mode(false, 0u, bOutDet2);
        run_mode(true,  1u, bOutB1);
        run_mode(true,  2u, bOutB2);

        const size_t n_elems = size_t(B) * size_t(kDim);
        const auto* p_det  = static_cast<const uint16_t*>(bOutDet.contents);
        const auto* p_det2 = static_cast<const uint16_t*>(bOutDet2.contents);
        const auto* p_b1   = static_cast<const uint16_t*>(bOutB1.contents);
        const auto* p_b2   = static_cast<const uint16_t*>(bOutB2.contents);

        auto bf16_to_f64 = [](uint16_t h) -> double {
            uint32_t u = uint32_t(h) << 16u;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return double(f);
        };

        uint64_t det_diffs = 0ULL;
        double sum_ref2 = 0.0, b1_sq = 0.0, b2_sq = 0.0;
        double b1_max = 0.0, b2_max = 0.0;
        for (size_t i = 0u; i < n_elems; ++i) {
            if (p_det[i] != p_det2[i]) det_diffs++;
            const double r  = bf16_to_f64(p_det[i]);
            const double v1 = bf16_to_f64(p_b1[i]);
            const double v2 = bf16_to_f64(p_b2[i]);
            const double d1 = std::abs(v1 - r);
            const double d2 = std::abs(v2 - r);
            sum_ref2 += r * r;
            b1_sq += d1 * d1;
            b2_sq += d2 * d2;
            if (d1 > b1_max) b1_max = d1;
            if (d2 > b2_max) b2_max = d2;
        }
        const double ref_norm = std::sqrt(std::max(sum_ref2, 1e-30));
        out_res->det_repeat_bit_diffs = det_diffs;
        out_res->b1_rmse    = std::sqrt(b1_sq / double(n_elems));
        out_res->b1_max_abs = b1_max;
        out_res->b1_rel_l2  = std::sqrt(b1_sq) / ref_norm;
        out_res->b2_rmse    = std::sqrt(b2_sq / double(n_elems));
        out_res->b2_max_abs = b2_max;
        out_res->b2_rel_l2  = std::sqrt(b2_sq) / ref_norm;
        out_res->auto_bands = p3_select_atomic_w2_num_bands(B);

        // 2. Cold-SLC-flushed randomized interleaved A/B timing across {det, B_n=1, B_n=2}
        const uint32_t wu = std::max<uint32_t>(1u, warmup_iters);
        const uint32_t it = std::max<uint32_t>(3u, bench_iters);
        for (uint32_t w = 0u; w < wu; ++w) {
            flush_slc(); run_mode(false, 0u, bOutDet);
            flush_slc(); run_mode(true,  1u, bOutB1);
            flush_slc(); run_mode(true,  2u, bOutB2);
        }

        std::mt19937 rng(seed ? seed : 20261225u);
        std::vector<double> t_det, t_b1, t_b2;
        t_det.reserve(it);
        t_b1.reserve(it);
        t_b2.reserve(it);
        for (uint32_t k = 0u; k < it; ++k) {
            uint32_t order[3] = {0u, 1u, 2u};
            std::shuffle(order, order + 3, rng);
            for (int j = 0; j < 3; ++j) {
                flush_slc();
                if (order[j] == 0u) {
                    t_det.push_back(run_mode(false, 0u, bOutDet));
                } else if (order[j] == 1u) {
                    t_b1.push_back(run_mode(true, 1u, bOutB1));
                } else {
                    t_b2.push_back(run_mode(true, 2u, bOutB2));
                }
            }
        }
        [ctx->q4 removeResidencySet:rset];

        auto med_min = [](std::vector<double>& v, double& med, double& mn) {
            std::sort(v.begin(), v.end());
            mn = v.front();
            med = v[v.size() / 2u];
        };
        med_min(t_det, out_res->det_median_ms,       out_res->det_min_ms);
        med_min(t_b1,  out_res->atomic_b1_median_ms, out_res->atomic_b1_min_ms);
        med_min(t_b2,  out_res->atomic_b2_median_ms, out_res->atomic_b2_min_ms);
        out_res->status = 0u;
        return 0;
    }
}


int v41_p3_bench_zipfian(
    V41P3Context* ctx,
    uint32_t B,
    double zipf_alpha,
    uint8_t scale_mode,
    uint32_t seed,
    struct V41P3BenchResultC* out_res)
{
    return v41_p3_bench_zipfian_ex(ctx, B, zipf_alpha, scale_mode, 64u, 0u, seed, out_res);
}

int v41_p4_c_layer_allows_kouter(uint32_t layer_idx) {
    return ::v41_p4_layer_allows_kouter(layer_idx) ? 1 : 0;
}

uint8_t v41_p4_po_d2_4_ceil_e4m3fn(double x) {
    return omlx::v41::moe::po_d2_4_ceil_e4m3fn(x);
}

float v41_p4_po_d2_4_bound(float abs_h_pre, float sc_aq, uint8_t col_norm_fp8) {
    return omlx::v41::moe::po_d2_4_sound_salience_bound(abs_h_pre, sc_aq, col_norm_fp8);
}

uint64_t v41_p4_pack_w2_kouter_b2_14k2(
    uint32_t num_experts,
    const uint8_t* w2_fp4,
    const uint8_t* s2_u8,
    uint8_t* out_tiles,
    uint8_t* out_scales,
    uint8_t* out_col_norms_fp8,
    uint8_t** out_14k2_ptr,
    size_t* out_14k2_bytes,
    uint32_t** out_base_nt_ptr,
    size_t* out_base_nt_words)
{
    std::vector<uint8_t> dir_blob;
    std::vector<uint32_t> base_nt;
    const uint64_t esc = omlx::v41::moe::pack_w2_kouter_b2_14k2(
        num_experts, w2_fp4, s2_u8, out_tiles, out_scales, out_col_norms_fp8, dir_blob, base_nt, 0u);
    if (out_14k2_ptr && out_14k2_bytes) {
        *out_14k2_bytes = dir_blob.size();
        *out_14k2_ptr = static_cast<uint8_t*>(std::malloc(dir_blob.size()));
        if (*out_14k2_ptr && !dir_blob.empty()) {
            std::memcpy(*out_14k2_ptr, dir_blob.data(), dir_blob.size());
        }
    }
    if (out_base_nt_ptr && out_base_nt_words) {
        *out_base_nt_words = base_nt.size();
        *out_base_nt_ptr = static_cast<uint32_t*>(std::malloc(base_nt.size() * sizeof(uint32_t)));
        if (*out_base_nt_ptr && !base_nt.empty()) {
            std::memcpy(*out_base_nt_ptr, base_nt.data(), base_nt.size() * sizeof(uint32_t));
        }
    }
    return esc;
}

// ============================================================================
// UP6-TB2 TRACK B OPT-IN C ABI WRAPPERS (STRICTLY OFF BY DEFAULT)
// ============================================================================
int v41_p3_tb2_verify_po_d2_5(void) {
    return omlx::v41::moe::verify_po_d2_5_exhaustive() ? 1 : 0;
}

uint64_t v41_p3_pack_w13_p11_7b(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint8_t* out_tiles,
    uint8_t** out_csr_ptr,
    size_t* out_csr_bytes,
    uint8_t use_spare_codes)
{
    std::vector<uint8_t> csr;
    const uint64_t esc = omlx::v41::moe::pack_w13_p11_7b(
        num_experts, w1_fp4, s1_u8, w3_fp4, s3_u8, out_tiles, csr, use_spare_codes != 0u);
    if (out_csr_ptr && out_csr_bytes) {
        auto* buf = static_cast<uint8_t*>(std::malloc(csr.size()));
        if (buf && !csr.empty()) std::memcpy(buf, csr.data(), csr.size());
        *out_csr_ptr = buf;
        *out_csr_bytes = buf ? csr.size() : 0u;
    }
    return esc;
}

uint64_t v41_p3_pack_w2_p11_7b(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint8_t* out_tiles,
    uint8_t** out_csr_ptr,
    size_t* out_csr_bytes,
    uint8_t use_spare_codes)
{
    std::vector<uint8_t> csr;
    const uint64_t esc = omlx::v41::moe::pack_w2_p11_7b(
        num_experts, w2_fp4, s2_u8, out_tiles, csr, use_spare_codes != 0u);
    if (out_csr_ptr && out_csr_bytes) {
        auto* buf = static_cast<uint8_t*>(std::malloc(csr.size()));
        if (buf && !csr.empty()) std::memcpy(buf, csr.data(), csr.size());
        *out_csr_ptr = buf;
        *out_csr_bytes = buf ? csr.size() : 0u;
    }
    return esc;
}

void v41_p3_unpack_w13_p11_7b_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w1_unscaled,
    float* out_w3_unscaled,
    uint8_t use_spare_codes)
{
    omlx::v41::moe::unpack_w13_p11_7b_unscaled(
        num_experts, in_tiles, out_w1_unscaled, out_w3_unscaled, use_spare_codes != 0u);
}

void v41_p3_unpack_w2_p11_7b_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w2_unscaled,
    uint8_t use_spare_codes)
{
    omlx::v41::moe::unpack_w2_p11_7b_unscaled(
        num_experts, in_tiles, out_w2_unscaled, use_spare_codes != 0u);
}

uint64_t v41_p3_pack_w13_p12_60cl(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint8_t* out_tiles,
    uint8_t** out_csr_ptr,
    size_t* out_csr_bytes,
    const uint8_t* spare_320_nibs)
{
    std::vector<uint8_t> csr;
    const uint64_t esc = omlx::v41::moe::pack_w13_p12_60cl(
        num_experts, w1_fp4, s1_u8, w3_fp4, s3_u8, out_tiles, csr, spare_320_nibs);
    if (out_csr_ptr && out_csr_bytes) {
        auto* buf = static_cast<uint8_t*>(std::malloc(csr.size()));
        if (buf && !csr.empty()) std::memcpy(buf, csr.data(), csr.size());
        *out_csr_ptr = buf;
        *out_csr_bytes = buf ? csr.size() : 0u;
    }
    return esc;
}

uint64_t v41_p3_pack_w2_p12_60cl(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint8_t* out_tiles,
    uint8_t** out_csr_ptr,
    size_t* out_csr_bytes,
    const uint8_t* spare_320_nibs)
{
    std::vector<uint8_t> csr;
    const uint64_t esc = omlx::v41::moe::pack_w2_p12_60cl(
        num_experts, w2_fp4, s2_u8, out_tiles, csr, spare_320_nibs);
    if (out_csr_ptr && out_csr_bytes) {
        auto* buf = static_cast<uint8_t*>(std::malloc(csr.size()));
        if (buf && !csr.empty()) std::memcpy(buf, csr.data(), csr.size());
        *out_csr_ptr = buf;
        *out_csr_bytes = buf ? csr.size() : 0u;
    }
    return esc;
}

int v41_p4_unpack_w2_kouter_b2_14k2(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    const uint8_t* in_scales,
    const uint8_t* in_14k2_blob,
    uint8_t* out_w2_fp4,
    uint8_t* out_s2_u8)
{
    try {
        omlx::v41::moe::unpack_w2_kouter_b2_14k2(
            num_experts, in_tiles, in_scales, in_14k2_blob, out_w2_fp4, out_s2_u8);
        return 0;
    } catch (...) {
        return -1;
    }
}

void v41_p3_unpack_w13_p12_60cl_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w1_unscaled,
    float* out_w3_unscaled,
    const uint8_t* spare_320_nibs)
{
    omlx::v41::moe::unpack_w13_p12_60cl_unscaled(
        num_experts, in_tiles, out_w1_unscaled, out_w3_unscaled, spare_320_nibs);
}

void v41_p3_unpack_w2_p12_60cl_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w2_unscaled,
    const uint8_t* spare_320_nibs)
{
    omlx::v41::moe::unpack_w2_p12_60cl_unscaled(
        num_experts, in_tiles, out_w2_unscaled, spare_320_nibs);
}

} // extern "C"
