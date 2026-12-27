// SPDX-License-Identifier: MIT
// Pillar 5: Live-Proven W0-P1v2 Metal 4.1 NAX Streaming Sparse Indexer — ObjC++ Implementation
// Target: Apple M5 Ultra (Mac17,15), Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe)

#import "indexer_w0p1v2_dispatch.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

namespace omlx::v41::p5 {

uint32_t resolve_prefill_s_tile_cap(bool do_blocks, uint32_t max_M) noexcept {
    const char* specific = do_blocks
        ? std::getenv("OMLX_V41_P5_PREFILL_S_TILE_CAP_L20")
        : std::getenv("OMLX_V41_P5_PREFILL_S_TILE_CAP_NB");
    const char* generic  = std::getenv("OMLX_V41_P5_PREFILL_S_TILE_CAP");
    const char* raw_str  = (specific && specific[0] != '\0') ? specific : generic;
    uint32_t cap = do_blocks ? kP5PrefillTileBlocks : kP5PrefillTileNoBlocks;
    if (raw_str && raw_str[0] != '\0') {
        if (raw_str[0] >= '0' && raw_str[0] <= '9') {
            errno = 0;
            char* endp = nullptr;
            const unsigned long parsed = std::strtoul(raw_str, &endp, 10);
            if (errno == 0 && endp != raw_str && *endp == '\0' &&
                parsed > 0ul && parsed <= std::numeric_limits<uint32_t>::max()) {
                cap = p5_clamp_prefill_s_tile_cap(static_cast<uint32_t>(parsed), do_blocks);
            }
        }
    }
    if (max_M > 0u) {
        const uint32_t max_m_aligned = (max_M > std::numeric_limits<uint32_t>::max() - 63u)
            ? (std::numeric_limits<uint32_t>::max() & ~63u)
            : std::max<uint32_t>(64u, (max_M + 63u) & ~63u);
        if (cap > max_m_aligned) cap = max_m_aligned;
    }
    return cap;
}

namespace {

bool read_file_text(const fs::path& p, std::string& out, std::string* err) {
    std::ifstream ifs(p, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        if (err) *err = "Failed to open file: " + p.string();
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

// DEV-18: Recursively resolves multi-level local relative #include "..." directives
// (honoring #pragma once / cycle protection) while keeping system <...> headers untouched.
bool preprocess_local_includes_rec(const fs::path& file_path,
                                   std::set<fs::path>& visited,
                                   bool is_root,
                                   std::ostringstream& oss,
                                   std::string* err) {
    const fs::path canon = fs::weakly_canonical(file_path);
    if (!is_root) {
        if (visited.count(canon) > 0) return true;
        visited.insert(canon);
    }
    std::string raw;
    if (!read_file_text(canon, raw, err)) return false;

    const fs::path base_dir = canon.parent_path();
    std::istringstream iss(raw);
    std::string line;
    if (!is_root) oss << "// --- BEGIN INLINED HEADER: " << canon.string() << " ---\n";
    while (std::getline(iss, line)) {
        if (!is_root && line.find("#pragma once") != std::string::npos) continue;
        const std::string needle = "#include \"";
        const auto pos = line.find(needle);
        if (pos != std::string::npos && line.find_first_not_of(" \t") == pos) {
            const auto end_q = line.find('"', pos + needle.size());
            if (end_q != std::string::npos) {
                const std::string rel = line.substr(pos + needle.size(), end_q - (pos + needle.size()));
                const fs::path inc_path = base_dir / rel;
                if (!preprocess_local_includes_rec(inc_path, visited, false, oss, err)) {
                    return false;
                }
                continue;
            }
        }
        oss << line << '\n';
    }
    if (!is_root) oss << "// --- END INLINED HEADER: " << canon.string() << " ---\n";
    return true;
}

bool preprocess_local_includes(const fs::path& shader_path, std::string& out, std::string* err) {
    std::set<fs::path> visited;
    std::ostringstream oss;
    if (!preprocess_local_includes_rec(shader_path, visited, true, oss, err)) return false;
    out = oss.str();
    return true;
}

id<MTLComputePipelineState> compile_pso(
    id<MTL4Compiler> compiler,
    id<MTLLibrary> library,
    NSString* fn_name,
    MTLFunctionConstantValues* constants,
    std::string* err_out
) {
    MTL4LibraryFunctionDescriptor* base_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    base_fn.library = library;
    base_fn.name    = fn_name;

    MTL4FunctionDescriptor* fn_desc = base_fn;
    MTLFunctionConstantValues* eff_constants =
        (constants != nil) ? [constants copy] : [[MTLFunctionConstantValues alloc] init];
    const bool enable_b3_probe = false;
    [eff_constants setConstantValue:&enable_b3_probe type:MTLDataTypeBool atIndex:6];
    MTL4SpecializedFunctionDescriptor* spec_fn = [[MTL4SpecializedFunctionDescriptor alloc] init];
    spec_fn.functionDescriptor = base_fn;
    spec_fn.constantValues     = eff_constants;
    fn_desc = spec_fn;

    MTL4ComputePipelineDescriptor* pipe_desc = [[MTL4ComputePipelineDescriptor alloc] init];
    pipe_desc.computeFunctionDescriptor = fn_desc;
    pipe_desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;

    NSError* ns_err = nil;
    id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pipe_desc
                                                                  compilerTaskOptions:nil
                                                                                error:&ns_err];
    if (pso == nil) {
        if (err_out) {
            const char* msg = ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown PSO error";
            *err_out = std::string("MTL4Compiler PSO failed for ") + [fn_name UTF8String] + ": " + msg;
        }
    }
    return pso;
}

void write_c_err(char* err_buf, size_t err_buf_len, const std::string& msg) {
    if (err_buf && err_buf_len > 0) {
        std::snprintf(err_buf, err_buf_len, "%s", msg.c_str());
    }
}

P5KernelMode parse_p5_kernel_mode_env() {
    const char* env = std::getenv("OMLX_V41_P5_MODE");
    if (!env || env[0] == '\0') return P5KernelMode::kBf16;
    std::string s(env);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "ki8" || s == "int8") return P5KernelMode::kKi8;
    if (s == "fp4_tgmem" || s == "fp4" || s == "fp4_v2") return P5KernelMode::kFp4TgMem;
    return P5KernelMode::kBf16;
}

bool parse_p5_fp4_pad128_env() {
    const char* env = std::getenv("OMLX_V41_P5_FP4_PAD128");
    return env && env[0] == '1';
}

void add_buf_residency(id<MTLResidencySet> rset, id<MTLBuffer> buf) {
    if (buf != nil) [rset addAllocation:buf];
}

inline uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

bool submit_and_wait_mtl4(id<MTLDevice> device,
                          id<MTL4CommandQueue> queue,
                          id<MTL4CommandBuffer> cb,
                          std::string* err_out) {
    id<MTLSharedEvent> ev = [device newSharedEvent];
    if (ev == nil) {
        if (err_out) *err_out = "Failed to allocate MTLSharedEvent";
        return false;
    }
    id<MTL4CommandBuffer> cbs[1] = { cb };
    [queue commit:cbs count:1];
    [queue signalEvent:ev value:1];

    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    MTLSharedEventListener* listener = [[MTLSharedEventListener alloc]
        initWithDispatchQueue:dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0)];
    [ev notifyListener:listener atValue:1 block:^(id<MTLSharedEvent> _Nonnull, uint64_t) {
        dispatch_semaphore_signal(sem);
    }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    return true;
}

// Compute exact per-sequence tile grid count for kHasMultiSeq=true (DEV-03)
uint32_t count_multiseq_qtiles(const MultiSeqMeta* ms) noexcept {
    if (!ms) return 0u;
    uint32_t tot = 0u;
    const uint32_t n_seqs = std::min<uint32_t>(ms->num_seqs, kMaxBatch);
    for (uint32_t r = 0u; r < n_seqs; ++r) {
        tot += (ms->seq_len[r] + 63u) >> 6;
    }
    return std::max<uint32_t>(1u, tot);
}

// DEV-03: Exact overflow retry/fallback helper (full-scan exact histogram radix select via encode_decode,
// ZERO sampling, ZERO ring buffers) so an adversarial distribution can NEVER silently return truncated output!
bool run_exact_fullscan_fallback(
    id<MTLDevice> dev,
    const Metal41P5IndexerDispatcher* disp,
    id<MTL4CommandQueue> q4,
    id<MTL4CommandAllocator> alloc,
    id<MTL4CommandBuffer> cb,
    id<MTL4ArgumentTable> at,
    id<MTLBuffer> b_q,
    id<MTLBuffer> b_keys,
    id<MTLBuffer> b_w,
    id<MTLBuffer> b_sp,
    const std::vector<int32_t>& vis_per_row,
    const std::vector<uint16_t>& slot_per_row,
    int32_t P_stride,
    int32_t ratio,
    uint32_t kv_src_idx,
    uint32_t layer_idx,
    bool paged,
    id<MTLBuffer> b_out,
    id<MTLBuffer> b_bout,
    std::string* err_out
) {
    const int32_t total_rows = static_cast<int32_t>(vis_per_row.size());
    if (total_rows <= 0) return true;
    const bool do_blocks = is_candidate_source_layer(layer_idx);
    const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    // Process in exact batches of up to 16 rows using K32/K16 exact full-scan encode_decode
    constexpr int32_t kBatch = 16;
    const uint32_t S_K   = select_decode_sk(kBatch);
    const uint32_t m_tgs = select_decode_merge_tgs(kBatch);
    const size_t P_st    = (static_cast<size_t>(std::max<int32_t>(1, P_stride)) + 31u) & ~size_t(31u);
    const size_t blk_st  = (P_st + 7u) >> 3;

    id<MTLBuffer> b_vis   = [dev newBufferWithLength:kBatch * sizeof(int32_t) options:opts];
    id<MTLBuffer> b_slots = [dev newBufferWithLength:kBatch * sizeof(uint16_t) options:opts];
    id<MTLBuffer> b_sc    = [dev newBufferWithLength:size_t(kBatch) * P_st * sizeof(uint16_t) options:opts];
    id<MTLBuffer> b_bm    = [dev newBufferWithLength:size_t(kBatch) * std::max<size_t>(1, blk_st) * sizeof(uint16_t) options:opts];
    id<MTLBuffer> b_sh    = [dev newBufferWithLength:size_t(kBatch) * S_K * 256u * sizeof(uint32_t) options:opts];
    id<MTLBuffer> b_sbh   = [dev newBufferWithLength:size_t(kBatch) * S_K * 256u * sizeof(uint32_t) options:opts];
    id<MTLBuffer> b_lh    = [dev newBufferWithLength:size_t(kBatch) * m_tgs * 256u * sizeof(uint32_t) options:opts];
    id<MTLBuffer> b_meta  = [dev newBufferWithLength:size_t(kBatch) * 4u * sizeof(uint32_t) options:opts];
    id<MTLBuffer> b_lbh   = [dev newBufferWithLength:size_t(kBatch) * m_tgs * 256u * sizeof(uint32_t) options:opts];
    id<MTLBuffer> b_bmeta = [dev newBufferWithLength:size_t(kBatch) * 4u * sizeof(uint32_t) options:opts];
    id<MTLBuffer> b_prm   = [dev newBufferWithLength:256u options:opts];

    NSError* ns_err = nil;
    MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
    rsd.initialCapacity = 16;
    id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
    id<MTLBuffer> fbufs[] = {b_vis, b_slots, b_sc, b_bm, b_sh, b_sbh, b_lh, b_meta, b_lbh, b_bmeta, b_prm};
    for (id<MTLBuffer> buf : fbufs) add_buf_residency(rset, buf);
    [rset commit];
    [q4 addResidencySet:rset];

    for (int32_t off = 0; off < total_rows; off += kBatch) {
        const int32_t cur_B = std::min<int32_t>(kBatch, total_rows - off);
        std::memcpy(b_vis.contents, vis_per_row.data() + off, size_t(cur_B) * sizeof(int32_t));
        if (!slot_per_row.empty()) {
            std::memcpy(b_slots.contents, slot_per_row.data() + off, size_t(cur_B) * sizeof(uint16_t));
        } else {
            std::memset(b_slots.contents, 0, size_t(cur_B) * sizeof(uint16_t));
        }

        P5DecodeArgs da{};
        da.q_gpu_addr           = b_q.gpuAddress + uint64_t(off) * kIdxHeads * kIdxHeadDim * sizeof(uint16_t);
        da.keys_gpu_addr        = b_keys ? b_keys.gpuAddress : 0ULL;
        da.w_gpu_addr           = b_w.gpuAddress + uint64_t(off) * kIdxHeads * sizeof(float);
        da.vis_per_req_addr     = b_vis.gpuAddress;
        da.slots_opt_addr       = paged ? b_slots.gpuAddress : 0ULL;
        da.state_pool_gpu_addr  = b_sp ? b_sp.gpuAddress : 0ULL;
        da.scores_u16_addr      = b_sc.gpuAddress;
        da.bmax_u16_addr        = b_bm.gpuAddress;
        da.split_hist_addr      = b_sh.gpuAddress;
        da.split_bhist_addr     = b_sbh.gpuAddress;
        da.lo_hists_addr        = b_lh.gpuAddress;
        da.meta_addr            = b_meta.gpuAddress;
        da.lo_bhists_addr       = b_lbh.gpuAddress;
        da.bmeta_addr           = b_bmeta.gpuAddress;
        da.shared_kv_arena_addr = 0ULL; // Force exact full-scan path!
        da.out_idx_addr         = b_out.gpuAddress + uint64_t(off) * kIdxTopK * sizeof(int32_t);
        da.out_blocks_addr      = do_blocks ? (b_bout.gpuAddress + uint64_t(off) * kCandTopKBlocks * sizeof(int32_t)) : 0ULL;
        da.param_buf_gpu_addr   = b_prm.gpuAddress;
        da.param_buf_cpu_ptr    = b_prm.contents;
        da.layer_idx            = layer_idx;
        da.B                    = cur_B;
        da.P_stride             = static_cast<int32_t>(P_st);
        da.ratio                = ratio;
        da.kv_src_idx           = kv_src_idx;
        da.shared_kv            = !paged; // In linear mode all rows share b_keys; in paged mode each row uses slot_per_row!
        da.paged                = paged;

        [alloc reset];
        [cb beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp->encode_decode(enc, at, da);
        [enc endEncoding];
        [cb endCommandBuffer];
        if (!submit_and_wait_mtl4(dev, q4, cb, err_out)) {
            [q4 removeResidencySet:rset];
            return false;
        }
    }
    [q4 removeResidencySet:rset];
    return true;
}

} // namespace

bool Metal41P5IndexerDispatcher::initialize(id<MTLDevice> device,
                                            const std::string& shader_path,
                                            std::string* err_out) {
    @autoreleasepool {
        if (device == nil) {
            if (err_out) *err_out = "Null MTLDevice passed to Metal41P5IndexerDispatcher::initialize";
            return false;
        }
        device_ = device;

        std::string source;
        if (!preprocess_local_includes(fs::path(shader_path), source, err_out)) {
            return false;
        }

        NSError* ns_err = nil;
        MTL4CompilerDescriptor* comp_desc = [[MTL4CompilerDescriptor alloc] init];
        comp_desc.label = @"omlx.v41.p5.indexer.compiler";
        id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:comp_desc error:&ns_err];
        if (compiler == nil) {
            if (err_out) {
                const char* msg = ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown error";
                *err_out = std::string("newCompilerWithDescriptor failed: ") + msg;
            }
            return false;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode        = MTLMathModeSafe;

        MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
        lib_desc.name    = @"p5_indexer_w0p1v2";
        lib_desc.source  = [NSString stringWithUTF8String:source.c_str()];
        lib_desc.options = opts;

        library_ = [compiler newLibraryWithDescriptor:lib_desc error:&ns_err];
        if (library_ == nil) {
            if (err_out) {
                const char* msg = ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown compile error";
                *err_out = std::string("MTLLanguageVersion4_1 compile failed: ") + msg;
            }
            return false;
        }

        uint32_t count = 0;

        // 1. Prefill Source PSOs: [do_blocks][paged][has_multiseq]
        for (int db = 0; db < 2; ++db) {
            for (int pg = 0; pg < 2; ++pg) {
                for (int ms = 0; ms < 2; ++ms) {
                    const bool b_db = (db != 0);
                    const bool b_pg = (pg != 0);
                    const bool b_ms = (ms != 0);
                    MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
                    [cv setConstantValue:&b_db type:MTLDataTypeBool atIndex:0];
                    [cv setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
                    [cv setConstantValue:&b_ms type:MTLDataTypeBool atIndex:4];

                    pso_p1_sample_[db][pg][ms] = compile_pso(compiler, library_, @"p5_prefill_pass1_sample", cv, err_out);
                    if (!pso_p1_sample_[db][pg][ms]) return false;
                    ++count;

                    MTLFunctionConstantValues* cv_p2 = [[MTLFunctionConstantValues alloc] init];
                    const bool b_vis_false = false;
                    [cv_p2 setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
                    [cv_p2 setConstantValue:&b_ms type:MTLDataTypeBool atIndex:4];
                    [cv_p2 setConstantValue:&b_vis_false type:MTLDataTypeBool atIndex:5];
                    NSString* p2_fn = b_db ? @"p5_prefill_pass2_stream_blocks" : @"p5_prefill_pass2_stream_noblocks";
                    pso_p2_stream_[db][pg][ms] = compile_pso(compiler, library_, p2_fn, cv_p2, err_out);
                    if (!pso_p2_stream_[db][pg][ms]) return false;
                    ++count;
                }
            }
        }

        // 1b. Shared-KV BQ=64 Pass 2 PSOs with kHasVisArr = true: [do_blocks][paged]
        for (int db = 0; db < 2; ++db) {
            for (int pg = 0; pg < 2; ++pg) {
                const bool b_db = (db != 0);
                const bool b_pg = (pg != 0);
                const bool b_ms = false;
                const bool b_vis_true = true;
                MTLFunctionConstantValues* cv_vis = [[MTLFunctionConstantValues alloc] init];
                [cv_vis setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
                [cv_vis setConstantValue:&b_ms type:MTLDataTypeBool atIndex:4];
                [cv_vis setConstantValue:&b_vis_true type:MTLDataTypeBool atIndex:5];
                NSString* p2_fn = b_db ? @"p5_prefill_pass2_stream_blocks" : @"p5_prefill_pass2_stream_noblocks";
                pso_p2_stream_vis_[db][pg] = compile_pso(compiler, library_, p2_fn, cv_vis, err_out);
                if (!pso_p2_stream_vis_[db][pg]) return false;
                ++count;
            }
        }

        pso_p1_tau_ = compile_pso(compiler, library_, @"p5_prefill_pass1_tau", nil, err_out);
        if (!pso_p1_tau_) return false;
        ++count;

        pso_p3_merge_ = compile_pso(compiler, library_, @"p5_prefill_pass3_merge", nil, err_out);
        if (!pso_p3_merge_) return false;
        ++count;

        // 2. Shared-KV BQ=32 High-Utilization PSOs: [do_blocks][paged]
        for (int db = 0; db < 2; ++db) {
            for (int pg = 0; pg < 2; ++pg) {
                const bool b_db = (db != 0);
                const bool b_pg = (pg != 0);
                MTLFunctionConstantValues* cv1 = [[MTLFunctionConstantValues alloc] init];
                [cv1 setConstantValue:&b_db type:MTLDataTypeBool atIndex:0];
                [cv1 setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
                pso_sh_p1_bq32_[db][pg] = compile_pso(compiler, library_, @"p5_decode_shared_kv_p1_bq32", cv1, err_out);
                if (!pso_sh_p1_bq32_[db][pg]) return false;
                ++count;

                MTLFunctionConstantValues* cv2 = [[MTLFunctionConstantValues alloc] init];
                [cv2 setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
                NSString* fn2 = b_db ? @"p5_decode_shared_kv_p2_bq32_blocks" : @"p5_decode_shared_kv_p2_bq32_noblocks";
                pso_sh_p2_bq32_[db][pg] = compile_pso(compiler, library_, fn2, cv2, err_out);
                if (!pso_sh_p2_bq32_[db][pg]) return false;
                ++count;
            }
        }

        // 3. Post-Candidate PSOs: [paged][has_multiseq]
        for (int pg = 0; pg < 2; ++pg) {
            for (int ms = 0; ms < 2; ++ms) {
                const bool b_pg = (pg != 0);
                const bool b_ms = (ms != 0);
                MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
                [cv setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
                [cv setConstantValue:&b_ms type:MTLDataTypeBool atIndex:4];

                pso_postcand_score_[pg][ms] = compile_pso(compiler, library_, @"p5_postcand_score_direct_nax", cv, err_out);
                if (!pso_postcand_score_[pg][ms]) return false;
                ++count;
            }
        }

        pso_select_512_ = compile_pso(compiler, library_, @"p5_index_select_rows_bf16_512", nil, err_out);
        if (!pso_select_512_) return false;
        ++count;

        // 4. Decode PSOs: [k32][do_blocks][paged] (with kFuseHist = true)
        for (int k32 = 0; k32 < 2; ++k32) {
            NSString* fn = (k32 != 0) ? @"p5_decode_coalesced_nax_k32" : @"p5_decode_coalesced_nax_k16";
            for (int db = 0; db < 2; ++db) {
                for (int pg = 0; pg < 2; ++pg) {
                    const bool b_db = (db != 0);
                    const bool b_pg = (pg != 0);
                    const bool b_fh = true;
                    MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
                    [cv setConstantValue:&b_db type:MTLDataTypeBool atIndex:0];
                    [cv setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
                    [cv setConstantValue:&b_fh type:MTLDataTypeBool atIndex:3];

                    pso_dec_nax_[k32][db][pg] = compile_pso(compiler, library_, fn, cv, err_out);
                    if (!pso_dec_nax_[k32][db][pg]) return false;
                    ++count;
                }
            }
        }

        pso_dec_m1_ = compile_pso(compiler, library_, @"p5_decode_multitg_m1", nil, err_out);
        if (!pso_dec_m1_) return false;
        ++count;

        pso_dec_m2_ = compile_pso(compiler, library_, @"p5_decode_multitg_m2", nil, err_out);
        if (!pso_dec_m2_) return false;
        ++count;

        pso_dec_m2_sc_ = compile_pso(compiler, library_, @"p5_decode_multitg_m2_sc", nil, err_out);
        if (!pso_dec_m2_sc_) return false;
        ++count;

        pso_sort_chron_ = compile_pso(compiler, library_, @"p5_sort_chronological", nil, err_out);
        if (!pso_sort_chron_) return false;
        ++count;

        pso_sort_chron_sc_ = compile_pso(compiler, library_, @"p5_sort_chronological_sc", nil, err_out);
        if (!pso_sort_chron_sc_) return false;
        ++count;

        pso_verify_key_ = compile_pso(compiler, library_, @"p5_verify_bf16_ordered_exact", nil, err_out);
        if (!pso_verify_key_) return false;
        ++count;

        // 5. Option 3B Verify Indexer BQ=16 PSOs: [do_blocks][paged] (kFuseHist = true)
        for (int db = 0; db < 2; ++db) {
            for (int pg = 0; pg < 2; ++pg) {
                const bool b_db = (db != 0);
                const bool b_pg = (pg != 0);
                const bool b_fh = true;
                MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
                [cv setConstantValue:&b_db type:MTLDataTypeBool atIndex:0];
                [cv setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
                [cv setConstantValue:&b_fh type:MTLDataTypeBool atIndex:3];
                pso_verify_bq16_[db][pg] = compile_pso(compiler, library_, @"p5_verify_indexer_bq16", cv, err_out);
                if (!pso_verify_bq16_[db][pg]) return false;
                ++count;
            }
        }

        // 6. Option 3B Verify Post-Candidate NAX PSOs: [paged]
        for (int pg = 0; pg < 2; ++pg) {
            const bool b_pg = (pg != 0);
            MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
            [cv setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
            pso_verify_postcand_[pg] = compile_pso(compiler, library_, @"p5_verify_postcand_nax", cv, err_out);
            if (!pso_verify_postcand_[pg]) return false;
            ++count;
        }

        // 7. Track B TB-2 Opt-In --opt-in-idx-turbo2 PSOs (SoA-128 across all 8 slabs!)
        pso_turbo2_score_ = compile_pso(compiler, library_, @"p5_turbo2_score_soa128", nil, err_out);
        if (!pso_turbo2_score_) return false;
        ++count;
        pso_turbo2_hist_ = compile_pso(compiler, library_, @"p5_turbo2_build_hist_bmax", nil, err_out);
        if (!pso_turbo2_hist_) return false;
        ++count;
        pso_turbo2_postcand_ = compile_pso(compiler, library_, @"p5_turbo2_postcand_soa128", nil, err_out);
        if (!pso_turbo2_postcand_) return false;
        ++count;

        // 7. NP-2 Streaming Verify (Prof-K) + Zero-Sync GPU-Indirect + qmask-Clustered Post-Cand PSOs

        for (int db = 0; db < 2; ++db) {
            for (int pg = 0; pg < 2; ++pg) {
                const bool b_db = (db != 0);
                const bool b_pg = (pg != 0);
                const bool b_fh = true;
                MTLFunctionConstantValues* cv_fh = [[MTLFunctionConstantValues alloc] init];
                [cv_fh setConstantValue:&b_db type:MTLDataTypeBool atIndex:0];
                [cv_fh setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
                [cv_fh setConstantValue:&b_fh type:MTLDataTypeBool atIndex:3];

                pso_vstream_p1_sample_[db][pg] = compile_pso(compiler, library_, @"p5_verify_pass1_sample", cv_fh, err_out);
                if (!pso_vstream_p1_sample_[db][pg]) return false;
                ++count;

                pso_vstream_fb_score_[db][pg] = compile_pso(compiler, library_, @"p5_verify_fallback_score_fusehist", cv_fh, err_out);
                if (!pso_vstream_fb_score_[db][pg]) return false;
                ++count;

                MTLFunctionConstantValues* cv_p2 = [[MTLFunctionConstantValues alloc] init];
                [cv_p2 setConstantValue:&b_db type:MTLDataTypeBool atIndex:0];
                [cv_p2 setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
                pso_vstream_p2_[db][pg] = compile_pso(compiler, library_, @"p5_verify_pass2_stream", cv_p2, err_out);
                if (!pso_vstream_p2_[db][pg]) return false;
                ++count;
            }
        }

        {
            const bool b_fh = true;
            MTLFunctionConstantValues* cv_tau = [[MTLFunctionConstantValues alloc] init];
            [cv_tau setConstantValue:&b_fh type:MTLDataTypeBool atIndex:3];
            pso_vstream_p1_tau_ = compile_pso(compiler, library_, @"p5_verify_pass1_tau", cv_tau, err_out);
            if (!pso_vstream_p1_tau_) return false;
            ++count;
        }

        pso_vstream_p3_keys_ = compile_pso(compiler, library_, @"p5_verify_pass3_merge_keys", nil, err_out);
        if (!pso_vstream_p3_keys_) return false;
        ++count;

        pso_vstream_p3_blocks_ = compile_pso(compiler, library_, @"p5_verify_pass3_merge_blocks", nil, err_out);
        if (!pso_vstream_p3_blocks_) return false;
        ++count;

        pso_ovf_indirect_ = compile_pso(compiler, library_, @"p5_write_ovf_indirect_args", nil, err_out);
        if (!pso_ovf_indirect_) return false;
        ++count;

        pso_qmask_build_ = compile_pso(compiler, library_, @"rt2_p5_build_union_qmask_clustered_t1", nil, err_out);
        if (!pso_qmask_build_) return false;
        ++count;

        for (int pg = 0; pg < 2; ++pg) {
            const bool b_pg = (pg != 0);
            MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
            [cv setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
            pso_qmask_n32_[pg] = compile_pso(compiler, library_, @"rt2_p5_verify_postcand_headtiled_union_n32", cv, err_out);
            if (!pso_qmask_n32_[pg]) return false;
            ++count;

            pso_qmask_4blk_n16_[pg] = compile_pso(compiler, library_, @"rt2_p5_verify_postcand_4blk_skip_n16", cv, err_out);
            if (!pso_qmask_4blk_n16_[pg]) return false;
            ++count;
        }

        pso_select_512_blkid_det_ = compile_pso(compiler, library_, @"rt2_p5_index_select_rows_bf16_512_blkid_det", nil, err_out);
        if (!pso_select_512_blkid_det_) return false;

        // 7. UP6-P8 Split-Prefix Shared-KV BW1 & Merge Pair PSOs
        pso_p3_merge_scores_ = compile_pso(compiler, library_, @"p5_prefill_pass3_merge_scores", nil, err_out);
        if (!pso_p3_merge_scores_) return false;
        ++count;
        pso_write_ovf_ind_ = compile_pso(compiler, library_, @"p5_write_ovf_indirect_args", nil, err_out);
        if (!pso_write_ovf_ind_) return false;
        ++count;
        pso_bw1_zero_ = compile_pso(compiler, library_, @"p5_bw1_zero_counters", nil, err_out);
        if (!pso_bw1_zero_) return false;
        ++count;
        for (int db = 0; db < 2; ++db) {
            NSString* p1_fn = (db != 0) ? @"p5_bw1_p1_sample_blocks" : @"p5_bw1_p1_sample_noblocks";
            NSString* p2_fn = (db != 0) ? @"p5_bw1_p2_stream_blocks" : @"p5_bw1_p2_stream_noblocks";
            MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
            const bool b_pg = true;
            [cv setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
            pso_bw1_p1_[db] = compile_pso(compiler, library_, p1_fn, cv, err_out);
            if (!pso_bw1_p1_[db]) return false;
            ++count;
            pso_bw1_p2_[db] = compile_pso(compiler, library_, p2_fn, cv, err_out);
            if (!pso_bw1_p2_[db]) return false;
            ++count;
        }
        pso_bw1_p3_ = compile_pso(compiler, library_, @"p5_bw1_pass3_merge", nil, err_out);
        if (!pso_bw1_p3_) return false;
        ++count;
        pso_bw1_write_ovf_ = compile_pso(compiler, library_, @"p5_bw1_write_ovf_args", nil, err_out);
        if (!pso_bw1_write_ovf_) return false;
        ++count;
        {
            MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
            const bool b_pg = true;
            [cv setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
            pso_bw1_eq_fb_ = compile_pso(compiler, library_, @"p5_bw1_eq_bin_fallback", cv, err_out);
            if (!pso_bw1_eq_fb_) return false;
            ++count;
            pso_bw1_gt_fb_ = compile_pso(compiler, library_, @"p5_bw1_gt_ovf_fallback", cv, err_out);
            if (!pso_bw1_gt_fb_) return false;
            ++count;
        }
        pso_merge_pair_ = compile_pso(compiler, library_, @"p5_merge_topk_pair", nil, err_out);
        if (!pso_merge_pair_) return false;
        ++count;

        // 8. DEV-01D Restored UP1-P08 KI8 & FP4-TGMem Prefill Pass 2 PSOs
        for (int db = 0; db < 2; ++db) {
            for (int pg = 0; pg < 2; ++pg) {
                for (int ms = 0; ms < 2; ++ms) {
                    const bool b_db = (db != 0);
                    const bool b_pg = (pg != 0);
                    const bool b_ms = (ms != 0);
                    const bool b_vis_false = false;
                    MTLFunctionConstantValues* cv_p2 = [[MTLFunctionConstantValues alloc] init];
                    [cv_p2 setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
                    [cv_p2 setConstantValue:&b_ms type:MTLDataTypeBool atIndex:4];
                    [cv_p2 setConstantValue:&b_vis_false type:MTLDataTypeBool atIndex:5];

                    NSString* ki8_fn = b_db ? @"p5_prefill_pass2_ki8_blocks" : @"p5_prefill_pass2_ki8_noblocks";
                    pso_p2_ki8_[db][pg][ms] = compile_pso(compiler, library_, ki8_fn, cv_p2, err_out);
                    if (!pso_p2_ki8_[db][pg][ms]) return false;
                    ++count;

                    for (int p128 = 0; p128 < 2; ++p128) {
                        NSString* fp4_fn = (p128 != 0)
                            ? (b_db ? @"p5_prefill_pass2_fp4_tgmem_pad128_blocks" : @"p5_prefill_pass2_fp4_tgmem_pad128_noblocks")
                            : (b_db ? @"p5_prefill_pass2_fp4_tgmem_blocks"        : @"p5_prefill_pass2_fp4_tgmem_noblocks");
                        pso_p2_fp4_tgmem_[p128][db][pg][ms] = compile_pso(compiler, library_, fp4_fn, cv_p2, err_out);
                        if (!pso_p2_fp4_tgmem_[p128][db][pg][ms]) return false;
                        ++count;
                    }
                }
            }
        }

        // 9. DEV-01D Restored UP2-P8 v3 Verify PSOs
        for (int db = 0; db < 2; ++db) {
            for (int pg = 0; pg < 2; ++pg) {
                const bool b_db = (db != 0);
                const bool b_pg = (pg != 0);
                const bool b_fh = true;
                MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
                [cv setConstantValue:&b_db type:MTLDataTypeBool atIndex:0];
                [cv setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
                [cv setConstantValue:&b_fh type:MTLDataTypeBool atIndex:3];
                pso_v3_verify_dbuf32_[db][pg] = compile_pso(compiler, library_, @"p5_v3_verify_hq_dbuf32_k32", cv, err_out);
                if (!pso_v3_verify_dbuf32_[db][pg]) return false;
                ++count;
            }
        }
        for (int pg = 0; pg < 2; ++pg) {
            const bool b_pg = (pg != 0);
            MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
            [cv setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];
            pso_v3_verify_postcand_soa_4tg_[pg] = compile_pso(compiler, library_, @"p5_v3_verify_postcand_soa_4tg", cv, err_out);
            if (!pso_v3_verify_postcand_soa_4tg_[pg]) return false;
            ++count;
        }
        pso_v3_walkfirst_ = compile_pso(compiler, library_, @"p5_v3_walkfirst_reg16k_scalar_noalloca", nil, err_out);
        if (!pso_v3_walkfirst_) return false;
        ++count;

        // 10. DEV-01D Restored UP3-P1/P5/P6 PSOs
        pso_short_ctx_select_sort_512_ = compile_pso(compiler, library_, @"p5_short_ctx_select_sort_512", nil, err_out);
        if (!pso_short_ctx_select_sort_512_) return false;
        ++count;
        pso_fill_id_blks_ = compile_pso(compiler, library_, @"p5_fill_identity_blocks", nil, err_out);
        if (!pso_fill_id_blks_) return false;
        ++count;
        pso_tau_tile_pub_u32_ = compile_pso(compiler, library_, @"v41_p5_tau_tile_pub_u32", nil, err_out);
        if (!pso_tau_tile_pub_u32_) return false;
        ++count;
        pso_topk_check_ = compile_pso(compiler, library_, @"v41_ci_validate_topk_asc", nil, err_out);
        if (!pso_topk_check_) return false;
        ++count;
        pso_dual_shift_v3_ = compile_pso(compiler, library_, @"v41_p5_dual_shift_v3_exact", nil, err_out);
        if (!pso_dual_shift_v3_) return false;
        ++count;
        pso_spec_diag_ = compile_pso(compiler, library_, @"v41_p5_spec_diag_sample", nil, err_out);
        if (!pso_spec_diag_) return false;
        ++count;

        // 11. DEV-01D Restored UP7-P10 Path A / Path B / Hierarchical Pass 3 / Prefix-Grouped PSOs
        for (int db = 0; db < 2; ++db) {
            for (int pg = 0; pg < 2; ++pg) {
                const bool b_db = (db != 0);
                const bool b_pg = (pg != 0);
                MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
                [cv setConstantValue:&b_db type:MTLDataTypeBool atIndex:0];
                [cv setConstantValue:&b_pg type:MTLDataTypeBool atIndex:1];

                pso_verify_csr_path_a_[db][pg] = compile_pso(compiler, library_, @"p5_verify_indexer_csr_atomic_hist_bq16", cv, err_out);
                if (!pso_verify_csr_path_a_[db][pg]) return false;
                ++count;

                pso_verify_pathb_sample_tau_[db][pg] = compile_pso(compiler, library_, @"p5_verify_pathb_sample_tau", cv, err_out);
                if (!pso_verify_pathb_sample_tau_[db][pg]) return false;
                ++count;

                pso_verify_pathb_bmp_[db][pg] = compile_pso(compiler, library_, @"p5_verify_pathb_stream_bmp", cv, err_out);
                if (!pso_verify_pathb_bmp_[db][pg]) return false;
                ++count;

                pso_verify_prefix_kouter_[db][pg] = compile_pso(compiler, library_, @"p5_verify_prefix_grouped_kouter_headtiled_k32", cv, err_out);
                if (!pso_verify_prefix_kouter_[db][pg]) return false;
                ++count;
            }
        }
        pso_dec_m1_csr_ = compile_pso(compiler, library_, @"p5_decode_multitg_m1_csr", nil, err_out);
        if (!pso_dec_m1_csr_) return false;
        ++count;
        pso_dec_m2_csr_ = compile_pso(compiler, library_, @"p5_decode_multitg_m2_csr", nil, err_out);
        if (!pso_dec_m2_csr_) return false;
        ++count;
        pso_pass3_hier_3a_ = compile_pso(compiler, library_, @"p5_pass3_hier_merge_3a", nil, err_out);
        if (!pso_pass3_hier_3a_) return false;
        ++count;
        pso_pass3_hier_3b_ = compile_pso(compiler, library_, @"p5_pass3_hier_merge_3b", nil, err_out);
        if (!pso_pass3_hier_3b_) return false;
        ++count;
        pso_zero_u32_ = compile_pso(compiler, library_, @"p5_zero_u32", nil, err_out);
        if (!pso_zero_u32_) return false;
        ++count;

        pso_count_   = count;
        kernel_mode_ = parse_p5_kernel_mode_env();
        fp4_pad128_  = parse_p5_fp4_pad128_env();
        initialized_ = true;
        return true;
    }
}

uint32_t Metal41P5IndexerDispatcher::encode_prefill_source(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5PrefillSourceArgs& a
) const {
    const bool do_blocks = is_candidate_source_layer(a.layer_idx);
    const int db = do_blocks ? 1 : 0;
    const int pg = a.paged ? 1 : 0;
    const int ms = a.has_multiseq ? 1 : 0;

    const int32_t default_tile = static_cast<int32_t>(resolve_prefill_s_tile_cap(do_blocks, static_cast<uint32_t>(std::max<int32_t>(64, a.S))));
    const int32_t s_tile_cap = std::max<int32_t>(64, (a.s_tile_cap > 0) ? a.s_tile_cap : default_tile);

    const uint64_t samp_sc_addr = (a.samp_scores_addr != 0ULL) ? a.samp_scores_addr : a.gt_ring_i_addr;
    const uint64_t samp_bm_addr = (a.samp_bmax_addr != 0ULL)   ? a.samp_bmax_addr   : a.bgt_ring_i_addr;

    const int32_t total_tiles = std::max<int32_t>(1, (a.P + 63) / 64);
    // Exact 1/64 uniform-stratified sample (256 strata @ 1M, 128 strata @ 524K; full cover when <= 256 tiles)
    const int32_t n_strata    = (total_tiles <= static_cast<int32_t>(kP5PrefillStrata))
        ? total_tiles
        : std::min<int32_t>(static_cast<int32_t>(kP5PrefillStrata), std::max<int32_t>(128, total_tiles / 64));
    const int32_t n_p1_splits = std::min<int32_t>(static_cast<int32_t>(kP5PrefillP1Splits), n_strata);
    const uint32_t samp_len   = static_cast<uint32_t>(n_strata * 64);
    const uint32_t samp_blks  = static_cast<uint32_t>(n_strata * 8);
    const uint32_t tot_blks   = static_cast<uint32_t>((a.P + 7) / 8);

    // DEV-03: Build bounded-scratch chunk spans for BOTH single-seq and MultiSeq (strictly cur_S <= s_tile_cap)!
    struct ChunkSpan {
        int32_t  q_off;
        int32_t  cur_S;
        uint32_t tgid_y_off;
        uint32_t n_qblks;
    };
    std::vector<ChunkSpan> chunks;
    if (!a.has_multiseq) {
        for (int32_t q_off = 0; q_off < a.S; q_off += s_tile_cap) {
            const int32_t cur_S = std::min<int32_t>(s_tile_cap, a.S - q_off);
            chunks.push_back(ChunkSpan{
                q_off, cur_S, 0u, static_cast<uint32_t>(std::max<int32_t>(1, (cur_S + 63) / 64))
            });
        }
    } else {
        const MultiSeqMeta* ms_cpu = a.multiseq_cpu_ptr;
        const uint32_t n_seqs = ms_cpu ? std::min<uint32_t>(ms_cpu->num_seqs, kMaxBatch) : 0u;
        int32_t cur_q_off = 0, cur_S = 0;
        uint32_t cur_ty_off = 0u, cur_n_qblks = 0u, g_ty = 0u;
        auto flush_chunk = [&]() {
            if (cur_S > 0) {
                chunks.push_back(ChunkSpan{cur_q_off, cur_S, cur_ty_off, cur_n_qblks});
                cur_q_off  += cur_S;
                cur_S       = 0;
                cur_ty_off  = g_ty;
                cur_n_qblks = 0u;
            }
        };
        for (uint32_t r = 0u; r < n_seqs; ++r) {
            const uint32_t sl = ms_cpu->seq_len[r];
            const uint32_t nt = (sl + 63u) >> 6;
            for (uint32_t lt = 0u; lt < nt; ++lt) {
                const int32_t tile_toks = static_cast<int32_t>(std::min<uint32_t>(64u, sl - lt * 64u));
                if (cur_S > 0 && cur_S + tile_toks > s_tile_cap) {
                    flush_chunk();
                }
                cur_S       += tile_toks;
                cur_n_qblks += 1u;
                g_ty        += 1u;
            }
        }
        flush_chunk();
    }

    for (uint32_t tile_idx = 0u; tile_idx < static_cast<uint32_t>(chunks.size()); ++tile_idx) {
        if (tile_idx > 0u) {
            [enc barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        }

        const ChunkSpan& span = chunks[tile_idx];
        const int32_t  q_off   = span.q_off;
        const int32_t  cur_S   = span.cur_S;
        const uint32_t n_qblks = span.n_qblks;

        const uint64_t param_off = uint64_t(tile_idx) * 256ULL;
        auto* p_base   = static_cast<uint8_t*>(a.param_buf_cpu_ptr) + param_off;
        auto* prm_main = reinterpret_cast<P5PrefillParams*>(p_base + 0);   // 80 B
        auto* prm_tk   = reinterpret_cast<P5TauParams*>(p_base + 80);      // 32 B
        auto* prm_tb   = reinterpret_cast<P5TauParams*>(p_base + 112);     // 32 B
        auto* prm_mk   = reinterpret_cast<P5MergeParams*>(p_base + 144);   // 32 B
        auto* prm_mb   = reinterpret_cast<P5MergeParams*>(p_base + 176);   // 32 B

        *prm_main = P5PrefillParams{
            .S            = cur_S,
            .P            = a.P,
            .before       = a.before + q_off,
            .ratio        = a.ratio,
            .n_strata     = n_strata,
            .n_p1_splits  = n_p1_splits,
            .S_K          = static_cast<int32_t>(kP5PrefillSK),
            .gt_cap       = static_cast<int32_t>(kP5PrefillGtCap),
            .eq_cap       = static_cast<int32_t>(kP5PrefillEqCap),
            .K_val        = static_cast<int32_t>(kIdxTopK),
            .K_blk        = do_blocks ? static_cast<int32_t>(kCandTopKBlocks) : 0,
            .bgt_cap      = static_cast<int32_t>(kP5PrefillBgtCap),
            .beq_cap      = static_cast<int32_t>(kP5PrefillBeqCap),
            .force_latest = do_blocks ? 1 : 0,
            .kv_src_idx   = a.kv_src_idx,
            .slot_id      = a.slot_id,
            .q_tile_off   = q_off,
            .tgid_y_off   = static_cast<int32_t>(span.tgid_y_off),
            ._pad0            = 0u,
            .q_mx4_sc_off_u32 = (a.q_sc_gpu_addr > a.q_gpu_addr && ((a.q_sc_gpu_addr - a.q_gpu_addr) & 3ULL) == 0ULL)
                ? static_cast<uint32_t>((a.q_sc_gpu_addr - a.q_gpu_addr) >> 2) : 0u,
        };
        const uint32_t ms_bit        = a.has_multiseq ? 2u : 0u;
        const uint32_t reset_ovf_bit = (tile_idx == 0u) ? 8u : 0u;
        *prm_tk = P5TauParams{
            .S          = static_cast<uint32_t>(cur_S),
            .N          = samp_len,
            .K_rank     = compute_prefill_key_sample_rank(static_cast<uint32_t>(std::max<int32_t>(1, a.P)), samp_len, kIdxTopK),
            .P_max      = static_cast<uint32_t>(std::max<int32_t>(0, a.P)),
            .ratio      = a.ratio,
            .q_tile_off = q_off,
            .flags      = ms_bit | reset_ovf_bit,
            ._pad       = 0u,
        };
        *prm_tb = P5TauParams{
            .S          = static_cast<uint32_t>(cur_S),
            .N          = samp_blks,
            .K_rank     = compute_l20_block_sample_rank(tot_blks, samp_blks, kCandTopKBlocks),
            .P_max      = static_cast<uint32_t>(std::max<int32_t>(0, a.P)),
            .ratio      = a.ratio,
            .q_tile_off = q_off,
            .flags      = 1u | ms_bit,
            ._pad       = 0u,
        };
        *prm_mk = P5MergeParams{
            .S        = static_cast<uint32_t>(cur_S),
            .S_K      = kP5PrefillSK,
            .gt_cap   = kP5PrefillGtCap,
            .eq_cap   = kP5PrefillEqCap,
            .K_val    = kIdxTopK,
            .sort_out = 1u,
            ._pad0    = 0u,
            ._pad1    = 0u,
        };
        *prm_mb = P5MergeParams{
            .S        = static_cast<uint32_t>(cur_S),
            .S_K      = kP5PrefillSK,
            .gt_cap   = kP5PrefillBgtCap,
            .eq_cap   = kP5PrefillBeqCap,
            .K_val    = kCandTopKBlocks,
            .sort_out = 1u,
            ._pad0    = 0u,
            ._pad1    = 0u,
        };

        const uint64_t q_p2_addr      = a.has_multiseq
            ? a.q_gpu_addr
            : (a.q_gpu_addr + uint64_t(q_off) * kIdxHeads * kIdxHeadDim * sizeof(uint16_t));
        const uint64_t w_p2_addr      = a.has_multiseq
            ? a.w_gpu_addr
            : (a.w_gpu_addr + uint64_t(q_off) * kIdxHeads * sizeof(float));
        const uint64_t out_tile_addr  = a.out_idx_addr    + uint64_t(q_off) * kIdxTopK * sizeof(int32_t);
        const uint64_t blks_tile_addr = a.out_blocks_addr + uint64_t(q_off) * kCandTopKBlocks * sizeof(int32_t);
        const uint64_t p_gpu          = a.param_buf_gpu_addr + param_off;
        const uint64_t ms_safe_addr   = (a.multiseq_gpu_addr != 0ULL) ? a.multiseq_gpu_addr : p_gpu;

        // Pass 1A: Prof-K 1/64 Uniform-Stratified Sample (global q/w addressed via q_tile_off!)
        [arg_table setAddress:a.q_gpu_addr          atIndex:0];
        [arg_table setAddress:a.keys_gpu_addr       atIndex:1];
        [arg_table setAddress:a.w_gpu_addr          atIndex:2];
        [arg_table setAddress:p_gpu                 atIndex:3];
        [arg_table setAddress:samp_sc_addr          atIndex:4];
        [arg_table setAddress:samp_bm_addr          atIndex:5];
        [arg_table setAddress:a.state_pool_gpu_addr atIndex:6];
        [arg_table setAddress:ms_safe_addr          atIndex:7];
        [arg_table setAddress:p_gpu                 atIndex:8];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_p1_sample_[db][pg][ms]];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_p1_splits),
                                              static_cast<NSUInteger>(n_qblks), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass 1B: Exact Per-Sequence Sample Tau Extraction + One-Time Sticky ovf_flag[0] Reset
        [arg_table setAddress:samp_sc_addr        atIndex:0];
        [arg_table setAddress:p_gpu + 80u         atIndex:1];
        [arg_table setAddress:a.tau_addr          atIndex:2];
        [arg_table setAddress:ms_safe_addr        atIndex:3];
        [arg_table setAddress:p_gpu               atIndex:4];
        [arg_table setAddress:a.ovf_flag_addr     atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_p1_tau_];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cur_S), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (do_blocks) {
            [arg_table setAddress:samp_bm_addr        atIndex:0];
            [arg_table setAddress:p_gpu + 112u        atIndex:1];
            [arg_table setAddress:a.tau_blk_addr      atIndex:2];
            [arg_table setAddress:ms_safe_addr        atIndex:3];
            [arg_table setAddress:p_gpu               atIndex:4];
            [arg_table setAddress:a.ovf_flag_addr     atIndex:5];
            [enc setArgumentTable:arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cur_S), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass 2: Streaming Strict > tau + Split-Private gt_ring + Bounded Ascending eq_ring
        [arg_table setAddress:q_p2_addr             atIndex:0];
        [arg_table setAddress:a.keys_gpu_addr       atIndex:1];
        [arg_table setAddress:w_p2_addr             atIndex:2];
        [arg_table setAddress:a.tau_addr            atIndex:3];
        [arg_table setAddress:a.tau_blk_addr        atIndex:4];
        [arg_table setAddress:p_gpu                 atIndex:5];
        [arg_table setAddress:a.gt_ring_k_addr      atIndex:6];
        [arg_table setAddress:a.gt_ring_i_addr      atIndex:7];
        [arg_table setAddress:a.eq_ring_i_addr      atIndex:8];
        [arg_table setAddress:a.gt_cnt_addr         atIndex:9];
        [arg_table setAddress:a.eq_cnt_addr         atIndex:10];
        [arg_table setAddress:a.ovf_flag_addr       atIndex:11];
        [arg_table setAddress:a.bgt_ring_k_addr     atIndex:12];
        [arg_table setAddress:a.bgt_ring_i_addr     atIndex:13];
        [arg_table setAddress:a.beq_ring_i_addr     atIndex:14];
        [arg_table setAddress:a.bgt_cnt_addr        atIndex:15];
        [arg_table setAddress:a.beq_cnt_addr        atIndex:16];
        [arg_table setAddress:a.state_pool_gpu_addr atIndex:17];
        [arg_table setAddress:ms_safe_addr          atIndex:18];
        [arg_table setAddress:p_gpu                 atIndex:19];
        [enc setArgumentTable:arg_table];
        const P5KernelMode eff_mode = select_p5_kernel_mode(a.layer_idx, kernel_mode_);
        id<MTLComputePipelineState> p2_pso = pso_p2_stream_[db][pg][ms];
        if (eff_mode == P5KernelMode::kKi8 && pso_p2_ki8_[db][pg][ms] != nil) {
            p2_pso = pso_p2_ki8_[db][pg][ms];
        } else if (eff_mode == P5KernelMode::kFp4TgMem) {
            const int p128 = fp4_pad128_ ? 1 : 0;
            if (pso_p2_fp4_tgmem_[p128][db][pg][ms] != nil) {
                p2_pso = pso_p2_fp4_tgmem_[p128][db][pg][ms];
            }
        }
        [enc setComputePipelineState:p2_pso];
        [enc dispatchThreadgroups:MTLSizeMake(kP5PrefillSK, static_cast<NSUInteger>(n_qblks), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass 3: Exact Split Radix Merge + Full 32-Bit Deterministic Tie Overflow + Chronological Sort
        [arg_table setAddress:a.gt_ring_k_addr atIndex:0];
        [arg_table setAddress:a.gt_ring_i_addr atIndex:1];
        [arg_table setAddress:a.eq_ring_i_addr atIndex:2];
        [arg_table setAddress:a.gt_cnt_addr    atIndex:3];
        [arg_table setAddress:a.eq_cnt_addr    atIndex:4];
        [arg_table setAddress:p_gpu + 144u     atIndex:5];
        [arg_table setAddress:out_tile_addr    atIndex:6];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_p3_merge_];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cur_S), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (do_blocks) {
            [arg_table setAddress:a.bgt_ring_k_addr atIndex:0];
            [arg_table setAddress:a.bgt_ring_i_addr atIndex:1];
            [arg_table setAddress:a.beq_ring_i_addr atIndex:2];
            [arg_table setAddress:a.bgt_cnt_addr    atIndex:3];
            [arg_table setAddress:a.beq_cnt_addr    atIndex:4];
            [arg_table setAddress:p_gpu + 176u      atIndex:5];
            [arg_table setAddress:blks_tile_addr    atIndex:6];
            [enc setArgumentTable:arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cur_S), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    return static_cast<uint32_t>(chunks.size()) * (do_blocks ? 6u : 4u);
}

void Metal41P5IndexerDispatcher::encode_post_candidate(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5PostCandArgs& a
) const {
    if (a.n_blks < 0 || a.n_blks > static_cast<int32_t>(kCandTopKBlocks)) {
        throw std::invalid_argument(
            "Metal41P5IndexerDispatcher::encode_post_candidate: n_blks (" +
            std::to_string(a.n_blks) + ") exceeds kCandTopKBlocks (" +
            std::to_string(kCandTopKBlocks) + ")");
    }
    if (a.S <= 0 || a.n_blks == 0) {
        return;
    }
    const int pg = a.paged ? 1 : 0;
    const int ms = a.has_multiseq ? 1 : 0;

    // NP-2: Chunk S strictly so scores_u16 <= scores_u16_cap_bytes (<= 128 MiB -> eliminates 256 MiB OOB @ M=8192!)
    // and use order-invariant blk_id-keyed rt2_p5_index_select_rows_bf16_512_blkid_det!
    const uint64_t row_bytes = uint64_t(a.n_blks) * 8ULL * sizeof(uint16_t);
    const uint64_t cap_bytes = (a.scores_u16_cap_bytes > 0ULL) ? a.scores_u16_cap_bytes : kP5VerifyScoresMaxBytes;
    if (row_bytes > cap_bytes) {
        throw std::invalid_argument(
            "Metal41P5IndexerDispatcher::encode_post_candidate: single row_bytes (" +
            std::to_string(row_bytes) + ") exceeds scores_u16_cap_bytes (" +
            std::to_string(cap_bytes) + ")");
    }
    const int32_t  s_chunk_max = std::max<int32_t>(1, static_cast<int32_t>(std::min<uint64_t>(uint64_t(a.S), cap_bytes / std::max<uint64_t>(1ULL, row_bytes))));

    const uint64_t safe_sp   = (a.state_pool_gpu_addr != 0ULL) ? a.state_pool_gpu_addr : a.param_buf_gpu_addr;
    const uint64_t safe_ms   = (a.multiseq_gpu_addr   != 0ULL) ? a.multiseq_gpu_addr   : a.param_buf_gpu_addr;
    const uint64_t safe_keys = (a.keys_gpu_addr       != 0ULL) ? a.keys_gpu_addr       : a.param_buf_gpu_addr;
    const bool emit_sc       = (a.topk_sc_u16_addr != 0ULL);
    const uint64_t safe_sc   = emit_sc ? a.topk_sc_u16_addr : a.scores_u16_addr;

    const uint32_t packed_slot_flags = (a.slot_id & 0xFFFFu)
        | ((a.starts_opt_addr != 0ULL) ? 0x10000u : 0u)
        | ((a.slots_opt_addr  != 0ULL) ? 0x20000u : 0u);
    const uint32_t q_mx4_sc_off_u32 =
        (a.q_sc_gpu_addr > a.q_gpu_addr && ((a.q_sc_gpu_addr - a.q_gpu_addr) & 3ULL) == 0ULL)
            ? static_cast<uint32_t>((a.q_sc_gpu_addr - a.q_gpu_addr) >> 2)
            : 0u;

    uint32_t chunk_idx = 0u;
    for (int32_t q_off = 0; q_off < a.S; q_off += s_chunk_max, ++chunk_idx) {
        if (chunk_idx > 0u) {
            [enc barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        }
        const int32_t cur_S = std::min<int32_t>(s_chunk_max, a.S - q_off);
        const uint64_t p_off = uint64_t(chunk_idx) * 256ULL;
        auto* p_base  = static_cast<uint8_t*>(a.param_buf_cpu_ptr) + p_off;
        auto* prm_sc  = reinterpret_cast<P5PostCandParams*>(p_base + 0);
        auto* prm_sel = reinterpret_cast<P5Select512V3Params*>(p_base + 64);

        *prm_sc = P5PostCandParams{
            .S                = cur_S,
            .P                = a.P,
            .n_blks           = a.n_blks,
            .before           = a.before + q_off,
            .ratio            = a.ratio,
            .K_val            = static_cast<int32_t>(kIdxTopK),
            .kv_src_idx       = a.kv_src_idx,
            .slot_id          = packed_slot_flags,
            .q_base_off       = static_cast<uint32_t>(q_off),
            .q_mx4_sc_off_u32 = q_mx4_sc_off_u32,
            ._pad             = {0u, 0u},
        };
        *prm_sel = P5Select512V3Params{
            .S                = static_cast<uint32_t>(cur_S),
            .n_blks           = static_cast<uint32_t>(a.n_blks),
            .K_val            = kIdxTopK,
            .q_base_off       = static_cast<uint32_t>(q_off),
            .flags            = emit_sc ? 2u : 0u,
            .R_uniform        = 1u,
            .block_q_base_off = static_cast<uint32_t>(q_off),
            ._pad0            = 0u,
        };

        const int32_t  blks_per_tg = (cur_S <= 4) ? 16 : 128;
        const uint32_t n_blk_tgs   = static_cast<uint32_t>(std::max<int32_t>(1, (a.n_blks + blks_per_tg - 1) / blks_per_tg));
        const uint64_t p_gpu       = a.param_buf_gpu_addr + p_off;
        const uint64_t q_chunk     = a.q_gpu_addr + uint64_t(q_off) * kIdxHeads * kIdxHeadDim * sizeof(uint16_t);
        const uint64_t w_chunk     = a.w_gpu_addr + uint64_t(q_off) * kIdxHeads * sizeof(float);
        const uint64_t blk_chunk   = a.block_idx_addr + uint64_t(q_off) * uint64_t(a.n_blks) * sizeof(int32_t);
        const uint64_t safe_starts = (a.starts_opt_addr != 0ULL) ? (a.starts_opt_addr + uint64_t(q_off) * sizeof(int32_t)) : p_gpu;
        const uint64_t safe_slots  = (a.slots_opt_addr  != 0ULL) ? (a.slots_opt_addr  + uint64_t(q_off) * sizeof(uint16_t)) : p_gpu;

        [arg_table setAddress:q_chunk           atIndex:0];
        [arg_table setAddress:safe_keys         atIndex:1];
        [arg_table setAddress:w_chunk           atIndex:2];
        [arg_table setAddress:blk_chunk         atIndex:3];
        [arg_table setAddress:safe_starts       atIndex:4];
        [arg_table setAddress:safe_slots        atIndex:5];
        [arg_table setAddress:p_gpu             atIndex:6];
        [arg_table setAddress:a.scores_u16_addr atIndex:7];
        [arg_table setAddress:safe_sp           atIndex:8];
        [arg_table setAddress:safe_ms           atIndex:9];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_postcand_score_[pg][ms]];
        [enc dispatchThreadgroups:MTLSizeMake(n_blk_tgs, static_cast<NSUInteger>(cur_S), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        [arg_table setAddress:a.scores_u16_addr atIndex:0];
        [arg_table setAddress:a.block_idx_addr  atIndex:1];
        [arg_table setAddress:p_gpu             atIndex:2]; // unused (flags bit0=0)
        [arg_table setAddress:p_gpu + 64u       atIndex:3];
        [arg_table setAddress:a.out_idx_addr    atIndex:4];
        [arg_table setAddress:safe_sc           atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_select_512_blkid_det_];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cur_S), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    }
}

void Metal41P5IndexerDispatcher::encode_decode(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5DecodeArgs& a,
    uint32_t* dispatches_out
) const {
    uint32_t n_disp = 0u;
    const bool do_blocks = is_candidate_source_layer(a.layer_idx);
    const int db_i = do_blocks ? 1 : 0;
    const int pg_i = a.paged ? 1 : 0;

    // DEV-04, DEV-09, DEV-14 & UP6-P8: Native Shared-KV BQ=32 (B=16..32) / BQ=64 (B=33..256) dispatch
    // UP6-P8: Lower ratio=2 row gate 16384 -> 8192 (P_shared_tokens >= 16,384) & Pigeonhole beq_cap!
    const int32_t min_sh_rows = (a.ratio == 2) ? 8192 : 16384;
    if (a.shared_kv && a.B >= 16 && a.P_stride >= min_sh_rows && a.shared_kv_arena_addr != 0ULL) {
        const bool use_bq32 = (a.B <= 32);
        const uint32_t n_qblks = use_bq32
            ? static_cast<uint32_t>((a.B + 31) / 32)
            : static_cast<uint32_t>((a.B + 63) / 64);
        const uint32_t total_tiles = static_cast<uint32_t>(std::max<int32_t>(1, (a.P_stride + 63) / 64));
        const uint32_t n_strata    = std::min<uint32_t>(128u, total_tiles);
        const uint32_t n_p1_splits = std::min<uint32_t>(n_strata, std::max<uint32_t>(16u, 160u / std::max<uint32_t>(1u, n_qblks)));
        const uint32_t S_K         = p5_shared_kv_sk(static_cast<uint32_t>(a.B));
        const uint32_t gt_cap      = std::max<uint32_t>(768u, (131072u + S_K - 1u) / S_K);
        const uint32_t eq_cap      = 576u;
        const uint32_t bgt_cap     = std::max<uint32_t>(512u, (65536u + S_K - 1u) / S_K);
        // RT1-D3-04 binding fix: unconditional beq_cap = 2112 (Pigeonhole exact: >= 2048 + 8 - 1)!
        const uint32_t beq_cap     = 2112u;

        // Carve non-overlapping ring regions inside shared_kv_arena_addr (Pass 1 samp aliases gt_ring_i!)
        uint64_t cur = a.shared_kv_arena_addr;
        const uint64_t gt_ring_i_addr  = cur; cur = align_up(cur + uint64_t(a.B) * S_K * gt_cap * 4ULL, 128ULL);
        const uint64_t gt_ring_k_addr  = cur; cur = align_up(cur + uint64_t(a.B) * S_K * gt_cap * 2ULL, 128ULL);
        const uint64_t eq_ring_i_addr  = cur; cur = align_up(cur + uint64_t(a.B) * S_K * eq_cap * 4ULL, 128ULL);
        const uint64_t gt_cnt_addr     = cur; cur = align_up(cur + uint64_t(S_K) * a.B * 4ULL, 128ULL);
        const uint64_t eq_cnt_addr     = cur; cur = align_up(cur + uint64_t(S_K) * a.B * 4ULL, 128ULL);
        const uint64_t tau_addr        = cur; cur = align_up(cur + uint64_t(a.B) * 2ULL, 128ULL);
        const uint64_t arena_ovf_addr  = cur; cur = align_up(cur + 128ULL, 128ULL);
        const uint64_t ovf_flag_addr   = (a.shared_kv_ovf_addr != 0ULL) ? a.shared_kv_ovf_addr : arena_ovf_addr;
        uint64_t bgt_ring_i_addr = cur, bgt_ring_k_addr = cur, beq_ring_i_addr = cur;
        uint64_t bgt_cnt_addr = cur, beq_cnt_addr = cur, tau_blk_addr = cur;
        if (do_blocks) {
            bgt_ring_i_addr = cur; cur = align_up(cur + uint64_t(a.B) * S_K * bgt_cap * 4ULL, 128ULL);
            bgt_ring_k_addr = cur; cur = align_up(cur + uint64_t(a.B) * S_K * bgt_cap * 2ULL, 128ULL);
            beq_ring_i_addr = cur; cur = align_up(cur + uint64_t(a.B) * S_K * beq_cap * 4ULL, 128ULL);
            bgt_cnt_addr    = cur; cur = align_up(cur + uint64_t(S_K) * a.B * 4ULL, 128ULL);
            beq_cnt_addr    = cur; cur = align_up(cur + uint64_t(S_K) * a.B * 4ULL, 128ULL);
            tau_blk_addr    = cur;
        }

        const uint32_t samp_len  = n_strata * 64u;
        const uint32_t samp_blks = n_strata * 8u;
        const uint32_t tot_blks  = static_cast<uint32_t>((a.P_stride + 7) / 8);
        const uint32_t vis_bit   = (a.vis_per_req_addr != 0ULL) ? 4u : 0u;

        auto* p_base   = static_cast<uint8_t*>(a.param_buf_cpu_ptr);
        auto* prm_main = reinterpret_cast<P5PrefillParams*>(p_base + 0);   // 80 B
        auto* prm_tk   = reinterpret_cast<P5TauParams*>(p_base + 80);      // 32 B
        auto* prm_tb   = reinterpret_cast<P5TauParams*>(p_base + 112);     // 32 B
        auto* prm_mk   = reinterpret_cast<P5MergeParams*>(p_base + 144);   // 32 B
        auto* prm_mb   = reinterpret_cast<P5MergeParams*>(p_base + 176);   // 32 B

        *prm_main = P5PrefillParams{
            .S            = a.B,
            .P            = a.P_stride,
            .before       = a.P_stride * std::max<int32_t>(1, a.ratio) - 1,
            .ratio        = std::max<int32_t>(1, a.ratio),
            .n_strata     = static_cast<int32_t>(n_strata),
            .n_p1_splits  = static_cast<int32_t>(n_p1_splits),
            .S_K          = static_cast<int32_t>(S_K),
            .gt_cap       = static_cast<int32_t>(gt_cap),
            .eq_cap       = static_cast<int32_t>(eq_cap),
            .K_val        = static_cast<int32_t>(kIdxTopK),
            .K_blk        = do_blocks ? static_cast<int32_t>(kCandTopKBlocks) : 0,
            .bgt_cap      = static_cast<int32_t>(bgt_cap),
            .beq_cap      = static_cast<int32_t>(beq_cap),
            .force_latest = do_blocks ? 1 : 0,
            .kv_src_idx   = a.kv_src_idx,
            .slot_id      = a.shared_slot_id,
            .q_tile_off   = 0,
            .tgid_y_off   = 0,
            ._pad0            = (a.vis_per_req_addr != 0ULL) ? 1u : 0u,
            .q_mx4_sc_off_u32 = (a.q_sc_gpu_addr > a.q_gpu_addr && ((a.q_sc_gpu_addr - a.q_gpu_addr) & 3ULL) == 0ULL)
                ? static_cast<uint32_t>((a.q_sc_gpu_addr - a.q_gpu_addr) >> 2) : 0u,
        };
        *prm_tk = P5TauParams{
            .S          = static_cast<uint32_t>(a.B),
            .N          = samp_len,
            .K_rank     = compute_prefill_key_sample_rank(static_cast<uint32_t>(std::max<int32_t>(1, a.P_stride)), samp_len, kIdxTopK),
            .P_max      = static_cast<uint32_t>(std::max<int32_t>(0, a.P_stride)),
            .ratio      = std::max<int32_t>(1, a.ratio),
            .q_tile_off = 0,
            .flags      = vis_bit | 8u, // reset sticky ovf_flag[0] ONCE!
            ._pad       = 0u,
        };
        *prm_tb = P5TauParams{
            .S          = static_cast<uint32_t>(a.B),
            .N          = samp_blks,
            .K_rank     = compute_l20_block_sample_rank(tot_blks, samp_blks, kCandTopKBlocks),
            .P_max      = static_cast<uint32_t>(std::max<int32_t>(0, a.P_stride)),
            .ratio      = std::max<int32_t>(1, a.ratio),
            .q_tile_off = 0,
            .flags      = 1u | vis_bit,
            ._pad       = 0u,
        };
        *prm_mk = P5MergeParams{
            .S        = static_cast<uint32_t>(a.B),
            .S_K      = S_K,
            .gt_cap   = gt_cap,
            .eq_cap   = eq_cap,
            .K_val    = kIdxTopK,
            .sort_out = 1u,
            ._pad0    = 0u,
            ._pad1    = 0u,
        };
        *prm_mb = P5MergeParams{
            .S        = static_cast<uint32_t>(a.B),
            .S_K      = S_K,
            .gt_cap   = bgt_cap,
            .eq_cap   = beq_cap,
            .K_val    = kCandTopKBlocks,
            .sort_out = 1u,
            ._pad0    = 0u,
            ._pad1    = 0u,
        };

        const uint64_t vis_safe_addr = (a.vis_per_req_addr != 0ULL) ? a.vis_per_req_addr : a.param_buf_gpu_addr;
        // Pass 1A (Full GPU utilization: 128 TGs @ B=32 BQ=32, 160 TGs @ B=256 BQ=64)
        [arg_table setAddress:a.q_gpu_addr          atIndex:0];
        [arg_table setAddress:a.keys_gpu_addr       atIndex:1];
        [arg_table setAddress:a.w_gpu_addr          atIndex:2];
        [arg_table setAddress:a.param_buf_gpu_addr  atIndex:3];
        [arg_table setAddress:gt_ring_i_addr        atIndex:4]; // aliased samp_scores
        [arg_table setAddress:bgt_ring_i_addr       atIndex:5]; // aliased samp_bmax
        [arg_table setAddress:a.state_pool_gpu_addr atIndex:6];
        if (use_bq32) {
            [arg_table setAddress:vis_safe_addr        atIndex:7];
        } else {
            [arg_table setAddress:a.param_buf_gpu_addr atIndex:7];
            [arg_table setAddress:vis_safe_addr        atIndex:8];
        }
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:(use_bq32 ? pso_sh_p1_bq32_[db_i][pg_i] : pso_p1_sample_[db_i][pg_i][0])];
        [enc dispatchThreadgroups:MTLSizeMake(n_p1_splits, n_qblks, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ++n_disp;

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass 1B: Exact Sample Tau (honors per-req vis_per_req_addr & resets sticky ovf_flag[0])
        [arg_table setAddress:gt_ring_i_addr            atIndex:0];
        [arg_table setAddress:a.param_buf_gpu_addr + 80 atIndex:1];
        [arg_table setAddress:tau_addr                  atIndex:2];
        [arg_table setAddress:a.param_buf_gpu_addr      atIndex:3];
        [arg_table setAddress:vis_safe_addr             atIndex:4];
        [arg_table setAddress:ovf_flag_addr             atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_p1_tau_];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(a.B), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;
        if (do_blocks) {
            [arg_table setAddress:bgt_ring_i_addr            atIndex:0];
            [arg_table setAddress:a.param_buf_gpu_addr + 112 atIndex:1];
            [arg_table setAddress:tau_blk_addr               atIndex:2];
            [arg_table setAddress:a.param_buf_gpu_addr       atIndex:3];
            [arg_table setAddress:vis_safe_addr              atIndex:4];
            [arg_table setAddress:ovf_flag_addr              atIndex:5];
            [enc setArgumentTable:arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(a.B), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass 2: High-Utilization Shared-KV BQ=32 / BQ=64 Stream
        [arg_table setAddress:a.q_gpu_addr          atIndex:0];
        [arg_table setAddress:a.keys_gpu_addr       atIndex:1];
        [arg_table setAddress:a.w_gpu_addr          atIndex:2];
        [arg_table setAddress:tau_addr              atIndex:3];
        [arg_table setAddress:tau_blk_addr          atIndex:4];
        [arg_table setAddress:a.param_buf_gpu_addr  atIndex:5];
        [arg_table setAddress:gt_ring_k_addr        atIndex:6];
        [arg_table setAddress:gt_ring_i_addr        atIndex:7];
        [arg_table setAddress:eq_ring_i_addr        atIndex:8];
        [arg_table setAddress:gt_cnt_addr           atIndex:9];
        [arg_table setAddress:eq_cnt_addr           atIndex:10];
        [arg_table setAddress:ovf_flag_addr         atIndex:11];
        [arg_table setAddress:bgt_ring_k_addr       atIndex:12];
        [arg_table setAddress:bgt_ring_i_addr       atIndex:13];
        [arg_table setAddress:beq_ring_i_addr       atIndex:14];
        [arg_table setAddress:bgt_cnt_addr          atIndex:15];
        [arg_table setAddress:beq_cnt_addr          atIndex:16];
        [arg_table setAddress:a.state_pool_gpu_addr atIndex:17];
        if (use_bq32) {
            [arg_table setAddress:vis_safe_addr        atIndex:18];
        } else {
            [arg_table setAddress:a.param_buf_gpu_addr atIndex:18];
            [arg_table setAddress:vis_safe_addr        atIndex:19];
        }
        id<MTLComputePipelineState> sh_p2_pso = use_bq32
            ? pso_sh_p2_bq32_[db_i][pg_i]
            : ((a.vis_per_req_addr != 0ULL) ? pso_p2_stream_vis_[db_i][pg_i] : pso_p2_stream_[db_i][pg_i][0]);
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:sh_p2_pso];
        [enc dispatchThreadgroups:MTLSizeMake(S_K, n_qblks, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ++n_disp;

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass 3: Exact Split Radix Merge + Chronological Sort (aligned scores when requested!)
        [arg_table setAddress:gt_ring_k_addr             atIndex:0];
        [arg_table setAddress:gt_ring_i_addr             atIndex:1];
        [arg_table setAddress:eq_ring_i_addr             atIndex:2];
        [arg_table setAddress:gt_cnt_addr                atIndex:3];
        [arg_table setAddress:eq_cnt_addr                atIndex:4];
        [arg_table setAddress:a.param_buf_gpu_addr + 144 atIndex:5];
        [arg_table setAddress:a.out_idx_addr             atIndex:6];
        if (a.out_scores_addr != 0ULL) {
            [arg_table setAddress:a.out_scores_addr atIndex:7];
            [arg_table setAddress:tau_addr          atIndex:8];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_p3_merge_scores_];
        } else {
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_p3_merge_];
        }
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(a.B), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;
        if (do_blocks) {
            [arg_table setAddress:bgt_ring_k_addr            atIndex:0];
            [arg_table setAddress:bgt_ring_i_addr            atIndex:1];
            [arg_table setAddress:beq_ring_i_addr            atIndex:2];
            [arg_table setAddress:bgt_cnt_addr               atIndex:3];
            [arg_table setAddress:beq_cnt_addr               atIndex:4];
            [arg_table setAddress:a.param_buf_gpu_addr + 176 atIndex:5];
            [arg_table setAddress:a.out_blocks_addr          atIndex:6];
            if (a.out_bmax_addr != 0ULL) {
                [arg_table setAddress:a.out_bmax_addr atIndex:7];
                [arg_table setAddress:tau_blk_addr    atIndex:8];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_p3_merge_scores_];
            } else {
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_p3_merge_];
            }
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(a.B), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }
        if (dispatches_out) *dispatches_out = n_disp;
        return;
    }

    // Standard Indep-KV / B=1..256 Decode Path (NP-2: chunk strictly <= scores_u16_cap_bytes via q_base_off!)
    if (a.B <= 0 || a.P_stride <= 0) {
        if (dispatches_out) *dispatches_out = 0u;
        return;
    }
    const uint64_t cap_bytes = (a.scores_u16_cap_bytes > 0ULL) ? a.scores_u16_cap_bytes : kP5VerifyScoresMaxBytes;
    const uint64_t row_bytes = uint64_t(a.P_stride) * sizeof(uint16_t);
    if (row_bytes > cap_bytes) {
        throw std::invalid_argument(
            "Metal41P5IndexerDispatcher::encode_decode: single row_bytes (" +
            std::to_string(row_bytes) + ") exceeds scores_u16_cap_bytes (" +
            std::to_string(cap_bytes) + ")");
    }
    const int32_t  b_chunk_max = std::max<int32_t>(
        1, static_cast<int32_t>(std::min<uint64_t>(uint64_t(a.B), cap_bytes / std::max<uint64_t>(1ULL, row_bytes))));

    // Standard Indep-KV / B=1..15 Decode Path
    const uint32_t p_u32 = (a.P_stride > 0) ? static_cast<uint32_t>(a.P_stride) : 1u;
    const uint32_t q_mx4_sc_off_u32 =
        (a.q_sc_gpu_addr > a.q_gpu_addr && ((a.q_sc_gpu_addr - a.q_gpu_addr) & 3ULL) == 0ULL)
            ? static_cast<uint32_t>((a.q_sc_gpu_addr - a.q_gpu_addr) >> 2)
            : 0u;
    const bool emit_sc = (a.out_scores_addr != 0ULL) && (pso_dec_m2_sc_ != nil) && (pso_sort_chron_sc_ != nil);
    const bool emit_bmax = do_blocks && (a.out_bmax_addr != 0ULL) && (pso_dec_m2_sc_ != nil) && (pso_sort_chron_sc_ != nil);

    const uint64_t safe_keys   = (a.keys_gpu_addr       != 0ULL) ? a.keys_gpu_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_slots  = (a.slots_opt_addr      != 0ULL) ? a.slots_opt_addr      : a.param_buf_gpu_addr;
    const uint64_t safe_bmax   = (a.bmax_u16_addr       != 0ULL) ? a.bmax_u16_addr       : a.scores_u16_addr;
    const uint64_t safe_sbhist = (a.split_bhist_addr    != 0ULL) ? a.split_bhist_addr    : a.split_hist_addr;
    const uint64_t safe_sp     = (a.state_pool_gpu_addr != 0ULL) ? a.state_pool_gpu_addr : a.param_buf_gpu_addr;

    uint32_t chunk_idx = 0u;
    for (int32_t b_off = 0; b_off < a.B; b_off += b_chunk_max, ++chunk_idx) {
        if (chunk_idx > 0u) {
            [enc barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        }
        const int32_t  cur_B   = std::min<int32_t>(b_chunk_max, a.B - b_off);
        const bool     use_k32 = (cur_B < 16);
        const uint32_t S_K     = std::min(select_decode_sk(static_cast<uint32_t>(cur_B)),
                                          std::max(1u, (p_u32 + 31u) / 32u));
        const uint32_t m_tgs   = std::min(select_decode_merge_tgs(static_cast<uint32_t>(cur_B)),
                                          std::max(1u, (p_u32 + 255u) / 256u));
        const int      k32_i   = use_k32 ? 1 : 0;

        const uint64_t p_off = uint64_t(chunk_idx) * 256ULL;
        const uint64_t p_gpu = a.param_buf_gpu_addr + p_off;
        auto* p_base   = static_cast<uint8_t*>(a.param_buf_cpu_ptr) + p_off;
        auto* prm_dec  = reinterpret_cast<P5DecodeParams*>(p_base + 0);
        auto* prm_mk   = reinterpret_cast<P5DecMergeParams*>(p_base + 64);
        auto* prm_mb   = reinterpret_cast<P5DecMergeParams*>(p_base + 128);

        *prm_dec = P5DecodeParams{
            .B                = cur_B,
            .P_stride         = a.P_stride,
            .ratio            = a.ratio,
            .S_K              = static_cast<int32_t>(S_K),
            .K_val            = static_cast<int32_t>(kIdxTopK),
            .K_blk            = do_blocks ? static_cast<int32_t>(kCandTopKBlocks) : 0,
            .force_latest     = do_blocks ? 1 : 0,
            .m_tgs            = static_cast<int32_t>(m_tgs),
            .kv_src_idx       = a.kv_src_idx,
            .shared_kv        = a.shared_kv ? 1u : 0u,
            ._pad0            = (a.slots_opt_addr != 0ULL) ? 1u : 0u,
            .q_base_off       = static_cast<uint32_t>(b_off),
            .q_mx4_sc_off_u32 = q_mx4_sc_off_u32,
        };
        *prm_mk = P5DecMergeParams{
            .B          = static_cast<uint32_t>(cur_B),
            .stride     = static_cast<uint32_t>(a.P_stride),
            .S_K        = S_K,
            .K_val      = kIdxTopK,
            .is_block   = 0u,
            .q_base_off = static_cast<uint32_t>(b_off),
            ._pad1      = 0u,
            ._pad2      = 0u,
        };
        *prm_mb = P5DecMergeParams{
            .B          = static_cast<uint32_t>(cur_B),
            .stride     = static_cast<uint32_t>((a.P_stride + 7) >> 3),
            .S_K        = S_K,
            .K_val      = kCandTopKBlocks,
            .is_block   = 1u,
            .q_base_off = static_cast<uint32_t>(b_off),
            ._pad1      = 0u,
            ._pad2      = 0u,
        };

        // Pass 1: Coalesced 17-uint NAX Score + Fused Split Hi-8 Histogram
        [arg_table setAddress:a.q_gpu_addr       atIndex:0];
        [arg_table setAddress:safe_keys          atIndex:1];
        [arg_table setAddress:a.w_gpu_addr       atIndex:2];
        [arg_table setAddress:a.vis_per_req_addr atIndex:3];
        [arg_table setAddress:safe_slots         atIndex:4];
        [arg_table setAddress:p_gpu              atIndex:5];
        [arg_table setAddress:a.scores_u16_addr  atIndex:6];
        [arg_table setAddress:safe_bmax          atIndex:7];
        [arg_table setAddress:a.split_hist_addr  atIndex:8];
        [arg_table setAddress:safe_sbhist        atIndex:9];
        [arg_table setAddress:safe_sp            atIndex:10];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_dec_nax_[k32_i][db_i][pg_i]];
        [enc dispatchThreadgroups:MTLSizeMake(S_K, static_cast<NSUInteger>(cur_B), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ++n_disp;

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass 2: Multi-TG Deterministic Tie-Prefix Radix Merge (M1)
        [arg_table setAddress:a.scores_u16_addr  atIndex:0];
        [arg_table setAddress:a.split_hist_addr  atIndex:1];
        [arg_table setAddress:a.vis_per_req_addr atIndex:2];
        [arg_table setAddress:p_gpu + 64u        atIndex:3];
        [arg_table setAddress:a.lo_hists_addr    atIndex:4];
        [arg_table setAddress:a.meta_addr        atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_dec_m1_];
        [enc dispatchThreadgroups:MTLSizeMake(m_tgs, static_cast<NSUInteger>(cur_B), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;

        if (do_blocks) {
            [arg_table setAddress:safe_bmax          atIndex:0];
            [arg_table setAddress:safe_sbhist        atIndex:1];
            [arg_table setAddress:a.vis_per_req_addr atIndex:2];
            [arg_table setAddress:p_gpu + 128u       atIndex:3];
            [arg_table setAddress:a.lo_bhists_addr   atIndex:4];
            [arg_table setAddress:a.bmeta_addr       atIndex:5];
            [enc setArgumentTable:arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(m_tgs, static_cast<NSUInteger>(cur_B), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass 3: Multi-TG Deterministic Tie-Prefix Emit (M2)
        [arg_table setAddress:a.scores_u16_addr  atIndex:0];
        [arg_table setAddress:a.lo_hists_addr    atIndex:1];
        [arg_table setAddress:a.meta_addr        atIndex:2];
        [arg_table setAddress:a.vis_per_req_addr atIndex:3];
        [arg_table setAddress:p_gpu + 64u        atIndex:4];
        [arg_table setAddress:a.out_idx_addr     atIndex:5];
        if (emit_sc) {
            [arg_table setAddress:a.out_scores_addr atIndex:6];
        }
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:(emit_sc ? pso_dec_m2_sc_ : pso_dec_m2_)];
        [enc dispatchThreadgroups:MTLSizeMake(m_tgs, static_cast<NSUInteger>(cur_B), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;

        if (do_blocks) {
            [arg_table setAddress:safe_bmax          atIndex:0];
            [arg_table setAddress:a.lo_bhists_addr   atIndex:1];
            [arg_table setAddress:a.bmeta_addr       atIndex:2];
            [arg_table setAddress:a.vis_per_req_addr atIndex:3];
            [arg_table setAddress:p_gpu + 128u       atIndex:4];
            [arg_table setAddress:a.out_blocks_addr  atIndex:5];
            if (emit_bmax) {
                [arg_table setAddress:a.out_bmax_addr atIndex:6];
            }
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:(emit_bmax ? pso_dec_m2_sc_ : pso_dec_m2_)];
            [enc dispatchThreadgroups:MTLSizeMake(m_tgs, static_cast<NSUInteger>(cur_B), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass 4: In-TG Chronological Ascending Sort + Leading -1 Pad
        [arg_table setAddress:a.out_idx_addr atIndex:0];
        if (emit_sc) {
            [arg_table setAddress:a.out_scores_addr atIndex:1];
            [arg_table setAddress:a.meta_addr       atIndex:2];
            [arg_table setAddress:p_gpu + 64u       atIndex:3];
        } else {
            [arg_table setAddress:a.meta_addr    atIndex:1];
            [arg_table setAddress:p_gpu + 64u    atIndex:2];
        }
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:(emit_sc ? pso_sort_chron_sc_ : pso_sort_chron_)];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cur_B), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;

        if (do_blocks) {
            [arg_table setAddress:a.out_blocks_addr atIndex:0];
            if (emit_bmax) {
                [arg_table setAddress:a.out_bmax_addr atIndex:1];
                [arg_table setAddress:a.bmeta_addr    atIndex:2];
                [arg_table setAddress:p_gpu + 128u    atIndex:3];
            } else {
                [arg_table setAddress:a.bmeta_addr      atIndex:1];
                [arg_table setAddress:p_gpu + 128u      atIndex:2];
            }
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:(emit_bmax ? pso_sort_chron_sc_ : pso_sort_chron_)];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cur_B), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }
    }
    if (dispatches_out) *dispatches_out = n_disp;
}

bool Metal41P5IndexerDispatcher::encode_verify_indexer_bq16(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5VerifyIndexerArgs& a,
    std::string* err_out,
    uint32_t* dispatches_out
) const {
    if (dispatches_out) *dispatches_out = 0u;
    if (!initialized_ || !enc || !arg_table || !a.param_buf_cpu_ptr || a.param_buf_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_indexer_bq16: uninitialized or null encoder/arg_table/param_buf";
        return false;
    }
    if (a.B == 0u || a.B > kMaxBatch || a.total_q == 0u || a.P_stride == 0u) {
        if (err_out) *err_out = "encode_verify_indexer_bq16: invalid B, total_q, or P_stride";
        return false;
    }
    if ((a.P_stride & 31u) != 0u) {
        if (err_out) *err_out = "encode_verify_indexer_bq16: P_stride must be a multiple of 32";
        return false;
    }
    // NP-2: Encode Verify Source Layer (L2/L8/L14/L20):
    //   - B >= 8 (kP5VerifyStreamMinB) with stream_ring_addr != 0 -> Prof-K Streaming Verify
    //     with 2x<=256 L20 wave-chunking + zero-CPU-sync GPU-indirect ovf_flag fallback!
    //   - B < 8 (or stream_ring_addr == 0) -> prod_p5 BQ16 with q_base_off chunking & score-emit!
    if (a.use_streaming_profk && a.B >= kP5VerifyStreamMinB && a.stream_ring_addr != 0ULL) {
        return encode_verify_source_streaming(enc, arg_table, a, err_out, dispatches_out);
    }
    uint32_t n_disp = 0u;

    const bool do_blocks = is_candidate_source_layer(a.layer_idx);
    uint32_t flags = 0u;
    if (a.seq_offsets_addr != 0ULL && a.seq_lens_addr != 0ULL) flags |= 1u;
    if (a.active_slots_addr != 0ULL) flags |= 2u;
    if ((flags & 1u) == 0u && a.R_uniform == 0u) {
        if (err_out) *err_out = "encode_verify_indexer_bq16: R_uniform must be > 0 when seq_offsets/seq_lens not bound";
        return false;
    }
    // R10 strict required pointer validation (NEVER silently alias required buffers or bind 0ULL!)
    if (a.q_gpu_addr == 0ULL || a.w_gpu_addr == 0ULL || a.vis_per_q_addr == 0ULL ||
        a.scores_u16_addr == 0ULL || a.split_hist_addr == 0ULL || a.lo_hists_addr == 0ULL ||
        a.meta_addr == 0ULL || a.out_idx_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_indexer_bq16: null required GPU buffer address (R10)";
        return false;
    }
    if (a.paged && a.state_pool_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_indexer_bq16: paged=true requires non-null state_pool_gpu_addr";
        return false;
    }
    if (!a.paged && a.keys_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_indexer_bq16: paged=false requires non-null keys_gpu_addr";
        return false;
    }
    if (do_blocks && (a.bmax_u16_addr == 0ULL || a.split_bhist_addr == 0ULL ||
                      a.lo_bhists_addr == 0ULL || a.bmeta_addr == 0ULL || a.out_blocks_addr == 0ULL)) {
        if (err_out) *err_out = "encode_verify_indexer_bq16: L20 do_blocks requires dedicated non-null bmax/split_bhist/lo_bhists/bmeta/out_blocks";
        return false;
    }

    const uint64_t cap_bytes = (a.scores_u16_cap_bytes > 0ULL) ? a.scores_u16_cap_bytes : kP5VerifyScoresMaxBytes;
    const uint64_t row_bytes = static_cast<uint64_t>(a.P_stride) * sizeof(uint16_t);
    if (row_bytes > cap_bytes) {
        if (err_out) *err_out = "encode_verify_indexer_bq16: single row_bytes exceeds scores_u16_cap_bytes";
        return false;
    }
    const uint32_t max_q_cap = std::min<uint32_t>(
        1024u,
        std::max<uint32_t>(1u, static_cast<uint32_t>(cap_bytes / std::max<uint64_t>(1ULL, row_bytes))));
    const bool has_ragged = ((flags & 1u) != 0u);
    if (a.total_q > max_q_cap && has_ragged && (!a.seq_offsets_cpu || !a.seq_lens_cpu)) {
        if (err_out) *err_out = "encode_verify_indexer_bq16: total_q exceeds scores_u16/split_hist ceiling without CPU seq_offsets/seq_lens for chunking";
        return false;
    }
    if (has_ragged && a.seq_offsets_cpu && a.seq_lens_cpu) {
        uint32_t prev_end = 0u;
        for (uint32_t b = 0u; b < a.B; ++b) {
            const uint32_t q0  = a.seq_offsets_cpu[b];
            const uint32_t len = a.seq_lens_cpu[b];
            if ((b == 0u && q0 != 0u) || (b > 0u && q0 != prev_end)) {
                if (err_out) *err_out = "encode_verify_indexer_bq16: seq_offsets_cpu must be strictly contiguous starting at 0";
                return false;
            }
            if (len > a.total_q || q0 > a.total_q - len) {
                if (err_out) *err_out = "encode_verify_indexer_bq16: ragged sequence range exceeds total_q";
                return false;
            }
            prev_end = q0 + len;
        }
    }

    const int db_i = do_blocks ? 1 : 0;
    const int pg_i = a.paged ? 1 : 0;
    const bool emit_topk_sc = (a.topk_sc_u16_addr != 0ULL);
    const bool emit_blk_sc  = do_blocks && (a.blocks_sc_u16_addr != 0ULL);

    struct Bq16Chunk { uint32_t b0, b_cnt, q0, q_cnt, r_max; };
    std::vector<Bq16Chunk> chunks;
    if (a.total_q <= max_q_cap) {
        const uint32_t r_m = (a.R_max > 0u) ? a.R_max : std::max<uint32_t>(1u, a.R_uniform);
        chunks.push_back(Bq16Chunk{0u, a.B, 0u, a.total_q, r_m});
    } else if (!has_ragged) {
        const uint32_t r_u = a.R_uniform;
        const uint32_t b_step = std::max<uint32_t>(1u, max_q_cap / std::max<uint32_t>(1u, r_u));
        for (uint32_t b0 = 0u; b0 < a.B; b0 += b_step) {
            const uint32_t bc = std::min<uint32_t>(b_step, a.B - b0);
            if (bc * r_u > max_q_cap) {
                if (err_out) *err_out = "encode_verify_indexer_bq16: single uniform sequence R_uniform exceeds scores_u16 chunk ceiling";
                return false;
            }
            chunks.push_back(Bq16Chunk{b0, bc, b0 * r_u, bc * r_u, r_u});
        }
    } else {
        uint32_t b0 = 0u;
        while (b0 < a.B) {
            const uint32_t q0 = a.seq_offsets_cpu[b0];
            uint32_t b_end = b0, q_acc = 0u, r_m = 0u;
            while (b_end < a.B) {
                const uint32_t sl = a.seq_lens_cpu[b_end];
                if (b_end > b0 && q_acc + sl > max_q_cap) break;
                if (sl > max_q_cap) {
                    if (err_out) *err_out = "encode_verify_indexer_bq16: single ragged sequence exceeds scores_u16 chunk ceiling";
                    return false;
                }
                q_acc += sl;
                r_m = std::max<uint32_t>(r_m, sl);
                ++b_end;
            }
            chunks.push_back(Bq16Chunk{b0, b_end - b0, q0, q_acc, std::max<uint32_t>(1u, r_m)});
            b0 = b_end;
        }
    }
    if (chunks.size() > (std::numeric_limits<uint64_t>::max() / 256ULL)) {
        if (err_out) *err_out = "encode_verify_indexer_bq16: param_buf_bytes overflow for chunks";
        return false;
    }
    const uint64_t need_param_bytes = static_cast<uint64_t>(chunks.size()) * 256ULL;
    if (a.param_buf_bytes < need_param_bytes) {
        if (err_out) *err_out = "encode_verify_indexer_bq16: param_buf_bytes too small for chunks";
        return false;
    }

    const uint32_t q_mx4_sc_off_u32 =
        (a.q_sc_gpu_addr > a.q_gpu_addr && ((a.q_sc_gpu_addr - a.q_gpu_addr) & 3ULL) == 0ULL)
            ? static_cast<uint32_t>((a.q_sc_gpu_addr - a.q_gpu_addr) >> 2)
            : 0u;

    const uint64_t safe_keys    = (a.keys_gpu_addr       != 0ULL) ? a.keys_gpu_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_seq_off = (a.seq_offsets_addr    != 0ULL) ? a.seq_offsets_addr    : a.param_buf_gpu_addr;
    const uint64_t safe_seq_len = (a.seq_lens_addr       != 0ULL) ? a.seq_lens_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_slots   = (a.active_slots_addr   != 0ULL) ? a.active_slots_addr   : a.param_buf_gpu_addr;
    const uint64_t safe_bmax    = (a.bmax_u16_addr       != 0ULL) ? a.bmax_u16_addr       : a.scores_u16_addr;
    const uint64_t safe_sbhist  = (a.split_bhist_addr    != 0ULL) ? a.split_bhist_addr    : a.split_hist_addr;
    const uint64_t safe_sp      = (a.state_pool_gpu_addr != 0ULL) ? a.state_pool_gpu_addr : a.param_buf_gpu_addr;

    for (size_t ci = 0u; ci < chunks.size(); ++ci) {
        if (ci > 0u) {
            [enc barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        }
        const Bq16Chunk& ch = chunks[ci];
        if (ch.q_cnt == 0u || ch.b_cnt == 0u) continue;
        const uint32_t max_q_tiles = (ch.r_max + 15u) >> 4;
        const uint32_t sk_auto = p5_verify_select_sk(ch.q_cnt, ch.b_cnt, max_q_tiles);
        uint32_t S_K = (a.override_sk > 0u) ? a.override_sk : sk_auto;
        const uint32_t max_sk_1mb = std::max<uint32_t>(1u, 1024u / ch.q_cnt);
        if (S_K > max_sk_1mb) S_K = max_sk_1mb;
        if (static_cast<uint64_t>(ch.q_cnt) * static_cast<uint64_t>(S_K) * 256ULL * sizeof(uint32_t) > kP5VerifySplitHistMaxBytes) {
            if (err_out) *err_out = "encode_verify_indexer_bq16: chunk q_cnt * S_K exceeds 1.0 MiB idx_split_hist ceiling";
            return false;
        }
        const uint32_t m_tgs = select_decode_merge_tgs(ch.q_cnt);
        const uint64_t p_off = static_cast<uint64_t>(ci) * 256ULL;
        const uint64_t p_gpu = a.param_buf_gpu_addr + p_off;
        uint8_t* p_cpu = reinterpret_cast<uint8_t*>(a.param_buf_cpu_ptr) + p_off;

        *reinterpret_cast<P5VerifyIndexerParams*>(p_cpu) = P5VerifyIndexerParams{
            .B                   = ch.b_cnt,
            .total_q             = ch.q_cnt,
            .R_uniform           = a.R_uniform,
            .P_stride            = a.P_stride,
            .ratio               = a.ratio,
            .S_K                 = S_K,
            .K_val               = kIdxTopK,
            .K_blk               = do_blocks ? kCandTopKBlocks : 0u,
            .force_latest        = do_blocks ? 1u : 0u,
            .kv_src_idx          = a.kv_src_idx,
            .max_q_tiles_per_seq = max_q_tiles,
            .flags               = flags,
            .q_base_off          = ch.q0,
            ._pad0               = ch.b0,
            .q_mx4_sc_off_u32    = q_mx4_sc_off_u32,
            ._pad2               = 0u,
        };
        *reinterpret_cast<P5DecMergeParams*>(p_cpu + 64u) = P5DecMergeParams{
            .B          = ch.q_cnt,
            .stride     = a.P_stride,
            .S_K        = S_K,
            .K_val      = kIdxTopK,
            .is_block   = 0u,
            .q_base_off = ch.q0,
            ._pad1      = 0u,
            ._pad2      = 0u,
        };
        *reinterpret_cast<P5DecMergeParams*>(p_cpu + 128u) = P5DecMergeParams{
            .B          = ch.q_cnt,
            .stride     = (a.P_stride + 7u) >> 3,
            .S_K        = S_K,
            .K_val      = kCandTopKBlocks,
            .is_block   = 1u,
            .q_base_off = ch.q0,
            ._pad1      = 0u,
            ._pad2      = 0u,
        };

        // Pass 1: Shared-KV BQ=16 Verify Indexer + Fused Split Hi-8 Histogram
        [arg_table setAddress:a.q_gpu_addr      atIndex:0];
        [arg_table setAddress:safe_keys         atIndex:1];
        [arg_table setAddress:a.w_gpu_addr      atIndex:2];
        [arg_table setAddress:a.vis_per_q_addr  atIndex:3];
        [arg_table setAddress:safe_seq_off      atIndex:4];
        [arg_table setAddress:safe_seq_len      atIndex:5];
        [arg_table setAddress:safe_slots        atIndex:6];
        [arg_table setAddress:p_gpu             atIndex:7];
        [arg_table setAddress:a.scores_u16_addr atIndex:8];
        [arg_table setAddress:safe_bmax         atIndex:9];
        [arg_table setAddress:a.split_hist_addr atIndex:10];
        [arg_table setAddress:safe_sbhist       atIndex:11];
        [arg_table setAddress:safe_sp           atIndex:12];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_verify_bq16_[db_i][pg_i]];
        [enc dispatchThreadgroups:MTLSizeMake(S_K, max_q_tiles, ch.b_cnt)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ++n_disp;

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass 2: Deterministic Tie-Prefix Radix Merge (M1) — exact vllm#54521 tie-breaking!
        [arg_table setAddress:a.scores_u16_addr atIndex:0];
        [arg_table setAddress:a.split_hist_addr atIndex:1];
        [arg_table setAddress:a.vis_per_q_addr  atIndex:2];
        [arg_table setAddress:p_gpu + 64u       atIndex:3];
        [arg_table setAddress:a.lo_hists_addr   atIndex:4];
        [arg_table setAddress:a.meta_addr       atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_dec_m1_];
        [enc dispatchThreadgroups:MTLSizeMake(m_tgs, ch.q_cnt, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;

        if (do_blocks) {
            [arg_table setAddress:safe_bmax        atIndex:0];
            [arg_table setAddress:safe_sbhist      atIndex:1];
            [arg_table setAddress:a.vis_per_q_addr atIndex:2];
            [arg_table setAddress:p_gpu + 128u     atIndex:3];
            [arg_table setAddress:a.lo_bhists_addr atIndex:4];
            [arg_table setAddress:a.bmeta_addr     atIndex:5];
            [enc setArgumentTable:arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(m_tgs, ch.q_cnt, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass 3: Deterministic Tie-Prefix Emit (M2 / score-emitting M2_SC)
        [arg_table setAddress:a.scores_u16_addr atIndex:0];
        [arg_table setAddress:a.lo_hists_addr   atIndex:1];
        [arg_table setAddress:a.meta_addr       atIndex:2];
        [arg_table setAddress:a.vis_per_q_addr  atIndex:3];
        [arg_table setAddress:p_gpu + 64u       atIndex:4];
        [arg_table setAddress:a.out_idx_addr    atIndex:5];
        if (emit_topk_sc) {
            [arg_table setAddress:a.topk_sc_u16_addr atIndex:6];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_dec_m2_sc_];
        } else {
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_dec_m2_];
        }
        [enc dispatchThreadgroups:MTLSizeMake(m_tgs, ch.q_cnt, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;

        if (do_blocks) {
            [arg_table setAddress:safe_bmax         atIndex:0];
            [arg_table setAddress:a.lo_bhists_addr  atIndex:1];
            [arg_table setAddress:a.bmeta_addr      atIndex:2];
            [arg_table setAddress:a.vis_per_q_addr  atIndex:3];
            [arg_table setAddress:p_gpu + 128u      atIndex:4];
            [arg_table setAddress:a.out_blocks_addr atIndex:5];
            if (emit_blk_sc) {
                [arg_table setAddress:a.blocks_sc_u16_addr atIndex:6];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_dec_m2_sc_];
            } else {
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_dec_m2_];
            }
            [enc dispatchThreadgroups:MTLSizeMake(m_tgs, ch.q_cnt, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass 4: In-TG Chronological Ascending Sort + Leading -1 Pad (+ compact score arrays!)
        if (emit_topk_sc) {
            [arg_table setAddress:a.out_idx_addr     atIndex:0];
            [arg_table setAddress:a.topk_sc_u16_addr atIndex:1];
            [arg_table setAddress:a.meta_addr        atIndex:2];
            [arg_table setAddress:p_gpu + 64u        atIndex:3];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_sort_chron_sc_];
        } else {
            [arg_table setAddress:a.out_idx_addr atIndex:0];
            [arg_table setAddress:a.meta_addr    atIndex:1];
            [arg_table setAddress:p_gpu + 64u    atIndex:2];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_sort_chron_];
        }
        [enc dispatchThreadgroups:MTLSizeMake(ch.q_cnt, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;

        if (do_blocks) {
            if (emit_blk_sc) {
                [arg_table setAddress:a.out_blocks_addr    atIndex:0];
                [arg_table setAddress:a.blocks_sc_u16_addr atIndex:1];
                [arg_table setAddress:a.bmeta_addr         atIndex:2];
                [arg_table setAddress:p_gpu + 128u         atIndex:3];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_sort_chron_sc_];
            } else {
                [arg_table setAddress:a.out_blocks_addr atIndex:0];
                [arg_table setAddress:a.bmeta_addr      atIndex:1];
                [arg_table setAddress:p_gpu + 128u      atIndex:2];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_sort_chron_];
            }
            [enc dispatchThreadgroups:MTLSizeMake(ch.q_cnt, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }
    }
    if (dispatches_out) *dispatches_out = n_disp;
    return true;
}

bool Metal41P5IndexerDispatcher::encode_verify_source_streaming(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5VerifyIndexerArgs& a,
    std::string* err_out,
    uint32_t* dispatches_out
) const {
    return encode_verify_source_streaming_with_gt_cap(enc, arg_table, a, 0u, err_out, dispatches_out);
}

bool Metal41P5IndexerDispatcher::encode_verify_source_streaming_with_gt_cap(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5VerifyIndexerArgs& a,
    uint32_t force_gt_cap,
    std::string* err_out,
    uint32_t* dispatches_out
) const {
    if (dispatches_out) *dispatches_out = 0u;
    uint32_t n_disp = 0u;
    if (!initialized_ || !enc || !arg_table || !a.param_buf_cpu_ptr || a.param_buf_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_source_streaming: uninitialized or null encoder/arg_table/param_buf";
        return false;
    }
    if (a.B == 0u || a.B > kMaxBatch || a.total_q == 0u || a.P_stride == 0u || (a.P_stride & 31u) != 0u) {
        if (err_out) *err_out = "encode_verify_source_streaming: invalid B, total_q, or unaligned P_stride";
        return false;
    }
    const bool do_blocks  = is_candidate_source_layer(a.layer_idx);
    const bool has_ragged = (a.seq_offsets_addr != 0ULL && a.seq_lens_addr != 0ULL);
    if (!has_ragged && a.R_uniform == 0u) {
        if (err_out) *err_out = "encode_verify_source_streaming: R_uniform must be > 0 when seq_offsets/seq_lens not bound";
        return false;
    }
    if (a.q_gpu_addr == 0ULL || a.w_gpu_addr == 0ULL || a.vis_per_q_addr == 0ULL ||
        a.scores_u16_addr == 0ULL || a.split_hist_addr == 0ULL || a.lo_hists_addr == 0ULL ||
        a.meta_addr == 0ULL || a.out_idx_addr == 0ULL || a.topk_sc_u16_addr == 0ULL ||
        a.stream_ring_addr == 0ULL || a.stream_ring_bytes == 0ULL) {
        if (err_out) *err_out = "encode_verify_source_streaming: null required GPU buffer address (R10, incl. topk_sc_u16_addr)";
        return false;
    }
    if (a.paged && a.state_pool_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_source_streaming: paged=true requires non-null state_pool_gpu_addr";
        return false;
    }
    if (!a.paged && a.keys_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_source_streaming: paged=false requires non-null keys_gpu_addr";
        return false;
    }
    if (do_blocks && (a.bmax_u16_addr == 0ULL || a.split_bhist_addr == 0ULL ||
                      a.lo_bhists_addr == 0ULL || a.bmeta_addr == 0ULL ||
                      a.out_blocks_addr == 0ULL || a.blocks_sc_u16_addr == 0ULL)) {
        if (err_out) *err_out = "encode_verify_source_streaming: L20 do_blocks requires dedicated non-null bmax/split_bhist/lo_bhists/bmeta/out_blocks/blocks_sc_u16";
        return false;
    }

    uint32_t r_max_hint = a.R_max;
    if (r_max_hint == 0u) {
        if (has_ragged && a.seq_lens_cpu != nullptr) {
            for (uint32_t b = 0u; b < a.B; ++b) {
                r_max_hint = std::max(r_max_hint, a.seq_lens_cpu[b]);
            }
        } else if (!has_ragged) {
            r_max_hint = a.R_uniform;
        }
    }
    if (has_ragged && r_max_hint == 0u) {
        if (err_out) *err_out = "encode_verify_source_streaming: ragged requires R_max > 0 or seq_lens_cpu with max length > 0";
        return false;
    }
    if (r_max_hint == 0u) r_max_hint = 1u;
    if (r_max_hint > 16u && !a.paged) {
        if (err_out) *err_out = "encode_verify_source_streaming: !paged does not support R_max > 16";
        return false;
    }
    if (has_ragged && r_max_hint > 16u && (!a.seq_offsets_cpu || !a.seq_lens_cpu)) {
        if (err_out) *err_out = "encode_verify_source_streaming: ragged R_max > 16 requires seq_offsets_cpu/seq_lens_cpu";
        return false;
    }
    if (r_max_hint > 16u && a.active_slots_addr != 0ULL && !a.active_slots_cpu) {
        if (err_out) *err_out = "encode_verify_source_streaming: R_max > 16 with active_slots_addr requires active_slots_cpu";
        return false;
    }
    if (has_ragged && a.seq_offsets_cpu && a.seq_lens_cpu) {
        uint32_t prev_end = 0u;
        for (uint32_t b = 0u; b < a.B; ++b) {
            const uint32_t q0  = a.seq_offsets_cpu[b];
            const uint32_t len = a.seq_lens_cpu[b];
            if ((b == 0u && q0 != 0u) || (b > 0u && q0 != prev_end)) {
                if (err_out) *err_out = "encode_verify_source_streaming: seq_offsets_cpu must be strictly contiguous starting at 0";
                return false;
            }
            if (len > a.total_q || q0 > a.total_q - len) {
                if (err_out) *err_out = "encode_verify_source_streaming: ragged sequence range exceeds total_q";
                return false;
            }
            prev_end = q0 + len;
        }
    }

    struct VGroup { uint32_t q_off, q_len; uint16_t slot; };
    std::vector<VGroup> vgroups;
    const bool use_virtual = (r_max_hint > 16u);
    if (use_virtual) {
        for (uint32_t b = 0u; b < a.B; ++b) {
            const uint32_t q0  = has_ragged ? a.seq_offsets_cpu[b] : (b * a.R_uniform);
            const uint32_t len = has_ragged ? a.seq_lens_cpu[b]    : a.R_uniform;
            const uint16_t sl  = a.active_slots_cpu ? a.active_slots_cpu[b] : static_cast<uint16_t>(b);
            for (uint32_t off = 0u; off < len; off += 16u) {
                vgroups.push_back(VGroup{q0 + off, std::min<uint32_t>(16u, len - off), sl});
            }
        }
    }

    const uint32_t n_seqs_eff     = use_virtual ? static_cast<uint32_t>(vgroups.size()) : a.B;
    const bool     use_ragged_gpu = use_virtual || has_ragged;
    const uint64_t cap_bytes      = (a.scores_u16_cap_bytes > 0ULL) ? a.scores_u16_cap_bytes : kP5VerifyScoresMaxBytes;
    const uint64_t row_bytes      = static_cast<uint64_t>(a.P_stride) * sizeof(uint16_t);
    if (row_bytes > cap_bytes) {
        if (err_out) *err_out = "encode_verify_source_streaming: single row_bytes exceeds scores_u16_cap_bytes";
        return false;
    }
    const uint32_t max_q_fb       = std::max<uint32_t>(1u, static_cast<uint32_t>(cap_bytes / std::max<uint64_t>(1ULL, row_bytes)));
    const uint32_t wave_q_lim     = std::min<uint32_t>(
        std::min<uint32_t>(do_blocks ? kP5VerifyStreamL20WaveCapQ : 512u, max_q_fb),
        1024u);

    const uint32_t total_tiles = std::max<uint32_t>(1u, (a.P_stride + 63u) >> 6);
    const uint32_t n_strata    = (total_tiles <= 256u)
        ? total_tiles
        : std::min<uint32_t>(256u, std::max<uint32_t>(128u, total_tiles / 64u));

    auto ring_need_for = [&](uint32_t qc, uint32_t bc, uint32_t& sk_out, uint32_t& gt_cap_out, uint32_t& bgt_cap_out) -> uint64_t {
        uint32_t sk = p5_verify_stream_select_sk(bc, a.P_stride);
        if (a.override_sk > 0u && a.override_sk <= 16u) sk = a.override_sk;
        const uint32_t gt_cap  = (force_gt_cap > 0u) ? force_gt_cap : std::max<uint32_t>(1536u, (12288u + sk - 1u) / sk);
        const uint32_t bgt_cap = std::max<uint32_t>(1536u, (12288u + sk - 1u) / sk);
        sk_out = sk; gt_cap_out = gt_cap; bgt_cap_out = bgt_cap;
        const uint64_t samp_sc = align_up(uint64_t(qc) * uint64_t(n_strata) * 64ULL * 2ULL, 256ULL);
        const uint64_t gt_k    = align_up(uint64_t(qc) * uint64_t(sk) * uint64_t(gt_cap) * 2ULL, 256ULL);
        const uint64_t gt_i    = align_up(uint64_t(qc) * uint64_t(sk) * uint64_t(gt_cap) * 4ULL, 256ULL);
        const uint64_t eq_i    = align_up(uint64_t(qc) * uint64_t(sk) * 576ULL * 4ULL, 256ULL);
        const uint64_t cnt_k   = align_up(uint64_t(qc) * uint64_t(sk) * 4ULL, 256ULL);
        const uint64_t hist_k  = align_up(uint64_t(qc) * 256ULL * 4ULL, 256ULL);
        const uint64_t tau_k   = align_up(uint64_t(qc) * 2ULL, 256ULL);
        uint64_t need = gt_k + std::max(samp_sc, gt_i) + eq_i + 2ULL * cnt_k + hist_k + tau_k + 512ULL;
        if (do_blocks) {
            const uint64_t samp_bm = align_up(uint64_t(qc) * uint64_t(n_strata) * 8ULL * 2ULL, 256ULL);
            const uint64_t bgt_k   = align_up(uint64_t(qc) * uint64_t(sk) * uint64_t(bgt_cap) * 2ULL, 256ULL);
            const uint64_t bgt_i   = align_up(uint64_t(qc) * uint64_t(sk) * uint64_t(bgt_cap) * 4ULL, 256ULL);
            const uint64_t beq_i   = align_up(uint64_t(qc) * uint64_t(sk) * 2112ULL * 4ULL, 256ULL);
            need += bgt_k + std::max(samp_bm, bgt_i) + beq_i + 2ULL * cnt_k + hist_k + tau_k;
        }
        return need;
    };

    struct SWave { uint32_t s0, s_cnt, q0, q_cnt, sk, gt_cap, bgt_cap; };
    std::vector<SWave> waves;
    uint32_t s0 = 0u;
    while (s0 < n_seqs_eff) {
        const bool can_slice_cpu = use_virtual || !has_ragged || (a.seq_offsets_cpu && a.seq_lens_cpu);
        uint32_t s_end = s0, q_acc = 0u, q0 = 0u;
        uint32_t sk = 1u, gt_cap = 1536u, bgt_cap = 1536u;
        if (!can_slice_cpu) {
            const uint64_t need = ring_need_for(a.total_q, n_seqs_eff, sk, gt_cap, bgt_cap);
            if (a.total_q > wave_q_lim || need > a.stream_ring_bytes) {
                if (err_out) *err_out = "encode_verify_source_streaming: ragged wave exceeds ring/scores ceiling without CPU seq_offsets/seq_lens";
                return false;
            }
            waves.push_back(SWave{0u, n_seqs_eff, 0u, a.total_q, sk, gt_cap, bgt_cap});
            break;
        }
        q0 = use_virtual ? vgroups[s0].q_off : (has_ragged ? a.seq_offsets_cpu[s0] : (s0 * a.R_uniform));
        while (s_end < n_seqs_eff) {
            const uint32_t sl     = use_virtual ? vgroups[s_end].q_len : (has_ragged ? a.seq_lens_cpu[s_end] : a.R_uniform);
            const uint32_t cand_q = q_acc + sl;
            const uint32_t cand_b = (s_end - s0) + 1u;
            uint32_t c_sk = 1u, c_gt = 1536u, c_bgt = 1536u;
            const uint64_t c_need = ring_need_for(cand_q, cand_b, c_sk, c_gt, c_bgt);
            if (s_end > s0 && (cand_q > wave_q_lim || c_need > a.stream_ring_bytes)) break;
            if (s_end == s0 && (cand_q > wave_q_lim || c_need > a.stream_ring_bytes)) {
                if (err_out) *err_out = "encode_verify_source_streaming: wave_q_lim or stream_ring_bytes too small for even 1 verify sequence";
                return false;
            }
            q_acc = cand_q; sk = c_sk; gt_cap = c_gt; bgt_cap = c_bgt;
            ++s_end;
        }
        waves.push_back(SWave{s0, s_end - s0, q0, q_acc, sk, gt_cap, bgt_cap});
        s0 = s_end;
    }

    const int db_i = do_blocks ? 1 : 0;
    const int pg_i = a.paged ? 1 : 0;
    const uint64_t safe_keys   = (a.keys_gpu_addr       != 0ULL) ? a.keys_gpu_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_sp     = (a.state_pool_gpu_addr != 0ULL) ? a.state_pool_gpu_addr : a.param_buf_gpu_addr;
    const uint64_t safe_bmax   = (a.bmax_u16_addr       != 0ULL) ? a.bmax_u16_addr       : a.scores_u16_addr;
    const uint64_t safe_sbhist = (a.split_bhist_addr    != 0ULL) ? a.split_bhist_addr    : a.split_hist_addr;

    if (waves.size() > (std::numeric_limits<uint64_t>::max() / 512ULL)) {
        if (err_out) *err_out = "encode_verify_source_streaming: param_buf_bytes overflow for waves";
        return false;
    }
    uint64_t need_param_bytes = align_up(static_cast<uint64_t>(waves.size()) * 512ULL, 16ULL);
    if (use_virtual) {
        const uint64_t vg_n = static_cast<uint64_t>(vgroups.size());
        const uint64_t vg_off_sz = align_up(vg_n * 4ULL, 16ULL);
        const uint64_t vg_sl_sz  = align_up(vg_n * 2ULL, 16ULL);
        if (vg_n > (std::numeric_limits<uint64_t>::max() / 16ULL) ||
            need_param_bytes > std::numeric_limits<uint64_t>::max() - vg_off_sz ||
            need_param_bytes + vg_off_sz > std::numeric_limits<uint64_t>::max() - vg_off_sz ||
            need_param_bytes + 2ULL * vg_off_sz > std::numeric_limits<uint64_t>::max() - vg_sl_sz) {
            if (err_out) *err_out = "encode_verify_source_streaming: param_buf_bytes overflow for vgroups";
            return false;
        }
        need_param_bytes += 2ULL * vg_off_sz + vg_sl_sz;
    }
    if (a.param_buf_bytes < need_param_bytes) {
        if (err_out) *err_out = "encode_verify_source_streaming: param_buf_bytes too small for waves/vgroups";
        return false;
    }

    uint64_t v_off_gpu = (a.seq_offsets_addr  != 0ULL) ? a.seq_offsets_addr  : a.param_buf_gpu_addr;
    uint64_t v_len_gpu = (a.seq_lens_addr     != 0ULL) ? a.seq_lens_addr     : a.param_buf_gpu_addr;
    uint64_t v_sl_gpu  = (a.active_slots_addr != 0ULL) ? a.active_slots_addr : a.param_buf_gpu_addr;
    if (use_virtual) {
        uint64_t vd_off = align_up(static_cast<uint64_t>(waves.size()) * 512ULL, 16ULL);
        auto* v_off_cpu = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(a.param_buf_cpu_ptr) + vd_off);
        v_off_gpu = a.param_buf_gpu_addr + vd_off;
        vd_off += align_up(uint64_t(vgroups.size()) * 4ULL, 16ULL);
        auto* v_len_cpu = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(a.param_buf_cpu_ptr) + vd_off);
        v_len_gpu = a.param_buf_gpu_addr + vd_off;
        vd_off += align_up(uint64_t(vgroups.size()) * 4ULL, 16ULL);
        auto* v_sl_cpu = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(a.param_buf_cpu_ptr) + vd_off);
        v_sl_gpu = a.param_buf_gpu_addr + vd_off;
        for (size_t i = 0u; i < vgroups.size(); ++i) {
            v_off_cpu[i] = vgroups[i].q_off;
            v_len_cpu[i] = vgroups[i].q_len;
            v_sl_cpu[i]  = vgroups[i].slot;
        }
    }

    for (size_t wi = 0u; wi < waves.size(); ++wi) {
        if (wi > 0u) {
            [enc barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        }
        const SWave& w = waves[wi];
        if (w.q_cnt == 0u || w.s_cnt == 0u) continue;
        const uint32_t qc = w.q_cnt, bc = w.s_cnt, S_K = w.sk;
        const uint32_t gt_cap = w.gt_cap, bgt_cap = w.bgt_cap;
        const uint32_t n_p1_splits = std::max<uint32_t>(1u, std::min<uint32_t>(n_strata, std::max<uint32_t>(8u, 160u / std::max<uint32_t>(1u, bc))));
        const uint32_t fb_sk = std::max<uint32_t>(1u, std::min<uint32_t>(32u, 1024u / std::max<uint32_t>(1u, qc)));
        const uint32_t fb_mt = select_decode_merge_tgs(qc);
        const uint32_t flags = (use_ragged_gpu ? 1u : 0u) | ((use_virtual || a.active_slots_addr != 0ULL) ? 2u : 0u) | 4u;

        uint64_t rcur = a.stream_ring_addr;
        const uint64_t samp_sc_sz = align_up(uint64_t(qc) * uint64_t(n_strata) * 64ULL * 2ULL, 256ULL);
        const uint64_t gt_k_sz    = align_up(uint64_t(qc) * uint64_t(S_K) * uint64_t(gt_cap) * 2ULL, 256ULL);
        const uint64_t gt_i_sz    = align_up(uint64_t(qc) * uint64_t(S_K) * uint64_t(gt_cap) * 4ULL, 256ULL);
        const uint64_t eq_i_sz    = align_up(uint64_t(qc) * uint64_t(S_K) * 576ULL * 4ULL, 256ULL);
        const uint64_t cnt_sz     = align_up(uint64_t(qc) * uint64_t(S_K) * 4ULL, 256ULL);
        const uint64_t hist_sz    = align_up(uint64_t(qc) * 256ULL * 4ULL, 256ULL);
        const uint64_t tau_sz     = align_up(uint64_t(qc) * 2ULL, 256ULL);

        const uint64_t gt_ring_k_addr = rcur; rcur += gt_k_sz;
        const uint64_t gt_ring_i_addr = rcur; rcur += std::max(samp_sc_sz, gt_i_sz);
        const uint64_t eq_ring_i_addr = rcur; rcur += eq_i_sz;
        const uint64_t gt_cnt_addr    = rcur; rcur += cnt_sz;
        const uint64_t eq_cnt_addr    = rcur; rcur += cnt_sz;
        const uint64_t samp_hi_addr   = rcur; rcur += hist_sz;
        const uint64_t tau_addr       = rcur; rcur += tau_sz;
        const uint64_t p_off          = static_cast<uint64_t>(wi) * 512ULL;
        const uint64_t p_gpu          = a.param_buf_gpu_addr + p_off;
        // Keep ovf_flag (internal fallback) and ovf_indirect_args[7] (84 B) inside the disjoint
        // per-wave param_buf slot so fallback bmax_u16/split_bhist writes at stream_ring_addr+0
        // can NEVER overwrite indirect dispatch args before m1/m2/sort/bm1/bm2/bsort read them!
        const uint64_t ovf_ring_addr  = p_gpu + 336ULL; // 16 B-aligned, 4 B atomic uint
        const uint64_t ovf_ind_addr   = p_gpu + 384ULL; // 128 B-aligned, 7 * 12 B = 84 B <= 128 B
        const uint64_t ovf_addr       = (a.ovf_flag_out_addr != 0ULL) ? a.ovf_flag_out_addr : ovf_ring_addr;

        uint64_t bgt_ring_k_addr = gt_ring_k_addr, bgt_ring_i_addr = gt_ring_i_addr, beq_ring_i_addr = eq_ring_i_addr;
        uint64_t bgt_cnt_addr = gt_cnt_addr, beq_cnt_addr = eq_cnt_addr, samp_bhi_addr = samp_hi_addr, tau_blk_addr = tau_addr;
        if (do_blocks) {
            const uint64_t samp_bm_sz = align_up(uint64_t(qc) * uint64_t(n_strata) * 8ULL * 2ULL, 256ULL);
            const uint64_t bgt_k_sz   = align_up(uint64_t(qc) * uint64_t(S_K) * uint64_t(bgt_cap) * 2ULL, 256ULL);
            const uint64_t bgt_i_sz   = align_up(uint64_t(qc) * uint64_t(S_K) * uint64_t(bgt_cap) * 4ULL, 256ULL);
            const uint64_t beq_i_sz   = align_up(uint64_t(qc) * uint64_t(S_K) * 2112ULL * 4ULL, 256ULL);
            bgt_ring_k_addr = rcur; rcur += bgt_k_sz;
            bgt_ring_i_addr = rcur; rcur += std::max(samp_bm_sz, bgt_i_sz);
            beq_ring_i_addr = rcur; rcur += beq_i_sz;
            bgt_cnt_addr    = rcur; rcur += cnt_sz;
            beq_cnt_addr    = rcur; rcur += cnt_sz;
            samp_bhi_addr   = rcur; rcur += hist_sz;
            tau_blk_addr    = rcur; rcur += tau_sz;
        }

        auto* p_cpu = static_cast<uint8_t*>(a.param_buf_cpu_ptr) + p_off;
        *reinterpret_cast<P5StreamVerifyParams*>(p_cpu + 0) = P5StreamVerifyParams{
            .B             = bc,
            .total_q_chunk = qc,
            .R_uniform     = a.R_uniform,
            .q_base_off    = w.q0,
            .P_max         = a.P_stride,
            .n_strata      = n_strata,
            .n_p1_splits   = n_p1_splits,
            .S_K           = S_K,
            .gt_cap        = gt_cap,
            .eq_cap        = 576u,
            .K_val         = kIdxTopK,
            .K_blk         = kCandTopKBlocks,
            .bgt_cap       = bgt_cap,
            .beq_cap       = 2112u,
            .force_latest  = do_blocks ? 1u : 0u,
            .kv_src_idx    = a.kv_src_idx,
            .flags         = flags,
            .hash_seed     = 0xA5A55A5Au ^ (w.q0 * 2654435761u),
            .fb_sk         = fb_sk,
            .seq_base_off  = w.s0,
        };
        const bool do_reset_ovf = (a.ovf_flag_out_addr == 0ULL) || (wi == 0u);
        *reinterpret_cast<P5TauV3Params*>(p_cpu + 80) = P5TauV3Params{
            .S = qc, .N = n_strata * 64u, .P_max = a.P_stride, .q_base_off = w.q0,
            .flags = do_reset_ovf ? 2u : 0u, ._pad = {0u, 0u, 0u},
        };
        *reinterpret_cast<P5TauV3Params*>(p_cpu + 112) = P5TauV3Params{
            .S = qc, .N = n_strata * 8u, .P_max = a.P_stride, .q_base_off = w.q0,
            .flags = 1u, ._pad = {0u, 0u, 0u},
        };
        *reinterpret_cast<P5MergeV3Params*>(p_cpu + 144) = P5MergeV3Params{
            .S = qc, .S_K = S_K, .gt_cap = gt_cap, .eq_cap = 576u,
            .K_val = kIdxTopK, .sort_out = 1u, .q_base_off = w.q0, ._pad0 = 0u,
        };
        *reinterpret_cast<P5MergeV3Params*>(p_cpu + 176) = P5MergeV3Params{
            .S = qc, .S_K = S_K, .gt_cap = bgt_cap, .eq_cap = 2112u,
            .K_val = kCandTopKBlocks, .sort_out = 1u, .q_base_off = w.q0, ._pad0 = 0u,
        };
        *reinterpret_cast<P5OvfIndirectConfig*>(p_cpu + 208) = P5OvfIndirectConfig{
            .score_gx = fb_sk, .score_gy = bc, .score_gz = 1u,
            .m1_gx = fb_mt, .m1_gy = qc, .m2_gx = fb_mt, .m2_gy = qc, .sort_gx = qc,
            .do_blocks = do_blocks ? 1u : 0u, ._pad = {0u, 0u, 0u},
        };
        *reinterpret_cast<P5DecMergeParams*>(p_cpu + 256) = P5DecMergeParams{
            .B = qc, .stride = a.P_stride, .S_K = fb_sk, .K_val = kIdxTopK,
            .is_block = 0u, .q_base_off = w.q0, ._pad1 = 0u, ._pad2 = 0u,
        };
        *reinterpret_cast<P5DecMergeParams*>(p_cpu + 288) = P5DecMergeParams{
            .B = qc, .stride = (a.P_stride + 7u) >> 3, .S_K = fb_sk, .K_val = kCandTopKBlocks,
            .is_block = 1u, .q_base_off = w.q0, ._pad1 = 0u, ._pad2 = 0u,
        };
        *reinterpret_cast<P5TauV3Params*>(p_cpu + 352) = P5TauV3Params{
            .S = qc, .N = 0u, .P_max = a.P_stride, .q_base_off = w.q0,
            .flags = 4u, ._pad = {0u, 0u, 0u},
        };

        // 0. Zero fused sample hi-8 histograms via p5_verify_pass1_tau (flags=4u, eliminates stub kernel)
        [arg_table setAddress:gt_ring_i_addr   atIndex:0];
        [arg_table setAddress:samp_hi_addr     atIndex:1];
        [arg_table setAddress:a.vis_per_q_addr atIndex:2];
        [arg_table setAddress:p_gpu + 352u     atIndex:3];
        [arg_table setAddress:tau_addr         atIndex:4];
        [arg_table setAddress:ovf_addr         atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_vstream_p1_tau_];
        [enc dispatchThreadgroups:MTLSizeMake(qc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;
        if (do_blocks) {
            [arg_table setAddress:samp_bhi_addr atIndex:1];
            [enc setArgumentTable:arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(qc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        // 1A. Prof-K Sample Scorer (kFuseHist=true, drop-q_beg h_val)
        [arg_table setAddress:a.q_gpu_addr     atIndex:0];
        [arg_table setAddress:safe_keys        atIndex:1];
        [arg_table setAddress:a.w_gpu_addr     atIndex:2];
        [arg_table setAddress:a.vis_per_q_addr atIndex:3];
        [arg_table setAddress:v_off_gpu        atIndex:4];
        [arg_table setAddress:v_len_gpu        atIndex:5];
        [arg_table setAddress:v_sl_gpu         atIndex:6];
        [arg_table setAddress:p_gpu            atIndex:7];
        [arg_table setAddress:gt_ring_i_addr   atIndex:8];
        [arg_table setAddress:bgt_ring_i_addr  atIndex:9];
        [arg_table setAddress:samp_hi_addr     atIndex:10];
        [arg_table setAddress:samp_bhi_addr    atIndex:11];
        [arg_table setAddress:safe_sp          atIndex:12];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_vstream_p1_sample_[db_i][pg_i]];
        [enc dispatchThreadgroups:MTLSizeMake(n_p1_splits, bc, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ++n_disp;
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        // 1B. Exact Tau Extraction + sticky ovf_flag[0] reset
        [arg_table setAddress:gt_ring_i_addr   atIndex:0];
        [arg_table setAddress:samp_hi_addr     atIndex:1];
        [arg_table setAddress:a.vis_per_q_addr atIndex:2];
        [arg_table setAddress:p_gpu + 80u      atIndex:3];
        [arg_table setAddress:tau_addr         atIndex:4];
        [arg_table setAddress:ovf_addr         atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_vstream_p1_tau_];
        [enc dispatchThreadgroups:MTLSizeMake(qc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;
        if (do_blocks) {
            [arg_table setAddress:bgt_ring_i_addr  atIndex:0];
            [arg_table setAddress:samp_bhi_addr    atIndex:1];
            [arg_table setAddress:a.vis_per_q_addr atIndex:2];
            [arg_table setAddress:p_gpu + 112u     atIndex:3];
            [arg_table setAddress:tau_blk_addr     atIndex:4];
            [arg_table setAddress:ovf_addr         atIndex:5];
            [enc setArgumentTable:arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(qc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        // 2. Streaming Verify Pass 2 (bijective chunk hash + ascending eq/beq union + Pigeonhole Exactness)
        [arg_table setAddress:a.q_gpu_addr     atIndex:0];
        [arg_table setAddress:safe_keys        atIndex:1];
        [arg_table setAddress:a.w_gpu_addr     atIndex:2];
        [arg_table setAddress:a.vis_per_q_addr atIndex:3];
        [arg_table setAddress:v_off_gpu        atIndex:4];
        [arg_table setAddress:v_len_gpu        atIndex:5];
        [arg_table setAddress:v_sl_gpu         atIndex:6];
        [arg_table setAddress:tau_addr         atIndex:7];
        [arg_table setAddress:tau_blk_addr     atIndex:8];
        [arg_table setAddress:p_gpu            atIndex:9];
        [arg_table setAddress:gt_ring_k_addr   atIndex:10];
        [arg_table setAddress:gt_ring_i_addr   atIndex:11];
        [arg_table setAddress:eq_ring_i_addr   atIndex:12];
        [arg_table setAddress:gt_cnt_addr      atIndex:13];
        [arg_table setAddress:eq_cnt_addr      atIndex:14];
        [arg_table setAddress:ovf_addr         atIndex:15];
        [arg_table setAddress:bgt_ring_k_addr  atIndex:16];
        [arg_table setAddress:bgt_ring_i_addr  atIndex:17];
        [arg_table setAddress:beq_ring_i_addr  atIndex:18];
        [arg_table setAddress:bgt_cnt_addr     atIndex:19];
        [arg_table setAddress:beq_cnt_addr     atIndex:20];
        [arg_table setAddress:safe_sp          atIndex:21];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_vstream_p2_[db_i][pg_i]];
        [enc dispatchThreadgroups:MTLSizeMake(S_K, bc, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ++n_disp;
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        // 3. Pass 3 Exact Merge (emits out_idx + topk_sc_u16, and out_blocks + blocks_sc_u16 on L20!)
        [arg_table setAddress:gt_ring_k_addr     atIndex:0];
        [arg_table setAddress:gt_ring_i_addr     atIndex:1];
        [arg_table setAddress:eq_ring_i_addr     atIndex:2];
        [arg_table setAddress:gt_cnt_addr        atIndex:3];
        [arg_table setAddress:eq_cnt_addr        atIndex:4];
        [arg_table setAddress:tau_addr           atIndex:5];
        [arg_table setAddress:p_gpu + 144u       atIndex:6];
        [arg_table setAddress:a.out_idx_addr     atIndex:7];
        [arg_table setAddress:a.topk_sc_u16_addr atIndex:8];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_vstream_p3_keys_];
        [enc dispatchThreadgroups:MTLSizeMake(qc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;
        if (do_blocks) {
            [arg_table setAddress:bgt_ring_k_addr      atIndex:0];
            [arg_table setAddress:bgt_ring_i_addr      atIndex:1];
            [arg_table setAddress:beq_ring_i_addr      atIndex:2];
            [arg_table setAddress:bgt_cnt_addr         atIndex:3];
            [arg_table setAddress:beq_cnt_addr         atIndex:4];
            [arg_table setAddress:tau_blk_addr         atIndex:5];
            [arg_table setAddress:p_gpu + 176u         atIndex:6];
            [arg_table setAddress:a.out_blocks_addr    atIndex:7];
            [arg_table setAddress:a.blocks_sc_u16_addr atIndex:8];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_vstream_p3_blocks_];
            [enc dispatchThreadgroups:MTLSizeMake(qc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        // 4. Zero-CPU-Sync GPU-Indirect Overflow Fallback (preserves NP-1 2-deep!)
        [arg_table setAddress:ovf_addr     atIndex:0];
        [arg_table setAddress:p_gpu + 208u atIndex:1];
        [arg_table setAddress:ovf_ind_addr atIndex:2];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_ovf_indirect_];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        ++n_disp;
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        [arg_table setAddress:a.q_gpu_addr      atIndex:0];
        [arg_table setAddress:safe_keys         atIndex:1];
        [arg_table setAddress:a.w_gpu_addr      atIndex:2];
        [arg_table setAddress:a.vis_per_q_addr  atIndex:3];
        [arg_table setAddress:v_off_gpu         atIndex:4];
        [arg_table setAddress:v_len_gpu         atIndex:5];
        [arg_table setAddress:v_sl_gpu          atIndex:6];
        [arg_table setAddress:p_gpu             atIndex:7];
        [arg_table setAddress:a.scores_u16_addr atIndex:8];
        [arg_table setAddress:safe_bmax         atIndex:9];
        [arg_table setAddress:a.split_hist_addr atIndex:10];
        [arg_table setAddress:safe_sbhist       atIndex:11];
        [arg_table setAddress:safe_sp           atIndex:12];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_vstream_fb_score_[db_i][pg_i]];
        [enc dispatchThreadgroupsWithIndirectBuffer:ovf_ind_addr + 0ULL threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ++n_disp;
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        [arg_table setAddress:a.scores_u16_addr atIndex:0];
        [arg_table setAddress:a.split_hist_addr atIndex:1];
        [arg_table setAddress:a.vis_per_q_addr  atIndex:2];
        [arg_table setAddress:p_gpu + 256u      atIndex:3];
        [arg_table setAddress:a.lo_hists_addr   atIndex:4];
        [arg_table setAddress:a.meta_addr       atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_dec_m1_];
        [enc dispatchThreadgroupsWithIndirectBuffer:ovf_ind_addr + 12ULL threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;
        if (do_blocks) {
            [arg_table setAddress:safe_bmax        atIndex:0];
            [arg_table setAddress:safe_sbhist      atIndex:1];
            [arg_table setAddress:a.vis_per_q_addr atIndex:2];
            [arg_table setAddress:p_gpu + 288u     atIndex:3];
            [arg_table setAddress:a.lo_bhists_addr atIndex:4];
            [arg_table setAddress:a.bmeta_addr     atIndex:5];
            [enc setArgumentTable:arg_table];
            [enc dispatchThreadgroupsWithIndirectBuffer:ovf_ind_addr + 48ULL threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        [arg_table setAddress:a.scores_u16_addr  atIndex:0];
        [arg_table setAddress:a.lo_hists_addr    atIndex:1];
        [arg_table setAddress:a.meta_addr        atIndex:2];
        [arg_table setAddress:a.vis_per_q_addr   atIndex:3];
        [arg_table setAddress:p_gpu + 256u       atIndex:4];
        [arg_table setAddress:a.out_idx_addr     atIndex:5];
        [arg_table setAddress:a.topk_sc_u16_addr atIndex:6];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_dec_m2_sc_];
        [enc dispatchThreadgroupsWithIndirectBuffer:ovf_ind_addr + 24ULL threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;
        if (do_blocks) {
            [arg_table setAddress:safe_bmax            atIndex:0];
            [arg_table setAddress:a.lo_bhists_addr     atIndex:1];
            [arg_table setAddress:a.bmeta_addr         atIndex:2];
            [arg_table setAddress:a.vis_per_q_addr     atIndex:3];
            [arg_table setAddress:p_gpu + 288u         atIndex:4];
            [arg_table setAddress:a.out_blocks_addr    atIndex:5];
            [arg_table setAddress:a.blocks_sc_u16_addr atIndex:6];
            [enc setArgumentTable:arg_table];
            [enc dispatchThreadgroupsWithIndirectBuffer:ovf_ind_addr + 60ULL threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        [arg_table setAddress:a.out_idx_addr     atIndex:0];
        [arg_table setAddress:a.topk_sc_u16_addr atIndex:1];
        [arg_table setAddress:a.meta_addr        atIndex:2];
        [arg_table setAddress:p_gpu + 256u       atIndex:3];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_sort_chron_sc_];
        [enc dispatchThreadgroupsWithIndirectBuffer:ovf_ind_addr + 36ULL threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;
        if (do_blocks) {
            [arg_table setAddress:a.out_blocks_addr    atIndex:0];
            [arg_table setAddress:a.blocks_sc_u16_addr atIndex:1];
            [arg_table setAddress:a.bmeta_addr         atIndex:2];
            [arg_table setAddress:p_gpu + 288u         atIndex:3];
            [enc setArgumentTable:arg_table];
            [enc dispatchThreadgroupsWithIndirectBuffer:ovf_ind_addr + 72ULL threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++n_disp;
        }
    }
    if (dispatches_out) *dispatches_out = n_disp;
    return true;
}

bool Metal41P5IndexerDispatcher::encode_verify_postcand_nax(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5VerifyPostCandArgs& a,
    std::string* err_out,
    uint32_t* dispatches_out
) const {
    if (dispatches_out) *dispatches_out = 0u;
    if (!initialized_ || !enc || !arg_table || !a.param_buf_cpu_ptr || a.param_buf_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_postcand_nax: uninitialized or null encoder/arg_table/param_buf";
        return false;
    }
    if (a.B == 0u || a.B > kMaxBatch || a.total_q == 0u || a.n_blks == 0u) {
        if (err_out) *err_out = "encode_verify_postcand_nax: invalid B, total_q, or n_blks";
        return false;
    }
    uint32_t flags = 0u;
    if (a.seq_offsets_addr != 0ULL && a.seq_lens_addr != 0ULL) flags |= 1u;
    if (a.active_slots_addr != 0ULL) flags |= 2u;
    if (a.shared_blocks) flags |= 4u;
    if (a.shared_blocks && (flags & 1u) != 0u) {
        if (err_out) *err_out = "encode_verify_postcand_nax: shared_blocks=true does not support ragged seq_offsets/seq_lens";
        return false;
    }
    if ((flags & 1u) == 0u && a.R_uniform == 0u) {
        if (err_out) *err_out = "encode_verify_postcand_nax: R_uniform must be > 0 when seq_offsets/seq_lens not bound";
        return false;
    }
    // R10 strict required pointer validation
    if (a.q_gpu_addr == 0ULL || a.w_gpu_addr == 0ULL || a.block_idx_addr == 0ULL ||
        a.vis_per_q_addr == 0ULL || a.scores_u16_addr == 0ULL || a.out_idx_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_postcand_nax: null required GPU buffer address (R10)";
        return false;
    }
    if (a.paged && a.state_pool_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_postcand_nax: paged=true requires non-null state_pool_gpu_addr";
        return false;
    }
    if (!a.paged && a.keys_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_postcand_nax: paged=false requires non-null keys_gpu_addr";
        return false;
    }
    // NP-2: Route to qmask-clustered head-tiled union (matmul2d<16,32,32> + 16x16x32 4blk_skip fallback)
    // + order-invariant blk_id-keyed select_512 EVERYWHERE when union_scratch_addr != 0 && P_max <= 1M!
    if (a.use_qmask_clustered && a.union_scratch_addr != 0ULL && a.P_max <= 1048576u &&
        !(a.shared_blocks && a.R_uniform > 16u)) {
        return encode_verify_postcand_qmask_clustered(enc, arg_table, a, err_out, dispatches_out);
    }
    // Fail closed if unchunked fallback would exceed scores_u16 capacity or param_buf_bytes.
    const uint64_t cap_bytes = (a.scores_u16_cap_bytes > 0ULL) ? a.scores_u16_cap_bytes : kP5VerifyScoresMaxBytes;
    const uint64_t per_q_sc_bytes = uint64_t(a.n_blks) * 8ULL * sizeof(uint16_t);
    if (per_q_sc_bytes > 0ULL && uint64_t(a.total_q) > cap_bytes / per_q_sc_bytes) {
        if (err_out) *err_out = "encode_verify_postcand_nax: unchunked fallback raw_sc_bytes exceeds scores_u16_cap_bytes";
        return false;
    }
    if (a.param_buf_bytes < 256ULL) {
        if (err_out) *err_out = "encode_verify_postcand_nax: param_buf_bytes too small for unchunked fallback";
        return false;
    }
    uint32_t n_disp = 0u;

    const int pg_i = a.paged ? 1 : 0;
    const uint32_t R_max = (a.R_max > 0u) ? a.R_max : std::max<uint32_t>(1u, a.R_uniform);
    const uint32_t max_q_tiles = a.shared_blocks ? ((R_max + 15u) >> 4) : R_max;
    const bool emit_sc = (a.topk_sc_u16_addr != 0ULL);

    uint8_t* p_cpu = reinterpret_cast<uint8_t*>(a.param_buf_cpu_ptr);
    *reinterpret_cast<P5VerifyPostCandParams*>(p_cpu) = P5VerifyPostCandParams{
        .B                   = a.B,
        .total_q             = a.total_q,
        .R_uniform           = a.R_uniform,
        .n_blks              = a.n_blks,
        .kv_src_idx          = a.kv_src_idx,
        .max_q_tiles_per_seq = max_q_tiles,
        .flags               = flags,
        .P_max               = a.P_max,
        .q_mx4_sc_off_u32    = (a.q_sc_gpu_addr > a.q_gpu_addr && ((a.q_sc_gpu_addr - a.q_gpu_addr) & 3ULL) == 0ULL)
            ? static_cast<uint32_t>((a.q_sc_gpu_addr - a.q_gpu_addr) >> 2) : 0u,
        ._pad                = {0u, 0u, 0u},
    };
    *reinterpret_cast<P5Select512V3Params*>(p_cpu + 64u) = P5Select512V3Params{
        .S                = a.total_q,
        .n_blks           = a.n_blks,
        .K_val            = kIdxTopK,
        .q_base_off       = 0u,
        .flags            = (emit_sc ? 2u : 0u) | ((a.shared_blocks && (flags & 1u) == 0u) ? 4u : 0u),
        .R_uniform        = (a.shared_blocks && (flags & 1u) == 0u) ? a.R_uniform : 1u,
        .block_q_base_off = 0u,
        ._pad0            = 0u,
    };

    const uint64_t safe_keys    = (a.keys_gpu_addr       != 0ULL) ? a.keys_gpu_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_seq_off = (a.seq_offsets_addr    != 0ULL) ? a.seq_offsets_addr    : a.param_buf_gpu_addr;
    const uint64_t safe_seq_len = (a.seq_lens_addr       != 0ULL) ? a.seq_lens_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_slots   = (a.active_slots_addr   != 0ULL) ? a.active_slots_addr   : a.param_buf_gpu_addr;
    const uint64_t safe_sp      = (a.state_pool_gpu_addr != 0ULL) ? a.state_pool_gpu_addr : a.param_buf_gpu_addr;
    const uint64_t safe_sc      = emit_sc ? a.topk_sc_u16_addr : a.scores_u16_addr;

    [arg_table setAddress:a.q_gpu_addr         atIndex:0];
    [arg_table setAddress:safe_keys            atIndex:1];
    [arg_table setAddress:a.w_gpu_addr         atIndex:2];
    [arg_table setAddress:a.block_idx_addr     atIndex:3];
    [arg_table setAddress:a.vis_per_q_addr     atIndex:4];
    [arg_table setAddress:safe_seq_off         atIndex:5];
    [arg_table setAddress:safe_seq_len         atIndex:6];
    [arg_table setAddress:safe_slots           atIndex:7];
    [arg_table setAddress:a.param_buf_gpu_addr atIndex:8];
    [arg_table setAddress:a.scores_u16_addr    atIndex:9];
    [arg_table setAddress:safe_sp              atIndex:10];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_verify_postcand_[pg_i]];
    const uint32_t blk_tiles = (a.n_blks + 7u) >> 3;
    [enc dispatchThreadgroups:MTLSizeMake(blk_tiles, max_q_tiles, a.B)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    ++n_disp;

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // Pass 2: Order-invariant blk_id-keyed 512-thread select_512 + optional topk_sc_u16 emission!
    if (!a.shared_blocks || (flags & 1u) == 0u) {
        [arg_table setAddress:a.scores_u16_addr          atIndex:0];
        [arg_table setAddress:a.block_idx_addr           atIndex:1];
        [arg_table setAddress:a.param_buf_gpu_addr       atIndex:2];
        [arg_table setAddress:a.param_buf_gpu_addr + 64u atIndex:3];
        [arg_table setAddress:a.out_idx_addr             atIndex:4];
        [arg_table setAddress:safe_sc                    atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_select_512_blkid_det_];
        [enc dispatchThreadgroups:MTLSizeMake(a.total_q, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        ++n_disp;
    }
    if (dispatches_out) *dispatches_out = n_disp;
    return true;
}

bool Metal41P5IndexerDispatcher::encode_verify_postcand_qmask_clustered(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5VerifyPostCandArgs& a,
    std::string* err_out,
    uint32_t* dispatches_out
) const {
    if (dispatches_out) *dispatches_out = 0u;
    uint32_t n_disp = 0u;
    if (!initialized_ || !enc || !arg_table || !a.param_buf_cpu_ptr || a.param_buf_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: uninitialized or null encoder/arg_table/param_buf";
        return false;
    }
    if (a.B == 0u || a.B > kMaxBatch || a.total_q == 0u || a.n_blks == 0u || a.n_blks > kCandTopKBlocks) {
        if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: invalid B, total_q, or n_blks";
        return false;
    }
    if (a.P_max == 0u || a.P_max > 1048576u) {
        if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: P_max must be in [1, 1048576]";
        return false;
    }
    if (a.q_gpu_addr == 0ULL || a.w_gpu_addr == 0ULL || a.block_idx_addr == 0ULL ||
        a.vis_per_q_addr == 0ULL || a.scores_u16_addr == 0ULL || a.out_idx_addr == 0ULL ||
        a.union_scratch_addr == 0ULL || a.union_scratch_bytes == 0ULL) {
        if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: null required GPU buffer address (R10)";
        return false;
    }
    if (a.paged && a.state_pool_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: paged=true requires state_pool_gpu_addr";
        return false;
    }
    if (!a.paged && a.keys_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: paged=false requires keys_gpu_addr";
        return false;
    }
    const bool has_ragged = (a.seq_offsets_addr != 0ULL && a.seq_lens_addr != 0ULL);
    if (a.shared_blocks && (has_ragged || a.R_uniform > 16u)) {
        if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: shared_blocks requires uniform R <= 16";
        return false;
    }
    if (has_ragged && (!a.seq_offsets_cpu || !a.seq_lens_cpu)) {
        if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: ragged requires seq_offsets_cpu/seq_lens_cpu";
        return false;
    }
    if (!has_ragged && a.R_uniform == 0u) {
        if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: R_uniform must be > 0 when not ragged";
        return false;
    }
    if (has_ragged) {
        uint32_t prev_end = 0u;
        for (uint32_t b = 0u; b < a.B; ++b) {
            const uint32_t q0  = a.seq_offsets_cpu[b];
            const uint32_t len = a.seq_lens_cpu[b];
            if ((b == 0u && q0 != 0u) || (b > 0u && q0 != prev_end)) {
                if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: seq_offsets_cpu must be strictly contiguous starting at 0";
                return false;
            }
            if (len > a.total_q || q0 > a.total_q - len) {
                if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: ragged sequence range exceeds total_q";
                return false;
            }
            prev_end = q0 + len;
        }
    }

    struct QGrp { uint32_t b, q_start, q_cnt, slot; };
    std::vector<QGrp> groups;
    for (uint32_t b = 0u; b < a.B; ++b) {
        const uint32_t q0  = has_ragged ? a.seq_offsets_cpu[b] : (b * a.R_uniform);
        const uint32_t len = has_ragged ? a.seq_lens_cpu[b]    : a.R_uniform;
        const uint32_t sl  = a.paged ? (a.active_slots_cpu ? uint32_t(a.active_slots_cpu[b]) : b) : b;
        for (uint32_t off = 0u; off < len; off += 16u) {
            groups.push_back(QGrp{b, q0 + off, std::min<uint32_t>(16u, len - off), sl});
        }
    }
    if (groups.empty()) return true;

    const uint64_t cap_bytes = (a.scores_u16_cap_bytes > 0ULL) ? a.scores_u16_cap_bytes : kP5VerifyScoresMaxBytes;
    const uint64_t sc_row_b  = uint64_t(a.n_blks) * 8ULL * sizeof(uint16_t);
    if (sc_row_b > cap_bytes) {
        if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: single sc_row_b exceeds scores_u16_cap_bytes";
        return false;
    }
    const uint32_t max_q_sc  = std::max<uint32_t>(1u, static_cast<uint32_t>(cap_bytes / std::max<uint64_t>(1ULL, sc_row_b)));
    const uint32_t n_pairs   = (std::min<uint32_t>((a.P_max + 7u) >> 3, 131072u) + 1u) >> 1;

    auto scratch_need = [&](uint32_t n_grp, uint32_t cur_S, uint32_t max_u) -> uint64_t {
        const uint64_t s_qmp  = align_up(uint64_t(n_grp) * uint64_t(n_pairs) * 4ULL, 256ULL);
        const uint64_t s_ub   = align_up(uint64_t(n_grp) * uint64_t(max_u) * 4ULL, 256ULL);
        const uint64_t s_uq   = align_up(uint64_t(n_grp) * uint64_t(max_u) * 2ULL, 256ULL);
        const uint64_t s_meta = align_up(uint64_t(n_grp) * 16ULL, 256ULL) * 3ULL;
        const uint64_t s_ctr  = align_up(uint64_t(cur_S) * 4ULL, 256ULL);
        const uint64_t s_oblk = align_up(uint64_t(cur_S) * uint64_t(a.n_blks) * 4ULL, 256ULL);
        return s_qmp + 2ULL * s_ub + 2ULL * s_uq + s_meta + s_ctr + s_oblk + 256ULL;
    };

    struct QChunk { size_t g0, g_cnt; uint32_t q0, q_cnt, max_scnt, max_u; };
    std::vector<QChunk> chunks;
    size_t g0 = 0u;
    while (g0 < groups.size()) {
        size_t g_end = g0;
        uint32_t q_acc = 0u, max_scnt = 0u, max_u = 0u;
        const uint32_t q0 = groups[g0].q_start;
        while (g_end < groups.size()) {
            const uint32_t cand_g  = static_cast<uint32_t>((g_end - g0) + 1u);
            const uint32_t cand_q  = q_acc + groups[g_end].q_cnt;
            const uint32_t cand_ms = std::max(max_scnt, groups[g_end].q_cnt);
            const uint32_t cand_mu = std::min<uint32_t>(32768u, std::max<uint32_t>(8u, std::max<uint32_t>(a.n_blks, cand_ms * a.n_blks)));
            const uint64_t need    = scratch_need(cand_g, cand_q, cand_mu);
            if (g_end > g0 && (cand_g > kP5QmaskMaxGroupsPerChunk || cand_q > max_q_sc || need > a.union_scratch_bytes)) break;
            if (g_end == g0 && (cand_q > max_q_sc || need > a.union_scratch_bytes)) {
                if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: max_q_sc or union_scratch_bytes too small for 1 group";
                return false;
            }
            q_acc = cand_q; max_scnt = cand_ms; max_u = cand_mu;
            ++g_end;
        }
        chunks.push_back(QChunk{g0, g_end - g0, q0, q_acc, max_scnt, max_u});
        g0 = g_end;
    }
    if (chunks.size() > (std::numeric_limits<uint64_t>::max() / 1024ULL)) {
        if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: param_buf_bytes overflow for chunks";
        return false;
    }
    const uint64_t need_param_bytes = static_cast<uint64_t>(chunks.size()) * 1024ULL;
    if (a.param_buf_bytes < need_param_bytes) {
        if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: param_buf_bytes too small for chunks";
        return false;
    }

    const int pg_i = a.paged ? 1 : 0;
    const bool emit_sc = (a.topk_sc_u16_addr != 0ULL);
    const uint64_t safe_keys = (a.keys_gpu_addr       != 0ULL) ? a.keys_gpu_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_sp   = (a.state_pool_gpu_addr != 0ULL) ? a.state_pool_gpu_addr : a.param_buf_gpu_addr;
    const uint64_t safe_sc   = emit_sc ? a.topk_sc_u16_addr : a.scores_u16_addr;

    for (size_t ci = 0u; ci < chunks.size(); ++ci) {
        if (ci > 0u) {
            [enc barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        }
        const QChunk& ch = chunks[ci];
        const uint32_t n_grp = static_cast<uint32_t>(ch.g_cnt);
        const uint32_t cur_S = ch.q_cnt;
        const uint32_t max_u = ch.max_u;

        uint64_t ucur = a.union_scratch_addr;
        const uint64_t qmp_addr  = ucur; ucur += align_up(uint64_t(n_grp) * uint64_t(n_pairs) * 4ULL, 256ULL);
        const uint64_t ubt_addr  = ucur; ucur += align_up(uint64_t(n_grp) * uint64_t(max_u) * 4ULL, 256ULL);
        const uint64_t uqt_addr  = ucur; ucur += align_up(uint64_t(n_grp) * uint64_t(max_u) * 2ULL, 256ULL);
        const uint64_t ubid_addr = ucur; ucur += align_up(uint64_t(n_grp) * uint64_t(max_u) * 4ULL, 256ULL);
        const uint64_t uqm_addr  = ucur; ucur += align_up(uint64_t(n_grp) * uint64_t(max_u) * 2ULL, 256ULL);
        const uint64_t ucnt_addr = ucur; ucur += align_up(uint64_t(n_grp) * 16ULL, 256ULL);
        const uint64_t dmc_addr  = ucur; ucur += align_up(uint64_t(n_grp) * 16ULL, 256ULL);
        const uint64_t gm_addr   = ucur; ucur += align_up(uint64_t(n_grp) * 16ULL, 256ULL);
        const uint64_t ctr_addr  = ucur; ucur += align_up(uint64_t(cur_S) * 4ULL, 256ULL);
        const uint64_t oblk_addr = ucur;

        const uint64_t p_off = static_cast<uint64_t>(ci) * 1024ULL;
        const uint64_t p_gpu = a.param_buf_gpu_addr + p_off;
        auto* p_cpu = static_cast<uint8_t*>(a.param_buf_cpu_ptr) + p_off;

        *reinterpret_cast<P5UnionParams*>(p_cpu + 0) = P5UnionParams{
            .B          = n_grp,
            .R_uniform  = a.R_uniform,
            .S          = cur_S,
            .P          = a.P_max,
            .n_blks     = a.n_blks,
            .max_u_blks = max_u,
            .num_groups = n_grp,
            .group_size = ch.max_scnt,
            .u_thresh   = max_u,
            .kv_src_idx = a.kv_src_idx,
            .q_base_off = ch.q0,
            .flags      = 1u | (a.shared_blocks ? 2u : 0u),
        };
        *reinterpret_cast<P5Select512V3Params*>(p_cpu + 64) = P5Select512V3Params{
            .S                = cur_S,
            .n_blks           = a.n_blks,
            .K_val            = kIdxTopK,
            .q_base_off       = ch.q0,
            .flags            = 1u | (emit_sc ? 2u : 0u),
            .R_uniform        = 1u,
            .block_q_base_off = 0u,
            ._pad0            = 0u,
        };
        if (128ULL + uint64_t(n_grp) * sizeof(P5QmaskGroupDesc) > 1024ULL) {
            if (err_out) *err_out = "encode_verify_postcand_qmask_clustered: group descriptors exceed 1024 B chunk slot";
            return false;
        }
        auto* gd_cpu = reinterpret_cast<P5QmaskGroupDesc*>(p_cpu + 128);
        for (uint32_t gi = 0u; gi < n_grp; ++gi) {
            const QGrp& g = groups[ch.g0 + gi];
            gd_cpu[gi] = P5QmaskGroupDesc{
                .q_start_loc = g.q_start - ch.q0,
                .q_count     = g.q_cnt,
                .slot_id     = g.slot,
                .P_seq       = a.P_max,
            };
        }
        const uint64_t gd_gpu = p_gpu + 128ULL;
        const uint64_t blk_in_addr = a.shared_blocks
            ? (a.block_idx_addr + uint64_t(groups[ch.g0].b) * uint64_t(a.n_blks) * sizeof(int32_t))
            : a.block_idx_addr;

        // 1. Build qmask-clustered union (also zeros q_blk_ctr[s_base..s_base+s_cnt) inline, zero extra dispatch/barrier!)
        [arg_table setAddress:blk_in_addr atIndex:0];
        [arg_table setAddress:qmp_addr    atIndex:1];
        [arg_table setAddress:ubt_addr    atIndex:2];
        [arg_table setAddress:uqt_addr    atIndex:3];
        [arg_table setAddress:ubid_addr   atIndex:4];
        [arg_table setAddress:uqm_addr    atIndex:5];
        [arg_table setAddress:ucnt_addr   atIndex:6];
        [arg_table setAddress:gm_addr     atIndex:7];
        [arg_table setAddress:dmc_addr    atIndex:8];
        [arg_table setAddress:gd_gpu      atIndex:9];
        [arg_table setAddress:p_gpu       atIndex:10];
        [arg_table setAddress:ctr_addr    atIndex:11];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_qmask_build_];
        [enc dispatchThreadgroups:MTLSizeMake(n_grp, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++n_disp;
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        // 2. Score unions (mode=1: matmul2d<16,32,32>; mode=2: matmul2d<16,16,32> 4blk_skip when >400 masks!)
        const uint32_t u_tiles = (max_u + 3u) >> 2;
        [arg_table setAddress:a.q_gpu_addr      atIndex:0];
        [arg_table setAddress:safe_keys         atIndex:1];
        [arg_table setAddress:a.w_gpu_addr      atIndex:2];
        [arg_table setAddress:ubid_addr         atIndex:3];
        [arg_table setAddress:uqm_addr          atIndex:4];
        [arg_table setAddress:ucnt_addr         atIndex:5];
        [arg_table setAddress:gm_addr           atIndex:6];
        [arg_table setAddress:gd_gpu            atIndex:7];
        [arg_table setAddress:a.vis_per_q_addr  atIndex:8];
        [arg_table setAddress:safe_sp           atIndex:9];
        [arg_table setAddress:a.scores_u16_addr atIndex:10];
        [arg_table setAddress:oblk_addr         atIndex:11];
        [arg_table setAddress:ctr_addr          atIndex:12];
        [arg_table setAddress:p_gpu             atIndex:13];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_qmask_n32_[pg_i]];
        [enc dispatchThreadgroups:MTLSizeMake(u_tiles, n_grp, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ++n_disp;

        [enc setComputePipelineState:pso_qmask_4blk_n16_[pg_i]];
        [enc dispatchThreadgroups:MTLSizeMake(u_tiles, n_grp, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ++n_disp;
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        // 3. Order-invariant blk_id-keyed select_512 + optional topk_sc_u16 emission!
        [arg_table setAddress:a.scores_u16_addr atIndex:0];
        [arg_table setAddress:oblk_addr         atIndex:1];
        [arg_table setAddress:ctr_addr          atIndex:2];
        [arg_table setAddress:p_gpu + 64u       atIndex:3];
        [arg_table setAddress:a.out_idx_addr    atIndex:4];
        [arg_table setAddress:safe_sc           atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_select_512_blkid_det_];
        [enc dispatchThreadgroups:MTLSizeMake(cur_S, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        ++n_disp;
    }
    if (dispatches_out) *dispatches_out = n_disp;
    return true;
}

namespace {

std::mutex g_disp_mu;
std::string g_cached_shader_path;
Metal41P5IndexerDispatcher g_cached_disp;

bool get_cached_dispatcher(const char* shader_path,
                           __strong id<MTLDevice>& dev_out,
                           Metal41P5IndexerDispatcher*& disp_out,
                           std::string* err_out) {
    dev_out = MTLCreateSystemDefaultDevice();
    if (dev_out == nil) {
        if (err_out) *err_out = "MTLCreateSystemDefaultDevice returned nil";
        return false;
    }
    const std::string sp(shader_path ? shader_path : "");
    if (g_cached_disp.is_initialized() && g_cached_shader_path == sp) {
        disp_out = &g_cached_disp;
        return true;
    }
    Metal41P5IndexerDispatcher fresh;
    if (!fresh.initialize(dev_out, sp, err_out)) return false;
    g_cached_disp        = std::move(fresh);
    g_cached_shader_path = sp;
    disp_out             = &g_cached_disp;
    return true;
}

} // namespace

// ============================================================================
// Track B TB-2 Opt-In --opt-in-idx-turbo2 Dispatcher Methods
// ============================================================================
bool Metal41P5IndexerDispatcher::encode_turbo2_source(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t turbo_args_gpu_addr,
    void* /*turbo_args_cpu_ptr*/,
    uint64_t merge_param_gpu_addr,
    void* merge_param_cpu_ptr,
    uint64_t vis_per_req_addr,
    uint64_t scores_u16_addr,
    uint64_t bmax_u16_addr,
    uint64_t split_hist_addr,
    uint64_t split_bhist_addr,
    uint64_t lo_hists_addr,
    uint64_t meta_addr,
    uint64_t lo_bhists_addr,
    uint64_t bmeta_addr,
    uint64_t out_idx_addr,
    uint64_t out_blocks_addr,
    uint32_t B,
    uint32_t P,
    uint32_t P_stride,
    bool do_blocks,
    std::string* err_out
) const {
    if (!initialized_ || !enc || !arg_table || !pso_turbo2_score_ || !pso_turbo2_hist_ ||
        !pso_dec_m1_ || !pso_dec_m2_ || !pso_sort_chron_ ||
        turbo_args_gpu_addr == 0ULL || merge_param_gpu_addr == 0ULL || !merge_param_cpu_ptr ||
        vis_per_req_addr == 0ULL || scores_u16_addr == 0ULL || split_hist_addr == 0ULL ||
        lo_hists_addr == 0ULL || meta_addr == 0ULL || out_idx_addr == 0ULL || B == 0u || P == 0u) {
        if (err_out) *err_out = "encode_turbo2_source: uninitialized or null required buffer";
        return false;
    }
    if (do_blocks && (bmax_u16_addr == 0ULL || split_bhist_addr == 0ULL ||
                      lo_bhists_addr == 0ULL || bmeta_addr == 0ULL || out_blocks_addr == 0ULL)) {
        if (err_out) *err_out = "encode_turbo2_source: do_blocks requires dedicated block buffers";
        return false;
    }
    const uint32_t eff_stride = (P_stride > 0u) ? P_stride : P;
    const uint64_t score_bytes = uint64_t(B) * uint64_t(eff_stride) * 2ULL;
    if (score_bytes > (128ULL << 20)) {
        if (err_out) *err_out = "encode_turbo2_source: B * P_stride * 2 exceeds 128 MiB idx_scores_u16 ceiling";
        return false;
    }

    auto* prm_mk = reinterpret_cast<P5DecMergeParams*>(merge_param_cpu_ptr);
    auto* prm_mb = reinterpret_cast<P5DecMergeParams*>(static_cast<uint8_t*>(merge_param_cpu_ptr) + 64u);
    *prm_mk = P5DecMergeParams{
        .B        = B,
        .stride   = eff_stride,
        .S_K      = 1u,
        .K_val    = kIdxTopK,
        .is_block   = 0u,
        .q_base_off = 0u,
        ._pad1      = 0u,
        ._pad2    = 0u,
    };
    *prm_mb = P5DecMergeParams{
        .B        = B,
        .stride   = (eff_stride + 7u) >> 3,
        .S_K      = 1u,
        .K_val    = kCandTopKBlocks,
        .is_block   = 1u,
        .q_base_off = 0u,
        ._pad1      = 0u,
        ._pad2    = 0u,
    };

    const uint32_t n_ktgs = (P + 31u) >> 5;
    const uint32_t m_tgs = select_decode_merge_tgs(B);

    // Pass 1: Score SoA-128 2-bit keys in rotated domain across ALL 8 slabs (0 key inv-FWHT!)
    [arg_table setAddress:turbo_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_turbo2_score_];
    [enc dispatchThreadgroups:MTLSizeMake(n_ktgs, B, 1)
        threadsPerThreadgroup:MTLSizeMake(32u, 1, 1)];
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // Pass 2: Build hi-8 split_hist (S_K=1) & optional L20 bmax_u16 + split_bhist (force_latest=0xFF80)
    [arg_table setAddress:turbo_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_turbo2_hist_];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // Pass 3: Deterministic Multi-TG Tie-Prefix Radix Merge (M1)
    [arg_table setAddress:scores_u16_addr      atIndex:0];
    [arg_table setAddress:split_hist_addr      atIndex:1];
    [arg_table setAddress:vis_per_req_addr     atIndex:2];
    [arg_table setAddress:merge_param_gpu_addr atIndex:3];
    [arg_table setAddress:lo_hists_addr        atIndex:4];
    [arg_table setAddress:meta_addr            atIndex:5];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_dec_m1_];
    [enc dispatchThreadgroups:MTLSizeMake(m_tgs, B, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    if (do_blocks) {
        [arg_table setAddress:bmax_u16_addr              atIndex:0];
        [arg_table setAddress:split_bhist_addr           atIndex:1];
        [arg_table setAddress:vis_per_req_addr           atIndex:2];
        [arg_table setAddress:merge_param_gpu_addr + 64u atIndex:3];
        [arg_table setAddress:lo_bhists_addr             atIndex:4];
        [arg_table setAddress:bmeta_addr                 atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(m_tgs, B, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    }
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // Pass 4: Deterministic Multi-TG Tie-Prefix Emit (M2)
    [arg_table setAddress:scores_u16_addr      atIndex:0];
    [arg_table setAddress:lo_hists_addr        atIndex:1];
    [arg_table setAddress:meta_addr            atIndex:2];
    [arg_table setAddress:vis_per_req_addr     atIndex:3];
    [arg_table setAddress:merge_param_gpu_addr atIndex:4];
    [arg_table setAddress:out_idx_addr         atIndex:5];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_dec_m2_];
    [enc dispatchThreadgroups:MTLSizeMake(m_tgs, B, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    if (do_blocks) {
        [arg_table setAddress:bmax_u16_addr              atIndex:0];
        [arg_table setAddress:lo_bhists_addr             atIndex:1];
        [arg_table setAddress:bmeta_addr                 atIndex:2];
        [arg_table setAddress:vis_per_req_addr           atIndex:3];
        [arg_table setAddress:merge_param_gpu_addr + 64u atIndex:4];
        [arg_table setAddress:out_blocks_addr            atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(m_tgs, B, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    }
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // Pass 5: Chronological Ascending Sort + Leading -1 Pad
    [arg_table setAddress:out_idx_addr         atIndex:0];
    [arg_table setAddress:meta_addr            atIndex:1];
    [arg_table setAddress:merge_param_gpu_addr atIndex:2];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_sort_chron_];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    if (do_blocks) {
        [arg_table setAddress:out_blocks_addr            atIndex:0];
        [arg_table setAddress:bmeta_addr                 atIndex:1];
        [arg_table setAddress:merge_param_gpu_addr + 64u atIndex:2];
        [enc setArgumentTable:arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    }
    return true;
}

// UP6-P8: BW1 KV-Tile-Outer Verify Shared-Prefix & Disjoint Top-K Pair Merge
// ============================================================================
bool Metal41P5IndexerDispatcher::encode_bw1_shared_prefix(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5Bw1SharedArgs& a,
    std::string* err_out
) const {
    if (!initialized_ || !enc || !arg_table || !a.param_buf_cpu_ptr || a.param_buf_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_bw1_shared_prefix: uninitialized or null args";
        return false;
    }
    if (a.M == 0u || a.P_end <= a.P_beg || a.arena_base_addr == 0ULL ||
        a.q_gpu_addr == 0ULL || a.w_gpu_addr == 0ULL || a.state_pool_gpu_addr == 0ULL ||
        a.out_sh_idx_addr == 0ULL || a.out_sh_sc_addr == 0ULL) {
        if (err_out) *err_out = "encode_bw1_shared_prefix: invalid dimensions or null GPU addr";
        return false;
    }
    if (a.do_blocks && (a.out_sh_bidx_addr == 0ULL || a.out_sh_bsc_addr == 0ULL)) {
        if (err_out) *err_out = "encode_bw1_shared_prefix: do_blocks requires out_sh_bidx/bsc";
        return false;
    }

    const uint32_t M           = a.M;
    const uint32_t P_span      = a.P_end - a.P_beg;
    const uint32_t total_tiles = std::max<uint32_t>(1u, (P_span + 63u) / 64u);
    const uint32_t n_strata    = std::min<uint32_t>(128u, total_tiles);
    const uint32_t n_p1_splits = std::min<uint32_t>(n_strata, 128u);
    const uint32_t hist_shift  = (P_span <= 256u) ? 0u : (32u - static_cast<uint32_t>(__builtin_clz((P_span - 1u) >> 8)));
    const uint32_t samp_len    = n_strata * 64u;
    const uint32_t samp_blks   = n_strata * 8u;
    const uint32_t tot_blks    = (P_span + 7u) / 8u;
    const uint32_t db_i        = a.do_blocks ? 1u : 0u;
    const bool     has_vis     = (a.vis_per_q_addr != 0ULL);

    // Exact 128 B-aligned non-overlapping arena layout matching p5_bw1_ring_plus_merge_bytes()
    uint64_t cur = a.arena_base_addr;
    const uint64_t gt_ring_i  = cur; cur = p5_bw1_align128(cur + uint64_t(M) * kP5Bw1GtCap * 4ULL);
    const uint64_t gt_ring_k  = cur; cur = p5_bw1_align128(cur + uint64_t(M) * kP5Bw1GtCap * 2ULL);
    const uint64_t eq_ring_i  = cur; cur = p5_bw1_align128(cur + uint64_t(M) * kP5Bw1EqCap * 4ULL);
    const uint64_t cnt_base   = cur;
    const uint64_t gt_cnt     = cur; cur = p5_bw1_align128(cur + uint64_t(M) * 32ULL * 4ULL);
    const uint64_t eq_cnt     = cur; cur = p5_bw1_align128(cur + uint64_t(M) * 32ULL * 4ULL);
    const uint64_t eq_hist    = cur; cur = p5_bw1_align128(cur + uint64_t(M) * 256ULL * 4ULL);
    const uint64_t ovf_per_q  = cur; cur = p5_bw1_align128(cur + uint64_t(M) * 4ULL);
    const uint64_t ovf_desc   = cur; cur = p5_bw1_align128(cur + uint64_t(M) * 16ULL);
    const uint64_t cnt_end    = cur;
    const uint64_t ind_args   = cur; cur = p5_bw1_align128(cur + 128ULL);
    const uint64_t tau_in     = cur; cur = p5_bw1_align128(cur + uint64_t(M) * 2ULL);
    uint64_t bgt_ring_i = cur, bgt_ring_k = cur, beq_ring_i = cur;
    uint64_t bgt_cnt = cur, beq_cnt = cur, beq_hist = cur, tau_blk_in = cur;
    uint64_t bcnt_base = cur, bcnt_end = cur;
    if (a.do_blocks) {
        bgt_ring_i = cur; cur = p5_bw1_align128(cur + uint64_t(M) * kP5Bw1BgtCap * 4ULL);
        bgt_ring_k = cur; cur = p5_bw1_align128(cur + uint64_t(M) * kP5Bw1BgtCap * 2ULL);
        beq_ring_i = cur; cur = p5_bw1_align128(cur + uint64_t(M) * kP5Bw1BeqCap * 4ULL);
        bcnt_base  = cur;
        bgt_cnt    = cur; cur = p5_bw1_align128(cur + uint64_t(M) * 32ULL * 4ULL);
        beq_cnt    = cur; cur = p5_bw1_align128(cur + uint64_t(M) * 32ULL * 4ULL);
        beq_hist   = cur; cur = p5_bw1_align128(cur + uint64_t(M) * 256ULL * 4ULL);
        bcnt_end   = cur;
        tau_blk_in = cur;
    }

    auto* pb = static_cast<uint8_t*>(a.param_buf_cpu_ptr);
    auto* prm_bw1 = reinterpret_cast<P5Bw1Params*>(pb + 0);      // 64 B
    auto* prm_tk  = reinterpret_cast<P5TauParams*>(pb + 64);     // 32 B
    auto* prm_tb  = reinterpret_cast<P5TauParams*>(pb + 96);     // 32 B
    auto* prm_mk  = reinterpret_cast<P5MergeParams*>(pb + 128);  // 32 B
    auto* prm_mb  = reinterpret_cast<P5MergeParams*>(pb + 160);  // 32 B
    auto* zero_n  = reinterpret_cast<uint32_t*>(pb + 192);       // 4 B
    auto* bzero_n = reinterpret_cast<uint32_t*>(pb + 208);       // 4 B
    auto* m_u32     = reinterpret_cast<uint32_t*>(pb + 224);     // 4 B
    auto* is_blk_0  = reinterpret_cast<uint32_t*>(pb + 228);     // 4 B (0 = keys)
    auto* is_blk_1  = reinterpret_cast<uint32_t*>(pb + 232);     // 4 B (1 = blocks)

    *prm_bw1 = P5Bw1Params{
        .M           = M,
        .P_beg       = a.P_beg,
        .P_end       = a.P_end,
        .ratio       = std::max<uint32_t>(1u, a.ratio),
        .n_strata    = n_strata,
        .n_p1_splits = n_p1_splits,
        .S_K         = kP5Bw1SK,
        .gt_cap      = kP5Bw1GtCap,
        .eq_cap      = kP5Bw1EqCap,
        .bgt_cap     = kP5Bw1BgtCap,
        .beq_cap     = kP5Bw1BeqCap,
        .K_val       = kIdxTopK,
        .K_blk       = a.do_blocks ? kCandTopKBlocks : 0u,
        .kv_src_idx  = a.kv_src_idx,
        .shared_slot = a.shared_slot_id,
        .flags       = (a.force_latest ? 1u : 0u) | (has_vis ? 2u : 0u) | (hist_shift << 8),
    };
    const uint32_t vis_bit = has_vis ? 4u : 0u;
    *prm_tk = P5TauParams{
        .S = M, .N = samp_len,
        .K_rank = compute_prefill_key_sample_rank(P_span, samp_len, kIdxTopK),
        .P_max = a.P_end, .ratio = static_cast<int32_t>(std::max<uint32_t>(1u, a.ratio)),
        .q_tile_off = 0, .flags = vis_bit, ._pad = 0u,
    };
    *prm_tb = P5TauParams{
        .S = M, .N = samp_blks,
        .K_rank = compute_l20_block_sample_rank(tot_blks, samp_blks, kCandTopKBlocks),
        .P_max = a.P_end, .ratio = static_cast<int32_t>(std::max<uint32_t>(1u, a.ratio)),
        .q_tile_off = 0, .flags = 1u | vis_bit, ._pad = 0u,
    };
    *prm_mk = P5MergeParams{ .S = M, .S_K = 1u, .gt_cap = kP5Bw1GtCap, .eq_cap = kP5Bw1EqCap, .K_val = kIdxTopK, .sort_out = 1u, ._pad0 = 1u, ._pad1 = hist_shift };
    *prm_mb = P5MergeParams{ .S = M, .S_K = 1u, .gt_cap = kP5Bw1BgtCap, .eq_cap = kP5Bw1BeqCap, .K_val = kCandTopKBlocks, .sort_out = 1u, ._pad0 = 1u | 2u, ._pad1 = (hist_shift >= 3u ? hist_shift - 3u : 0u) };
    *zero_n   = static_cast<uint32_t>((cnt_end - cnt_base) / 4ULL);
    *bzero_n  = static_cast<uint32_t>((bcnt_end - bcnt_base) / 4ULL);
    *m_u32    = M;
    *is_blk_0 = 0u;
    *is_blk_1 = 1u;

    const uint64_t vis_safe = has_vis ? a.vis_per_q_addr : a.param_buf_gpu_addr;

    // 0. Clear counters/histograms/ovf_per_q on MTLStageDispatch (ZERO MTLStageBlit!)
    [arg_table setAddress:cnt_base atIndex:0];
    [arg_table setAddress:a.param_buf_gpu_addr + 192 atIndex:1];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_bw1_zero_];
    [enc dispatchThreadgroups:MTLSizeMake((*zero_n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (a.do_blocks && *bzero_n > 0u) {
        [arg_table setAddress:bcnt_base atIndex:0];
        [arg_table setAddress:a.param_buf_gpu_addr + 208 atIndex:1];
        [enc setArgumentTable:arg_table];
        [enc dispatchThreadgroups:MTLSizeMake((*bzero_n + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 1. Pass 1A: BW1 KV-Tile-Outer Sample (reads each strata tile ONCE across all M!)
    [arg_table setAddress:a.q_gpu_addr          atIndex:0];
    [arg_table setAddress:a.keys_gpu_addr       atIndex:1];
    [arg_table setAddress:a.w_gpu_addr          atIndex:2];
    [arg_table setAddress:a.param_buf_gpu_addr  atIndex:3];
    [arg_table setAddress:gt_ring_i             atIndex:4];
    [arg_table setAddress:bgt_ring_i            atIndex:5];
    [arg_table setAddress:a.state_pool_gpu_addr atIndex:6];
    [arg_table setAddress:vis_safe              atIndex:7];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_bw1_p1_[db_i]];
    [enc dispatchThreadgroups:MTLSizeMake(n_p1_splits, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // 2. Pass 1B: Exact Sample Tau
    [arg_table setAddress:gt_ring_i                atIndex:0];
    [arg_table setAddress:a.param_buf_gpu_addr + 64 atIndex:1];
    [arg_table setAddress:tau_in                   atIndex:2];
    [arg_table setAddress:a.param_buf_gpu_addr     atIndex:3];
    [arg_table setAddress:vis_safe                 atIndex:4];
    [arg_table setAddress:ovf_per_q                atIndex:5];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_p1_tau_];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (a.do_blocks) {
        [arg_table setAddress:bgt_ring_i               atIndex:0];
        [arg_table setAddress:a.param_buf_gpu_addr + 96 atIndex:1];
        [arg_table setAddress:tau_blk_in               atIndex:2];
        [arg_table setAddress:a.param_buf_gpu_addr     atIndex:3];
        [arg_table setAddress:vis_safe                 atIndex:4];
        [arg_table setAddress:ovf_per_q                atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_p1_tau_];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // 3. Pass 2: BW1 KV-Tile-Outer Stream (S_K=160, 1.00 exact wave, k_bf loaded ONCE/tile!)
    [arg_table setAddress:a.q_gpu_addr          atIndex:0];
    [arg_table setAddress:a.keys_gpu_addr       atIndex:1];
    [arg_table setAddress:a.w_gpu_addr          atIndex:2];
    [arg_table setAddress:tau_in                atIndex:3];
    [arg_table setAddress:tau_blk_in            atIndex:4];
    [arg_table setAddress:a.param_buf_gpu_addr  atIndex:5];
    [arg_table setAddress:gt_ring_k             atIndex:6];
    [arg_table setAddress:gt_ring_i             atIndex:7];
    [arg_table setAddress:eq_ring_i             atIndex:8];
    [arg_table setAddress:gt_cnt                atIndex:9];
    [arg_table setAddress:eq_cnt                atIndex:10];
    [arg_table setAddress:eq_hist               atIndex:11];
    [arg_table setAddress:ovf_per_q             atIndex:12];
    [arg_table setAddress:bgt_ring_k            atIndex:13];
    [arg_table setAddress:bgt_ring_i            atIndex:14];
    [arg_table setAddress:beq_ring_i            atIndex:15];
    [arg_table setAddress:bgt_cnt               atIndex:16];
    [arg_table setAddress:beq_cnt               atIndex:17];
    [arg_table setAddress:beq_hist              atIndex:18];
    [arg_table setAddress:a.state_pool_gpu_addr atIndex:19];
    [arg_table setAddress:vis_safe              atIndex:20];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_bw1_p2_[db_i]];
    [enc dispatchThreadgroups:MTLSizeMake(kP5Bw1SK, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // 4. Pass 3: BW1 Per-Query Exact Radix Merge + Aligned uint16 Scores!
    [arg_table setAddress:gt_ring_k                 atIndex:0];
    [arg_table setAddress:gt_ring_i                 atIndex:1];
    [arg_table setAddress:eq_ring_i                 atIndex:2];
    [arg_table setAddress:gt_cnt                    atIndex:3];
    [arg_table setAddress:eq_cnt                    atIndex:4];
    [arg_table setAddress:eq_hist                   atIndex:5];
    [arg_table setAddress:ovf_per_q                 atIndex:6];
    [arg_table setAddress:ovf_desc                  atIndex:7];
    [arg_table setAddress:tau_in                    atIndex:8];
    [arg_table setAddress:a.param_buf_gpu_addr + 128 atIndex:9];
    [arg_table setAddress:a.out_sh_idx_addr         atIndex:10];
    [arg_table setAddress:a.out_sh_sc_addr          atIndex:11];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_bw1_p3_];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // Zero-sync indirect overflow repair (0,0,0 no-op on 99.99%+ steps!)
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
    [arg_table setAddress:ovf_per_q                 atIndex:0];
    [arg_table setAddress:a.param_buf_gpu_addr + 224 atIndex:1];
    [arg_table setAddress:ind_args                  atIndex:2];
    [arg_table setAddress:ind_args + 16             atIndex:3];
    [arg_table setAddress:a.param_buf_gpu_addr + 228 atIndex:4];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_bw1_write_ovf_];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
    [arg_table setAddress:a.q_gpu_addr               atIndex:0];
    [arg_table setAddress:a.keys_gpu_addr            atIndex:1];
    [arg_table setAddress:a.w_gpu_addr               atIndex:2];
    [arg_table setAddress:eq_hist                    atIndex:3];
    [arg_table setAddress:ovf_per_q                  atIndex:4];
    [arg_table setAddress:ovf_desc                   atIndex:5];
    [arg_table setAddress:a.param_buf_gpu_addr       atIndex:6];
    [arg_table setAddress:a.state_pool_gpu_addr      atIndex:7];
    [arg_table setAddress:vis_safe                   atIndex:8];
    [arg_table setAddress:a.out_sh_idx_addr          atIndex:9];
    [arg_table setAddress:a.out_sh_sc_addr           atIndex:10];
    [arg_table setAddress:a.param_buf_gpu_addr + 228 atIndex:11];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_bw1_eq_fb_];
    [enc dispatchThreadgroupsWithIndirectBuffer:ind_args
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [arg_table setAddress:a.q_gpu_addr               atIndex:0];
    [arg_table setAddress:a.keys_gpu_addr            atIndex:1];
    [arg_table setAddress:a.w_gpu_addr               atIndex:2];
    [arg_table setAddress:ovf_per_q                  atIndex:3];
    [arg_table setAddress:a.param_buf_gpu_addr       atIndex:4];
    [arg_table setAddress:a.state_pool_gpu_addr      atIndex:5];
    [arg_table setAddress:vis_safe                   atIndex:6];
    [arg_table setAddress:a.out_sh_idx_addr          atIndex:7];
    [arg_table setAddress:a.out_sh_sc_addr           atIndex:8];
    [arg_table setAddress:a.param_buf_gpu_addr + 228 atIndex:9];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_bw1_gt_fb_];
    [enc dispatchThreadgroupsWithIndirectBuffer:ind_args + 16
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (a.do_blocks) {
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
        [arg_table setAddress:bgt_ring_k                atIndex:0];
        [arg_table setAddress:bgt_ring_i                atIndex:1];
        [arg_table setAddress:beq_ring_i                atIndex:2];
        [arg_table setAddress:bgt_cnt                   atIndex:3];
        [arg_table setAddress:beq_cnt                   atIndex:4];
        [arg_table setAddress:beq_hist                  atIndex:5];
        [arg_table setAddress:ovf_per_q                 atIndex:6];
        [arg_table setAddress:ovf_desc                  atIndex:7];
        [arg_table setAddress:tau_blk_in                atIndex:8];
        [arg_table setAddress:a.param_buf_gpu_addr + 160 atIndex:9];
        [arg_table setAddress:a.out_sh_bidx_addr        atIndex:10];
        [arg_table setAddress:a.out_sh_bsc_addr         atIndex:11];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_bw1_p3_];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // UP6-P8: Zero-sync indirect overflow repair for L20 blocks (bits 8u/2u, beq_hist, K_blk!)
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
        [arg_table setAddress:ovf_per_q                 atIndex:0];
        [arg_table setAddress:a.param_buf_gpu_addr + 224 atIndex:1];
        [arg_table setAddress:ind_args                  atIndex:2];
        [arg_table setAddress:ind_args + 16             atIndex:3];
        [arg_table setAddress:a.param_buf_gpu_addr + 232 atIndex:4];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_bw1_write_ovf_];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
        [arg_table setAddress:a.q_gpu_addr               atIndex:0];
        [arg_table setAddress:a.keys_gpu_addr            atIndex:1];
        [arg_table setAddress:a.w_gpu_addr               atIndex:2];
        [arg_table setAddress:beq_hist                   atIndex:3];
        [arg_table setAddress:ovf_per_q                  atIndex:4];
        [arg_table setAddress:ovf_desc                   atIndex:5];
        [arg_table setAddress:a.param_buf_gpu_addr       atIndex:6];
        [arg_table setAddress:a.state_pool_gpu_addr      atIndex:7];
        [arg_table setAddress:vis_safe                   atIndex:8];
        [arg_table setAddress:a.out_sh_bidx_addr         atIndex:9];
        [arg_table setAddress:a.out_sh_bsc_addr          atIndex:10];
        [arg_table setAddress:a.param_buf_gpu_addr + 232 atIndex:11];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_bw1_eq_fb_];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_args
                               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [arg_table setAddress:a.q_gpu_addr               atIndex:0];
        [arg_table setAddress:a.keys_gpu_addr            atIndex:1];
        [arg_table setAddress:a.w_gpu_addr               atIndex:2];
        [arg_table setAddress:ovf_per_q                  atIndex:3];
        [arg_table setAddress:a.param_buf_gpu_addr       atIndex:4];
        [arg_table setAddress:a.state_pool_gpu_addr      atIndex:5];
        [arg_table setAddress:vis_safe                   atIndex:6];
        [arg_table setAddress:a.out_sh_bidx_addr         atIndex:7];
        [arg_table setAddress:a.out_sh_bsc_addr          atIndex:8];
        [arg_table setAddress:a.param_buf_gpu_addr + 232 atIndex:9];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_bw1_gt_fb_];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_args + 16
                               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return true;
}

bool Metal41P5IndexerDispatcher::encode_merge_topk_pair(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5MergePairArgs& a,
    std::string* err_out
) const {
    if (!initialized_ || !enc || !arg_table || !a.param_buf_cpu_ptr || a.param_buf_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_merge_topk_pair: uninitialized or null args";
        return false;
    }
    if (a.M == 0u || a.K_val == 0u || a.K_val > 2048u ||
        !a.idx_a_addr || !a.sc_a_addr || !a.idx_b_addr || !a.sc_b_addr ||
        !a.out_idx_addr || !a.out_sc_addr) {
        if (err_out) *err_out = "encode_merge_topk_pair: invalid dimensions or null GPU addr";
        return false;
    }
    auto* prm = static_cast<P5MergePairParams*>(a.param_buf_cpu_ptr);
    *prm = P5MergePairParams{
        .M             = a.M,
        .K_val         = a.K_val,
        .is_block      = a.is_block ? 1u : 0u,
        .sort_out      = a.sort_out ? 1u : 0u,
        .emit_scores   = a.emit_scores ? 1u : 0u,
        .P_shared_elem = a.P_shared_elem,
        .flags         = (a.latest_blk_addr != 0ULL) ? 1u : 0u,
        ._pad0         = 0u,
    };
    const uint64_t lb_safe = (a.latest_blk_addr != 0ULL) ? a.latest_blk_addr : a.param_buf_gpu_addr;
    [arg_table setAddress:a.idx_a_addr         atIndex:0];
    [arg_table setAddress:a.sc_a_addr          atIndex:1];
    [arg_table setAddress:a.idx_b_addr         atIndex:2];
    [arg_table setAddress:a.sc_b_addr          atIndex:3];
    [arg_table setAddress:lb_safe              atIndex:4];
    [arg_table setAddress:a.param_buf_gpu_addr atIndex:5];
    [arg_table setAddress:a.out_idx_addr       atIndex:6];
    [arg_table setAddress:a.out_sc_addr        atIndex:7];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_merge_pair_];
    [enc dispatchThreadgroups:MTLSizeMake(a.M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}


bool Metal41P5IndexerDispatcher::encode_turbo2_post_candidate(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t turbo_args_gpu_addr,
    uint64_t select_param_gpu_addr,
    void* select_param_cpu_ptr,
    uint64_t scores_u16_addr,
    uint64_t block_idx_addr,
    uint64_t out_idx_addr,
    uint32_t B,
    uint32_t n_blks,
    std::string* err_out
) const {
    if (!initialized_ || !enc || !arg_table || !pso_turbo2_postcand_ || !pso_select_512_ ||
        turbo_args_gpu_addr == 0ULL || select_param_gpu_addr == 0ULL || !select_param_cpu_ptr ||
        scores_u16_addr == 0ULL || block_idx_addr == 0ULL || out_idx_addr == 0ULL ||
        B == 0u || n_blks == 0u) {
        if (err_out) *err_out = "encode_turbo2_post_candidate: uninitialized or null required buffer";
        return false;
    }
    if (uint64_t(B) * uint64_t(n_blks) * 16ULL > (128ULL << 20)) {
        if (err_out) *err_out = "encode_turbo2_post_candidate: B * n_blks * 8 * 2 exceeds 128 MiB idx_scores_u16 ceiling";
        return false;
    }
    auto* prm_sel = reinterpret_cast<P5Select512Params*>(select_param_cpu_ptr);
    *prm_sel = P5Select512Params{
        .S      = B,
        .n_blks = n_blks,
        .K_val  = kIdxTopK,
        ._pad   = 0u,
    };
    const uint32_t n_tgs = (n_blks + 3u) >> 2;
    [arg_table setAddress:turbo_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_turbo2_postcand_];
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, B, 1)
        threadsPerThreadgroup:MTLSizeMake(32u, 1, 1)];
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:scores_u16_addr       atIndex:0];
    [arg_table setAddress:block_idx_addr        atIndex:1];
    [arg_table setAddress:select_param_gpu_addr atIndex:2];
    [arg_table setAddress:out_idx_addr          atIndex:3];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_select_512_];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(512u, 1, 1)];
    return true;
}

// ============================================================================
// DEV-01D Restored Dispatch Methods (UP2-P8, UP3-P5b/P6, UP7-P10)
// ============================================================================

bool Metal41P5IndexerDispatcher::encode_verify_indexer_dbuf32(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5V3VerifyHqArgs& a,
    std::string* err_out
) const {
    if (!initialized_ || !enc || !arg_table || !a.param_buf_cpu_ptr || a.param_buf_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_indexer_dbuf32: uninitialized or null encoder/arg_table/param_buf";
        return false;
    }
    if (a.B == 0u || a.B > kMaxBatch || a.total_q == 0u || a.P_stride == 0u) {
        if (err_out) *err_out = "encode_verify_indexer_dbuf32: invalid B, total_q, or P_stride";
        return false;
    }
    if ((a.P_stride & 31u) != 0u) {
        if (err_out) *err_out = "encode_verify_indexer_dbuf32: P_stride must be a multiple of 32";
        return false;
    }
    const bool do_blocks = is_candidate_source_layer(a.layer_idx);
    uint32_t flags = 0u;
    if (a.seq_offsets_addr != 0ULL && a.seq_lens_addr != 0ULL) flags |= 1u;
    if (a.active_slots_addr != 0ULL) flags |= 2u;
    if ((flags & 1u) == 0u && a.R_uniform == 0u) {
        if (err_out) *err_out = "encode_verify_indexer_dbuf32: R_uniform must be > 0 when seq_offsets/seq_lens not bound";
        return false;
    }
    if (a.q_gpu_addr == 0ULL || a.w_gpu_addr == 0ULL || a.vis_per_q_addr == 0ULL ||
        a.scores_u16_addr == 0ULL || a.split_hist_addr == 0ULL || a.lo_hists_addr == 0ULL ||
        a.meta_addr == 0ULL || a.out_idx_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_indexer_dbuf32: null required GPU buffer address (R10)";
        return false;
    }
    if (a.paged && a.state_pool_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_indexer_dbuf32: paged=true requires non-null state_pool_gpu_addr";
        return false;
    }
    if (!a.paged && a.keys_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_indexer_dbuf32: paged=false requires non-null keys_gpu_addr";
        return false;
    }
    if (do_blocks && (a.bmax_u16_addr == 0ULL || a.split_bhist_addr == 0ULL ||
                      a.lo_bhists_addr == 0ULL || a.bmeta_addr == 0ULL || a.out_blocks_addr == 0ULL)) {
        if (err_out) *err_out = "encode_verify_indexer_dbuf32: L20 do_blocks requires dedicated non-null block buffers";
        return false;
    }
    const uint64_t scores_bytes = static_cast<uint64_t>(a.total_q) * static_cast<uint64_t>(a.P_stride) * sizeof(uint16_t);
    if (scores_bytes > kP5VerifyScoresMaxBytes) {
        if (err_out) *err_out = "encode_verify_indexer_dbuf32: total_q * P_stride * 2 exceeds 128 MiB idx_scores_u16 ceiling";
        return false;
    }
    const uint32_t R_max = (a.R_max > 0u) ? a.R_max : std::max<uint32_t>(1u, a.R_uniform);
    const uint32_t sk_auto = p5_v3_dbuf32_select_sk(a.total_q, a.B, a.P_stride);
    uint32_t S_K = (a.override_sk > 0u) ? a.override_sk : sk_auto;
    const uint32_t max_sk_1mb = std::max<uint32_t>(1u, 1024u / a.total_q);
    if (S_K > max_sk_1mb) S_K = max_sk_1mb;
    if (static_cast<uint64_t>(a.total_q) * static_cast<uint64_t>(S_K) * 256ULL * sizeof(uint32_t) > kP5VerifySplitHistMaxBytes) {
        if (err_out) *err_out = "encode_verify_indexer_dbuf32: total_q > 1024 exceeds 1.0 MiB idx_split_hist ceiling";
        return false;
    }

    const uint32_t cap_rows_auto = static_cast<uint32_t>(kP5VerifyScoresMaxBytes / (uint64_t(a.P_stride) * 2ULL));
    const uint32_t cap_rows = (a.scores_cap_rows > 0u) ? std::min(a.scores_cap_rows, cap_rows_auto) : cap_rows_auto;
    const int db_i = do_blocks ? 1 : 0;
    const int pg_i = a.paged ? 1 : 0;
    const uint32_t m_tgs = select_decode_merge_tgs(a.total_q);

    const uint64_t safe_keys    = (a.keys_gpu_addr       != 0ULL) ? a.keys_gpu_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_seq_off = (a.seq_offsets_addr    != 0ULL) ? a.seq_offsets_addr    : a.param_buf_gpu_addr;
    const uint64_t safe_seq_len = (a.seq_lens_addr       != 0ULL) ? a.seq_lens_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_slots   = (a.active_slots_addr   != 0ULL) ? a.active_slots_addr   : a.param_buf_gpu_addr;
    const uint64_t safe_bmax    = (a.bmax_u16_addr       != 0ULL) ? a.bmax_u16_addr       : a.scores_u16_addr;
    const uint64_t safe_sbhist  = (a.split_bhist_addr    != 0ULL) ? a.split_bhist_addr    : a.split_hist_addr;
    const uint64_t safe_sp      = (a.state_pool_gpu_addr != 0ULL) ? a.state_pool_gpu_addr : a.param_buf_gpu_addr;

    uint8_t* p_cpu = reinterpret_cast<uint8_t*>(a.param_buf_cpu_ptr);
    const uint32_t n_chunks = (R_max + 7u) / 8u;
    const uint64_t merge_off = uint64_t(n_chunks) * 64ULL;

    for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
        const uint32_t r_base = ci * 8u;
        const uint32_t r_len  = std::min<uint32_t>(8u, R_max - r_base);
        const uint32_t tpg    = std::max<uint32_t>(2u, r_len) * 32u;
        const uint64_t p_off  = uint64_t(ci) * 64ULL;
        *reinterpret_cast<P5V3VerifyHqParams*>(p_cpu + p_off) = P5V3VerifyHqParams{
            .B               = a.B,
            .R_uniform       = a.R_uniform,
            .r_chunk_base    = r_base,
            .r_chunk_len     = r_len,
            .P_stride        = a.P_stride,
            .S_K             = S_K,
            .kv_src_idx      = a.kv_src_idx,
            .flags           = flags,
            .force_latest    = do_blocks ? 1u : 0u,
            .scores_cap_rows = cap_rows,
            ._pad0           = 0u,
            ._pad1           = 0u,
        };
        [arg_table setAddress:a.q_gpu_addr                 atIndex:0];
        [arg_table setAddress:safe_keys                    atIndex:1];
        [arg_table setAddress:a.w_gpu_addr                 atIndex:2];
        [arg_table setAddress:a.vis_per_q_addr             atIndex:3];
        [arg_table setAddress:safe_seq_off                 atIndex:4];
        [arg_table setAddress:safe_seq_len                 atIndex:5];
        [arg_table setAddress:safe_slots                   atIndex:6];
        [arg_table setAddress:a.param_buf_gpu_addr + p_off atIndex:7];
        [arg_table setAddress:a.scores_u16_addr            atIndex:8];
        [arg_table setAddress:safe_bmax                    atIndex:9];
        [arg_table setAddress:a.split_hist_addr            atIndex:10];
        [arg_table setAddress:safe_sbhist                  atIndex:11];
        [arg_table setAddress:safe_sp                      atIndex:12];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_v3_verify_dbuf32_[db_i][pg_i]];
        [enc dispatchThreadgroups:MTLSizeMake(S_K, a.B, 1)
            threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    }

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    const bool can_walkfirst = a.use_walkfirst && !do_blocks &&
                               (a.P_stride <= kP5WalkfirstMaxVis) &&
                               (a.ovf_out_addr != 0ULL) &&
                               (a.ovf_any_addr != 0ULL) &&
                               (a.ovf_indirect_addr != 0ULL);

    *reinterpret_cast<P5DecMergeParams*>(p_cpu + merge_off) = P5DecMergeParams{
        .B          = a.total_q,
        .stride     = a.P_stride,
        .S_K        = S_K,
        .K_val      = kIdxTopK,
        .is_block   = 0u,
        .q_base_off = 0u,
        ._pad1      = 0u,
        ._pad2      = 0u,
    };

    if (can_walkfirst) {
        const uint64_t wf_off  = merge_off + 64ULL;
        const uint64_t ind_off = merge_off + 128ULL;
        *reinterpret_cast<P5V3WalkfirstParams*>(p_cpu + wf_off) = P5V3WalkfirstParams{
            .total_q     = a.total_q,
            .P_stride    = a.P_stride,
            .K_val       = kIdxTopK,
            .max_vis_cap = kP5WalkfirstMaxVis,
            ._pad        = {0u, 0u, 0u, 0u},
        };
        *reinterpret_cast<P5OvfIndirectConfig*>(p_cpu + ind_off) = P5OvfIndirectConfig{
            .score_gx  = 0u,
            .score_gy  = 0u,
            .score_gz  = 0u,
            .m1_gx     = m_tgs,
            .m1_gy     = a.total_q,
            .m2_gx     = m_tgs,
            .m2_gy     = a.total_q,
            .sort_gx   = a.total_q,
            .do_blocks = 0u,
            ._pad      = {0u, 0u, 0u},
        };

        [arg_table setAddress:a.scores_u16_addr              atIndex:0];
        [arg_table setAddress:a.vis_per_q_addr               atIndex:1];
        [arg_table setAddress:a.param_buf_gpu_addr + wf_off  atIndex:2];
        [arg_table setAddress:a.out_idx_addr                 atIndex:3];
        [arg_table setAddress:a.ovf_out_addr                 atIndex:4];
        [arg_table setAddress:a.ovf_any_addr                 atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_v3_walkfirst_];
        [enc dispatchThreadgroups:MTLSizeMake(1, a.total_q, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        [arg_table setAddress:a.ovf_any_addr                 atIndex:0];
        [arg_table setAddress:a.param_buf_gpu_addr + ind_off atIndex:1];
        [arg_table setAddress:a.ovf_indirect_addr            atIndex:2];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_ovf_indirect_];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        constexpr uint64_t kIndStride = 12ULL;
        [arg_table setAddress:a.scores_u16_addr                 atIndex:0];
        [arg_table setAddress:a.split_hist_addr                 atIndex:1];
        [arg_table setAddress:a.vis_per_q_addr                  atIndex:2];
        [arg_table setAddress:a.param_buf_gpu_addr + merge_off  atIndex:3];
        [arg_table setAddress:a.lo_hists_addr                   atIndex:4];
        [arg_table setAddress:a.meta_addr                       atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_dec_m1_];
        [enc dispatchThreadgroupsWithIndirectBuffer:a.ovf_indirect_addr + 1ULL * kIndStride
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        [arg_table setAddress:a.scores_u16_addr                 atIndex:0];
        [arg_table setAddress:a.lo_hists_addr                   atIndex:1];
        [arg_table setAddress:a.meta_addr                       atIndex:2];
        [arg_table setAddress:a.vis_per_q_addr                  atIndex:3];
        [arg_table setAddress:a.param_buf_gpu_addr + merge_off  atIndex:4];
        [arg_table setAddress:a.out_idx_addr                    atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_dec_m2_];
        [enc dispatchThreadgroupsWithIndirectBuffer:a.ovf_indirect_addr + 2ULL * kIndStride
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        [arg_table setAddress:a.out_idx_addr                    atIndex:0];
        [arg_table setAddress:a.meta_addr                       atIndex:1];
        [arg_table setAddress:a.param_buf_gpu_addr + merge_off  atIndex:2];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_sort_chron_];
        [enc dispatchThreadgroupsWithIndirectBuffer:a.ovf_indirect_addr + 3ULL * kIndStride
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    const uint64_t bmerge_off = merge_off + 64ULL;
    *reinterpret_cast<P5DecMergeParams*>(p_cpu + bmerge_off) = P5DecMergeParams{
        .B          = a.total_q,
        .stride     = (a.P_stride + 7u) >> 3,
        .S_K        = S_K,
        .K_val      = kCandTopKBlocks,
        .is_block   = 1u,
        .q_base_off = 0u,
        ._pad1      = 0u,
        ._pad2      = 0u,
    };

    [arg_table setAddress:a.scores_u16_addr                 atIndex:0];
    [arg_table setAddress:a.split_hist_addr                 atIndex:1];
    [arg_table setAddress:a.vis_per_q_addr                  atIndex:2];
    [arg_table setAddress:a.param_buf_gpu_addr + merge_off  atIndex:3];
    [arg_table setAddress:a.lo_hists_addr                   atIndex:4];
    [arg_table setAddress:a.meta_addr                       atIndex:5];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_dec_m1_];
    [enc dispatchThreadgroups:MTLSizeMake(m_tgs, a.total_q, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (do_blocks) {
        [arg_table setAddress:safe_bmax                       atIndex:0];
        [arg_table setAddress:safe_sbhist                     atIndex:1];
        [arg_table setAddress:a.vis_per_q_addr                atIndex:2];
        [arg_table setAddress:a.param_buf_gpu_addr + bmerge_off atIndex:3];
        [arg_table setAddress:a.lo_bhists_addr                atIndex:4];
        [arg_table setAddress:a.bmeta_addr                    atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(m_tgs, a.total_q, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:a.scores_u16_addr                 atIndex:0];
    [arg_table setAddress:a.lo_hists_addr                   atIndex:1];
    [arg_table setAddress:a.meta_addr                       atIndex:2];
    [arg_table setAddress:a.vis_per_q_addr                  atIndex:3];
    [arg_table setAddress:a.param_buf_gpu_addr + merge_off  atIndex:4];
    [arg_table setAddress:a.out_idx_addr                    atIndex:5];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_dec_m2_];
    [enc dispatchThreadgroups:MTLSizeMake(m_tgs, a.total_q, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (do_blocks) {
        [arg_table setAddress:safe_bmax                       atIndex:0];
        [arg_table setAddress:a.lo_bhists_addr                atIndex:1];
        [arg_table setAddress:a.bmeta_addr                    atIndex:2];
        [arg_table setAddress:a.vis_per_q_addr                atIndex:3];
        [arg_table setAddress:a.param_buf_gpu_addr + bmerge_off atIndex:4];
        [arg_table setAddress:a.out_blocks_addr               atIndex:5];
        [enc setArgumentTable:arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(m_tgs, a.total_q, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:a.out_idx_addr                    atIndex:0];
    [arg_table setAddress:a.meta_addr                       atIndex:1];
    [arg_table setAddress:a.param_buf_gpu_addr + merge_off  atIndex:2];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_sort_chron_];
    [enc dispatchThreadgroups:MTLSizeMake(a.total_q, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (do_blocks) {
        [arg_table setAddress:a.out_blocks_addr                 atIndex:0];
        [arg_table setAddress:a.bmeta_addr                      atIndex:1];
        [arg_table setAddress:a.param_buf_gpu_addr + bmerge_off atIndex:2];
        [enc setArgumentTable:arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(a.total_q, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return true;
}

bool Metal41P5IndexerDispatcher::encode_verify_postcand_soa_4tg(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5V3VerifyPostCandSoa4tgArgs& a,
    std::string* err_out
) const {
    if (!initialized_ || !enc || !arg_table || !a.param_buf_cpu_ptr || a.param_buf_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_postcand_soa_4tg: uninitialized or null encoder/arg_table/param_buf";
        return false;
    }
    if (a.B == 0u || a.B > kMaxBatch || a.total_q == 0u || a.n_blks == 0u) {
        if (err_out) *err_out = "encode_verify_postcand_soa_4tg: invalid B, total_q, or n_blks";
        return false;
    }
    uint32_t flags = 0u;
    if (a.seq_offsets_addr != 0ULL && a.seq_lens_addr != 0ULL) flags |= 1u;
    if (a.active_slots_addr != 0ULL) flags |= 2u;
    if (a.shared_blocks) flags |= 4u;
    if (a.q_gpu_addr == 0ULL || a.w_gpu_addr == 0ULL || a.cblks_addr == 0ULL ||
        a.vis_per_q_addr == 0ULL || a.scores_u16_addr == 0ULL || a.out_idx_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_postcand_soa_4tg: null required GPU buffer address (R10)";
        return false;
    }
    if (a.paged && a.state_pool_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_postcand_soa_4tg: paged=true requires non-null state_pool_gpu_addr";
        return false;
    }
    if (!a.paged && a.keys_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_postcand_soa_4tg: paged=false requires non-null keys_gpu_addr";
        return false;
    }
    const int pg_i = a.paged ? 1 : 0;
    const uint32_t n_tgs_q = (a.n_tgs_per_q > 0u) ? a.n_tgs_per_q : 4u;
    const uint32_t max_pg = (a.max_pages > 0u && a.max_pages <= kMaxPagesPerSeq) ? a.max_pages : kMaxPagesPerSeq;
    const uint32_t n_blks_max = (a.n_blks_max > 0u) ? a.n_blks_max : (max_pg * 16u);

    uint8_t* p_cpu = reinterpret_cast<uint8_t*>(a.param_buf_cpu_ptr);
    *reinterpret_cast<P5V3PostCandSoa4tgParams*>(p_cpu) = P5V3PostCandSoa4tgParams{
        .B          = a.B,
        .total_q    = a.total_q,
        .R_uniform  = a.R_uniform,
        .n_blks     = a.n_blks,
        .n_blks_max = n_blks_max,
        .kv_src_idx = a.kv_src_idx,
        .flags      = flags,
        .P_max      = a.P_max,
        .max_pages  = max_pg,
        ._pad0      = 0u,
        ._pad1      = 0u,
        ._pad2      = 0u,
    };
    *reinterpret_cast<P5Select512Params*>(p_cpu + 64u) = P5Select512Params{
        .S      = a.total_q,
        .n_blks = a.n_blks,
        .K_val  = kIdxTopK,
        ._pad   = (a.shared_blocks && (flags & 1u) == 0u) ? a.R_uniform : 0u,
    };

    const uint64_t safe_keys    = (a.keys_gpu_addr       != 0ULL) ? a.keys_gpu_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_seq_off = (a.seq_offsets_addr    != 0ULL) ? a.seq_offsets_addr    : a.param_buf_gpu_addr;
    const uint64_t safe_seq_len = (a.seq_lens_addr       != 0ULL) ? a.seq_lens_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_slots   = (a.active_slots_addr   != 0ULL) ? a.active_slots_addr   : a.param_buf_gpu_addr;
    const uint64_t safe_sp      = (a.state_pool_gpu_addr != 0ULL) ? a.state_pool_gpu_addr : a.param_buf_gpu_addr;

    [arg_table setAddress:a.q_gpu_addr         atIndex:0];
    [arg_table setAddress:safe_keys            atIndex:1];
    [arg_table setAddress:a.w_gpu_addr         atIndex:2];
    [arg_table setAddress:a.cblks_addr         atIndex:3];
    [arg_table setAddress:a.vis_per_q_addr     atIndex:4];
    [arg_table setAddress:safe_seq_off         atIndex:5];
    [arg_table setAddress:safe_seq_len         atIndex:6];
    [arg_table setAddress:safe_slots           atIndex:7];
    [arg_table setAddress:a.param_buf_gpu_addr atIndex:8];
    [arg_table setAddress:a.scores_u16_addr    atIndex:9];
    [arg_table setAddress:safe_sp              atIndex:10];
    [enc setArgumentTable:arg_table];
    const uint32_t r_grid = (a.R_max > 0u) ? a.R_max : ((a.R_uniform > 0u) ? a.R_uniform : a.total_q);
    [enc setComputePipelineState:pso_v3_verify_postcand_soa_4tg_[pg_i]];
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs_q, r_grid, a.B)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    if (!a.shared_blocks || (flags & 1u) == 0u) {
        [arg_table setAddress:a.scores_u16_addr          atIndex:0];
        [arg_table setAddress:a.cblks_addr               atIndex:1];
        [arg_table setAddress:a.param_buf_gpu_addr + 64u atIndex:2];
        [arg_table setAddress:a.out_idx_addr             atIndex:3];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_select_512_];
        [enc dispatchThreadgroups:MTLSizeMake(a.total_q, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    }
    return true;
}

void Metal41P5IndexerDispatcher::encode_validate_topk_asc(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t topk_addr,
    uint64_t prm_gpu_addr,
    uint64_t err_cnt_addr,
    uint32_t rows
) const {
    if (rows == 0u) return;
    [arg_table setAddress:topk_addr    atIndex:0];
    [arg_table setAddress:prm_gpu_addr atIndex:1];
    [arg_table setAddress:err_cnt_addr atIndex:2];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_topk_check_];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Metal41P5IndexerDispatcher::encode_dual_shift_v3_exact(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t q_i8_t_addr,
    uint64_t q_ok_t_addr,
    uint64_t k_raw_addr,
    uint64_t w_eff_t_addr,
    uint64_t q_lo_off_addr,
    uint64_t q_lo_cnt_addr,
    uint64_t q_lo_buf_addr,
    uint64_t fb_tiles_addr,
    uint64_t out_sum_addr,
    uint64_t prm_gpu_addr,
    const DualShiftV3Params& prm,
    uint64_t tau_in_addr,
    uint64_t tau_blk_in_addr,
    uint64_t gt_ring_k_addr,
    uint64_t gt_ring_i_addr,
    uint64_t eq_ring_i_addr,
    uint64_t gt_cnt_addr,
    uint64_t eq_cnt_addr,
    uint64_t ovf_flag_addr,
    uint64_t bgt_ring_k_addr,
    uint64_t bgt_ring_i_addr,
    uint64_t beq_ring_i_addr,
    uint64_t bgt_cnt_addr,
    uint64_t beq_cnt_addr,
    uint64_t blk_max_scratch_addr,
    uint64_t p5_prm_gpu_addr,
    uint64_t diag_out_addr
) const {
    if (prm.M == 0u || prm.P == 0u || prm.S_K == 0u || prm_gpu_addr == 0ULL) return;
    if (q_i8_t_addr == 0ULL || q_ok_t_addr == 0ULL || k_raw_addr == 0ULL || w_eff_t_addr == 0ULL ||
        q_lo_off_addr == 0ULL || q_lo_cnt_addr == 0ULL || q_lo_buf_addr == 0ULL || fb_tiles_addr == 0ULL) {
        throw std::invalid_argument(
            "Metal41P5IndexerDispatcher::encode_dual_shift_v3_exact: required core buffer address is 0");
    }
    const bool want_ovf  = (prm.flags & kP5DsFlagEmitOvf) != 0u;
    const bool want_p5   = (prm.flags & kP5DsFlagEmitP5) != 0u;
    const bool want_blk  = want_p5 && ((prm.flags & kP5DsFlagEmitBlk) != 0u);
    const bool want_diag = (prm.flags & kP5DsFlagEmitDiag) != 0u;
    const bool want_sum  = (prm.flags & kP5DsFlagOutSum) != 0u;

    if (want_sum && out_sum_addr == 0ULL) {
        throw std::invalid_argument(
            "Metal41P5IndexerDispatcher::encode_dual_shift_v3_exact: kP5DsFlagOutSum requires non-null out_sum_addr");
    }
    if ((want_ovf || want_p5) && ovf_flag_addr == 0ULL) {
        throw std::invalid_argument(
            "Metal41P5IndexerDispatcher::encode_dual_shift_v3_exact: kP5DsFlagEmitOvf/EmitP5 requires non-null ovf_flag_addr");
    }
    if (want_p5 && !want_ovf) {
        throw std::invalid_argument(
            "Metal41P5IndexerDispatcher::encode_dual_shift_v3_exact: kP5DsFlagEmitP5 requires kP5DsFlagEmitOvf");
    }
    if (want_p5 && (tau_in_addr == 0ULL || gt_ring_k_addr == 0ULL || gt_ring_i_addr == 0ULL ||
                    eq_ring_i_addr == 0ULL || gt_cnt_addr == 0ULL || eq_cnt_addr == 0ULL ||
                    p5_prm_gpu_addr == 0ULL)) {
        throw std::invalid_argument(
            "Metal41P5IndexerDispatcher::encode_dual_shift_v3_exact: kP5DsFlagEmitP5 requires non-null P5 ring/param addresses");
    }
    if (want_blk && (tau_blk_in_addr == 0ULL || bgt_ring_k_addr == 0ULL || bgt_ring_i_addr == 0ULL ||
                     beq_ring_i_addr == 0ULL || bgt_cnt_addr == 0ULL || beq_cnt_addr == 0ULL ||
                     blk_max_scratch_addr == 0ULL)) {
        throw std::invalid_argument(
            "Metal41P5IndexerDispatcher::encode_dual_shift_v3_exact: kP5DsFlagEmitBlk requires non-null block ring/scratch addresses");
    }
    if (want_diag && diag_out_addr == 0ULL) {
        throw std::invalid_argument(
            "Metal41P5IndexerDispatcher::encode_dual_shift_v3_exact: kP5DsFlagEmitDiag requires non-null diag_out_addr");
    }

    const uint64_t safe_ro = prm_gpu_addr;
    const uint64_t safe_wr = fb_tiles_addr;
    const uint32_t n_qblks = (prm.M + 63u) >> 6;
    [arg_table setAddress:q_i8_t_addr                                              atIndex:0];
    [arg_table setAddress:q_ok_t_addr                                              atIndex:1];
    [arg_table setAddress:k_raw_addr                                               atIndex:2];
    [arg_table setAddress:w_eff_t_addr                                             atIndex:3];
    [arg_table setAddress:q_lo_off_addr                                            atIndex:4];
    [arg_table setAddress:q_lo_cnt_addr                                            atIndex:5];
    [arg_table setAddress:q_lo_buf_addr                                            atIndex:6];
    [arg_table setAddress:fb_tiles_addr                                            atIndex:7];
    [arg_table setAddress:(want_sum  ? out_sum_addr         : safe_wr)            atIndex:8];
    [arg_table setAddress:prm_gpu_addr                                             atIndex:9];
    [arg_table setAddress:(want_p5   ? tau_in_addr          : safe_ro)            atIndex:10];
    [arg_table setAddress:(want_blk  ? tau_blk_in_addr      : safe_ro)            atIndex:11];
    [arg_table setAddress:(want_p5   ? gt_ring_k_addr       : safe_wr)            atIndex:12];
    [arg_table setAddress:(want_p5   ? gt_ring_i_addr       : safe_wr)            atIndex:13];
    [arg_table setAddress:(want_p5   ? eq_ring_i_addr       : safe_wr)            atIndex:14];
    [arg_table setAddress:(want_p5   ? gt_cnt_addr          : safe_wr)            atIndex:15];
    [arg_table setAddress:(want_p5   ? eq_cnt_addr          : safe_wr)            atIndex:16];
    [arg_table setAddress:((want_ovf || want_p5) ? ovf_flag_addr : safe_wr)       atIndex:17];
    [arg_table setAddress:(want_blk  ? bgt_ring_k_addr      : safe_wr)            atIndex:18];
    [arg_table setAddress:(want_blk  ? bgt_ring_i_addr      : safe_wr)            atIndex:19];
    [arg_table setAddress:(want_blk  ? beq_ring_i_addr      : safe_wr)            atIndex:20];
    [arg_table setAddress:(want_blk  ? bgt_cnt_addr         : safe_wr)            atIndex:21];
    [arg_table setAddress:(want_blk  ? beq_cnt_addr         : safe_wr)            atIndex:22];
    [arg_table setAddress:(want_blk  ? blk_max_scratch_addr : safe_wr)            atIndex:23];
    [arg_table setAddress:(want_p5   ? p5_prm_gpu_addr      : safe_ro)            atIndex:24];
    [arg_table setAddress:(want_diag ? diag_out_addr        : safe_wr)            atIndex:25];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_dual_shift_v3_];
    [enc dispatchThreadgroups:MTLSizeMake(prm.S_K, n_qblks, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Metal41P5IndexerDispatcher::encode_zero_u32(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t dst_gpu_addr,
    uint64_t count_param_gpu_addr,
    uint32_t count_u32
) const {
    if (!initialized_ || !enc || !arg_table ||
        dst_gpu_addr == 0ULL || count_param_gpu_addr == 0ULL || count_u32 == 0u) {
        return;
    }
    [arg_table setAddress:dst_gpu_addr atIndex:0];
    [arg_table setAddress:count_param_gpu_addr atIndex:1];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_zero_u32_];
    const uint32_t tgs = (count_u32 + 255u) >> 8;
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

bool Metal41P5IndexerDispatcher::encode_verify_indexer_csr_path_a(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5VerifyCsrPathAArgs& a,
    std::string* err_out
) const {
    if (!initialized_) {
        if (err_out) *err_out = "encode_verify_indexer_csr_path_a called before initialize()";
        return false;
    }
    if (a.B == 0u || a.total_q == 0u || a.max_sk == 0u || a.max_q_tiles_per_seq == 0u ||
        a.param_buf_cpu_ptr == nullptr || a.param_buf_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_indexer_csr_path_a: invalid dimensions or null param buffer";
        return false;
    }
    if (a.scores_total_bytes > kP5VerifyScoresMaxBytes) {
        if (err_out) *err_out = "encode_verify_indexer_csr_path_a: ragged CSR scores exceed 128 MiB cap";
        return false;
    }

    const bool do_blocks = is_candidate_source_layer(a.layer_idx);
    const int db_i = do_blocks ? 1 : 0;
    const int pg_i = a.paged ? 1 : 0;
    const uint32_t m_tgs = select_decode_merge_tgs(a.total_q);
    uint32_t flags = 0u;
    if (a.seq_offsets_addr != 0ULL && a.seq_lens_addr != 0ULL) flags |= 1u;
    if (a.active_slots_addr != 0ULL) flags |= 2u;

    auto* p = reinterpret_cast<P5VerifyCsrPathAParams*>(a.param_buf_cpu_ptr);
    *p = P5VerifyCsrPathAParams{
        a.B, a.total_q, a.ratio, kIdxTopK, do_blocks ? kCandTopKBlocks : 0u,
        do_blocks ? 1u : 0u, a.kv_src_idx, a.max_q_tiles_per_seq, flags, a.P_max,
        {0u, 0u, 0u, 0u, 0u, 0u},
    };
    auto* mk = reinterpret_cast<P5DecMergeParams*>(reinterpret_cast<uint8_t*>(a.param_buf_cpu_ptr) + 64u);
    *mk = P5DecMergeParams{a.total_q, 0u, 1u, kIdxTopK, 0u, 0u, 0u, 0u};
    auto* mb = reinterpret_cast<P5DecMergeParams*>(reinterpret_cast<uint8_t*>(a.param_buf_cpu_ptr) + 128u);
    *mb = P5DecMergeParams{a.total_q, 0u, 1u, kCandTopKBlocks, 1u, 0u, 0u, 0u};

    const uint64_t safe_keys    = (a.keys_gpu_addr       != 0ULL) ? a.keys_gpu_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_seq_off = (a.seq_offsets_addr    != 0ULL) ? a.seq_offsets_addr    : a.param_buf_gpu_addr;
    const uint64_t safe_seq_len = (a.seq_lens_addr       != 0ULL) ? a.seq_lens_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_slots   = (a.active_slots_addr   != 0ULL) ? a.active_slots_addr   : a.param_buf_gpu_addr;
    const uint64_t safe_bmax    = (a.bmax_u16_addr       != 0ULL) ? a.bmax_u16_addr       : a.scores_u16_addr;
    const uint64_t safe_bmbase  = (a.bmax_row_base_addr  != 0ULL) ? a.bmax_row_base_addr  : a.score_row_base_addr;
    const uint64_t safe_bhist   = (a.bhist_tot_addr      != 0ULL) ? a.bhist_tot_addr      : a.hist_tot_addr;
    const uint64_t safe_sp      = (a.state_pool_gpu_addr != 0ULL) ? a.state_pool_gpu_addr : a.param_buf_gpu_addr;

    [arg_table setAddress:a.q_gpu_addr          atIndex:0];
    [arg_table setAddress:safe_keys             atIndex:1];
    [arg_table setAddress:a.w_gpu_addr          atIndex:2];
    [arg_table setAddress:a.vis_per_q_addr      atIndex:3];
    [arg_table setAddress:safe_seq_off          atIndex:4];
    [arg_table setAddress:safe_seq_len          atIndex:5];
    [arg_table setAddress:safe_slots            atIndex:6];
    [arg_table setAddress:a.score_row_base_addr atIndex:7];
    [arg_table setAddress:safe_bmbase           atIndex:8];
    [arg_table setAddress:a.seq_p_stride_addr   atIndex:9];
    [arg_table setAddress:a.seq_sk_addr         atIndex:10];
    [arg_table setAddress:a.param_buf_gpu_addr  atIndex:11];
    [arg_table setAddress:a.scores_u16_addr     atIndex:12];
    [arg_table setAddress:safe_bmax             atIndex:13];
    [arg_table setAddress:a.hist_tot_addr       atIndex:14];
    [arg_table setAddress:safe_bhist            atIndex:15];
    [arg_table setAddress:safe_sp               atIndex:16];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_verify_csr_path_a_[db_i][pg_i]];
    [enc dispatchThreadgroups:MTLSizeMake(a.max_sk, a.max_q_tiles_per_seq, a.B)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:a.scores_u16_addr          atIndex:0];
    [arg_table setAddress:a.hist_tot_addr            atIndex:1];
    [arg_table setAddress:a.vis_per_q_addr           atIndex:2];
    [arg_table setAddress:a.q_row_base_addr          atIndex:3];
    [arg_table setAddress:a.q_row_stride_addr        atIndex:4];
    [arg_table setAddress:a.param_buf_gpu_addr + 64u atIndex:5];
    [arg_table setAddress:a.lo_hists_addr            atIndex:6];
    [arg_table setAddress:a.meta_addr                atIndex:7];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_dec_m1_csr_];
    [enc dispatchThreadgroups:MTLSizeMake(m_tgs, a.total_q, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (do_blocks) {
        [arg_table setAddress:safe_bmax                   atIndex:0];
        [arg_table setAddress:safe_bhist                  atIndex:1];
        [arg_table setAddress:a.vis_per_q_addr            atIndex:2];
        [arg_table setAddress:a.q_brow_base_addr          atIndex:3];
        [arg_table setAddress:a.q_brow_stride_addr        atIndex:4];
        [arg_table setAddress:a.param_buf_gpu_addr + 128u atIndex:5];
        [arg_table setAddress:a.lo_bhists_addr            atIndex:6];
        [arg_table setAddress:a.bmeta_addr                atIndex:7];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_dec_m1_csr_];
        [enc dispatchThreadgroups:MTLSizeMake(m_tgs, a.total_q, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:a.scores_u16_addr          atIndex:0];
    [arg_table setAddress:a.lo_hists_addr            atIndex:1];
    [arg_table setAddress:a.meta_addr                atIndex:2];
    [arg_table setAddress:a.vis_per_q_addr           atIndex:3];
    [arg_table setAddress:a.q_row_base_addr          atIndex:4];
    [arg_table setAddress:a.q_row_stride_addr        atIndex:5];
    [arg_table setAddress:a.param_buf_gpu_addr + 64u atIndex:6];
    [arg_table setAddress:a.out_idx_addr             atIndex:7];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_dec_m2_csr_];
    [enc dispatchThreadgroups:MTLSizeMake(m_tgs, a.total_q, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (do_blocks) {
        [arg_table setAddress:safe_bmax                   atIndex:0];
        [arg_table setAddress:a.lo_bhists_addr            atIndex:1];
        [arg_table setAddress:a.bmeta_addr                atIndex:2];
        [arg_table setAddress:a.vis_per_q_addr            atIndex:3];
        [arg_table setAddress:a.q_brow_base_addr          atIndex:4];
        [arg_table setAddress:a.q_brow_stride_addr        atIndex:5];
        [arg_table setAddress:a.param_buf_gpu_addr + 128u atIndex:6];
        [arg_table setAddress:a.out_blocks_addr           atIndex:7];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_dec_m2_csr_];
        [enc dispatchThreadgroups:MTLSizeMake(m_tgs, a.total_q, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:a.out_idx_addr             atIndex:0];
    [arg_table setAddress:a.meta_addr                atIndex:1];
    [arg_table setAddress:a.param_buf_gpu_addr + 64u atIndex:2];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_sort_chron_];
    [enc dispatchThreadgroups:MTLSizeMake(a.total_q, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (do_blocks) {
        [arg_table setAddress:a.out_blocks_addr           atIndex:0];
        [arg_table setAddress:a.bmeta_addr                atIndex:1];
        [arg_table setAddress:a.param_buf_gpu_addr + 128u atIndex:2];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_sort_chron_];
        [enc dispatchThreadgroups:MTLSizeMake(a.total_q, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return true;
}

bool Metal41P5IndexerDispatcher::encode_verify_pathb_sample_tau(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5VerifyPathBStreamArgs& a,
    std::string* err_out
) const {
    if (!initialized_) {
        if (err_out) *err_out = "encode_verify_pathb_sample_tau called before initialize()";
        return false;
    }
    if (a.B == 0u || a.total_q == 0u || a.param_buf_cpu_ptr == nullptr || a.param_buf_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_pathb_sample_tau: invalid dimensions or null param buffer";
        return false;
    }
    const bool do_blocks = is_candidate_source_layer(a.layer_idx);
    const int db_i = do_blocks ? 1 : 0;
    const int pg_i = a.paged ? 1 : 0;
    uint32_t flags = 0u;
    if (a.seq_offsets_addr != 0ULL && a.seq_lens_addr != 0ULL) flags |= 1u;
    if (a.active_slots_addr != 0ULL) flags |= 2u;

    auto* p = reinterpret_cast<P5VerifyPathBStreamParams*>(a.param_buf_cpu_ptr);
    *p = P5VerifyPathBStreamParams{
        a.B, a.total_q, a.S_K, a.gt_cap, a.bgt_cap, a.n_tiles32, a.n_blk_words,
        a.ratio, a.kv_src_idx, kIdxTopK, do_blocks ? kCandTopKBlocks : 0u,
        do_blocks ? 1u : 0u, p5_verify_select_chunk_tiles(a.S_K), a.seed, flags, a.P_max,
        a.start_t32, {0u, 0u, 0u},
    };
    const uint64_t safe_keys    = (a.keys_gpu_addr       != 0ULL) ? a.keys_gpu_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_seq_off = (a.seq_offsets_addr    != 0ULL) ? a.seq_offsets_addr    : a.param_buf_gpu_addr;
    const uint64_t safe_seq_len = (a.seq_lens_addr       != 0ULL) ? a.seq_lens_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_slots   = (a.active_slots_addr   != 0ULL) ? a.active_slots_addr   : a.param_buf_gpu_addr;
    const uint64_t safe_taub    = (a.tau_blk_u16_addr    != 0ULL) ? a.tau_blk_u16_addr    : a.tau_u16_addr;
    const uint64_t safe_sp      = (a.state_pool_gpu_addr != 0ULL) ? a.state_pool_gpu_addr : a.param_buf_gpu_addr;

    [arg_table setAddress:a.q_gpu_addr         atIndex:0];
    [arg_table setAddress:safe_keys            atIndex:1];
    [arg_table setAddress:a.w_gpu_addr         atIndex:2];
    [arg_table setAddress:a.vis_per_q_addr     atIndex:3];
    [arg_table setAddress:safe_seq_off         atIndex:4];
    [arg_table setAddress:safe_seq_len         atIndex:5];
    [arg_table setAddress:safe_slots           atIndex:6];
    [arg_table setAddress:a.tau_u16_addr       atIndex:7];
    [arg_table setAddress:safe_taub            atIndex:8];
    [arg_table setAddress:a.param_buf_gpu_addr atIndex:9];
    [arg_table setAddress:safe_sp              atIndex:10];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_verify_pathb_sample_tau_[db_i][pg_i]];
    [enc dispatchThreadgroups:MTLSizeMake(a.total_q, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool Metal41P5IndexerDispatcher::encode_verify_pathb_stream_bmp(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5VerifyPathBStreamArgs& a,
    std::string* err_out
) const {
    if (!initialized_) {
        if (err_out) *err_out = "encode_verify_pathb_stream_bmp called before initialize()";
        return false;
    }
    if (a.B == 0u || a.total_q == 0u || a.S_K == 0u || a.gt_cap == 0u ||
        a.param_buf_cpu_ptr == nullptr || a.param_buf_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_pathb_stream_bmp: invalid dimensions or null param buffer";
        return false;
    }

    const bool do_blocks = is_candidate_source_layer(a.layer_idx);
    const int db_i = do_blocks ? 1 : 0;
    const int pg_i = a.paged ? 1 : 0;
    const uint32_t g_groups = (a.S_K + 255u) / 256u;
    const uint32_t chunk_tiles = p5_verify_select_chunk_tiles(a.S_K);
    uint32_t flags = 0u;
    if (a.seq_offsets_addr != 0ULL && a.seq_lens_addr != 0ULL) flags |= 1u;
    if (a.active_slots_addr != 0ULL) flags |= 2u;

    auto* p = reinterpret_cast<P5VerifyPathBStreamParams*>(a.param_buf_cpu_ptr);
    *p = P5VerifyPathBStreamParams{
        a.B, a.total_q, a.S_K, a.gt_cap, a.bgt_cap, a.n_tiles32, a.n_blk_words,
        a.ratio, a.kv_src_idx, kIdxTopK, do_blocks ? kCandTopKBlocks : 0u,
        do_blocks ? 1u : 0u, chunk_tiles, a.seed, flags, a.P_max,
        a.start_t32, {0u, 0u, 0u},
    };
    auto* hk = reinterpret_cast<P5HierPass3Params*>(reinterpret_cast<uint8_t*>(a.param_buf_cpu_ptr) + 96u);
    *hk = P5HierPass3Params{
        a.total_q, a.S_K, g_groups, a.gt_cap, kIdxTopK, a.n_tiles32, 0u, 0u, 0u,
        {0u, 0u, 0u},
    };
    auto* hb = reinterpret_cast<P5HierPass3Params*>(reinterpret_cast<uint8_t*>(a.param_buf_cpu_ptr) + 160u);
    *hb = P5HierPass3Params{
        a.total_q, a.S_K, g_groups, a.bgt_cap, kCandTopKBlocks, a.n_blk_words, 1u, 1u, 0u,
        {0u, 0u, 0u},
    };

    const uint64_t safe_keys    = (a.keys_gpu_addr       != 0ULL) ? a.keys_gpu_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_taub    = (a.tau_blk_u16_addr    != 0ULL) ? a.tau_blk_u16_addr    : a.tau_u16_addr;
    const uint64_t safe_seq_off = (a.seq_offsets_addr    != 0ULL) ? a.seq_offsets_addr    : a.param_buf_gpu_addr;
    const uint64_t safe_seq_len = (a.seq_lens_addr       != 0ULL) ? a.seq_lens_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_slots   = (a.active_slots_addr   != 0ULL) ? a.active_slots_addr   : a.param_buf_gpu_addr;
    const uint64_t safe_bgt_k   = (a.bgt_k_addr          != 0ULL) ? a.bgt_k_addr          : a.gt_k_addr;
    const uint64_t safe_bgt_i   = (a.bgt_i_addr          != 0ULL) ? a.bgt_i_addr          : a.gt_i_addr;
    const uint64_t safe_bgt_cnt = (a.bgt_cnt_addr        != 0ULL) ? a.bgt_cnt_addr        : a.gt_cnt_addr;
    const uint64_t safe_beq     = (a.beq_bmp_addr        != 0ULL) ? a.beq_bmp_addr        : a.eq_bmp_addr;
    const uint64_t safe_sp      = (a.state_pool_gpu_addr != 0ULL) ? a.state_pool_gpu_addr : a.param_buf_gpu_addr;

    [arg_table setAddress:a.q_gpu_addr         atIndex:0];
    [arg_table setAddress:safe_keys            atIndex:1];
    [arg_table setAddress:a.w_gpu_addr         atIndex:2];
    [arg_table setAddress:a.vis_per_q_addr     atIndex:3];
    [arg_table setAddress:a.tau_u16_addr       atIndex:4];
    [arg_table setAddress:safe_taub            atIndex:5];
    [arg_table setAddress:safe_seq_off         atIndex:6];
    [arg_table setAddress:safe_seq_len         atIndex:7];
    [arg_table setAddress:safe_slots           atIndex:8];
    [arg_table setAddress:a.gt_k_addr          atIndex:9];
    [arg_table setAddress:a.gt_i_addr          atIndex:10];
    [arg_table setAddress:a.gt_cnt_addr        atIndex:11];
    [arg_table setAddress:a.eq_bmp_addr        atIndex:12];
    [arg_table setAddress:safe_bgt_k           atIndex:13];
    [arg_table setAddress:safe_bgt_i           atIndex:14];
    [arg_table setAddress:safe_bgt_cnt         atIndex:15];
    [arg_table setAddress:safe_beq             atIndex:16];
    [arg_table setAddress:a.ovf_flag_addr      atIndex:17];
    [arg_table setAddress:a.param_buf_gpu_addr atIndex:18];
    [arg_table setAddress:safe_sp              atIndex:19];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_verify_pathb_bmp_[db_i][pg_i]];
    [enc dispatchThreadgroups:MTLSizeMake(a.S_K, a.B, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:a.gt_k_addr                atIndex:0];
    [arg_table setAddress:a.gt_i_addr                atIndex:1];
    [arg_table setAddress:a.gt_cnt_addr              atIndex:2];
    [arg_table setAddress:a.grp_k_addr               atIndex:3];
    [arg_table setAddress:a.grp_i_addr               atIndex:4];
    [arg_table setAddress:a.grp_cnt_addr             atIndex:5];
    [arg_table setAddress:a.param_buf_gpu_addr + 96u atIndex:6];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_pass3_hier_3a_];
    [enc dispatchThreadgroups:MTLSizeMake(g_groups, a.total_q, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (do_blocks) {
        [arg_table setAddress:safe_bgt_k                  atIndex:0];
        [arg_table setAddress:safe_bgt_i                  atIndex:1];
        [arg_table setAddress:safe_bgt_cnt                atIndex:2];
        [arg_table setAddress:a.bgrp_k_addr               atIndex:3];
        [arg_table setAddress:a.bgrp_i_addr               atIndex:4];
        [arg_table setAddress:a.bgrp_cnt_addr             atIndex:5];
        [arg_table setAddress:a.param_buf_gpu_addr + 160u atIndex:6];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_pass3_hier_3a_];
        [enc dispatchThreadgroups:MTLSizeMake(g_groups, a.total_q, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    [arg_table setAddress:a.grp_k_addr               atIndex:0];
    [arg_table setAddress:a.grp_i_addr               atIndex:1];
    [arg_table setAddress:a.grp_cnt_addr             atIndex:2];
    [arg_table setAddress:a.eq_bmp_addr              atIndex:3];
    [arg_table setAddress:a.vis_per_q_addr           atIndex:4];
    [arg_table setAddress:a.out_idx_addr             atIndex:5];
    [arg_table setAddress:a.param_buf_gpu_addr + 96u atIndex:6];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_pass3_hier_3b_];
    [enc dispatchThreadgroups:MTLSizeMake(a.total_q, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (do_blocks) {
        [arg_table setAddress:a.bgrp_k_addr               atIndex:0];
        [arg_table setAddress:a.bgrp_i_addr               atIndex:1];
        [arg_table setAddress:a.bgrp_cnt_addr             atIndex:2];
        [arg_table setAddress:safe_beq                    atIndex:3];
        [arg_table setAddress:a.vis_per_q_addr            atIndex:4];
        [arg_table setAddress:a.out_blocks_addr           atIndex:5];
        [arg_table setAddress:a.param_buf_gpu_addr + 160u atIndex:6];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_pass3_hier_3b_];
        [enc dispatchThreadgroups:MTLSizeMake(a.total_q, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return true;
}

bool Metal41P5IndexerDispatcher::encode_verify_prefix_grouped_kouter(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    const P5VerifyPrefixGroupedArgs& a,
    std::string* err_out
) const {
    if (!initialized_) {
        if (err_out) *err_out = "encode_verify_prefix_grouped_kouter called before initialize()";
        return false;
    }
    if (a.P_shared == 0u || (a.P_shared & 127u) != 0u || a.M_grp == 0u ||
        a.S_K_sh == 0u || a.max_batch == 0u ||
        a.param_buf_cpu_ptr == nullptr || a.param_buf_gpu_addr == 0ULL) {
        if (err_out) *err_out = "encode_verify_prefix_grouped_kouter: invalid P_shared/dims/param buffer";
        return false;
    }
    if (a.owner_tenant_mask == 0ULL || (a.owner_tenant_mask & (a.owner_tenant_mask - 1ULL)) != 0ULL) {
        if (err_out) *err_out = "encode_verify_prefix_grouped_kouter: cross-tenant mask rejected (popcount != 1)";
        return false;
    }

    const bool do_blocks = is_candidate_source_layer(a.layer_idx);
    const int db_i = do_blocks ? 1 : 0;
    const int pg_i = a.paged ? 1 : 0;

    auto* p = reinterpret_cast<P5VerifyPrefixGroupedParams*>(a.param_buf_cpu_ptr);
    *p = P5VerifyPrefixGroupedParams{
        a.P_shared, a.M_grp, a.S_K_sh, a.gt_cap, a.bgt_cap, a.n_tiles32, a.n_blk_words,
        a.max_batch, a.ratio, a.kv_src_idx, kIdxTopK, do_blocks ? kCandTopKBlocks : 0u,
        a.leader_slot, do_blocks ? 1u : 0u, 0u, a.pathb_sk,
    };

    const uint64_t safe_ksh     = (a.k_shared_addr       != 0ULL) ? a.k_shared_addr       : a.param_buf_gpu_addr;
    const uint64_t safe_taub    = (a.tau_blk_addr        != 0ULL) ? a.tau_blk_addr        : a.tau_u16_addr;
    const uint64_t safe_bgt_k   = (a.bgt_k_addr          != 0ULL) ? a.bgt_k_addr          : a.gt_k_addr;
    const uint64_t safe_bgt_i   = (a.bgt_i_addr          != 0ULL) ? a.bgt_i_addr          : a.gt_i_addr;
    const uint64_t safe_bgt_cnt = (a.bgt_cnt_addr        != 0ULL) ? a.bgt_cnt_addr        : a.gt_cnt_addr;
    const uint64_t safe_beq     = (a.beq_bmp_addr        != 0ULL) ? a.beq_bmp_addr        : a.eq_bmp_addr;
    const uint64_t safe_sp      = (a.state_pool_gpu_addr != 0ULL) ? a.state_pool_gpu_addr : a.param_buf_gpu_addr;

    [arg_table setAddress:a.q_grp_addr         atIndex:0];
    [arg_table setAddress:safe_ksh             atIndex:1];
    [arg_table setAddress:a.w_grp_addr         atIndex:2];
    [arg_table setAddress:a.vis_per_q_addr     atIndex:3];
    [arg_table setAddress:a.tau_u16_addr       atIndex:4];
    [arg_table setAddress:safe_taub            atIndex:5];
    [arg_table setAddress:a.gt_k_addr          atIndex:6];
    [arg_table setAddress:a.gt_i_addr          atIndex:7];
    [arg_table setAddress:a.gt_cnt_addr        atIndex:8];
    [arg_table setAddress:a.eq_bmp_addr        atIndex:9];
    [arg_table setAddress:safe_bgt_k           atIndex:10];
    [arg_table setAddress:safe_bgt_i           atIndex:11];
    [arg_table setAddress:safe_bgt_cnt         atIndex:12];
    [arg_table setAddress:safe_beq             atIndex:13];
    [arg_table setAddress:a.ovf_flag_addr      atIndex:14];
    [arg_table setAddress:a.param_buf_gpu_addr atIndex:15];
    [arg_table setAddress:safe_sp              atIndex:16];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso_verify_prefix_kouter_[db_i][pg_i]];
    [enc dispatchThreadgroups:MTLSizeMake(a.S_K_sh, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

} // namespace omlx::v41::p5

// ============================================================================
// C ABI Exports
// ============================================================================
extern "C" {

int32_t v41_p5_compile_verify(const char* shader_path, char* err_buf, size_t err_buf_len) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        return static_cast<int32_t>(disp->compiled_pso_count());
    }
}

int32_t v41_p5_gpu_bf16_ordered_exact(const char* shader_path,
                                      const uint16_t* raw_u16,
                                      uint16_t* out_u16,
                                      uint32_t count,
                                      char* err_buf,
                                      size_t err_buf_len) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }

        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b_in  = [dev newBufferWithBytes:raw_u16 length:count * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_out = [dev newBufferWithLength:count * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_cnt = [dev newBufferWithBytes:&count length:sizeof(uint32_t) options:opts];

        NSError* ns_err = nil;
        MTL4CommandQueueDescriptor* qd = [[MTL4CommandQueueDescriptor alloc] init];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&ns_err];
        MTL4CommandAllocatorDescriptor* ad = [[MTL4CommandAllocatorDescriptor alloc] init];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:ad error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 8;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];

        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 8;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        omlx::v41::p5::add_buf_residency(rset, b_in);
        omlx::v41::p5::add_buf_residency(rset, b_out);
        omlx::v41::p5::add_buf_residency(rset, b_cnt);
        [rset commit];
        [q4 addResidencySet:rset];

        [cb beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [at setAddress:b_in.gpuAddress  atIndex:0];
        [at setAddress:b_out.gpuAddress atIndex:1];
        [at setAddress:b_cnt.gpuAddress atIndex:2];
        [enc setArgumentTable:at];
        [enc setComputePipelineState:disp->pso_verify_bf16_ordered_exact()];
        const NSUInteger tgs = (count + 63u) / 64u;
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb endCommandBuffer];

        if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            [q4 removeResidencySet:rset];
            return -1;
        }
        std::memcpy(out_u16, b_out.contents, count * sizeof(uint16_t));
        [q4 removeResidencySet:rset];
        return 0;
    }
}

int32_t v41_p5_gpu_verify_paged_decode(const char* shader_path,
                                       const uint16_t* q_bf16,
                                       const uint8_t* linear_keys,
                                       const float* w_f32,
                                       const int32_t* vis_per_req,
                                       int32_t B,
                                       int32_t P,
                                       int32_t kv_src_idx,
                                       int32_t layer_idx,
                                       int32_t* out_idx,
                                       int32_t* out_blocks,
                                       double* elapsed_ms_out,
                                       char* err_buf,
                                       size_t err_buf_len) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }

        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        const uint32_t S_K   = omlx::v41::p5::select_decode_sk(static_cast<uint32_t>(B));
        const uint32_t m_tgs = omlx::v41::p5::select_decode_merge_tgs(static_cast<uint32_t>(B));
        const bool do_blocks = omlx::v41::p5::is_candidate_source_layer(static_cast<uint32_t>(layer_idx));

        const uint32_t n_pages = static_cast<uint32_t>((P + static_cast<int32_t>(kPageRows) - 1) / static_cast<int32_t>(kPageRows));
        const size_t pt_bytes   = size_t(kNumKvSrcLayers) * kMaxBatch * kMaxPagesPerSeq * sizeof(int32_t);
        const size_t pool_bytes = size_t(std::max<uint32_t>(1u, n_pages)) * kPageRows * kIdxRowBytes;

        id<MTLBuffer> b_pt   = [dev newBufferWithLength:pt_bytes options:opts];
        id<MTLBuffer> b_pool = [dev newBufferWithLength:pool_bytes options:opts];
        id<MTLBuffer> b_sp   = [dev newBufferWithLength:sizeof(BatchedV41StatePool) options:opts];

        auto* pt_ptr   = static_cast<int32_t*>(b_pt.contents);
        auto* pool_ptr = static_cast<uint8_t*>(b_pool.contents);
        std::memset(pool_ptr, 0, pool_bytes);
        for (uint32_t p = 0; p < n_pages; ++p) {
            const uint32_t phys = (n_pages - 1u - p);
            const size_t src_row0 = size_t(p) * kPageRows;
            const size_t rows_here = std::min<size_t>(kPageRows, size_t(P) - src_row0);
            std::memcpy(pool_ptr + size_t(phys) * kPageRows * kIdxRowBytes,
                        linear_keys + src_row0 * kIdxRowBytes,
                        rows_here * kIdxRowBytes);
            for (int32_t b = 0; b < B; ++b) {
                const uint32_t slot = static_cast<uint32_t>((b * 3 + 7) % kMaxBatch);
                const size_t off = (size_t(kv_src_idx) * kMaxBatch + slot) * kMaxPagesPerSeq + p;
                pt_ptr[off] = static_cast<int32_t>(phys);
            }
        }

        std::vector<uint16_t> slots(static_cast<size_t>(B));
        for (int32_t b = 0; b < B; ++b) slots[static_cast<size_t>(b)] = static_cast<uint16_t>((b * 3 + 7) % kMaxBatch);

        BatchedV41StatePool sp_host{};
        sp_host.page_table_ptr        = b_pt.gpuAddress;
        sp_host.idx_page_pool_ptr     = b_pool.gpuAddress;
        sp_host.idx_page_slab_ptrs[0] = b_pool.gpuAddress;
        sp_host.max_batch             = kMaxBatch;
        sp_host.max_pages_per_seq     = kMaxPagesPerSeq;
        sp_host.page_rows             = kPageRows;
        sp_host.idx_row_bytes         = kIdxRowBytes;
        sp_host.idx_slab_shift        = 20u;
        sp_host.idx_slab_mask         = (1u << 20u) - 1u;
        sp_host.n_idx_pages_cap       = std::max<uint32_t>(1u, n_pages);
        std::memcpy(b_sp.contents, &sp_host, sizeof(sp_host));

        const size_t P_st   = (static_cast<size_t>(std::max<int32_t>(1, P)) + 31u) & ~size_t(31u);
        const size_t B_st   = static_cast<size_t>(B);
        const size_t blk_st = (P_st + 7u) >> 3;

        id<MTLBuffer> b_q       = [dev newBufferWithBytes:q_bf16 length:B_st * kIdxHeads * kIdxHeadDim * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_w       = [dev newBufferWithBytes:w_f32 length:B_st * kIdxHeads * sizeof(float) options:opts];
        id<MTLBuffer> b_vis     = [dev newBufferWithBytes:vis_per_req length:B_st * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_slots   = [dev newBufferWithBytes:slots.data() length:B_st * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_sc      = [dev newBufferWithLength:B_st * P_st * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_bm      = [dev newBufferWithLength:B_st * std::max<size_t>(1, blk_st) * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_sh      = [dev newBufferWithLength:B_st * S_K * 256u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_sbh     = [dev newBufferWithLength:B_st * S_K * 256u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_lh      = [dev newBufferWithLength:B_st * m_tgs * 256u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_meta    = [dev newBufferWithLength:B_st * 4u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_lbh     = [dev newBufferWithLength:B_st * m_tgs * 256u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_bmeta   = [dev newBufferWithLength:B_st * 4u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_out     = [dev newBufferWithLength:B_st * kIdxTopK * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_bout    = [dev newBufferWithLength:B_st * kCandTopKBlocks * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_prm     = [dev newBufferWithLength:256u options:opts];

        NSError* ns_err = nil;
        MTL4CommandQueueDescriptor* qd = [[MTL4CommandQueueDescriptor alloc] init];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&ns_err];
        MTL4CommandAllocatorDescriptor* ad = [[MTL4CommandAllocatorDescriptor alloc] init];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:ad error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 20;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];

        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 24;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        id<MTLBuffer> all_bufs[] = {b_pt, b_pool, b_sp, b_q, b_w, b_vis, b_slots, b_sc, b_bm, b_sh, b_sbh, b_lh, b_meta, b_lbh, b_bmeta, b_out, b_bout, b_prm};
        for (id<MTLBuffer> buf : all_bufs) omlx::v41::p5::add_buf_residency(rset, buf);
        [rset commit];
        [q4 addResidencySet:rset];

        omlx::v41::p5::P5DecodeArgs dargs{};
        dargs.q_gpu_addr           = b_q.gpuAddress;
        dargs.keys_gpu_addr        = 0;
        dargs.w_gpu_addr           = b_w.gpuAddress;
        dargs.vis_per_req_addr     = b_vis.gpuAddress;
        dargs.slots_opt_addr       = b_slots.gpuAddress;
        dargs.state_pool_gpu_addr  = b_sp.gpuAddress;
        dargs.scores_u16_addr      = b_sc.gpuAddress;
        dargs.bmax_u16_addr        = b_bm.gpuAddress;
        dargs.split_hist_addr      = b_sh.gpuAddress;
        dargs.split_bhist_addr     = b_sbh.gpuAddress;
        dargs.lo_hists_addr        = b_lh.gpuAddress;
        dargs.meta_addr            = b_meta.gpuAddress;
        dargs.lo_bhists_addr       = b_lbh.gpuAddress;
        dargs.bmeta_addr           = b_bmeta.gpuAddress;
        dargs.shared_kv_arena_addr = 0;
        dargs.out_idx_addr         = b_out.gpuAddress;
        dargs.out_blocks_addr      = b_bout.gpuAddress;
        dargs.param_buf_gpu_addr   = b_prm.gpuAddress;
        dargs.param_buf_cpu_ptr    = b_prm.contents;
        dargs.layer_idx            = static_cast<uint32_t>(layer_idx);
        dargs.B                    = B;
        dargs.P_stride             = static_cast<int32_t>(P_st);
        dargs.ratio                = (kv_src_idx < 3) ? 2 : 1;
        dargs.kv_src_idx           = static_cast<uint32_t>(kv_src_idx);
        dargs.shared_kv            = false;
        dargs.paged                = true;
        dargs.scores_u16_cap_bytes = b_sc.length;

        const auto t0 = std::chrono::steady_clock::now();
        [cb beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp->encode_decode(enc, at, dargs);
        [enc endEncoding];
        [cb endCommandBuffer];

        if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            [q4 removeResidencySet:rset];
            return -1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (elapsed_ms_out) {
            *elapsed_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        std::memcpy(out_idx, b_out.contents, B_st * kIdxTopK * sizeof(int32_t));
        if (do_blocks && out_blocks != nullptr) {
            std::memcpy(out_blocks, b_bout.contents, B_st * kCandTopKBlocks * sizeof(int32_t));
        }
        [q4 removeResidencySet:rset];
        return 0;
    }
}

int32_t v41_p5_gpu_verify_postcand(const char* shader_path,
                                   const uint16_t* q_bf16,
                                   const uint8_t* linear_keys,
                                   const float* w_f32,
                                   const int32_t* block_idx,
                                   const int32_t* starts,
                                   int32_t S,
                                   int32_t P,
                                   int32_t n_blks,
                                   int32_t ratio,
                                   int32_t paged,
                                   int32_t* out_idx,
                                   double* elapsed_ms_out,
                                   char* err_buf,
                                   size_t err_buf_len) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }

        if (n_blks <= 0 || n_blks > static_cast<int32_t>(kCandTopKBlocks)) {
            omlx::v41::p5::write_c_err(
                err_buf, err_buf_len,
                "v41_p5_gpu_verify_post_candidate: n_blks out of bounds [1..kCandTopKBlocks]");
            return -1;
        }
        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        const size_t S_st  = static_cast<size_t>(S);
        const size_t P_st  = static_cast<size_t>(std::max<int32_t>(1, P));
        const size_t nb_st = static_cast<size_t>(std::max<int32_t>(1, n_blks));

        id<MTLBuffer> b_q      = [dev newBufferWithBytes:q_bf16 length:S_st * kIdxHeads * kIdxHeadDim * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_w      = [dev newBufferWithBytes:w_f32 length:S_st * kIdxHeads * sizeof(float) options:opts];
        id<MTLBuffer> b_blks   = [dev newBufferWithBytes:block_idx length:S_st * nb_st * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_starts = starts ? [dev newBufferWithBytes:starts length:S_st * sizeof(int32_t) options:opts] : nil;
        id<MTLBuffer> b_sc     = [dev newBufferWithLength:S_st * nb_st * 8u * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_out    = [dev newBufferWithLength:S_st * kIdxTopK * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_prm    = [dev newBufferWithLength:128u options:opts];

        id<MTLBuffer> b_keys = nil, b_pt = nil, b_pool = nil, b_sp = nil;
        if (paged) {
            const uint32_t n_pages = static_cast<uint32_t>((P + static_cast<int32_t>(kPageRows) - 1) / static_cast<int32_t>(kPageRows));
            const size_t pt_bytes   = size_t(kNumKvSrcLayers) * kMaxBatch * kMaxPagesPerSeq * sizeof(int32_t);
            const size_t pool_bytes = size_t(std::max<uint32_t>(1u, n_pages)) * kPageRows * kIdxRowBytes;
            b_pt   = [dev newBufferWithLength:pt_bytes options:opts];
            b_pool = [dev newBufferWithLength:pool_bytes options:opts];
            b_sp   = [dev newBufferWithLength:sizeof(BatchedV41StatePool) options:opts];

            auto* pt_ptr   = static_cast<int32_t*>(b_pt.contents);
            auto* pool_ptr = static_cast<uint8_t*>(b_pool.contents);
            std::memset(pool_ptr, 0, pool_bytes);
            for (uint32_t p = 0; p < n_pages; ++p) {
                const uint32_t phys = (n_pages - 1u - p);
                const size_t src_row0 = size_t(p) * kPageRows;
                const size_t rows_here = std::min<size_t>(kPageRows, size_t(P) - src_row0);
                std::memcpy(pool_ptr + size_t(phys) * kPageRows * kIdxRowBytes,
                            linear_keys + src_row0 * kIdxRowBytes,
                            rows_here * kIdxRowBytes);
                const size_t off = (size_t(3u) * kMaxBatch + 5u) * kMaxPagesPerSeq + p;
                pt_ptr[off] = static_cast<int32_t>(phys);
            }
            BatchedV41StatePool sp_host{};
            sp_host.page_table_ptr        = b_pt.gpuAddress;
            sp_host.idx_page_pool_ptr     = b_pool.gpuAddress;
            sp_host.idx_page_slab_ptrs[0] = b_pool.gpuAddress;
            sp_host.max_batch             = kMaxBatch;
            sp_host.max_pages_per_seq     = kMaxPagesPerSeq;
            sp_host.page_rows             = kPageRows;
            sp_host.idx_row_bytes         = kIdxRowBytes;
            sp_host.idx_slab_shift        = 20u;
            sp_host.idx_slab_mask         = (1u << 20u) - 1u;
            sp_host.n_idx_pages_cap       = std::max<uint32_t>(1u, n_pages);
            std::memcpy(b_sp.contents, &sp_host, sizeof(sp_host));
        } else {
            b_keys = [dev newBufferWithBytes:linear_keys length:P_st * kIdxRowBytes options:opts];
        }

        NSError* ns_err = nil;
        MTL4CommandQueueDescriptor* qd = [[MTL4CommandQueueDescriptor alloc] init];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&ns_err];
        MTL4CommandAllocatorDescriptor* ad = [[MTL4CommandAllocatorDescriptor alloc] init];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:ad error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 16;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];

        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        id<MTLBuffer> all_bufs[] = {b_q, b_w, b_blks, b_starts, b_sc, b_out, b_prm, b_keys, b_pt, b_pool, b_sp};
        for (id<MTLBuffer> buf : all_bufs) omlx::v41::p5::add_buf_residency(rset, buf);
        [rset commit];
        [q4 addResidencySet:rset];

        omlx::v41::p5::P5PostCandArgs pargs{};
        pargs.q_gpu_addr          = b_q.gpuAddress;
        pargs.keys_gpu_addr       = b_keys ? b_keys.gpuAddress : 0;
        pargs.w_gpu_addr          = b_w.gpuAddress;
        pargs.block_idx_addr      = b_blks.gpuAddress;
        pargs.starts_opt_addr     = b_starts ? b_starts.gpuAddress : 0;
        pargs.slots_opt_addr      = 0;
        pargs.state_pool_gpu_addr = b_sp ? b_sp.gpuAddress : 0;
        pargs.multiseq_gpu_addr   = 0;
        pargs.scores_u16_addr     = b_sc.gpuAddress;
        pargs.out_idx_addr        = b_out.gpuAddress;
        pargs.param_buf_gpu_addr  = b_prm.gpuAddress;
        pargs.param_buf_cpu_ptr   = b_prm.contents;
        pargs.S                   = S;
        pargs.P                   = P;
        pargs.n_blks              = n_blks;
        pargs.before              = P - S;
        pargs.ratio               = ratio;
        pargs.kv_src_idx          = 3u;
        pargs.slot_id             = 5u;
        pargs.paged               = (paged != 0);
        pargs.has_multiseq        = false;

        const auto t0 = std::chrono::steady_clock::now();
        [cb beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp->encode_post_candidate(enc, at, pargs);
        [enc endEncoding];
        [cb endCommandBuffer];

        if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            [q4 removeResidencySet:rset];
            return -1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (elapsed_ms_out) {
            *elapsed_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        std::memcpy(out_idx, b_out.contents, S_st * kIdxTopK * sizeof(int32_t));
        [q4 removeResidencySet:rset];
        return 0;
    }
}

int32_t v41_p5_gpu_verify_prefill_source(const char* shader_path,
                                         const uint16_t* q_bf16,
                                         const uint8_t* linear_keys,
                                         const float* w_f32,
                                         int32_t S,
                                         int32_t P,
                                         int32_t before,
                                         int32_t ratio,
                                         int32_t layer_idx,
                                         int32_t warmup_iters,
                                         int32_t bench_iters,
                                         int32_t* out_idx,
                                         int32_t* out_blocks,
                                         uint32_t* ovf_out,
                                         uint64_t* scratch_bytes_out,
                                         double* median_ms_out,
                                         char* err_buf,
                                         size_t err_buf_len) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }

        const bool do_blocks = omlx::v41::p5::is_candidate_source_layer(static_cast<uint32_t>(layer_idx));
        const uint32_t s_tile = std::min<uint32_t>(
            static_cast<uint32_t>(S),
            omlx::v41::p5::resolve_prefill_s_tile_cap(do_blocks, static_cast<uint32_t>(S)));
        const uint32_t n_tiles_s = static_cast<uint32_t>((S + static_cast<int32_t>(s_tile) - 1) / static_cast<int32_t>(s_tile));

        // Allocate ONE bounded scratch buffer strictly <= 0.8355 GiB (v3 §5.2 compliant!)
        const uint64_t scratch_bytes = omlx::v41::p5::p5_prefill_scratch_bytes(s_tile, do_blocks);
        if (scratch_bytes_out) *scratch_bytes_out = scratch_bytes;

        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b_q       = [dev newBufferWithBytes:q_bf16 length:size_t(S) * kIdxHeads * kIdxHeadDim * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_keys    = [dev newBufferWithBytes:linear_keys length:size_t(P) * kIdxRowBytes options:opts];
        id<MTLBuffer> b_w       = [dev newBufferWithBytes:w_f32 length:size_t(S) * kIdxHeads * sizeof(float) options:opts];
        id<MTLBuffer> b_scratch = [dev newBufferWithLength:scratch_bytes options:opts];
        id<MTLBuffer> b_out     = [dev newBufferWithLength:size_t(S) * kIdxTopK * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_bout    = [dev newBufferWithLength:size_t(do_blocks ? S : 1) * kCandTopKBlocks * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_prm     = [dev newBufferWithLength:size_t(n_tiles_s) * 256u options:opts];

        // Sub-allocate scratch slices (samp_scores aliases gt_ring_i!)
        uint64_t cur = b_scratch.gpuAddress;
        const uint64_t gt_ring_i_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillGtCap * 4ULL, 128ULL);
        const uint64_t gt_ring_k_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillGtCap * 2ULL, 128ULL);
        const uint64_t eq_ring_i_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillEqCap * 4ULL, 128ULL);
        const uint64_t gt_cnt_addr    = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(omlx::v41::p5::kP5PrefillSK) * s_tile * 4ULL, 128ULL);
        const uint64_t eq_cnt_addr    = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(omlx::v41::p5::kP5PrefillSK) * s_tile * 4ULL, 128ULL);
        const uint64_t tau_addr       = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * 2ULL, 128ULL);
        const uint64_t ovf_off        = cur - b_scratch.gpuAddress;
        const uint64_t ovf_flag_addr  = cur; cur = omlx::v41::p5::align_up(cur + 128ULL, 128ULL);

        uint64_t bgt_ring_i_addr = cur, bgt_ring_k_addr = cur, beq_ring_i_addr = cur;
        uint64_t bgt_cnt_addr = cur, beq_cnt_addr = cur, tau_blk_addr = cur;
        if (do_blocks) {
            bgt_ring_i_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillBgtCap * 4ULL, 128ULL);
            bgt_ring_k_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillBgtCap * 2ULL, 128ULL);
            beq_ring_i_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillBeqCap * 4ULL, 128ULL);
            bgt_cnt_addr    = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(omlx::v41::p5::kP5PrefillSK) * s_tile * 4ULL, 128ULL);
            beq_cnt_addr    = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(omlx::v41::p5::kP5PrefillSK) * s_tile * 4ULL, 128ULL);
            tau_blk_addr    = cur;
        }

        NSError* ns_err = nil;
        MTL4CommandQueueDescriptor* qd = [[MTL4CommandQueueDescriptor alloc] init];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&ns_err];
        MTL4CommandAllocatorDescriptor* ad = [[MTL4CommandAllocatorDescriptor alloc] init];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:ad error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 24;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];

        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        id<MTLBuffer> all_bufs[] = {b_q, b_keys, b_w, b_scratch, b_out, b_bout, b_prm};
        for (id<MTLBuffer> buf : all_bufs) omlx::v41::p5::add_buf_residency(rset, buf);
        [rset commit];
        [q4 addResidencySet:rset];

        omlx::v41::p5::P5PrefillSourceArgs pargs{};
        pargs.q_gpu_addr          = b_q.gpuAddress;
        pargs.keys_gpu_addr       = b_keys.gpuAddress;
        pargs.w_gpu_addr          = b_w.gpuAddress;
        pargs.state_pool_gpu_addr = 0;
        pargs.multiseq_gpu_addr   = 0;
        pargs.multiseq_cpu_ptr    = nullptr;
        pargs.samp_scores_addr    = 0; // aliases gt_ring_i_addr!
        pargs.samp_bmax_addr      = 0; // aliases bgt_ring_i_addr!
        pargs.tau_addr            = tau_addr;
        pargs.tau_blk_addr        = tau_blk_addr;
        pargs.gt_ring_k_addr      = gt_ring_k_addr;
        pargs.gt_ring_i_addr      = gt_ring_i_addr;
        pargs.eq_ring_i_addr      = eq_ring_i_addr;
        pargs.gt_cnt_addr         = gt_cnt_addr;
        pargs.eq_cnt_addr         = eq_cnt_addr;
        pargs.ovf_flag_addr       = ovf_flag_addr;
        pargs.bgt_ring_k_addr     = bgt_ring_k_addr;
        pargs.bgt_ring_i_addr     = bgt_ring_i_addr;
        pargs.beq_ring_i_addr     = beq_ring_i_addr;
        pargs.bgt_cnt_addr        = bgt_cnt_addr;
        pargs.beq_cnt_addr        = beq_cnt_addr;
        pargs.out_idx_addr        = b_out.gpuAddress;
        pargs.out_blocks_addr     = b_bout.gpuAddress;
        pargs.param_buf_gpu_addr  = b_prm.gpuAddress;
        pargs.param_buf_cpu_ptr   = b_prm.contents;
        pargs.layer_idx           = static_cast<uint32_t>(layer_idx);
        pargs.S                   = S;
        pargs.P                   = P;
        pargs.before              = before;
        pargs.ratio               = ratio;
        pargs.s_tile_cap          = static_cast<int32_t>(s_tile);
        pargs.kv_src_idx          = 3u;
        pargs.slot_id             = 0u;
        pargs.paged               = false;
        pargs.has_multiseq        = false;

        auto run_once = [&](double* ms_out) -> bool {
            [alloc reset];
            const auto t0 = std::chrono::steady_clock::now();
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp->encode_prefill_source(enc, at, pargs);
            [enc endEncoding];
            [cb endCommandBuffer];
            if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) return false;
            const auto t1 = std::chrono::steady_clock::now();
            if (ms_out) *ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return true;
        };

        for (int32_t i = 0; i < warmup_iters; ++i) {
            if (!run_once(nullptr)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
        }
        std::vector<double> times;
        const int32_t n_it = std::max<int32_t>(1, bench_iters);
        for (int32_t i = 0; i < n_it; ++i) {
            double ms = 0.0;
            if (!run_once(&ms)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        if (median_ms_out) *median_ms_out = times[times.size() / 2];

        const auto* ovf_ptr = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(b_scratch.contents) + ovf_off);
        const uint32_t max_ovf = ovf_ptr[0];
        if (ovf_out) *ovf_out = max_ovf;
        if (max_ovf != 0u) {
            // DEV-03 exact overflow retry/fallback: never return truncated output!
            std::vector<int32_t> vis_rows(static_cast<size_t>(S));
            for (int32_t s = 0; s < S; ++s) {
                const int32_t qp = before + s;
                vis_rows[static_cast<size_t>(s)] = (qp >= 0 && ratio > 0) ? std::min<int32_t>(P, (qp + 1) / ratio) : 0;
            }
            if (!omlx::v41::p5::run_exact_fullscan_fallback(
                    dev, disp, q4, alloc, cb, at, b_q, b_keys, b_w, nil,
                    vis_rows, {}, P, ratio, 3u, static_cast<uint32_t>(layer_idx),
                    false, b_out, b_bout, &err)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
        }
        if (out_idx) std::memcpy(out_idx, b_out.contents, size_t(S) * kIdxTopK * sizeof(int32_t));
        if (do_blocks && out_blocks) std::memcpy(out_blocks, b_bout.contents, size_t(S) * kCandTopKBlocks * sizeof(int32_t));

        [q4 removeResidencySet:rset];
        return 0;
    }
}

int32_t v41_p5_gpu_verify_multiseq_prefill(const char* shader_path,
                                           const uint16_t* q_bf16,
                                           const uint8_t* per_seq_keys,
                                           const float* w_f32,
                                           const int32_t* seq_lens,
                                           const int32_t* seq_start_pos,
                                           const uint16_t* slot_ids,
                                           int32_t num_seqs,
                                           int32_t max_P_seq,
                                           int32_t ratio,
                                           int32_t layer_idx,
                                           int32_t* out_idx,
                                           int32_t* out_blocks,
                                           uint32_t* ovf_out,
                                           uint64_t* scratch_bytes_out,
                                           char* err_buf,
                                           size_t err_buf_len) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        if (num_seqs <= 0 || num_seqs > static_cast<int32_t>(kMaxBatch)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "num_seqs out of [1, 256] range");
            return -1;
        }

        const bool do_blocks = omlx::v41::p5::is_candidate_source_layer(static_cast<uint32_t>(layer_idx));
        const uint32_t kv_src_idx = (ratio == 1) ? 3u : 2u;

        // Build canonical MultiSeqMeta (v41_metal41_abi.h)
        MultiSeqMeta ms{};
        ms.num_seqs = static_cast<uint32_t>(num_seqs);
        uint32_t total_tok = 0u;
        std::vector<uint32_t> seq_pages(static_cast<size_t>(num_seqs), 0u);
        uint32_t total_pages = 0u;
        for (int32_t r = 0; r < num_seqs; ++r) {
            ms.slot_id[r]       = slot_ids[r];
            ms.seq_offset[r]    = total_tok;
            ms.seq_len[r]       = static_cast<uint32_t>(seq_lens[r]);
            ms.seq_start_pos[r] = seq_start_pos[r];
            for (int32_t t = 0; t < seq_lens[r]; ++t) {
                ms.seq_id[total_tok]     = static_cast<uint16_t>(r);
                ms.tok_in_seq[total_tok] = static_cast<uint16_t>(t);
                ++total_tok;
            }
            const int32_t end_pos = seq_start_pos[r] + seq_lens[r] - 1;
            const int32_t P_seq   = (end_pos >= 0 && ratio > 0) ? std::min<int32_t>(max_P_seq, (end_pos + 1) / ratio) : 0;
            const uint32_t np     = static_cast<uint32_t>((P_seq + static_cast<int32_t>(kPageRows) - 1) / static_cast<int32_t>(kPageRows));
            seq_pages[static_cast<size_t>(r)] = np;
            total_pages += np;
        }
        ms.total_tokens = total_tok;
        ms.chunk_cap    = kDefaultPrefillChunk;

        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        const size_t pt_bytes   = size_t(kNumKvSrcLayers) * kMaxBatch * kMaxPagesPerSeq * sizeof(int32_t);
        const size_t pool_bytes = size_t(std::max<uint32_t>(1u, total_pages)) * kPageRows * kIdxRowBytes;

        id<MTLBuffer> b_pt   = [dev newBufferWithLength:pt_bytes options:opts];
        id<MTLBuffer> b_pool = [dev newBufferWithLength:pool_bytes options:opts];
        id<MTLBuffer> b_sp   = [dev newBufferWithLength:sizeof(BatchedV41StatePool) options:opts];
        id<MTLBuffer> b_ms   = [dev newBufferWithBytes:&ms length:sizeof(MultiSeqMeta) options:opts];

        // Place every sequence's actual visible pages into DISJOINT, permuted physical pages under its own slot_id!
        auto* pt_ptr   = static_cast<int32_t*>(b_pt.contents);
        auto* pool_ptr = static_cast<uint8_t*>(b_pool.contents);
        std::memset(pool_ptr, 0, pool_bytes);
        uint32_t page_cursor = 0u;
        for (int32_t r = 0; r < num_seqs; ++r) {
            const uint8_t* src_seq = per_seq_keys + size_t(r) * size_t(max_P_seq) * kIdxRowBytes;
            const uint32_t slot    = slot_ids[r];
            const uint32_t np      = seq_pages[static_cast<size_t>(r)];
            const int32_t end_pos  = seq_start_pos[r] + seq_lens[r] - 1;
            const int32_t P_seq    = (end_pos >= 0 && ratio > 0) ? std::min<int32_t>(max_P_seq, (end_pos + 1) / ratio) : 0;
            for (uint32_t p = 0; p < np; ++p) {
                const uint32_t phys = (total_pages - 1u) - page_cursor++;
                const size_t row0   = size_t(p) * kPageRows;
                const size_t n_rows = std::min<size_t>(kPageRows, size_t(P_seq) - row0);
                std::memcpy(pool_ptr + size_t(phys) * kPageRows * kIdxRowBytes,
                            src_seq + row0 * kIdxRowBytes,
                            n_rows * kIdxRowBytes);
                const size_t pt_off = (size_t(kv_src_idx) * kMaxBatch + slot) * kMaxPagesPerSeq + p;
                pt_ptr[pt_off] = static_cast<int32_t>(phys);
            }
        }

        BatchedV41StatePool sp_host{};
        sp_host.page_table_ptr        = b_pt.gpuAddress;
        sp_host.idx_page_pool_ptr     = b_pool.gpuAddress;
        sp_host.idx_page_slab_ptrs[0] = b_pool.gpuAddress;
        sp_host.max_batch             = kMaxBatch;
        sp_host.max_pages_per_seq     = kMaxPagesPerSeq;
        sp_host.page_rows             = kPageRows;
        sp_host.idx_row_bytes         = kIdxRowBytes;
        sp_host.idx_slab_shift        = 20u;
        sp_host.idx_slab_mask         = (1u << 20u) - 1u;
        sp_host.n_idx_pages_cap       = std::max<uint32_t>(1u, total_pages);
        std::memcpy(b_sp.contents, &sp_host, sizeof(sp_host));

        // DEV-03: Enforce s_tile_cap bounded scratch (<= 0.758 GiB L20 / <= 0.835 GiB non-L20 << 0.947 GiB v3 §5.2!)
        const uint32_t s_tile = std::min<uint32_t>(
            total_tok, omlx::v41::p5::resolve_prefill_s_tile_cap(do_blocks, total_tok));
        const uint32_t n_qtiles = omlx::v41::p5::count_multiseq_qtiles(&ms);
        const uint64_t scratch_bytes = omlx::v41::p5::p5_prefill_scratch_bytes(s_tile, do_blocks);
        if (scratch_bytes_out) *scratch_bytes_out = scratch_bytes;

        id<MTLBuffer> b_q       = [dev newBufferWithBytes:q_bf16 length:size_t(total_tok) * kIdxHeads * kIdxHeadDim * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_w       = [dev newBufferWithBytes:w_f32 length:size_t(total_tok) * kIdxHeads * sizeof(float) options:opts];
        id<MTLBuffer> b_scratch = [dev newBufferWithLength:scratch_bytes options:opts];
        id<MTLBuffer> b_out     = [dev newBufferWithLength:size_t(total_tok) * kIdxTopK * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_bout    = [dev newBufferWithLength:size_t(do_blocks ? total_tok : 1u) * kCandTopKBlocks * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_prm     = [dev newBufferWithLength:size_t(std::max<uint32_t>(1u, n_qtiles)) * 256u options:opts];

        uint64_t cur = b_scratch.gpuAddress;
        const uint64_t gt_ring_i_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillGtCap * 4ULL, 128ULL);
        const uint64_t gt_ring_k_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillGtCap * 2ULL, 128ULL);
        const uint64_t eq_ring_i_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillEqCap * 4ULL, 128ULL);
        const uint64_t gt_cnt_addr    = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(omlx::v41::p5::kP5PrefillSK) * s_tile * 4ULL, 128ULL);
        const uint64_t eq_cnt_addr    = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(omlx::v41::p5::kP5PrefillSK) * s_tile * 4ULL, 128ULL);
        const uint64_t tau_addr       = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * 2ULL, 128ULL);
        const uint64_t ovf_off        = cur - b_scratch.gpuAddress;
        const uint64_t ovf_flag_addr  = cur; cur = omlx::v41::p5::align_up(cur + 128ULL, 128ULL);

        uint64_t bgt_ring_i_addr = cur, bgt_ring_k_addr = cur, beq_ring_i_addr = cur;
        uint64_t bgt_cnt_addr = cur, beq_cnt_addr = cur, tau_blk_addr = cur;
        if (do_blocks) {
            bgt_ring_i_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillBgtCap * 4ULL, 128ULL);
            bgt_ring_k_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillBgtCap * 2ULL, 128ULL);
            beq_ring_i_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(s_tile) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillBeqCap * 4ULL, 128ULL);
            bgt_cnt_addr    = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(omlx::v41::p5::kP5PrefillSK) * s_tile * 4ULL, 128ULL);
            beq_cnt_addr    = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(omlx::v41::p5::kP5PrefillSK) * s_tile * 4ULL, 128ULL);
            tau_blk_addr    = cur;
        }

        NSError* ns_err = nil;
        MTL4CommandQueueDescriptor* qd = [[MTL4CommandQueueDescriptor alloc] init];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&ns_err];
        MTL4CommandAllocatorDescriptor* ad = [[MTL4CommandAllocatorDescriptor alloc] init];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:ad error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 24;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];

        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        id<MTLBuffer> all_bufs[] = {b_pt, b_pool, b_sp, b_ms, b_q, b_w, b_scratch, b_out, b_bout, b_prm};
        for (id<MTLBuffer> buf : all_bufs) omlx::v41::p5::add_buf_residency(rset, buf);
        [rset commit];
        [q4 addResidencySet:rset];

        omlx::v41::p5::P5PrefillSourceArgs pargs{};
        pargs.q_gpu_addr          = b_q.gpuAddress;
        pargs.keys_gpu_addr       = 0;
        pargs.w_gpu_addr          = b_w.gpuAddress;
        pargs.state_pool_gpu_addr = b_sp.gpuAddress;
        pargs.multiseq_gpu_addr   = b_ms.gpuAddress;
        pargs.multiseq_cpu_ptr    = &ms;
        pargs.samp_scores_addr    = 0;
        pargs.samp_bmax_addr      = 0;
        pargs.tau_addr            = tau_addr;
        pargs.tau_blk_addr        = tau_blk_addr;
        pargs.gt_ring_k_addr      = gt_ring_k_addr;
        pargs.gt_ring_i_addr      = gt_ring_i_addr;
        pargs.eq_ring_i_addr      = eq_ring_i_addr;
        pargs.gt_cnt_addr         = gt_cnt_addr;
        pargs.eq_cnt_addr         = eq_cnt_addr;
        pargs.ovf_flag_addr       = ovf_flag_addr;
        pargs.bgt_ring_k_addr     = bgt_ring_k_addr;
        pargs.bgt_ring_i_addr     = bgt_ring_i_addr;
        pargs.beq_ring_i_addr     = beq_ring_i_addr;
        pargs.bgt_cnt_addr        = bgt_cnt_addr;
        pargs.beq_cnt_addr        = beq_cnt_addr;
        pargs.out_idx_addr        = b_out.gpuAddress;
        pargs.out_blocks_addr     = b_bout.gpuAddress;
        pargs.param_buf_gpu_addr  = b_prm.gpuAddress;
        pargs.param_buf_cpu_ptr   = b_prm.contents;
        pargs.layer_idx           = static_cast<uint32_t>(layer_idx);
        pargs.S                   = static_cast<int32_t>(total_tok);
        pargs.P                   = max_P_seq;
        pargs.before              = 0;
        pargs.ratio               = ratio;
        pargs.s_tile_cap          = static_cast<int32_t>(s_tile);
        pargs.kv_src_idx          = kv_src_idx;
        pargs.slot_id             = 0u;
        pargs.paged               = true;
        pargs.has_multiseq        = true;

        [cb beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp->encode_prefill_source(enc, at, pargs);
        [enc endEncoding];
        [cb endCommandBuffer];

        if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            [q4 removeResidencySet:rset];
            return -1;
        }

        const auto* ovf_ptr = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(b_scratch.contents) + ovf_off);
        const uint32_t max_ovf = ovf_ptr[0];
        if (ovf_out) *ovf_out = max_ovf;
        if (max_ovf != 0u) {
            std::vector<int32_t> vis_rows(total_tok);
            std::vector<uint16_t> slot_rows(total_tok);
            for (uint32_t s = 0; s < total_tok; ++s) {
                const uint32_t sid = ms.seq_id[s];
                const int32_t qp   = ms.seq_start_pos[sid] + int32_t(ms.tok_in_seq[s]);
                vis_rows[s]        = (qp >= 0 && ratio > 0) ? std::min<int32_t>(max_P_seq, (qp + 1) / ratio) : 0;
                slot_rows[s]       = ms.slot_id[sid];
            }
            if (!omlx::v41::p5::run_exact_fullscan_fallback(
                    dev, disp, q4, alloc, cb, at, b_q, nil, b_w, b_sp,
                    vis_rows, slot_rows, max_P_seq, ratio, kv_src_idx,
                    static_cast<uint32_t>(layer_idx), true, b_out, b_bout, &err)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
        }
        if (out_idx) std::memcpy(out_idx, b_out.contents, size_t(total_tok) * kIdxTopK * sizeof(int32_t));
        if (do_blocks && out_blocks) std::memcpy(out_blocks, b_bout.contents, size_t(total_tok) * kCandTopKBlocks * sizeof(int32_t));

        [q4 removeResidencySet:rset];
        return 0;
    }
}

int32_t v41_p5_gpu_bench_decode_8l_1m(const char* shader_path,
                                      const uint16_t* q_8l_bf16,
                                      const uint8_t* keys_r2_3l,
                                      const uint8_t* keys_l20,
                                      const float* w_8l_f32,
                                      int32_t warmup_iters,
                                      int32_t bench_iters,
                                      int32_t* out_idx_8l,
                                      int32_t* out_blocks_l20,
                                      double* median_8l_ms_out,
                                      double* min_8l_ms_out,
                                      char* err_buf,
                                      size_t err_buf_len) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }

        // REAL 8-LAYER B=1 @ 1M (L2, L8, L14 @ 524,288 ratio=2; L20 @ 1,048,576 ratio=1 + blocks; L24, L28, L32, L36 post-cand!)
        constexpr int32_t P_r2 = 524288;
        constexpr int32_t P_r1 = 1048576;
        constexpr uint32_t S_K = omlx::v41::p5::kP5DecodeB1SK;      // 320
        constexpr uint32_t mTG = omlx::v41::p5::kP5DecodeB1MergeTGs; // 80
        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;

        id<MTLBuffer> b_q       = [dev newBufferWithBytes:q_8l_bf16 length:8u * kIdxHeads * kIdxHeadDim * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_w       = [dev newBufferWithBytes:w_8l_f32 length:8u * kIdxHeads * sizeof(float) options:opts];
        id<MTLBuffer> b_kr2     = [dev newBufferWithBytes:keys_r2_3l length:3u * size_t(P_r2) * kIdxRowBytes options:opts];
        id<MTLBuffer> b_kl20    = [dev newBufferWithBytes:keys_l20 length:size_t(P_r1) * kIdxRowBytes options:opts];
        const int32_t vis_r2_v  = P_r2;
        const int32_t vis_r1_v  = P_r1;
        const int32_t start_1m  = P_r1 - 1;
        id<MTLBuffer> b_vis_r2  = [dev newBufferWithBytes:&vis_r2_v length:sizeof(int32_t) options:opts];
        id<MTLBuffer> b_vis_r1  = [dev newBufferWithBytes:&vis_r1_v length:sizeof(int32_t) options:opts];
        id<MTLBuffer> b_st_1m   = [dev newBufferWithBytes:&start_1m length:sizeof(int32_t) options:opts];
        id<MTLBuffer> b_sc      = [dev newBufferWithLength:size_t(P_r1) * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_bm      = [dev newBufferWithLength:size_t(P_r1 / 8) * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_sh      = [dev newBufferWithLength:size_t(S_K) * 256u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_sbh     = [dev newBufferWithLength:size_t(S_K) * 256u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_lh      = [dev newBufferWithLength:size_t(mTG) * 256u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_meta    = [dev newBufferWithLength:4u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_lbh     = [dev newBufferWithLength:size_t(mTG) * 256u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_bmeta   = [dev newBufferWithLength:4u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_pc_sc   = [dev newBufferWithLength:size_t(kCandTopKBlocks) * 8u * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_out_8l  = [dev newBufferWithLength:8u * kIdxTopK * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_blks    = [dev newBufferWithLength:kCandTopKBlocks * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_prm     = [dev newBufferWithLength:8u * 256u options:opts];

        NSError* ns_err = nil;
        MTL4CommandQueueDescriptor* qd = [[MTL4CommandQueueDescriptor alloc] init];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&ns_err];
        MTL4CommandAllocatorDescriptor* ad = [[MTL4CommandAllocatorDescriptor alloc] init];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:ad error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 20;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];

        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 24;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        id<MTLBuffer> all_bufs[] = {b_q, b_w, b_kr2, b_kl20, b_vis_r2, b_vis_r1, b_st_1m, b_sc, b_bm, b_sh, b_sbh, b_lh, b_meta, b_lbh, b_bmeta, b_pc_sc, b_out_8l, b_blks, b_prm};
        for (id<MTLBuffer> buf : all_bufs) omlx::v41::p5::add_buf_residency(rset, buf);
        [rset commit];
        [q4 addResidencySet:rset];

        constexpr uint32_t layer_ids[8] = {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u};

        auto encode_one_8l_pass = [&](id<MTL4ComputeCommandEncoder> enc, bool need_leading_barrier) {
            // Layers 0..3: L2, L8, L14 (ratio=2, 524,288 keys each) + L20 (ratio=1, 1,048,576 keys + 2048 blocks!)
            for (int li = 0; li < 4; ++li) {
                if (li > 0 || need_leading_barrier) {
                    [enc barrierAfterEncoderStages:MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                }
                const bool is_l20 = (li == 3);
                omlx::v41::p5::P5DecodeArgs da{};
                da.q_gpu_addr          = b_q.gpuAddress + uint64_t(li) * kIdxHeads * kIdxHeadDim * sizeof(uint16_t);
                da.keys_gpu_addr       = is_l20 ? b_kl20.gpuAddress : (b_kr2.gpuAddress + uint64_t(li) * uint64_t(P_r2) * kIdxRowBytes);
                da.w_gpu_addr          = b_w.gpuAddress + uint64_t(li) * kIdxHeads * sizeof(float);
                da.vis_per_req_addr    = is_l20 ? b_vis_r1.gpuAddress : b_vis_r2.gpuAddress;
                da.scores_u16_addr     = b_sc.gpuAddress;
                da.bmax_u16_addr       = b_bm.gpuAddress;
                da.split_hist_addr     = b_sh.gpuAddress;
                da.split_bhist_addr    = b_sbh.gpuAddress;
                da.lo_hists_addr       = b_lh.gpuAddress;
                da.meta_addr           = b_meta.gpuAddress;
                da.lo_bhists_addr      = b_lbh.gpuAddress;
                da.bmeta_addr          = b_bmeta.gpuAddress;
                da.out_idx_addr        = b_out_8l.gpuAddress + uint64_t(li) * kIdxTopK * sizeof(int32_t);
                da.out_blocks_addr     = b_blks.gpuAddress;
                da.param_buf_gpu_addr  = b_prm.gpuAddress + uint64_t(li) * 256ULL;
                da.param_buf_cpu_ptr   = static_cast<uint8_t*>(b_prm.contents) + uint64_t(li) * 256ULL;
                da.layer_idx           = layer_ids[li];
                da.B                   = 1;
                da.P_stride            = is_l20 ? P_r1 : P_r2;
                da.ratio               = is_l20 ? 1 : 2;
                da.kv_src_idx          = static_cast<uint32_t>(li);
                da.shared_kv           = true;
                da.paged               = false;
                disp->encode_decode(enc, at, da);
            }

            // Layers 4..7: L24, L28, L32, L36 Post-Candidate (direct 544 B bursts reading L20's out_blocks[2048]!)
            for (int li = 4; li < 8; ++li) {
                [enc barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
                omlx::v41::p5::P5PostCandArgs pa{};
                pa.q_gpu_addr         = b_q.gpuAddress + uint64_t(li) * kIdxHeads * kIdxHeadDim * sizeof(uint16_t);
                pa.keys_gpu_addr      = b_kl20.gpuAddress;
                pa.w_gpu_addr         = b_w.gpuAddress + uint64_t(li) * kIdxHeads * sizeof(float);
                pa.block_idx_addr     = b_blks.gpuAddress;
                pa.starts_opt_addr    = b_st_1m.gpuAddress;
                pa.scores_u16_addr    = b_pc_sc.gpuAddress;
                pa.out_idx_addr       = b_out_8l.gpuAddress + uint64_t(li) * kIdxTopK * sizeof(int32_t);
                pa.param_buf_gpu_addr = b_prm.gpuAddress + uint64_t(li) * 256ULL;
                pa.param_buf_cpu_ptr  = static_cast<uint8_t*>(b_prm.contents) + uint64_t(li) * 256ULL;
                pa.S                  = 1;
                pa.P                  = P_r1;
                pa.n_blks             = static_cast<int32_t>(kCandTopKBlocks);
                pa.before             = P_r1 - 1;
                pa.ratio              = 1;
                pa.kv_src_idx         = 3u;
                pa.slot_id            = 0u;
                pa.paged              = false;
                pa.has_multiseq       = false;
                disp->encode_post_candidate(enc, at, pa);
            }
        };

        auto run_8l_batch = [&](int32_t reps_in_cb, double* ms_per_8l_out) -> bool {
            [alloc reset];
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int32_t r = 0; r < reps_in_cb; ++r) {
                encode_one_8l_pass(enc, r > 0);
            }
            [enc endEncoding];
            [cb endCommandBuffer];
            const auto t0 = std::chrono::steady_clock::now();
            if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) return false;
            const auto t1 = std::chrono::steady_clock::now();
            if (ms_per_8l_out) {
                *ms_per_8l_out = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(reps_in_cb);
            }
            return true;
        };

        // Ramp GPU P-state clocks cleanly before measuring cold-DRAM 8L
        for (int32_t i = 0; i < std::max<int32_t>(warmup_iters, 4); ++i) {
            if (!run_8l_batch(4, nullptr)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
        }
        std::vector<double> times;
        const int32_t n_it = std::max<int32_t>(1, bench_iters);
        // Each CB executes 4 back-to-back full 8-layer passes (4 x 178.3 MB = 713 MB cold DRAM!),
        // eliminating CPU wakeup jitter while guaranteeing true cold-DRAM reads on every single pass.
        for (int32_t i = 0; i < n_it; ++i) {
            double ms = 0.0;
            if (!run_8l_batch(4, &ms)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        if (median_8l_ms_out) *median_8l_ms_out = times[times.size() / 2];
        if (min_8l_ms_out)    *min_8l_ms_out    = times[0];
        if (out_idx_8l)       std::memcpy(out_idx_8l, b_out_8l.contents, 8u * kIdxTopK * sizeof(int32_t));
        if (out_blocks_l20)   std::memcpy(out_blocks_l20, b_blks.contents, kCandTopKBlocks * sizeof(int32_t));

        [q4 removeResidencySet:rset];
        return 0;
    }
}

int32_t v41_p5_gpu_bench_prefill_8l_4k_1m(const char* shader_path,
                                          const uint16_t* q_src_bf16,
                                          const uint8_t* keys_r2_3l,
                                          const uint8_t* keys_l20,
                                          const float* w_src_f32,
                                          int32_t S,
                                          int32_t P_r2,
                                          int32_t P_l20,
                                          int32_t before_r2,
                                          int32_t before_l20,
                                          int32_t warmup_iters,
                                          int32_t bench_iters,
                                          int32_t* out_idx_8l,
                                          int32_t* out_blocks_l20,
                                          uint32_t* ovf_out,
                                          uint64_t* scratch_bytes_out,
                                          double* median_8l_ms_out,
                                          double* min_8l_ms_out,
                                          char* err_buf,
                                          size_t err_buf_len) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }

        const uint32_t s_tile_nb = std::min<uint32_t>(
            static_cast<uint32_t>(S),
            omlx::v41::p5::resolve_prefill_s_tile_cap(false, static_cast<uint32_t>(S)));
        const uint32_t s_tile_bl = std::min<uint32_t>(
            static_cast<uint32_t>(S),
            omlx::v41::p5::resolve_prefill_s_tile_cap(true, static_cast<uint32_t>(S)));
        const uint64_t sc_nb     = omlx::v41::p5::p5_prefill_scratch_bytes(s_tile_nb, false);
        const uint64_t sc_bl     = omlx::v41::p5::p5_prefill_scratch_bytes(s_tile_bl, true);
        const uint64_t sc_pc_raw = uint64_t(S) * kCandTopKBlocks * 8ULL * sizeof(uint16_t);
        const uint64_t sc_pc     = std::min<uint64_t>(sc_pc_raw, omlx::v41::p5::kP5VerifyScoresMaxBytes);
        const uint64_t scratch_bytes = std::max<uint64_t>(std::max<uint64_t>(sc_nb, sc_bl), sc_pc);
        if (scratch_bytes_out) *scratch_bytes_out = scratch_bytes;

        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b_q       = [dev newBufferWithBytes:q_src_bf16 length:size_t(S) * kIdxHeads * kIdxHeadDim * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_w       = [dev newBufferWithBytes:w_src_f32 length:size_t(S) * kIdxHeads * sizeof(float) options:opts];
        id<MTLBuffer> b_kr2     = [dev newBufferWithBytes:keys_r2_3l length:3u * size_t(P_r2) * kIdxRowBytes options:opts];
        id<MTLBuffer> b_kl20    = [dev newBufferWithBytes:keys_l20 length:size_t(P_l20) * kIdxRowBytes options:opts];
        id<MTLBuffer> b_scratch = [dev newBufferWithLength:scratch_bytes options:opts];
        id<MTLBuffer> b_ovf     = [dev newBufferWithLength:4u * 128u options:opts]; // 4 separate sticky atomic slots (L2, L8, L14, L20)
        id<MTLBuffer> b_out_8l  = [dev newBufferWithLength:8u * size_t(S) * kIdxTopK * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_blks    = [dev newBufferWithLength:size_t(S) * kCandTopKBlocks * sizeof(int32_t) options:opts];

        const uint32_t chunks_nb = static_cast<uint32_t>((S + static_cast<int32_t>(s_tile_nb) - 1) / static_cast<int32_t>(s_tile_nb));
        const uint32_t chunks_bl = static_cast<uint32_t>((S + static_cast<int32_t>(s_tile_bl) - 1) / static_cast<int32_t>(s_tile_bl));
        const uint32_t s_pc_max  = std::max<uint32_t>(1u, static_cast<uint32_t>(sc_pc / (uint64_t(kCandTopKBlocks) * 16ULL)));
        const uint32_t chunks_pc = static_cast<uint32_t>((uint32_t(S) + s_pc_max - 1u) / s_pc_max);
        const uint32_t total_prm_slots = 3u * chunks_nb + chunks_bl + 4u * chunks_pc;
        id<MTLBuffer> b_prm = [dev newBufferWithLength:size_t(total_prm_slots) * 256u options:opts];

        NSError* ns_err = nil;
        MTL4CommandQueueDescriptor* qd = [[MTL4CommandQueueDescriptor alloc] init];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&ns_err];
        MTL4CommandAllocatorDescriptor* ad = [[MTL4CommandAllocatorDescriptor alloc] init];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:ad error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 24;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];

        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        id<MTLBuffer> all_bufs[] = {b_q, b_w, b_kr2, b_kl20, b_scratch, b_ovf, b_out_8l, b_blks, b_prm};
        for (id<MTLBuffer> buf : all_bufs) omlx::v41::p5::add_buf_residency(rset, buf);
        [rset commit];
        [q4 addResidencySet:rset];

        auto carve_prefill_args = [&](omlx::v41::p5::P5PrefillSourceArgs& pa, uint32_t st, bool do_bl, uint32_t ovf_slot) {
            uint64_t cur = b_scratch.gpuAddress;
            pa.gt_ring_i_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(st) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillGtCap * 4ULL, 128ULL);
            pa.gt_ring_k_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(st) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillGtCap * 2ULL, 128ULL);
            pa.eq_ring_i_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(st) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillEqCap * 4ULL, 128ULL);
            pa.gt_cnt_addr    = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(omlx::v41::p5::kP5PrefillSK) * st * 4ULL, 128ULL);
            pa.eq_cnt_addr    = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(omlx::v41::p5::kP5PrefillSK) * st * 4ULL, 128ULL);
            pa.tau_addr       = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(st) * 2ULL, 128ULL);
            pa.ovf_flag_addr  = b_ovf.gpuAddress + uint64_t(ovf_slot) * 128ULL;
            if (do_bl) {
                pa.bgt_ring_i_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(st) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillBgtCap * 4ULL, 128ULL);
                pa.bgt_ring_k_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(st) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillBgtCap * 2ULL, 128ULL);
                pa.beq_ring_i_addr = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(st) * omlx::v41::p5::kP5PrefillSK * omlx::v41::p5::kP5PrefillBeqCap * 4ULL, 128ULL);
                pa.bgt_cnt_addr    = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(omlx::v41::p5::kP5PrefillSK) * st * 4ULL, 128ULL);
                pa.beq_cnt_addr    = cur; cur = omlx::v41::p5::align_up(cur + uint64_t(omlx::v41::p5::kP5PrefillSK) * st * 4ULL, 128ULL);
                pa.tau_blk_addr    = cur;
            }
        };

        constexpr uint32_t src_layers[4] = {2u, 8u, 14u, 20u};

        auto run_once = [&](double* ms_out) -> bool {
            [alloc reset];
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];

            uint32_t prm_cursor = 0u;
            // Source layers: L2, L8, L14 (ratio=2, P_r2) + L20 (ratio=1, P_l20 + 2048 blocks!)
            for (int li = 0; li < 4; ++li) {
                if (li > 0) {
                    [enc barrierAfterEncoderStages:MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                }
                const bool is_l20 = (li == 3);
                const uint32_t st = is_l20 ? s_tile_bl : s_tile_nb;
                omlx::v41::p5::P5PrefillSourceArgs pa{};
                carve_prefill_args(pa, st, is_l20, static_cast<uint32_t>(li));
                pa.q_gpu_addr         = b_q.gpuAddress;
                pa.keys_gpu_addr      = is_l20 ? b_kl20.gpuAddress : (b_kr2.gpuAddress + uint64_t(li) * uint64_t(P_r2) * kIdxRowBytes);
                pa.w_gpu_addr         = b_w.gpuAddress;
                pa.out_idx_addr       = b_out_8l.gpuAddress + uint64_t(li) * uint64_t(S) * kIdxTopK * sizeof(int32_t);
                pa.out_blocks_addr    = b_blks.gpuAddress;
                pa.param_buf_gpu_addr = b_prm.gpuAddress + uint64_t(prm_cursor) * 256ULL;
                pa.param_buf_cpu_ptr  = static_cast<uint8_t*>(b_prm.contents) + uint64_t(prm_cursor) * 256ULL;
                pa.layer_idx          = src_layers[li];
                pa.S                  = S;
                pa.P                  = is_l20 ? P_l20 : P_r2;
                pa.before             = is_l20 ? before_l20 : before_r2;
                pa.ratio              = is_l20 ? 1 : 2;
                pa.s_tile_cap         = static_cast<int32_t>(st);
                pa.kv_src_idx         = static_cast<uint32_t>(li);
                pa.slot_id            = 0u;
                pa.paged              = false;
                pa.has_multiseq       = false;
                disp->encode_prefill_source(enc, at, pa);
                prm_cursor += is_l20 ? chunks_bl : chunks_nb;
            }

            // Post-Candidate layers: L24, L28, L32, L36 reading L20's out_blocks_l20[S, 2048] directly!
            for (int li = 4; li < 8; ++li) {
                [enc barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
                omlx::v41::p5::P5PostCandArgs pca{};
                pca.q_gpu_addr         = b_q.gpuAddress;
                pca.keys_gpu_addr      = b_kl20.gpuAddress;
                pca.w_gpu_addr         = b_w.gpuAddress;
                pca.block_idx_addr     = b_blks.gpuAddress;
                pca.scores_u16_addr    = b_scratch.gpuAddress; // Reuses bounded scratch!
                pca.out_idx_addr       = b_out_8l.gpuAddress + uint64_t(li) * uint64_t(S) * kIdxTopK * sizeof(int32_t);
                pca.param_buf_gpu_addr = b_prm.gpuAddress + uint64_t(prm_cursor) * 256ULL;
                pca.param_buf_cpu_ptr  = static_cast<uint8_t*>(b_prm.contents) + uint64_t(prm_cursor) * 256ULL;
                pca.S                  = S;
                pca.P                  = P_l20;
                pca.n_blks             = static_cast<int32_t>(kCandTopKBlocks);
                pca.before             = before_l20;
                pca.ratio              = 1;
                pca.kv_src_idx         = 3u;
                pca.slot_id            = 0u;
                pca.scores_u16_cap_bytes = sc_pc;
                pca.paged              = false;
                pca.has_multiseq       = false;
                disp->encode_post_candidate(enc, at, pca);
                prm_cursor += chunks_pc;
            }

            [enc endEncoding];
            [cb endCommandBuffer];
            const auto t0 = std::chrono::steady_clock::now();
            if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) return false;
            const auto t1 = std::chrono::steady_clock::now();
            if (ms_out) *ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return true;
        };

        for (int32_t i = 0; i < warmup_iters; ++i) {
            if (!run_once(nullptr)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
        }
        std::vector<double> times;
        const int32_t n_it = std::max<int32_t>(1, bench_iters);
        for (int32_t i = 0; i < n_it; ++i) {
            double ms = 0.0;
            if (!run_once(&ms)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        if (median_8l_ms_out) *median_8l_ms_out = times[times.size() / 2];
        if (min_8l_ms_out)    *min_8l_ms_out    = times[0];

        uint32_t any_ovf = 0u;
        const auto* ovf_base = static_cast<const uint8_t*>(b_ovf.contents);
        for (int li = 0; li < 4; ++li) {
            any_ovf |= *reinterpret_cast<const uint32_t*>(ovf_base + size_t(li) * 128u);
        }
        if (ovf_out) *ovf_out = any_ovf;
        if (out_idx_8l)     std::memcpy(out_idx_8l, b_out_8l.contents, 8u * size_t(S) * kIdxTopK * sizeof(int32_t));
        if (out_blocks_l20) std::memcpy(out_blocks_l20, b_blks.contents, size_t(S) * kCandTopKBlocks * sizeof(int32_t));

        [q4 removeResidencySet:rset];
        return 0;
    }
}

int32_t v41_p5_gpu_verify_shared_kv_decode(const char* shader_path,
                                           const uint16_t* q_bf16,
                                           const uint8_t* shared_keys,
                                           const float* w_f32,
                                           const int32_t* vis_per_req,
                                           int32_t B,
                                           int32_t P,
                                           int32_t layer_idx,
                                           int32_t warmup_iters,
                                           int32_t bench_iters,
                                           int32_t* out_idx,
                                           int32_t* out_blocks,
                                           uint32_t* ovf_out,
                                           double* median_ms_out,
                                           double* min_ms_out,
                                           char* err_buf,
                                           size_t err_buf_len) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }

        const bool do_blocks = omlx::v41::p5::is_candidate_source_layer(static_cast<uint32_t>(layer_idx));
        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        const size_t arena_bytes = static_cast<size_t>(omlx::v41::p5::p5_shared_kv_arena_bytes(static_cast<uint32_t>(B), do_blocks));

        id<MTLBuffer> b_q     = [dev newBufferWithBytes:q_bf16 length:size_t(B) * kIdxHeads * kIdxHeadDim * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_keys  = [dev newBufferWithBytes:shared_keys length:size_t(P) * kIdxRowBytes options:opts];
        id<MTLBuffer> b_w     = [dev newBufferWithBytes:w_f32 length:size_t(B) * kIdxHeads * sizeof(float) options:opts];
        id<MTLBuffer> b_vis   = vis_per_req ? [dev newBufferWithBytes:vis_per_req length:size_t(B) * sizeof(int32_t) options:opts] : nil;
        id<MTLBuffer> b_arena = [dev newBufferWithLength:arena_bytes options:opts];
        id<MTLBuffer> b_ovf   = [dev newBufferWithLength:64u options:opts];
        id<MTLBuffer> b_out   = [dev newBufferWithLength:size_t(B) * kIdxTopK * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_bout  = [dev newBufferWithLength:size_t(do_blocks ? B : 1) * kCandTopKBlocks * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_prm   = [dev newBufferWithLength:256u options:opts];

        NSError* ns_err = nil;
        MTL4CommandQueueDescriptor* qd = [[MTL4CommandQueueDescriptor alloc] init];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&ns_err];
        MTL4CommandAllocatorDescriptor* ad = [[MTL4CommandAllocatorDescriptor alloc] init];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:ad error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 24;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];

        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        id<MTLBuffer> all_bufs[] = {b_q, b_keys, b_w, b_vis, b_arena, b_ovf, b_out, b_bout, b_prm};
        for (id<MTLBuffer> buf : all_bufs) omlx::v41::p5::add_buf_residency(rset, buf);
        [rset commit];
        [q4 addResidencySet:rset];

        omlx::v41::p5::P5DecodeArgs da{};
        da.q_gpu_addr           = b_q.gpuAddress;
        da.keys_gpu_addr        = b_keys.gpuAddress;
        da.w_gpu_addr           = b_w.gpuAddress;
        da.vis_per_req_addr     = b_vis ? b_vis.gpuAddress : 0ULL;
        da.shared_kv_arena_addr = b_arena.gpuAddress;
        da.shared_kv_ovf_addr   = b_ovf.gpuAddress;
        da.out_idx_addr         = b_out.gpuAddress;
        da.out_blocks_addr      = b_bout.gpuAddress;
        da.param_buf_gpu_addr   = b_prm.gpuAddress;
        da.param_buf_cpu_ptr    = b_prm.contents;
        da.layer_idx            = static_cast<uint32_t>(layer_idx);
        da.B                    = B;
        da.P_stride             = P;
        da.ratio                = 1;
        da.kv_src_idx           = 3u;
        da.shared_slot_id       = 0u;
        da.shared_kv            = true;
        da.paged                = false;

        auto run_once = [&](double* ms_out) -> bool {
            [alloc reset];
            const auto t0 = std::chrono::steady_clock::now();
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp->encode_decode(enc, at, da);
            [enc endEncoding];
            [cb endCommandBuffer];
            if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) return false;
            const auto t1 = std::chrono::steady_clock::now();
            if (ms_out) *ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return true;
        };

        for (int32_t i = 0; i < warmup_iters; ++i) {
            if (!run_once(nullptr)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
        }
        std::vector<double> times;
        const int32_t n_it = std::max<int32_t>(1, bench_iters);
        for (int32_t i = 0; i < n_it; ++i) {
            double ms = 0.0;
            if (!run_once(&ms)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        if (median_ms_out) *median_ms_out = times[times.size() / 2];
        if (min_ms_out)    *min_ms_out    = times[0];

        const uint32_t ovf_v = *static_cast<const uint32_t*>(b_ovf.contents);
        if (ovf_out) *ovf_out = ovf_v;
        if (ovf_v != 0u) {
            std::vector<int32_t> vis_rows(static_cast<size_t>(B), P);
            if (vis_per_req) {
                for (int32_t b = 0; b < B; ++b) vis_rows[static_cast<size_t>(b)] = std::max<int32_t>(0, std::min<int32_t>(P, vis_per_req[b]));
            }
            if (!omlx::v41::p5::run_exact_fullscan_fallback(
                    dev, disp, q4, alloc, cb, at, b_q, b_keys, b_w, nil,
                    vis_rows, {}, P, 1, 3u, static_cast<uint32_t>(layer_idx),
                    false, b_out, b_bout, &err)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
        }
        if (out_idx)       std::memcpy(out_idx, b_out.contents, size_t(B) * kIdxTopK * sizeof(int32_t));
        if (do_blocks && out_blocks) std::memcpy(out_blocks, b_bout.contents, size_t(B) * kCandTopKBlocks * sizeof(int32_t));

        [q4 removeResidencySet:rset];
        return 0;
    }
}

int32_t v41_p5_gpu_verify_indep_kv_decode(const char* shader_path,
                                          const uint16_t* q_bf16,
                                          const uint8_t* indep_keys,
                                          const float* w_f32,
                                          const int32_t* vis_per_req,
                                          int32_t B,
                                          int32_t P,
                                          int32_t layer_idx,
                                          int32_t* out_idx,
                                          int32_t* out_blocks,
                                          double* elapsed_ms_out,
                                          char* err_buf,
                                          size_t err_buf_len) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }

        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        const uint32_t S_K   = omlx::v41::p5::select_decode_sk(static_cast<uint32_t>(B));
        const uint32_t m_tgs = omlx::v41::p5::select_decode_merge_tgs(static_cast<uint32_t>(B));
        const bool do_blocks = omlx::v41::p5::is_candidate_source_layer(static_cast<uint32_t>(layer_idx));
        const size_t B_st    = static_cast<size_t>(B);
        const size_t P_raw   = static_cast<size_t>(std::max<int32_t>(1, P));
        const size_t P_st    = (P_raw + 31u) & ~size_t(31u);
        const size_t blk_st  = (P_st + 7u) >> 3;

        id<MTLBuffer> b_q     = [dev newBufferWithBytes:q_bf16 length:B_st * kIdxHeads * kIdxHeadDim * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_keys  = [dev newBufferWithLength:B_st * P_st * kIdxRowBytes options:opts];
        std::memset(b_keys.contents, 0, B_st * P_st * kIdxRowBytes);
        for (size_t b = 0; b < B_st; ++b) {
            std::memcpy(
                static_cast<uint8_t*>(b_keys.contents) + b * P_st * kIdxRowBytes,
                indep_keys + b * P_raw * kIdxRowBytes,
                P_raw * kIdxRowBytes);
        }
        id<MTLBuffer> b_w     = [dev newBufferWithBytes:w_f32 length:B_st * kIdxHeads * sizeof(float) options:opts];
        id<MTLBuffer> b_vis   = [dev newBufferWithBytes:vis_per_req length:B_st * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_sc    = [dev newBufferWithLength:B_st * P_st * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_bm    = [dev newBufferWithLength:B_st * std::max<size_t>(1, blk_st) * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_sh    = [dev newBufferWithLength:B_st * S_K * 256u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_sbh   = [dev newBufferWithLength:B_st * S_K * 256u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_lh    = [dev newBufferWithLength:B_st * m_tgs * 256u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_meta  = [dev newBufferWithLength:B_st * 4u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_lbh   = [dev newBufferWithLength:B_st * m_tgs * 256u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_bmeta = [dev newBufferWithLength:B_st * 4u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_out   = [dev newBufferWithLength:B_st * kIdxTopK * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_bout  = [dev newBufferWithLength:B_st * kCandTopKBlocks * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_prm   = [dev newBufferWithLength:256u options:opts];

        NSError* ns_err = nil;
        MTL4CommandQueueDescriptor* qd = [[MTL4CommandQueueDescriptor alloc] init];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&ns_err];
        MTL4CommandAllocatorDescriptor* ad = [[MTL4CommandAllocatorDescriptor alloc] init];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:ad error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 24;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];

        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 24;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        id<MTLBuffer> all_bufs[] = {b_q, b_keys, b_w, b_vis, b_sc, b_bm, b_sh, b_sbh, b_lh, b_meta, b_lbh, b_bmeta, b_out, b_bout, b_prm};
        for (id<MTLBuffer> buf : all_bufs) omlx::v41::p5::add_buf_residency(rset, buf);
        [rset commit];
        [q4 addResidencySet:rset];

        omlx::v41::p5::P5DecodeArgs dargs{};
        dargs.q_gpu_addr           = b_q.gpuAddress;
        dargs.keys_gpu_addr        = b_keys.gpuAddress;
        dargs.w_gpu_addr           = b_w.gpuAddress;
        dargs.vis_per_req_addr     = b_vis.gpuAddress;
        dargs.scores_u16_addr      = b_sc.gpuAddress;
        dargs.bmax_u16_addr        = b_bm.gpuAddress;
        dargs.split_hist_addr      = b_sh.gpuAddress;
        dargs.split_bhist_addr     = b_sbh.gpuAddress;
        dargs.lo_hists_addr        = b_lh.gpuAddress;
        dargs.meta_addr            = b_meta.gpuAddress;
        dargs.lo_bhists_addr       = b_lbh.gpuAddress;
        dargs.bmeta_addr           = b_bmeta.gpuAddress;
        dargs.shared_kv_arena_addr = 0ULL;
        dargs.out_idx_addr         = b_out.gpuAddress;
        dargs.out_blocks_addr      = b_bout.gpuAddress;
        dargs.param_buf_gpu_addr   = b_prm.gpuAddress;
        dargs.param_buf_cpu_ptr    = b_prm.contents;
        dargs.layer_idx            = static_cast<uint32_t>(layer_idx);
        dargs.B                    = B;
        dargs.P_stride             = static_cast<int32_t>(P_st);
        dargs.ratio                = 1;
        dargs.kv_src_idx           = 3u;
        dargs.shared_kv            = false;
        dargs.paged                = false;
        dargs.scores_u16_cap_bytes = b_sc.length;

        const auto t0 = std::chrono::steady_clock::now();
        [cb beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp->encode_decode(enc, at, dargs);
        [enc endEncoding];
        [cb endCommandBuffer];

        if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            [q4 removeResidencySet:rset];
            return -1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (elapsed_ms_out) *elapsed_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (out_idx) std::memcpy(out_idx, b_out.contents, B_st * kIdxTopK * sizeof(int32_t));
        if (do_blocks && out_blocks) std::memcpy(out_blocks, b_bout.contents, B_st * kCandTopKBlocks * sizeof(int32_t));
        [q4 removeResidencySet:rset];
        return 0;
    }
}

int32_t v41_p5_gpu_verify_tie_overflow(const char* shader_path,
                                       int32_t n_ties_total,
                                       int32_t K_val,
                                       int32_t* out_idx,
                                       char* err_buf,
                                       size_t err_buf_len) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }

        // DEV-12 & DEV-17 #5: Construct S_K=4 splits with >2048 ties spanning the 2^21 (2,097,152) boundary!
        // Half at 100,000 + t*7 (< 2^21) and half at 2,097,152 + t*7 (>= 2^21, where a 21-bit radix wraps to 0!)
        // plus 100 strictly greater keys at 3,500,000 + i -> proves 3-pass full 32-bit radix select!
        constexpr uint32_t S_K = 4u;
        const uint32_t n_gt_strict = 100u;
        const uint32_t total_items = n_gt_strict + static_cast<uint32_t>(n_ties_total);
        const uint32_t gt_cap      = (total_items + S_K - 1u) / S_K + 16u;

        std::vector<uint16_t> rk(S_K * gt_cap, 0u);
        std::vector<int32_t>  ri(S_K * gt_cap, 0);
        std::vector<uint32_t> cnt(S_K, 0u);

        // Place 100 strictly greater items at high indices 3,500,000..3,500,099 (> 2^21!)
        for (uint32_t i = 0; i < n_gt_strict; ++i) {
            const uint32_t s = i % S_K;
            const uint32_t pos = cnt[s]++;
            rk[s * gt_cap + pos] = 0xC100u;
            ri[s * gt_cap + pos] = 3500000 + static_cast<int32_t>(i);
        }
        // Place n_ties_total (>2048!) tied items in REVERSE order across splits, half >= 2^21 and half < 2^21!
        const int32_t half = n_ties_total / 2;
        for (int32_t t = n_ties_total - 1; t >= 0; --t) {
            const uint32_t s = static_cast<uint32_t>(t) % S_K;
            const uint32_t pos = cnt[s]++;
            rk[s * gt_cap + pos] = 0xC000u;
            if (t < half) {
                ri[s * gt_cap + pos] = 100000 + t * 7;
            } else {
                ri[s * gt_cap + pos] = 2097152 + (t - half) * 7;
            }
        }

        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b_rk   = [dev newBufferWithBytes:rk.data() length:rk.size() * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_ri   = [dev newBufferWithBytes:ri.data() length:ri.size() * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_eqi  = [dev newBufferWithLength:64u options:opts];
        id<MTLBuffer> b_cnt  = [dev newBufferWithBytes:cnt.data() length:cnt.size() * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_ecnt = [dev newBufferWithLength:S_K * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_out  = [dev newBufferWithLength:size_t(K_val) * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_prm  = [dev newBufferWithLength:64u options:opts];

        omlx::v41::p5::P5MergeParams mp{
            .S        = 1u,
            .S_K      = S_K,
            .gt_cap   = gt_cap,
            .eq_cap   = 16u,
            .K_val    = static_cast<uint32_t>(K_val),
            .sort_out = 1u,
            ._pad0    = 0u,
            ._pad1    = 0u,
        };
        std::memcpy(b_prm.contents, &mp, sizeof(mp));

        NSError* ns_err = nil;
        MTL4CommandQueueDescriptor* qd = [[MTL4CommandQueueDescriptor alloc] init];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&ns_err];
        MTL4CommandAllocatorDescriptor* ad = [[MTL4CommandAllocatorDescriptor alloc] init];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:ad error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 12;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];

        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 12;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        id<MTLBuffer> all_bufs[] = {b_rk, b_ri, b_eqi, b_cnt, b_ecnt, b_out, b_prm};
        for (id<MTLBuffer> buf : all_bufs) omlx::v41::p5::add_buf_residency(rset, buf);
        [rset commit];
        [q4 addResidencySet:rset];

        [cb beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [at setAddress:b_rk.gpuAddress   atIndex:0];
        [at setAddress:b_ri.gpuAddress   atIndex:1];
        [at setAddress:b_eqi.gpuAddress  atIndex:2];
        [at setAddress:b_cnt.gpuAddress  atIndex:3];
        [at setAddress:b_ecnt.gpuAddress atIndex:4];
        [at setAddress:b_prm.gpuAddress  atIndex:5];
        [at setAddress:b_out.gpuAddress  atIndex:6];
        [enc setArgumentTable:at];
        [enc setComputePipelineState:disp->pso_prefill_pass3_merge()];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb endCommandBuffer];

        if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            [q4 removeResidencySet:rset];
            return -1;
        }
        std::memcpy(out_idx, b_out.contents, size_t(K_val) * sizeof(int32_t));
        [q4 removeResidencySet:rset];
        return 0;
    }
}

uint32_t v41_p5_resolve_prefill_s_tile_cap(int32_t do_blocks, uint32_t max_M) {
    return omlx::v41::p5::resolve_prefill_s_tile_cap(do_blocks != 0, max_M);
}

uint64_t v41_p5_prefill_ring_bytes(uint32_t s_tile, int32_t do_blocks) {
    return omlx::v41::p5::p5_prefill_scratch_bytes(s_tile, do_blocks != 0);
}

uint64_t v41_p5_verify_stream_ring_bytes_c(uint32_t total_q_chunk, uint32_t S_K, int32_t do_blocks) {
    return omlx::v41::p5::p5_verify_stream_ring_bytes(total_q_chunk, S_K, do_blocks != 0);
}

int32_t v41_p5_gpu_verify_np2_source(const char* shader_path,
                                     const uint16_t* q_bf16,
                                     const uint8_t* per_seq_keys,
                                     const float* w_f32,
                                     const int32_t* vis_per_q,
                                     int32_t B,
                                     int32_t R,
                                     int32_t P_max,
                                     int32_t ratio,
                                     int32_t layer_idx,
                                     int32_t use_streaming_profk,
                                     int32_t force_gt_cap,
                                     int32_t q_base_pad,
                                     int32_t warmup_iters,
                                     int32_t bench_iters,
                                     int32_t* out_idx,
                                     uint16_t* out_topk_sc,
                                     int32_t* out_blocks,
                                     uint16_t* out_blocks_sc,
                                     uint32_t* ovf_out,
                                     double* median_ms_out,
                                     char* err_buf,
                                     size_t err_buf_len) {
    @autoreleasepool {
        if (!q_bf16 || !per_seq_keys || !w_f32 || !vis_per_q) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_source: null input pointer");
            return -1;
        }
        if (B <= 0 || B > static_cast<int32_t>(kMaxBatch) || R <= 0 || P_max <= 0 || q_base_pad < 0) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "Invalid B/R/P_max/q_base_pad");
            return -1;
        }
        const uint32_t uB = static_cast<uint32_t>(B);
        const uint32_t uR = static_cast<uint32_t>(R);
        const uint32_t pad_b = static_cast<uint32_t>(q_base_pad);
        if (pad_b > std::numeric_limits<uint32_t>::max() - uB) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_source: B + q_base_pad overflow");
            return -1;
        }
        const uint32_t tot_b = uB + pad_b;
        const uint64_t total_q_64 = uint64_t(tot_b) * uint64_t(uR);
        if (total_q_64 == 0ULL || total_q_64 > std::numeric_limits<uint32_t>::max()) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_source: total_q overflow");
            return -1;
        }
        const uint64_t pages_per_seq_64 = (uint64_t(static_cast<uint32_t>(P_max)) + kPageRows - 1ULL) / kPageRows;
        if (pages_per_seq_64 > kMaxPagesPerSeq) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_source: pages_per_seq exceeds kMaxPagesPerSeq");
            return -1;
        }
        const uint64_t total_pages_64 = uint64_t(uB) * pages_per_seq_64;
        if (total_pages_64 > (1ULL << 18u)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_source: total_pages exceeds single-slab 262144 limit");
            return -1;
        }
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        const uint32_t total_q = static_cast<uint32_t>(total_q_64);
        const uint32_t p_st = (static_cast<uint32_t>(P_max) + 31u) & ~31u;
        const bool do_blocks = omlx::v41::p5::is_candidate_source_layer(static_cast<uint32_t>(layer_idx));
        const uint32_t kv_src = do_blocks ? 3u : 0u;
        const uint32_t pages_per_seq = static_cast<uint32_t>(pages_per_seq_64);
        const uint32_t total_pages = std::max<uint32_t>(1u, static_cast<uint32_t>(total_pages_64));
        const uint32_t slab_shift = 18u;

        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b_pool = [dev newBufferWithLength:size_t(total_pages) * kPageRows * kIdxRowBytes options:opts];
        id<MTLBuffer> b_pt   = [dev newBufferWithLength:size_t(kNumKvSrcLayers) * kMaxBatch * kMaxPagesPerSeq * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_sp   = [dev newBufferWithLength:sizeof(BatchedV41StatePool) options:opts];
        if (!b_pool || !b_pt || !b_sp) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_source: failed to allocate state pool MTLBuffers");
            return -1;
        }
        std::memset(b_pt.contents, 0xFF, b_pt.length);
        auto* pt = static_cast<int32_t*>(b_pt.contents);
        auto* pool = static_cast<uint8_t*>(b_pool.contents);
        std::vector<uint16_t> act_slots(tot_b, 0u);
        for (uint32_t b = 0u; b < uB; ++b) {
            const uint32_t slot = (tot_b - 1u - b) % kMaxBatch;
            act_slots[pad_b + b] = static_cast<uint16_t>(slot);
            for (uint32_t pg = 0u; pg < pages_per_seq; ++pg) {
                const uint32_t phys = b * pages_per_seq + pg;
                pt[(size_t(kv_src) * kMaxBatch + slot) * kMaxPagesPerSeq + pg] = static_cast<int32_t>(phys);
                const uint32_t r0 = pg * kPageRows;
                const uint32_t nr = std::min<uint32_t>(kPageRows, static_cast<uint32_t>(P_max) - r0);
                std::memcpy(pool + size_t(phys) * kPageRows * kIdxRowBytes,
                            per_seq_keys + (size_t(b) * static_cast<size_t>(P_max) + r0) * kIdxRowBytes,
                            size_t(nr) * kIdxRowBytes);
            }
        }
        BatchedV41StatePool sp_host{};
        sp_host.page_table_ptr        = b_pt.gpuAddress;
        sp_host.idx_page_slab_ptrs[0] = b_pool.gpuAddress;
        sp_host.max_batch             = kMaxBatch;
        sp_host.max_pages_per_seq     = kMaxPagesPerSeq;
        sp_host.page_rows             = kPageRows;
        sp_host.idx_row_bytes         = kIdxRowBytes;
        sp_host.idx_slab_shift        = slab_shift;
        sp_host.idx_slab_mask         = (1u << slab_shift) - 1u;
        sp_host.n_idx_pages_cap       = total_pages;
        std::memcpy(b_sp.contents, &sp_host, sizeof(sp_host));

        const uint32_t q_real = uB * uR;
        const uint32_t q_pad  = pad_b * uR;
        std::vector<uint16_t> q_all(size_t(total_q) * kIdxHeads * kIdxHeadDim, 0u);
        std::vector<float>    w_all(size_t(total_q) * kIdxHeads, 0.0f);
        std::vector<int32_t>  v_all(total_q, 0);
        std::memcpy(q_all.data() + size_t(q_pad) * kIdxHeads * kIdxHeadDim, q_bf16, size_t(q_real) * kIdxHeads * kIdxHeadDim * sizeof(uint16_t));
        std::memcpy(w_all.data() + size_t(q_pad) * kIdxHeads, w_f32, size_t(q_real) * kIdxHeads * sizeof(float));
        std::memcpy(v_all.data() + q_pad, vis_per_q, size_t(q_real) * sizeof(int32_t));
        std::vector<uint32_t> seq_off(tot_b, 0u), seq_len(tot_b, uR);
        for (uint32_t b = 0u; b < tot_b; ++b) seq_off[b] = b * uR;

        const uint64_t ring_bytes = omlx::v41::p5::kP5PrefillRingDefaultBytes;
        const uint64_t sc_bytes   = std::min<uint64_t>(uint64_t(total_q) * p_st * 2ULL, omlx::v41::p5::kP5VerifyScoresMaxBytes);
        const uint64_t bsc_bytes  = std::max<uint64_t>(4096ULL, std::min<uint64_t>(uint64_t(total_q) * ((p_st + 7u) >> 3) * 2ULL, 64ULL << 20));
        id<MTLBuffer> b_q    = [dev newBufferWithBytes:q_all.data() length:q_all.size() * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_w    = [dev newBufferWithBytes:w_all.data() length:w_all.size() * sizeof(float) options:opts];
        id<MTLBuffer> b_vis  = [dev newBufferWithBytes:v_all.data() length:v_all.size() * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_soff = [dev newBufferWithBytes:seq_off.data() length:seq_off.size() * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_slen = [dev newBufferWithBytes:seq_len.data() length:seq_len.size() * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_act  = [dev newBufferWithBytes:act_slots.data() length:act_slots.size() * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_sc   = [dev newBufferWithLength:sc_bytes options:opts];
        id<MTLBuffer> b_bm   = [dev newBufferWithLength:bsc_bytes options:opts];
        id<MTLBuffer> b_sh   = [dev newBufferWithLength:omlx::v41::p5::kP5VerifySplitHistMaxBytes options:opts];
        id<MTLBuffer> b_sbh  = [dev newBufferWithLength:omlx::v41::p5::kP5VerifySplitHistMaxBytes options:opts];
        id<MTLBuffer> b_lh   = [dev newBufferWithLength:(1ULL << 20) options:opts];
        id<MTLBuffer> b_lbh  = [dev newBufferWithLength:(1ULL << 20) options:opts];
        id<MTLBuffer> b_meta = [dev newBufferWithLength:std::max<size_t>(4096u, size_t(total_q) * 16u) options:opts];
        id<MTLBuffer> b_bmet = [dev newBufferWithLength:std::max<size_t>(4096u, size_t(total_q) * 16u) options:opts];
        id<MTLBuffer> b_ring = [dev newBufferWithLength:ring_bytes options:opts];
        id<MTLBuffer> b_ovf  = [dev newBufferWithLength:256u options:opts];
        id<MTLBuffer> b_out  = [dev newBufferWithLength:size_t(total_q) * kIdxTopK * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_osc  = [dev newBufferWithLength:size_t(total_q) * kIdxTopK * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_bout = [dev newBufferWithLength:size_t(total_q) * kCandTopKBlocks * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_bosc = [dev newBufferWithLength:size_t(total_q) * kCandTopKBlocks * sizeof(uint16_t) options:opts];
        const uint64_t max_vgrps_64 = std::max<uint64_t>(16ULL, uint64_t(tot_b) * ((uint64_t(uR) + 15ULL) >> 4));
        if (max_vgrps_64 > (256ULL << 20) / 1024ULL) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_source: param_buf size exceeds 256 MiB cap");
            return -1;
        }
        const uint64_t prm_bytes = std::max<uint64_t>(
            1ULL << 20,
            omlx::v41::p5::align_up(max_vgrps_64 * 512ULL, 16ULL) +
                2ULL * omlx::v41::p5::align_up(max_vgrps_64 * 4ULL, 16ULL) +
                omlx::v41::p5::align_up(max_vgrps_64 * 2ULL, 16ULL) + 4096ULL);
        id<MTLBuffer> b_prm  = [dev newBufferWithLength:static_cast<size_t>(prm_bytes) options:opts];
        id<MTLBuffer> all_bufs[] = {b_pool, b_pt, b_sp, b_q, b_w, b_vis, b_soff, b_slen, b_act,
                                    b_sc, b_bm, b_sh, b_sbh, b_lh, b_lbh, b_meta, b_bmet,
                                    b_ring, b_ovf, b_out, b_osc, b_bout, b_bosc, b_prm};
        for (id<MTLBuffer> buf : all_bufs) {
            if (!buf) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_source: MTLBuffer allocation failed");
                return -1;
            }
        }
        std::memset(b_ovf.contents, 0, 256u);

        NSError* ns_err = nil;
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:[[MTL4CommandQueueDescriptor alloc] init] error:&ns_err];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:[[MTL4CommandAllocatorDescriptor alloc] init] error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 24;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];
        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        if (!q4 || !alloc || !cb || !at || !rset) {
            omlx::v41::p5::write_c_err(
                err_buf, err_buf_len,
                std::string("v41_p5_gpu_verify_np2_source: MTL4 object creation failed: ") +
                    (ns_err ? ns_err.localizedDescription.UTF8String : "nil"));
            return -1;
        }
        for (id<MTLBuffer> buf : all_bufs) omlx::v41::p5::add_buf_residency(rset, buf);
        [rset commit];
        [q4 addResidencySet:rset];

        auto run_once = [&](double* ms_out) -> bool {
            [alloc reset];
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) {
                err = "v41_p5_gpu_verify_np2_source: computeCommandEncoder returned nil";
                [cb endCommandBuffer];
                return false;
            }
            omlx::v41::p5::P5VerifyIndexerArgs via{};
            via.q_gpu_addr           = b_q.gpuAddress;
            via.w_gpu_addr           = b_w.gpuAddress;
            via.vis_per_q_addr       = b_vis.gpuAddress;
            via.seq_offsets_addr     = b_soff.gpuAddress;
            via.seq_lens_addr        = b_slen.gpuAddress;
            via.active_slots_addr    = b_act.gpuAddress;
            via.state_pool_gpu_addr  = b_sp.gpuAddress;
            via.seq_offsets_cpu      = seq_off.data();
            via.seq_lens_cpu         = seq_len.data();
            via.active_slots_cpu     = act_slots.data();
            via.scores_u16_addr      = b_sc.gpuAddress;
            via.scores_u16_cap_bytes = sc_bytes;
            via.bmax_u16_addr        = b_bm.gpuAddress;
            via.split_hist_addr      = b_sh.gpuAddress;
            via.split_bhist_addr     = b_sbh.gpuAddress;
            via.lo_hists_addr        = b_lh.gpuAddress;
            via.meta_addr            = b_meta.gpuAddress;
            via.lo_bhists_addr       = b_lbh.gpuAddress;
            via.bmeta_addr           = b_bmet.gpuAddress;
            via.stream_ring_addr     = b_ring.gpuAddress;
            via.stream_ring_bytes    = ring_bytes;
            via.ovf_flag_out_addr    = b_ovf.gpuAddress;
            via.out_idx_addr         = b_out.gpuAddress;
            via.topk_sc_u16_addr     = b_osc.gpuAddress;
            via.out_blocks_addr      = b_bout.gpuAddress;
            via.blocks_sc_u16_addr   = b_bosc.gpuAddress;
            via.param_buf_gpu_addr   = b_prm.gpuAddress;
            via.param_buf_cpu_ptr    = b_prm.contents;
            via.param_buf_bytes      = prm_bytes;
            via.layer_idx            = static_cast<uint32_t>(layer_idx);
            via.B                    = tot_b;
            via.total_q              = total_q;
            via.R_uniform            = uR;
            via.R_max                = uR;
            via.P_stride             = p_st;
            via.ratio                = static_cast<uint32_t>(ratio);
            via.kv_src_idx           = kv_src;
            via.paged                = true;
            via.use_streaming_profk  = (use_streaming_profk != 0);

            bool ok = false;
            if (use_streaming_profk != 0 && force_gt_cap > 0) {
                ok = disp->encode_verify_source_streaming_with_gt_cap(enc, at, via, static_cast<uint32_t>(force_gt_cap), &err);
            } else {
                ok = disp->encode_verify_indexer_bq16(enc, at, via, &err);
            }
            if (!ok) { [enc endEncoding]; [cb endCommandBuffer]; return false; }
            [enc endEncoding];
            [cb endCommandBuffer];
            const auto t0 = std::chrono::steady_clock::now();
            if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) return false;
            const auto t1 = std::chrono::steady_clock::now();
            if (ms_out) *ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return true;
        };

        for (int32_t i = 0; i < warmup_iters; ++i) {
            if (!run_once(nullptr)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
        }
        std::vector<double> times;
        for (int32_t i = 0; i < std::max<int32_t>(1, bench_iters); ++i) {
            double ms = 0.0;
            if (!run_once(&ms)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        if (median_ms_out) *median_ms_out = times[times.size() / 2];
        if (ovf_out) *ovf_out = *static_cast<const uint32_t*>(b_ovf.contents);
        if (out_idx) {
            std::memcpy(out_idx, static_cast<const int32_t*>(b_out.contents) + size_t(q_pad) * kIdxTopK, size_t(q_real) * kIdxTopK * sizeof(int32_t));
        }
        if (out_topk_sc) {
            std::memcpy(out_topk_sc, static_cast<const uint16_t*>(b_osc.contents) + size_t(q_pad) * kIdxTopK, size_t(q_real) * kIdxTopK * sizeof(uint16_t));
        }
        if (do_blocks && out_blocks) {
            std::memcpy(out_blocks, static_cast<const int32_t*>(b_bout.contents) + size_t(q_pad) * kCandTopKBlocks, size_t(q_real) * kCandTopKBlocks * sizeof(int32_t));
        }
        if (do_blocks && out_blocks_sc) {
            std::memcpy(out_blocks_sc, static_cast<const uint16_t*>(b_bosc.contents) + size_t(q_pad) * kCandTopKBlocks, size_t(q_real) * kCandTopKBlocks * sizeof(uint16_t));
        }
        [q4 removeResidencySet:rset];
        return 0;
    }
}

int32_t v41_p5_gpu_verify_np2_postcand(const char* shader_path,
                                       const uint16_t* q_bf16,
                                       const uint8_t* per_seq_keys,
                                       const float* w_f32,
                                       const int32_t* block_idx,
                                       const int32_t* vis_per_q,
                                       int32_t B,
                                       int32_t R,
                                       int32_t P_max,
                                       int32_t n_blks,
                                       int32_t use_qmask,
                                       int32_t warmup_iters,
                                       int32_t bench_iters,
                                       int32_t* out_idx,
                                       uint16_t* out_topk_sc,
                                       double* median_ms_out,
                                       char* err_buf,
                                       size_t err_buf_len) {
    @autoreleasepool {
        if (!q_bf16 || !per_seq_keys || !w_f32 || !block_idx || !vis_per_q) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_postcand: null input pointer");
            return -1;
        }
        if (B <= 0 || B > static_cast<int32_t>(kMaxBatch) || R <= 0 || P_max <= 0 ||
            n_blks <= 0 || n_blks > static_cast<int32_t>(kCandTopKBlocks)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "Invalid B/R/P_max/n_blks");
            return -1;
        }
        const uint32_t uB = static_cast<uint32_t>(B);
        const uint32_t uR = static_cast<uint32_t>(R);
        const uint64_t total_q_64 = uint64_t(uB) * uint64_t(uR);
        if (total_q_64 == 0ULL || total_q_64 > std::numeric_limits<uint32_t>::max()) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_postcand: total_q overflow");
            return -1;
        }
        const uint64_t pages_per_seq_64 = (uint64_t(static_cast<uint32_t>(P_max)) + kPageRows - 1ULL) / kPageRows;
        if (pages_per_seq_64 > kMaxPagesPerSeq) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_postcand: pages_per_seq exceeds kMaxPagesPerSeq");
            return -1;
        }
        const uint64_t total_pages_64 = uint64_t(uB) * pages_per_seq_64;
        if (total_pages_64 > (1ULL << 18u)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_postcand: total_pages exceeds single-slab 262144 limit");
            return -1;
        }
        const uint64_t raw_sc_bytes = total_q_64 * uint64_t(static_cast<uint32_t>(n_blks)) * 16ULL;
        const bool will_use_qmask_chunked = (use_qmask != 0) && (static_cast<uint32_t>(P_max) <= 1048576u);
        if (!will_use_qmask_chunked && raw_sc_bytes > omlx::v41::p5::kP5VerifyScoresMaxBytes) {
            omlx::v41::p5::write_c_err(
                err_buf, err_buf_len,
                "v41_p5_gpu_verify_np2_postcand: unchunked path (use_qmask==0 or P_max > 1048576) requires scores_u16 > 128 MiB");
            return -1;
        }
        const uint64_t max_q_grps_64 = std::max<uint64_t>(1ULL, uint64_t(uB) * ((uint64_t(uR) + 15ULL) >> 4));
        if (max_q_grps_64 > (256ULL << 20) / 1024ULL) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_postcand: param_buf size exceeds 256 MiB cap");
            return -1;
        }
        const uint64_t prm_bytes = std::max<uint64_t>(256ULL << 10, max_q_grps_64 * 1024ULL);
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        const uint32_t total_q = static_cast<uint32_t>(total_q_64);
        const uint32_t kv_src = 3u;
        const uint32_t pages_per_seq = static_cast<uint32_t>(pages_per_seq_64);
        const uint32_t total_pages = std::max<uint32_t>(1u, static_cast<uint32_t>(total_pages_64));

        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b_pool = [dev newBufferWithLength:size_t(total_pages) * kPageRows * kIdxRowBytes options:opts];
        id<MTLBuffer> b_pt   = [dev newBufferWithLength:size_t(kNumKvSrcLayers) * kMaxBatch * kMaxPagesPerSeq * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_sp   = [dev newBufferWithLength:sizeof(BatchedV41StatePool) options:opts];
        if (!b_pool || !b_pt || !b_sp) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_postcand: failed to allocate state pool MTLBuffers");
            return -1;
        }
        std::memset(b_pt.contents, 0xFF, b_pt.length);
        auto* pt = static_cast<int32_t*>(b_pt.contents);
        auto* pool = static_cast<uint8_t*>(b_pool.contents);
        std::vector<uint16_t> act_slots(uB, 0u);
        std::vector<uint32_t> seq_off(uB, 0u), seq_len(uB, uR);
        for (uint32_t b = 0u; b < uB; ++b) {
            const uint32_t slot = (uB - 1u - b) % kMaxBatch;
            act_slots[b] = static_cast<uint16_t>(slot);
            seq_off[b] = b * uR;
            for (uint32_t pg = 0u; pg < pages_per_seq; ++pg) {
                const uint32_t phys = b * pages_per_seq + pg;
                pt[(size_t(kv_src) * kMaxBatch + slot) * kMaxPagesPerSeq + pg] = static_cast<int32_t>(phys);
                const uint32_t r0 = pg * kPageRows;
                const uint32_t nr = std::min<uint32_t>(kPageRows, static_cast<uint32_t>(P_max) - r0);
                std::memcpy(pool + size_t(phys) * kPageRows * kIdxRowBytes,
                            per_seq_keys + (size_t(b) * static_cast<size_t>(P_max) + r0) * kIdxRowBytes,
                            size_t(nr) * kIdxRowBytes);
            }
        }
        BatchedV41StatePool sp_host{};
        sp_host.page_table_ptr        = b_pt.gpuAddress;
        sp_host.idx_page_slab_ptrs[0] = b_pool.gpuAddress;
        sp_host.max_batch             = kMaxBatch;
        sp_host.max_pages_per_seq     = kMaxPagesPerSeq;
        sp_host.page_rows             = kPageRows;
        sp_host.idx_row_bytes         = kIdxRowBytes;
        sp_host.idx_slab_shift        = 18u;
        sp_host.idx_slab_mask         = (1u << 18u) - 1u;
        sp_host.n_idx_pages_cap       = total_pages;
        std::memcpy(b_sp.contents, &sp_host, sizeof(sp_host));

        const uint64_t sc_bytes    = std::min<uint64_t>(raw_sc_bytes, omlx::v41::p5::kP5VerifyScoresMaxBytes);
        const uint64_t ring_bytes  = omlx::v41::p5::kP5PrefillRingDefaultBytes;
        id<MTLBuffer> b_q    = [dev newBufferWithBytes:q_bf16 length:size_t(total_q) * kIdxHeads * kIdxHeadDim * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_w    = [dev newBufferWithBytes:w_f32 length:size_t(total_q) * kIdxHeads * sizeof(float) options:opts];
        id<MTLBuffer> b_blk  = [dev newBufferWithBytes:block_idx length:size_t(total_q) * uint64_t(n_blks) * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_vis  = [dev newBufferWithBytes:vis_per_q length:size_t(total_q) * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_soff = [dev newBufferWithBytes:seq_off.data() length:seq_off.size() * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_slen = [dev newBufferWithBytes:seq_len.data() length:seq_len.size() * sizeof(uint32_t) options:opts];
        id<MTLBuffer> b_act  = [dev newBufferWithBytes:act_slots.data() length:act_slots.size() * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_sc   = [dev newBufferWithLength:sc_bytes options:opts];
        id<MTLBuffer> b_ring = [dev newBufferWithLength:ring_bytes options:opts];
        id<MTLBuffer> b_out  = [dev newBufferWithLength:size_t(total_q) * kIdxTopK * sizeof(int32_t) options:opts];
        id<MTLBuffer> b_osc  = [dev newBufferWithLength:size_t(total_q) * kIdxTopK * sizeof(uint16_t) options:opts];
        id<MTLBuffer> b_prm  = [dev newBufferWithLength:static_cast<size_t>(prm_bytes) options:opts];
        id<MTLBuffer> all_bufs[] = {b_pool, b_pt, b_sp, b_q, b_w, b_blk, b_vis, b_soff, b_slen, b_act,
                                    b_sc, b_ring, b_out, b_osc, b_prm};
        for (id<MTLBuffer> buf : all_bufs) {
            if (!buf) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_np2_postcand: MTLBuffer allocation failed");
                return -1;
            }
        }

        NSError* ns_err = nil;
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:[[MTL4CommandQueueDescriptor alloc] init] error:&ns_err];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:[[MTL4CommandAllocatorDescriptor alloc] init] error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 16;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];
        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 20;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        if (!q4 || !alloc || !cb || !at || !rset) {
            omlx::v41::p5::write_c_err(
                err_buf, err_buf_len,
                std::string("v41_p5_gpu_verify_np2_postcand: MTL4 object creation failed: ") +
                    (ns_err ? ns_err.localizedDescription.UTF8String : "nil"));
            return -1;
        }
        for (id<MTLBuffer> buf : all_bufs) omlx::v41::p5::add_buf_residency(rset, buf);
        [rset commit];
        [q4 addResidencySet:rset];

        auto run_once = [&](double* ms_out) -> bool {
            [alloc reset];
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) {
                err = "v41_p5_gpu_verify_np2_postcand: computeCommandEncoder returned nil";
                [cb endCommandBuffer];
                return false;
            }
            omlx::v41::p5::P5VerifyPostCandArgs vpca{};
            vpca.q_gpu_addr           = b_q.gpuAddress;
            vpca.w_gpu_addr           = b_w.gpuAddress;
            vpca.block_idx_addr       = b_blk.gpuAddress;
            vpca.vis_per_q_addr       = b_vis.gpuAddress;
            vpca.seq_offsets_addr     = b_soff.gpuAddress;
            vpca.seq_lens_addr        = b_slen.gpuAddress;
            vpca.active_slots_addr    = b_act.gpuAddress;
            vpca.state_pool_gpu_addr  = b_sp.gpuAddress;
            vpca.seq_offsets_cpu      = seq_off.data();
            vpca.seq_lens_cpu         = seq_len.data();
            vpca.active_slots_cpu     = act_slots.data();
            vpca.scores_u16_addr      = b_sc.gpuAddress;
            vpca.scores_u16_cap_bytes = sc_bytes;
            vpca.union_scratch_addr   = b_ring.gpuAddress;
            vpca.union_scratch_bytes  = ring_bytes;
            vpca.out_idx_addr         = b_out.gpuAddress;
            vpca.topk_sc_u16_addr     = b_osc.gpuAddress;
            vpca.param_buf_gpu_addr   = b_prm.gpuAddress;
            vpca.param_buf_cpu_ptr    = b_prm.contents;
            vpca.param_buf_bytes      = prm_bytes;
            vpca.B                    = uB;
            vpca.total_q              = total_q;
            vpca.R_uniform            = uR;
            vpca.R_max                = uR;
            vpca.n_blks               = static_cast<uint32_t>(n_blks);
            vpca.P_max                = static_cast<uint32_t>(P_max);
            vpca.kv_src_idx           = kv_src;
            vpca.shared_blocks        = false;
            vpca.paged                = true;
            vpca.use_qmask_clustered  = (use_qmask != 0);

            if (!disp->encode_verify_postcand_nax(enc, at, vpca, &err)) {
                [enc endEncoding]; [cb endCommandBuffer]; return false;
            }
            [enc endEncoding];
            [cb endCommandBuffer];
            const auto t0 = std::chrono::steady_clock::now();
            if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) return false;
            const auto t1 = std::chrono::steady_clock::now();
            if (ms_out) *ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return true;
        };

        for (int32_t i = 0; i < warmup_iters; ++i) {
            if (!run_once(nullptr)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
        }
        std::vector<double> times;
        for (int32_t i = 0; i < std::max<int32_t>(1, bench_iters); ++i) {
            double ms = 0.0;
            if (!run_once(&ms)) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
                [q4 removeResidencySet:rset];
                return -1;
            }
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        if (median_ms_out) *median_ms_out = times[times.size() / 2];
        if (out_idx) std::memcpy(out_idx, b_out.contents, size_t(total_q) * kIdxTopK * sizeof(int32_t));
        if (out_topk_sc) std::memcpy(out_topk_sc, b_osc.contents, size_t(total_q) * kIdxTopK * sizeof(uint16_t));
        [q4 removeResidencySet:rset];
        return 0;
    }
}

int32_t v41_p5_export_agx3_archives(const char* shader_path,
                                    const char* out_dir,
                                    char* err_buf,
                                    size_t err_buf_len) {
    @autoreleasepool {
        if (!out_dir || out_dir[0] == '\0') {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "Invalid out_dir");
            return -1;
        }
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        id<MTLLibrary> lib = disp->library();
        if (!lib) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "Dispatcher library is nil");
            return -1;
        }
        NSError* ns_err = nil;
        NSString* dir_ns = [NSString stringWithUTF8String:out_dir];
        if (![[NSFileManager defaultManager] createDirectoryAtPath:dir_ns withIntermediateDirectories:YES attributes:nil error:&ns_err]) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, ns_err ? ns_err.localizedDescription.UTF8String : "mkdir failed");
            return -1;
        }
        struct Spec { const char* tag; NSString* fn; bool fc_db, b_db, fc_pg, b_pg, fc_fh, b_fh, fc_ms, b_ms, fc_vis, b_vis, tg_mult_width; };
        const Spec specs[] = {
            {"p5_verify_pass1_sample_l20_pg",                @"p5_verify_pass1_sample",                       true,true,   true,true,   true,true,   false,false, false,false, true},
            {"p5_verify_pass1_sample_nb_pg",                 @"p5_verify_pass1_sample",                       true,false,  true,true,   true,true,   false,false, false,false, true},
            {"p5_verify_pass1_tau",                          @"p5_verify_pass1_tau",                          false,false, false,false, true,true,   false,false, false,false, true},
            {"p5_verify_pass2_stream_l20_pg",                @"p5_verify_pass2_stream",                       true,true,   true,true,   false,false, false,false, false,false, true},
            {"p5_verify_pass2_stream_nb_pg",                 @"p5_verify_pass2_stream",                       true,false,  true,true,   false,false, false,false, false,false, true},
            {"p5_verify_pass3_merge_keys",                   @"p5_verify_pass3_merge_keys",                   false,false, false,false, false,false, false,false, false,false, true},
            {"p5_verify_pass3_merge_blocks",                 @"p5_verify_pass3_merge_blocks",                 false,false, false,false, false,false, false,false, false,false, true},
            {"p5_write_ovf_indirect_args",                   @"p5_write_ovf_indirect_args",                   false,false, false,false, false,false, false,false, false,false, false},
            {"p5_verify_fallback_score_fusehist_l20_pg",     @"p5_verify_fallback_score_fusehist",            true,true,   true,true,   true,true,   false,false, false,false, true},
            {"p5_decode_multitg_m1",                         @"p5_decode_multitg_m1",                         false,false, false,false, false,false, false,false, false,false, true},
            {"p5_decode_multitg_m2_sc",                      @"p5_decode_multitg_m2_sc",                      false,false, false,false, false,false, false,false, false,false, true},
            {"p5_sort_chronological_sc",                     @"p5_sort_chronological_sc",                     false,false, false,false, false,false, false,false, false,false, true},
            {"p5_verify_indexer_bq16_l20_pg",                @"p5_verify_indexer_bq16",                       true,true,   true,true,   true,true,   false,false, false,false, true},
            {"p5_verify_postcand_nax_pg",                    @"p5_verify_postcand_nax",                       false,false, true,true,   false,false, false,false, false,false, true},
            {"rt2_p5_build_union_qmask_clustered_t1",        @"rt2_p5_build_union_qmask_clustered_t1",        false,false, false,false, false,false, false,false, false,false, true},
            {"rt2_p5_verify_postcand_headtiled_union_n32_pg",@"rt2_p5_verify_postcand_headtiled_union_n32",   false,false, true,true,   false,false, false,false, false,false, true},
            {"rt2_p5_verify_postcand_4blk_skip_n16_pg",      @"rt2_p5_verify_postcand_4blk_skip_n16",         false,false, true,true,   false,false, false,false, false,false, true},
            {"rt2_p5_index_select_rows_bf16_512_blkid_det",  @"rt2_p5_index_select_rows_bf16_512_blkid_det",  false,false, false,false, false,false, false,false, false,false, true},
            {"p5_prefill_pass1_sample_l20_pg",               @"p5_prefill_pass1_sample",                      true,true,   true,true,   false,false, true,false,  false,false, true},
            {"p5_prefill_pass2_stream_blocks_pg",            @"p5_prefill_pass2_stream_blocks",               false,false, true,true,   false,false, true,false,  true,false,  true},
            {"p5_prefill_pass2_stream_noblocks_pg",          @"p5_prefill_pass2_stream_noblocks",             false,false, true,true,   false,false, true,false,  true,false,  true},
            {"p5_decode_shared_kv_p1_bq32_l20_pg",           @"p5_decode_shared_kv_p1_bq32",                  true,true,   true,true,   false,false, false,false, false,false, true},
            {"p5_decode_shared_kv_p2_bq32_blocks_pg",        @"p5_decode_shared_kv_p2_bq32_blocks",           false,false, true,true,   false,false, false,false, false,false, true},
        };
        int32_t exported = 0;
        for (const Spec& s : specs) {
            ns_err = nil;
            id<MTLFunction> fn = nil;
            if (s.fc_db || s.fc_pg || s.fc_fh || s.fc_ms || s.fc_vis) {
                MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
                if (s.fc_db)  [cv setConstantValue:&s.b_db  type:MTLDataTypeBool atIndex:0];
                if (s.fc_pg)  [cv setConstantValue:&s.b_pg  type:MTLDataTypeBool atIndex:1];
                if (s.fc_fh)  [cv setConstantValue:&s.b_fh  type:MTLDataTypeBool atIndex:3];
                if (s.fc_ms)  [cv setConstantValue:&s.b_ms  type:MTLDataTypeBool atIndex:4];
                if (s.fc_vis) [cv setConstantValue:&s.b_vis type:MTLDataTypeBool atIndex:5];
                fn = [lib newFunctionWithName:s.fn constantValues:cv error:&ns_err];
            } else {
                fn = [lib newFunctionWithName:s.fn];
            }
            if (!fn) {
                omlx::v41::p5::write_c_err(
                    err_buf, err_buf_len,
                    std::string("Missing function ") + s.tag +
                        (ns_err ? (std::string(": ") + ns_err.localizedDescription.UTF8String) : ""));
                return -1;
            }
            MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
            desc.computeFunction = fn;
            desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = s.tg_mult_width ? YES : NO;
            MTLBinaryArchiveDescriptor* bad = [[MTLBinaryArchiveDescriptor alloc] init];
            id<MTLBinaryArchive> ba = [dev newBinaryArchiveWithDescriptor:bad error:&ns_err];
            if (!ba || ![ba addComputePipelineFunctionsWithDescriptor:desc error:&ns_err]) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, std::string("Archive add failed for ") + s.tag + ": " + (ns_err ? ns_err.localizedDescription.UTF8String : "unknown"));
                return -1;
            }
            NSString* out_p = [NSString stringWithFormat:@"%s/%s.bin", out_dir, s.tag];
            if (![ba serializeToURL:[NSURL fileURLWithPath:out_p] error:&ns_err]) {
                omlx::v41::p5::write_c_err(
                    err_buf, err_buf_len,
                    std::string("serializeToURL failed for ") + s.tag + ": " +
                        (ns_err ? ns_err.localizedDescription.UTF8String : "unknown"));
                return -1;
            }
            ++exported;
        }
        return exported;
    }
}

int32_t v41_p5_gpu_verify_prefill_source_mode(const char* shader_path,
                                              int32_t mode,
                                              const uint16_t* q_bf16,
                                              const uint8_t* linear_keys,
                                              const float* w_f32,
                                              int32_t S,
                                              int32_t P,
                                              int32_t before,
                                              int32_t ratio,
                                              int32_t layer_idx,
                                              int32_t warmup_iters,
                                              int32_t bench_iters,
                                              int32_t* out_idx,
                                              int32_t* out_blocks,
                                              uint32_t* ovf_out,
                                              uint64_t* scratch_bytes_out,
                                              double* median_ms_out,
                                              char* err_buf,
                                              size_t err_buf_len) {
    omlx::v41::p5::P5KernelMode km = omlx::v41::p5::P5KernelMode::kBf16;
    bool pad128 = false;
    if (mode == 1) {
        km = omlx::v41::p5::P5KernelMode::kKi8;
    } else if (mode == 2) {
        km = omlx::v41::p5::P5KernelMode::kFp4TgMem;
        pad128 = false;
    } else if (mode == 3) {
        km = omlx::v41::p5::P5KernelMode::kFp4TgMem;
        pad128 = true;
    }
    omlx::v41::p5::P5KernelMode prev_km = omlx::v41::p5::P5KernelMode::kBf16;
    bool prev_pad128 = false;
    {
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        prev_km = disp->kernel_mode();
        prev_pad128 = disp->fp4_pad128();
        disp->set_kernel_mode(km);
        disp->set_fp4_pad128(pad128);
    }
    const int32_t rc = v41_p5_gpu_verify_prefill_source(
        shader_path, q_bf16, linear_keys, w_f32, S, P, before, ratio, layer_idx,
        warmup_iters, bench_iters, out_idx, out_blocks, ovf_out, scratch_bytes_out,
        median_ms_out, err_buf, err_buf_len);
    {
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            disp->set_kernel_mode(prev_km);
            disp->set_fp4_pad128(prev_pad128);
        }
    }
    return rc;
}

int32_t v41_p5_gpu_verify_dbuf32_soa(
    const char* shader_path,
    const uint16_t* q_bf16,
    const uint8_t* linear_keys,
    const float* w_f32,
    const int32_t* vis_per_q,
    const uint32_t* seq_offsets,
    const uint32_t* seq_lens,
    const uint16_t* active_slots,
    uint32_t B,
    uint32_t total_q,
    uint32_t R_uniform,
    uint32_t R_max,
    uint32_t P_stride,
    uint32_t kv_src_idx,
    uint32_t layer_idx,
    uint32_t sp_max_batch,
    int32_t use_hi_slab,
    int32_t use_walkfirst,
    int32_t* out_idx,
    int32_t* out_blocks,
    uint32_t* ovf_out,
    char* err_buf,
    size_t err_buf_len
) {
    @autoreleasepool {
        if (!shader_path || !q_bf16 || !linear_keys || !w_f32 || !vis_per_q || !out_idx ||
            B == 0u || total_q == 0u || P_stride == 0u || (P_stride & 31u) != 0u) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_dbuf32_soa: invalid arguments");
            return -1;
        }
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        const uint32_t mb = (sp_max_batch > 0u && sp_max_batch <= kMaxBatch) ? sp_max_batch : kMaxBatch;
        const bool do_blocks = omlx::v41::p5::is_candidate_source_layer(layer_idx);
        const uint32_t r_max_eff = (R_max > 0u) ? R_max : std::max<uint32_t>(1u, R_uniform);
        const uint32_t S_K = omlx::v41::p5::p5_v3_dbuf32_select_sk(total_q, B, P_stride);
        const uint32_t m_tgs = omlx::v41::p5::select_decode_merge_tgs(total_q);
        const uint32_t blk_st = (P_stride + 7u) >> 3;
        const uint32_t pages_per_seq = (P_stride + kPageRows - 1u) / kPageRows;
        const uint32_t total_pages = std::max<uint32_t>(1u, B * pages_per_seq);

        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        const uint32_t slab_shift = use_hi_slab ? 10u : 20u; // hi_slab test places pages in slab 5 (idx_page_slab_ptrs_hi[1])!
        const uint32_t slab_mask = (1u << slab_shift) - 1u;
        const uint32_t phys_base = use_hi_slab ? (5u << slab_shift) : 0u;
        if (use_hi_slab && total_pages > (1u << slab_shift)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "hi_slab test exceeds 1024 pages");
            return -1;
        }
        const uint32_t pages_cap = phys_base + total_pages;

        const size_t pt_bytes = size_t(kNumKvSrcLayers) * mb * kMaxPagesPerSeq * sizeof(int32_t);
        const size_t pool_bytes = size_t(total_pages) * kIdxPageBytes;
        id<MTLBuffer> b_pt = [dev newBufferWithLength:pt_bytes options:opts];
        id<MTLBuffer> b_pool = [dev newBufferWithLength:pool_bytes options:opts];
        id<MTLBuffer> b_sp = [dev newBufferWithLength:sizeof(BatchedV41StatePool) options:opts];

        auto* pt_ptr = static_cast<int32_t*>(b_pt.contents);
        auto* pool_ptr = static_cast<uint8_t*>(b_pool.contents);
        std::memset(pt_ptr, 0xFF, pt_bytes);
        std::memset(pool_ptr, 0, pool_bytes);

        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t slot = active_slots ? uint32_t(active_slots[b]) : b;
            if (slot >= mb) {
                omlx::v41::p5::write_c_err(err_buf, err_buf_len, "active_slot >= sp_max_batch");
                return -1;
            }
            for (uint32_t lp = 0u; lp < pages_per_seq; ++lp) {
                const uint32_t loc_pg = b * pages_per_seq + lp;
                const uint32_t row0 = lp * kPageRows;
                const uint32_t n_rows = std::min<uint32_t>(kPageRows, P_stride - row0);
                v41_idx_pack_rows_aos_to_soa(
                    pool_ptr + size_t(loc_pg) * kIdxPageBytes,
                    0u,
                    linear_keys + (size_t(b) * P_stride + row0) * kIdxRowBytes,
                    n_rows);
                const size_t pt_off = (size_t(kv_src_idx) * mb + slot) * kMaxPagesPerSeq + lp;
                pt_ptr[pt_off] = static_cast<int32_t>(phys_base + loc_pg);
            }
        }

        BatchedV41StatePool sp_host{};
        sp_host.page_table_ptr = b_pt.gpuAddress;
        sp_host.idx_page_pool_ptr = b_pool.gpuAddress;
        if (use_hi_slab) {
            sp_host.idx_page_slab_ptrs_hi[1] = b_pool.gpuAddress;
        } else {
            sp_host.idx_page_slab_ptrs[0] = b_pool.gpuAddress;
        }
        sp_host.idx_slab_shift = slab_shift;
        sp_host.idx_slab_mask = slab_mask;
        sp_host.n_idx_pages_cap = pages_cap;
        sp_host.max_batch = mb;
        sp_host.max_pages_per_seq = kMaxPagesPerSeq;
        sp_host.page_rows = kPageRows;
        sp_host.idx_row_bytes = kIdxRowBytes;
        std::memcpy(b_sp.contents, &sp_host, sizeof(sp_host));

        const size_t n_chunks = (r_max_eff + 7u) / 8u;
        id<MTLBuffer> b_q = [dev newBufferWithBytes:q_bf16 length:size_t(total_q) * kIdxHeads * kIdxHeadDim * 2u options:opts];
        id<MTLBuffer> b_w = [dev newBufferWithBytes:w_f32 length:size_t(total_q) * kIdxHeads * 4u options:opts];
        id<MTLBuffer> b_vis = [dev newBufferWithBytes:vis_per_q length:size_t(total_q) * 4u options:opts];
        id<MTLBuffer> b_soff = seq_offsets ? [dev newBufferWithBytes:seq_offsets length:size_t(B) * 4u options:opts] : nil;
        id<MTLBuffer> b_slen = seq_lens ? [dev newBufferWithBytes:seq_lens length:size_t(B) * 4u options:opts] : nil;
        id<MTLBuffer> b_sl = active_slots ? [dev newBufferWithBytes:active_slots length:size_t(B) * 2u options:opts] : nil;
        id<MTLBuffer> b_sc = [dev newBufferWithLength:size_t(total_q) * P_stride * 2u options:opts];
        id<MTLBuffer> b_bm = [dev newBufferWithLength:size_t(total_q) * std::max<size_t>(1, blk_st) * 2u options:opts];
        id<MTLBuffer> b_sh = [dev newBufferWithLength:size_t(total_q) * S_K * 256u * 4u options:opts];
        id<MTLBuffer> b_sbh = [dev newBufferWithLength:size_t(total_q) * S_K * 256u * 4u options:opts];
        id<MTLBuffer> b_lh = [dev newBufferWithLength:size_t(total_q) * m_tgs * 256u * 4u options:opts];
        id<MTLBuffer> b_meta = [dev newBufferWithLength:size_t(total_q) * 16u options:opts];
        id<MTLBuffer> b_lbh = [dev newBufferWithLength:size_t(total_q) * m_tgs * 256u * 4u options:opts];
        id<MTLBuffer> b_bmeta = [dev newBufferWithLength:size_t(total_q) * 16u options:opts];
        id<MTLBuffer> b_out = [dev newBufferWithLength:size_t(total_q) * kIdxTopK * 4u options:opts];
        id<MTLBuffer> b_bout = [dev newBufferWithLength:size_t(total_q) * kCandTopKBlocks * 4u options:opts];
        id<MTLBuffer> b_ovf = [dev newBufferWithLength:size_t(total_q) * 4u options:opts];
        id<MTLBuffer> b_ovf_any = [dev newBufferWithLength:16u options:opts];
        id<MTLBuffer> b_ovf_ind = [dev newBufferWithLength:64u options:opts];
        id<MTLBuffer> b_prm = [dev newBufferWithLength:n_chunks * 64u + 256u options:opts];
        std::memset(b_ovf.contents, 0, size_t(total_q) * 4u);
        std::memset(b_ovf_any.contents, 0, 16u);
        std::memset(b_ovf_ind.contents, 0, 64u);

        NSError* ns_err = nil;
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:[[MTL4CommandQueueDescriptor alloc] init] error:&ns_err];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:[[MTL4CommandAllocatorDescriptor alloc] init] error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 16;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];
        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        for (id<MTLBuffer> buf : {b_pt, b_pool, b_sp, b_q, b_w, b_vis, b_sc, b_bm, b_sh, b_sbh, b_lh, b_meta, b_lbh, b_bmeta, b_out, b_bout, b_ovf, b_ovf_any, b_ovf_ind, b_prm}) {
            if (buf) [rset addAllocation:buf];
        }
        if (b_soff) [rset addAllocation:b_soff];
        if (b_slen) [rset addAllocation:b_slen];
        if (b_sl) [rset addAllocation:b_sl];
        [rset commit];
        [q4 addResidencySet:rset];

        omlx::v41::p5::P5V3VerifyHqArgs args{};
        args.q_gpu_addr = b_q.gpuAddress;
        args.w_gpu_addr = b_w.gpuAddress;
        args.vis_per_q_addr = b_vis.gpuAddress;
        args.seq_offsets_addr = b_soff ? b_soff.gpuAddress : 0ULL;
        args.seq_lens_addr = b_slen ? b_slen.gpuAddress : 0ULL;
        args.active_slots_addr = b_sl ? b_sl.gpuAddress : 0ULL;
        args.state_pool_gpu_addr = b_sp.gpuAddress;
        args.scores_u16_addr = b_sc.gpuAddress;
        args.bmax_u16_addr = b_bm.gpuAddress;
        args.split_hist_addr = b_sh.gpuAddress;
        args.split_bhist_addr = b_sbh.gpuAddress;
        args.lo_hists_addr = b_lh.gpuAddress;
        args.meta_addr = b_meta.gpuAddress;
        args.lo_bhists_addr = b_lbh.gpuAddress;
        args.bmeta_addr = b_bmeta.gpuAddress;
        args.out_idx_addr = b_out.gpuAddress;
        args.out_blocks_addr = b_bout.gpuAddress;
        args.ovf_out_addr = b_ovf.gpuAddress;
        args.ovf_any_addr = b_ovf_any.gpuAddress;
        args.ovf_indirect_addr = b_ovf_ind.gpuAddress;
        args.param_buf_gpu_addr = b_prm.gpuAddress;
        args.param_buf_cpu_ptr = b_prm.contents;
        args.layer_idx = layer_idx;
        args.B = B;
        args.total_q = total_q;
        args.R_uniform = R_uniform;
        args.R_max = r_max_eff;
        args.P_stride = P_stride;
        args.ratio = (layer_idx < kCandSrcLayer) ? 2u : 1u;
        args.kv_src_idx = kv_src_idx;
        args.use_walkfirst = (use_walkfirst != 0);
        args.paged = true;

        [cb beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!disp->encode_verify_indexer_dbuf32(enc, at, args, &err)) {
            [enc endEncoding];
            [cb endCommandBuffer];
            [q4 removeResidencySet:rset];
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        [enc endEncoding];
        [cb endCommandBuffer];

        if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) {
            [q4 removeResidencySet:rset];
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        std::memcpy(out_idx, b_out.contents, size_t(total_q) * kIdxTopK * sizeof(int32_t));
        if (do_blocks && out_blocks) {
            std::memcpy(out_blocks, b_bout.contents, size_t(total_q) * kCandTopKBlocks * sizeof(int32_t));
        }
        if (ovf_out) {
            std::memcpy(ovf_out, b_ovf.contents, size_t(total_q) * sizeof(uint32_t));
        }
        [q4 removeResidencySet:rset];
        return 0;
    }
}

int32_t v41_p5_gpu_verify_walkfirst_noalloca(
    const char* shader_path,
    const uint16_t* scores_u16,
    const int32_t* vis_per_q,
    uint32_t total_q,
    uint32_t P_stride,
    uint32_t max_vis_cap,
    int32_t* out_idx,
    uint32_t* ovf_out,
    uint32_t* ovf_any_out,
    char* err_buf,
    size_t err_buf_len
) {
    @autoreleasepool {
        if (!shader_path || !scores_u16 || !vis_per_q || !out_idx || !ovf_out || total_q == 0u || P_stride == 0u) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_walkfirst_noalloca: invalid args");
            return -1;
        }
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b_sc = [dev newBufferWithBytes:scores_u16 length:size_t(total_q) * P_stride * 2u options:opts];
        id<MTLBuffer> b_vis = [dev newBufferWithBytes:vis_per_q length:size_t(total_q) * 4u options:opts];
        id<MTLBuffer> b_out = [dev newBufferWithLength:size_t(total_q) * kIdxTopK * 4u options:opts];
        id<MTLBuffer> b_ovf = [dev newBufferWithLength:size_t(total_q) * 4u options:opts];
        id<MTLBuffer> b_any = [dev newBufferWithLength:16u options:opts];
        id<MTLBuffer> b_prm = [dev newBufferWithLength:64u options:opts];
        std::memset(b_out.contents, 0xCC, size_t(total_q) * kIdxTopK * 4u);
        std::memset(b_ovf.contents, 0, size_t(total_q) * 4u);
        std::memset(b_any.contents, 0, 16u);
        *static_cast<omlx::v41::p5::P5V3WalkfirstParams*>(b_prm.contents) = omlx::v41::p5::P5V3WalkfirstParams{
            .total_q     = total_q,
            .P_stride    = P_stride,
            .K_val       = kIdxTopK,
            .max_vis_cap = max_vis_cap,
            ._pad        = {0u, 0u, 0u, 0u},
        };

        NSError* ns_err = nil;
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:[[MTL4CommandQueueDescriptor alloc] init] error:&ns_err];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:[[MTL4CommandAllocatorDescriptor alloc] init] error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 8;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];
        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 8;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        for (id<MTLBuffer> buf : {b_sc, b_vis, b_out, b_ovf, b_any, b_prm}) [rset addAllocation:buf];
        [rset commit];
        [q4 addResidencySet:rset];

        [cb beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [at setAddress:b_sc.gpuAddress  atIndex:0];
        [at setAddress:b_vis.gpuAddress atIndex:1];
        [at setAddress:b_prm.gpuAddress atIndex:2];
        [at setAddress:b_out.gpuAddress atIndex:3];
        [at setAddress:b_ovf.gpuAddress atIndex:4];
        [at setAddress:b_any.gpuAddress atIndex:5];
        [enc setArgumentTable:at];
        [enc setComputePipelineState:disp->pso_v3_walkfirst()];
        [enc dispatchThreadgroups:MTLSizeMake(1, total_q, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        [enc endEncoding];
        [cb endCommandBuffer];

        if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) {
            [q4 removeResidencySet:rset];
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        std::memcpy(out_idx, b_out.contents, size_t(total_q) * kIdxTopK * sizeof(int32_t));
        std::memcpy(ovf_out, b_ovf.contents, size_t(total_q) * sizeof(uint32_t));
        if (ovf_any_out) *ovf_any_out = *static_cast<const uint32_t*>(b_any.contents);
        [q4 removeResidencySet:rset];
        return 0;
    }
}

int32_t v41_p5_gpu_verify_postcand_soa_4tg(
    const char* shader_path,
    const uint16_t* q_bf16,
    const uint8_t* linear_keys,
    const float* w_f32,
    const int32_t* cblks,
    const int32_t* vis_per_q,
    uint32_t B,
    uint32_t total_q,
    uint32_t R_uniform,
    uint32_t n_blks,
    uint32_t P_max,
    uint32_t kv_src_idx,
    int32_t shared_blocks,
    uint16_t* out_scores_u16,
    int32_t* out_idx,
    char* err_buf,
    size_t err_buf_len
) {
    @autoreleasepool {
        if (!shader_path || !q_bf16 || !linear_keys || !w_f32 || !cblks || !vis_per_q || !out_idx ||
            B == 0u || total_q == 0u || n_blks == 0u || P_max == 0u) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, "v41_p5_gpu_verify_postcand_soa_4tg: invalid args");
            return -1;
        }
        std::lock_guard<std::mutex> lk(omlx::v41::p5::g_disp_mu);
        id<MTLDevice> dev = nil;
        omlx::v41::p5::Metal41P5IndexerDispatcher* disp = nullptr;
        std::string err;
        if (!omlx::v41::p5::get_cached_dispatcher(shader_path, dev, disp, &err)) {
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        const uint32_t pages_per_seq = (P_max + kPageRows - 1u) / kPageRows;
        const uint32_t total_pages = std::max<uint32_t>(1u, B * pages_per_seq);
        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        const size_t pt_bytes = size_t(kNumKvSrcLayers) * kMaxBatch * kMaxPagesPerSeq * sizeof(int32_t);
        const size_t pool_bytes = size_t(total_pages) * kIdxPageBytes;
        id<MTLBuffer> b_pt = [dev newBufferWithLength:pt_bytes options:opts];
        id<MTLBuffer> b_pool = [dev newBufferWithLength:pool_bytes options:opts];
        id<MTLBuffer> b_sp = [dev newBufferWithLength:sizeof(BatchedV41StatePool) options:opts];
        auto* pt_ptr = static_cast<int32_t*>(b_pt.contents);
        auto* pool_ptr = static_cast<uint8_t*>(b_pool.contents);
        std::memset(pt_ptr, 0xFF, pt_bytes);
        std::memset(pool_ptr, 0, pool_bytes);
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t lp = 0u; lp < pages_per_seq; ++lp) {
                const uint32_t loc_pg = b * pages_per_seq + lp;
                const uint32_t row0 = lp * kPageRows;
                const uint32_t n_rows = std::min<uint32_t>(kPageRows, P_max - row0);
                v41_idx_pack_rows_aos_to_soa(
                    pool_ptr + size_t(loc_pg) * kIdxPageBytes,
                    0u,
                    linear_keys + (size_t(b) * P_max + row0) * kIdxRowBytes,
                    n_rows);
                pt_ptr[(size_t(kv_src_idx) * kMaxBatch + b) * kMaxPagesPerSeq + lp] = static_cast<int32_t>(loc_pg);
            }
        }
        BatchedV41StatePool sp_host{};
        sp_host.page_table_ptr = b_pt.gpuAddress;
        sp_host.idx_page_pool_ptr = b_pool.gpuAddress;
        sp_host.idx_page_slab_ptrs[0] = b_pool.gpuAddress;
        sp_host.max_batch = kMaxBatch;
        sp_host.max_pages_per_seq = kMaxPagesPerSeq;
        sp_host.page_rows = kPageRows;
        sp_host.idx_row_bytes = kIdxRowBytes;
        sp_host.idx_slab_shift = 20u;
        sp_host.idx_slab_mask = (1u << 20u) - 1u;
        sp_host.n_idx_pages_cap = total_pages;
        std::memcpy(b_sp.contents, &sp_host, sizeof(sp_host));

        const size_t blk_rows = shared_blocks ? size_t(B) : size_t(total_q);
        id<MTLBuffer> b_q = [dev newBufferWithBytes:q_bf16 length:size_t(total_q) * kIdxHeads * kIdxHeadDim * 2u options:opts];
        id<MTLBuffer> b_w = [dev newBufferWithBytes:w_f32 length:size_t(total_q) * kIdxHeads * 4u options:opts];
        id<MTLBuffer> b_cb = [dev newBufferWithBytes:cblks length:blk_rows * n_blks * 4u options:opts];
        id<MTLBuffer> b_vis = [dev newBufferWithBytes:vis_per_q length:size_t(total_q) * 4u options:opts];
        id<MTLBuffer> b_sc = [dev newBufferWithLength:size_t(total_q) * n_blks * 8u * 2u options:opts];
        id<MTLBuffer> b_out = [dev newBufferWithLength:size_t(total_q) * kIdxTopK * 4u options:opts];
        id<MTLBuffer> b_prm = [dev newBufferWithLength:128u options:opts];

        NSError* ns_err = nil;
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:[[MTL4CommandQueueDescriptor alloc] init] error:&ns_err];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:[[MTL4CommandAllocatorDescriptor alloc] init] error:&ns_err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 16;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&ns_err];
        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&ns_err];
        for (id<MTLBuffer> buf : {b_pt, b_pool, b_sp, b_q, b_w, b_cb, b_vis, b_sc, b_out, b_prm}) [rset addAllocation:buf];
        [rset commit];
        [q4 addResidencySet:rset];

        omlx::v41::p5::P5V3VerifyPostCandSoa4tgArgs args{};
        args.q_gpu_addr = b_q.gpuAddress;
        args.w_gpu_addr = b_w.gpuAddress;
        args.cblks_addr = b_cb.gpuAddress;
        args.vis_per_q_addr = b_vis.gpuAddress;
        args.state_pool_gpu_addr = b_sp.gpuAddress;
        args.scores_u16_addr = b_sc.gpuAddress;
        args.out_idx_addr = b_out.gpuAddress;
        args.param_buf_gpu_addr = b_prm.gpuAddress;
        args.param_buf_cpu_ptr = b_prm.contents;
        args.B = B;
        args.total_q = total_q;
        args.R_uniform = R_uniform;
        args.R_max = R_uniform;
        args.n_blks = n_blks;
        args.n_blks_max = pages_per_seq * 16u;
        args.max_pages = pages_per_seq;
        args.P_max = P_max;
        args.kv_src_idx = kv_src_idx;
        args.n_tgs_per_q = 4u;
        args.shared_blocks = (shared_blocks != 0);
        args.paged = true;

        [cb beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!disp->encode_verify_postcand_soa_4tg(enc, at, args, &err)) {
            [enc endEncoding];
            [cb endCommandBuffer];
            [q4 removeResidencySet:rset];
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        [enc endEncoding];
        [cb endCommandBuffer];

        if (!omlx::v41::p5::submit_and_wait_mtl4(dev, q4, cb, &err)) {
            [q4 removeResidencySet:rset];
            omlx::v41::p5::write_c_err(err_buf, err_buf_len, err);
            return -1;
        }
        if (out_scores_u16) {
            std::memcpy(out_scores_u16, b_sc.contents, size_t(total_q) * n_blks * 8u * sizeof(uint16_t));
        }
        std::memcpy(out_idx, b_out.contents, size_t(total_q) * kIdxTopK * sizeof(int32_t));
        [q4 removeResidencySet:rset];
        return 0;
    }
}

} // extern "C"
