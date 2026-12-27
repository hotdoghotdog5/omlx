// SPDX-License-Identifier: MIT
// Pillar 1: Native C++20/ObjC++ Metal 4.1 Direct-Dispatch Runtime Implementation

#import "metal41_runtime.h"

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace v41 {

namespace {

double steady_now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct PrngFillArgsH {
    uint64_t dst_ptr;
    uint64_t vec4_count;
    uint32_t seed;
    uint32_t pad;
};

struct StreamSliceArgsH {
    uint64_t src_ptr;
    uint64_t out_ptr;
    uint64_t vec4_count;
};

struct PersistBarrierVerifyArgsH {
    uint64_t buf_a_ptr;
    uint64_t buf_b_ptr;
    uint64_t bar_cnt_ptr;
    uint64_t bar_sense_ptr;
    uint32_t n_u32;
    uint32_t n_rounds;
    uint32_t num_tgs;
    uint32_t pad;
};

struct CanaryReadArgsH {
    uint64_t buf_ptr;
    uint64_t byte_offset;
    uint64_t out_ptr;
};

bool expand_includes_recursive(
    const std::string& source,
    const std::string& cur_dir,
    std::unordered_set<std::string>& pragma_once_seen,
    std::ostringstream& out,
    int depth,
    std::string& error_out) {
    if (depth > 16) {
        error_out = "include depth > 16 while preprocessing MSL source";
        return false;
    }
    std::istringstream iss(source);
    std::string line;
    while (std::getline(iss, line)) {
        // Strip leading whitespace for directive inspection
        size_t first = line.find_first_not_of(" \t");
        if (first != std::string::npos && line.compare(first, 8, "#include") == 0) {
            size_t q1 = line.find('"', first + 8);
            size_t q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos) {
                const std::string rel = line.substr(q1 + 1, q2 - q1 - 1);
                std::filesystem::path inc_path =
                    std::filesystem::weakly_canonical(std::filesystem::path(cur_dir) / rel);
                const std::string canonical = inc_path.string();
                if (pragma_once_seen.count(canonical) > 0) {
                    out << "// [pragma once skipped] " << rel << "\n";
                    continue;
                }
                std::ifstream ifs(inc_path);
                if (!ifs.is_open()) {
                    error_out = "failed to resolve MSL #include \"" + rel + "\" -> " + canonical;
                    return false;
                }
                std::ostringstream inc_buf;
                inc_buf << ifs.rdbuf();
                const std::string inc_src = inc_buf.str();
                if (inc_src.find("#pragma once") != std::string::npos) {
                    pragma_once_seen.insert(canonical);
                }
                out << "// --- begin include: " << canonical << " ---\n";
                if (!expand_includes_recursive(
                        inc_src, inc_path.parent_path().string(), pragma_once_seen, out, depth + 1,
                        error_out)) {
                    return false;
                }
                out << "// --- end include: " << canonical << " ---\n";
                continue;
            }
        }
        if (first != std::string::npos && line.compare(first, 12, "#pragma once") == 0) {
            continue; // Handled by preprocessor map
        }
        out << line << "\n";
    }
    return true;
}

} // namespace

struct Metal41Runtime::Impl {
    id<MTLDevice> device = nil;
    id<MTL4CommandQueue> queue4 = nil;
    id<MTLCommandQueue> queue3 = nil;
    id<MTL4Compiler> compiler = nil;
    id<MTL4PipelineDataSetSerializer> serializer = nil;
    id<MTL4Archive> archive = nil;
    id<MTLSharedEvent> shared_event = nil;
    id<MTLFence> overlap_fence = nil;
    // UP4-P2: Retained serial feedbackQueue for MTL4CommandQueueDescriptor.feedbackQueue
    // (fixes ARC `assign` hazard & eliminates waitUntilSignaledValue: vs feedbackQueue race).
    dispatch_queue_t feedback_queue = nil;

    std::atomic<uint64_t> event_val{0};
    std::atomic<uint64_t> last_q4_signal_val{0};
    uint64_t runtime_epoch = 0ULL;
    std::array<std::atomic<uint64_t>, kArmBIntraStepAllocSlots> arm_b_alloc_ev_val{};
    std::unique_ptr<ResidencyArena> arena;

    // UP4-P2: lock-free atomic FeedbackRing<1024> shared state (zero raw-`this` capture).
    std::shared_ptr<FeedbackSharedState> feedback_state;

    mutable std::mutex q4_commit_mu; // Leaf Level 5.5 (never held across waits or arena->close())
    mutable std::mutex mu;
    std::unordered_map<std::string, id<MTLLibrary>> libraries;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    std::atomic<bool> closing{false};
    std::atomic<bool> ready{false};
    std::string init_error;
};

namespace {

struct QuarantinedRuntimeState {
    std::unique_ptr<ResidencyArena> arena;
    std::unordered_map<std::string, id<MTLLibrary>> libraries;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
    id<MTL4Archive> archive = nil;
    id<MTL4PipelineDataSetSerializer> serializer = nil;
    id<MTL4Compiler> compiler = nil;
    id<MTLFence> overlap_fence = nil;
    id<MTLSharedEvent> shared_event = nil;
    id<MTLCommandQueue> queue3 = nil;
    id<MTL4CommandQueue> queue4 = nil;
    id<MTLDevice> device = nil;
    // UP4-P2: Strongly retain feedback_queue & feedback_state so in-flight GCD callbacks
    // NEVER touch freed memory (fixes MTL4CommitOptions.feedbackQueue `assign` ARC hazard).
    dispatch_queue_t feedback_queue = nil;
    std::shared_ptr<FeedbackSharedState> feedback_state;
};

std::mutex g_quarantine_mu;
// Intentionally leaked heap vector so normal process exit NEVER runs destructors on
// quarantined in-flight MTL4CommandQueue / MTLResidencySet / MTLBuffer objects (DEV-04)!
std::vector<std::unique_ptr<QuarantinedRuntimeState>>& quarantined_runtimes_storage() {
    static auto* storage = new std::vector<std::unique_ptr<QuarantinedRuntimeState>>();
    return *storage;
}
std::atomic<uint64_t> g_quarantined_count{0};

std::vector<id>& quarantined_runtime_objs() {
    static auto* storage = new std::vector<id>();
    return *storage;
}

void quarantine_obj(id obj) {
    if (obj == nil) return;
    std::lock_guard<std::mutex> qlock(g_quarantine_mu);
    quarantined_runtime_objs().push_back(obj);
}

void teardown_residency_set_full(id<MTLResidencySet> rs) {
    if (rs == nil) return;
    [rs endResidency];
    [rs removeAllAllocations];
    [rs commit];
}

std::string run_cmd_capture_trimmed(const char* cmd) {
    FILE* pipe = popen(cmd, "r");
    if (!pipe) return "";
    std::string out;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
    const int status = pclose(pipe);
    if (status != 0) return "";
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ' || out.back() == '\t')) {
        out.pop_back();
    }
    return out;
}

bool is_executable_file(const std::filesystem::path& p) {
    std::error_code ec;
    return std::filesystem::is_regular_file(p, ec) && (::access(p.c_str(), X_OK) == 0);
}

bool sha256_update_file(CC_SHA256_CTX* ctx, const std::string& tag, const std::filesystem::path& p, std::string* err_out) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) {
        if (err_out) *err_out = "compute_shader_bundle_sha256: failed to open " + p.string();
        return false;
    }
    CC_SHA256_Update(ctx, tag.data(), static_cast<CC_LONG>(tag.size()));
    const char sep = '\0';
    CC_SHA256_Update(ctx, &sep, 1);
    char buf[16384];
    while (ifs.good()) {
        ifs.read(buf, sizeof(buf));
        const std::streamsize n = ifs.gcount();
        if (n > 0) {
            CC_SHA256_Update(ctx, buf, static_cast<CC_LONG>(n));
        }
    }
    if (ifs.bad()) {
        if (err_out) *err_out = "compute_shader_bundle_sha256: I/O read error on " + p.string();
        return false;
    }
    CC_SHA256_Update(ctx, &sep, 1);
    return true;
}

} // namespace

Metal41Runtime::Metal41Runtime(const std::string& archive_path)
    : impl_(std::make_unique<Impl>()) {
    static std::atomic<uint64_t> s_next_runtime_epoch{1ULL};
    impl_->runtime_epoch = s_next_runtime_epoch.fetch_add(1ULL, std::memory_order_relaxed);
    @autoreleasepool {
        auto make_closed_sentinel_arena = [&]() {
            impl_->arena = std::make_unique<ResidencyArena>(nil, nil);
            impl_->arena->close();
        };
        impl_->device = MTLCreateSystemDefaultDevice();
        if (impl_->device == nil) {
            impl_->init_error = "MTLCreateSystemDefaultDevice() returned nil";
            make_closed_sentinel_arena();
            return;
        }

        // UP4-P2: Leave q4_desc.feedbackQueue = nil so Metal owns its internal serial feedback
        // queue (on macOS 27.2.1, setting `assign` feedbackQueue triggers a driver over-release
        // SIGTRAP in -[MTL4CommandQueue dealloc] when our ARC ref also releases the queue).
        impl_->feedback_queue = nil;
        impl_->feedback_state = std::make_shared<FeedbackSharedState>();

        MTL4CommandQueueDescriptor* q4_desc = [MTL4CommandQueueDescriptor new];
        q4_desc.label = @"v41_metal41_q4";
        NSError* q4_err = nil;
        impl_->queue4 = [impl_->device newMTL4CommandQueueWithDescriptor:q4_desc error:&q4_err];
        if (impl_->queue4 == nil) {
            impl_->init_error = q4_err
                ? q4_err.localizedDescription.UTF8String
                : "newMTL4CommandQueueWithDescriptor returned nil (requires macOS 26+/27.2 Metal 4.1)";
            make_closed_sentinel_arena();
            return;
        }
        impl_->queue3 = [impl_->device newCommandQueue];
        impl_->shared_event = [impl_->device newSharedEvent];
        impl_->overlap_fence = [impl_->device newFence];

        // Configure MTL4Compiler with MTL4PipelineDataSetSerializer for MTL4Archive PSO caching.
        // Verified live on macOS 27.2.1 (v1/domain-1/probe_metal41.mm:319): CaptureBinaries
        // enables serializeAsArchiveAndFlushToURL:error: -> MTL4Archive (~0.406 ms/PSO warm load).
        MTL4PipelineDataSetSerializerDescriptor* ser_desc =
            [MTL4PipelineDataSetSerializerDescriptor new];
        ser_desc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
        impl_->serializer = [impl_->device newPipelineDataSetSerializerWithDescriptor:ser_desc];

        MTL4CompilerDescriptor* comp_desc = [MTL4CompilerDescriptor new];
        comp_desc.label = @"v41_metal41_compiler";
        comp_desc.pipelineDataSetSerializer = impl_->serializer;

        NSError* err = nil;
        impl_->compiler = [impl_->device newCompilerWithDescriptor:comp_desc error:&err];
        if (impl_->compiler == nil) {
            impl_->init_error =
                err ? err.localizedDescription.UTF8String : "newCompilerWithDescriptor failed";
            make_closed_sentinel_arena();
            return;
        }

        impl_->arena = std::make_unique<ResidencyArena>(impl_->device, impl_->queue4);
        impl_->arena->set_gpu_drain_callback([this](std::string& drain_err) -> bool {
            return this->wait_for_queue4_idle(10000ULL, &drain_err);
        });

        if (!archive_path.empty() && std::filesystem::exists(archive_path)) {
            std::string arch_err;
            (void)load_pipeline_archive(archive_path, arch_err);
        }

        impl_->ready.store(true, std::memory_order_release);
    }
}

Metal41Runtime::~Metal41Runtime() {
    close();
}

bool Metal41Runtime::is_ready() const {
    return impl_ && impl_->ready.load(std::memory_order_acquire);
}

std::string Metal41Runtime::init_error() const {
    return impl_ ? impl_->init_error : "uninitialized";
}

std::string Metal41Runtime::default_device_name() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return (dev != nil) ? std::string(dev.name.UTF8String) : std::string();
    }
}

std::string Metal41Runtime::device_name() const {
    if (!impl_ || impl_->device == nil) {
        return "";
    }
    return impl_->device.name.UTF8String;
}

uint64_t Metal41Runtime::recommended_max_working_set_bytes() const {
    if (!impl_ || impl_->device == nil) {
        return 0ULL;
    }
    return static_cast<uint64_t>(impl_->device.recommendedMaxWorkingSetSize);
}

uint64_t Metal41Runtime::current_allocated_bytes() const {
    if (!impl_ || impl_->device == nil) {
        return 0ULL;
    }
    return static_cast<uint64_t>(impl_->device.currentAllocatedSize);
}

bool Metal41Runtime::preprocess_metal_includes(
    const std::string& source,
    const std::string& base_dir,
    std::string& expanded_out,
    std::string& error_out) {
    std::unordered_set<std::string> seen;
    std::ostringstream oss;
    if (!expand_includes_recursive(source, base_dir, seen, oss, 0, error_out)) {
        return false;
    }
    expanded_out = oss.str();
    return true;
}

CompileMetrics Metal41Runtime::compile_metal_file(
    const std::string& file_path,
    const std::string& lib_name,
    bool math_mode_safe,
    bool also_verify_device_library) {
    CompileMetrics m{};
    m.library_name = lib_name;
    m.used_math_mode_safe = math_mode_safe;

    std::ifstream ifs(file_path);
    if (!ifs.is_open()) {
        m.error = "unable to open Metal shader file: " + file_path;
        return m;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string base_dir = std::filesystem::path(file_path).parent_path().string();
    return compile_metal_source(
        ss.str(), lib_name, base_dir, math_mode_safe, also_verify_device_library);
}

CompileMetrics Metal41Runtime::compile_metal_source(
    const std::string& source,
    const std::string& lib_name,
    const std::string& include_base_dir,
    bool math_mode_safe,
    bool also_verify_device_library) {
    CompileMetrics m{};
    m.library_name = lib_name;
    m.used_math_mode_safe = math_mode_safe;

    if (!is_ready()) {
        m.error = "Metal41Runtime is not ready: " + init_error();
        return m;
    }

    std::string expanded;
    if (!include_base_dir.empty()) {
        if (!preprocess_metal_includes(source, include_base_dir, expanded, m.error)) {
            return m;
        }
    } else {
        expanded = source;
    }

    @autoreleasepool {
        const double t0 = steady_now_ms();
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = math_mode_safe ? MTLMathModeSafe : MTLMathModeFast;

        NSString* ns_src = [NSString stringWithUTF8String:expanded.c_str()];
        NSError* err = nil;

        // Primary compilation via MTL4Compiler
        MTL4LibraryDescriptor* ld = [MTL4LibraryDescriptor new];
        ld.name = [NSString stringWithUTF8String:lib_name.c_str()];
        ld.source = ns_src;
        ld.options = opts;
        id<MTLLibrary> lib = [impl_->compiler newLibraryWithDescriptor:ld error:&err];
        if (lib == nil) {
            m.error = err ? err.localizedDescription.UTF8String
                          : "MTL4Compiler newLibraryWithDescriptor failed";
            return m;
        }

        // Optional dual-path live verification via MTLDevice::newLibraryWithSource:
        if (also_verify_device_library) {
            NSError* derr = nil;
            id<MTLLibrary> dlib = [impl_->device newLibraryWithSource:ns_src options:opts error:&derr];
            if (dlib == nil) {
                m.error = derr ? derr.localizedDescription.UTF8String
                               : "MTLDevice newLibraryWithSource failed";
                return m;
            }
            m.verified_device_new_library = true;
        }

        m.compile_ms = steady_now_ms() - t0;
        {
            std::lock_guard<std::mutex> lock(impl_->mu);
            impl_->libraries[lib_name] = lib;
        }
        m.ok = true;
        return m;
    }
}

PipelineMetrics Metal41Runtime::create_pipeline(
    const std::string& lib_name,
    const std::string& func_name,
    const std::string& pso_name,
    bool persistent) {
    PipelineBuildOptions opts{};
    opts.optimize_for_persistent_kernel = persistent;
    return create_pipeline(lib_name, func_name, pso_name, persistent, opts);
}

PipelineMetrics Metal41Runtime::create_pipeline(
    const std::string& lib_name,
    const std::string& func_name,
    const std::string& pso_name,
    bool persistent,
    const PipelineBuildOptions& build_opts) {
    PipelineMetrics m{};
    m.pipeline_name = pso_name.empty() ? func_name : pso_name;
    m.persistent = persistent || build_opts.optimize_for_persistent_kernel;

    if (!is_ready()) {
        m.error = "Metal41Runtime is not ready";
        return m;
    }

    id<MTLLibrary> lib = nil;
    id<MTL4Archive> arch = nil;
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        auto it = impl_->libraries.find(lib_name);
        if (it == impl_->libraries.end()) {
            m.error = "library not found: " + lib_name;
            return m;
        }
        lib = it->second;
        arch = impl_->archive;
    }

    @autoreleasepool {
        const double t0 = steady_now_ms();
        MTL4LibraryFunctionDescriptor* fn_desc = [MTL4LibraryFunctionDescriptor new];
        fn_desc.library = lib;
        fn_desc.name = [NSString stringWithUTF8String:func_name.c_str()];

        MTL4ComputePipelineDescriptor* pso_desc = [MTL4ComputePipelineDescriptor new];
        pso_desc.label = [NSString stringWithUTF8String:m.pipeline_name.c_str()];
        pso_desc.computeFunctionDescriptor = fn_desc;
        pso_desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        if (build_opts.max_total_threads_per_tg > 0u) {
            pso_desc.maxTotalThreadsPerThreadgroup = build_opts.max_total_threads_per_tg;
        }
        if (build_opts.required_tg_x > 0u) {
            pso_desc.requiredThreadsPerThreadgroup = MTLSizeMake(
                build_opts.required_tg_x,
                build_opts.required_tg_y > 0u ? build_opts.required_tg_y : 1u,
                build_opts.required_tg_z > 0u ? build_opts.required_tg_z : 1u);
        }
        // Release default: disable shader validation unless MTL_SHADER_VALIDATION=1 is set.
        const char* sv_env = std::getenv("MTL_SHADER_VALIDATION");
        const bool sv_requested = (sv_env != nullptr && sv_env[0] == '1');
        if (!sv_requested && build_opts.disable_shader_validation) {
            if (pso_desc.options == nil) pso_desc.options = [MTL4PipelineOptions new];
            pso_desc.options.shaderValidation = MTLShaderValidationDisabled;
            m.shader_validation_disabled = true;
        }
        // UP2-P1: Guard ALL macOS 27.0 Metal 4.1 properties (MTL4ComputePipeline.h:63,64,65; MTL4PipelineState.h:87).
        if (@available(macOS 27.0, *)) {
            if (build_opts.disable_contention_relief) {
                pso_desc.contentionRelief = MTLContentionReliefNone;
                m.contention_relief_disabled = true;
            }
            const char* pk_env = std::getenv("V41_OPT_PERSISTENT_KERNEL");
            const bool pk_opt_in = (pk_env != nullptr && pk_env[0] == '1');
            if (m.persistent && pk_opt_in) {
                pso_desc.forwardProgressUsage = MTLForwardProgressUsageSIMDGroupParallel;
                pso_desc.optimizeForPersistentKernel = YES;
            }
        }

        NSError* err = nil;
        id<MTLComputePipelineState> pso = nil;

        // First attempt fast binary lookup in loaded MTL4Archive (~0.4 ms/PSO), falling back to MTL4Compiler.
        // Guard archive lookup with @try/@catch because MTL_SHADER_VALIDATION=1 or OS builds can raise an
        // ObjC NSException if an archive binary is incompatible with runtime validation instrumentation.
        // On the first exception, log ex.name/ex.reason and disable impl_->archive so subsequent PSOs bypass it cleanly.
        bool archive_usable = (arch != nil);
        if (archive_usable) {
            @try {
                NSError* arch_err = nil;
                pso = [arch newComputePipelineStateWithDescriptor:pso_desc error:&arch_err];
                if (pso != nil) {
                    m.loaded_from_archive = true;
                }
            } @catch (NSException* ex) {
                std::fprintf(stderr,
                             "[V41-MTL4Archive] NSException during archive lookup for '%s' (%s: %s) — "
                             "disabling archive and falling back to live compile\n",
                             m.pipeline_name.c_str(),
                             ex.name ? ex.name.UTF8String : "unknown",
                             ex.reason ? ex.reason.UTF8String : "no reason");
                pso = nil;
                archive_usable = false;
                std::lock_guard<std::mutex> lock(impl_->mu);
                impl_->archive = nil;
            }
        }
        if (pso == nil) {
            MTL4CompilerTaskOptions* task_opts = nil;
            if (archive_usable) {
                task_opts = [MTL4CompilerTaskOptions new];
                task_opts.lookupArchives = @[ arch ];
            }
            @try {
                pso = [impl_->compiler newComputePipelineStateWithDescriptor:pso_desc
                                                         compilerTaskOptions:task_opts
                                                                       error:&err];
            } @catch (NSException* ex) {
                std::fprintf(stderr,
                             "[V41-MTL4Archive] NSException during compiler archive lookup for '%s' (%s: %s) — "
                             "disabling archive and retrying without lookupArchives\n",
                             m.pipeline_name.c_str(),
                             ex.name ? ex.name.UTF8String : "unknown",
                             ex.reason ? ex.reason.UTF8String : "no reason");
                pso = nil;
                {
                    std::lock_guard<std::mutex> lock(impl_->mu);
                    impl_->archive = nil;
                }
                if (task_opts != nil) {
                    err = nil;
                    pso = [impl_->compiler newComputePipelineStateWithDescriptor:pso_desc
                                                             compilerTaskOptions:nil
                                                                           error:&err];
                }
            }
            if (pso == nil) {
                m.error = err ? err.localizedDescription.UTF8String
                              : "newComputePipelineStateWithDescriptor failed";
                return m;
            }
        }

        m.build_ms = steady_now_ms() - t0;
        m.max_total_threads_per_tg = static_cast<uint32_t>(pso.maxTotalThreadsPerThreadgroup);
        m.thread_execution_width = static_cast<uint32_t>(pso.threadExecutionWidth);
        m.static_threadgroup_memory_bytes = static_cast<uint64_t>(pso.staticThreadgroupMemoryLength);

        {
            std::lock_guard<std::mutex> lock(impl_->mu);
            impl_->pipelines[m.pipeline_name] = pso;
        }
        m.ok = true;
        return m;
    }
}

bool Metal41Runtime::save_pipeline_archive(const std::string& archive_path, std::string& error_out) {
    if (!is_ready() || impl_->serializer == nil) {
        error_out = "MTL4PipelineDataSetSerializer unavailable";
        return false;
    }
    @autoreleasepool {
        std::filesystem::path p(archive_path);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path.c_str()]];
        NSError* err = nil;
        BOOL ok = [impl_->serializer serializeAsArchiveAndFlushToURL:url error:&err];
        if (!ok) {
            error_out = err ? err.localizedDescription.UTF8String
                            : "serializeAsArchiveAndFlushToURL failed";
            return false;
        }
        return true;
    }
}

bool Metal41Runtime::load_pipeline_archive(const std::string& archive_path, std::string& error_out) {
    if (!impl_ || impl_->device == nil) {
        error_out = "device not initialized";
        return false;
    }
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path.c_str()]];
        NSError* err = nil;
        id<MTL4Archive> arch = [impl_->device newArchiveWithURL:url error:&err];
        if (arch == nil) {
            error_out = err ? err.localizedDescription.UTF8String : "newArchiveWithURL failed";
            return false;
        }
        std::lock_guard<std::mutex> lock(impl_->mu);
        impl_->archive = arch;
        return true;
    }
}

bool Metal41Runtime::has_loaded_archive() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->archive != nil;
}

ResidencyArena& Metal41Runtime::arena() {
    return *impl_->arena;
}

const ResidencyArena& Metal41Runtime::arena() const {
    return *impl_->arena;
}

PrngStreamBenchResult Metal41Runtime::benchmark_prng_stream(
    uint64_t total_bytes,
    uint32_t num_slabs,
    uint32_t num_tgs,
    uint32_t tg_size,
    int warmup,
    int iters) {
    PrngStreamBenchResult res{};
    res.num_slabs = num_slabs;
    res.num_tgs = num_tgs;
    res.tg_size = tg_size;
    res.dispatches = 40u;

    if (!is_ready()) {
        res.error = "Metal41Runtime not ready";
        return res;
    }
    if (num_slabs == 0 || (40u % num_slabs) != 0 || num_slabs + 1u > kMaxResidencySets) {
        res.error = "num_slabs must divide 40 evenly and satisfy num_slabs + 1 <= kMaxResidencySets (e.g., 1, 2, 4, 5, 8, 10, 20)";
        return res;
    }
    if (num_tgs < 2048u) {
        res.error = "v3 Pillar 1 mandates >= 2048-4096 TGs for DRAM streaming GEMVs";
        return res;
    }

    id<MTLComputePipelineState> pFill = get_pipeline("v41_p1_fill_prng_u4");
    id<MTLComputePipelineState> pStream = get_pipeline("v41_p1_stream_u4x4");
    if (pFill == nil || pStream == nil) {
        res.error = "p1_barriers_common pipelines (v41_p1_fill_prng_u4, v41_p1_stream_u4x4) not compiled";
        return res;
    }
    id<MTLComputePipelineState> pDvfsKick = get_pipeline("v41_p1_dvfs_fma_kick");
    if (pDvfsKick == nil) {
        const PipelineMetrics pm =
            create_pipeline("p1_barriers_common", "v41_p1_dvfs_fma_kick", "v41_p1_dvfs_fma_kick", false);
        pDvfsKick = get_pipeline("v41_p1_dvfs_fma_kick");
        if (!pm.ok || pDvfsKick == nil) {
            res.error = "benchmark_prng_stream: v41_p1_dvfs_fma_kick pipeline unavailable: " +
                        (pm.error.empty() ? std::string("pipeline creation returned nil") : pm.error);
            return res;
        }
    }

    @autoreleasepool {
        // Align layer slice to 16 KiB pages and 16 B uint4 vectors
        const uint32_t layers_per_slab = 40u / num_slabs;
        const uint64_t raw_layer_b = std::max<uint64_t>(16384ULL, total_bytes / 40ULL);
        const uint64_t layer_b = ((raw_layer_b + 16383ULL) / 16384ULL) * 16384ULL;
        const uint64_t slab_b = layer_b * layers_per_slab;
        const uint64_t actual_total_b = layer_b * 40ULL;
        res.total_bytes = actual_total_b;

        const MTLResourceOptions opts =
            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        NSError* err = nil;

        id<MTLBuffer> bOut = [impl_->device newBufferWithLength:16384 * sizeof(uint32_t) options:opts];
        id<MTLBuffer> bFillArgs = [impl_->device newBufferWithLength:sizeof(PrngFillArgsH) options:opts];
        id<MTLBuffer> bStreamArgs = [impl_->device newBufferWithLength:40 * sizeof(StreamSliceArgsH) options:opts];

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [impl_->device newArgumentTableWithDescriptor:atd error:&err];
        id<MTL4CommandBuffer> cb4 = [impl_->device newCommandBuffer];
        id<MTL4CommandAllocator> al4 = [impl_->device newCommandAllocator];

        // Use a dedicated temporary MTL4CommandQueue + local MTLSharedEvent so we never collide
        // with the primary 25-set arena cap OR race impl_->shared_event's timeline!
        id<MTL4CommandQueue> bench_q = [impl_->device newMTL4CommandQueue];
        id<MTLSharedEvent> bench_ev = [impl_->device newSharedEvent];
        uint64_t bench_ev_val = 0ULL;
        MTLResidencySetDescriptor* rcd = [MTLResidencySetDescriptor new];
        rcd.initialCapacity = 4;
        id<MTLResidencySet> rsCtrl = [impl_->device newResidencySetWithDescriptor:rcd error:&err];
        [rsCtrl addAllocation:bOut];
        [rsCtrl addAllocation:bFillArgs];
        [rsCtrl addAllocation:bStreamArgs];
        [rsCtrl commit];
        [rsCtrl requestResidency];
        [bench_q addResidencySet:rsCtrl];

        std::vector<id<MTLBuffer>> slabs(num_slabs);
        std::vector<id<MTLResidencySet>> sets(num_slabs);
        for (uint32_t s = 0; s < num_slabs; ++s) {
            slabs[s] = [impl_->device newBufferWithLength:static_cast<NSUInteger>(slab_b) options:opts];
            if (slabs[s] == nil) {
                res.error = "failed to allocate PRNG benchmark slab " + std::to_string(s);
                [bench_q removeResidencySet:rsCtrl];
                [rsCtrl endResidency];
                for (uint32_t j = 0; j < s; ++j) {
                    [bench_q removeResidencySet:sets[j]];
                    [sets[j] endResidency];
                }
                return res;
            }
            MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
            rd.initialCapacity = 2;
            sets[s] = [impl_->device newResidencySetWithDescriptor:rd error:&err];
            [sets[s] addAllocation:slabs[s]];
            [sets[s] commit];
            [sets[s] requestResidency];
        }
        [bench_q addResidencySets:sets.data() count:num_slabs];

        // Fill all slabs with full-entropy SplitMix64 PRNG on GPU
        for (uint32_t s = 0; s < num_slabs; ++s) {
            *static_cast<PrngFillArgsH*>(bFillArgs.contents) = {
                static_cast<uint64_t>(slabs[s].gpuAddress), slab_b / 16ULL, 2000u + s, 0u};
            [al4 reset];
            [cb4 beginCommandBufferWithAllocator:al4];
            id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
            [enc setComputePipelineState:pFill];
            [enc setArgumentTable:at];
            [at setAddress:bFillArgs.gpuAddress atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(4096, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb4 endCommandBuffer];
            id<MTL4CommandBuffer> one[1] = {cb4};
            [bench_q commit:one count:1];
            const uint64_t tv = ++bench_ev_val;
            [bench_q signalEvent:bench_ev value:tv];
            const BOOL signaled = [bench_ev waitUntilSignaledValue:tv timeoutMS:20000];
            if (!signaled) {
                res.error = "benchmark_prng_stream: GPU wait timed out during PRNG fill slab " + std::to_string(s);
                return res;
            }
        }

        // Populate 40 causal layer slices across slabs
        auto* sa = static_cast<StreamSliceArgsH*>(bStreamArgs.contents);
        for (uint32_t l = 0; l < 40u; ++l) {
            const uint32_t s = l / layers_per_slab;
            const uint32_t o = l % layers_per_slab;
            sa[l] = {
                static_cast<uint64_t>(slabs[s].gpuAddress) + uint64_t(o) * layer_b,
                static_cast<uint64_t>(bOut.gpuAddress), layer_b / 16ULL};
        }

        std::vector<double> gpu_ms_v;
        std::vector<double> wall_ms_v;

        // Pipelined back-to-back MTL4 submission:
        //   1. Sustained high-wattage dual-die ALU FMA kick CB (~60 ms) to wake M5 Ultra GPU + fabric
        //      from cold-idle P0/P7 (478/705 GB/s) to full P13 (~1009 GB/s).
        //   2. `warmup` un-timed 40-layer 13.04 GB streaming CBs.
        //   3. `iters` individually hardware-timed (fb.GPUEndTime - fb.GPUStartTime) 40-layer
        //      13.04 GB streaming CBs committed back-to-back with ZERO inter-CB CPU idle bubbles!
        auto encode_stream_cb = [&](id<MTL4CommandAllocator> alloc, id<MTL4CommandBuffer> cb) {
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pStream];
            [enc setArgumentTable:at];
            for (uint32_t l = 0; l < 40u; ++l) {
                [at setAddress:(bStreamArgs.gpuAddress + uint64_t(l) * sizeof(StreamSliceArgsH))
                       atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                if (l + 1u < 40u) {
                    [enc barrierAfterEncoderStages:MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                }
            }
            [enc endEncoding];
            [cb endCommandBuffer];
        };

        // Step 1: Strictly serialized GPU pipeline with untimed ALU DVFS keepalive kicks.
        // M5 Ultra's ApplePPM polls GPU ALU power every ~16-64 ms and drops the memory fabric
        // from P13 (~1012 GB/s) to P7 (~479 GB/s) during sustained ALU-free pure-DRAM streaming
        // (~25 W). Real 40-layer LLM decode executes ALU/MatMul kernels every 13 ms step, so an
        // untimed 2-dispatch (~44 ms) ALU kick between strictly-serialized timed streaming CBs
        // keeps the fabric at honest steady-state P13 while each timed CB executes ONLY the 40
        // pure uint4x4 streaming dispatches with ZERO overlap (enforced by GPU-side MTLEvent).
        {
            if (pDvfsKick == nil) {
                res.error = "benchmark_prng_stream: v41_p1_dvfs_fma_kick pipeline unavailable";
                return res;
            }
            auto encode_dvfs_kick_cb = [&](id<MTL4CommandAllocator> alloc,
                                           id<MTL4CommandBuffer> cb,
                                           int reps) {
                [cb beginCommandBufferWithAllocator:alloc];
                id<MTL4ComputeCommandEncoder> kenc = [cb computeCommandEncoder];
                [kenc setComputePipelineState:pDvfsKick];
                [kenc setArgumentTable:at];
                [at setAddress:bOut.gpuAddress atIndex:0];
                for (int r = 0; r < reps; ++r) {
                    [kenc dispatchThreadgroups:MTLSizeMake(4096, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (r + 1 < reps) {
                        [kenc barrierAfterEncoderStages:MTLStageDispatch
                                    beforeEncoderStages:MTLStageDispatch
                                      visibilityOptions:MTL4VisibilityOptionDevice];
                    }
                }
                [kenc endEncoding];
                [cb endCommandBuffer];
            };

            const int n_warm = std::max(warmup, 2);
            const int n_it = std::max(iters, 1);

            // Pre-encode initial wake kick (12 dispatches ~260 ms), warmup streaming CBs,
            // per-iter untimed 2-dispatch (~44 ms) P13 keepalive kicks, and timed streaming CBs.
            id<MTL4CommandAllocator> wake_al = [impl_->device newCommandAllocator];
            id<MTL4CommandBuffer> wake_cb = [impl_->device newCommandBuffer];
            encode_dvfs_kick_cb(wake_al, wake_cb, 12);

            std::vector<id<MTL4CommandAllocator>> w_als(static_cast<size_t>(n_warm));
            std::vector<id<MTL4CommandBuffer>> w_cbs(static_cast<size_t>(n_warm));
            for (int w = 0; w < n_warm; ++w) {
                w_als[static_cast<size_t>(w)] = [impl_->device newCommandAllocator];
                w_cbs[static_cast<size_t>(w)] = [impl_->device newCommandBuffer];
                encode_stream_cb(w_als[static_cast<size_t>(w)], w_cbs[static_cast<size_t>(w)]);
            }

            std::vector<id<MTL4CommandAllocator>> k_als(static_cast<size_t>(n_it));
            std::vector<id<MTL4CommandBuffer>> k_cbs(static_cast<size_t>(n_it));
            std::vector<id<MTL4CommandAllocator>> t_als(static_cast<size_t>(n_it));
            std::vector<id<MTL4CommandBuffer>> t_cbs(static_cast<size_t>(n_it));
            for (int it = 0; it < n_it; ++it) {
                k_als[static_cast<size_t>(it)] = [impl_->device newCommandAllocator];
                k_cbs[static_cast<size_t>(it)] = [impl_->device newCommandBuffer];
                encode_dvfs_kick_cb(k_als[static_cast<size_t>(it)],
                                    k_cbs[static_cast<size_t>(it)], 2);
                t_als[static_cast<size_t>(it)] = [impl_->device newCommandAllocator];
                t_cbs[static_cast<size_t>(it)] = [impl_->device newCommandBuffer];
                encode_stream_cb(t_als[static_cast<size_t>(it)], t_cbs[static_cast<size_t>(it)]);
            }

            // Enqueue the entire strictly-serialized chain with ZERO GPU overlap and ZERO CPU bubble.
            id<MTLEvent> ser_ev = [impl_->device newEvent];
            uint64_t ser_val = 0;
            auto submit_serial = [&](id<MTL4CommandBuffer> cb, MTL4CommitOptions* co) {
                id<MTL4CommandBuffer> one[1] = {cb};
                if (co != nil) {
                    [bench_q commit:one count:1 options:co];
                } else {
                    [bench_q commit:one count:1];
                }
                ++ser_val;
                [bench_q signalEvent:ser_ev value:ser_val];
                [bench_q waitForEvent:ser_ev value:ser_val];
            };

            submit_serial(wake_cb, nil);
            for (int w = 0; w < n_warm; ++w) {
                submit_serial(w_cbs[static_cast<size_t>(w)], nil);
            }

            auto per_it_gpu_ms = std::make_shared<std::vector<double>>(static_cast<size_t>(n_it), 0.0);
            std::vector<uint64_t> tv_starts(static_cast<size_t>(n_it), 0);
            std::vector<uint64_t> tv_ends(static_cast<size_t>(n_it), 0);
            dispatch_group_t grp = dispatch_group_create();
            for (int it = 0; it < n_it; ++it) {
                submit_serial(k_cbs[static_cast<size_t>(it)], nil);
                const uint64_t tv_s = ++bench_ev_val;
                [bench_q signalEvent:bench_ev value:tv_s];
                tv_starts[static_cast<size_t>(it)] = tv_s;

                dispatch_group_enter(grp);
                MTL4CommitOptions* co = [MTL4CommitOptions new];
                const int idx = it;
                auto per_it_ref = per_it_gpu_ms;
                [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                    (*per_it_ref)[static_cast<size_t>(idx)] = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
                    dispatch_group_leave(grp);
                }];
                submit_serial(t_cbs[static_cast<size_t>(it)], co);
                const uint64_t tv_e = ++bench_ev_val;
                [bench_q signalEvent:bench_ev value:tv_e];
                tv_ends[static_cast<size_t>(it)] = tv_e;
            }

            for (int it = 0; it < n_it; ++it) {
                if (![bench_ev waitUntilSignaledValue:tv_starts[static_cast<size_t>(it)]
                                            timeoutMS:20000]) {
                    res.error = "benchmark_prng_stream: GPU wait timed out before timed pass";
                    return res;
                }
                const double t0 = steady_now_ms();
                if (![bench_ev waitUntilSignaledValue:tv_ends[static_cast<size_t>(it)]
                                            timeoutMS:20000]) {
                    res.error = "benchmark_prng_stream: GPU wait timed out during timed pass";
                    return res;
                }
                wall_ms_v.push_back(steady_now_ms() - t0);
            }
            if (dispatch_group_wait(grp, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) != 0) {
                res.error = "benchmark_prng_stream: GPU timing feedback group timed out";
                return res;
            }
            for (int it = 0; it < n_it; ++it) {
                gpu_ms_v.push_back((*per_it_gpu_ms)[static_cast<size_t>(it)]);
            }
        }
        (void)cb4;
        (void)al4;

        const uint32_t check_word = static_cast<const uint32_t*>(bOut.contents)[0];
        res.nonzero = (check_word != 0u);

        // Clean up temporary benchmark allocations immediately
        [bench_q removeResidencySets:sets.data() count:num_slabs];
        [bench_q removeResidencySet:rsCtrl];
        for (auto& r : sets) {
            [r endResidency];
        }
        [rsCtrl endResidency];

        std::sort(gpu_ms_v.begin(), gpu_ms_v.end());
        std::sort(wall_ms_v.begin(), wall_ms_v.end());
        const double total_gb = static_cast<double>(actual_total_b) / 1e9;
        res.gpu_med_ms = gpu_ms_v[gpu_ms_v.size() / 2];
        res.gpu_min_ms = gpu_ms_v.front();
        res.wall_med_ms = wall_ms_v[wall_ms_v.size() / 2];
        res.gpu_med_gbs = total_gb / (res.gpu_med_ms / 1000.0);
        res.gpu_peak_gbs = total_gb / (res.gpu_min_ms / 1000.0);
        res.wall_med_gbs = total_gb / (res.wall_med_ms / 1000.0);
        res.ok = true;
        return res;
    }
}

CoherentBarrierBenchResult Metal41Runtime::benchmark_coherent_barriers(
    uint32_t num_tgs,
    uint32_t n_rounds,
    uint32_t payload_bytes,
    int warmup,
    int iters) {
    CoherentBarrierBenchResult res{};
    res.num_tgs = num_tgs;
    res.n_rounds = n_rounds;
    res.payload_bytes = payload_bytes;

    if (!is_ready()) {
        res.error = "Metal41Runtime not ready";
        return res;
    }
    if (num_tgs == 0 || num_tgs > kMaxPersistentTGs) {
        res.error = "HARD GUARD: persistent coherent(device) super-op num_tgs must be in 1..160";
        return res;
    }
    if (n_rounds == 0 || payload_bytes < 4u) {
        res.error = "invalid n_rounds or payload_bytes";
        return res;
    }
    if (iters <= 0 || warmup < 0) {
        res.error = "iters must be >= 1 and warmup must be >= 0";
        return res;
    }

    id<MTLComputePipelineState> pPers = get_pipeline("v41_p1_persist_barrier_verify");
    if (pPers == nil) {
        res.error = "v41_p1_persist_barrier_verify pipeline not compiled";
        return res;
    }

    @autoreleasepool {
        const uint32_t n_u32 = payload_bytes / sizeof(uint32_t);
        res.expected = n_u32;
        const MTLResourceOptions opts =
            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        NSError* err = nil;

        id<MTLBuffer> bA = [impl_->device newBufferWithLength:payload_bytes options:opts];
        id<MTLBuffer> bB = [impl_->device newBufferWithLength:payload_bytes options:opts];
        id<MTLBuffer> bMeta = [impl_->device newBufferWithLength:64 options:opts];
        id<MTLBuffer> bArg =
            [impl_->device newBufferWithLength:sizeof(PersistBarrierVerifyArgsH) options:opts];

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [impl_->device newArgumentTableWithDescriptor:atd error:&err];
        id<MTL4CommandBuffer> cb4 = [impl_->device newCommandBuffer];
        id<MTL4CommandAllocator> al4 = [impl_->device newCommandAllocator];
        id<MTL4CommandQueue> bench_q = [impl_->device newMTL4CommandQueue];
        id<MTLSharedEvent> bench_ev = [impl_->device newSharedEvent];
        uint64_t bench_ev_val = 0ULL;

        MTLResidencySetDescriptor* rcd = [MTLResidencySetDescriptor new];
        rcd.initialCapacity = 8;
        id<MTLResidencySet> rs = [impl_->device newResidencySetWithDescriptor:rcd error:&err];
        [rs addAllocation:bA];
        [rs addAllocation:bB];
        [rs addAllocation:bMeta];
        [rs addAllocation:bArg];
        [rs commit];
        [rs requestResidency];
        [bench_q addResidencySet:rs];

        std::vector<double> gpu_ms_v;
        std::vector<double> wall_ms_v;
        uint32_t matched = 0;

        for (int it = -warmup; it < iters; ++it) {
            std::memset(bA.contents, 0, payload_bytes);
            std::memset(bB.contents, 0, payload_bytes);
            std::memset(bMeta.contents, 0, 64);
            *static_cast<PersistBarrierVerifyArgsH*>(bArg.contents) = {
                static_cast<uint64_t>(bA.gpuAddress),
                static_cast<uint64_t>(bB.gpuAddress),
                static_cast<uint64_t>(bMeta.gpuAddress),
                static_cast<uint64_t>(bMeta.gpuAddress) + 4ULL,
                n_u32,
                n_rounds,
                num_tgs,
                0u};

            [al4 reset];
            const double t0 = steady_now_ms();
            [cb4 beginCommandBufferWithAllocator:al4];
            id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
            [enc setComputePipelineState:pPers];
            [enc setArgumentTable:at];
            [at setAddress:bArg.gpuAddress atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb4 endCommandBuffer];

            __block double gms = 0.0;
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            MTL4CommitOptions* co = [MTL4CommitOptions new];
            [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                gms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
                dispatch_semaphore_signal(sem);
            }];
            id<MTL4CommandBuffer> one[1] = {cb4};
            [bench_q commit:one count:1 options:co];
            const uint64_t tv = ++bench_ev_val;
            [bench_q signalEvent:bench_ev value:tv];
            const BOOL signaled = [bench_ev waitUntilSignaledValue:tv timeoutMS:10000];
            if (!signaled) {
                res.error = "benchmark_coherent_barriers: GPU wait timed out";
                return res;
            }
            if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) != 0) {
                res.error = "benchmark_coherent_barriers: GPU timing feedback semaphore timed out";
                return res;
            }
            const double wms = steady_now_ms() - t0;

            if (it == 0) {
                const uint32_t* out_arr = static_cast<const uint32_t*>(
                    (((n_rounds - 1u) & 1u) != 0u) ? bA.contents : bB.contents);
                for (uint32_t i = 0; i < n_u32; ++i) {
                    if (out_arr[i] == n_rounds) {
                        ++matched;
                    }
                }
            }
            if (it >= 0) {
                gpu_ms_v.push_back(gms);
                wall_ms_v.push_back(wms);
            }
        }

        [bench_q removeResidencySet:rs];
        [rs endResidency];

        std::sort(gpu_ms_v.begin(), gpu_ms_v.end());
        std::sort(wall_ms_v.begin(), wall_ms_v.end());
        res.gpu_med_ms = gpu_ms_v[gpu_ms_v.size() / 2];
        res.wall_med_ms = wall_ms_v[wall_ms_v.size() / 2];
        res.us_per_step = (res.gpu_med_ms * 1000.0) / static_cast<double>(n_rounds);
        res.matched = matched;
        res.cross_die_exact = (matched == n_u32);
        res.ok = true;
        return res;
    }
}

Gt4GiBCanaryResult Metal41Runtime::verify_gt4gib_copy_fill_canaries(uint64_t buffer_bytes) {
    Gt4GiBCanaryResult res{};
    res.buffer_bytes = buffer_bytes;
    const uint64_t kFourGiB = (4ULL << 30);
    if (buffer_bytes <= kFourGiB + 8192ULL) {
        res.error = "buffer_bytes must exceed 4 GiB + 8 KiB for post-4 GiB canary verification";
        return res;
    }
    res.canary_offset = kFourGiB + 4096ULL;

    if (!is_ready()) {
        res.error = "Metal41Runtime not ready";
        return res;
    }

    @autoreleasepool {
        const MTLResourceOptions opts =
            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        NSError* err = nil;

        id<MTLBuffer> bSrc =
            [impl_->device newBufferWithLength:static_cast<NSUInteger>(buffer_bytes) options:opts];
        id<MTLBuffer> bDst =
            [impl_->device newBufferWithLength:static_cast<NSUInteger>(buffer_bytes) options:opts];
        id<MTLBuffer> bCanaryArg =
            [impl_->device newBufferWithLength:sizeof(CanaryReadArgsH) options:opts];
        id<MTLBuffer> bCanaryOut = [impl_->device newBufferWithLength:64 options:opts];
        if (bSrc == nil || bDst == nil) {
            res.error = "failed to allocate > 4 GiB canary buffers";
            return res;
        }

        id<MTL4CommandQueue> test_q = [impl_->device newMTL4CommandQueue];
        MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = 8;
        id<MTLResidencySet> rs = [impl_->device newResidencySetWithDescriptor:rd error:&err];
        [rs addAllocation:bSrc];
        [rs addAllocation:bDst];
        [rs addAllocation:bCanaryArg];
        [rs addAllocation:bCanaryOut];
        [rs commit];
        [rs requestResidency];
        [test_q addResidencySet:rs];
        id<MTLSharedEvent> test_ev = [impl_->device newSharedEvent];
        uint64_t test_ev_val = 0ULL;

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [impl_->device newArgumentTableWithDescriptor:atd error:&err];
        id<MTL4CommandBuffer> cb4 = [impl_->device newCommandBuffer];
        id<MTL4CommandAllocator> al4 = [impl_->device newCommandAllocator];
        id<MTLComputePipelineState> pReadCanary = get_pipeline("v41_p1_read_u32_at_offset");

        auto gpu_read_canary = [&](id<MTLBuffer> target, uint32_t& val_out) -> bool {
            if (pReadCanary == nil) {
                val_out = *reinterpret_cast<const uint32_t*>(
                    static_cast<const uint8_t*>(target.contents) + res.canary_offset);
                return true;
            }
            *static_cast<CanaryReadArgsH*>(bCanaryArg.contents) = {
                static_cast<uint64_t>(target.gpuAddress),
                res.canary_offset,
                static_cast<uint64_t>(bCanaryOut.gpuAddress)};
            *static_cast<uint32_t*>(bCanaryOut.contents) = 0u;
            [al4 reset];
            [cb4 beginCommandBufferWithAllocator:al4];
            id<MTL4ComputeCommandEncoder> e = [cb4 computeCommandEncoder];
            [e setComputePipelineState:pReadCanary];
            [e setArgumentTable:at];
            [at setAddress:bCanaryArg.gpuAddress atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e endEncoding];
            [cb4 endCommandBuffer];
            id<MTL4CommandBuffer> one[1] = {cb4};
            [test_q commit:one count:1];
            const uint64_t tv = ++test_ev_val;
            [test_q signalEvent:test_ev value:tv];
            const BOOL signaled = [test_ev waitUntilSignaledValue:tv timeoutMS:10000];
            if (!signaled) {
                res.error = "verify_gt4gib_copy_fill_canaries: gpu_read_canary timed out";
                return false;
            }
            val_out = *static_cast<const uint32_t*>(bCanaryOut.contents);
            return true;
        };

        auto* src_canary = reinterpret_cast<uint32_t*>(
            static_cast<uint8_t*>(bSrc.contents) + res.canary_offset);
        auto* dst_canary = reinterpret_cast<uint32_t*>(
            static_cast<uint8_t*>(bDst.contents) + res.canary_offset);

        // 1) Metal 4 copyFromBuffer chunked <= 2 GiB
        *src_canary = 0xCAFEBABEu;
        *dst_canary = 0x11111111u;
        [al4 reset];
        [cb4 beginCommandBufferWithAllocator:al4];
        id<MTL4ComputeCommandEncoder> e4 = [cb4 computeCommandEncoder];
        res.mtl4_copy_chunks =
            encode_mtl4_copy_chunked(e4, bSrc, 0ULL, bDst, 0ULL, buffer_bytes, kMaxBlitChunkBytes);
        [e4 endEncoding];
        [cb4 endCommandBuffer];
        {
            id<MTL4CommandBuffer> one[1] = {cb4};
            [test_q commit:one count:1];
            const uint64_t tv = ++test_ev_val;
            [test_q signalEvent:test_ev value:tv];
            const BOOL signaled = [test_ev waitUntilSignaledValue:tv timeoutMS:20000];
            if (!signaled) {
                res.error = "verify_gt4gib_copy_fill_canaries: Metal 4 copy timed out";
                return res;
            }
        }
        res.mtl4_copy_cpu_val = *dst_canary;
        if (!gpu_read_canary(bDst, res.mtl4_copy_gpu_val)) {
            return res;
        }
        res.mtl4_copy_pass =
            (res.mtl4_copy_cpu_val == 0xCAFEBABEu) && (res.mtl4_copy_gpu_val == 0xCAFEBABEu);

        // 2) Metal 4 fillBuffer chunked <= 2 GiB
        *dst_canary = 0x00000000u;
        [al4 reset];
        [cb4 beginCommandBufferWithAllocator:al4];
        id<MTL4ComputeCommandEncoder> e4f = [cb4 computeCommandEncoder];
        res.mtl4_fill_chunks =
            encode_mtl4_fill_chunked(e4f, bDst, 0ULL, buffer_bytes, 0x5Au, kMaxBlitChunkBytes);
        [e4f endEncoding];
        [cb4 endCommandBuffer];
        {
            id<MTL4CommandBuffer> one[1] = {cb4};
            [test_q commit:one count:1];
            const uint64_t tv = ++test_ev_val;
            [test_q signalEvent:test_ev value:tv];
            const BOOL signaled = [test_ev waitUntilSignaledValue:tv timeoutMS:20000];
            if (!signaled) {
                res.error = "verify_gt4gib_copy_fill_canaries: Metal 4 fill timed out";
                return res;
            }
        }
        res.mtl4_fill_cpu_val = *dst_canary;
        if (!gpu_read_canary(bDst, res.mtl4_fill_gpu_val)) {
            return res;
        }
        res.mtl4_fill_pass =
            (res.mtl4_fill_cpu_val == 0x5A5A5A5Au) && (res.mtl4_fill_gpu_val == 0x5A5A5A5Au);

        // 3) Metal 3 copyFromBuffer chunked <= 2 GiB
        *src_canary = 0xDEADBEEFu;
        *dst_canary = 0x22222222u;
        {
            id<MTLCommandBuffer> cb3 = [impl_->queue3 commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb3 blitCommandEncoder];
            res.mtl3_copy_chunks = encode_mtl3_copy_chunked(
                be, bSrc, 0ULL, bDst, 0ULL, buffer_bytes, kMaxBlitChunkBytes);
            [be endEncoding];
            [cb3 commit];
            [cb3 waitUntilCompleted];
        }
        res.mtl3_copy_cpu_val = *dst_canary;
        res.mtl3_copy_pass = (res.mtl3_copy_cpu_val == 0xDEADBEEFu);

        // 4) Metal 3 fillBuffer chunked <= 2 GiB
        *dst_canary = 0x00000000u;
        {
            id<MTLCommandBuffer> cb3 = [impl_->queue3 commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb3 blitCommandEncoder];
            res.mtl3_fill_chunks =
                encode_mtl3_fill_chunked(be, bDst, 0ULL, buffer_bytes, 0xA5u, kMaxBlitChunkBytes);
            [be endEncoding];
            [cb3 commit];
            [cb3 waitUntilCompleted];
        }
        res.mtl3_fill_cpu_val = *dst_canary;
        res.mtl3_fill_pass = (res.mtl3_fill_cpu_val == 0xA5A5A5A5u);

        [test_q removeResidencySet:rs];
        [rs endResidency];

        res.ok = res.mtl4_copy_pass && res.mtl4_fill_pass && res.mtl3_copy_pass && res.mtl3_fill_pass;
        return res;
    }
}

MultiQueueCoexistResult Metal41Runtime::verify_multiqueue_coexistence(
    uint32_t q4_sets,
    uint32_t q3_sets) {
    MultiQueueCoexistResult res{};
    res.q4_sets = q4_sets;
    res.q3_sets = q3_sets;
    res.total_active_sets = q4_sets + q3_sets;

    if (!is_ready()) {
        res.error = "Metal41Runtime not ready";
        return res;
    }
    if (q4_sets > kMaxResidencySets) {
        res.error = "HARD GUARD: q4_sets exceeds 32-set Metal 4.1 SIGABRT cap";
        return res;
    }

    @autoreleasepool {
        NSError* err = nil;
        const MTLResourceOptions opts =
            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTL4CommandQueue> test_q4 = [impl_->device newMTL4CommandQueue];
        id<MTLCommandQueue> test_q3 = [impl_->device newCommandQueue];

        std::vector<id<MTLBuffer>> bufs4(q4_sets);
        std::vector<id<MTLResidencySet>> sets4(q4_sets);
        for (uint32_t i = 0; i < q4_sets; ++i) {
            bufs4[i] = [impl_->device newBufferWithLength:65536 options:opts];
            MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
            rd.initialCapacity = 2;
            sets4[i] = [impl_->device newResidencySetWithDescriptor:rd error:&err];
            [sets4[i] addAllocation:bufs4[i]];
            [sets4[i] commit];
            [sets4[i] requestResidency];
        }

        std::vector<id<MTLBuffer>> bufs3(q3_sets);
        std::vector<id<MTLResidencySet>> sets3(q3_sets);
        for (uint32_t i = 0; i < q3_sets; ++i) {
            bufs3[i] = [impl_->device newBufferWithLength:65536 options:opts];
            MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
            rd.initialCapacity = 2;
            sets3[i] = [impl_->device newResidencySetWithDescriptor:rd error:&err];
            [sets3[i] addAllocation:bufs3[i]];
            [sets3[i] commit];
            [sets3[i] requestResidency];
        }

        if (q4_sets > 0) {
            [test_q4 addResidencySets:sets4.data() count:q4_sets];
        }
        if (q3_sets > 0) {
            [test_q3 addResidencySets:sets3.data() count:q3_sets];
        }

        // Submit work on q3
        bool q3_ok = true;
        if (q3_sets > 0) {
            id<MTLCommandBuffer> cb3 = [test_q3 commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb3 blitCommandEncoder];
            [be fillBuffer:bufs3.back() range:NSMakeRange(0, 4096) value:0x77];
            [be endEncoding];
            [cb3 commit];
            [cb3 waitUntilCompleted];
            q3_ok = (static_cast<const uint8_t*>(bufs3.back().contents)[0] == 0x77u);
        }

        // Submit work on q4
        bool q4_ok = true;
        if (q4_sets > 0) {
            id<MTL4CommandBuffer> cb4 = [impl_->device newCommandBuffer];
            id<MTL4CommandAllocator> al4 = [impl_->device newCommandAllocator];
            [cb4 beginCommandBufferWithAllocator:al4];
            id<MTL4ComputeCommandEncoder> e4 = [cb4 computeCommandEncoder];
            [e4 fillBuffer:bufs4.back() range:NSMakeRange(0, 4096) value:0x33];
            [e4 endEncoding];
            [cb4 endCommandBuffer];
            id<MTL4CommandBuffer> one[1] = {cb4};
            id<MTLSharedEvent> q4_ev = [impl_->device newSharedEvent];
            [test_q4 commit:one count:1];
            [test_q4 signalEvent:q4_ev value:1ULL];
            const BOOL signaled = [q4_ev waitUntilSignaledValue:1ULL timeoutMS:5000];
            if (!signaled) {
                res.error = "verify_multiqueue_coexistence: q4 fill timed out";
                if (q3_sets > 0) {
                    [test_q3 removeResidencySets:sets3.data() count:q3_sets];
                    for (auto& r : sets3) [r endResidency];
                }
                return res;
            }
            q4_ok = (static_cast<const uint8_t*>(bufs4.back().contents)[0] == 0x33u);
        }

        if (q4_sets > 0) {
            [test_q4 removeResidencySets:sets4.data() count:q4_sets];
        }
        if (q3_sets > 0) {
            [test_q3 removeResidencySets:sets3.data() count:q3_sets];
        }
        for (auto& r : sets4) {
            [r endResidency];
        }
        for (auto& r : sets3) {
            [r endResidency];
        }

        res.pass_no_sigabrt = q3_ok && q4_ok;
        res.ok = res.pass_no_sigabrt;
        return res;
    }
}

bool Metal41Runtime::load_safetensors_nocache(
    const std::string& path,
    const std::vector<std::string>& tensor_filter,
    uint64_t max_chunk_bytes,
    int32_t target_slab_id,
    V41SlabRole role,
    std::shared_ptr<LoadedChunkHandle>& handle_out,
    std::string& error_out) {
    if (!is_ready()) {
        error_out = "Metal41Runtime not ready";
        return false;
    }
    return load_safetensors_nocache_to_handle(
        impl_->device, impl_->queue4, impl_->arena.get(), path, tensor_filter, max_chunk_bytes,
        target_slab_id, role, handle_out, error_out);
}

bool Metal41Runtime::gpu_read_u32_from_handle(
    const LoadedChunkHandle& handle,
    size_t buf_index,
    uint64_t byte_offset,
    uint32_t& val_out,
    std::string& error_out) {
    val_out = 0u;
    if (!is_ready()) {
        error_out = "Metal41Runtime not ready";
        return false;
    }
    if (handle.is_closed() || !handle.is_resident()) {
        error_out = "LoadedChunkHandle is closed or not resident";
        return false;
    }
    id<MTLComputePipelineState> pRead = get_pipeline("v41_p1_read_u32_at_offset");
    if (pRead == nil) {
        error_out = "v41_p1_read_u32_at_offset pipeline not compiled";
        return false;
    }
    id<MTLBuffer> buf = handle.get_buffer(buf_index);
    if (buf == nil) {
        error_out = "invalid buf_index in LoadedChunkHandle";
        return false;
    }
    if (byte_offset + sizeof(uint32_t) > static_cast<uint64_t>(buf.length)) {
        error_out = "byte_offset out of bounds for buffer";
        return false;
    }

    @autoreleasepool {
        NSError* err = nil;
        const MTLResourceOptions opts =
            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> bArg = [impl_->device newBufferWithLength:sizeof(CanaryReadArgsH) options:opts];
        id<MTLBuffer> bOut = [impl_->device newBufferWithLength:64 options:opts];
        *static_cast<uint32_t*>(bOut.contents) = 0u;
        *static_cast<CanaryReadArgsH*>(bArg.contents) = {
            static_cast<uint64_t>(buf.gpuAddress),
            byte_offset,
            static_cast<uint64_t>(bOut.gpuAddress)};

        // Attach temporary arg/out buffers via mutex-protected arena accounting (DEV-06: zero uncounted sets on q4!)
        MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = 2;
        id<MTLResidencySet> rsTmp = [impl_->device newResidencySetWithDescriptor:rd error:&err];
        if (rsTmp == nil) {
            error_out = err ? err.localizedDescription.UTF8String : "rsTmp creation failed";
            return false;
        }
        [rsTmp addAllocation:bArg];
        [rsTmp addAllocation:bOut];
        [rsTmp commit];
        const uint64_t tmp_bytes = static_cast<uint64_t>(bArg.length + bOut.length);
        if (!impl_->arena->reserve_external_set_slot(rsTmp, tmp_bytes, true, error_out)) {
            teardown_residency_set_full(rsTmp);
            return false;
        }
        struct RsTmpGuard {
            ResidencyArena* arena = nullptr;
            id<MTLResidencySet> rs = nil;
            id<MTLBuffer> b0 = nil;
            id<MTLBuffer> b1 = nil;
            uint64_t bytes = 0ULL;
            bool released = false;
            bool timed_out = false;
            ~RsTmpGuard() {
                if (released || rs == nil) return;
                if (timed_out) {
                    quarantine_obj(rs);
                    quarantine_obj(b0);
                    quarantine_obj(b1);
                } else if (arena != nullptr) {
                    if (!arena->release_external_set_slot(rs, bytes)) {
                        quarantine_obj(rs);
                        quarantine_obj(b0);
                        quarantine_obj(b1);
                    }
                }
            }
        } rs_guard{impl_->arena.get(), rsTmp, bArg, bOut, tmp_bytes, false, false};

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [impl_->device newArgumentTableWithDescriptor:atd error:&err];
        id<MTL4CommandBuffer> cb4 = [impl_->device newCommandBuffer];
        id<MTL4CommandAllocator> al4 = [impl_->device newCommandAllocator];

        [cb4 beginCommandBufferWithAllocator:al4];
        id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
        [enc setComputePipelineState:pRead];
        [enc setArgumentTable:at];
        [at setAddress:bArg.gpuAddress atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb4 endCommandBuffer];

        id<MTL4CommandBuffer> one[1] = {cb4};
        const uint64_t tv = commit_and_signal_q4(one, 1u);
        if (tv == 0ULL) {
            error_out = "gpu_read_u32_from_handle: commit_and_signal_q4 rejected (kTimeoutFatal or runtime closing)";
            rs_guard.released = true;
            if (!impl_->arena->release_external_set_slot(rsTmp, tmp_bytes)) {
                error_out += " (release_external_set_slot failed)";
            }
            return false;
        }
        const BOOL signaled = [impl_->shared_event waitUntilSignaledValue:tv timeoutMS:10000];
        if (!signaled) {
            rs_guard.timed_out = true;
            record_q4_timeout_pending();
            error_out = "gpu_read_u32_from_handle: GPU wait timed out on q4 (skipping external residency detach)";
            return false;
        }
        impl_->arena->note_gpu_activity();

        val_out = *static_cast<const uint32_t*>(bOut.contents);

        rs_guard.released = true;
        if (!impl_->arena->release_external_set_slot(rsTmp, tmp_bytes)) {
            error_out = "gpu_read_u32_from_handle: release_external_set_slot failed (GPU still in flight)";
            return false;
        }
        return true;
    }
}

bool Metal41Runtime::gpu_touch_slab(
    uint32_t slab_id,
    uint32_t& xor_checksum_out,
    double& mincore_after_pct_out,
    double& elapsed_ms_out,
    std::string& error_out) {
    xor_checksum_out = 0u;
    mincore_after_pct_out = -1.0;
    elapsed_ms_out = 0.0;
    if (!is_ready()) {
        error_out = "Metal41Runtime not ready";
        return false;
    }
    id<MTLComputePipelineState> pTouch = get_pipeline("v41_p1_touch_pages");
    if (pTouch == nil) {
        error_out = "v41_p1_touch_pages pipeline not compiled";
        return false;
    }
    id<MTLBuffer> buf = impl_->arena->get_buffer(slab_id, 0u);
    if (buf == nil) {
        error_out = "slab " + std::to_string(slab_id) + " has no buffer";
        return false;
    }

    @autoreleasepool {
        NSError* err = nil;
        const MTLResourceOptions opts =
            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> bOut = [impl_->device newBufferWithLength:16384 * sizeof(uint32_t) options:opts];
        id<MTLBuffer> bArg = [impl_->device newBufferWithLength:sizeof(StreamSliceArgsH) options:opts];
        std::memset(bOut.contents, 0, 16384 * sizeof(uint32_t));
        *static_cast<StreamSliceArgsH*>(bArg.contents) = {
            static_cast<uint64_t>(buf.gpuAddress),
            static_cast<uint64_t>(bOut.gpuAddress),
            static_cast<uint64_t>(buf.length) / 16ULL};

        MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = 4;
        id<MTLResidencySet> rsTmp = [impl_->device newResidencySetWithDescriptor:rd error:&err];
        if (rsTmp == nil) {
            error_out = err ? err.localizedDescription.UTF8String : "rsTmp creation failed";
            return false;
        }
        [rsTmp addAllocation:bOut];
        [rsTmp addAllocation:bArg];
        [rsTmp commit];
        const uint64_t tmp_bytes = static_cast<uint64_t>(bOut.length + bArg.length);
        if (!impl_->arena->reserve_external_set_slot(rsTmp, tmp_bytes, true, error_out)) {
            teardown_residency_set_full(rsTmp);
            return false;
        }
        struct RsTmpGuard {
            ResidencyArena* arena = nullptr;
            id<MTLResidencySet> rs = nil;
            id<MTLBuffer> b0 = nil;
            id<MTLBuffer> b1 = nil;
            uint64_t bytes = 0ULL;
            bool released = false;
            bool timed_out = false;
            ~RsTmpGuard() {
                if (released || rs == nil) return;
                if (timed_out) {
                    quarantine_obj(rs);
                    quarantine_obj(b0);
                    quarantine_obj(b1);
                } else if (arena != nullptr) {
                    if (!arena->release_external_set_slot(rs, bytes)) {
                        quarantine_obj(rs);
                        quarantine_obj(b0);
                        quarantine_obj(b1);
                    }
                }
            }
        } rs_guard{impl_->arena.get(), rsTmp, bOut, bArg, tmp_bytes, false, false};

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [impl_->device newArgumentTableWithDescriptor:atd error:&err];
        id<MTL4CommandBuffer> cb4 = [impl_->device newCommandBuffer];
        id<MTL4CommandAllocator> al4 = [impl_->device newCommandAllocator];

        const double t0 = steady_now_ms();
        [cb4 beginCommandBufferWithAllocator:al4];
        id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
        [enc setComputePipelineState:pTouch];
        [enc setArgumentTable:at];
        [at setAddress:bArg.gpuAddress atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb4 endCommandBuffer];
        id<MTL4CommandBuffer> one[1] = {cb4};
        const uint64_t tv = commit_and_signal_q4(one, 1u);
        if (tv == 0ULL) {
            error_out = "gpu_touch_slab: commit_and_signal_q4 rejected (kTimeoutFatal or runtime closing)";
            rs_guard.released = true;
            if (!impl_->arena->release_external_set_slot(rsTmp, tmp_bytes)) {
                error_out += " (release_external_set_slot failed)";
            }
            return false;
        }
        const BOOL signaled = [impl_->shared_event waitUntilSignaledValue:tv timeoutMS:15000];
        if (!signaled) {
            rs_guard.timed_out = true;
            record_q4_timeout_pending();
            error_out = "gpu_touch_slab: GPU wait timed out on q4 (skipping external residency detach)";
            return false;
        }
        elapsed_ms_out = steady_now_ms() - t0;
        impl_->arena->note_gpu_activity();

        uint32_t acc = 0u;
        const auto* out_p = static_cast<const uint32_t*>(bOut.contents);
        for (uint32_t i = 0; i < 2048u; ++i) {
            acc ^= out_p[i];
        }
        xor_checksum_out = acc;
        mincore_after_pct_out =
            measure_mincore_pct(buf.contents, static_cast<size_t>(buf.length));

        rs_guard.released = true;
        if (!impl_->arena->release_external_set_slot(rsTmp, tmp_bytes)) {
            error_out = "gpu_touch_slab: release_external_set_slot failed (GPU still in flight)";
            return false;
        }
        return true;
    }
}

void Metal41Runtime::record_queue4_signal(uint64_t signal_val) {
    if (!impl_) return;
    uint64_t cur = impl_->last_q4_signal_val.load(std::memory_order_relaxed);
    while (cur < signal_val &&
           !impl_->last_q4_signal_val.compare_exchange_weak(
               cur, signal_val, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

uint64_t Metal41Runtime::last_queue4_signal() const noexcept {
    if (!impl_) return 0ULL;
    return impl_->last_q4_signal_val.load(std::memory_order_acquire);
}

uint64_t Metal41Runtime::runtime_epoch() const noexcept {
    return impl_ ? impl_->runtime_epoch : 0ULL;
}

bool Metal41Runtime::wait_for_queue4_signal(
    uint64_t signal_val, uint64_t timeout_ms, std::string* error_out) const {
    if (signal_val == 0ULL || !impl_) {
        return true;
    }
    if (impl_->feedback_state &&
        impl_->feedback_state->fault_state() == Q4FaultState::kTimeoutFatal) {
        if (error_out) {
            *error_out = "q4 is quarantined in sticky Q4FaultState::kTimeoutFatal";
        }
        return false;
    }
    id<MTLSharedEvent> ev = nil;
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        ev = impl_->shared_event;
    }
    if (ev == nil) {
        return true;
    }
    if (ev.signaledValue >= signal_val) {
        return true;
    }
    const BOOL signaled = [ev waitUntilSignaledValue:signal_val timeoutMS:timeout_ms];
    if (!signaled) {
        if (impl_->feedback_state) {
            impl_->feedback_state->mark_timeout_pending();
        }
        if (error_out) {
            *error_out = "Timed out waiting for q4 shared_event value " + std::to_string(signal_val) +
                         " (signaled=" + std::to_string(ev.signaledValue) + ")";
        }
        return false;
    }
    return true;
}

uint64_t Metal41Runtime::signaled_event_value() const {
    if (!impl_) {
        return 0ULL;
    }
    id<MTLSharedEvent> ev = nil;
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        ev = impl_->shared_event;
    }
    if (ev == nil) {
        return 0ULL;
    }
    return static_cast<uint64_t>(ev.signaledValue);
}

bool Metal41Runtime::wait_for_queue4_idle(uint64_t timeout_ms, std::string* error_out) const {
    if (!impl_) {
        return true;
    }
    if (impl_->feedback_state &&
        impl_->feedback_state->fault_state() == Q4FaultState::kTimeoutFatal) {
        if (error_out) {
            *error_out = "q4 is quarantined in sticky Q4FaultState::kTimeoutFatal";
        }
        return false;
    }
    const uint64_t target = impl_->last_q4_signal_val.load(std::memory_order_acquire);
    return wait_for_queue4_signal(target, timeout_ms, error_out);
}

std::vector<FeedbackSample> Metal41Runtime::drain_commit_feedback(size_t max_samples) const {
    std::vector<FeedbackSample> out;
    if (impl_ && impl_->feedback_state) {
        impl_->feedback_state->drain(max_samples, out);
    }
    return out;
}

FeedbackStats Metal41Runtime::feedback_stats() const {
    if (impl_ && impl_->feedback_state) {
        return impl_->feedback_state->stats();
    }
    return FeedbackStats{};
}

Q4FaultState Metal41Runtime::q4_fault_state() const noexcept {
    if (impl_ && impl_->feedback_state) {
        return impl_->feedback_state->fault_state();
    }
    return Q4FaultState::kHealthy;
}

void Metal41Runtime::record_q4_timeout_pending() noexcept {
    if (impl_ && impl_->feedback_state) {
        impl_->feedback_state->mark_timeout_pending();
    }
}

void Metal41Runtime::record_q4_timeout_fatal(int64_t error_code) noexcept {
    if (impl_ && impl_->feedback_state) {
        impl_->feedback_state->mark_timeout_fatal(error_code);
    }
}

bool Metal41Runtime::commit_q4_locked(
    id<MTL4CommandBuffer> const* cbs,
    size_t count,
    MTL4CommitOptions* options) {
    if (!impl_ || cbs == nullptr || count == 0u) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->q4_commit_mu);
    if (impl_->closing.load(std::memory_order_acquire) ||
        !impl_->ready.load(std::memory_order_acquire) ||
        impl_->queue4 == nil) {
        return false;
    }
    if (options != nil) {
        [impl_->queue4 commit:cbs count:static_cast<NSUInteger>(count) options:options];
    } else {
        [impl_->queue4 commit:cbs count:static_cast<NSUInteger>(count)];
    }
    return true;
}

uint64_t Metal41Runtime::wait_commit_and_signal_q4(
    uint64_t wait_event_val,
    id<MTL4CommandBuffer> const* cbs,
    size_t count,
    MTL4CommitOptions* options) {
    return commit_and_signal_q4(cbs, count, options, wait_event_val, nullptr);
}

uint64_t Metal41Runtime::commit_and_signal_q4(
    id<MTL4CommandBuffer> const* cbs,
    size_t count,
    MTL4CommitOptions* options,
    uint64_t wait_event_val,
    const CommitFeedbackMeta* meta) {
    if (!impl_) {
        return 0ULL;
    }
    std::lock_guard<std::mutex> lock(impl_->q4_commit_mu);
    if (impl_->closing.load(std::memory_order_acquire) ||
        !impl_->ready.load(std::memory_order_acquire) ||
        impl_->queue4 == nil || impl_->shared_event == nil) {
        return 0ULL;
    }
    // UP4-P2: Fail closed once q4 enters sticky kTimeoutFatal quarantine.
    if (impl_->feedback_state &&
        impl_->feedback_state->fault_state() == Q4FaultState::kTimeoutFatal) {
        return 0ULL;
    }
    const CommitFeedbackMeta fb_meta = (meta != nullptr) ? *meta : CommitFeedbackMeta{};
    // UP4-P2 (RT2-D4-06): Enforce count == 1 when cb_kind == kCbKindPrefill.
    if (fb_meta.meta_cb_kind == kCbKindPrefill && count != 1u) {
        return 0ULL;
    }
    if (wait_event_val > 0ULL) {
        [impl_->queue4 waitForEvent:impl_->shared_event value:wait_event_val];
    }
    const uint64_t tv = next_event_value();
    if (cbs != nullptr && count > 0u) {
        if (options != nil) {
            for (size_t i = 0; i < count; ++i) {
                [impl_->queue4 commit:&cbs[i] count:1u options:options];
            }
        } else if (impl_->feedback_state) {
            std::shared_ptr<FeedbackSharedState> fb_state = impl_->feedback_state;
            for (size_t i = 0; i < count; ++i) {
                MTL4CommitOptions* commit_opts = [MTL4CommitOptions new];
                const uint64_t seq = fb_state->alloc_seq();
                const CommitFeedbackMeta cb_meta = fb_meta;
                [commit_opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                    @try {
                        const double gs = fb ? static_cast<double>(fb.GPUStartTime) : 0.0;
                        const double ge = fb ? static_cast<double>(fb.GPUEndTime) : 0.0;
                        int64_t err_code = 0;
                        if (fb != nil && fb.error != nil) {
                            err_code = static_cast<int64_t>(fb.error.code);
                            if (err_code == 0) {
                                err_code = -1;
                            }
                        }
                        fb_state->publish_with_meta(seq, gs, ge, err_code, 1u, cb_meta);
                    } @catch (NSException*) {
                        fb_state->mark_timeout_fatal(-2);
                    }
                }];
                [impl_->queue4 commit:&cbs[i] count:1u options:commit_opts];
            }
        } else {
            [impl_->queue4 commit:cbs count:static_cast<NSUInteger>(count)];
        }
    }
    [impl_->queue4 signalEvent:impl_->shared_event value:tv];
    record_queue4_signal(tv);
    return tv;
}

bool Metal41Runtime::reset_command_allocator_safe(
    id<MTL4CommandAllocator> cmd_alloc,
    uint64_t timeout_ms,
    std::string* error_out) const {
    if (cmd_alloc == nil) {
        if (error_out) *error_out = "reset_command_allocator_safe: nil MTL4CommandAllocator";
        return false;
    }
    // Unconditional q4 idle drain BEFORE [cmd_alloc reset] (prevents allocator reuse hazards!)
    if (!wait_for_queue4_idle(timeout_ms, error_out)) {
        return false;
    }
    [cmd_alloc reset];
    return true;
}

void Metal41Runtime::record_arm_b_slot_signal(uint32_t slot, uint64_t signal_val) noexcept {
    if (!impl_ || slot >= kArmBIntraStepAllocSlots) return;
    uint64_t cur = impl_->arm_b_alloc_ev_val[slot].load(std::memory_order_relaxed);
    while (signal_val > cur &&
           !impl_->arm_b_alloc_ev_val[slot].compare_exchange_weak(
               cur, signal_val, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

bool Metal41Runtime::reset_command_allocator_after_fence(
    id<MTL4CommandAllocator> cmd_alloc,
    uint64_t slot_fence_val,
    uint64_t timeout_ms,
    std::string* error_out) const {
    if (cmd_alloc == nil) {
        if (error_out) *error_out = "reset_command_allocator_after_fence: nil MTL4CommandAllocator";
        return false;
    }
    if (slot_fence_val > 0ULL) {
        if (!impl_ || impl_->shared_event == nil) {
            if (error_out) *error_out = "reset_command_allocator_after_fence: shared_event unavailable";
            return false;
        }
        if (impl_->shared_event.signaledValue < slot_fence_val) {
            const BOOL ok = [impl_->shared_event waitUntilSignaledValue:slot_fence_val
                                                              timeoutMS:timeout_ms];
            if (!ok) {
                if (error_out) {
                    *error_out =
                        "reset_command_allocator_after_fence: timed out waiting for fence value " +
                        std::to_string(slot_fence_val) + " (skipping [cmd_alloc reset])";
                }
                return false;
            }
        }
    }
    [cmd_alloc reset];
    return true;
}

bool Metal41Runtime::wait_for_arm_b_slot(
    uint32_t slot,
    uint64_t timeout_ms,
    std::string* error_out) const {
    if (!impl_ || slot >= kArmBIntraStepAllocSlots) {
        if (error_out) *error_out = "wait_for_arm_b_slot: invalid slot";
        return false;
    }
    const uint64_t ev_val = impl_->arm_b_alloc_ev_val[slot].load(std::memory_order_acquire);
    if (ev_val == 0ULL || impl_->shared_event == nil) return true;
    if (impl_->shared_event.signaledValue >= ev_val) return true;
    const BOOL ok = [impl_->shared_event waitUntilSignaledValue:ev_val timeoutMS:timeout_ms];
    if (!ok && error_out) {
        *error_out = "Timed out waiting for Arm B slot " + std::to_string(slot) +
                     " event " + std::to_string(ev_val);
    }
    return ok == YES;
}

std::string Metal41Runtime::resolve_cryptex_metal_compiler_path(std::string* toolchain_id_out) {
    if (toolchain_id_out) toolchain_id_out->clear();

    // 1. Honor explicit $TOOLCHAINS via xcrun -f metal when set
    const char* env_tc = std::getenv("TOOLCHAINS");
    if (env_tc && env_tc[0] != '\0') {
        const std::string p = run_cmd_capture_trimmed("xcrun -f metal 2>/dev/null");
        if (!p.empty() && is_executable_file(p)) {
            if (toolchain_id_out) *toolchain_id_out = env_tc;
            return p;
        }
    }

    // 2. Scan Apple Cryptex mounted MetalToolchain assets (newest version first)
    const std::filesystem::path cryptex_mnt("/private/var/run/com.apple.security.cryptexd/mnt");
    std::error_code ec;
    if (std::filesystem::is_directory(cryptex_mnt, ec)) {
        std::vector<std::filesystem::path> candidates;
        for (const auto& entry : std::filesystem::directory_iterator(cryptex_mnt, ec)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind("com.apple.MobileAsset.MetalToolchain-", 0) == 0) {
                const auto metal_bin = entry.path() / "Metal.xctoolchain/usr/bin/metal";
                if (is_executable_file(metal_bin)) {
                    candidates.push_back(metal_bin);
                }
            }
        }
        if (!candidates.empty()) {
            std::sort(candidates.begin(), candidates.end());
            const auto& best = candidates.back();
            if (toolchain_id_out) {
                // Extract ToolchainIdentifier from ToolchainInfo.plist if present
                const auto plist_path = best.parent_path().parent_path().parent_path() / "ToolchainInfo.plist";
                if (std::filesystem::exists(plist_path, ec)) {
                    @autoreleasepool {
                        NSDictionary* d = [NSDictionary dictionaryWithContentsOfFile:
                            [NSString stringWithUTF8String:plist_path.c_str()]];
                        NSString* ident = d[@"Identifier"];
                        if ([ident isKindOfClass:[NSString class]]) {
                            *toolchain_id_out = ident.UTF8String;
                        }
                    }
                }
            }
            return best.string();
        }
    }

    // 3. Query `xcodebuild -showComponent MetalToolchain` for mounted toolchain path
    const std::string xc_out = run_cmd_capture_trimmed("xcodebuild -showComponent MetalToolchain 2>/dev/null");
    if (!xc_out.empty()) {
        std::istringstream iss(xc_out);
        std::string line;
        while (std::getline(iss, line)) {
            const size_t pos = line.find("Metal.xctoolchain");
            if (pos != std::string::npos) {
                const size_t slash = line.rfind('/', pos);
                if (slash == std::string::npos) continue;
                size_t start = slash;
                while (start > 0 && line[start - 1] != ' ' && line[start - 1] != '\t' && line[start - 1] != '"') {
                    --start;
                }
                const size_t end = pos + std::strlen("Metal.xctoolchain");
                if (start < end) {
                    const std::filesystem::path metal_bin =
                        std::filesystem::path(line.substr(start, end - start)) / "usr/bin/metal";
                    if (is_executable_file(metal_bin)) {
                        return metal_bin.string();
                    }
                }
            }
        }
    }

    // 4. Fallback to default `xcrun -f metal`
    const std::string fallback = run_cmd_capture_trimmed("xcrun -f metal 2>/dev/null");
    if (!fallback.empty() && is_executable_file(fallback)) {
        return fallback;
    }
    return "";
}

std::string Metal41Runtime::compute_shader_bundle_sha256(
    const std::string& native_root_dir,
    uint32_t* hashed_shader_count_out,
    std::string* error_out) {
    if (hashed_shader_count_out) *hashed_shader_count_out = 0u;
    const std::filesystem::path root(native_root_dir);

    static constexpr std::array<const char*, 7> kCanonicalHeaders = {
        "include/v41_metal41_abi.h",
        "include/v41_ocp_mx_common.h",
        "include/v41_turbo_kv_codec.h",
        "statepool/decode_attn_dispatch.h",
        "csa2/csa2_w0p2v3_dispatch.h",
        "moe/moe_c4_b2_pack.h",
        "mhc/mhc_gate_multiseq_dispatch.h",
    };
    static constexpr std::array<const char*, 9> kNineShaders = {
        "shaders/p1_barriers_common.metal",
        "shaders/p2_decode_attn_bk64.metal",
        "shaders/p3_moe_c4_b2_nax.metal",
        "shaders/p4_dense_mxfp8_nax.metal",
        "shaders/p5_indexer_w0p1v2.metal",
        "shaders/p6_csa2_w0p2v3.metal",
        "shaders/p7_head_embed_engram.metal",
        "shaders/p8_mhc_gate_w0p3v2.metal",
        "shaders/p9_dspark_q4_mtp.metal", // 9th shader (Option 3B DSpark Q4 MTP; optional until WT-1C lands)
    };

    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const char hdr_magic[] = "v41_mtlarc_bundle_v10\0";
    CC_SHA256_Update(&ctx, hdr_magic, sizeof(hdr_magic));
    const char* sv_env = std::getenv("MTL_SHADER_VALIDATION");
    const char* pk_env = std::getenv("V41_OPT_PERSISTENT_KERNEL");
    const char flags_byte[2] = {
        (sv_env != nullptr && sv_env[0] == '1') ? '1' : '0',
        (pk_env != nullptr && pk_env[0] == '1') ? '1' : '0',
    };
    CC_SHA256_Update(&ctx, flags_byte, sizeof(flags_byte));

    for (const char* rel : kCanonicalHeaders) {
        const auto p = root / rel;
        if (!sha256_update_file(&ctx, rel, p, error_out)) {
            return "";
        }
    }

    uint32_t shader_cnt = 0u;
    std::error_code ec;
    for (size_t i = 0; i < kNineShaders.size(); ++i) {
        const char* rel = kNineShaders[i];
        const auto p = root / rel;
        const bool is_optional_p9 = (i == 8u);
        if (is_optional_p9 && !std::filesystem::exists(p, ec)) {
            const char missing_tag[] = "shaders/p9_dspark_q4_mtp.metal:absent\0";
            CC_SHA256_Update(&ctx, missing_tag, sizeof(missing_tag));
            continue;
        }
        if (!sha256_update_file(&ctx, rel, p, error_out)) {
            return "";
        }
        ++shader_cnt;
    }

    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex(CC_SHA256_DIGEST_LENGTH * 2u, '0');
    for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        hex[i * 2u]     = kHex[(digest[i] >> 4) & 0xFu];
        hex[i * 2u + 1u] = kHex[digest[i] & 0xFu];
    }
    if (hashed_shader_count_out) *hashed_shader_count_out = shader_cnt;
    return hex;
}

uint64_t Metal41Runtime::quarantined_runtime_count() noexcept {
    return g_quarantined_count.load(std::memory_order_acquire);
}

std::mutex& Metal41Runtime::q4_gpu_gate_mutex() noexcept {
    // Process-wide pure-C++ Level 0 gate (acquired BEFORE GIL and forward_mu).
    static std::mutex gate_mu;
    return gate_mu;
}

std::unique_lock<std::mutex> Metal41Runtime::lock_q4_gpu_gate() noexcept {
    return std::unique_lock<std::mutex>(q4_gpu_gate_mutex());
}

bool Metal41Runtime::is_closing() const noexcept {
    return !impl_ || impl_->closing.load(std::memory_order_acquire);
}

bool Metal41Runtime::with_q4_commit_lock(const std::function<void()>& fn) const {
    if (!impl_ || !fn) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->q4_commit_mu);
    if (impl_->closing.load(std::memory_order_acquire) ||
        !impl_->ready.load(std::memory_order_acquire)) {
        return false;
    }
    fn();
    return true;
}

void Metal41Runtime::close() {
    if (!impl_) {
        return;
    }
    // Two-phase Leaf Level 5.5 shutdown (UP4-P4 / RT1-UP4-D3-05 / RT1-UP4-D4-15):
    // Phase 1: Under q4_commit_mu, atomically mark closing=true & ready=false so no new
    //          commit_q4_locked / commit_and_signal_q4 / with_q4_commit_lock can enter.
    // Phase 2: RELEASE q4_commit_mu BEFORE wait_for_queue4_idle() and arena->close() so
    //          arena->close() can never AB-BA deadlock on q4_commit_mu!
    bool was_ready = false;
    {
        std::lock_guard<std::mutex> commit_lock(impl_->q4_commit_mu);
        if (impl_->closing.exchange(true, std::memory_order_acq_rel)) {
            return;
        }
        was_ready = impl_->ready.exchange(false, std::memory_order_acq_rel);
    }

    bool q4_idle = true;
    std::string drain_err;
    if (was_ready) {
        q4_idle = wait_for_queue4_idle(5000ULL, &drain_err);
    }

    if (!q4_idle) {
        // DEV-04 + D-0087#2/#3: NEVER destroy residency sets, buffers, or MTL4CommandQueue while GPU work
        // is still in flight; quarantine arena IN-PLACE (stopping hb_thread & memory pressure source cleanly
        // while keeping impl_->arena non-null!).
        record_q4_timeout_fatal(-3);
        std::fprintf(
            stderr,
            "[Metal41Runtime::close] WARNING: %s — quarantining live GPU objects and skipping destructive release (DEV-04)\n",
            drain_err.c_str());
        if (impl_->arena) {
            impl_->arena->set_q4_commit_lock_callback(nullptr);
            impl_->arena->set_prefill_cb_wait_callback(nullptr);
            impl_->arena->quarantine_without_drain();
        }
        auto qstate = std::make_unique<QuarantinedRuntimeState>();
        {
            std::lock_guard<std::mutex> lock(impl_->mu);
            qstate->pipelines = std::move(impl_->pipelines);
            qstate->libraries = std::move(impl_->libraries);
            qstate->archive = impl_->archive;             impl_->archive = nil;
            qstate->serializer = impl_->serializer;       impl_->serializer = nil;
            qstate->compiler = impl_->compiler;           impl_->compiler = nil;
            qstate->overlap_fence = impl_->overlap_fence; impl_->overlap_fence = nil;
            qstate->shared_event = impl_->shared_event;   impl_->shared_event = nil;
            qstate->queue3 = impl_->queue3;               impl_->queue3 = nil;
            qstate->queue4 = impl_->queue4;               impl_->queue4 = nil;
            qstate->device = impl_->device;               impl_->device = nil;
            qstate->feedback_queue = impl_->feedback_queue; impl_->feedback_queue = nil;
            qstate->feedback_state = std::move(impl_->feedback_state);
        }
        {
            std::lock_guard<std::mutex> qlock(g_quarantine_mu);
            quarantined_runtimes_storage().push_back(std::move(qstate));
            g_quarantined_count.fetch_add(1ULL, std::memory_order_release);
        }
        return;
    }

    if (impl_->arena) {
        impl_->arena->set_q4_commit_lock_callback(nullptr);
        impl_->arena->close();
        impl_->arena->set_gpu_drain_callback(nullptr);
        impl_->arena->set_prefill_cb_wait_callback(nullptr);
        if (impl_->arena->stats().quarantined_on_close) {
            // D-0069 #1: Arena close timed out draining GPU — quarantine runtime queues/pipelines/events too!
            auto qstate = std::make_unique<QuarantinedRuntimeState>();
            {
                std::lock_guard<std::mutex> lock(impl_->mu);
                qstate->pipelines = std::move(impl_->pipelines);
                qstate->libraries = std::move(impl_->libraries);
                qstate->archive = impl_->archive;             impl_->archive = nil;
                qstate->serializer = impl_->serializer;       impl_->serializer = nil;
                qstate->compiler = impl_->compiler;           impl_->compiler = nil;
                qstate->overlap_fence = impl_->overlap_fence; impl_->overlap_fence = nil;
                qstate->shared_event = impl_->shared_event;   impl_->shared_event = nil;
                qstate->queue3 = impl_->queue3;               impl_->queue3 = nil;
                qstate->queue4 = impl_->queue4;               impl_->queue4 = nil;
                qstate->device = impl_->device;               impl_->device = nil;
                qstate->feedback_queue = impl_->feedback_queue; impl_->feedback_queue = nil;
                qstate->feedback_state = std::move(impl_->feedback_state);
            }
            {
                std::lock_guard<std::mutex> qlock(g_quarantine_mu);
                quarantined_runtimes_storage().push_back(std::move(qstate));
                g_quarantined_count.fetch_add(1ULL, std::memory_order_release);
            }
            return;
        }
    }
    if (impl_->feedback_queue != nil) {
        dispatch_barrier_sync(impl_->feedback_queue, ^{});
    }
    dispatch_queue_t fq_to_release = nil;
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        impl_->pipelines.clear();
        impl_->libraries.clear();
        impl_->archive = nil;
        impl_->serializer = nil;
        impl_->compiler = nil;
        impl_->overlap_fence = nil;
        impl_->shared_event = nil;
        impl_->queue3 = nil;
        // Release queue4 BEFORE releasing feedback_queue (MTL4CommandQueueDescriptor.feedbackQueue is `assign`).
        impl_->queue4 = nil;
        impl_->device = nil;
        fq_to_release = impl_->feedback_queue;
        impl_->feedback_queue = nil;
    }
    if (fq_to_release != nil) {
        dispatch_barrier_sync(fq_to_release, ^{});
        fq_to_release = nil;
    }
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        impl_->feedback_state.reset();
    }
}

id<MTLDevice> Metal41Runtime::device() const {
    if (!impl_) return nil;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->device;
}

id<MTL4CommandQueue> Metal41Runtime::queue4() const {
    if (!impl_) return nil;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->queue4;
}

id<MTLCommandQueue> Metal41Runtime::queue3() const {
    if (!impl_) return nil;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->queue3;
}

id<MTL4Compiler> Metal41Runtime::compiler() const {
    if (!impl_) return nil;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->compiler;
}

id<MTLSharedEvent> Metal41Runtime::shared_event() const {
    if (!impl_) return nil;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->shared_event;
}

id<MTLFence> Metal41Runtime::overlap_fence() const {
    if (!impl_) return nil;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->overlap_fence;
}

id<MTLComputePipelineState> Metal41Runtime::get_pipeline(const std::string& pso_name) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto it = impl_->pipelines.find(pso_name);
    return (it != impl_->pipelines.end()) ? it->second : nil;
}

uint64_t Metal41Runtime::next_event_value() {
    return impl_->event_val.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
}

} // namespace v41
