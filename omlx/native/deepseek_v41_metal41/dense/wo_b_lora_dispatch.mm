// SPDX-License-Identifier: MIT
// Isolated Native Metal 4.1 wo_b LoRA Dispatcher & Fail-Closed PEFT Safetensors Loader
// Target: Apple M5 Ultra (Mac17,15), Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "wo_b_lora_dispatch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace omlx::v41::p4 {

namespace {

constexpr uint64_t kMaxConfigBytes = 1ULL << 20;      // 1 MiB
constexpr uint64_t kMaxSafetensorsHeader = 64ULL << 20; // 64 MiB

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline uint64_t f32_to_bf16_checked(const float* src, size_t count, std::vector<uint16_t>& dst, std::string& err, const std::string& key) {
    dst.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const float v = src[i];
        if (!std::isfinite(v)) {
            err = "Non-finite value (NaN/Inf) in LoRA tensor '" + key + "' at index " + std::to_string(i);
            return 0ULL;
        }
        dst[i] = f32_to_bf16_rne(v);
    }
    return static_cast<uint64_t>(count) * sizeof(uint16_t);
}

inline bool read_file_bytes(const std::string& path, uint64_t max_bytes, std::string& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        err = "Cannot open file: " + path;
        return false;
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 0 || static_cast<uint64_t>(sz) > max_bytes) {
        err = "Invalid or oversized file: " + path;
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(out.data(), sz)) {
        err = "Failed reading file: " + path;
        return false;
    }
    return true;
}

inline bool is_json_truthy(id obj) {
    if (obj == nil || [obj isKindOfClass:[NSNull class]]) return false;
    if ([obj isKindOfClass:[NSNumber class]]) return [obj doubleValue] != 0.0;
    if ([obj isKindOfClass:[NSString class]]) return [(NSString*)obj length] > 0;
    if ([obj isKindOfClass:[NSArray class]]) return [(NSArray*)obj count] > 0;
    if ([obj isKindOfClass:[NSDictionary class]]) return [(NSDictionary*)obj count] > 0;
    return true;
}

inline id<MTLBuffer> alloc_shared_lora_buf(id<MTLDevice> dev, const std::vector<uint16_t>& data) {
    const size_t nbytes = data.size() * sizeof(uint16_t);
    const size_t len = std::max<size_t>(nbytes, 64u);
    id<MTLBuffer> buf =
        [dev newBufferWithLength:len
                         options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
    if (buf != nil) {
        if (nbytes > 0) {
            std::memcpy(buf.contents, data.data(), nbytes);
        }
        if (len > nbytes) {
            std::memset(static_cast<uint8_t*>(buf.contents) + nbytes, 0, len - nbytes);
        }
    }
    return buf;
}

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t start = 0ULL;
    uint64_t end = 0ULL;
};

struct LayerPair {
    bool has_a = false;
    bool has_b = false;
    std::string key_a;
    std::string key_b;
    TensorEntry entry_a;
    TensorEntry entry_b;
};

} // namespace

WoBLoraDispatcher::~WoBLoraDispatcher() {
    shutdown();
}

void WoBLoraDispatcher::clear() noexcept {
    loaded_ = false;
    adapter_dir_.clear();
    rank_ = 0u;
    alpha_ = 0.0f;
    scale_ = 0.0f;
    num_layers_ = 0u;
    total_bytes_ = 0ULL;
    layer_present_.fill(false);
    active_layers_.clear();
    for (uint32_t i = 0u; i < kNumLayers; ++i) {
        buf_a_[i] = nil;
        buf_b_[i] = nil;
    }
}

void WoBLoraDispatcher::shutdown() noexcept {
    clear();
    pso_a_small_ = nil;
    pso_a_tiled_ = nil;
    pso_b_small_ = nil;
    pso_b_tiled_ = nil;
    lib_ = nil;
    pipelines_ready_ = false;
}

WoBLoraInfo WoBLoraDispatcher::info() const {
    WoBLoraInfo out{};
    out.loaded = loaded_;
    out.adapter_dir = adapter_dir_;
    out.rank = rank_;
    out.alpha = alpha_;
    out.scale = scale_;
    out.num_layers = num_layers_;
    out.layers = active_layers_;
    out.bytes = total_bytes_;
    return out;
}

std::vector<id<MTLBuffer>> WoBLoraDispatcher::owned_residency_buffers() const {
    std::vector<id<MTLBuffer>> bufs;
    if (!loaded_) return bufs;
    for (uint32_t l : active_layers_) {
        if (l < kNumLayers) {
            if (buf_a_[l] != nil) bufs.push_back(buf_a_[l]);
            if (buf_b_[l] != nil) bufs.push_back(buf_b_[l]);
        }
    }
    return bufs;
}

bool WoBLoraDispatcher::init_pipelines(
    id<MTLDevice> device,
    id<MTL4Compiler> compiler,
    const std::string& shader_path,
    std::string& err_out)
{
    if (pipelines_ready_) return true;
    if (device == nil || compiler == nil) {
        err_out = "WoBLoraDispatcher::init_pipelines: nil device or MTL4Compiler";
        return false;
    }
    std::string src;
    if (!read_file_bytes(shader_path, 4ULL << 20, src, err_out)) {
        return false;
    }

    NSError* err = nil;
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_1;
    opts.mathMode = MTLMathModeSafe;

    MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
    ldesc.source = [NSString stringWithUTF8String:src.c_str()];
    ldesc.options = opts;
    id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:ldesc error:&err];
    if (lib == nil) {
        err_out = std::string("p4_wo_b_lora.metal compile failed: ") +
                  (err ? [[err localizedDescription] UTF8String] : "unknown");
        return false;
    }

    auto make_pso = [&](const char* fn_name) -> id<MTLComputePipelineState> {
        MTL4LibraryFunctionDescriptor* fd = [MTL4LibraryFunctionDescriptor new];
        fd.library = lib;
        fd.name = [NSString stringWithUTF8String:fn_name];
        MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
        pd.computeFunctionDescriptor = fd;
        pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        NSError* pe = nil;
        id<MTLComputePipelineState> pso =
            [compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&pe];
        if (pso == nil) {
            err_out = std::string("WoBLora PSO compile failed for ") + fn_name + ": " +
                      (pe ? [[pe localizedDescription] UTF8String] : "unknown");
        }
        return pso;
    };

    id<MTLComputePipelineState> pa_s = make_pso("p4_wo_b_lora_a_small_bf16");
    if (pa_s == nil) return false;
    id<MTLComputePipelineState> pa_t = make_pso("p4_wo_b_lora_a_tiled_bf16");
    if (pa_t == nil) return false;
    id<MTLComputePipelineState> pb_s = make_pso("p4_wo_b_lora_b_add_small_bf16");
    if (pb_s == nil) return false;
    id<MTLComputePipelineState> pb_t = make_pso("p4_wo_b_lora_b_add_tiled_bf16");
    if (pb_t == nil) return false;

    lib_ = lib;
    pso_a_small_ = pa_s;
    pso_a_tiled_ = pa_t;
    pso_b_small_ = pb_s;
    pso_b_tiled_ = pb_t;
    pipelines_ready_ = true;
    return true;
}

WoBLoraLoadReport WoBLoraDispatcher::load_adapter(
    id<MTLDevice> device,
    const std::string& adapter_dir,
    uint32_t model_num_layers)
{
    WoBLoraLoadReport rep{};
    rep.adapter_dir = adapter_dir;
    if (!pipelines_ready_) {
        rep.error = "WoBLoraDispatcher pipelines are not initialized";
        return rep;
    }
    if (device == nil) {
        rep.error = "MTLDevice is nil";
        return rep;
    }
    if (adapter_dir.empty()) {
        rep.error = "Adapter directory path is empty";
        return rep;
    }
    if (model_num_layers == 0u || model_num_layers > kNumLayers) {
        rep.error = "Invalid model_num_layers: " + std::to_string(model_num_layers);
        return rep;
    }

    // 1. Parse and strictly validate adapter_config.json
    const std::string cfg_path = adapter_dir + "/adapter_config.json";
    std::string cfg_bytes;
    if (!read_file_bytes(cfg_path, kMaxConfigBytes, cfg_bytes, rep.error)) {
        return rep;
    }
    NSError* jerr = nil;
    NSData* cfg_data = [NSData dataWithBytes:cfg_bytes.data() length:cfg_bytes.size()];
    id cfg_obj = [NSJSONSerialization JSONObjectWithData:cfg_data options:0 error:&jerr];
    if (![cfg_obj isKindOfClass:[NSDictionary class]]) {
        rep.error = "adapter_config.json is not a valid JSON object";
        return rep;
    }
    NSDictionary* cfg = static_cast<NSDictionary*>(cfg_obj);

    id peft_obj = cfg[@"peft_type"];
    if (![peft_obj isKindOfClass:[NSString class]] ||
        ![[(NSString*)peft_obj uppercaseString] isEqualToString:@"LORA"]) {
        rep.error = "Unsupported or missing peft_type (native wo_b LoRA requires peft_type='LORA')";
        return rep;
    }

    // Reject unsupported PEFT options fail-closed
    static const char* kUnsupportedKeys[] = {
        "use_dora", "modules_to_save", "trainable_token_indices",
        "target_parameters", "layer_replication", "use_qalora",
        "alora_invocation_tokens", "arrow_config", "lora_bias",
        "fan_in_fan_out", "loftq_config", "use_rslora"
    };
    for (const char* k : kUnsupportedKeys) {
        NSString* nk = [NSString stringWithUTF8String:k];
        if (is_json_truthy(cfg[nk])) {
            rep.error = std::string("Unsupported PEFT LoRA option enabled: ") + k;
            return rep;
        }
    }

    id bias_obj = cfg[@"bias"];
    if (bias_obj != nil && ![bias_obj isKindOfClass:[NSNull class]]) {
        if (![bias_obj isKindOfClass:[NSString class]] ||
            ![(NSString*)bias_obj isEqualToString:@"none"]) {
            rep.error = "Native wo_b LoRA requires bias='none'";
            return rep;
        }
    }

    id r_obj = cfg[@"r"];
    if (![r_obj isKindOfClass:[NSNumber class]]) {
        rep.error = "Missing numeric 'r' in adapter_config.json";
        return rep;
    }
    const double r_dbl = [r_obj doubleValue];
    if (!std::isfinite(r_dbl) || r_dbl < 1.0 || r_dbl > double(kMaxRank) ||
        std::floor(r_dbl) != r_dbl) {
        rep.error = "Invalid LoRA rank 'r' (must be integer in [1..128]): " + std::to_string(r_dbl);
        return rep;
    }
    const uint32_t rank = static_cast<uint32_t>(r_dbl);

    id alpha_obj = cfg[@"lora_alpha"];
    if (![alpha_obj isKindOfClass:[NSNumber class]]) {
        rep.error = "Missing numeric 'lora_alpha' in adapter_config.json";
        return rep;
    }
    const float alpha = [alpha_obj floatValue];
    if (!std::isfinite(alpha)) {
        rep.error = "Non-finite 'lora_alpha' in adapter_config.json";
        return rep;
    }
    const float scale = alpha / static_cast<float>(rank);
    if (!std::isfinite(scale)) {
        rep.error = "Non-finite LoRA scale (lora_alpha / r)";
        return rep;
    }

    id tm_obj = cfg[@"target_modules"];
    if ([tm_obj isKindOfClass:[NSString class]]) {
        if (![(NSString*)tm_obj isEqualToString:@"wo_b"]) {
            rep.error = std::string("Unsupported target_modules (native hook supports only 'wo_b'): ") +
                        [(NSString*)tm_obj UTF8String];
            return rep;
        }
    } else if ([tm_obj isKindOfClass:[NSArray class]]) {
        NSArray* tm_arr = static_cast<NSArray*>(tm_obj);
        if ([tm_arr count] == 0) {
            rep.error = "target_modules is empty";
            return rep;
        }
        for (id elem in tm_arr) {
            if (![elem isKindOfClass:[NSString class]] ||
                ![(NSString*)elem isEqualToString:@"wo_b"]) {
                rep.error = "Unsupported target_modules entry (native hook supports only ['wo_b'])";
                return rep;
            }
        }
    } else {
        rep.error = "Missing or invalid target_modules in adapter_config.json";
        return rep;
    }

    // Optional layers_to_transform allowlist for strict consistency checking
    std::vector<uint32_t> cfg_layers;
    id ltt_obj = cfg[@"layers_to_transform"];
    if (ltt_obj != nil && ![ltt_obj isKindOfClass:[NSNull class]]) {
        if (![ltt_obj isKindOfClass:[NSArray class]]) {
            rep.error = "layers_to_transform must be an array of integers";
            return rep;
        }
        for (id elem in static_cast<NSArray*>(ltt_obj)) {
            if (![elem isKindOfClass:[NSNumber class]]) {
                rep.error = "Non-numeric entry in layers_to_transform";
                return rep;
            }
            const int64_t lv = [elem longLongValue];
            if (lv < 0 || lv >= int64_t(model_num_layers)) {
                rep.error = "layers_to_transform layer out of range: " + std::to_string(lv);
                return rep;
            }
            cfg_layers.push_back(static_cast<uint32_t>(lv));
        }
        std::sort(cfg_layers.begin(), cfg_layers.end());
        cfg_layers.erase(std::unique(cfg_layers.begin(), cfg_layers.end()), cfg_layers.end());
    }

    // 2. Parse adapter_model.safetensors header
    const std::string wt_path = adapter_dir + "/adapter_model.safetensors";
    std::ifstream ifs(wt_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        rep.error = "Cannot open adapter_model.safetensors: " + wt_path;
        return rep;
    }
    const std::streamoff file_sz_off = ifs.tellg();
    if (file_sz_off < 8) {
        rep.error = "adapter_model.safetensors is truncated (< 8 bytes)";
        return rep;
    }
    const uint64_t file_sz = static_cast<uint64_t>(file_sz_off);
    ifs.seekg(0, std::ios::beg);
    uint64_t hdr_len = 0ULL;
    if (!ifs.read(reinterpret_cast<char*>(&hdr_len), 8)) {
        rep.error = "Failed reading safetensors header length";
        return rep;
    }
    if (hdr_len == 0ULL || hdr_len > kMaxSafetensorsHeader || 8ULL + hdr_len > file_sz) {
        rep.error = "Invalid safetensors header length: " + std::to_string(hdr_len);
        return rep;
    }
    std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
    if (!ifs.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len))) {
        rep.error = "Failed reading safetensors header JSON";
        return rep;
    }
    const uint64_t data_base = 8ULL + hdr_len;

    NSData* hdr_data = [NSData dataWithBytes:hdr_str.data() length:hdr_str.size()];
    id hdr_obj = [NSJSONSerialization JSONObjectWithData:hdr_data options:0 error:&jerr];
    if (![hdr_obj isKindOfClass:[NSDictionary class]]) {
        rep.error = "adapter_model.safetensors header is not a valid JSON object";
        return rep;
    }
    NSDictionary* hdr = static_cast<NSDictionary*>(hdr_obj);

    static const std::regex kWoBKeyRe(
        R"(^(?:base_model\.model\.)?layers\.(\d+)\.attn\.wo_b\.lora_([AB])(?:\.default)?\.weight$)");

    std::map<uint32_t, LayerPair> pairs;
    for (id raw_k in hdr) {
        if (![raw_k isKindOfClass:[NSString class]]) continue;
        const std::string key = [(NSString*)raw_k UTF8String];
        if (key == "__metadata__") continue;

        std::smatch sm;
        if (!std::regex_match(key, sm, kWoBKeyRe)) {
            rep.error = "Unexpected tensor key in adapter_model.safetensors (only attn.wo_b LoRA supported): " + key;
            return rep;
        }
        const uint64_t l_val = std::stoull(sm[1].str());
        if (l_val >= model_num_layers) {
            rep.error = "LoRA tensor layer index out of bounds [0.." +
                        std::to_string(model_num_layers - 1u) + "]: " + key;
            return rep;
        }
        const uint32_t layer_idx = static_cast<uint32_t>(l_val);
        const bool is_a = (sm[2].str() == "A");

        id meta_obj = hdr[raw_k];
        if (![meta_obj isKindOfClass:[NSDictionary class]]) {
            rep.error = "Malformed metadata for tensor: " + key;
            return rep;
        }
        NSDictionary* meta = static_cast<NSDictionary*>(meta_obj);
        id dtype_obj = meta[@"dtype"];
        id shape_obj = meta[@"shape"];
        id offs_obj = meta[@"data_offsets"];
        if (![dtype_obj isKindOfClass:[NSString class]] ||
            ![shape_obj isKindOfClass:[NSArray class]] ||
            ![offs_obj isKindOfClass:[NSArray class]] ||
            [(NSArray*)offs_obj count] != 2) {
            rep.error = "Missing dtype/shape/data_offsets for tensor: " + key;
            return rep;
        }

        TensorEntry te{};
        te.dtype = [(NSString*)dtype_obj UTF8String];
        if (te.dtype != "F32") {
            rep.error = "Unsupported dtype '" + te.dtype + "' for tensor '" + key + "' (expected F32)";
            return rep;
        }
        for (id dim_obj in static_cast<NSArray*>(shape_obj)) {
            if (![dim_obj isKindOfClass:[NSNumber class]]) {
                rep.error = "Non-numeric shape dim for tensor: " + key;
                return rep;
            }
            te.shape.push_back([dim_obj longLongValue]);
        }
        NSArray* offs_arr = static_cast<NSArray*>(offs_obj);
        te.start = [offs_arr[0] unsignedLongLongValue];
        te.end = [offs_arr[1] unsignedLongLongValue];
        if (te.end < te.start || data_base + te.end > file_sz) {
            rep.error = "Invalid data_offsets for tensor: " + key;
            return rep;
        }

        const int64_t exp_rows = is_a ? int64_t(rank) : int64_t(kWoBN);
        const int64_t exp_cols = is_a ? int64_t(kWoBK) : int64_t(rank);
        if (te.shape.size() != 2 || te.shape[0] != exp_rows || te.shape[1] != exp_cols) {
            rep.error = "Shape mismatch for tensor '" + key + "': expected [" +
                        std::to_string(exp_rows) + ", " + std::to_string(exp_cols) + "]";
            return rep;
        }
        const uint64_t exp_bytes = uint64_t(exp_rows) * uint64_t(exp_cols) * sizeof(float);
        if (te.end - te.start != exp_bytes) {
            rep.error = "Byte-length mismatch for tensor '" + key + "': expected " +
                        std::to_string(exp_bytes) + ", got " + std::to_string(te.end - te.start);
            return rep;
        }

        auto& lp = pairs[layer_idx];
        if (is_a) {
            if (lp.has_a) {
                rep.error = "Duplicate lora_A tensor for layer " + std::to_string(layer_idx);
                return rep;
            }
            lp.has_a = true;
            lp.key_a = key;
            lp.entry_a = std::move(te);
        } else {
            if (lp.has_b) {
                rep.error = "Duplicate lora_B tensor for layer " + std::to_string(layer_idx);
                return rep;
            }
            lp.has_b = true;
            lp.key_b = key;
            lp.entry_b = std::move(te);
        }
    }

    if (pairs.empty()) {
        rep.error = "No attn.wo_b LoRA tensor pairs found in adapter_model.safetensors";
        return rep;
    }

    std::vector<uint32_t> found_layers;
    found_layers.reserve(pairs.size());
    for (const auto& [l_idx, lp] : pairs) {
        if (!lp.has_a || !lp.has_b) {
            rep.error = "Incomplete LoRA A/B pair at layer " + std::to_string(l_idx);
            return rep;
        }
        found_layers.push_back(l_idx);
    }
    if (!cfg_layers.empty() && cfg_layers != found_layers) {
        rep.error = "layers_to_transform in adapter_config.json does not match safetensors layers";
        return rep;
    }

    // 3. Stage new BF16 GPU buffers atomically (keep existing adapter intact on any error)
    std::array<id<MTLBuffer>, kNumLayers> new_buf_a{};
    std::array<id<MTLBuffer>, kNumLayers> new_buf_b{};
    std::vector<float> tmp_f32;
    std::vector<uint16_t> tmp_bf16;
    uint64_t new_total_bytes = 0ULL;

    for (const auto& [l_idx, lp] : pairs) {
        // Read & validate lora_A [rank, 8192]
        const size_t n_a = size_t(rank) * size_t(kWoBK);
        tmp_f32.resize(n_a);
        ifs.seekg(static_cast<std::streamoff>(data_base + lp.entry_a.start), std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(tmp_f32.data()), static_cast<std::streamsize>(n_a * sizeof(float)))) {
            rep.error = "Failed reading tensor bytes for " + lp.key_a;
            return rep;
        }
        const uint64_t bytes_a = f32_to_bf16_checked(tmp_f32.data(), n_a, tmp_bf16, rep.error, lp.key_a);
        if (bytes_a == 0ULL) return rep;
        id<MTLBuffer> ba = alloc_shared_lora_buf(device, tmp_bf16);
        if (ba == nil) {
            rep.error = "Failed allocating Metal buffer for " + lp.key_a;
            return rep;
        }

        // Read & validate lora_B [5120, rank]
        const size_t n_b = size_t(kWoBN) * size_t(rank);
        tmp_f32.resize(n_b);
        ifs.seekg(static_cast<std::streamoff>(data_base + lp.entry_b.start), std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(tmp_f32.data()), static_cast<std::streamsize>(n_b * sizeof(float)))) {
            rep.error = "Failed reading tensor bytes for " + lp.key_b;
            return rep;
        }
        const uint64_t bytes_b = f32_to_bf16_checked(tmp_f32.data(), n_b, tmp_bf16, rep.error, lp.key_b);
        if (bytes_b == 0ULL) return rep;
        id<MTLBuffer> bb = alloc_shared_lora_buf(device, tmp_bf16);
        if (bb == nil) {
            rep.error = "Failed allocating Metal buffer for " + lp.key_b;
            return rep;
        }

        new_buf_a[l_idx] = ba;
        new_buf_b[l_idx] = bb;
        new_total_bytes += uint64_t(ba.length) + uint64_t(bb.length);
    }

    // 4. Commit atomically
    clear();
    loaded_ = true;
    adapter_dir_ = adapter_dir;
    rank_ = rank;
    alpha_ = alpha;
    scale_ = scale;
    num_layers_ = static_cast<uint32_t>(found_layers.size());
    total_bytes_ = new_total_bytes;
    active_layers_ = found_layers;
    for (uint32_t l_idx : found_layers) {
        layer_present_[l_idx] = true;
        buf_a_[l_idx] = new_buf_a[l_idx];
        buf_b_[l_idx] = new_buf_b[l_idx];
    }

    rep.ok = true;
    rep.rank = rank_;
    rep.alpha = alpha_;
    rep.scale = scale_;
    rep.num_layers = num_layers_;
    rep.layers = active_layers_;
    rep.bytes = total_bytes_;
    return rep;
}

bool WoBLoraDispatcher::fill_params(
    uint32_t layer_idx,
    uint32_t M,
    uint64_t x_gpu_addr,
    uint64_t y_gpu_addr,
    uint64_t mid_gpu_addr,
    uint64_t mid_bytes_cap,
    P4WoBLoraParamsHost& params_out,
    std::string& err_out) const
{
    if (!has_layer(layer_idx)) {
        err_out = "WoBLoraDispatcher: no adapter loaded for layer " + std::to_string(layer_idx);
        return false;
    }
    if (M == 0u) {
        err_out = "WoBLoraDispatcher: M must be >= 1";
        return false;
    }
    const uint64_t need_mid = uint64_t(M) * uint64_t(rank_) * sizeof(float);
    if (mid_gpu_addr == 0ULL || mid_bytes_cap < need_mid) {
        err_out = "WoBLoraDispatcher: mid scratch buffer too small (need " +
                  std::to_string(need_mid) + " B, have " + std::to_string(mid_bytes_cap) + " B)";
        return false;
    }
    if (x_gpu_addr == 0ULL || y_gpu_addr == 0ULL) {
        err_out = "WoBLoraDispatcher: null x/y GPU address";
        return false;
    }

    params_out = P4WoBLoraParamsHost{};
    params_out.x_ptr = x_gpu_addr;
    params_out.a_ptr = static_cast<uint64_t>(buf_a_[layer_idx].gpuAddress);
    params_out.b_ptr = static_cast<uint64_t>(buf_b_[layer_idx].gpuAddress);
    params_out.mid_ptr = mid_gpu_addr;
    params_out.y_ptr = y_gpu_addr;
    params_out.M = M;
    params_out.R = rank_;
    params_out.K = kWoBK;
    params_out.N = kWoBN;
    params_out.scale = scale_;
    params_out._pad0 = 0u;
    return true;
}

bool WoBLoraDispatcher::dispatch_with_params_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTL4ArgumentTable> at,
    uint32_t M,
    uint64_t params_gpu_addr,
    std::string& err_out) const
{
    if (!pipelines_ready_ || enc4 == nil || at == nil || params_gpu_addr == 0ULL) {
        err_out = "WoBLoraDispatcher: invalid encoder/table/params state";
        return false;
    }
    [at setAddress:params_gpu_addr atIndex:0];
    [enc4 setArgumentTable:at];

    if (M <= kSmallMThreshold) {
        // Pass A: (R, M, 1) TGs x 256 threads
        [enc4 setComputePipelineState:pso_a_small_];
        [enc4 dispatchThreadgroups:MTLSizeMake(rank_, M, 1u)
             threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc4 barrierAfterEncoderStages:MTLStageDispatch
                    beforeEncoderStages:MTLStageDispatch
                      visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass B: (ceil(N/8), M, 1) TGs x 256 threads
        [enc4 setArgumentTable:at];
        [enc4 setComputePipelineState:pso_b_small_];
        [enc4 dispatchThreadgroups:MTLSizeMake((kWoBN + 7u) / 8u, M, 1u)
             threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else {
        // Pass A: (ceil(R/32), ceil(M/32), 1) TGs x 128 threads
        [enc4 setComputePipelineState:pso_a_tiled_];
        [enc4 dispatchThreadgroups:MTLSizeMake((rank_ + 31u) / 32u, (M + 31u) / 32u, 1u)
             threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        [enc4 barrierAfterEncoderStages:MTLStageDispatch
                    beforeEncoderStages:MTLStageDispatch
                      visibilityOptions:MTL4VisibilityOptionDevice];

        // Pass B: (ceil(N/32), ceil(M/32), 1) TGs x 128 threads
        [enc4 setArgumentTable:at];
        [enc4 setComputePipelineState:pso_b_tiled_];
        [enc4 dispatchThreadgroups:MTLSizeMake((kWoBN + 31u) / 32u, (M + 31u) / 32u, 1u)
             threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
    return true;
}

} // namespace omlx::v41::p4
