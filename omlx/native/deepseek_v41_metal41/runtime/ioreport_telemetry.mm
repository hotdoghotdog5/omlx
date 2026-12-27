// SPDX-License-Identifier: MIT
// Pillar NP-1: Split Rootless AppleT6050dCLPC (nJ) + Async Targeted IOReport Residency Telemetry

#import "ioreport_telemetry.h"

#import <CoreFoundation/CoreFoundation.h>
#import <IOKit/IOKitLib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>
#include <utility>

extern "C" {
typedef struct __IOReportSubscriptionRef* IOReportSubscriptionRef;
CFDictionaryRef IOReportCopyChannelsInGroup(
    CFStringRef group, CFStringRef subgroup, uint64_t a, uint64_t b, uint64_t c);
void IOReportMergeChannels(CFDictionaryRef a, CFDictionaryRef b, CFTypeRef nil_arg);
IOReportSubscriptionRef IOReportCreateSubscription(
    void* a, CFMutableDictionaryRef desiredChannels, CFMutableDictionaryRef* subbedChannels,
    uint64_t channel_id, CFTypeRef b);
CFDictionaryRef IOReportCreateSamples(
    IOReportSubscriptionRef sub, CFMutableDictionaryRef subbedChannels, CFTypeRef a);
CFDictionaryRef IOReportCreateSamplesDelta(
    CFDictionaryRef prev, CFDictionaryRef curr, CFTypeRef a);
int IOReportIterate(CFDictionaryRef samples, int (^block)(CFDictionaryRef ch));
CFStringRef IOReportChannelGetGroup(CFDictionaryRef ch);
CFStringRef IOReportChannelGetSubGroup(CFDictionaryRef ch);
CFStringRef IOReportChannelGetChannelName(CFDictionaryRef ch);
CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef ch);
int32_t IOReportChannelGetFormat(CFDictionaryRef ch);
int32_t IOReportStateGetCount(CFDictionaryRef ch);
CFStringRef IOReportStateGetNameForIndex(CFDictionaryRef ch, int32_t idx);
int64_t IOReportStateGetResidency(CFDictionaryRef ch, int32_t idx);
int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef ch, int32_t idx);
uint64_t IOReportChannelGetChannelID(CFDictionaryRef ch);
}

namespace v41 {

namespace {

static inline double steady_ms() noexcept {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static std::string cf_to_std(CFStringRef s) {
    if (!s) return "";
    char buf[512];
    if (CFStringGetCString(s, buf, sizeof(buf), kCFStringEncodingUTF8)) {
        return std::string(buf);
    }
    CFIndex len = CFStringGetLength(s);
    CFIndex max_sz = CFStringGetMaximumSizeForEncoding(len, kCFStringEncodingUTF8) + 1;
    std::string out(static_cast<size_t>(max_sz), '\0');
    if (CFStringGetCString(s, out.data(), max_sz, kCFStringEncodingUTF8)) {
        out.resize(std::strlen(out.c_str()));
        return out;
    }
    return "";
}

static std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8u);
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char esc[7];
                    std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned int>(c));
                    o += esc;
                } else {
                    o.push_back(ch);
                }
                break;
        }
    }
    return o;
}

static double unit_scale_joules(const std::string& unit) noexcept {
    if (unit.find("nJ") != std::string::npos) return 1e-9;
    if (unit.find("uJ") != std::string::npos || unit.find("\xC2\xB5J") != std::string::npos) return 1e-6;
    if (unit.find("mJ") != std::string::npos) return 1e-3;
    if (unit == "J") return 1.0;
    return 0.0;
}

// Synthesize an AppleCLPC Energy Counters channel dict (format=1, category=2, elem=1, unit=nJ)
static CFMutableDictionaryRef make_clpc_nj_channel(uint64_t driver_id, uint64_t chan_id, const char* name) {
    const int64_t channel_type = int64_t(1) | (int64_t(2) << 16) | (int64_t(1) << 32);
    const int64_t unit_nj = (int64_t(3) << 56) | (int64_t(118) << 32);

    const int64_t id_s = static_cast<int64_t>(chan_id);
    CFNumberRef cf_id = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &id_s);
    CFNumberRef cf_type = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &channel_type);
    CFStringRef cf_name = CFStringCreateWithCString(kCFAllocatorDefault, name, kCFStringEncodingUTF8);
    const void* legend_vals[3] = {cf_id, cf_type, cf_name};
    CFArrayRef legend = CFArrayCreate(kCFAllocatorDefault, legend_vals, 3, &kCFTypeArrayCallBacks);
    CFRelease(cf_id);
    CFRelease(cf_type);
    CFRelease(cf_name);

    CFNumberRef cf_unit = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &unit_nj);
    const void* info_keys[1] = {CFSTR("IOReportChannelUnit")};
    const void* info_vals[1] = {cf_unit};
    CFDictionaryRef info = CFDictionaryCreate(
        kCFAllocatorDefault, info_keys, info_vals, 1,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFRelease(cf_unit);

    const int64_t drv_s = static_cast<int64_t>(driver_id);
    CFNumberRef cf_drv = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &drv_s);
    const void* ch_keys[6] = {
        CFSTR("DriverID"),
        CFSTR("DriverName"),
        CFSTR("IOReportGroupName"),
        CFSTR("IOReportSubGroupName"),
        CFSTR("IOReportChannelInfo"),
        CFSTR("LegendChannel"),
    };
    const void* ch_vals[6] = {
        cf_drv,
        CFSTR("AppleCLPC"),
        CFSTR("CLPC"),
        CFSTR("Energy Counters"),
        info,
        legend,
    };
    CFDictionaryRef ch = CFDictionaryCreate(
        kCFAllocatorDefault, ch_keys, ch_vals, 6,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFMutableDictionaryRef mch = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, ch);
    CFRelease(ch);
    CFRelease(cf_drv);
    CFRelease(info);
    CFRelease(legend);
    return mch;
}

static bool discover_apple_clpc(uint64_t& entry_id_out, std::string& bundle_out, std::string& name_match_out) {
    entry_id_out = 0ULL;
    bundle_out.clear();
    name_match_out.clear();

    io_iterator_t iter = IO_OBJECT_NULL;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AppleCLPC"), &iter) != KERN_SUCCESS) {
        return false;
    }
    io_registry_entry_t entry = IO_OBJECT_NULL;
    while ((entry = IOIteratorNext(iter)) != IO_OBJECT_NULL) {
        uint64_t eid = 0ULL;
        if (IORegistryEntryGetRegistryEntryID(entry, &eid) == KERN_SUCCESS && entry_id_out == 0ULL) {
            entry_id_out = eid;
            CFTypeRef b = IORegistryEntryCreateCFProperty(
                entry, CFSTR("CFBundleIdentifier"), kCFAllocatorDefault, 0);
            if (b != nullptr && CFGetTypeID(b) == CFStringGetTypeID()) {
                bundle_out = cf_to_std(static_cast<CFStringRef>(b));
            }
            if (b != nullptr) CFRelease(b);

            CFTypeRef nm = IORegistryEntryCreateCFProperty(
                entry, CFSTR("IONameMatched"), kCFAllocatorDefault, 0);
            if (nm != nullptr && CFGetTypeID(nm) == CFStringGetTypeID()) {
                name_match_out = cf_to_std(static_cast<CFStringRef>(nm));
            }
            if (nm != nullptr) CFRelease(nm);
        }
        IOObjectRelease(entry);
    }
    IOObjectRelease(iter);
    return entry_id_out != 0ULL;
}

static bool is_expected_dcs_channel_name(const std::string& name) {
    return (name.rfind("DIE_0_DCS_F", 0) == 0 ||
            name.rfind("DIE_0_GFX_DCS_F", 0) == 0 ||
            name.rfind("DIE_1_DCS_F", 0) == 0 ||
            name.rfind("DIE_1_GFX_DCS_F", 0) == 0);
}

static void write_json_map(std::ostringstream& oss, const std::map<std::string, double>& m) {
    oss << "{";
    bool first = true;
    for (const auto& [k, v] : m) {
        if (!first) oss << ", ";
        first = false;
        oss << "\"" << json_escape(k) << "\": " << v;
    }
    oss << "}";
}

} // namespace

// ============================================================================
// Pure-CPU GPUPH summary helper
// ============================================================================
void summarize_gpuph_residency(
    const std::map<std::string, int64_t>& raw_ticks,
    IoReportResidencySnapshot& out)
{
    int64_t total_all = 0;
    int64_t off_ticks = 0;
    int64_t p13_ticks = 0;
    int64_t p9_12_ticks = 0;
    int64_t p3_4_ticks = 0;

    for (const auto& [sname, ticks] : raw_ticks) {
        if (ticks < 0) continue;
        total_all += ticks;
        if (sname == "OFF" || sname == "DOWN") {
            off_ticks += ticks;
        } else if (sname == "P13" || sname == "P13a" || sname == "P13b" || sname.rfind("P13", 0) == 0) {
            p13_ticks += ticks;
        } else if (sname == "P9" || sname == "P10" || sname == "P11" || sname == "P12") {
            p9_12_ticks += ticks;
        } else if (sname == "P3" || sname == "P4") {
            p3_4_ticks += ticks;
        }
    }

    out.gpuph_states.clear();
    if (total_all > 0) {
        const double inv_all = 100.0 / static_cast<double>(total_all);
        for (const auto& [sname, ticks] : raw_ticks) {
            if (ticks >= 0) {
                out.gpuph_states[sname] = static_cast<double>(ticks) * inv_all;
            }
        }
        out.off_pct = static_cast<double>(off_ticks) * inv_all;
        out.p13_incl_off_pct = static_cast<double>(p13_ticks) * inv_all;
        out.p9_12_incl_off_pct = static_cast<double>(p9_12_ticks) * inv_all;
        out.p3_4_incl_off_pct = static_cast<double>(p3_4_ticks) * inv_all;
    } else {
        out.off_pct = 0.0;
        out.p13_incl_off_pct = 0.0;
        out.p9_12_incl_off_pct = 0.0;
        out.p3_4_incl_off_pct = 0.0;
    }

    const int64_t active_ticks = total_all - off_ticks;
    out.p13_active_pct = (active_ticks > 0)
        ? (100.0 * static_cast<double>(p13_ticks) / static_cast<double>(active_ticks))
        : 0.0;
}

std::string ClpcEnergyDelta::to_json() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{"
        << "\"valid\": " << (valid ? "true" : "false") << ", "
        << "\"using_apple_clpc\": " << (using_apple_clpc ? "true" : "false") << ", "
        << "\"driver_bundle_id\": \"" << json_escape(driver_bundle_id) << "\", "
        << "\"name_matched\": \"" << json_escape(name_matched) << "\", "
        << "\"registry_entry_id\": " << registry_entry_id << ", "
        << "\"dt_s\": " << dt_s << ", "
        << "\"sample_start_ms\": " << sample_start_ms << ", "
        << "\"sample_end_ms\": " << sample_end_ms << ", "
        << "\"cpu_nj\": " << cpu_nj << ", "
        << "\"gpu_nj\": " << gpu_nj << ", "
        << "\"ane_nj\": " << ane_nj << ", "
        << "\"dram_nj\": " << dram_nj << ", "
        << "\"dcs_nj\": " << dcs_nj << ", "
        << "\"pkg_nj\": " << pkg_nj << ", "
        << "\"cpu_w\": " << cpu_w << ", "
        << "\"gpu_w\": " << gpu_w << ", "
        << "\"ane_w\": " << ane_w << ", "
        << "\"dram_w\": " << dram_w << ", "
        << "\"dcs_w\": " << dcs_w << ", "
        << "\"pkg_w\": " << pkg_w << ", "
        << "\"error\": \"" << json_escape(error) << "\""
        << "}";
    return oss.str();
}

std::string IoReportResidencySnapshot::to_json() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{"
        << "\"valid\": " << (valid ? "true" : "false") << ", "
        << "\"sample_seq\": " << sample_seq << ", "
        << "\"dt_s\": " << dt_s << ", "
        << "\"s0_ms\": " << s0_ms << ", "
        << "\"s1_ms\": " << s1_ms << ", "
        << "\"off_pct\": " << off_pct << ", "
        << "\"p13_incl_off_pct\": " << p13_incl_off_pct << ", "
        << "\"p13_active_pct\": " << p13_active_pct << ", "
        << "\"p9_12_incl_off_pct\": " << p9_12_incl_off_pct << ", "
        << "\"p3_4_incl_off_pct\": " << p3_4_incl_off_pct << ", "
        << "\"bst_p13_pct\": " << bst_p13_pct << ", "
        << "\"no_cltm_pct\": " << no_cltm_pct << ", "
        << "\"pmu_rc_none_pct\": " << pmu_rc_none_pct << ", "
        << "\"dcs_channels_observed\": " << dcs_channels_observed << ", "
        << "\"gpuph_states\": ";
    write_json_map(oss, gpuph_states);
    oss << ", \"bstgpuph_states\": ";
    write_json_map(oss, bstgpuph_states);
    oss << ", \"gpu_cltm_states\": ";
    write_json_map(oss, gpu_cltm_states);
    oss << ", \"pmu_rc_states\": ";
    write_json_map(oss, pmu_rc_states);
    oss << ", \"dcs_residency_pct\": ";
    write_json_map(oss, dcs_residency_pct);
    oss << ", \"error\": \"" << json_escape(error) << "\"}";
    return oss.str();
}

// ============================================================================
// Sampler A: ClpcEnergySampler (~0.15 ms rootless AppleT6050dCLPC nJ)
// ============================================================================
struct ClpcEnergySampler::Impl {
    mutable std::mutex mu;
    bool ready = false;
    bool using_apple_clpc = false;
    uint64_t registry_entry_id = 0ULL;
    std::string driver_bundle_id;
    std::string name_matched;

    IOReportSubscriptionRef sub = nullptr;
    CFMutableDictionaryRef subbed = nullptr;
    CFDictionaryRef window_s0 = nullptr;
    double window_t0_ms = 0.0;
    double window_s0_cost_ms = 0.0;

    void release_locked() {
        if (window_s0 != nullptr) {
            CFRelease(window_s0);
            window_s0 = nullptr;
        }
        if (subbed != nullptr) {
            CFRelease(subbed);
            subbed = nullptr;
        }
        if (sub != nullptr) {
            CFRelease(sub);
            sub = nullptr;
        }
        ready = false;
        using_apple_clpc = false;
    }
};

ClpcEnergySampler::ClpcEnergySampler() : impl_(std::make_unique<Impl>()) {}

ClpcEnergySampler::~ClpcEnergySampler() {
    close();
}

bool ClpcEnergySampler::init(std::string* err_out) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->release_locked();

    uint64_t eid = 0ULL;
    std::string bundle;
    std::string nm;
    if (!discover_apple_clpc(eid, bundle, nm)) {
        if (err_out) *err_out = "AppleCLPC service not found in IORegistry";
        return false;
    }

    impl_->registry_entry_id = eid;
    impl_->driver_bundle_id = bundle;
    impl_->name_matched = nm;

    // Synthesize the 6 AppleT6050dCLPC nJ channels (rootless on macOS 27.2.1!).
    // We never fall back to frozen macOS 27 Energy Model mJ channels.
    CFMutableArrayRef arr = CFArrayCreateMutable(kCFAllocatorDefault, 6, &kCFTypeArrayCallBacks);
    for (const auto& sp : kAppleT6050dClpcChannels) {
        CFMutableDictionaryRef ch = make_clpc_nj_channel(eid, sp.full_id(), sp.name);
        CFArrayAppendValue(arr, ch);
        CFRelease(ch);
    }
    CFMutableDictionaryRef dict = CFDictionaryCreateMutable(
        kCFAllocatorDefault, 1,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFDictionarySetValue(dict, CFSTR("IOReportChannels"), arr);
    CFRelease(arr);

    CFMutableDictionaryRef subbed = nullptr;
    IOReportSubscriptionRef sub = IOReportCreateSubscription(nullptr, dict, &subbed, 0, nullptr);
    CFRelease(dict);
    if (sub == nullptr || subbed == nullptr) {
        if (subbed != nullptr) CFRelease(subbed);
        if (sub != nullptr) CFRelease(sub);
        if (err_out) *err_out = "IOReportCreateSubscription failed for AppleCLPC Energy Counters";
        return false;
    }

    impl_->sub = sub;
    impl_->subbed = subbed;
    impl_->using_apple_clpc = (bundle == "com.apple.driver.AppleT6050dCLPC");
    impl_->ready = true;
    return true;
}

bool ClpcEnergySampler::is_ready() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->ready;
}

std::string ClpcEnergySampler::driver_bundle_id() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->driver_bundle_id;
}

uint64_t ClpcEnergySampler::registry_entry_id() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->registry_entry_id;
}

bool ClpcEnergySampler::begin_window(std::string* err_out) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->ready || impl_->sub == nullptr || impl_->subbed == nullptr) {
        if (err_out) *err_out = "ClpcEnergySampler not initialized";
        return false;
    }
    if (impl_->window_s0 != nullptr) {
        CFRelease(impl_->window_s0);
        impl_->window_s0 = nullptr;
    }
    const double t0 = steady_ms();
    CFDictionaryRef s0 = IOReportCreateSamples(impl_->sub, impl_->subbed, nullptr);
    const double t1 = steady_ms();
    if (s0 == nullptr) {
        if (err_out) *err_out = "IOReportCreateSamples(s0) failed for AppleCLPC";
        return false;
    }
    impl_->window_s0 = s0;
    impl_->window_s0_cost_ms = t1 - t0;
    impl_->window_t0_ms = 0.5 * (t0 + t1);
    return true;
}

ClpcEnergyDelta ClpcEnergySampler::end_window() {
    ClpcEnergyDelta out{};
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->ready || impl_->sub == nullptr || impl_->subbed == nullptr || impl_->window_s0 == nullptr) {
        out.error = "ClpcEnergySampler::end_window called without active begin_window";
        return out;
    }
    out.using_apple_clpc = impl_->using_apple_clpc;
    out.driver_bundle_id = impl_->driver_bundle_id;
    out.name_matched = impl_->name_matched;
    out.registry_entry_id = impl_->registry_entry_id;
    out.sample_start_ms = impl_->window_s0_cost_ms;

    const double t_before = steady_ms();
    CFDictionaryRef s1 = IOReportCreateSamples(impl_->sub, impl_->subbed, nullptr);
    const double t_after = steady_ms();
    out.sample_end_ms = t_after - t_before;
    const double t1_mid_ms = 0.5 * (t_before + t_after);
    out.dt_s = std::max(1e-9, (t1_mid_ms - impl_->window_t0_ms) * 1e-3);

    CFDictionaryRef s0 = impl_->window_s0;
    impl_->window_s0 = nullptr;
    if (s1 == nullptr) {
        CFRelease(s0);
        out.error = "IOReportCreateSamples(s1) failed for AppleCLPC";
        return out;
    }

    CFDictionaryRef delta = IOReportCreateSamplesDelta(s0, s1, nullptr);
    CFRelease(s0);
    CFRelease(s1);
    if (delta == nullptr) {
        out.error = "IOReportCreateSamplesDelta failed for AppleCLPC";
        return out;
    }

    ClpcEnergyDelta* out_ptr = &out;
    uint32_t matched_mask = 0u;
    uint32_t* matched_mask_ptr = &matched_mask;
    IOReportIterate(delta, ^int(CFDictionaryRef ch) {
        if (IOReportChannelGetFormat(ch) != 1) return 0;
        const std::string name = cf_to_std(IOReportChannelGetChannelName(ch));
        const std::string unit = cf_to_std(IOReportChannelGetUnitLabel(ch));
        const int64_t val = IOReportSimpleGetIntegerValue(ch, 0);
        const bool is_exact_nj = (unit == "nJ");
        const double scale_j = is_exact_nj ? 1e-9 : unit_scale_joules(unit);
        const int64_t val_nj = is_exact_nj
            ? val
            : static_cast<int64_t>(std::llround(static_cast<double>(val) *
                                                ((scale_j > 0.0) ? (scale_j * 1e9) : 1.0)));
        const double watts = (scale_j > 0.0 && out_ptr->dt_s > 0.0)
            ? (static_cast<double>(val) * scale_j / out_ptr->dt_s)
            : (static_cast<double>(val_nj) * 1e-9 / out_ptr->dt_s);

        if (name == "CPU Energy") {
            out_ptr->cpu_nj = val_nj;
            out_ptr->cpu_w = watts;
            *matched_mask_ptr |= (1u << 0);
        } else if (name == "GPU Energy") {
            out_ptr->gpu_nj = val_nj;
            out_ptr->gpu_w = watts;
            *matched_mask_ptr |= (1u << 1);
        } else if (name == "ANE") {
            out_ptr->ane_nj = val_nj;
            out_ptr->ane_w = watts;
            *matched_mask_ptr |= (1u << 2);
        } else if (name == "DRAM") {
            out_ptr->dram_nj = val_nj;
            out_ptr->dram_w = watts;
            *matched_mask_ptr |= (1u << 3);
        } else if (name == "DCS") {
            out_ptr->dcs_nj = val_nj;
            out_ptr->dcs_w = watts;
            *matched_mask_ptr |= (1u << 4);
        } else if (name == "Package Energy") {
            out_ptr->pkg_nj = val_nj;
            out_ptr->pkg_w = watts;
            *matched_mask_ptr |= (1u << 5);
        }
        return 0;
    });
    CFRelease(delta);
    constexpr uint32_t kAllClpcChannelsMask = (1u << 6) - 1u;
    if (matched_mask != kAllClpcChannelsMask) {
        out.valid = false;
        std::ostringstream es;
        es << "AppleCLPC delta missing expected Energy Counters channels (matched_mask=0x"
           << std::hex << matched_mask << ", expected=0x" << kAllClpcChannelsMask << ")";
        out.error = es.str();
        return out;
    }
    out.valid = true;
    return out;
}

ClpcEnergyDelta ClpcEnergySampler::sample_window(uint32_t window_ms) {
    std::string err;
    if (!begin_window(&err)) {
        ClpcEnergyDelta d{};
        d.error = err;
        return d;
    }
    if (window_ms > 0u) {
        std::this_thread::sleep_for(std::chrono::milliseconds(window_ms));
    }
    return end_window();
}

void ClpcEnergySampler::close() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->release_locked();
}

// ============================================================================
// Sampler B: IoReportResidencySampler (Async >=1 s targeted GPU Stats + SoC Stats)
// ============================================================================
struct IoReportResidencySampler::Impl {
    mutable std::mutex mu;
    bool ready = false;
    IOReportSubscriptionRef sub = nullptr;
    CFMutableDictionaryRef subbed = nullptr;

    mutable std::mutex snap_mu;
    IoReportResidencySnapshot latest{};
    uint64_t seq = 0ULL;

    std::atomic<bool> running{false};
    std::atomic<bool> stop_req{false};
    uint32_t poll_interval_ms = kDefaultResidencyPollIntervalMs;
    mutable std::mutex lifecycle_mu;
    std::mutex cv_mu;
    std::condition_variable cv;
    std::thread bg_thread;

    IoReportResidencySnapshot parse_delta_locked(
        CFDictionaryRef s0,
        CFDictionaryRef s1,
        double dt_s,
        double s0_ms,
        double s1_ms)
    {
        IoReportResidencySnapshot snap{};
        snap.dt_s = dt_s;
        snap.s0_ms = s0_ms;
        snap.s1_ms = s1_ms;

        CFDictionaryRef delta = IOReportCreateSamplesDelta(s0, s1, nullptr);
        if (delta == nullptr) {
            snap.error = "IOReportCreateSamplesDelta failed for residency groups";
            return snap;
        }

        std::map<std::string, int64_t> gpuph_raw;
        std::map<std::string, int64_t>* gpuph_raw_ptr = &gpuph_raw;
        IoReportResidencySnapshot* snap_ptr = &snap;

        IOReportIterate(delta, ^int(CFDictionaryRef ch) {
            if (IOReportChannelGetFormat(ch) != 2) return 0; // State residency only
            const std::string group = cf_to_std(IOReportChannelGetGroup(ch));
            const std::string name = cf_to_std(IOReportChannelGetChannelName(ch));
            const int32_t cnt = IOReportStateGetCount(ch);
            if (cnt <= 0) return 0;

            int64_t tot = 0;
            std::vector<std::pair<std::string, int64_t>> states;
            states.reserve(static_cast<size_t>(cnt));
            for (int32_t i = 0; i < cnt; ++i) {
                std::string sn = cf_to_std(IOReportStateGetNameForIndex(ch, i));
                const int64_t res = IOReportStateGetResidency(ch, i);
                states.emplace_back(std::move(sn), res);
                if (res > 0) tot += res;
            }

            if (group == "GPU Stats") {
                if (name == "GPUPH") {
                    for (const auto& [sn, res] : states) {
                        (*gpuph_raw_ptr)[sn] += std::max<int64_t>(0, res);
                    }
                } else if (name == "BSTGPUPH" && tot > 0) {
                    const double inv = 100.0 / static_cast<double>(tot);
                    double bst_p13 = 0.0;
                    for (const auto& [sn, res] : states) {
                        const double pct = static_cast<double>(std::max<int64_t>(0, res)) * inv;
                        snap_ptr->bstgpuph_states[sn] = pct;
                        if (sn == "P13" || sn.rfind("P13", 0) == 0) bst_p13 += pct;
                    }
                    snap_ptr->bst_p13_pct = bst_p13;
                } else if (name == "GPU_CLTM" && tot > 0) {
                    const double inv = 100.0 / static_cast<double>(tot);
                    for (const auto& [sn, res] : states) {
                        const double pct = static_cast<double>(std::max<int64_t>(0, res)) * inv;
                        snap_ptr->gpu_cltm_states[sn] = pct;
                        if (sn == "NO_CLTM" || sn == "NONE" || sn == "OFF") {
                            snap_ptr->no_cltm_pct += pct;
                        }
                    }
                } else if (name == "PMU_RC" && tot > 0) {
                    const double inv = 100.0 / static_cast<double>(tot);
                    for (const auto& [sn, res] : states) {
                        const double pct = static_cast<double>(std::max<int64_t>(0, res)) * inv;
                        snap_ptr->pmu_rc_states[sn] = pct;
                        if (sn == "NONE" || sn == "NO_LOSS" || sn == "OFF" || sn == "OK") {
                            snap_ptr->pmu_rc_none_pct += pct;
                        }
                    }
                }
            } else if (group == "SoC Stats" && is_expected_dcs_channel_name(name)) {
                double act_pct = 0.0;
                if (tot > 0) {
                    const double inv = 100.0 / static_cast<double>(tot);
                    for (const auto& [sn, res] : states) {
                        if (sn == "ACT" || sn == "ON" || sn == "ACTIVE") {
                            act_pct += static_cast<double>(std::max<int64_t>(0, res)) * inv;
                        }
                    }
                }
                snap_ptr->dcs_residency_pct[name] = act_pct;
            }
            return 0;
        });
        CFRelease(delta);

        summarize_gpuph_residency(gpuph_raw, snap);
        snap.dcs_channels_observed = static_cast<uint32_t>(snap.dcs_residency_pct.size());
        snap.valid = true;
        return snap;
    }

    void release_sub_locked() {
        if (subbed != nullptr) {
            CFRelease(subbed);
            subbed = nullptr;
        }
        if (sub != nullptr) {
            CFRelease(sub);
            sub = nullptr;
        }
        ready = false;
    }
};

IoReportResidencySampler::IoReportResidencySampler() : impl_(std::make_unique<Impl>()) {}

IoReportResidencySampler::~IoReportResidencySampler() {
    close();
}

bool IoReportResidencySampler::init(std::string* err_out) {
    stop_async();
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->release_sub_locked();

    // Targeted subscription ONLY: "GPU Stats" + "SoC Stats" (zero Energy Model / zero full-table bloat)
    const char* kGroups[2] = {"GPU Stats", "SoC Stats"};
    CFMutableDictionaryRef merged = nullptr;
    for (const char* g : kGroups) {
        CFStringRef gs = CFStringCreateWithCString(kCFAllocatorDefault, g, kCFStringEncodingUTF8);
        CFDictionaryRef ch = IOReportCopyChannelsInGroup(gs, nullptr, 0, 0, 0);
        CFRelease(gs);
        if (ch == nullptr) continue;
        if (merged == nullptr) {
            merged = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, ch);
        } else {
            IOReportMergeChannels(merged, ch, nullptr);
        }
        CFRelease(ch);
    }
    if (merged == nullptr) {
        if (err_out) *err_out = "IOReportCopyChannelsInGroup failed for GPU Stats / SoC Stats";
        return false;
    }

    CFMutableDictionaryRef subbed = nullptr;
    IOReportSubscriptionRef sub = IOReportCreateSubscription(nullptr, merged, &subbed, 0, nullptr);
    CFRelease(merged);
    if (sub == nullptr || subbed == nullptr) {
        if (subbed != nullptr) CFRelease(subbed);
        if (sub != nullptr) CFRelease(sub);
        if (err_out) *err_out = "IOReportCreateSubscription failed for GPU Stats / SoC Stats";
        return false;
    }

    impl_->sub = sub;
    impl_->subbed = subbed;
    impl_->ready = true;
    return true;
}

bool IoReportResidencySampler::is_ready() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->ready;
}

IoReportResidencySnapshot IoReportResidencySampler::sample_once(uint32_t window_ms) {
    IoReportResidencySnapshot out{};
    CFDictionaryRef s0 = nullptr;
    double s0_ms = 0.0;
    double t_start_ms = 0.0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (!impl_->ready || impl_->sub == nullptr || impl_->subbed == nullptr) {
            out.error = "IoReportResidencySampler not initialized";
            return out;
        }
        const double a = steady_ms();
        s0 = IOReportCreateSamples(impl_->sub, impl_->subbed, nullptr);
        const double b = steady_ms();
        s0_ms = b - a;
        t_start_ms = b;
    }
    if (s0 == nullptr) {
        out.error = "IOReportCreateSamples(s0) failed";
        return out;
    }

    if (window_ms > 0u) {
        std::this_thread::sleep_for(std::chrono::milliseconds(window_ms));
    }

    CFDictionaryRef s1 = nullptr;
    double s1_ms = 0.0;
    double dt_s = 0.0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (!impl_->ready || impl_->sub == nullptr || impl_->subbed == nullptr) {
            CFRelease(s0);
            out.error = "IoReportResidencySampler closed during sample_once";
            return out;
        }
        const double a = steady_ms();
        dt_s = std::max(1e-9, (a - t_start_ms) * 1e-3);
        s1 = IOReportCreateSamples(impl_->sub, impl_->subbed, nullptr);
        const double b = steady_ms();
        s1_ms = b - a;
        if (s1 == nullptr) {
            CFRelease(s0);
            out.error = "IOReportCreateSamples(s1) failed";
            return out;
        }
        out = impl_->parse_delta_locked(s0, s1, dt_s, s0_ms, s1_ms);
    }
    CFRelease(s0);
    CFRelease(s1);

    if (out.valid) {
        std::lock_guard<std::mutex> slk(impl_->snap_mu);
        out.sample_seq = ++impl_->seq;
        impl_->latest = out;
    }
    return out;
}

bool IoReportResidencySampler::start_async(uint32_t interval_ms, std::string* err_out) {
    std::lock_guard<std::mutex> life_lk(impl_->lifecycle_mu);
    if (!is_ready()) {
        if (err_out) *err_out = "IoReportResidencySampler not initialized";
        return false;
    }
    if (impl_->bg_thread.joinable()) {
        if (impl_->running.load(std::memory_order_acquire)) {
            return true;
        }
        impl_->bg_thread.join();
    }
    // Enforce >= 1000 ms poll period so ~20 ms targeted IOReport stays strictly OFF hot path!
    impl_->poll_interval_ms = std::max<uint32_t>(interval_ms, kDefaultResidencyPollIntervalMs);
    impl_->stop_req.store(false, std::memory_order_release);
    impl_->running.store(true, std::memory_order_release);
    impl_->bg_thread = std::thread([this]() {
        CFDictionaryRef prev = nullptr;
        double prev_s_ms = 0.0;
        double prev_t_ms = 0.0;
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            if (impl_->ready && impl_->sub != nullptr && impl_->subbed != nullptr) {
                const double a = steady_ms();
                prev = IOReportCreateSamples(impl_->sub, impl_->subbed, nullptr);
                const double b = steady_ms();
                prev_s_ms = b - a;
                prev_t_ms = b;
            }
        }
        while (!impl_->stop_req.load(std::memory_order_acquire)) {
            {
                std::unique_lock<std::mutex> cv_lk(impl_->cv_mu);
                impl_->cv.wait_for(
                    cv_lk,
                    std::chrono::milliseconds(impl_->poll_interval_ms),
                    [this]() { return impl_->stop_req.load(std::memory_order_acquire); });
            }
            if (impl_->stop_req.load(std::memory_order_acquire)) break;

            CFDictionaryRef cur = nullptr;
            double cur_s_ms = 0.0;
            double cur_t_ms = 0.0;
            IoReportResidencySnapshot snap{};
            {
                std::lock_guard<std::mutex> lk(impl_->mu);
                if (!impl_->ready || impl_->sub == nullptr || impl_->subbed == nullptr) break;
                const double a = steady_ms();
                cur = IOReportCreateSamples(impl_->sub, impl_->subbed, nullptr);
                const double b = steady_ms();
                cur_s_ms = b - a;
                cur_t_ms = b;
                if (prev != nullptr && cur != nullptr) {
                    const double dt_s = std::max(1e-9, (a - prev_t_ms) * 1e-3);
                    snap = impl_->parse_delta_locked(prev, cur, dt_s, prev_s_ms, cur_s_ms);
                }
            }
            if (prev != nullptr) CFRelease(prev);
            prev = cur;
            prev_s_ms = cur_s_ms;
            prev_t_ms = cur_t_ms;

            if (snap.valid) {
                std::lock_guard<std::mutex> slk(impl_->snap_mu);
                snap.sample_seq = ++impl_->seq;
                impl_->latest = std::move(snap);
            }
        }
        if (prev != nullptr) CFRelease(prev);
        impl_->running.store(false, std::memory_order_release);
    });
    return true;
}

void IoReportResidencySampler::stop_async() {
    std::lock_guard<std::mutex> life_lk(impl_->lifecycle_mu);
    impl_->stop_req.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(impl_->cv_mu);
        impl_->cv.notify_all();
    }
    if (impl_->bg_thread.joinable()) {
        impl_->bg_thread.join();
    }
    impl_->running.store(false, std::memory_order_release);
}

bool IoReportResidencySampler::is_running() const noexcept {
    return impl_->running.load(std::memory_order_acquire);
}

IoReportResidencySnapshot IoReportResidencySampler::latest_snapshot() const {
    std::lock_guard<std::mutex> lk(impl_->snap_mu);
    return impl_->latest;
}

void IoReportResidencySampler::close() {
    stop_async();
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->release_sub_locked();
}

} // namespace v41
