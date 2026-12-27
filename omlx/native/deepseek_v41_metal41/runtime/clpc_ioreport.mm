// SPDX-License-Identifier: MIT
// UP4-P4: Native C++/ObjC++ AppleT6050dCLPC 6-Channel IOReport Energy Reader.
// Exact 6 verified channels from com.apple.driver.AppleT6050dCLPC (rt2_w01_clpc_ioreport_probe.mm).

#import "clpc_ioreport.h"

#import <CoreFoundation/CoreFoundation.h>
#import <IOKit/IOKitLib.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>

extern "C" {
typedef struct __IOReportSubscriptionRef* IOReportSubscriptionRef;
IOReportSubscriptionRef IOReportCreateSubscription(
    void* a,
    CFMutableDictionaryRef desiredChannels,
    CFMutableDictionaryRef* subbedChannels,
    uint64_t channel_id,
    CFTypeRef b);
CFDictionaryRef IOReportCreateSamples(
    IOReportSubscriptionRef sub,
    CFMutableDictionaryRef subbedChannels,
    CFTypeRef a);
CFDictionaryRef IOReportCreateSamplesDelta(
    CFDictionaryRef prev,
    CFDictionaryRef curr,
    CFTypeRef a);
int IOReportIterate(CFDictionaryRef samples, int (^block)(CFDictionaryRef ch));
CFStringRef IOReportChannelGetChannelName(CFDictionaryRef ch);
CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef ch);
int32_t IOReportChannelGetFormat(CFDictionaryRef ch);
int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef ch, int32_t idx);
uint64_t IOReportChannelGetChannelID(CFDictionaryRef ch);
}

namespace v41 {
namespace {

constexpr const char* kClpcBundleId = "com.apple.driver.AppleT6050dCLPC";

struct ClpcKeySpec {
    uint32_t index;
    uint32_t key;
    const char* name;
};

constexpr ClpcKeySpec kClpcSpecs[6] = {
    {16u, 0x18b3010eu, "CPU Energy"},
    {25u, 0xedeca11au, "GPU Energy"},
    {24u, 0x188bd883u, "ANE"},
    {26u, 0xa33196f9u, "DRAM"},
    {27u, 0x0b3c717eu, "DCS"},
    { 9u, 0x9ee79a95u, "Package Energy"},
};

std::string cf_to_std(CFStringRef s) {
    if (!s) return "";
    char buf[256];
    if (CFStringGetCString(s, buf, sizeof(buf), kCFStringEncodingUTF8)) {
        return std::string(buf);
    }
    return "";
}

inline void safe_cf_release(CFTypeRef ref) noexcept {
    if (ref != nullptr) {
        CFRelease(ref);
    }
}

double unit_scale_j(const std::string& u) {
    if (u.find("nJ") != std::string::npos) return 1e-9;
    // Match ASCII "uJ", micro sign U+00B5 ("\xc2\xb5J"), and Greek mu U+03BC ("\xce\xbcJ").
    if (u.find("uJ") != std::string::npos ||
        u.find("\xc2\xb5J") != std::string::npos ||
        u.find("\xce\xbcJ") != std::string::npos) {
        return 1e-6;
    }
    if (u.find("mJ") != std::string::npos) return 1e-3;
    if (u == "J") return 1.0;
    return 0.0;
}

double delta_watts_guarded(int64_t raw_delta, const std::string& unit, double dt_s, int32_t fmt, bool& ok) {
    ok = false;
    if (fmt != 1 || raw_delta < 0 || !std::isfinite(dt_s) || dt_s <= 0.0) {
        return 0.0;
    }
    const double sc = unit_scale_j(unit);
    if (sc <= 0.0) {
        return 0.0;
    }
    const double w = static_cast<double>(raw_delta) * sc / dt_s;
    if (!std::isfinite(w) || w < 0.0) {
        return 0.0;
    }
    ok = true;
    return w;
}

CFMutableDictionaryRef make_clpc_channel(uint64_t driver_id, uint64_t id, const char* name) {
    const int64_t channel_type = int64_t(1) | (int64_t(2) << 16) | (int64_t(1) << 32);
    const int64_t unit = (int64_t(3) << 56) | (int64_t(118) << 32); // nJ

    int64_t id_s = static_cast<int64_t>(id);
    CFNumberRef cf_id = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &id_s);
    CFNumberRef cf_type = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &channel_type);
    CFStringRef cf_name = CFStringCreateWithCString(kCFAllocatorDefault, name, kCFStringEncodingUTF8);
    if (!cf_id || !cf_type || !cf_name) {
        safe_cf_release(cf_id);
        safe_cf_release(cf_type);
        safe_cf_release(cf_name);
        return nullptr;
    }
    const void* legend_vals[3] = {cf_id, cf_type, cf_name};
    CFArrayRef legend = CFArrayCreate(kCFAllocatorDefault, legend_vals, 3, &kCFTypeArrayCallBacks);
    safe_cf_release(cf_id);
    safe_cf_release(cf_type);
    safe_cf_release(cf_name);
    if (!legend) {
        return nullptr;
    }

    CFNumberRef cf_unit = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &unit);
    if (!cf_unit) {
        safe_cf_release(legend);
        return nullptr;
    }
    const void* info_keys[1] = {CFSTR("IOReportChannelUnit")};
    const void* info_vals[1] = {cf_unit};
    CFDictionaryRef info = CFDictionaryCreate(
        kCFAllocatorDefault, info_keys, info_vals, 1,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    safe_cf_release(cf_unit);
    if (!info) {
        safe_cf_release(legend);
        return nullptr;
    }

    int64_t drv_s = static_cast<int64_t>(driver_id);
    CFNumberRef cf_drv = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &drv_s);
    if (!cf_drv) {
        safe_cf_release(info);
        safe_cf_release(legend);
        return nullptr;
    }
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
    CFMutableDictionaryRef mch = ch ? CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, ch) : nullptr;
    safe_cf_release(ch);
    safe_cf_release(cf_drv);
    safe_cf_release(info);
    safe_cf_release(legend);
    return mch;
}

struct ClpcState {
    std::mutex mu;
    bool attempted = false;
    bool ready = false;
    uint64_t entry_id = 0;
    std::string bundle_id;
    std::string init_error;
    IOReportSubscriptionRef sub = nullptr;
    CFMutableDictionaryRef subbed = nullptr;
    CFDictionaryRef prev_sample = nullptr;
    std::chrono::steady_clock::time_point prev_ts{};

    void ensure_init_locked() {
        if (attempted) return;
        attempted = true;

        io_iterator_t iter = IO_OBJECT_NULL;
        if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AppleCLPC"), &iter) != KERN_SUCCESS) {
            init_error = "IOServiceGetMatchingServices(AppleCLPC) failed";
            return;
        }
        io_registry_entry_t entry = IO_OBJECT_NULL;
        while ((entry = IOIteratorNext(iter)) != IO_OBJECT_NULL) {
            uint64_t eid = 0;
            if (IORegistryEntryGetRegistryEntryID(entry, &eid) == KERN_SUCCESS && entry_id == 0) {
                entry_id = eid;
                CFTypeRef b = IORegistryEntryCreateCFProperty(
                    entry, CFSTR("CFBundleIdentifier"), kCFAllocatorDefault, 0);
                if (b && CFGetTypeID(b) == CFStringGetTypeID()) {
                    bundle_id = cf_to_std(static_cast<CFStringRef>(b));
                }
                safe_cf_release(b);
            }
            IOObjectRelease(entry);
        }
        IOObjectRelease(iter);

        if (entry_id == 0 || bundle_id != kClpcBundleId) {
            init_error = "AppleT6050dCLPC service not found (bundle=" + bundle_id + ")";
            return;
        }

        CFMutableArrayRef arr = CFArrayCreateMutable(kCFAllocatorDefault, 0, &kCFTypeArrayCallBacks);
        if (!arr) {
            init_error = "CFArrayCreateMutable failed for AppleT6050dCLPC channels";
            return;
        }
        for (const auto& sp : kClpcSpecs) {
            const uint64_t full_id = (uint64_t(sp.index) << 32) | uint64_t(sp.key);
            CFMutableDictionaryRef ch = make_clpc_channel(entry_id, full_id, sp.name);
            if (ch != nullptr) {
                CFArrayAppendValue(arr, ch);
                safe_cf_release(ch);
            }
        }
        if (CFArrayGetCount(arr) == 0) {
            safe_cf_release(arr);
            init_error = "make_clpc_channel produced zero channels for AppleT6050dCLPC";
            return;
        }
        const void* dkeys[1] = {CFSTR("IOReportChannels")};
        const void* dvals[1] = {arr};
        CFDictionaryRef d = CFDictionaryCreate(
            kCFAllocatorDefault, dkeys, dvals, 1,
            &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CFMutableDictionaryRef md = d ? CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, d) : nullptr;
        safe_cf_release(d);
        safe_cf_release(arr);

        sub = md ? IOReportCreateSubscription(nullptr, md, &subbed, 0, nullptr) : nullptr;
        safe_cf_release(md);
        if (!sub || !subbed) {
            safe_cf_release(subbed);
            subbed = nullptr;
            safe_cf_release(sub);
            sub = nullptr;
            init_error = "IOReportCreateSubscription failed for AppleT6050dCLPC";
            return;
        }
        ready = true;
    }
};

ClpcState& clpc_state() {
    static auto* s = new ClpcState();
    return *s;
}

} // namespace

ClpcPowerSample read_clpc_power_snapshot() {
    ClpcPowerSample out{};
    @autoreleasepool {
        auto& st = clpc_state();
        std::lock_guard<std::mutex> lk(st.mu);
        st.ensure_init_locked();
        out.bundle_id = st.bundle_id;
        out.registry_entry_id = st.entry_id;
        if (!st.ready) {
            out.error = st.init_error;
            return out;
        }

        const auto now = std::chrono::steady_clock::now();
        CFDictionaryRef curr = IOReportCreateSamples(st.sub, st.subbed, nullptr);
        if (!curr) {
            out.error = "IOReportCreateSamples returned null";
            return out;
        }
        if (!st.prev_sample) {
            st.prev_sample = curr;
            st.prev_ts = now;
            out.error = "baseline_initialized";
            return out;
        }

        const double dt_s = std::chrono::duration<double>(now - st.prev_ts).count();
        CFDictionaryRef delta = IOReportCreateSamplesDelta(st.prev_sample, curr, nullptr);
        safe_cf_release(st.prev_sample);
        st.prev_sample = curr;
        st.prev_ts = now;

        if (!delta || !std::isfinite(dt_s) || dt_s <= 0.0) {
            safe_cf_release(delta);
            out.error = "IOReportCreateSamplesDelta failed or non-positive dt";
            return out;
        }

        ClpcPowerSample* dst = &out;
        __block uint32_t matched_channels = 0u;
        IOReportIterate(delta, ^int(CFDictionaryRef ch) {
            const int32_t fmt = IOReportChannelGetFormat(ch);
            const uint64_t cid = IOReportChannelGetChannelID(ch);
            const std::string unit = cf_to_std(IOReportChannelGetUnitLabel(ch));
            const int64_t raw = (fmt == 1) ? IOReportSimpleGetIntegerValue(ch, 0) : -1;
            bool w_ok = false;
            const double w = delta_watts_guarded(raw, unit, dt_s, fmt, w_ok);
            if (!w_ok) return 0;

            switch (cid) {
                case 0x1018b3010eULL: dst->cpu_w = w; ++matched_channels; break;
                case 0x19edeca11aULL: dst->gpu_w = w; ++matched_channels; break;
                case 0x18188bd883ULL: dst->ane_w = w; ++matched_channels; break;
                case 0x1aa33196f9ULL: dst->dram_w = w; ++matched_channels; break;
                case 0x1b0b3c717eULL: dst->dcs_w = w; ++matched_channels; break;
                case 0x099ee79a95ULL: dst->package_w = w; ++matched_channels; break;
                default: break;
            }
            return 0;
        });
        safe_cf_release(delta);

        if (matched_channels == 0u) {
            out.ok = false;
            out.is_live = false;
            out.error = "no_clpc_channels_matched";
            return out;
        }
        out.dt_s = dt_s;
        out.is_live = true;
        out.ok = true;
        return out;
    }
}

} // namespace v41
