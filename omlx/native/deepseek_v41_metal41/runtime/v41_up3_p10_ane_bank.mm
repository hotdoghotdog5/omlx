// SPDX-License-Identifier: MIT
// Campaign UP-3 Pillar UP3-P10b implementation: safe MIL SiLU, sx factoring,
// W0-UP3-H4 gate, ARC-safe IOSurface wrapping, and libIOReport CLPC telemetry.

#import "v41_up3_p10_ane_bank.h"

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <objc/message.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <sstream>

extern "C" {
typedef struct __IOReportSubscriptionRef* IOReportSubscriptionRef;
IOReportSubscriptionRef IOReportCreateSubscription(
    void* a, CFMutableDictionaryRef desiredChannels,
    CFMutableDictionaryRef* subbedChannels, uint64_t channel_id, CFTypeRef b);
CFDictionaryRef IOReportCreateSamples(
    IOReportSubscriptionRef sub, CFMutableDictionaryRef subbedChannels, CFTypeRef a);
CFDictionaryRef IOReportCreateSamplesDelta(
    CFDictionaryRef prev, CFDictionaryRef curr, CFTypeRef a);
int IOReportIterate(CFDictionaryRef samples, int (^block)(CFDictionaryRef ch));
CFStringRef IOReportChannelGetChannelName(CFDictionaryRef ch);
int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef ch, int32_t idx);
}

namespace v41::up3_p10 {
namespace {

static_assert(kAnePrimaryDieSramBytes == 23592960ULL, "I=768/die FP16 SRAM must be 22.50 MiB");
static_assert(kAnePrimaryDieSramBytes < kAneSramHardCapBytes, "Must fit under 32 MiB ANE SRAM");
static_assert(kAnePrimaryBankTotalBytes == 943718400ULL, "20L I=1536 FP16 bank must be 0.87890625 GiB");
static_assert(kAneL14EngramWkvBytes == 314572800ULL, "L14.engram.wkv FP16 must be 0.29296875 GiB");

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::string cf_to_std(CFStringRef s) {
    if (!s) return "";
    char buf[512]{};
    return CFStringGetCString(s, buf, sizeof(buf), kCFStringEncodingUTF8) ? std::string(buf) : "";
}

CFMutableDictionaryRef make_clpc_channel(uint64_t driver_id, uint64_t full_id, const char* name) {
    const int64_t channel_type = int64_t(1) | (int64_t(2) << 16) | (int64_t(1) << 32);
    const int64_t unit_nj = (int64_t(3) << 56) | (int64_t(118) << 32);
    const int64_t id_s = static_cast<int64_t>(full_id);
    const int64_t drv_s = static_cast<int64_t>(driver_id);

    CFNumberRef cf_id = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &id_s);
    CFNumberRef cf_type = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &channel_type);
    CFStringRef cf_name = CFStringCreateWithCString(kCFAllocatorDefault, name, kCFStringEncodingUTF8);
    const void* lvals[3] = {cf_id, cf_type, cf_name};
    CFArrayRef legend = CFArrayCreate(kCFAllocatorDefault, lvals, 3, &kCFTypeArrayCallBacks);
    CFRelease(cf_id);
    CFRelease(cf_type);
    CFRelease(cf_name);

    CFNumberRef cf_unit = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &unit_nj);
    const void* ikeys[1] = {CFSTR("IOReportChannelUnit")};
    const void* ivals[1] = {cf_unit};
    CFDictionaryRef info = CFDictionaryCreate(
        kCFAllocatorDefault, ikeys, ivals, 1,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFRelease(cf_unit);

    CFNumberRef cf_drv = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &drv_s);
    const void* ckeys[6] = {
        CFSTR("DriverID"), CFSTR("DriverName"),
        CFSTR("IOReportGroupName"), CFSTR("IOReportSubGroupName"),
        CFSTR("IOReportChannelInfo"), CFSTR("LegendChannel"),
    };
    const void* cvals[6] = {
        cf_drv, CFSTR("AppleCLPC"),
        CFSTR("CLPC"), CFSTR("Energy Counters"),
        info, legend,
    };
    CFMutableDictionaryRef ch = CFDictionaryCreateMutable(
        kCFAllocatorDefault, 6,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    for (int i = 0; i < 6; ++i) {
        CFDictionarySetValue(ch, ckeys[i], cvals[i]);
    }
    CFRelease(cf_drv);
    CFRelease(info);
    CFRelease(legend);
    return ch;
}

} // namespace

AneSxFactorPlan plan_ane_sx_factoring(float abs_sx) noexcept {
    AneSxFactorPlan plan{};
    if (!std::isfinite(abs_sx) || abs_sx < 0.0f) {
        plan.route_to_gpu = true;
        return plan;
    }
    if (abs_sx == 0.0f) {
        plan.sx_mil = 0.0f;
        plan.sx_gpu_post = 1.0f;
        return plan;
    }
    if (abs_sx >= kAneSxGpuFallbackMin) {
        plan.route_to_gpu = true;
        plan.sx_mil = 1.0f;
        plan.sx_gpu_post = abs_sx;
        return plan;
    }
    if (abs_sx <= kAneSxMilMaxSafe) {
        plan.sx_mil = abs_sx;
        plan.sx_gpu_post = 1.0f;
        return plan;
    }
    // Factor into sx_mil <= 2^14 and sx_gpu_post = abs_sx / 2^14 applied in GPU FP32.
    plan.sx_mil = kAneSxMilMaxSafe;
    plan.sx_gpu_post = abs_sx / kAneSxMilMaxSafe;
    return plan;
}

std::string generate_safe_swiglu_down_mil(
    uint32_t hidden_dim,
    uint32_t inter_per_die,
    uint32_t seq_len,
    uint64_t w1_off,
    uint64_t w3_off,
    uint64_t w2_off,
    AneSiluMode silu_mode,
    AneKTileMode k_tile_mode) {
    const bool split_k = (k_tile_mode == AneKTileMode::kSplit2x2560) && (hidden_dim == 5120u);
    std::ostringstream os;
    os << "program(1.3)\n"
       << "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
       << "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-version\", \"9.0\"}})]\n"
       << "{\n"
       << "  func main<ios18>(tensor<fp16, [1, " << hidden_dim << ", 1, " << seq_len << "]> x,\n"
       << "                   tensor<fp16, [1, " << inter_per_die << ", 1, 1]> sw1,\n"
       << "                   tensor<fp16, [1, " << inter_per_die << ", 1, 1]> sw3,\n"
       << "                   tensor<fp16, [1, " << hidden_dim << ", 1, 1]> sw2,\n"
       << "                   tensor<fp16, [1, 1, 1, " << seq_len << "]> sx) {\n"
       << "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
       << "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
       << "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
       << "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
       << "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
       << "    fp16 lim_hi = const()[name=string(\"lim_hi\"), val=fp16(10.0)];\n"
       << "    fp16 lim_lo = const()[name=string(\"lim_lo\"), val=fp16(-10.0)];\n"
       << "    fp16 gate_lo = const()[name=string(\"gate_lo\"), val=fp16(-18.0)];\n"
       << "    fp16 h_scale = const()[name=string(\"h_scale\"), val=fp16(0.5)];\n"
       << "    fp16 h_inv_scale = const()[name=string(\"h_inv_scale\"), val=fp16(2.0)];\n"
       << "    // sx MUST be pre-factored to <= 2^14 by plan_ane_sx_factoring() (RT2-D4-07).\n";

    if (split_k) {
        const uint32_t kh = hidden_dim / 2u;
        const uint64_t w1_hi_off = w1_off + uint64_t(inter_per_die) * kh * sizeof(uint16_t);
        const uint64_t w3_hi_off = w3_off + uint64_t(inter_per_die) * kh * sizeof(uint16_t);
        os << "    tensor<int32, [4]> b0 = const()[name=string(\"b0\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
           << "    tensor<int32, [4]> e0 = const()[name=string(\"e0\"), val=tensor<int32, [4]>([1," << kh << ",1," << seq_len << "])];\n"
           << "    tensor<int32, [4]> b1 = const()[name=string(\"b1\"), val=tensor<int32, [4]>([0," << kh << ",0,0])];\n"
           << "    tensor<int32, [4]> e1 = const()[name=string(\"e1\"), val=tensor<int32, [4]>([1," << hidden_dim << ",1," << seq_len << "])];\n"
           << "    tensor<fp16, [1, " << kh << ", 1, " << seq_len << "]> x0 = slice_by_index(begin=b0, end=e0, x=x)[name=string(\"x0\")];\n"
           << "    tensor<fp16, [1, " << kh << ", 1, " << seq_len << "]> x1 = slice_by_index(begin=b1, end=e1, x=x)[name=string(\"x1\")];\n"
           << "    tensor<fp16, [" << inter_per_die << ", " << kh << ", 1, 1]> W1a = const()[name=string(\"W1a\"), val=tensor<fp16, [" << inter_per_die << ", " << kh << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" << w1_off << ")))];\n"
           << "    tensor<fp16, [" << inter_per_die << ", " << kh << ", 1, 1]> W1b = const()[name=string(\"W1b\"), val=tensor<fp16, [" << inter_per_die << ", " << kh << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" << w1_hi_off << ")))];\n"
           << "    tensor<fp16, [" << inter_per_die << ", " << kh << ", 1, 1]> W3a = const()[name=string(\"W3a\"), val=tensor<fp16, [" << inter_per_die << ", " << kh << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" << w3_off << ")))];\n"
           << "    tensor<fp16, [" << inter_per_die << ", " << kh << ", 1, 1]> W3b = const()[name=string(\"W3b\"), val=tensor<fp16, [" << inter_per_die << ", " << kh << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" << w3_hi_off << ")))];\n"
           << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> g0a = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W1a, x=x0)[name=string(\"c1a\")];\n"
           << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> g0b = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W1b, x=x1)[name=string(\"c1b\")];\n"
           << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> g0 = add(x=g0a, y=g0b)[name=string(\"c1_sum\")];\n"
           << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> u0a = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W3a, x=x0)[name=string(\"c3a\")];\n"
           << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> u0b = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W3b, x=x1)[name=string(\"c3b\")];\n"
           << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> u0 = add(x=u0a, y=u0b)[name=string(\"c3_sum\")];\n";
    } else {
        os << "    tensor<fp16, [" << inter_per_die << ", " << hidden_dim << ", 1, 1]> W1 = const()[name=string(\"W1\"), val=tensor<fp16, [" << inter_per_die << ", " << hidden_dim << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" << w1_off << ")))];\n"
           << "    tensor<fp16, [" << inter_per_die << ", " << hidden_dim << ", 1, 1]> W3 = const()[name=string(\"W3\"), val=tensor<fp16, [" << inter_per_die << ", " << hidden_dim << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" << w3_off << ")))];\n"
           << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> g0 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W1, x=x)[name=string(\"c1\")];\n"
           << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> u0 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W3, x=x)[name=string(\"c3\")];\n";
    }

    os << "    tensor<fp16, [" << hidden_dim << ", " << inter_per_die << ", 1, 1]> W2 = const()[name=string(\"W2\"), val=tensor<fp16, [" << hidden_dim << ", " << inter_per_die << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" << w2_off << ")))];\n"
       << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> g1 = mul(x=g0, y=sw1)[name=string(\"g_sw\")];\n"
       << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> g2 = mul(x=g1, y=sx)[name=string(\"g_sx\")];\n"
       << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> gc = clip(alpha=gate_lo, beta=lim_hi, x=g2)[name=string(\"g_safe_clamp\")];\n";

    if (silu_mode == AneSiluMode::kTanh5Op) {
        // Safe 5-op SiLU matching live k2_horizon/ane_prefill.py:72-76 (0 Q15.16 Inf/NaN!).
        os << "    fp16 one_c = const()[name=string(\"one_c\"), val=fp16(1.0)];\n"
           << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> half_gate = mul(x=gc, y=h_scale)[name=string(\"half_gate\")];\n"
           << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> gate_tanh = tanh(x=half_gate)[name=string(\"gate_tanh\")];\n"
           << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> gate_factor = add(x=gate_tanh, y=one_c)[name=string(\"gate_factor\")];\n"
           << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> sl = mul(x=half_gate, y=gate_factor)[name=string(\"sl\")];\n";
    } else {
        // Safe 3-op SiLU using ANE native 33-pt sigmoid LUT (0 Q15.16 Inf/NaN!).
        os << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> sg = sigmoid(x=gc)[name=string(\"sg\")];\n"
           << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> sl = mul(x=gc, y=sg)[name=string(\"sl\")];\n";
    }

    os << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> u1 = mul(x=u0, y=sw3)[name=string(\"u_sw\")];\n"
       << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> u2 = mul(x=u1, y=sx)[name=string(\"u_sx\")];\n"
       << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> uc = clip(alpha=lim_lo, beta=lim_hi, x=u2)[name=string(\"u_clamp\")];\n"
       << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> h_raw = mul(x=sl, y=uc)[name=string(\"h_raw\")];\n"
       << "    tensor<fp16, [1, " << inter_per_die << ", 1, " << seq_len << "]> h_in = mul(x=h_raw, y=h_scale)[name=string(\"h_in\")];\n"
       << "    tensor<fp16, [1, " << hidden_dim << ", 1, " << seq_len << "]> y0 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W2, x=h_in)[name=string(\"c2\")];\n"
       << "    tensor<fp16, [1, " << hidden_dim << ", 1, " << seq_len << "]> y1 = mul(x=y0, y=h_inv_scale)[name=string(\"y_unscale_h\")];\n"
       << "    tensor<fp16, [1, " << hidden_dim << ", 1, " << seq_len << "]> y = mul(x=y1, y=sw2)[name=string(\"y_sw2\")];\n"
       << "  } -> (y);\n"
       << "}\n";
    return os.str();
}

std::string generate_l14_engram_wkv_mil(
    uint32_t seq_len,
    uint64_t wkv_off,
    AneKTileMode k_tile_mode) {
    // Tier 3 L14.engram.wkv (RT2-D4-07): sw unscale MUST run on GPU in FP32/BF16
    // (136,004 > Q15.16 32,768 overflows in-MIL!).
    std::ostringstream os;
    os << "program(1.3)\n"
       << "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
       << "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-version\", \"9.0\"}})]\n"
       << "{\n"
       << "  func main<ios18>(tensor<fp16, [1, " << kEngramWkvIn << ", 1, " << seq_len << "]> x) {\n"
       << "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
       << "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
       << "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
       << "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
       << "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n";
    if (k_tile_mode == AneKTileMode::kSplit2x2560) {
        const uint32_t kh = kEngramWkvIn / 2u;
        const uint64_t off_hi = wkv_off + uint64_t(kEngramWkvOut) * kh * sizeof(uint16_t);
        os << "    tensor<int32, [4]> b0 = const()[name=string(\"b0\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
           << "    tensor<int32, [4]> e0 = const()[name=string(\"e0\"), val=tensor<int32, [4]>([1," << kh << ",1," << seq_len << "])];\n"
           << "    tensor<int32, [4]> b1 = const()[name=string(\"b1\"), val=tensor<int32, [4]>([0," << kh << ",0,0])];\n"
           << "    tensor<int32, [4]> e1 = const()[name=string(\"e1\"), val=tensor<int32, [4]>([1," << kEngramWkvIn << ",1," << seq_len << "])];\n"
           << "    tensor<fp16, [1, " << kh << ", 1, " << seq_len << "]> x0 = slice_by_index(begin=b0, end=e0, x=x)[name=string(\"x0\")];\n"
           << "    tensor<fp16, [1, " << kh << ", 1, " << seq_len << "]> x1 = slice_by_index(begin=b1, end=e1, x=x)[name=string(\"x1\")];\n"
           << "    tensor<fp16, [" << kEngramWkvOut << ", " << kh << ", 1, 1]> Wa = const()[name=string(\"Wa\"), val=tensor<fp16, [" << kEngramWkvOut << ", " << kh << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" << wkv_off << ")))];\n"
           << "    tensor<fp16, [" << kEngramWkvOut << ", " << kh << ", 1, 1]> Wb = const()[name=string(\"Wb\"), val=tensor<fp16, [" << kEngramWkvOut << ", " << kh << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" << off_hi << ")))];\n"
           << "    tensor<fp16, [1, " << kEngramWkvOut << ", 1, " << seq_len << "]> ya = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=Wa, x=x0)[name=string(\"ca\")];\n"
           << "    tensor<fp16, [1, " << kEngramWkvOut << ", 1, " << seq_len << "]> yb = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=Wb, x=x1)[name=string(\"cb\")];\n"
           << "    tensor<fp16, [1, " << kEngramWkvOut << ", 1, " << seq_len << "]> y = add(x=ya, y=yb)[name=string(\"y\")];\n";
    } else {
        os << "    tensor<fp16, [" << kEngramWkvOut << ", " << kEngramWkvIn << ", 1, 1]> W = const()[name=string(\"W\"), val=tensor<fp16, [" << kEngramWkvOut << ", " << kEngramWkvIn << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" << wkv_off << ")))];\n"
           << "    tensor<fp16, [1, " << kEngramWkvOut << ", 1, " << seq_len << "]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, x=x)[name=string(\"y\")];\n";
    }
    os << "  } -> (y);\n"
       << "}\n";
    return os.str();
}

ClpcEnergyMonitor::ClpcEnergyMonitor() = default;

ClpcEnergyMonitor::~ClpcEnergyMonitor() {
    if (prev_samples_) {
        CFRelease(static_cast<CFTypeRef>(prev_samples_));
        prev_samples_ = nullptr;
    }
    if (subbed_channels_) {
        CFRelease(static_cast<CFTypeRef>(subbed_channels_));
        subbed_channels_ = nullptr;
    }
    if (subscription_) {
        CFRelease(static_cast<CFTypeRef>(subscription_));
        subscription_ = nullptr;
    }
}

bool ClpcEnergyMonitor::init(std::string* err_out) {
    if (ready_) return true;
    io_iterator_t it = IO_OBJECT_NULL;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AppleCLPC"), &it) != KERN_SUCCESS ||
        it == IO_OBJECT_NULL) {
        if (err_out) *err_out = "IOServiceGetMatchingServices(AppleCLPC) failed";
        return false;
    }
    io_registry_entry_t entry = IOIteratorNext(it);
    IOObjectRelease(it);
    if (entry == IO_OBJECT_NULL) {
        if (err_out) *err_out = "AppleCLPC IOService entry not found";
        return false;
    }
    uint64_t entry_id = 0ULL;
    const kern_return_t kr = IORegistryEntryGetRegistryEntryID(entry, &entry_id);
    IOObjectRelease(entry);
    if (kr != KERN_SUCCESS || entry_id == 0ULL) {
        if (err_out) *err_out = "IORegistryEntryGetRegistryEntryID(AppleCLPC) failed";
        return false;
    }

    static_assert(((uint64_t(9u) << 32) | uint64_t(0x9ee79a95u)) == kClpcPackageEnergyChannelId,
                  "Package Energy channel ID must match verified AppleCLPC constant");
    struct KeySpec { uint32_t idx; uint32_t key; const char* name; };
    const KeySpec specs[] = {
        {16u, 0x18b3010eu, "CPU Energy"},
        {25u, 0xedeca11au, "GPU Energy"},
        {24u, 0x188bd883u, "ANE"},
        {26u, 0xa33196f9u, "DRAM"},
        {27u, 0x0b3c717eu, "DCS"},
        { 9u, 0x9ee79a95u, "Package Energy"},
    };
    CFMutableArrayRef arr = CFArrayCreateMutable(
        kCFAllocatorDefault, static_cast<CFIndex>(sizeof(specs) / sizeof(specs[0])),
        &kCFTypeArrayCallBacks);
    for (const auto& sp : specs) {
        const uint64_t full_id = (uint64_t(sp.idx) << 32) | uint64_t(sp.key);
        CFMutableDictionaryRef ch = make_clpc_channel(entry_id, full_id, sp.name);
        CFArrayAppendValue(arr, ch);
        CFRelease(ch);
    }

    CFMutableDictionaryRef desired = CFDictionaryCreateMutable(
        kCFAllocatorDefault, 1,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFDictionarySetValue(desired, CFSTR("IOReportChannels"), arr);
    CFRelease(arr);

    CFMutableDictionaryRef subbed = nullptr;
    IOReportSubscriptionRef sub = IOReportCreateSubscription(nullptr, desired, &subbed, 0, nullptr);
    CFRelease(desired);
    if (!sub || !subbed) {
        if (sub) CFRelease(sub);
        if (subbed) CFRelease(subbed);
        if (err_out) *err_out = "IOReportCreateSubscription(CLPC/Energy Counters) unavailable";
        return false;
    }
    CFDictionaryRef initial = IOReportCreateSamples(sub, subbed, nullptr);
    if (!initial) {
        CFRelease(sub);
        CFRelease(subbed);
        if (err_out) *err_out = "IOReportCreateSamples(initial) returned null";
        return false;
    }
    subscription_ = static_cast<void*>(sub);
    subbed_channels_ = static_cast<void*>(subbed);
    prev_samples_ = static_cast<void*>(const_cast<__CFDictionary*>(initial));
    ready_ = true;
    return true;
}

ClpcEnergySample ClpcEnergyMonitor::sample_delta() {
    ClpcEnergySample out{};
    if (!ready_ || !subscription_ || !subbed_channels_ || !prev_samples_) {
        return out;
    }
    const double t0 = now_ms();
    auto sub = static_cast<IOReportSubscriptionRef>(subscription_);
    auto subbed = static_cast<CFMutableDictionaryRef>(subbed_channels_);
    auto prev = static_cast<CFDictionaryRef>(prev_samples_);

    CFDictionaryRef curr = IOReportCreateSamples(sub, subbed, nullptr);
    if (!curr) return out;
    CFDictionaryRef delta = IOReportCreateSamplesDelta(prev, curr, nullptr);
    if (delta) {
        __block uint64_t pkg_nj = 0ULL;
        __block uint64_t count = 0ULL;
        std::vector<std::pair<std::string, int64_t>> chans;
        std::vector<std::pair<std::string, int64_t>>* chans_ptr = &chans;
        IOReportIterate(delta, ^int(CFDictionaryRef ch) {
            const std::string name = cf_to_std(IOReportChannelGetChannelName(ch));
            const int64_t val = IOReportSimpleGetIntegerValue(ch, 0);
            chans_ptr->emplace_back(name, val);
            if (name == "Package Energy" && val > 0) {
                pkg_nj = static_cast<uint64_t>(val);
            }
            ++count;
            return 0;
        });
        out.valid = (count > 0ULL);
        out.pkg_energy_nj = pkg_nj;
        out.dynamic_channel_count = count;
        out.channels = std::move(chans);
        CFRelease(delta);
    }
    CFRelease(prev);
    prev_samples_ = static_cast<void*>(const_cast<__CFDictionary*>(curr));
    out.sample_cost_ms = now_ms() - t0;
    return out;
}

void AneStaticBankController::set_w0_h4_gate_result(const AneW0H4GateState& state) noexcept {
    gate_ = state;
}

bool AneStaticBankController::can_dispatch_shared_expert(
    uint32_t layer_idx, bool has_img, float abs_sx) const noexcept {
    if (has_img || layer_idx >= kAnePrimaryLayers) {
        return false;
    }
    if (!gate_.ane_threshold_cleared || !gate_.dual_die_non_aliasing_ok || !gate_.r1_r5_zero_nan_ok) {
        return false;
    }
    return !plan_ane_sx_factoring(abs_sx).route_to_gpu;
}

bool AneStaticBankController::can_dispatch_l14_engram(
    bool has_img, bool ram_ecf4_mode, uint32_t* window_layers_out) const noexcept {
    if (window_layers_out) {
        *window_layers_out = ram_ecf4_mode ? kAneL14WindowLayersRamEcf4 : kAneL14WindowLayersDiskStream;
    }
    if (has_img) {
        return false; // RT2-D4-12: gated OFF when has_img==true!
    }
    return gate_.ane_threshold_cleared && gate_.l14_engram_cleared &&
           gate_.dual_die_non_aliasing_ok && gate_.r1_r5_zero_nan_ok;
}

bool AneStaticBankController::validate_primary_bank_budget(std::string* err_out) {
    if (kAnePrimaryDieSramBytes >= kAneSramHardCapBytes) {
        if (err_out) *err_out = "ANE primary bank exceeds 32 MiB/die SRAM cap";
        return false;
    }
    if (kAnePrimaryCompiles > 119u) {
        if (err_out) *err_out = "ANE compile count exceeds Orion ~119 limit";
        return false;
    }
    return true;
}

#ifdef __OBJC__
id<MTLBuffer> AneStaticBankController::wrap_iosurface_arc_safe(id<MTLDevice> dev, IOSurfaceRef surf) {
    if (!dev || !surf) return nil;
    SEL sel = @selector(newBufferWithIOSurface:);
    if (![dev respondsToSelector:sel]) return nil;
    using NewBufFn = CFTypeRef (*)(id, SEL, IOSurfaceRef);
    CFTypeRef raw = reinterpret_cast<NewBufFn>(objc_msgSend)(dev, sel, surf);
    if (!raw) return nil;
    return (__bridge_transfer id<MTLBuffer>)raw;
}
#endif

} // namespace v41::up3_p10
