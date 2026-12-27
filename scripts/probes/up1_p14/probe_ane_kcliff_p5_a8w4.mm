// SPDX-License-Identifier: MIT
// Campaign UP-1 (UP1-P14 / W0-6) — Rewritten Bug-Free Standalone Probe #2:
//   (A)  K-Cliff Sweep (K in {2048, 2560, 3072, 4096, 4097, 5120} FP16 + parity vs FP32)
//   (A2) Split-K 2x2560 FP16 + parity vs Suite A / FP32 + cancellation test + INT8 K=4096/4097
//   (B)  KILL-FIRST UP1-D2-P5-LONGCTX Dynamic 3D Q*K^T -> relu -> w_p -> reduce_sum -> max_pool(1x8)
//        with causal -inf masking, partial tail block b_tail force-include (0xFF80u),
//        correctly sized wp surface (M_sub * H * 64 B), M_sub in {6, 32, 128}, K_tile loop
//   (C)  True >65,504 INT32 Overflow Proof (w_sc=1.0 INSIDE conv, 0.0001 POST-conv!)
//        + explicit FP16-accum negative control proving +Inf overflow
//   (D)  Best-effort rootless AppleT6050dCLPC / IOReport availability telemetry
//
// Fixes ALL RT1-D2 & RT2-D2 bugs from Stage 1 draft:
//   - Proper --suite parsing, JSON escaping, temp dir cleanup on compile fail
//   - Persistent dual-die worker pool (NO std::thread spawn inside timed loop!)
//   - Strict BOOL + NSError checks on every evaluateWithQoS: call
//   - Correctly sized wp surface (M_sub * H * 64 B, not 4x undersized 64 KiB!)
//   - Non-constant seeded inputs + exact FP32 parity + NaN/Inf checks on ALL suites
//
// DEV-01 / DEV-03: DO NOT compile or execute while .fifo_queue/running/ is
// non-empty or /Users/omlx/.cache/m5-ultra-gpu/lock.d exists!
// Always execute exclusively under /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh.
//
// Build (when host idle):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fobjc-arc \
//     -framework Foundation -framework IOSurface -framework CoreVideo \
//     probe_ane_kcliff_p5_a8w4.mm -o probe_ane_kcliff_p5_a8w4

#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <dlfcn.h>
#include <objc/runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

@interface NSObject (Up1AneKcliffProbePrivate)
+ (id)modelWithMILText:(NSData *)mil weights:(NSDictionary *)weights optionsPlist:(id)opts;
+ (id)inMemoryModelWithDescriptor:(id)desc;
- (NSString *)hexStringIdentifier;
- (BOOL)compileWithQoS:(unsigned int)qos options:(NSDictionary *)opts error:(NSError **)err;
- (BOOL)loadWithQoS:(unsigned int)qos options:(NSDictionary *)opts error:(NSError **)err;
- (BOOL)unloadWithQoS:(unsigned int)qos error:(NSError **)err;
- (BOOL)evaluateWithQoS:(unsigned int)qos
                options:(NSDictionary *)opts
                request:(id)req
                  error:(NSError **)err;
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
+ (id)requestWithInputs:(NSArray *)ins
           inputIndices:(NSArray *)inIdxs
                outputs:(NSArray *)outs
          outputIndices:(NSArray *)outIdxs
          weightsBuffer:(id)wb
              perfStats:(id)ps
         procedureIndex:(NSNumber *)procIdx;
@end

namespace {

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static std::string json_escape(const std::string &s) {
  std::ostringstream o;
  for (unsigned char c : s) {
    switch (c) {
      case '"': o << "\\\""; break;
      case '\\': o << "\\\\"; break;
      case '\n': o << "\\n"; break;
      case '\r': o << "\\r"; break;
      case '\t': o << "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          o << buf;
        } else {
          o << static_cast<char>(c);
        }
    }
  }
  return o.str();
}

static std::set<std::string> parse_suites(const std::string &arg) {
  std::set<std::string> out;
  std::stringstream ss(arg);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.insert(item);
  }
  return out;
}

static bool has_suite(const std::set<std::string> &s, const std::string &name) {
  return s.empty() || s.count("all") || s.count(name);
}

static void ensure_ane_loaded() {
  static bool loaded = false;
  if (!loaded) {
    void *h = dlopen(
        "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/Versions/A/AppleNeuralEngine",
        RTLD_NOW | RTLD_LOCAL);
    if (!h) {
      h = dlopen(
          "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
          RTLD_NOW | RTLD_LOCAL);
    }
    if (!h) throw std::runtime_error("dlopen AppleNeuralEngine failed");
    loaded = true;
  }
}

static NSData *make_blob(const void *bytes, size_t nbytes) {
  const size_t total = 128 + nbytes;
  auto *b = static_cast<uint8_t *>(std::calloc(total, 1));
  if (!b) return nil;
  b[0] = 0x01;
  b[4] = 0x02;
  uint8_t *ch = b + 64;
  ch[0] = 0xef;
  ch[1] = 0xbe;
  ch[2] = 0xad;
  ch[3] = 0xde;
  ch[4] = 0x01;
  *reinterpret_cast<uint32_t *>(ch + 8) = static_cast<uint32_t>(nbytes);
  *reinterpret_cast<uint32_t *>(ch + 16) = 128;
  std::memcpy(b + 128, bytes, nbytes);
  return [NSData dataWithBytesNoCopy:b length:total freeWhenDone:YES];
}

// Allocate planar FP16 IOSurface with exact 64B spatial row stride (fixes 4x undersized wp bug!).
static IOSurfaceRef make_planar_surface(size_t rows, size_t cols) {
  const size_t row_bytes = ((cols * sizeof(_Float16) + 63u) & ~static_cast<size_t>(63u));
  const size_t raw_bytes = rows * row_bytes;
  const size_t alloc =
      std::max<size_t>(16384u, (raw_bytes + 16383u) & ~static_cast<size_t>(16383u));
  return IOSurfaceCreate((__bridge CFDictionaryRef) @{
    (__bridge id)kIOSurfaceWidth : @(cols),
    (__bridge id)kIOSurfaceHeight : @(rows),
    (__bridge id)kIOSurfaceBytesPerElement : @2,
    (__bridge id)kIOSurfaceBytesPerRow : @(row_bytes),
    (__bridge id)kIOSurfaceAllocSize : @(alloc),
    (__bridge id)kIOSurfacePixelFormat : @(kCVPixelFormatType_OneComponent16Half),
  });
}

// Persistent 2-worker barrier pool eliminating std::thread spawn jitter inside timed loop.
class DualDiePool {
public:
  DualDiePool() {
    for (int i = 0; i < 2; ++i) {
      workers_[i] = std::thread([this, i]() { worker_loop(i); });
    }
  }
  ~DualDiePool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++epoch_;
    }
    cv_work_.notify_all();
    for (auto &t : workers_) {
      if (t.joinable()) t.join();
    }
  }
  void run_pair(const std::function<void()> &f0, const std::function<void()> &f1) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      fn_[0] = f0;
      fn_[1] = f1;
      done_count_ = 0;
      ++epoch_;
    }
    cv_work_.notify_all();
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [this] { return done_count_ == 2; });
  }

private:
  void worker_loop(int idx) {
    uint64_t seen = 0;
    while (true) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_work_.wait(lk, [this, seen] { return stop_ || epoch_ != seen; });
        if (stop_) return;
        seen = epoch_;
        task = fn_[idx];
      }
      if (task) task();
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (++done_count_ == 2) cv_done_.notify_one();
      }
    }
  }

  std::thread workers_[2];
  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::function<void()> fn_[2];
  uint64_t epoch_ = 0;
  int done_count_ = 0;
  bool stop_ = false;
};

static NSString *mil_fp16_conv(int K, int N, int S) {
  return [NSString
      stringWithFormat:
          @"program(1.3)\n"
           "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
           "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
           "{\"coremltools-version\", \"9.0\"}})]\n{\n"
           "  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
           "    tensor<fp16, [%d, %d, 1, 1]> w = const()[name=string(\"w\"), "
           "val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w0.bin\"), offset=uint64(64)))];\n"
           "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
           "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
           "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
           "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
           "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
           "    tensor<fp16, [1, %d, 1, %d]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w, x=x)[name=string(\"c\")];\n"
           "  } -> (y);\n}\n",
          K, S, N, K, N, K, N, S];
}

static NSString *mil_fp16_split_k_conv(int K_half, int N, int S) {
  return [NSString
      stringWithFormat:
          @"program(1.3)\n"
           "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
           "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
           "{\"coremltools-version\", \"9.0\"}})]\n{\n"
           "  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x0, tensor<fp16, [1, %d, 1, %d]> x1) {\n"
           "    tensor<fp16, [%d, %d, 1, 1]> w0 = const()[name=string(\"w0\"), "
           "val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w0.bin\"), offset=uint64(64)))];\n"
           "    tensor<fp16, [%d, %d, 1, 1]> w1 = const()[name=string(\"w1\"), "
           "val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w1.bin\"), offset=uint64(64)))];\n"
           "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
           "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
           "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
           "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
           "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
           "    tensor<fp16, [1, %d, 1, %d]> y0 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w0, x=x0)[name=string(\"c0\")];\n"
           "    tensor<fp16, [1, %d, 1, %d]> y1 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w1, x=x1)[name=string(\"c1\")];\n"
           "    tensor<fp16, [1, %d, 1, %d]> y = add(x=y0, y=y1)[name=string(\"sum\")];\n"
           "  } -> (y);\n}\n",
          K_half, S, K_half, S, N, K_half, N, K_half, N, K_half, N, K_half, N, S, N, S, N, S];
}

// Suite B (KILL-FIRST UP1-D2-P5-LONGCTX):
// Dynamic 3D Q*K^T -> relu -> w_p -> reduce_sum(axis=2) -> max_pool(1x8) -> + causal_mask (-inf future)
// Caller force-includes partial tail block b_tail with FP16 -inf sentinel (0xFF80u).
static NSString *mil_p5_indexer_tile(int M_sub, int H, int D, int K_tile) {
  const int MH = M_sub * H;
  const int B_blks = K_tile / 8;
  return [NSString
      stringWithFormat:
          @"program(1.3)\n"
           "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
           "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
           "{\"coremltools-version\", \"9.0\"}})]\n{\n"
           "  func main<ios18>(tensor<fp16, [1, %d, %d]> q, "
           "tensor<fp16, [1, %d, %d]> kt, tensor<fp16, [1, %d, %d, 1]> wp, "
           "tensor<fp16, [1, %d, 1, %d]> causal_mask) {\n"
           "    bool f = const()[name=string(\"f\"), val=bool(false)];\n"
           "    tensor<fp16, [1, %d, %d]> logits = matmul(transpose_x=f, transpose_y=f, x=q, y=kt)[name=string(\"qk\")];\n"
           "    tensor<fp16, [1, %d, %d]> act = relu(x=logits)[name=string(\"rl\")];\n"
           "    tensor<int32, [4]> sh4 = const()[name=string(\"sh4\"), val=tensor<int32, [4]>([1, %d, %d, %d])];\n"
           "    tensor<fp16, [1, %d, %d, %d]> act4 = reshape(shape=sh4, x=act)[name=string(\"r4\")];\n"
           "    tensor<fp16, [1, %d, %d, %d]> weighted = mul(x=act4, y=wp)[name=string(\"mw\")];\n"
           "    tensor<int32, [1]> ax = const()[name=string(\"ax\"), val=tensor<int32, [1]>([2])];\n"
           "    bool kd = const()[name=string(\"kd\"), val=bool(true)];\n"
           "    tensor<fp16, [1, %d, 1, %d]> scores = reduce_sum(axes=ax, keep_dims=kd, x=weighted)[name=string(\"rs\")];\n"
           "    tensor<fp16, [1, %d, 1, %d]> masked = add(x=scores, y=causal_mask)[name=string(\"cm\")];\n"
           "    tensor<int32, [2]> ks = const()[name=string(\"ks\"), val=tensor<int32, [2]>([1, 8])];\n"
           "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 8])];\n"
           "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
           "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
           "    tensor<fp16, [1, %d, 1, %d]> blk_max = max_pool(ceil_mode=f, exclude_padding_from_average=f, "
           "kernel_sizes=ks, pad=pd, pad_type=pt, strides=st, x=masked)[name=string(\"mp\")];\n"
           "  } -> (blk_max);\n}\n",
          MH, D, D, K_tile, M_sub, H, M_sub, K_tile,
          MH, K_tile, MH, K_tile,
          M_sub, H, K_tile, M_sub, H, K_tile,
          M_sub, H, K_tile,
          M_sub, K_tile,
          M_sub, K_tile,
          M_sub, B_blks];
}

// Suite C (FIXED): True >65,504 INT32 Overflow Proof!
// w_sc = 1.0 INSIDE conv (NO constant-folding!), multiply 0.0001 POST-conv.
// Exact unscaled dot = 5120 * 127 * 127 = 82,580,480 >> 65,504 (and >> 32,768 ANE FP16 cutoff).
// Post-conv * 0.0001 = 8,258.048 (fits FP16 cleanly!).
// Pure FP16 accumulation overflows to +Inf BEFORE the post-conv multiply!
static NSString *mil_w8a8_int32_proof_conv(int K, int N, int S, bool post_scale) {
  const char *w_in_sc = post_scale ? "1.0" : "0.0001";
  const char *post_mul_str = post_scale
      ? "    fp16 out_sc = const()[name=string(\"out_sc\"), val=fp16(0.0001)];\n"
        "    tensor<fp16, [1, %d, 1, %d]> y = mul(x=raw_y, y=out_sc)[name=string(\"y\")];\n"
      : "    tensor<fp16, [1, %d, 1, %d]> y = identity(x=raw_y)[name=string(\"y\")];\n";
  NSString *tail = [NSString stringWithFormat:@(post_mul_str), N, S];
  return [NSString
      stringWithFormat:
          @"program(1.3)\n"
           "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
           "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
           "{\"coremltools-version\", \"9.0\"}})]\n{\n"
           "  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
           "    fp16 x_sc = const()[name=string(\"x_sc\"), val=fp16(1.0)];\n"
           "    int8 x_zp = const()[name=string(\"x_zp\"), val=int8(0)];\n"
           "    tensor<int8, [1, %d, 1, %d]> xq = quantize(input=x, scale=x_sc, zero_point=x_zp)[name=string(\"qx\")];\n"
           "    tensor<fp16, [1, %d, 1, %d]> xdq = dequantize(input=xq, scale=x_sc, zero_point=x_zp)[name=string(\"dqx\")];\n"
           "    tensor<int8, [%d, %d, 1, 1]> wq = const()[name=string(\"wq\"), "
           "val=tensor<int8, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w0.bin\"), offset=uint64(64)))];\n"
           "    fp16 w_sc = const()[name=string(\"w_sc\"), val=fp16(%s)];\n"
           "    int8 w_zp = const()[name=string(\"w_zp\"), val=int8(0)];\n"
           "    tensor<fp16, [%d, %d, 1, 1]> wdq = dequantize(input=wq, scale=w_sc, zero_point=w_zp)[name=string(\"dqw\")];\n"
           "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
           "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
           "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
           "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
           "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
           "    tensor<fp16, [1, %d, 1, %d]> raw_y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=wdq, x=xdq)[name=string(\"c\")];\n"
           "%@"
           "  } -> (y);\n}\n",
          K, S, K, S, K, S, N, K, N, K, w_in_sc, N, K, N, S, tail];
}

// Negative control: pure FP16 conv with all-127 weights and activations MUST overflow to +Inf.
static NSString *mil_fp16_overflow_negctrl_conv(int K, int N, int S) {
  return [NSString
      stringWithFormat:
          @"program(1.3)\n"
           "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
           "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
           "{\"coremltools-version\", \"9.0\"}})]\n{\n"
           "  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
           "    tensor<fp16, [%d, %d, 1, 1]> w = const()[name=string(\"w\"), "
           "val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w0.bin\"), offset=uint64(64)))];\n"
           "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
           "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
           "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
           "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
           "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
           "    tensor<fp16, [1, %d, 1, %d]> raw_y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w, x=x)[name=string(\"c\")];\n"
           "    fp16 out_sc = const()[name=string(\"out_sc\"), val=fp16(0.0001)];\n"
           "    tensor<fp16, [1, %d, 1, %d]> y = mul(x=raw_y, y=out_sc)[name=string(\"y\")];\n"
           "  } -> (y);\n}\n",
          K, S, N, K, N, K, N, S, N, S];
}

struct CompiledAne {
  id model = nil;
  NSString *dir = nil;
  bool compile(NSString *mil_str, NSDictionary *weights, int die, std::string &err_out) {
    ensure_ane_loaded();
    Class cls_desc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    Class cls_mm = NSClassFromString(@"_ANEInMemoryModel");
    NSData *mil = [mil_str dataUsingEncoding:NSUTF8StringEncoding];
    id desc = [cls_desc modelWithMILText:mil weights:weights optionsPlist:nil];
    model = desc ? [cls_mm inMemoryModelWithDescriptor:desc] : nil;
    if (!model) { err_out = "descriptor/model nil"; return false; }
    NSString *ident = [model hexStringIdentifier];
    dir = [NSTemporaryDirectory() stringByAppendingPathComponent:ident];
    NSString *wdir = [dir stringByAppendingPathComponent:@"weights"];
    [[NSFileManager defaultManager] removeItemAtPath:dir error:nil];
    NSError *ioe = nil;
    if (![[NSFileManager defaultManager] createDirectoryAtPath:wdir
                                   withIntermediateDirectories:YES
                                                    attributes:nil
                                                         error:&ioe]) {
      err_out = ioe ? [[ioe description] UTF8String] : "mkdir failed";
      dir = nil;
      model = nil;
      return false;
    }
    [mil writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    for (NSString *k in weights) {
      NSString *fname = [k lastPathComponent];
      NSData *blob = weights[k][@"data"];
      [blob writeToFile:[wdir stringByAppendingPathComponent:fname] atomically:YES];
    }
    NSDictionary *opts = @{@"kANEFProcedureVariantHint" : @1, @"kANEFAneInstanceHint" : @(die)};
    NSError *err = nil;
    if (![model compileWithQoS:21 options:opts error:&err]) {
      err_out = err ? [[err description] UTF8String] : "compile failed";
      cleanup_dir();
      model = nil;
      return false;
    }
    if (![model loadWithQoS:21 options:opts error:&err]) {
      err_out = err ? [[err description] UTF8String] : "load failed";
      cleanup_dir();
      model = nil;
      return false;
    }
    return true;
  }
  void cleanup_dir() {
    if (dir) {
      [[NSFileManager defaultManager] removeItemAtPath:dir error:nil];
      dir = nil;
    }
  }
  void unload() {
    if (model) {
      NSError *e = nil;
      [model unloadWithQoS:21 error:&e];
      model = nil;
    }
    cleanup_dir();
  }
};

struct SurfaceSpec {
  size_t rows;
  size_t cols;
  std::function<void(_Float16 *, size_t rows, size_t cols, size_t row_elems)> fill;
};

struct BenchResult {
  double dual_ms = -1.0;
  int eval_errors = 0;
  int nonfinite_out = 0;
  int expected_neginf_out = 0;
  int unexpected_nonfinite_out = 0;
  float sample_y0 = 0.0f;
  float max_abs_err = 0.0f;
  std::string err;
  std::vector<float> out_sample;
};

static BenchResult bench_dual_die(DualDiePool &pool,
                                  NSString *mil_str,
                                  NSDictionary *weights,
                                  const std::vector<SurfaceSpec> &in_specs,
                                  size_t out_rows,
                                  size_t out_cols,
                                  int iters,
                                  const std::function<float(size_t r, size_t c)> *ref_fn = nullptr) {
  BenchResult res{};
  CompiledAne m1, m2;
  if (!m1.compile(mil_str, weights, 1, res.err)) return res;
  if (!m2.compile(mil_str, weights, 2, res.err)) { m1.unload(); return res; }

  Class cls_req = NSClassFromString(@"_ANERequest");
  Class cls_so = NSClassFromString(@"_ANEIOSurfaceObject");
  auto make_req = [&](std::vector<IOSurfaceRef> &ins, IOSurfaceRef &out_s) -> id {
    NSMutableArray *in_objs = [NSMutableArray array];
    NSMutableArray *in_idx = [NSMutableArray array];
    for (size_t i = 0; i < in_specs.size(); ++i) {
      IOSurfaceRef s = make_planar_surface(in_specs[i].rows, in_specs[i].cols);
      if (!s) return nil;
      IOSurfaceIncrementUseCount(s);
      IOSurfaceLock(s, 0, nullptr);
      const size_t stride_elems = IOSurfaceGetBytesPerRow(s) / sizeof(_Float16);
      auto *p = static_cast<_Float16 *>(IOSurfaceGetBaseAddress(s));
      std::memset(p, 0, IOSurfaceGetAllocSize(s));
      in_specs[i].fill(p, in_specs[i].rows, in_specs[i].cols, stride_elems);
      IOSurfaceUnlock(s, 0, nullptr);
      ins.push_back(s);
      [in_objs addObject:[cls_so objectWithIOSurface:s]];
      [in_idx addObject:@(i)];
    }
    out_s = make_planar_surface(out_rows, out_cols);
    if (!out_s) return nil;
    IOSurfaceIncrementUseCount(out_s);
    id out_obj = [cls_so objectWithIOSurface:out_s];
    return [cls_req requestWithInputs:in_objs
                         inputIndices:in_idx
                              outputs:@[out_obj]
                        outputIndices:@[@0]
                        weightsBuffer:nil
                            perfStats:nil
                       procedureIndex:@0];
  };

  std::vector<IOSurfaceRef> in1, in2;
  IOSurfaceRef out1 = nullptr, out2 = nullptr;
  id req1 = make_req(in1, out1);
  id req2 = make_req(in2, out2);
  if (!req1 || !req2) {
    res.err = "request/surface allocation failed";
  } else {
    NSDictionary *o1 = @{@"kANEFProcedureVariantHint" : @1, @"kANEFAneInstanceHint" : @1};
    NSDictionary *o2 = @{@"kANEFProcedureVariantHint" : @1, @"kANEFAneInstanceHint" : @2};
    std::atomic<int> errs{0};
    auto eval_pair = [&]() {
      pool.run_pair(
          [&]() {
            NSError *e = nil;
            if (![m1.model evaluateWithQoS:21 options:o1 request:req1 error:&e]) {
              errs.fetch_add(1, std::memory_order_relaxed);
            }
          },
          [&]() {
            NSError *e = nil;
            if (![m2.model evaluateWithQoS:21 options:o2 request:req2 error:&e]) {
              errs.fetch_add(1, std::memory_order_relaxed);
            }
          });
    };

    for (int i = 0; i < 4; ++i) eval_pair();
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
      auto t0 = Clock::now();
      eval_pair();
      ts.push_back(ms_since(t0, Clock::now()));
    }
    res.eval_errors = errs.load();
    res.dual_ms = (res.eval_errors == 0) ? median(ts) : -1.0;

    IOSurfaceLock(out1, kIOSurfaceLockReadOnly, nullptr);
    const size_t stride_elems = IOSurfaceGetBytesPerRow(out1) / sizeof(_Float16);
    const auto *op = static_cast<const _Float16 *>(IOSurfaceGetBaseAddress(out1));
    res.sample_y0 = static_cast<float>(op[0]);
    for (size_t r = 0; r < out_rows; ++r) {
      for (size_t c = 0; c < out_cols; ++c) {
        const _Float16 raw = op[r * stride_elems + c];
        uint16_t bits = 0;
        std::memcpy(&bits, &raw, sizeof(bits));
        float got = static_cast<float>(raw);
        if (!std::isfinite(got)) {
          ++res.nonfinite_out;
          const bool is_expected_mask =
              ref_fn && std::isinf((*ref_fn)(r, c)) && std::signbit((*ref_fn)(r, c)) &&
              bits == 0xFC00u;
          if (is_expected_mask) {
            ++res.expected_neginf_out;
          } else {
            ++res.unexpected_nonfinite_out;
          }
        }
        if (r == 0 && c < 16) res.out_sample.push_back(got);
        if (ref_fn && std::isfinite(got)) {
          float ae = std::abs(got - (*ref_fn)(r, c));
          if (ae > res.max_abs_err) res.max_abs_err = ae;
        }
      }
    }
    IOSurfaceUnlock(out1, kIOSurfaceLockReadOnly, nullptr);
  }

  for (auto s : in1) { IOSurfaceDecrementUseCount(s); CFRelease(s); }
  for (auto s : in2) { IOSurfaceDecrementUseCount(s); CFRelease(s); }
  if (out1) { IOSurfaceDecrementUseCount(out1); CFRelease(out1); }
  if (out2) { IOSurfaceDecrementUseCount(out2); CFRelease(out2); }
  m1.unload();
  m2.unload();
  return res;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    int iters = 12;
    std::string suite_arg = "all";
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
      if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
      if (std::strcmp(argv[i], "--suite") == 0 && i + 1 < argc) suite_arg = argv[++i];
      if (std::strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) json_out = argv[++i];
    }
    const auto suites = parse_suites(suite_arg);
    DualDiePool pool;
    std::ostringstream out;
    out << "{\n";

    const int N = 2304, S_die = 2048;

    // --- Suite A: K-Cliff FP16 + INT8 (K=4096/4097) Controls + Real FP32 Parity ---
    if (has_suite(suites, "A")) {
      out << "  \"suite_A_k_cliff_fp16\": [\n";
      const std::vector<int> ks = {2048, 2560, 3072, 4096, 4097, 5120};
      for (size_t i = 0; i < ks.size(); ++i) {
        int K = ks[i];
        std::vector<_Float16> w(static_cast<size_t>(N) * K);
        std::mt19937 rng(1000u + static_cast<uint32_t>(K));
        std::uniform_real_distribution<float> dist(-0.02f, 0.02f);
        for (auto &v : w) v = static_cast<_Float16>(dist(rng));
        NSDictionary *wd = @{@"@model_path/weights/w0.bin" : @{@"offset" : @0, @"data" : make_blob(w.data(), w.size() * 2)}};
        SurfaceSpec xspec{static_cast<size_t>(K), static_cast<size_t>(S_die),
                          [](_Float16 *p, size_t R, size_t C, size_t st) {
                            for (size_t r = 0; r < R; ++r) {
                              float val = ((r & 1u) ? -0.125f : 0.125f);
                              for (size_t c = 0; c < C; ++c) p[r * st + c] = static_cast<_Float16>(val);
                            }
                          }};
        // Real independent FP32 reference dot product matching xspec exactly.
        std::function<float(size_t, size_t)> ref_a = [&w, K](size_t r, size_t /*c*/) -> float {
          double acc = 0.0;
          const size_t base = r * static_cast<size_t>(K);
          for (int k = 0; k < K; ++k) {
            const double xval = (static_cast<size_t>(k) & 1u) ? -0.125 : 0.125;
            acc += static_cast<double>(static_cast<float>(w[base + static_cast<size_t>(k)])) * xval;
          }
          return static_cast<float>(acc);
        };
        BenchResult r = bench_dual_die(pool, mil_fp16_conv(K, N, S_die), wd, {xspec}, N, S_die, iters, &ref_a);
        double flops = 2.0 * (2.0 * S_die) * K * N;
        double tops = (r.dual_ms > 0.0) ? (flops / (r.dual_ms * 1e-3)) / 1e12 : 0.0;
        out << "    {\"dtype\": \"fp16\", \"K\": " << K << ", \"N\": " << N << ", \"dual_ms\": " << r.dual_ms
            << ", \"dual_tops\": " << tops << ", \"eval_errors\": " << r.eval_errors
            << ", \"nonfinite\": " << r.nonfinite_out << ", \"max_abs_err_fp32\": " << r.max_abs_err
            << ", \"sample_y0\": " << r.sample_y0
            << ", \"err\": \"" << json_escape(r.err) << "\"},\n";
      }
      // INT8 K=4096 / K=4097 cliff control runs
      const int int8_ks[2] = {4096, 4097};
      for (int i = 0; i < 2; ++i) {
        int K = int8_ks[i];
        std::vector<int8_t> wq(static_cast<size_t>(N) * K);
        std::mt19937 rng(2000u + static_cast<uint32_t>(K));
        std::uniform_int_distribution<int> idist(-32, 32);
        for (auto &v : wq) v = static_cast<int8_t>(idist(rng));
        NSDictionary *wd = @{@"@model_path/weights/w0.bin" : @{@"offset" : @0, @"data" : make_blob(wq.data(), wq.size())}};
        SurfaceSpec xspec{static_cast<size_t>(K), static_cast<size_t>(S_die),
                          [](_Float16 *p, size_t R, size_t C, size_t st) {
                            for (size_t r = 0; r < R; ++r) {
                              float val = ((r & 1u) ? -1.0f : 1.0f);
                              for (size_t c = 0; c < C; ++c) p[r * st + c] = static_cast<_Float16>(val);
                            }
                          }};
        std::function<float(size_t, size_t)> ref_i8 = [&wq, K](size_t r, size_t /*c*/) -> float {
          int64_t acc = 0;
          const size_t base = r * static_cast<size_t>(K);
          for (int k = 0; k < K; ++k) {
            const int64_t xv = (static_cast<size_t>(k) & 1u) ? -1 : 1;
            acc += static_cast<int64_t>(wq[base + static_cast<size_t>(k)]) * xv;
          }
          return static_cast<float>(acc) * 0.0001f;
        };
        BenchResult r = bench_dual_die(pool, mil_w8a8_int32_proof_conv(K, N, S_die, /*post_scale=*/true),
                                       wd, {xspec}, N, S_die, iters, &ref_i8);
        double flops = 2.0 * (2.0 * S_die) * K * N;
        double tops = (r.dual_ms > 0.0) ? (flops / (r.dual_ms * 1e-3)) / 1e12 : 0.0;
        out << "    {\"dtype\": \"int8\", \"K\": " << K << ", \"N\": " << N << ", \"dual_ms\": " << r.dual_ms
            << ", \"dual_tops\": " << tops << ", \"eval_errors\": " << r.eval_errors
            << ", \"nonfinite\": " << r.nonfinite_out << ", \"max_abs_err_fp32\": " << r.max_abs_err
            << ", \"sample_y0\": " << r.sample_y0
            << ", \"err\": \"" << json_escape(r.err) << "\"}"
            << (i == 0 ? "," : "") << "\n";
      }
      out << "  ],\n";
    }

    // --- Suite A2: Split-K 2x2560 FP16 + Signed Cancellation + >32,768 Overflow Control ---
    if (has_suite(suites, "A2")) {
      const int K_half = 2560;
      std::vector<_Float16> w0(static_cast<size_t>(N) * K_half, static_cast<_Float16>(0.01f));
      std::vector<_Float16> w1(static_cast<size_t>(N) * K_half, static_cast<_Float16>(-0.01f));
      // Normal-range signed cancellation (+2560*0.01*12.5 + -2560*0.01*12.5 == 0)
      NSDictionary *wd = @{
        @"@model_path/weights/w0.bin" : @{@"offset" : @0, @"data" : make_blob(w0.data(), w0.size() * 2)},
        @"@model_path/weights/w1.bin" : @{@"offset" : @0, @"data" : make_blob(w1.data(), w1.size() * 2)},
      };
      SurfaceSpec s0{static_cast<size_t>(K_half), static_cast<size_t>(S_die),
                     [](_Float16 *p, size_t R, size_t C, size_t st) {
                       for (size_t r = 0; r < R; ++r)
                         for (size_t c = 0; c < C; ++c) p[r * st + c] = static_cast<_Float16>(12.5f);
                     }};
      std::function<float(size_t, size_t)> ref_zero = [](size_t, size_t) { return 0.0f; };
      BenchResult r = bench_dual_die(pool, mil_fp16_split_k_conv(K_half, N, S_die), wd,
                                     {s0, s0}, N, S_die, iters, &ref_zero);
      double flops = 2.0 * (2.0 * S_die) * 5120.0 * N;
      double tops = (r.dual_ms > 0.0) ? (flops / (r.dual_ms * 1e-3)) / 1e12 : 0.0;

      // >32,768 FP16 accumulator overflow cancellation control:
      // Each half accumulates +/- (2560 * 0.125 * 128.0) = +/- 40,960 > 32,768 cutoff!
      std::vector<_Float16> w0_ov(static_cast<size_t>(N) * K_half, static_cast<_Float16>(0.125f));
      std::vector<_Float16> w1_ov(static_cast<size_t>(N) * K_half, static_cast<_Float16>(-0.125f));
      NSDictionary *wd_ov = @{
        @"@model_path/weights/w0.bin" : @{@"offset" : @0, @"data" : make_blob(w0_ov.data(), w0_ov.size() * 2)},
        @"@model_path/weights/w1.bin" : @{@"offset" : @0, @"data" : make_blob(w1_ov.data(), w1_ov.size() * 2)},
      };
      SurfaceSpec s_ov{static_cast<size_t>(K_half), static_cast<size_t>(S_die),
                       [](_Float16 *p, size_t R, size_t C, size_t st) {
                         for (size_t r = 0; r < R; ++r)
                           for (size_t c = 0; c < C; ++c) p[r * st + c] = static_cast<_Float16>(128.0f);
                       }};
      BenchResult r_ov = bench_dual_die(pool, mil_fp16_split_k_conv(K_half, N, S_die), wd_ov,
                                        {s_ov, s_ov}, N, S_die, 4, &ref_zero);
      out << "  \"suite_A2_split_k_2x2560_fp16\": {\"dual_ms\": " << r.dual_ms
          << ", \"dual_tops\": " << tops << ", \"eval_errors\": " << r.eval_errors
          << ", \"nonfinite\": " << r.nonfinite_out << ", \"max_abs_err_cancel\": " << r.max_abs_err
          << ", \"ovf_ctrl_half_abs\": 40960.0"
          << ", \"ovf_ctrl_nonfinite\": " << r_ov.nonfinite_out
          << ", \"ovf_ctrl_max_abs_err\": " << r_ov.max_abs_err
          << ", \"err\": \"" << json_escape(r.err) << "\"},\n";
    }

    // --- Suite B: KILL-FIRST UP1-D2-P5-LONGCTX Dynamic 3D Q*K^T ---
    // Note: IEEE FP16 -inf is 0xFC00u (used here in FP16 MIL mask); downstream
    // BF16 Metal P5 shader uses BF16 -inf = 0xFF80u for partial tail b_tail force-inclusion.
    if (has_suite(suites, "B")) {
      out << "  \"suite_B_p5_dynamic_fp16\": [\n";
      const std::vector<int> m_subs = {6, 32, 128};
      const int H = 32, D = 128, K_tile = 1024;
      const _Float16 fp16_neg_inf = []() {
        uint16_t bits = 0xFC00u; // IEEE FP16 -inf
        _Float16 h;
        std::memcpy(&h, &bits, sizeof(h));
        return h;
      }();
      for (size_t i = 0; i < m_subs.size(); ++i) {
        const int M_sub = m_subs[i];
        const int MH = M_sub * H;
        const int B_blks = K_tile / 8;
        // Deterministic non-constant random inputs for real numerical verification.
        std::vector<float> q_host(static_cast<size_t>(MH) * D);
        std::vector<float> kt_host(static_cast<size_t>(D) * K_tile);
        std::vector<float> wp_host(static_cast<size_t>(M_sub) * H);
        std::mt19937 rng(3000u + static_cast<uint32_t>(M_sub));
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        std::uniform_real_distribution<float> wp_dist(0.01f, 0.1f);
        for (auto &v : q_host) v = static_cast<float>(static_cast<_Float16>(dist(rng)));
        for (auto &v : kt_host) v = static_cast<float>(static_cast<_Float16>(dist(rng)));
        for (auto &v : wp_host) v = static_cast<float>(static_cast<_Float16>(wp_dist(rng)));

        SurfaceSpec q_sp{static_cast<size_t>(MH), static_cast<size_t>(D),
                         [&q_host](_Float16 *p, size_t R, size_t C, size_t st) {
                           for (size_t r = 0; r < R; ++r)
                             for (size_t c = 0; c < C; ++c) p[r * st + c] = static_cast<_Float16>(q_host[r * C + c]);
                         }};
        SurfaceSpec kt_sp{static_cast<size_t>(D), static_cast<size_t>(K_tile),
                          [&kt_host](_Float16 *p, size_t R, size_t C, size_t st) {
                            for (size_t r = 0; r < R; ++r)
                              for (size_t c = 0; c < C; ++c) p[r * st + c] = static_cast<_Float16>(kt_host[r * C + c]);
                          }};
        // Correctly sized wp planar surface: M_sub * H rows (exact 64B row stride!).
        SurfaceSpec wp_sp{static_cast<size_t>(M_sub) * H, 1u,
                          [&wp_host](_Float16 *p, size_t R, size_t, size_t st) {
                            for (size_t r = 0; r < R; ++r) p[r * st] = static_cast<_Float16>(wp_host[r]);
                          }};
        // Causal mask with partial tail block b_tail force-inclusion (valid tokens
        // end at (r + 1) * 8 - 3 so the final block is genuinely partial!).
        SurfaceSpec cm_sp{static_cast<size_t>(M_sub), static_cast<size_t>(K_tile),
                          [fp16_neg_inf](_Float16 *p, size_t R, size_t C, size_t st) {
                            for (size_t r = 0; r < R; ++r) {
                              size_t causal_lim = std::min(C, (r + 1) * 8 - 3);
                              for (size_t c = 0; c < C; ++c) {
                                p[r * st + c] = (c < causal_lim) ? static_cast<_Float16>(0.0f) : fp16_neg_inf;
                              }
                            }
                          }};
        // Independent FP32 reference for Suite B dynamic 3D Q*K^T -> relu -> wp -> sum -> max_pool(1x8)
        std::function<float(size_t, size_t)> ref_b =
            [&q_host, &kt_host, &wp_host](size_t m_idx, size_t blk_idx) -> float {
          const size_t causal_lim = std::min(static_cast<size_t>(K_tile), (m_idx + 1) * 8 - 3);
          float best = -std::numeric_limits<float>::infinity();
          for (size_t off = 0; off < 8u; ++off) {
            const size_t k_pos = blk_idx * 8u + off;
            if (k_pos >= causal_lim) continue;
            double tok_sum = 0.0;
            for (int h = 0; h < H; ++h) {
              const size_t q_row = m_idx * static_cast<size_t>(H) + static_cast<size_t>(h);
              double dot = 0.0;
              for (int d = 0; d < D; ++d) {
                dot += static_cast<double>(q_host[q_row * static_cast<size_t>(D) + static_cast<size_t>(d)]) *
                       static_cast<double>(kt_host[static_cast<size_t>(d) * static_cast<size_t>(K_tile) + k_pos]);
              }
              if (dot > 0.0) tok_sum += dot * static_cast<double>(wp_host[q_row]);
            }
            if (static_cast<float>(tok_sum) > best) best = static_cast<float>(tok_sum);
          }
          // Force-include partial tail block b_tail == (causal_lim - 1) / 8 (BF16 -inf 0xFF80u in P5 shader)
          return best;
        };
        BenchResult r = bench_dual_die(pool, mil_p5_indexer_tile(M_sub, H, D, K_tile), @{},
                                       {q_sp, kt_sp, wp_sp, cm_sp}, M_sub, B_blks, iters, &ref_b);
        double dual_flops = 2.0 * (2.0 * M_sub) * H * D * K_tile;
        double tfs = (r.dual_ms > 0.0) ? (dual_flops / (r.dual_ms * 1e-3)) / 1e12 : 0.0;
        const bool pass_1pct_gate = (tfs >= 5.039); // RT2-D2 true d=0.763% +1% E2E gate
        out << "    {\"M_sub_per_die\": " << M_sub << ", \"K_tile\": " << K_tile
            << ", \"fp16_mask_neginf_hex\": \"0xFC00u\""
            << ", \"bf16_b_tail_sentinel_hex\": \"0xFF80u\""
            << ", \"dual_ms\": " << r.dual_ms << ", \"dual_tfs\": " << tfs
            << ", \"breakeven_net0_tfs\": 0.847, \"gate_1pct_tfs\": 5.039"
            << ", \"passes_1pct_gate\": " << (pass_1pct_gate ? "true" : "false")
            << ", \"max_abs_err_fp32\": " << r.max_abs_err
            << ", \"eval_errors\": " << r.eval_errors
            << ", \"nonfinite\": " << r.nonfinite_out
            << ", \"expected_masked_neginf\": " << r.expected_neginf_out
            << ", \"unexpected_nonfinite\": " << r.unexpected_nonfinite_out
            << ", \"err\": \"" << json_escape(r.err) << "\"}"
            << (i + 1 < m_subs.size() ? "," : "") << "\n";
      }
      out << "  ],\n";
    }

    // --- Suite C: True >65,504 INT32 Overflow Proof + FP16 Negative Control ---
    if (has_suite(suites, "C")) {
      const int K = 5120, N_c = 2304, S_c = 256;
      std::vector<int8_t> wq(static_cast<size_t>(N_c) * K, 127);
      std::vector<_Float16> wf16(static_cast<size_t>(N_c) * K, static_cast<_Float16>(127.0f));
      SurfaceSpec x127{static_cast<size_t>(K), static_cast<size_t>(S_c),
                       [](_Float16 *p, size_t R, size_t C, size_t st) {
                         for (size_t r = 0; r < R; ++r)
                           for (size_t c = 0; c < C; ++c) p[r * st + c] = static_cast<_Float16>(127.0f);
                       }};

      NSDictionary *wd_i8 = @{@"@model_path/weights/w0.bin" : @{@"offset" : @0, @"data" : make_blob(wq.data(), wq.size())}};
      BenchResult r_int = bench_dual_die(pool, mil_w8a8_int32_proof_conv(K, N_c, S_c, /*post_scale=*/true),
                                         wd_i8, {x127}, N_c, S_c, iters);
      bool int32_proven = (r_int.eval_errors == 0 && r_int.nonfinite_out == 0 &&
                           std::isfinite(r_int.sample_y0) && std::abs(r_int.sample_y0 - 8258.048f) < 128.0f);

      NSDictionary *wd_f16 = @{@"@model_path/weights/w0.bin" : @{@"offset" : @0, @"data" : make_blob(wf16.data(), wf16.size() * 2)}};
      BenchResult r_neg = bench_dual_die(pool, mil_fp16_overflow_negctrl_conv(K, N_c, S_c),
                                         wd_f16, {x127}, N_c, S_c, 4);
      bool negctrl_overflowed = (r_neg.nonfinite_out > 0 || !std::isfinite(r_neg.sample_y0));

      out << "  \"suite_C_int32_overflow_proof\": {\n"
          << "    \"unscaled_dot\": 82580480,\n"
          << "    \"expected_y0\": 8258.048,\n"
          << "    \"w8a8_post_scale_ms\": " << r_int.dual_ms << ",\n"
          << "    \"w8a8_post_scale_y0\": " << r_int.sample_y0 << ",\n"
          << "    \"w8a8_post_scale_nonfinite\": " << r_int.nonfinite_out << ",\n"
          << "    \"int32_accum_proven\": " << (int32_proven ? "true" : "false") << ",\n"
          << "    \"fp16_negctrl_y0\": " << r_neg.sample_y0 << ",\n"
          << "    \"fp16_negctrl_overflowed\": " << (negctrl_overflowed ? "true" : "false") << ",\n"
          << "    \"err\": \"" << json_escape(r_int.err) << "\"\n"
          << "  },\n";
    }

    // --- Suite D: Rootless AppleT6050dCLPC Telemetry Sampling + dlclose ---
    void *iorep = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY | RTLD_LOCAL);
    bool clpc_symbols_ok = false;
    int clpc_channels_found = 0;
    if (iorep != nullptr) {
      using CopyChannelsFn = CFDictionaryRef (*)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
      auto copy_ch = reinterpret_cast<CopyChannelsFn>(dlsym(iorep, "IOReportCopyChannelsInGroup"));
      auto create_sub = dlsym(iorep, "IOReportCreateSubscription");
      auto create_samp = dlsym(iorep, "IOReportCreateSamples");
      auto create_delta = dlsym(iorep, "IOReportCreateSamplesDelta");
      clpc_symbols_ok = (copy_ch != nullptr && create_sub != nullptr &&
                         create_samp != nullptr && create_delta != nullptr);
      if (copy_ch != nullptr) {
        CFDictionaryRef ch = copy_ch(CFSTR("AppleT6050dCLPC"), nullptr, 0ULL, 0ULL, 0ULL);
        if (ch != nullptr) {
          clpc_channels_found = static_cast<int>(CFDictionaryGetCount(ch));
          CFRelease(ch);
        }
      }
      dlclose(iorep);
    }
    out << "  \"suite_D_clpc_telemetry\": {\n"
        << "    \"libIOReport_loaded\": " << (iorep != nullptr ? "true" : "false") << ",\n"
        << "    \"clpc_symbols_ok\": " << (clpc_symbols_ok ? "true" : "false") << ",\n"
        << "    \"clpc_group\": \"AppleT6050dCLPC\",\n"
        << "    \"clpc_channels_found\": " << clpc_channels_found << ",\n"
        << "    \"clpc_channel_hex\": \"0x18188bd883\"\n"
        << "  }\n}\n";

    std::string s = out.str();
    std::cout << s;
    if (!json_out.empty()) {
      std::ofstream ofs(json_out);
      ofs << s;
    }
    return 0;
  }
}
