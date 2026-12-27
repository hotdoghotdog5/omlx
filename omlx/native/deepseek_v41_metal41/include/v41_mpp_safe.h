// SPDX-License-Identifier: MIT
// UP1-P11: Safe Metal Performance Primitives (MPP) Guard Header for Apple M5 Ultra (AGX3)
// Canonical Deployment Target Pin: -mmacosx-version-min=27.0
//
// IMPORTANT SDK LINE-CITATION SEPARATION (RT2-D1-22 / RT2-D4 CE-16):
//   Do NOT conflate MacOSX27.0.sdk / CLT 27.2 line numbers with Xcode 27.3 SDK line numbers!
//   - Deployment macro: ALWAYS check `__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__`
//     (NOT `MAC_OS_X_VERSION_MIN_REQUIRED`).
//   - macOS 27.2.1 `libTensorOps.rtlib` contains ZERO `*_v3` extern symbols; targeting
//     >= 270300 emits `*_v3` (`128-B __matmul2d_ext`) and fails at link/load time on 27.2.1!
//     Pin ALL 27.2.1 builds with `-mmacosx-version-min=27.0` + explicit `-isysroot`.
//
// Verified SDK Findings:
//   Bug 1 (matmul2d destination alignment / shape check):
//     - MacOSX27.0.sdk / CLT 27.2: MPPTensorOpsMatMul2dImpl.h:16719, :16585-16590 (buggy `==`)
//     - Xcode 27.3 SDK:            MPPTensorOpsMatMul2dImpl.h:20592-20596, :20454-20459 (fixed)
//   Bug 2 (cooperative_tensor_left_input_t missing `__remove_addrspace_t`):
//     - CLT 27.2:       Traits.h:112 (UNFIXED; also affects 4 sibling traits)
//     - Xcode 27.3 SDK: Traits.h:125 (UNFIXED)
//   Bug 3 (`device const T` non-const overload gap):
//     - CLT 27.2 & Xcode 27.3 SDK: MPPTensorOpsMatMul2dImpl.h:7336-7401 (UNFIXED in both!)
//   Reduction identity trap (`reduce_rows` AND `reduce_columns`):
//     - CLT 27.2:       MatMul2d.h:405-406, :622-631
//     - Xcode 27.3 SDK: MatMul2d.h:541-542, :760-761
//     - `max_identity` is `lowest()` (`-BFLT_MAX` / `-FLT_MAX`), NOT `-INFINITY`!
//   `linear` layout restriction:
//     - Xcode 27.3 SDK: MPPTensorOpsMatMul2dImpl.h:7469-7487 (lines :7473-7474 check)
//     - Strictly `>= 270300 && execution_simdgroup (SG == 1) && (M % 32 == 0)`!
//     - Forbidden for multi-SG execution and forbidden for M == 16 (e.g. 16H/TG).
//   `int8 x int8 -> int32` scaled-destination truncation bug (pre-27.3):
//     - Xcode 27.3 SDK: MPPTensorOpsMatMul2dImpl.h:9442-9450
//       (NOTE: lines :9408-9415 are `rightScaleBlockSize`, NOT truncation!)
//     - Only fires when `haveScales == true && dest == int32_t` on OS < 27.3.
//     - Unscaled `int8 x int8 -> int32` (:13716) and `bfloat x [u]int8 -> float` are 100% IMMUNE.
//   9 new `int8 x {int8,int4b,int2b} -> {half,float,bfloat}` triples in 27.3:83-91 require
//     explicit Wave-0 link/runtime verification before use on 27.2.1 `rtlib`.

#ifndef V41_MPP_SAFE_H
#define V41_MPP_SAFE_H

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#if defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) && (__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ >= 270300)
#define V41_MPP_TARGET_GE_2703 1
#else
#define V41_MPP_TARGET_GE_2703 0
#endif

// Hard fail-closed guard: block accidental `*_v3` emission on macOS 27.2.1 targets
// unless the build explicitly opts in for an OS >= 27.3 deployment target.
#if V41_MPP_TARGET_GE_2703 && !defined(V41_ALLOW_METAL_2703_V3_EXTERNS)
#error "UP1-P11 v41_mpp_safe.h: Deployment target >= 270300 emits *_v3 TensorOps externs absent from macOS 27.2.1 libTensorOps.rtlib. Pin -mmacosx-version-min=27.0 or define V41_ALLOW_METAL_2703_V3_EXTERNS on OS >= 27.3."
#endif

namespace v41::mpp_safe {

// Bug 2 workaround (CLT 27.2 Traits.h:112 / Xcode 27.3 Traits.h:125):
// Strip address-space qualifiers explicitly before forming left-input cooperative tensor traits.
template <typename T>
struct remove_addrspace {
    using type = T;
};
template <typename T>
struct remove_addrspace<device T> { using type = T; };
template <typename T>
struct remove_addrspace<device const T> { using type = const T; };
template <typename T>
struct remove_addrspace<threadgroup T> { using type = T; };
template <typename T>
struct remove_addrspace<threadgroup const T> { using type = const T; };
template <typename T>
struct remove_addrspace<constant T> { using type = T; };
template <typename T>
struct remove_addrspace<thread T> { using type = T; };
template <typename T>
struct remove_addrspace<thread const T> { using type = const T; };

template <typename T>
using remove_addrspace_t = typename remove_addrspace<T>::type;

template <typename Op, typename LeftTensor, typename RightTensor, typename AccT>
using cooperative_tensor_left_input_t =
    decltype(metal::declval<Op>().template get_destination_cooperative_tensor<
             remove_addrspace_t<LeftTensor>,
             remove_addrspace_t<RightTensor>,
             AccT>());

// `max_identity` in MPP MatMul2d.h is `lowest()` (-BFLT_MAX / -FLT_MAX), NOT -INFINITY.
// Callers performing online softmax / max reductions MUST initialize with -INFINITY explicitly
// when inputs may contain -INFINITY or require IEEE -inf identity semantics.
template <typename T>
inline constexpr T mpp_max_identity() {
    return metal::numeric_limits<T>::lowest();
}

template <typename T>
inline constexpr T ieee_max_identity() {
    return -metal::numeric_limits<T>::infinity();
}

// Explicit identity-safe reduce_rows / reduce_columns guard helpers (MatMul2d.h:622-631 / 760-761).
template <typename CoopTensor>
inline void fill_max_identity(thread CoopTensor& ct) {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        ct[i] = mpp_max_identity<decltype(ct[0] + ct[0])>();
    }
}

template <typename CoopTensor>
inline void fill_zero_identity(thread CoopTensor& ct) {
    using ElemT = typename remove_addrspace<decltype(ct[0])>::type;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        ct[i] = static_cast<ElemT>(0);
    }
}

// `linear` layout gate (Xcode 27.3 MPPTensorOpsMatMul2dImpl.h:7469-7487, :7473-7474):
// Strictly SG == 1 (execution_simdgroup) && (M % 32 == 0) && OS >= 27.3.
template <int ExecutionSimdgroups, int M>
inline constexpr bool linear_layout_supported() {
    return (V41_MPP_TARGET_GE_2703 != 0) &&
           (ExecutionSimdgroups == 1) &&
           (M > 0) &&
           ((M % 32) == 0);
}

// Scaled `int8 x int8 -> int32` truncation guard (Xcode 27.3 MPPTensorOpsMatMul2dImpl.h:9442-9450).
// Unscaled `int8 x int8 -> int32` (:13716) and `bfloat x [u]int8 -> float` are 100% immune on 27.2.1.
template <bool HaveScales, typename DestT>
inline constexpr bool i8xi8_dest_truncation_safe() {
    return (V41_MPP_TARGET_GE_2703 != 0) || !(HaveScales && metal::is_same_v<DestT, int32_t>);
}

// Bug 3 helper (MPPTensorOpsMatMul2dImpl.h:7336-7401, UNFIXED in both 27.2 and 27.3):
// Cast away const solely for forming a read-only MPP tensor_inline view when required by the SDK.
template <typename T>
inline device T* nonconst_readonly_view(device const T* p) {
    return const_cast<device T*>(p);
}

} // namespace v41::mpp_safe

#else // Host C++ / ObjC++ documentation & compile-time contract checks

#include <cstdint>

namespace v41::mpp_safe {

inline constexpr uint32_t kPinnedDeploymentMinOs = 270000u; // -mmacosx-version-min=27.0
inline constexpr uint32_t kXcode273SdkVer        = 270300u;

inline constexpr bool linear_layout_supported_host(int execution_simdgroups, int m, uint32_t min_os = kPinnedDeploymentMinOs) noexcept {
    return (min_os >= kXcode273SdkVer) && (execution_simdgroups == 1) && (m > 0) && ((m % 32) == 0);
}

inline constexpr bool i8xi8_scaled_int32_safe_host(bool have_scales, bool dest_is_i32, uint32_t min_os = kPinnedDeploymentMinOs) noexcept {
    return (min_os >= kXcode273SdkVer) || !(have_scales && dest_is_i32);
}

} // namespace v41::mpp_safe

#endif // defined(__METAL_VERSION__)

#endif // V41_MPP_SAFE_H
