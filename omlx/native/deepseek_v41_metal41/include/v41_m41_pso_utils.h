// SPDX-License-Identifier: MIT
// Campaign UP-1 (UP1-P06): Shared Metal 4.1 PSO Compliance Helpers (ObjC++)
// Target: Apple M5 Ultra (Mac17,15), Metal 4.1 (MTLLanguageVersion4_1, macOS 27.0+)
//
// Provides:
//   1. Mandatory requiredThreadsPerThreadgroup & maxTotalThreadsPerThreadgroup
//      configuration (MTL4ComputePipeline.h:47-52 requires it for CooperativeTensors).
//   2. Env-selectable MTLContentionReliefNone per-PSO toggle (W0-1 A/B; default OFF =
//      MTLContentionReliefAutomatic; never applied blindly to persistent/spin PSOs).
//   3. [pso recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:] logging
//      helper (logged for persistent PSOs or when OMLX_V41_LOG_PERSISTENT_TGS=1).
//   4. One-call Metal 4.1 PSO builder (replaces all legacy Metal 3
//      newComputePipelineStateWithFunction: sites cleanly).

#pragma once

#ifndef V41_M41_PSO_UTILS_H
#define V41_M41_PSO_UTILS_H

#ifdef __OBJC__

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace omlx::v41 {

// Env-selectable MTLContentionReliefNone toggle for W0-1 A/B:
//   OMLX_V41_CONTENTION_RELIEF_NONE=1          -> enable for non-persistent PSOs
//   OMLX_V41_CONTENTION_RELIEF_NONE=foo,bar    -> enable only for matching PSO names
//   unset / "0"                                -> default MTLContentionReliefAutomatic
inline bool v41_env_contention_relief_none(const char* pso_name = nullptr) {
    static const char* env = std::getenv("OMLX_V41_CONTENTION_RELIEF_NONE");
    if (!env || env[0] == '\0' || (env[0] == '0' && env[1] == '\0')) {
        return false;
    }
    if (env[0] == '1' && env[1] == '\0') {
        return true;
    }
    if (!pso_name || pso_name[0] == '\0') {
        return false;
    }
    const std::string target(pso_name);
    const char* p = env;
    while (*p != '\0') {
        while (*p == ',' || *p == ' ') ++p;
        const char* start = p;
        while (*p != '\0' && *p != ',' && *p != ' ') ++p;
        if (p > start && target == std::string(start, static_cast<size_t>(p - start))) {
            return true;
        }
    }
    return false;
}

inline bool v41_env_log_persistent_tgs() {
    static const char* env = std::getenv("OMLX_V41_LOG_PERSISTENT_TGS");
    return (env != nullptr && env[0] == '1' && env[1] == '\0');
}

inline void v41_configure_mtl4_pso_desc(
    MTL4ComputePipelineDescriptor* pd,
    NSUInteger req_tpg,
    NSUInteger max_tpg,
    BOOL is_persistent,
    const char* pso_name = nullptr)
{
    if (!pd) return;
    if (pso_name && pso_name[0] != '\0') {
        pd.label = [NSString stringWithUTF8String:pso_name];
    }
    pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = (req_tpg == 0u || (req_tpg % 32u) == 0u) ? YES : NO;
    const NSUInteger eff_max = (max_tpg > 0u) ? max_tpg : req_tpg;
    if (eff_max > 0u) {
        pd.maxTotalThreadsPerThreadgroup = eff_max;
    }
    if (req_tpg > 0u) {
        pd.requiredThreadsPerThreadgroup = MTLSizeMake(req_tpg, 1, 1);
    }
    if (@available(macOS 27.0, *)) {
        if (is_persistent) {
            pd.optimizeForPersistentKernel = YES;
            pd.forwardProgressUsage = MTLForwardProgressUsageSIMDGroupParallel;
        } else if (v41_env_contention_relief_none(pso_name)) {
            pd.contentionRelief = MTLContentionReliefNone;
        }
    }
}

inline NSUInteger v41_log_recommended_persistent_tgs(
    id<MTLComputePipelineState> pso,
    NSUInteger tpg,
    BOOL is_persistent,
    const char* pso_name)
{
    if (!pso) return 0u;
    if (@available(macOS 27.0, *)) {
        if (is_persistent || v41_env_log_persistent_tgs()) {
            const NSUInteger q_tpg = (tpg > 0u) ? tpg : pso.maxTotalThreadsPerThreadgroup;
            const NSUInteger rec =
                [pso recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:MTLSizeMake(q_tpg, 1, 1)];
            std::fprintf(stderr,
                         "[UP1-P06] pso=%s tpg=%lu persistent=%d recommendedPersistentThreadgroupsPerGrid=%lu\n",
                         pso_name ? pso_name : "<unnamed>",
                         static_cast<unsigned long>(q_tpg),
                         is_persistent ? 1 : 0,
                         static_cast<unsigned long>(rec));
            return rec;
        }
    }
    return 0u;
}

inline id<MTLComputePipelineState> v41_build_mtl4_pso(
    id<MTL4Compiler> compiler,
    id<MTLLibrary> lib,
    const char* fn_name,
    MTLFunctionConstantValues* fcv,
    NSUInteger req_tpg,
    NSUInteger max_tpg,
    BOOL is_persistent,
    NSError** err_out)
{
    if (!compiler || !lib || !fn_name) return nil;
    MTL4LibraryFunctionDescriptor* base_fd = [MTL4LibraryFunctionDescriptor new];
    base_fd.library = lib;
    base_fd.name = [NSString stringWithUTF8String:fn_name];
    MTL4FunctionDescriptor* fd = base_fd;
    if (fcv != nil) {
        MTL4SpecializedFunctionDescriptor* spec_fd = [MTL4SpecializedFunctionDescriptor new];
        spec_fd.functionDescriptor = base_fd;
        spec_fd.constantValues = fcv;
        fd = spec_fd;
    }
    MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
    pd.computeFunctionDescriptor = fd;
    v41_configure_mtl4_pso_desc(pd, req_tpg, max_tpg, is_persistent, fn_name);
    id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pd
                                                                  compilerTaskOptions:nil
                                                                                error:err_out];
    if (pso) {
        v41_log_recommended_persistent_tgs(pso, (req_tpg > 0u) ? req_tpg : max_tpg, is_persistent, fn_name);
    }
    return pso;
}

} // namespace omlx::v41

#endif // __OBJC__
#endif // V41_M41_PSO_UTILS_H
