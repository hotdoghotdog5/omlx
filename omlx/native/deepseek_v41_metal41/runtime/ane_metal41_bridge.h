// SPDX-License-Identifier: MIT
// Campaign UP-1 (UP1-P14 / UP1-D2-SYNC):
// Zero-CPU-Sync Metal 4.1 (MTL4CommandQueue / Set 24) <-> Dual-ANE (_ANESharedEvents)
// 4-slot shared planar IOSurface ring bridge.
//
// Strict invariants (locked UP-1 v3, RT2-D2):
//   - +0 new MTLResidencySets over kV3ResidencyActiveSets=24 (all ring MTLBuffers
//     are registered inside existing Set 24 kScratchSetId).
//   - Mandatory ANE DMA drain (drain_ane_dma) BEFORE Set 24 reset/rebuild/teardown.
//   - Public [device newBufferWithBytesNoCopy:...] with
//     MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked.
//   - ONE shared input IOSurface per slot read by both dies (inst=1,2).
//   - Mandatory retained completionHandler on every _ANESharedEvents request
//     (macOS 26.6.2+ EXC_BAD_ACCESS at 0x10 crash fix).
//   - <= 8/24 daemon DMA map slots via mapIOSurfacesWithModel:cacheInference:YES.
//   - Configurable 2x2 kANEFDisableIOFencesUseSharedEventsKey x kANEFEnableFWToFWSignal
//     (default disable_io_fences=true, enable_fw_to_fw=false per tmc/apple).
//   - 100 ms hang watchdog -> quarantine (never unloadWithQoS:/CFRelease hung DMA)
//     and automatic fallback to CPU-wait path.
//   - Explicit NP-3 MODE1 RAM admission guard (avail_+vis >= 14.0 GiB incl. +1.050 GiB
//     NP-12 ViT aned FP16 charge).

#pragma once

#include "../include/v41_metal41_abi.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace v41::ane {

constexpr uint32_t kDefaultRingSlots = 4u;
constexpr uint32_t kMaxDmaMapSlotsTotal = 8u;   // <= 8 / 24 daemon DMA cap
constexpr uint32_t kDaemonDmaMapCap = 24u;
constexpr uint32_t kDefaultWatchdogMs = 100u;

// Locked v3 §5.2 RAM admission constants (GiB).
constexpr double kHwMemsizeGiB = 512.0;
constexpr double kIogpuWiredLimitGiB = 486.3994;
constexpr double kBudgetAfterVisGiB = 491.116;
constexpr double kSamReserveGiB = 2.000;
constexpr double kMinAvailPlusVisGiB = 14.0;
constexpr double kNp12VitAnedFp16GiB = 1.050;
constexpr double kNoMode1Set24DeltaGiB = 5.1244;

struct AneRamAdmissionInput {
    bool np3_mode1_active = false;
    double base_wired_gib = 472.116;
    double sam_reserve_gib = kSamReserveGiB;
    double ring_gib = 0.3125;
    double extra_ane_gib = 0.0;
    double vit_aned_fp16_gib = kNp12VitAnedFp16GiB;
    uint32_t extra_residency_sets = 0u;
    uint32_t dma_map_slots = kDefaultRingSlots * 2u;
};

struct AneRamAdmissionResult {
    bool admitted = false;
    double total_wired_gib = 0.0;
    double avail_plus_vis_gib = 0.0;
    std::string reason;
};

// Pure-C++ fail-closed RAM admission guard (matches ane_sync_guard.py exactly).
AneRamAdmissionResult check_ane_ram_admission(const AneRamAdmissionInput& in);

struct AneSyncOptions {
    bool disable_io_fences_use_shared_events = true;
    bool enable_fw_to_fw_signal = false; // Default NO per tmc/apple (4.9x worse p99 @ 32 KiB)
    bool enable_late_latch = true;
    bool skip_prepare_phase = false;
    uint32_t watchdog_timeout_ms = kDefaultWatchdogMs;
};

struct AneRingConfig {
    uint32_t num_slots = kDefaultRingSlots;
    uint32_t in_channels = 64u;
    uint32_t out_channels = 64u;
    uint32_t seq_len = 256u; // must be >= 32 and % 32 == 0
    bool dual_die = true;
    AneSyncOptions sync_opts{};
    AneRamAdmissionInput ram_input{};
};

class AneMetal41Bridge {
public:
    AneMetal41Bridge();
    ~AneMetal41Bridge();

    AneMetal41Bridge(const AneMetal41Bridge&) = delete;
    AneMetal41Bridge& operator=(const AneMetal41Bridge&) = delete;

#ifdef __OBJC__
    bool init(id<MTLDevice> device, const AneRingConfig& cfg, std::string& error_out);

    // Returns all persistent planar IOSurface-backed MTLBuffers to append to Set 24
    // (kScratchSetId). Adds ZERO new residency sets over kV3ResidencyActiveSets=24.
    std::vector<id<MTLBuffer>> ring_buffers() const;

    id<MTLBuffer> slot_input_buffer(uint32_t slot) const;
    id<MTLBuffer> slot_output_buffer(uint32_t slot, uint32_t die_idx = 0u) const;
    id<MTLSharedEvent> slot_g2a_event(uint32_t slot) const;
    id<MTLSharedEvent> slot_a2g_event(uint32_t slot) const;

    // Submit a pre-loaded _ANEInMemoryModel (or raw _ANEModel) on this ring slot
    // using _ANESharedEvents (if enabled and healthy) or CPU-wait fallback.
    // Always attaches a retained completionHandler and enforces watchdog_timeout_ms.
    bool submit_slot(
        uint32_t slot,
        uint32_t die_idx,
        id raw_model,
        id ane_client,
        uint64_t wait_val,
        uint64_t signal_val,
        bool use_shared_events,
        std::string& error_out);
#endif

    // Mandatory before Set 24 reset/rebuild/teardown (prevents dangling gpuAddress / UAF).
    bool drain_ane_dma(uint64_t timeout_ms, std::string& error_out);

    bool is_initialized() const;
    bool is_quarantined() const;
    bool fallback_to_cpu_wait() const;
    uint32_t num_slots() const;
    uint32_t mapped_dma_slots() const;
    uint64_t total_ring_bytes() const;
    uint64_t in_flight_count() const;
    AneSyncOptions sync_options() const;
    void set_sync_options(const AneSyncOptions& opts);
    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace v41::ane
