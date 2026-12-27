// SPDX-License-Identifier: Apache-2.0
// Campaign UP-7 Pillar UP7-P8: nanobind 3.1.0 bindings for V41KvArena.

#include "v41_kv_arena.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <fcntl.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/resource.h>
#endif

#include <stdexcept>

namespace nb = nanobind;
using namespace omlx::v41_arena;

namespace {

Hash256 bytes_to_hash256(const nb::bytes& b, const char* name) {
    if (b.size() != 32u) {
        throw std::invalid_argument(std::string(name) + " must be exactly 32 bytes");
    }
    Hash256 out{};
    std::memcpy(out.data(), b.c_str(), 32u);
    return out;
}

nb::bytes hash256_to_bytes(const Hash256& h) {
    return nb::bytes(reinterpret_cast<const char*>(h.data()), h.size());
}

nb::dict recovery_to_dict(const RecoveryResult& rr) {
    nb::dict d;
    d["ok"] = rr.ok;
    d["header_valid"] = rr.header_valid;
    d["truncated"] = rr.truncated;
    d["corrupt_rejected"] = rr.corrupt_rejected;
    d["recovered_seg_id"] = rr.recovered_seg_id;
    d["recovered_gen"] = rr.recovered_gen;
    d["recovered_seq"] = rr.recovered_seq;
    d["valid_end_off"] = rr.valid_end_off;
    d["commits_recovered"] = rr.commits_recovered;
    d["error"] = rr.error;
    nb::list exts;
    for (const auto& re : rr.extents) {
        nb::dict ed;
        ed["block_hash"] = nb::bytes(reinterpret_cast<const char*>(re.entry.block_hash), 32u);
        ed["data_off_16k"] = re.entry.data_off_16k;
        ed["data_len_16k"] = re.entry.data_len_16k;
        ed["extent_crc32c"] = re.entry.extent_crc32c;
        ed["local_rows"] = re.entry.local_rows;
        ed["plane_kind"] = re.entry.plane_kind;
        ed["flags"] = re.entry.flags;
        ed["cum_token_offset"] = re.entry.cum_token_offset;
        ed["commit_seq"] = re.commit_seq;
        ed["seg_generation"] = re.seg_generation;
        exts.append(ed);
    }
    d["extents"] = exts;
    return d;
}

nb::dict rewind_to_dict(const RewindDecision& r) {
    nb::dict d;
    d["state"] = static_cast<uint8_t>(r.state);
    d["confirmed_pos"] = r.confirmed_pos;
    d["kept_tokens"] = r.kept_tokens;
    d["rewind_target_tokens"] = r.rewind_target_tokens;
    d["failed_block_hash"] = hash256_to_bytes(r.failed_block_hash);
    d["last_valid_verified_block"] = r.last_valid_verified_block;
    d["has_valid_verified_block"] = r.has_valid_verified_block;
    d["valid_prefix_blocks"] = r.valid_prefix_blocks;
    return d;
}

nb::dict read_result_to_dict(const ReadBlockResult& r) {
    nb::dict d;
    d["ok"] = r.ok;
    d["cum_token_offset"] = r.cum_token_offset;
    d["local_rows"] = r.local_rows;
    d["plane_kind"] = r.plane_kind;
    d["flags"] = r.flags;
    d["payload"] = nb::bytes(reinterpret_cast<const char*>(r.payload.data()), r.payload.size());
    d["rewind"] = rewind_to_dict(r.rewind);
    d["error"] = r.error;
    return d;
}

nb::dict dwpd_stats_to_dict(const DwpdStats& s) {
    nb::dict d;
    d["refill_bps"] = s.refill_bps;
    d["burst_bytes"] = s.burst_bytes;
    d["physical_wa_factor"] = s.physical_wa_factor;
    d["tokens_available"] = s.tokens_available;
    d["admitted_logical_bytes"] = s.admitted_logical_bytes;
    d["gc_logical_bytes"] = s.gc_logical_bytes;
    d["physical_bytes_debited"] = s.physical_bytes_debited;
    d["throttled_events"] = s.throttled_events;
    d["gc_paused_for_reads"] = s.gc_paused_for_reads;
    return d;
}

}  // namespace

NB_MODULE(_v41_kv_arena_ext, m) {
    m.doc() = "Campaign UP-7 Pillar UP7-P8: Native C++20 V41KvArena extension (nanobind 3.1.0)";

    // ABI & layout constants
    m.attr("PAGE_ALIGN_BYTES") = kPageAlignBytes;
    m.attr("SEG_HEADER_BYTES") = kSegHeaderBytes;
    m.attr("DEFAULT_SEG_CAPACITY_BYTES") = kDefaultSegCapacityBytes;
    m.attr("EXTENT_ENTRY_BYTES") = sizeof(V41ExtentEntry);
    m.attr("COMMIT_FOOTER_HEAD_BYTES") = sizeof(V41CommitFooterHead);
    m.attr("COMMIT_TRAILER_BYTES") = sizeof(V41CommitTrailer);
    m.attr("BOUNDARY_META_BYTES") = sizeof(V41BoundaryMeta);
    m.attr("EXACT_UNDO_HEADER_BYTES") = sizeof(V41ExactUndoHeader);
    m.attr("PIPELINE_CHUNK_BYTES") = kPipelineChunkBytes;
    m.attr("NP11_MIN_COALESCE_BYTES") = kNp11MinCoalesceBytes;
    m.attr("GROUP_COMMIT_MAX_BYTES") = kGroupCommitMaxBytes;
    m.attr("GROUP_COMMIT_MAX_AGE_MS") = kGroupCommitMaxAgeMs;
    m.attr("GROUP_COMMIT_MAX_TASKS") = kGroupCommitMaxTasks;
    m.attr("READ_POOL_THREADS") = kReadPoolThreads;
    m.attr("KV_BLOCK_BYTES") = kKvBlockBytes;
    m.attr("IDX_BLOCK_BYTES") = kIdxBlockBytes;
    m.attr("EXT_BLOCK_BYTES") = kExtBlockBytes;
    m.attr("WIN_RING_BYTES") = kWinRingBytes;
    m.attr("ODD_PARTIALS_BYTES") = kOddPartialsBytes;
    m.attr("ENGRAM_HIST_BYTES") = kEngramHistBytes;
    m.attr("WIN_RING_ROW_BYTES") = kWinRingRowBytes;
    m.attr("UNDO_NM1_MAX_PAYLOAD_BYTES") = kUndoNm1MaxPayloadBytes;
    m.attr("UNDO_NM1_LOGICAL_BYTES") = kUndoNm1LogicalBytes;
    m.attr("FULL_ODD_TIP_EXACT_BYTES") = kFullOddTipExactBytes;
    m.attr("DEFAULT_DWPD_REFILL_BPS") = kDefaultDwpdRefillBps;
    m.attr("DEFAULT_DWPD_BURST_BYTES") = kDefaultDwpdBurstBytes;
    m.attr("DEFAULT_PHYSICAL_WA_FACTOR") = kDefaultPhysicalWaFactor;

    m.attr("RING_COLD_PREFIX") = static_cast<uint8_t>(RingClass::kColdPrefix);
    m.attr("RING_HOT_TIP") = static_cast<uint8_t>(RingClass::kHotTip);
    m.attr("RING_SWA_SNAPSHOT") = static_cast<uint8_t>(RingClass::kSwaSnapshot);

    m.attr("PLANE_KV_L2") = static_cast<uint8_t>(PlaneKind::kKvL2);
    m.attr("PLANE_KV_L8") = static_cast<uint8_t>(PlaneKind::kKvL8);
    m.attr("PLANE_KV_L14") = static_cast<uint8_t>(PlaneKind::kKvL14);
    m.attr("PLANE_KV_L20") = static_cast<uint8_t>(PlaneKind::kKvL20);
    m.attr("PLANE_IDX_L2") = static_cast<uint8_t>(PlaneKind::kIdxL2);
    m.attr("PLANE_IDX_L8") = static_cast<uint8_t>(PlaneKind::kIdxL8);
    m.attr("PLANE_IDX_L14") = static_cast<uint8_t>(PlaneKind::kIdxL14);
    m.attr("PLANE_IDX_L20") = static_cast<uint8_t>(PlaneKind::kIdxL20);
    m.attr("PLANE_WIN_RING_RAW") = static_cast<uint8_t>(PlaneKind::kWinRingRaw);
    m.attr("PLANE_PARTIALS_ENGRAM_TIP") = static_cast<uint8_t>(PlaneKind::kPartialsEngramTip);
    m.attr("PLANE_UNDO_NM1") = static_cast<uint8_t>(PlaneKind::kUndoNm1);

    m.attr("REPAIR_STATE_NORMAL") = static_cast<uint8_t>(RepairState::kNormal);
    m.attr("REPAIR_STATE_REPAIRING_PREFIX") = static_cast<uint8_t>(RepairState::kRepairingPrefix);

#if defined(__APPLE__)
    m.attr("QOS_CLASS_USER_INITIATED") = static_cast<uint32_t>(QOS_CLASS_USER_INITIATED);
    m.attr("QOS_CLASS_BACKGROUND") = static_cast<uint32_t>(QOS_CLASS_BACKGROUND);
    m.attr("IOPOL_IMPORTANT") = static_cast<int>(IOPOL_IMPORTANT);
    m.attr("IOPOL_THROTTLE") = static_cast<int>(IOPOL_THROTTLE);
#else
    m.attr("QOS_CLASS_USER_INITIATED") = 0x19u;
    m.attr("QOS_CLASS_BACKGROUND") = 0x09u;
    m.attr("IOPOL_IMPORTANT") = 1;
    m.attr("IOPOL_THROTTLE") = 3;
#endif

    // CRC-32C helpers
    m.def("crc32c_serial", [](const nb::bytes& b, uint32_t init) {
        return crc32c_serial(reinterpret_cast<const uint8_t*>(b.c_str()), b.size(), init);
    }, nb::arg("data"), nb::arg("init") = 0u);

    m.def("crc32c_4way", [](const nb::bytes& b, uint32_t init) {
        return crc32c_4way(reinterpret_cast<const uint8_t*>(b.c_str()), b.size(), init);
    }, nb::arg("data"), nb::arg("init") = 0u);

    m.def("crc32c_combine", &crc32c_combine, nb::arg("crc1"), nb::arg("crc2"), nb::arg("len2"));

    // Alignment & UBC inspection helpers
    m.def("align_up_16k", &align_up_16k, nb::arg("n"));
    m.def("count_mincore_resident_pages", &count_mincore_resident_pages, nb::arg("path"));
    m.def("check_aligned_nocopy_buffer", [](size_t bytes) {
        AlignedNoCopyBuffer buf(bytes);
        nb::dict d;
        d["valid"] = buf.valid();
        d["is_16k_aligned"] = buf.is_16k_aligned();
        d["size"] = buf.size();
        d["capacity"] = buf.capacity();
        return d;
    }, nb::arg("bytes"));

    // Direct segment file API (drives real on-disk torn-write/footer/bit-flip fuzzing in tests)
    m.def("create_segment_file", [](
        const std::string& path,
        uint64_t seg_id,
        uint64_t seg_generation,
        uint64_t capacity_bytes,
        uint8_t ring_class,
        const nb::bytes& weight_sha256,
        const nb::bytes& tenant_id_sha256,
        bool preallocate,
        bool opt_in_deferred_fsync) {
        const Hash256 zero{};
        const V41SegHeader hdr = make_seg_header(
            seg_id, seg_generation, capacity_bytes,
            static_cast<RingClass>(ring_class),
            kDefaultBlockSize, kCacheSchemaVerV6, kHashVersionV2, 0u, 0u,
            {2u, 2u, 2u, 1u},
            bytes_to_hash256(weight_sha256, "weight_sha256"),
            zero, zero,
            bytes_to_hash256(tenant_id_sha256, "tenant_id_sha256"),
            zero, 0u);
        std::string err;
        const bool ok = create_segment_file(path, hdr, preallocate, opt_in_deferred_fsync, &err);
        nb::dict d;
        d["ok"] = ok;
        d["error"] = err;
        return d;
    },
        nb::arg("path"), nb::arg("seg_id"), nb::arg("seg_generation"),
        nb::arg("capacity_bytes"), nb::arg("ring_class"),
        nb::arg("weight_sha256"), nb::arg("tenant_id_sha256"),
        nb::arg("preallocate") = true, nb::arg("opt_in_deferred_fsync") = false);

    m.def("append_commit_file", [](
        const std::string& path,
        uint64_t write_cursor,
        uint64_t prev_commit_off,
        uint64_t commit_seq,
        const nb::bytes& block_hash,
        uint8_t plane_kind,
        const nb::bytes& payload,
        bool opt_in_deferred_fsync,
        bool do_sync) {
        const int fd = ::open(path.c_str(), O_RDWR);
        if (fd < 0) {
            throw std::runtime_error("append_commit_file: open failed");
        }
        set_fd_nocache_norahead(fd, true);
        AlignedNoCopyBuffer hbuf(kSegHeaderBytes);
        if (!hbuf.valid() || pread_all_nocache(fd, hbuf.data(), kSegHeaderBytes, 0u) !=
                                 static_cast<ssize_t>(kSegHeaderBytes)) {
            ::close(fd);
            throw std::runtime_error("append_commit_file: failed to read header");
        }
        V41SegHeader hdr{};
        std::memcpy(&hdr, hbuf.data(), sizeof(hdr));
        RawExtentWrite rw;
        rw.block_hash = bytes_to_hash256(block_hash, "block_hash");
        rw.plane_kind = static_cast<PlaneKind>(plane_kind);
        rw.local_rows = 128u;
        rw.payload.assign(
            reinterpret_cast<const uint8_t*>(payload.c_str()),
            reinterpret_cast<const uint8_t*>(payload.c_str()) + payload.size());
        const AppendCommitResult acr = append_commit_to_segment(
            fd, hdr, write_cursor, prev_commit_off, commit_seq,
            {rw}, opt_in_deferred_fsync, do_sync);
        ::close(fd);
        nb::dict d;
        d["ok"] = acr.ok;
        d["commit_seq"] = acr.commit_seq;
        d["footer_off"] = acr.footer_off;
        d["new_end_off"] = acr.new_end_off;
        d["physical_bytes_written"] = acr.physical_bytes_written;
        d["extent_crc32c"] = acr.entries.empty() ? 0u : acr.entries[0].extent_crc32c;
        d["error"] = acr.error;
        return d;
    },
        nb::arg("path"), nb::arg("write_cursor"), nb::arg("prev_commit_off"),
        nb::arg("commit_seq"), nb::arg("block_hash"), nb::arg("plane_kind"),
        nb::arg("payload"), nb::arg("opt_in_deferred_fsync") = false, nb::arg("do_sync") = true);

    m.def("recover_segment_file", [](const std::string& path, bool verify_payload_crc, bool truncate_tail) {
        return recovery_to_dict(recover_segment_file(path, verify_payload_crc, truncate_tail));
    }, nb::arg("path"), nb::arg("verify_payload_crc") = true, nb::arg("truncate_tail") = true);

    // DwpdGovernor
    nb::class_<DwpdGovernor>(m, "DwpdGovernor")
        .def(nb::init<uint64_t, uint64_t, double>(),
             nb::arg("refill_bps") = kDefaultDwpdRefillBps,
             nb::arg("burst_bytes") = kDefaultDwpdBurstBytes,
             nb::arg("physical_wa_factor") = kDefaultPhysicalWaFactor)
        .def("try_consume", &DwpdGovernor::try_consume,
             nb::arg("logical_bytes"), nb::arg("is_gc") = false, nb::arg("active_reads") = 0u)
        .def("advance_clock_ms_for_test", &DwpdGovernor::advance_clock_ms_for_test, nb::arg("delta_ms"))
        .def("stats", [](const DwpdGovernor& g) { return dwpd_stats_to_dict(g.stats()); });

    // RepairCoordinator
    nb::class_<RepairCoordinator>(m, "RepairCoordinator")
        .def(nb::init<>())
        .def("enter_repairing_prefix", [](
            RepairCoordinator& rc,
            const std::string& request_id,
            uint64_t confirmed_pos,
            uint64_t kept_tokens,
            const nb::bytes& failed_block_hash,
            uint64_t last_valid_verified_block,
            bool has_valid_verified_block,
            uint64_t valid_prefix_blocks) {
            return rewind_to_dict(rc.enter_repairing_prefix(
                request_id, confirmed_pos, kept_tokens,
                bytes_to_hash256(failed_block_hash, "failed_block_hash"),
                last_valid_verified_block,
                has_valid_verified_block,
                valid_prefix_blocks));
        },
            nb::arg("request_id"), nb::arg("confirmed_pos"), nb::arg("kept_tokens"),
            nb::arg("failed_block_hash"), nb::arg("last_valid_verified_block"),
            nb::arg("has_valid_verified_block") = false,
            nb::arg("valid_prefix_blocks") = 0u)
        .def("complete_repair", &RepairCoordinator::complete_repair, nb::arg("request_id"))
        .def("get_state", [](const RepairCoordinator& rc, const std::string& req_id) {
            return static_cast<uint8_t>(rc.get_state(req_id));
        }, nb::arg("request_id"))
        .def("is_quarantined", [](const RepairCoordinator& rc, const nb::bytes& h) {
            return rc.is_quarantined(bytes_to_hash256(h, "block_hash"));
        }, nb::arg("block_hash"))
        .def("total_rewinds", &RepairCoordinator::total_rewinds)
        .def("active_repairs", [](const RepairCoordinator& rc) {
            nb::list out;
            for (const auto& d : rc.active_repairs()) {
                out.append(rewind_to_dict(d));
            }
            return out;
        });

    // V41ReadPool
    nb::class_<V41ReadPool>(m, "V41ReadPool")
        .def(nb::init<size_t>(), nb::arg("num_threads") = kReadPoolThreads)
        .def("worker_qos_classes", &V41ReadPool::worker_qos_classes)
        .def("worker_iopolicies", &V41ReadPool::worker_iopolicies)
        .def("num_threads", &V41ReadPool::num_threads)
        .def("active_pread_inflight", &V41ReadPool::active_pread_inflight)
        .def("last_min_chunk_bytes", &V41ReadPool::last_min_chunk_bytes)
        .def("last_chunk_count", &V41ReadPool::last_chunk_count);

    // V41KvArena
    nb::class_<V41KvArena>(m, "V41KvArena")
        .def("__init__", [](
            V41KvArena* self,
            const std::string& dir_path,
            uint64_t segment_capacity_bytes,
            uint32_t block_size,
            uint32_t cache_schema_ver,
            uint32_t hash_version,
            uint32_t quant_mode,
            uint32_t numerics_flags,
            const nb::bytes& weight_sha256,
            const nb::bytes& quant_mode_sha256,
            const nb::bytes& tenant_id_sha256,
            const nb::bytes& lora_sig_sha256,
            const nb::bytes& cache_layout_sha256,
            bool preallocate,
            bool opt_in_deferred_fsync,
            size_t read_pool_threads,
            size_t group_commit_max_bytes,
            uint32_t group_commit_max_age_ms,
            size_t group_commit_max_tasks,
            uint64_t dwpd_refill_bps,
            uint64_t dwpd_burst_bytes,
            double physical_wa_factor) {
            V41ArenaConfig cfg;
            cfg.dir_path = dir_path;
            cfg.segment_capacity_bytes = segment_capacity_bytes;
            cfg.block_size = block_size;
            cfg.cache_schema_ver = cache_schema_ver;
            cfg.hash_version = hash_version;
            cfg.quant_mode = quant_mode;
            cfg.numerics_flags = numerics_flags;
            cfg.weight_sha256 = bytes_to_hash256(weight_sha256, "weight_sha256");
            cfg.quant_mode_sha256 = bytes_to_hash256(quant_mode_sha256, "quant_mode_sha256");
            cfg.tenant_id_sha256 = bytes_to_hash256(tenant_id_sha256, "tenant_id_sha256");
            cfg.lora_sig_sha256 = bytes_to_hash256(lora_sig_sha256, "lora_sig_sha256");
            cfg.cache_layout_sha256 = bytes_to_hash256(cache_layout_sha256, "cache_layout_sha256");
            cfg.preallocate = preallocate;
            cfg.opt_in_deferred_fsync = opt_in_deferred_fsync;
            cfg.read_pool_threads = read_pool_threads;
            cfg.group_commit_max_bytes = group_commit_max_bytes;
            cfg.group_commit_max_age_ms = group_commit_max_age_ms;
            cfg.group_commit_max_tasks = group_commit_max_tasks;
            cfg.dwpd_refill_bps = dwpd_refill_bps;
            cfg.dwpd_burst_bytes = dwpd_burst_bytes;
            cfg.physical_wa_factor = physical_wa_factor;
            new (self) V41KvArena(cfg);
        },
            nb::arg("dir_path"),
            nb::arg("segment_capacity_bytes") = kDefaultSegCapacityBytes,
            nb::arg("block_size") = kDefaultBlockSize,
            nb::arg("cache_schema_ver") = kCacheSchemaVerV6,
            nb::arg("hash_version") = kHashVersionV2,
            nb::arg("quant_mode") = 0u,
            nb::arg("numerics_flags") = 0u,
            nb::arg("weight_sha256") = nb::bytes(std::string(32, '\0').data(), 32),
            nb::arg("quant_mode_sha256") = nb::bytes(std::string(32, '\0').data(), 32),
            nb::arg("tenant_id_sha256") = nb::bytes(std::string(32, '\0').data(), 32),
            nb::arg("lora_sig_sha256") = nb::bytes(std::string(32, '\0').data(), 32),
            nb::arg("cache_layout_sha256") = nb::bytes(std::string(32, '\0').data(), 32),
            nb::arg("preallocate") = true,
            nb::arg("opt_in_deferred_fsync") = false,
            nb::arg("read_pool_threads") = kReadPoolThreads,
            nb::arg("group_commit_max_bytes") = kGroupCommitMaxBytes,
            nb::arg("group_commit_max_age_ms") = kGroupCommitMaxAgeMs,
            nb::arg("group_commit_max_tasks") = kGroupCommitMaxTasks,
            nb::arg("dwpd_refill_bps") = kDefaultDwpdRefillBps,
            nb::arg("dwpd_burst_bytes") = kDefaultDwpdBurstBytes,
            nb::arg("physical_wa_factor") = kDefaultPhysicalWaFactor)
        .def("put_extent", [](
            V41KvArena& a,
            const nb::bytes& block_hash,
            uint8_t plane_kind,
            const nb::bytes& data,
            uint16_t local_rows,
            uint32_t cum_token_offset,
            uint8_t flags,
            uint32_t win_start_and_engram,
            nb::object tenant_override) {
            Hash256 t_buf{};
            const Hash256* t_ptr = nullptr;
            if (!tenant_override.is_none()) {
                t_buf = bytes_to_hash256(nb::cast<nb::bytes>(tenant_override), "tenant_override");
                t_ptr = &t_buf;
            }
            return a.put_extent(
                bytes_to_hash256(block_hash, "block_hash"),
                static_cast<PlaneKind>(plane_kind),
                reinterpret_cast<const uint8_t*>(data.c_str()),
                data.size(),
                local_rows, cum_token_offset, flags, win_start_and_engram, t_ptr);
        },
            nb::arg("block_hash"), nb::arg("plane_kind"), nb::arg("data"),
            nb::arg("local_rows") = 0u, nb::arg("cum_token_offset") = 0u,
            nb::arg("flags") = 0u, nb::arg("win_start_and_engram") = 0u,
            nb::arg("tenant_override") = nb::none())
        .def("put_swa_snapshot", [](
            V41KvArena& a,
            const nb::bytes& block_hash,
            uint32_t token_count,
            uint16_t win_len,
            const nb::bytes& win_ring,
            const nb::bytes& partials,
            nb::object engram_hist,
            bool vlm_image_mask) {
            SwaSnapshotData s;
            s.token_count = token_count;
            s.win_len = win_len;
            s.vlm_image_mask = vlm_image_mask;
            s.win_ring.assign(
                reinterpret_cast<const uint8_t*>(win_ring.c_str()),
                reinterpret_cast<const uint8_t*>(win_ring.c_str()) + win_ring.size());
            if (partials.size() > 0u) {
                s.has_odd_partials = true;
                s.partials.assign(
                    reinterpret_cast<const uint8_t*>(partials.c_str()),
                    reinterpret_cast<const uint8_t*>(partials.c_str()) + partials.size());
            }
            if (!engram_hist.is_none()) {
                auto vals = nb::cast<std::vector<int64_t>>(engram_hist);
                if (vals.size() != 3u) {
                    throw std::invalid_argument("engram_hist must have length 3");
                }
                s.has_engram_hist = true;
                for (size_t i = 0; i < 3u; ++i) {
                    s.engram_hist[i] = vals[i];
                }
            }
            return a.put_swa_snapshot(bytes_to_hash256(block_hash, "block_hash"), s);
        },
            nb::arg("block_hash"), nb::arg("token_count"), nb::arg("win_len"),
            nb::arg("win_ring"), nb::arg("partials") = nb::bytes("", 0),
            nb::arg("engram_hist") = nb::none(), nb::arg("vlm_image_mask") = false)
        .def("get_swa_snapshot", [](V41KvArena& a, const nb::bytes& block_hash) {
            SwaSnapshotData s;
            std::string err;
            const bool ok = a.get_swa_snapshot(bytes_to_hash256(block_hash, "block_hash"), s, &err);
            nb::dict d;
            d["ok"] = ok;
            d["token_count"] = s.token_count;
            d["win_len"] = s.win_len;
            d["has_odd_partials"] = s.has_odd_partials;
            d["has_engram_hist"] = s.has_engram_hist;
            d["vlm_image_mask"] = s.vlm_image_mask;
            d["engram_hist"] = std::vector<int64_t>(s.engram_hist.begin(), s.engram_hist.end());
            d["win_ring"] = nb::bytes(reinterpret_cast<const char*>(s.win_ring.data()), s.win_ring.size());
            d["partials"] = nb::bytes(reinterpret_cast<const char*>(s.partials.data()), s.partials.size());
            d["error"] = err;
            return d;
        }, nb::arg("block_hash"))
        .def("put_undo_nm1", [](
            V41KvArena& a,
            const nb::bytes& block_hash,
            uint32_t source_token_count,
            uint32_t target_token_count,
            const std::vector<int64_t>& engram_hist_nm1,
            const nb::bytes& evicted_row,
            const nb::bytes& odd_partials) {
            if (engram_hist_nm1.size() != 3u) {
                throw std::invalid_argument("engram_hist_nm1 must have length 3");
            }
            UndoNm1Data u;
            u.source_token_count = source_token_count;
            u.target_token_count = target_token_count;
            for (size_t i = 0; i < 3u; ++i) {
                u.engram_hist_nm1[i] = engram_hist_nm1[i];
            }
            if (evicted_row.size() > 0u) {
                u.has_evicted_row = true;
                u.evicted_row.assign(
                    reinterpret_cast<const uint8_t*>(evicted_row.c_str()),
                    reinterpret_cast<const uint8_t*>(evicted_row.c_str()) + evicted_row.size());
            }
            if (odd_partials.size() > 0u) {
                u.has_odd_partials = true;
                u.odd_partials.assign(
                    reinterpret_cast<const uint8_t*>(odd_partials.c_str()),
                    reinterpret_cast<const uint8_t*>(odd_partials.c_str()) + odd_partials.size());
            }
            return a.put_undo_nm1(bytes_to_hash256(block_hash, "block_hash"), u);
        },
            nb::arg("block_hash"), nb::arg("source_token_count"), nb::arg("target_token_count"),
            nb::arg("engram_hist_nm1"),
            nb::arg("evicted_row") = nb::bytes("", 0),
            nb::arg("odd_partials") = nb::bytes("", 0))
        .def("get_undo_nm1", [](V41KvArena& a, const nb::bytes& block_hash) {
            UndoNm1Data u;
            std::string err;
            const bool ok = a.get_undo_nm1(bytes_to_hash256(block_hash, "block_hash"), u, &err);
            nb::dict d;
            d["ok"] = ok;
            d["source_token_count"] = u.source_token_count;
            d["target_token_count"] = u.target_token_count;
            d["has_evicted_row"] = u.has_evicted_row;
            d["has_odd_partials"] = u.has_odd_partials;
            d["engram_hist_nm1"] = std::vector<int64_t>(u.engram_hist_nm1.begin(), u.engram_hist_nm1.end());
            d["evicted_row"] = nb::bytes(reinterpret_cast<const char*>(u.evicted_row.data()), u.evicted_row.size());
            d["odd_partials"] = nb::bytes(reinterpret_cast<const char*>(u.odd_partials.data()), u.odd_partials.size());
            d["error"] = err;
            return d;
        }, nb::arg("block_hash"))
        .def("flush", [](V41KvArena& a) {
            std::string err;
            nb::gil_scoped_release rel;
            const bool ok = a.flush(&err);
            nb::gil_scoped_acquire acq;
            nb::dict d;
            d["ok"] = ok;
            d["error"] = err;
            return d;
        })
        .def("has_extent", [](const V41KvArena& a, const nb::bytes& h, uint8_t plane_kind) {
            return a.has_extent(bytes_to_hash256(h, "block_hash"), static_cast<PlaneKind>(plane_kind));
        }, nb::arg("block_hash"), nb::arg("plane_kind"))
        .def("get_extent", [](
            V41KvArena& a,
            const nb::bytes& h,
            uint8_t plane_kind,
            const std::string& request_id,
            uint64_t confirmed_pos,
            uint64_t kept_tokens) {
            const Hash256 hash = bytes_to_hash256(h, "block_hash");
            ReadBlockResult r;
            {
                nb::gil_scoped_release rel;
                r = a.get_extent(hash, static_cast<PlaneKind>(plane_kind), request_id, confirmed_pos, kept_tokens);
            }
            return read_result_to_dict(r);
        },
            nb::arg("block_hash"), nb::arg("plane_kind"),
            nb::arg("request_id") = "", nb::arg("confirmed_pos") = 0u, nb::arg("kept_tokens") = 0u)
        .def("get_extents_pipelined", [](
            V41KvArena& a,
            const std::vector<std::pair<nb::bytes, uint8_t>>& keys,
            const std::string& request_id,
            uint64_t confirmed_pos,
            uint64_t kept_tokens) {
            std::vector<std::pair<Hash256, PlaneKind>> native_keys;
            native_keys.reserve(keys.size());
            for (const auto& kv : keys) {
                native_keys.emplace_back(
                    bytes_to_hash256(kv.first, "block_hash"),
                    static_cast<PlaneKind>(kv.second));
            }
            std::vector<ReadBlockResult> res;
            {
                nb::gil_scoped_release rel;
                res = a.get_extents_pipelined(native_keys, request_id, confirmed_pos, kept_tokens);
            }
            nb::list out;
            for (const auto& r : res) {
                out.append(read_result_to_dict(r));
            }
            return out;
        },
            nb::arg("keys"),
            nb::arg("request_id") = "", nb::arg("confirmed_pos") = 0u, nb::arg("kept_tokens") = 0u)
        .def("evict_tenant", [](V41KvArena& a, const nb::bytes& tenant_id_sha256) {
            return a.evict_tenant(bytes_to_hash256(tenant_id_sha256, "tenant_id_sha256"));
        }, nb::arg("tenant_id_sha256"))
        .def("recover_all", &V41KvArena::recover_all)
        .def("repair_coordinator", &V41KvArena::repair_coordinator, nb::rv_policy::reference_internal)
        .def("dwpd_governor", &V41KvArena::dwpd_governor, nb::rv_policy::reference_internal)
        .def("read_pool", &V41KvArena::read_pool, nb::rv_policy::reference_internal)
        .def("stats", [](const V41KvArena& a) {
            const V41ArenaStats s = a.stats();
            nb::dict d;
            d["open"] = s.open;
            d["opt_in_deferred_fsync"] = s.opt_in_deferred_fsync;
            d["segment_count"] = s.segment_count;
            d["indexed_extents"] = s.indexed_extents;
            d["committed_batches"] = s.committed_batches;
            d["sync_barriers_executed"] = s.sync_barriers_executed;
            d["fullfsync_barriers_executed"] = s.fullfsync_barriers_executed;
            d["bytes_written_logical"] = s.bytes_written_logical;
            d["bytes_written_physical"] = s.bytes_written_physical;
            d["bytes_read"] = s.bytes_read;
            d["crc_failures"] = s.crc_failures;
            d["recovery_truncations"] = s.recovery_truncations;
            d["recovery_corrupt_rejected"] = s.recovery_corrupt_rejected;
            d["recovery_namespace_mismatches"] = s.recovery_namespace_mismatches;
            d["tenant_erasures"] = s.tenant_erasures;
            d["writer_qos_class"] = s.writer_qos_class;
            d["writer_iopolicy"] = s.writer_iopolicy;
            d["read_pool_qos_classes"] = s.read_pool_qos_classes;
            d["read_pool_iopolicies"] = s.read_pool_iopolicies;
            d["dwpd"] = dwpd_stats_to_dict(s.dwpd);
            d["total_rewinds"] = s.total_rewinds;
            return d;
        })
        .def("close", &V41KvArena::close);
}
