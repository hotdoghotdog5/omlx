// SPDX-License-Identifier: MIT
// Campaign UP-7 Pillar UP7-P12: nanobind 3.1.0 Python bindings for omlx_wall_ring.
// Pure C++20 file (exercises _locate_nanobind_includes() in ci/gate0_sast.py::_run_cppcheck_check!).

#include "wall_ring.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <mutex>
#include <string>

namespace nb = nanobind;
using namespace nb::literals;
using omlx::wall_ring::DumpResult;
using omlx::wall_ring::RequestAttrSnapshot;
using omlx::wall_ring::SnapshotResult;
using omlx::wall_ring::StageEventRaw;
using omlx::wall_ring::StageId;
using omlx::wall_ring::TimebaseInfo;
using omlx::wall_ring::WallRingMemoryStats;
using omlx::wall_ring::WallRingRegistry;

namespace {

std::mutex g_py_mp_mu;
nb::object g_py_mp_callback = nb::none();

nb::dict event_to_dict(const StageEventRaw& ev) {
    nb::dict d;
    d["ts_ns"] = ev.ts_ns;
    d["req_id"] = ev.req_id;
    d["step_seq"] = ev.step_seq;
    d["span_ns"] = ev.span_ns;
    d["aux0"] = ev.aux0;
    d["aux1"] = ev.aux1;
    d["batch_size"] = ev.batch_size;
    d["width_r"] = ev.width_r;
    d["stage_id"] = ev.stage_id;
    d["producer_id"] = ev.producer_id;
    d["flags"] = ev.flags;
    d["aux2"] = ev.aux2;
    d["extra_ns"] = ev.extra_ns;
    d["seq_tag"] = ev.seq_tag;
    return d;
}

nb::dict attr_to_dict(const RequestAttrSnapshot& a) {
    nb::dict d;
    d["req_handle"] = a.req_handle;
    d["first_ts_ns"] = a.first_ts_ns;
    d["last_ts_ns"] = a.last_ts_ns;
    d["prompt_tokens"] = a.prompt_tokens;
    d["cached_tokens"] = a.cached_tokens;
    d["emitted_tokens"] = a.emitted_tokens;
    d["flags"] = a.flags;
    d["model_tag_hash"] = a.model_tag_hash;
    d["generation"] = a.generation;
    return d;
}

}  // namespace

NB_MODULE(omlx_wall_ring, m) {
    m.doc() = "UP7-P12 TSan-clean separated 72 B atomic-word seqlock WallRing (nanobind 3.1.0)";

    m.attr("HOT_RING_EVENT_LOOP") = static_cast<int>(omlx::wall_ring::kHotRingEventLoop);
    m.attr("HOT_RING_MLX_EXECUTOR") = static_cast<int>(omlx::wall_ring::kHotRingMlxExecutor);
    m.attr("HOT_RING_FEEDBACK_QUEUE") = static_cast<int>(omlx::wall_ring::kHotRingFeedbackQueue);
    m.attr("HOT_RING_MEM_PRESSURE") = static_cast<int>(omlx::wall_ring::kHotRingMemPressure);
    m.attr("MAX_POOL_RINGS") = static_cast<int>(omlx::wall_ring::kMaxPoolRings);
    m.attr("SLOT_BYTES") = static_cast<int>(omlx::wall_ring::kMaxRingSlotBytes);
    m.attr("ATTR_SLOT_COUNT") = static_cast<int>(omlx::wall_ring::kAttrSlotCount);

    m.def("timebase_info", []() {
        const TimebaseInfo tb = WallRingRegistry::global().timebase_info();
        nb::dict d;
        d["numer"] = tb.numer;
        d["denom"] = tb.denom;
        return d;
    });

    m.def("ticks_to_ns", [](uint64_t ticks) {
        return WallRingRegistry::global().ticks_to_ns(ticks);
    }, "ticks"_a);

    m.def("now_ns", []() {
        return WallRingRegistry::global().now_ns();
    });

    m.def("acquire_pool_ring", [](std::size_t preferred_idx) {
        return WallRingRegistry::global().acquire_pool_ring(preferred_idx);
    }, "preferred_idx"_a = omlx::wall_ring::kHotRingCount);

    m.def("release_pool_ring", [](int ring_idx) {
        WallRingRegistry::global().release_pool_ring(ring_idx);
    }, "ring_idx"_a);

    m.def("lease_thread_ring_id", []() {
        return WallRingRegistry::global().lease_thread_ring().index();
    });

    m.def(
        "record_event",
        [](int ring_idx,
           uint8_t stage_id,
           uint64_t req_id,
           uint64_t step_seq,
           uint32_t span_ns,
           uint32_t aux0,
           uint32_t aux1,
           uint16_t batch_size,
           uint16_t width_r,
           uint8_t flags,
           uint32_t aux2,
           uint64_t extra_ns,
           uint64_t explicit_ts_ns) {
            return WallRingRegistry::global().record_event(
                ring_idx,
                static_cast<StageId>(stage_id),
                req_id,
                step_seq,
                span_ns,
                aux0,
                aux1,
                batch_size,
                width_r,
                flags,
                aux2,
                extra_ns,
                explicit_ts_ns);
        },
        "ring_idx"_a,
        "stage_id"_a,
        "req_id"_a = 0ULL,
        "step_seq"_a = 0ULL,
        "span_ns"_a = 0u,
        "aux0"_a = 0u,
        "aux1"_a = 0u,
        "batch_size"_a = static_cast<uint16_t>(0u),
        "width_r"_a = static_cast<uint16_t>(0u),
        "flags"_a = static_cast<uint8_t>(0u),
        "aux2"_a = 0u,
        "extra_ns"_a = 0ULL,
        "explicit_ts_ns"_a = 0ULL);

    m.def(
        "record_gpu_feedback",
        [](uint64_t req_id, uint64_t step_seq, double gpu_start_s, double gpu_end_s, uint32_t commit_flags) {
            return WallRingRegistry::global().record_gpu_feedback(
                req_id, step_seq, gpu_start_s, gpu_end_s, commit_flags);
        },
        "req_id"_a,
        "step_seq"_a,
        "gpu_start_s"_a,
        "gpu_end_s"_a,
        "commit_flags"_a = 0u);

    m.def(
        "set_request_attr",
        [](std::size_t slot_idx,
           uint64_t first_ts_ns,
           uint64_t last_ts_ns,
           uint32_t prompt_tokens,
           uint32_t cached_tokens,
           uint32_t emitted_tokens,
           uint32_t flags,
           uint64_t model_tag_hash) {
            return WallRingRegistry::global().set_request_attr(
                slot_idx,
                first_ts_ns,
                last_ts_ns,
                prompt_tokens,
                cached_tokens,
                emitted_tokens,
                flags,
                model_tag_hash);
        },
        "slot_idx"_a,
        "first_ts_ns"_a,
        "last_ts_ns"_a,
        "prompt_tokens"_a = 0u,
        "cached_tokens"_a = 0u,
        "emitted_tokens"_a = 0u,
        "flags"_a = 0u,
        "model_tag_hash"_a = 0ULL);

    m.def("read_request_attr", [](uint64_t req_handle) -> nb::object {
        RequestAttrSnapshot snap{};
        if (!WallRingRegistry::global().read_request_attr(req_handle, snap)) {
            return nb::none();
        }
        return attr_to_dict(snap);
    }, "req_handle"_a);

    m.def("release_request_attr", [](uint64_t req_handle) {
        return WallRingRegistry::global().release_request_attr(req_handle);
    }, "req_handle"_a);

    m.def("snapshot_events", [](uint64_t since_ns, std::size_t max_per_ring) {
        SnapshotResult snap;
        {
            nb::gil_scoped_release release;
            snap = WallRingRegistry::global().snapshot_events(since_ns, max_per_ring);
        }
        nb::list evs;
        for (const auto& ev : snap.events) {
            evs.append(event_to_dict(ev));
        }
        nb::list attrs;
        for (const auto& a : snap.attrs) {
            attrs.append(attr_to_dict(a));
        }
        nb::dict out;
        out["events"] = evs;
        out["attrs"] = attrs;
        out["torn_skips"] = snap.torn_skips;
        out["wrap_drops"] = snap.wrap_drops;
        return out;
    }, "since_ns"_a = 0ULL, "max_per_ring"_a = 0u);

    m.def("dump_omlxtrace", [](const std::string& output_path, uint64_t since_ns, uint32_t trigger_code) {
        DumpResult dr;
        {
            nb::gil_scoped_release release;
            dr = WallRingRegistry::global().dump_omlxtrace(output_path, since_ns, trigger_code);
        }
        nb::dict out;
        out["ok"] = dr.ok;
        out["error"] = dr.error;
        out["path"] = dr.path;
        out["events_written"] = dr.events_written;
        out["attrs_written"] = dr.attrs_written;
        out["wrap_drops"] = dr.wrap_drops;
        out["torn_skips"] = dr.torn_skips;
        out["bytes_written"] = dr.bytes_written;
        return out;
    }, "output_path"_a, "since_ns"_a = 0ULL, "trigger_code"_a = 0u);

    m.def("start_memory_pressure_monitor", [](nb::callable cb) {
        nb::object prev;
        {
            std::lock_guard<std::mutex> lock(g_py_mp_mu);
            prev = std::move(g_py_mp_callback);
            g_py_mp_callback = std::move(cb);
        }
        prev.reset();
        // Release GIL before stop()/dispatch_barrier_sync_f inside start() to prevent
        // AB-BA deadlock with GCD callback acquiring the GIL!
        nb::gil_scoped_release release;
        return WallRingRegistry::global().start_memory_pressure_monitor([](uint32_t flags) {
            nb::gil_scoped_acquire acquire;
            nb::object local_cb;
            {
                std::lock_guard<std::mutex> lock(g_py_mp_mu);
                local_cb = g_py_mp_callback;
            }
            if (!local_cb.is_none()) {
                try {
                    local_cb(flags);
                } catch (const nb::python_error&) {
                    // Never allow Python exceptions to escape a GCD event handler.
                    PyErr_Clear();
                }
            }
        });
    }, "callback"_a);

    m.def("stop_memory_pressure_monitor", []() {
        {
            // Release GIL across dispatch_barrier_sync_f so an in-flight GCD callback
            // waiting on the GIL cannot AB-BA deadlock teardown.
            nb::gil_scoped_release release;
            WallRingRegistry::global().stop_memory_pressure_monitor();
        }
        nb::object prev;
        {
            std::lock_guard<std::mutex> lock(g_py_mp_mu);
            prev = std::move(g_py_mp_callback);
            g_py_mp_callback = nb::none();
        }
        prev.reset();
    });

    m.def("memory_pressure_monitor_active", []() {
        return WallRingRegistry::global().memory_pressure_monitor_active();
    });

    m.def("memory_stats", []() {
        const WallRingMemoryStats st = WallRingRegistry::global().memory_stats();
        nb::dict d;
        d["hot_ring_count"] = st.hot_ring_count;
        d["aux_ring_count"] = st.aux_ring_count;
        d["max_pool_rings"] = st.max_pool_rings;
        d["hot_ring_cap"] = st.hot_ring_cap;
        d["aux_ring_cap"] = st.aux_ring_cap;
        d["slot_bytes"] = st.slot_bytes;
        d["ring_storage_bytes"] = st.ring_storage_bytes;
        d["attr_storage_bytes"] = st.attr_storage_bytes;
        d["total_storage_bytes"] = st.total_storage_bytes;
        d["overflow_pool_leases"] = st.overflow_pool_leases;
        d["total_events_recorded"] = st.total_events_recorded;
        return d;
    });

    m.def("reset_for_test", []() {
        WallRingRegistry::global().reset_for_test();
    });
}
