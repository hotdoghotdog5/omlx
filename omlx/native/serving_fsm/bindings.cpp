// SPDX-License-Identifier: Apache-2.0
// nanobind 3.1.0 Python bindings for UP7-P2 omlx_serving_fsm.
//
// Safety invariants:
// - All Python allocations (PyBytes_FromStringAndSize, nb::list, nb::tuple) happen
//   strictly outside nb::gil_scoped_release.
// - All C++->Python error strings are sanitized to printable ASCII (0x20..0x7E) to
//   avoid nanobind 3.1.0 missing #1455 (Buffer::put_pystr) lone-surrogate segfaults
//   (src/nb_type.cpp:744-745 strdup_check(PyUnicode_AsUTF8AndSize(...))).
// - All untrusted Python str arguments are validated via PyUnicode_AsEncodedString
//   ("utf-8", "strict") before entering C++20.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "dsml_parser.hpp"
#include "fast_buf.hpp"
#include "logprobs_fmt.hpp"
#include "serving_fsm.hpp"
#include "stop_ac.hpp"
#include "utf8_fsm.hpp"
#include "vocab_table.hpp"

namespace nb = nanobind;

namespace {

using namespace omlx::serving_fsm;

std::string sanitize_ascii_error(std::string_view msg) {
    std::string out;
    out.reserve(msg.size());
    for (unsigned char c : msg) {
        if (c >= 0x20u && c <= 0x7Eu) {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('?');
        }
    }
    return out;
}

static std::string py_obj_to_strict_utf8(nb::handle obj, const char* label) {
    PyObject* ptr = obj.ptr();
    if (PyBytes_Check(ptr)) {
        char* buf = nullptr;
        Py_ssize_t len = 0;
        if (PyBytes_AsStringAndSize(ptr, &buf, &len) != 0) {
            PyErr_Clear();
            throw std::invalid_argument(std::string(label) + " invalid bytes object");
        }
        return std::string(buf, static_cast<size_t>(len));
    }
    if (PyUnicode_Check(ptr)) {
        PyObject* encoded = PyUnicode_AsEncodedString(ptr, "utf-8", "strict");
        if (encoded == nullptr) {
            PyErr_Clear();
            throw std::invalid_argument(std::string(label) + " contains invalid UTF-8 or lone surrogate");
        }
        char* buf = nullptr;
        Py_ssize_t len = 0;
        const int rc = PyBytes_AsStringAndSize(encoded, &buf, &len);
        if (rc != 0) {
            Py_DECREF(encoded);
            PyErr_Clear();
            throw std::invalid_argument(std::string(label) + " UTF-8 conversion failed");
        }
        std::string out(buf, static_cast<size_t>(len));
        Py_DECREF(encoded);
        return out;
    }
    throw std::invalid_argument(std::string(label) + " must be bytes or str");
}

static nb::bytes make_py_bytes(const void* ptr, size_t len) {
    if (len > static_cast<size_t>(std::numeric_limits<Py_ssize_t>::max())) {
        throw std::overflow_error("output bytes exceed Py_ssize_t");
    }
    PyObject* obj = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(len));
    if (obj == nullptr) {
        throw nb::python_error();
    }
    if (len > 0) {
        char* dst = PyBytes_AS_STRING(obj);
        std::memcpy(dst, ptr, len);
    }
    return nb::steal<nb::bytes>(obj);
}

[[noreturn]] void raise_sanitized(PyObject* exc_type, std::string_view msg) {
    const std::string clean = sanitize_ascii_error(msg);
    PyErr_SetString(exc_type, clean.c_str());
    throw nb::python_error();
}

static std::vector<std::string> py_list_to_utf8_vec(nb::handle obj, const char* label) {
    if (!PySequence_Check(obj.ptr()) || PyBytes_Check(obj.ptr()) || PyUnicode_Check(obj.ptr())) {
        throw std::invalid_argument(std::string(label) + " must be a sequence of bytes/str");
    }
    const Py_ssize_t n = PySequence_Size(obj.ptr());
    if (n < 0) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(label) + " sequence length failed");
    }
    std::vector<std::string> out;
    out.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PySequence_GetItem(obj.ptr(), i);
        if (item == nullptr) {
            PyErr_Clear();
            throw std::invalid_argument(std::string(label) + " element access failed");
        }
        nb::object guard = nb::steal<nb::object>(item);
        out.push_back(py_obj_to_strict_utf8(guard, label));
    }
    return out;
}

static std::vector<uint8_t> py_list_to_u8_flags(nb::handle obj, const char* label) {
    if (!PySequence_Check(obj.ptr())) {
        throw std::invalid_argument(std::string(label) + " must be a sequence");
    }
    const Py_ssize_t n = PySequence_Size(obj.ptr());
    if (n < 0) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(label) + " sequence length failed");
    }
    std::vector<uint8_t> out;
    out.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PySequence_GetItem(obj.ptr(), i);
        if (item == nullptr) {
            PyErr_Clear();
            throw std::invalid_argument(std::string(label) + " element access failed");
        }
        nb::object guard = nb::steal<nb::object>(item);
        const int truth = PyObject_IsTrue(guard.ptr());
        if (truth < 0) {
            PyErr_Clear();
            throw std::invalid_argument(std::string(label) + " element truth conversion failed");
        }
        out.push_back(truth ? 1u : 0u);
    }
    return out;
}

struct PyUtf8StreamFsm {
    Utf8StreamFsm fsm;
    std::string out;

    nb::bytes feed(nb::object data_obj, uint16_t flags) {
        try {
            const std::string data = py_obj_to_strict_utf8(data_obj, "data");
            out.clear();
            fsm.feed(
                reinterpret_cast<const uint8_t*>(data.data()),
                data.size(),
                flags,
                [&](const uint8_t* p, size_t n) {
                    out.append(reinterpret_cast<const char*>(p), n);
                }
            );
            return make_py_bytes(out.data(), out.size());
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    nb::bytes flush() {
        try {
            out.clear();
            fsm.flush([&](const uint8_t* p, size_t n) {
                out.append(reinterpret_cast<const char*>(p), n);
            });
            return make_py_bytes(out.data(), out.size());
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    void reset() noexcept {
        fsm.reset();
    }
};

struct PyStopAC256 {
    StopAC256 ac;
    StopAC256State st;
    std::string out;
    mutable std::atomic_flag busy_ = ATOMIC_FLAG_INIT;

    void compile(nb::object stops_obj, bool include_stop) {
        try {
            ServingFsmEngine::BusyGuard guard(busy_);
            const std::vector<std::string> stops = py_list_to_utf8_vec(stops_obj, "stops");
            {
                nb::gil_scoped_release release;
                ac.compile(stops);
                st.reset(ac, include_stop);
            }
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::overflow_error& e) {
            raise_sanitized(PyExc_OverflowError, e.what());
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    void reset(bool include_stop) {
        try {
            ServingFsmEngine::BusyGuard guard(busy_);
            st.reset(ac, include_stop);
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    nb::tuple feed(nb::object data_obj) {
        try {
            ServingFsmEngine::BusyGuard guard(busy_);
            const std::string data = py_obj_to_strict_utf8(data_obj, "data");
            out.clear();
            bool stopped = false;
            {
                nb::gil_scoped_release release;
                stopped = st.feed(
                    ac,
                    reinterpret_cast<const uint8_t*>(data.data()),
                    data.size(),
                    [&](const uint8_t* p, size_t n) {
                        out.append(reinterpret_cast<const char*>(p), n);
                    }
                );
            }
            return nb::make_tuple(make_py_bytes(out.data(), out.size()), stopped);
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    nb::tuple flush() {
        try {
            ServingFsmEngine::BusyGuard guard(busy_);
            out.clear();
            bool stopped = false;
            {
                nb::gil_scoped_release release;
                stopped = st.flush([&](const uint8_t* p, size_t n) {
                    out.append(reinterpret_cast<const char*>(p), n);
                });
            }
            return nb::make_tuple(make_py_bytes(out.data(), out.size()), stopped);
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    nb::bytes eq_class_bytes() const {
        ServingFsmEngine::BusyGuard guard(busy_);
        return make_py_bytes(ac.eq_class.data(), ac.eq_class.size());
    }
};

struct PyFlatVocabTable {
    std::shared_ptr<FlatVocabTable> inner;

    PyFlatVocabTable() : inner(std::make_shared<FlatVocabTable>()) {}

    void build_from_raw(
        nb::object tokens_obj,
        nb::object is_special_obj,
        nb::object is_added_obj,
        bool is_byte_level,
        uint32_t added_collision_count
    ) {
        try {
            const std::vector<std::string> tokens = py_list_to_utf8_vec(tokens_obj, "tokens");
            const std::vector<uint8_t> sp = py_list_to_u8_flags(is_special_obj, "is_special");
            const std::vector<uint8_t> ad = py_list_to_u8_flags(is_added_obj, "is_added");
            {
                nb::gil_scoped_release release;
                inner->build_from_raw(tokens, sp, ad, is_byte_level, added_collision_count);
            }
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::overflow_error& e) {
            raise_sanitized(PyExc_OverflowError, e.what());
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    void save_to_bin(nb::object path_obj) const {
        try {
            const std::string path = py_obj_to_strict_utf8(path_obj, "path");
            nb::gil_scoped_release release;
            inner->save_to_bin(path);
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_RuntimeError, e.what());
        }
    }

    void load_from_bin(nb::object path_obj) {
        try {
            const std::string path = py_obj_to_strict_utf8(path_obj, "path");
            nb::gil_scoped_release release;
            inner->load_from_bin(path);
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_RuntimeError, e.what());
        }
    }

    nb::bytes token_bytes(int64_t token_id) const {
        try {
            if (token_id < 0 || static_cast<uint64_t>(token_id) >= inner->token_count()) {
                throw std::out_of_range("token_id out of range");
            }
            const TokenSpan sp = inner->token_span(static_cast<uint32_t>(token_id));
            return make_py_bytes(sp.data, sp.len);
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::out_of_range& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    uint16_t token_flags(int64_t token_id) const {
        try {
            if (token_id < 0 || static_cast<uint64_t>(token_id) >= inner->token_count()) {
                throw std::out_of_range("token_id out of range");
            }
            return inner->meta[static_cast<size_t>(token_id)].flags;
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::out_of_range& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }
};

struct PyServingFsmEngine {
    std::unique_ptr<ServingFsmEngine> inner;
    std::vector<SlotDesc> descs_scratch;
    FastBuf lp_scratch;

    PyServingFsmEngine(const PyFlatVocabTable& vocab, size_t max_slots) : lp_scratch(512u * 1024u) {
        try {
            inner = std::make_unique<ServingFsmEngine>(vocab.inner, max_slots);
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    void init_slot(
        size_t slot_id,
        nb::object resp_id_obj,
        nb::object model_obj,
        int64_t created,
        const SlotConfig& cfg,
        nb::object stops_obj,
        bool include_stop
    ) {
        try {
            const std::string resp_id = py_obj_to_strict_utf8(resp_id_obj, "resp_id");
            const std::string model = py_obj_to_strict_utf8(model_obj, "model");
            const std::vector<std::string> stops = py_list_to_utf8_vec(stops_obj, "stop_strings");
            if (cfg.protocol > kProtoCompletions) {
                throw std::invalid_argument("invalid protocol enum value");
            }
            if (cfg.stop_mode > kRawBeforeThink) {
                throw std::invalid_argument("invalid stop_mode enum value");
            }
            {
                nb::gil_scoped_release release;
                inner->init_slot(slot_id, resp_id, model, created, cfg, stops, include_stop);
            }
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::out_of_range& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    nb::bytes process_token(size_t slot_id, int32_t token_id) {
        try {
            std::string out;
            {
                nb::gil_scoped_release release;
                out = inner->process_token(slot_id, token_id);
            }
            return make_py_bytes(out.data(), out.size());
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::out_of_range& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    nb::tuple process_batch(
        const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>& slot_ids,
        const nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>& tok_offsets,
        const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>& tok_ids
    ) {
        try {
            const size_t n_slots = slot_ids.shape(0);
            if (tok_offsets.shape(0) != n_slots + 1u) {
                throw std::invalid_argument("tok_offsets length must equal len(slot_ids) + 1");
            }
            const size_t n_toks = tok_ids.shape(0);
            const int32_t* s_ptr = slot_ids.data();
            const uint32_t* o_ptr = tok_offsets.data();
            const int32_t* t_ptr = tok_ids.data();
            if (n_slots > 0 && s_ptr == nullptr) {
                throw std::invalid_argument("slot_ids data pointer is null");
            }
            if (o_ptr == nullptr) {
                throw std::invalid_argument("tok_offsets data pointer is null");
            }
            if (n_toks > 0 && t_ptr == nullptr) {
                throw std::invalid_argument("tok_ids data pointer is null");
            }
            {
                nb::gil_scoped_release release;
                inner->process_batch(s_ptr, o_ptr, t_ptr, n_slots, n_toks, descs_scratch);
            }
            nb::bytes wire = make_py_bytes(inner->wire_buf.data, inner->wire_buf.sz);
            nb::bytes descs = make_py_bytes(
                descs_scratch.data(),
                descs_scratch.size() * sizeof(SlotDesc)
            );
            return nb::make_tuple(std::move(wire), std::move(descs));
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::out_of_range& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        } catch (const std::overflow_error& e) {
            raise_sanitized(PyExc_OverflowError, e.what());
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    nb::bytes process_batch_bytes(
        nb::object slot_ids_bytes,
        nb::object tok_offsets_bytes,
        nb::object tok_ids_bytes
    ) {
        try {
            auto extract_strict_bytes = [](nb::handle obj, const char* label) -> std::string_view {
                PyObject* ptr = obj.ptr();
                if (!PyBytes_Check(ptr)) {
                    throw std::invalid_argument(std::string(label) + " must be bytes");
                }
                char* buf = nullptr;
                Py_ssize_t len = 0;
                if (PyBytes_AsStringAndSize(ptr, &buf, &len) != 0) {
                    PyErr_Clear();
                    throw std::invalid_argument(std::string(label) + " invalid bytes object");
                }
                return std::string_view(buf, static_cast<size_t>(len));
            };
            const std::string_view s_raw = extract_strict_bytes(slot_ids_bytes, "slot_ids_bytes");
            const std::string_view o_raw = extract_strict_bytes(tok_offsets_bytes, "tok_offsets_bytes");
            const std::string_view t_raw = extract_strict_bytes(tok_ids_bytes, "tok_ids_bytes");
            if (s_raw.size() % sizeof(int32_t) != 0) {
                throw std::invalid_argument("slot_ids_bytes length not multiple of 4");
            }
            if (o_raw.size() % sizeof(uint32_t) != 0) {
                throw std::invalid_argument("tok_offsets_bytes length not multiple of 4");
            }
            if (t_raw.size() % sizeof(int32_t) != 0) {
                throw std::invalid_argument("tok_ids_bytes length not multiple of 4");
            }
            const size_t n_slots = s_raw.size() / sizeof(int32_t);
            const size_t n_off = o_raw.size() / sizeof(uint32_t);
            const size_t n_toks = t_raw.size() / sizeof(int32_t);
            if (n_off != n_slots + 1u) {
                throw std::invalid_argument("tok_offsets_bytes length mismatch");
            }
            {
                nb::gil_scoped_release release;
                inner->process_batch(
                    reinterpret_cast<const int32_t*>(s_raw.data()),
                    reinterpret_cast<const uint32_t*>(o_raw.data()),
                    reinterpret_cast<const int32_t*>(t_raw.data()),
                    n_slots,
                    n_toks,
                    descs_scratch
                );
            }
            return make_py_bytes(inner->wire_buf.data, inner->wire_buf.sz);
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::out_of_range& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    nb::bytes finish_slot(
        size_t slot_id,
        nb::object finish_reason_obj,
        uint64_t prompt_tokens,
        uint64_t completion_tokens,
        bool include_usage,
        uint64_t cached_tokens
    ) {
        try {
            const std::string fr = py_obj_to_strict_utf8(finish_reason_obj, "finish_reason");
            std::string out;
            {
                nb::gil_scoped_release release;
                out = inner->finish_slot(
                    slot_id,
                    fr,
                    prompt_tokens,
                    completion_tokens,
                    include_usage,
                    cached_tokens
                );
            }
            return make_py_bytes(out.data(), out.size());
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::out_of_range& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    }

    void discard_held_newlines(size_t slot_id) {
        try {
            inner->discard_held_newlines(slot_id);
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        }
    }

    nb::bytes take_py_dsml_fallback(size_t slot_id) {
        try {
            const std::string s = inner->take_py_dsml_fallback(slot_id);
            return make_py_bytes(s.data(), s.size());
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        }
    }

    nb::list take_parsed_calls(size_t slot_id) {
        try {
            const auto calls = inner->take_parsed_calls(slot_id);
            nb::list out;
            for (const auto& c : calls) {
                nb::dict d;
                d["name"] = make_py_bytes(c.name.data(), c.name.size());
                d["bare_name"] = make_py_bytes(c.bare_name.data(), c.bare_name.size());
                d["namespace"] = make_py_bytes(c.ns.data(), c.ns.size());
                d["arguments"] = make_py_bytes(c.arguments_json.data(), c.arguments_json.size());
                d["json_status"] = static_cast<int>(c.json_status);
                out.append(std::move(d));
            }
            return out;
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        }
    }

    uint32_t slot_emitted_tokens(size_t slot_id) const {
        try {
            inner->check_slot(slot_id);
            return inner->slots[slot_id].total_emitted_tokens;
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        }
    }

    uint32_t slot_consumed_tokens(size_t slot_id) const {
        try {
            inner->check_slot(slot_id);
            return inner->slots[slot_id].consumed_tokens;
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        }
    }

    uint32_t slot_reasoning_tokens(size_t slot_id) const {
        try {
            inner->check_slot(slot_id);
            return inner->slots[slot_id].reasoning_tokens;
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        }
    }

    nb::list slot_accepted_token_ids(size_t slot_id) const {
        try {
            inner->check_slot(slot_id);
            nb::list out;
            for (int32_t tid : inner->slots[slot_id].accepted_token_ids) {
                out.append(tid);
            }
            return out;
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        }
    }

    bool slot_stopped(size_t slot_id) const {
        try {
            inner->check_slot(slot_id);
            return inner->slots[slot_id].stopped;
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        }
    }

    int32_t slot_matched_stop_id(size_t slot_id) const {
        try {
            inner->check_slot(slot_id);
            return inner->slots[slot_id].matched_stop_id;
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        }
    }

    uint32_t slot_flags(size_t slot_id) const {
        try {
            inner->check_slot(slot_id);
            return inner->slots[slot_id].desc_flags;
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        }
    }

    nb::bytes slot_prefix(size_t slot_id) const {
        try {
            inner->check_slot(slot_id);
            const auto& p = inner->slots[slot_id].sse_prefix;
            return make_py_bytes(p.data(), p.size());
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_IndexError, e.what());
        }
    }
};

static nb::bytes py_format_top_logprobs_batch(
    const PyFlatVocabTable& vocab,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>& chosen_ids,
    const nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>& chosen_lps,
    const nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>& top_ids,
    const nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>& top_lps,
    bool use_f64,
    bool json_null_nonfinite
) {
    try {
        const size_t n = chosen_ids.shape(0);
        if (chosen_lps.shape(0) != n) {
            throw std::invalid_argument("chosen_lps length mismatch");
        }
        if (top_ids.shape(0) != n || top_lps.shape(0) != n) {
            throw std::invalid_argument("top_ids/top_lps row count mismatch");
        }
        const size_t top_k = top_ids.shape(1);
        if (top_lps.shape(1) != top_k) {
            throw std::invalid_argument("top_lps column count mismatch");
        }
        if (n > 0 && (chosen_ids.data() == nullptr || chosen_lps.data() == nullptr)) {
            throw std::invalid_argument("chosen logprobs data pointer is null");
        }
        if (n > 0 && top_k > 0 && (top_ids.data() == nullptr || top_lps.data() == nullptr)) {
            throw std::invalid_argument("top logprobs data pointer is null");
        }
        if (
            top_k == std::numeric_limits<size_t>::max()
            || n > (std::numeric_limits<size_t>::max() - 64u) / 96u / (top_k + 1u)
        ) {
            throw std::overflow_error("logprobs output reservation overflow");
        }
        thread_local FastBuf buf(512u * 1024u);
        buf.clear();
        buf.reserve_more(n * (top_k + 1u) * 96u + 64u);
        {
            nb::gil_scoped_release release;
            format_top_logprobs_json(
                buf,
                *vocab.inner,
                chosen_ids.data(),
                chosen_lps.data(),
                n,
                top_ids.data(),
                top_lps.data(),
                top_k,
                use_f64,
                json_null_nonfinite
            );
        }
        return make_py_bytes(buf.data, buf.sz);
    } catch (const nb::python_error&) {
        throw;
    } catch (const std::out_of_range& e) {
        raise_sanitized(PyExc_IndexError, e.what());
    } catch (const std::exception& e) {
        raise_sanitized(PyExc_ValueError, e.what());
    }
}

}  // namespace

NB_MODULE(_omlx_serving_fsm, m) {
    m.doc() = "UP7-P2 native C++20/nanobind 3.1.0 serving FSM";

    m.attr("TOKEN_META_SIZE") = sizeof(TokenMeta);
    m.attr("SLOT_DESC_SIZE") = sizeof(SlotDesc);

    m.attr("TOK_PURE_ASCII") = static_cast<uint16_t>(kTokPureAscii);
    m.attr("TOK_JSON_CLEAN") = static_cast<uint16_t>(kTokJsonClean);
    m.attr("TOK_SINGLE_SPACE") = static_cast<uint16_t>(kTokSingleSpace);
    m.attr("TOK_LEADING_SPACE") = static_cast<uint16_t>(kTokLeadingSpace);
    m.attr("TOK_HAS_TRIGGER") = static_cast<uint16_t>(kTokHasTrigger);
    m.attr("TOK_UTF8_COMPLETE") = static_cast<uint16_t>(kTokUtf8Complete);
    m.attr("TOK_IS_SPECIAL") = static_cast<uint16_t>(kTokIsSpecial);
    m.attr("TOK_IS_ADDED") = static_cast<uint16_t>(kTokIsAdded);
    m.attr("TOK_LEN_OVERFLOW") = static_cast<uint16_t>(kTokLenOverflow);

    m.attr("PROTO_OPENAI_CHAT") = static_cast<uint8_t>(kProtoOpenAIChat);
    m.attr("PROTO_ANTHROPIC") = static_cast<uint8_t>(kProtoAnthropic);
    m.attr("PROTO_RESPONSES") = static_cast<uint8_t>(kProtoResponses);
    m.attr("PROTO_COMPLETIONS") = static_cast<uint8_t>(kProtoCompletions);

    m.attr("STOP_MODE_SKIP_LEADING_THINK") = static_cast<uint8_t>(kSkipLeadingThink);
    m.attr("STOP_MODE_RAW_BEFORE_THINK") = static_cast<uint8_t>(kRawBeforeThink);

    m.attr("DESC_STOPPED") = static_cast<uint32_t>(kDescStopped);
    m.attr("DESC_FINISH_STOP") = static_cast<uint32_t>(kDescFinishStop);
    m.attr("DESC_FINISH_LENGTH") = static_cast<uint32_t>(kDescFinishLength);
    m.attr("DESC_FINISH_TOOL_CALLS") = static_cast<uint32_t>(kDescFinishToolCalls);
    m.attr("DESC_NEEDS_PY_DSML_FALLBACK") = static_cast<uint32_t>(kDescNeedsPyDsmlFallback);
    m.attr("DESC_INVALID_TOOL_CALL") = static_cast<uint32_t>(kDescInvalidToolCall);
    m.attr("DESC_FALLBACK_TOOL_FILTER") = static_cast<uint32_t>(kDescFallbackToolFilter);
    m.attr("DESC_HAS_VISIBLE_OUTPUT") = static_cast<uint32_t>(kDescHasVisibleOutput);
    m.attr("DESC_TRUNCATED") = static_cast<uint32_t>(kDescTruncated);

    m.attr("JSON_VALID_OBJECT") = static_cast<int>(JsonStatus::kValidObject);
    m.attr("JSON_VALID") = static_cast<int>(JsonStatus::kValid);
    m.attr("JSON_INVALID") = static_cast<int>(JsonStatus::kInvalid);
    m.attr("JSON_NON_RFC_TOKEN") = static_cast<int>(JsonStatus::kNonRfcToken);

    nb::class_<SlotConfig>(m, "SlotConfig")
        .def(nb::init<>())
        .def_rw("protocol", &SlotConfig::protocol)
        .def_rw("stop_mode", &SlotConfig::stop_mode)
        .def_rw("stop_in_tool_args", &SlotConfig::stop_in_tool_args)
        .def_rw("trim_opening_space", &SlotConfig::trim_opening_space)
        .def_rw("include_chunk_tokens", &SlotConfig::include_chunk_tokens)
        .def_rw("json_null_nonfinite", &SlotConfig::json_null_nonfinite)
        .def_rw("start_in_thinking", &SlotConfig::start_in_thinking)
        .def_rw("leading_only", &SlotConfig::leading_only)
        .def_rw("has_tools", &SlotConfig::has_tools)
        .def_rw("ignore_eos", &SlotConfig::ignore_eos)
        .def_rw("use_dsml", &SlotConfig::use_dsml)
        .def_rw("chunked_http", &SlotConfig::chunked_http)
        .def_rw("record_token_ids", &SlotConfig::record_token_ids)
        .def_rw("fallback_tool_filter", &SlotConfig::fallback_tool_filter);

    nb::class_<PyFlatVocabTable>(m, "FlatVocabTable")
        .def(nb::init<>())
        .def("build_from_raw", &PyFlatVocabTable::build_from_raw)
        .def("save_to_bin", &PyFlatVocabTable::save_to_bin)
        .def("load_from_bin", &PyFlatVocabTable::load_from_bin)
        .def("token_bytes", &PyFlatVocabTable::token_bytes)
        .def("token_flags", &PyFlatVocabTable::token_flags)
        .def_prop_ro("token_count", [](const PyFlatVocabTable& v) { return v.inner->token_count(); })
        .def_prop_ro("added_count", [](const PyFlatVocabTable& v) { return v.inner->added_count; })
        .def_prop_ro("special_count", [](const PyFlatVocabTable& v) { return v.inner->special_count; })
        .def_prop_ro("leading_space_count", [](const PyFlatVocabTable& v) { return v.inner->leading_space_count; })
        .def_prop_ro("single_space_id", [](const PyFlatVocabTable& v) { return v.inner->single_space_id; })
        .def_prop_ro("max_token_bytes", [](const PyFlatVocabTable& v) { return v.inner->max_token_bytes; })
        .def_prop_ro("byte_level_verified", [](const PyFlatVocabTable& v) { return v.inner->byte_level_verified; })
        .def_prop_ro("meta_bytes", [](const PyFlatVocabTable& v) { return v.inner->meta_bytes(); })
        .def_prop_ro("arena_bytes", [](const PyFlatVocabTable& v) { return v.inner->arena_bytes(); });

    nb::class_<PyUtf8StreamFsm>(m, "Utf8StreamFsm")
        .def(nb::init<>())
        .def("feed", &PyUtf8StreamFsm::feed, nb::arg("data"), nb::arg("flags") = 0)
        .def("flush", &PyUtf8StreamFsm::flush)
        .def("reset", &PyUtf8StreamFsm::reset)
        .def_static("is_valid_complete_utf8", [](nb::object data_obj) {
            try {
                const std::string data = py_obj_to_strict_utf8(data_obj, "data");
                return Utf8StreamFsm::is_valid_complete_utf8(
                    reinterpret_cast<const uint8_t*>(data.data()),
                    data.size()
                );
            } catch (const nb::python_error&) {
                throw;
            } catch (const std::exception& e) {
                raise_sanitized(PyExc_ValueError, e.what());
            }
        })
        .def_static("decode_replace", [](nb::object data_obj) {
            try {
                const std::string data = py_obj_to_strict_utf8(data_obj, "data");
                const std::string dec = Utf8StreamFsm::decode_replace(
                    reinterpret_cast<const uint8_t*>(data.data()),
                    data.size()
                );
                return make_py_bytes(dec.data(), dec.size());
            } catch (const nb::python_error&) {
                throw;
            } catch (const std::exception& e) {
                raise_sanitized(PyExc_ValueError, e.what());
            }
        });

    nb::class_<PyStopAC256>(m, "StopAC256")
        .def(nb::init<>())
        .def("compile", &PyStopAC256::compile, nb::arg("stops"), nb::arg("include_stop") = false)
        .def("reset", &PyStopAC256::reset, nb::arg("include_stop") = false)
        .def("feed", &PyStopAC256::feed)
        .def("flush", &PyStopAC256::flush)
        .def("eq_class_bytes", &PyStopAC256::eq_class_bytes)
        .def_prop_ro("stopped", [](const PyStopAC256& s) {
            ServingFsmEngine::BusyGuard guard(s.busy_);
            return s.st.stopped;
        })
        .def_prop_ro("matched_id", [](const PyStopAC256& s) {
            ServingFsmEngine::BusyGuard guard(s.busy_);
            return s.st.best_id;
        })
        .def_prop_ro("num_classes", [](const PyStopAC256& s) {
            ServingFsmEngine::BusyGuard guard(s.busy_);
            return s.ac.num_classes;
        })
        .def_prop_ro("node_count", [](const PyStopAC256& s) {
            ServingFsmEngine::BusyGuard guard(s.busy_);
            return s.ac.nodes.size();
        })
        .def_prop_ro("max_stop_len", [](const PyStopAC256& s) {
            ServingFsmEngine::BusyGuard guard(s.busy_);
            return s.ac.max_stop_len;
        })
        .def_prop_ro("use_u32_go", [](const PyStopAC256& s) {
            ServingFsmEngine::BusyGuard guard(s.busy_);
            return s.ac.use_u32_go;
        })
        .def_prop_ro("table_bytes", [](const PyStopAC256& s) {
            ServingFsmEngine::BusyGuard guard(s.busy_);
            return s.ac.table_bytes();
        });

    nb::class_<PyServingFsmEngine>(m, "ServingFsmEngine")
        .def(nb::init<const PyFlatVocabTable&, size_t>(), nb::arg("vocab"), nb::arg("max_slots"))
        .def(
            "init_slot",
            &PyServingFsmEngine::init_slot,
            nb::arg("slot_id"),
            nb::arg("resp_id"),
            nb::arg("model"),
            nb::arg("created"),
            nb::arg("cfg"),
            nb::arg("stop_strings"),
            nb::arg("include_stop") = false
        )
        .def("process_token", &PyServingFsmEngine::process_token)
        .def("process_batch", &PyServingFsmEngine::process_batch)
        .def("process_batch_bytes", &PyServingFsmEngine::process_batch_bytes)
        .def(
            "finish_slot",
            &PyServingFsmEngine::finish_slot,
            nb::arg("slot_id"),
            nb::arg("finish_reason"),
            nb::arg("prompt_tokens"),
            nb::arg("completion_tokens"),
            nb::arg("include_usage"),
            nb::arg("cached_tokens") = 0
        )
        .def("discard_held_newlines", &PyServingFsmEngine::discard_held_newlines)
        .def("take_py_dsml_fallback", &PyServingFsmEngine::take_py_dsml_fallback)
        .def("take_parsed_calls", &PyServingFsmEngine::take_parsed_calls)
        .def("slot_emitted_tokens", &PyServingFsmEngine::slot_emitted_tokens)
        .def("slot_consumed_tokens", &PyServingFsmEngine::slot_consumed_tokens)
        .def("slot_reasoning_tokens", &PyServingFsmEngine::slot_reasoning_tokens)
        .def("slot_accepted_token_ids", &PyServingFsmEngine::slot_accepted_token_ids)
        .def("slot_stopped", &PyServingFsmEngine::slot_stopped)
        .def("slot_matched_stop_id", &PyServingFsmEngine::slot_matched_stop_id)
        .def("slot_flags", &PyServingFsmEngine::slot_flags)
        .def("slot_prefix", &PyServingFsmEngine::slot_prefix);

    m.def("sanitize_ascii_error", [](nb::object data_obj) {
        try {
            if (PyBytes_Check(data_obj.ptr())) {
                char* buf = nullptr;
                Py_ssize_t len = 0;
                if (PyBytes_AsStringAndSize(data_obj.ptr(), &buf, &len) != 0) {
                    PyErr_Clear();
                    return std::string("<invalid-bytes>");
                }
                return sanitize_ascii_error(std::string_view(buf, static_cast<size_t>(len)));
            }
            const std::string s = py_obj_to_strict_utf8(data_obj, "msg");
            return sanitize_ascii_error(s);
        } catch (const std::exception& e) {
            return sanitize_ascii_error(e.what());
        }
    });

    m.def("validate_rfc8259_json", [](nb::object data_obj) {
        try {
            const std::string s = py_obj_to_strict_utf8(data_obj, "json");
            return static_cast<int>(validate_rfc8259_json(s));
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    });

    m.def("parse_dsml_calls", [](nb::object inner_obj) {
        try {
            const std::string s = py_obj_to_strict_utf8(inner_obj, "inner");
            DsmlParseResult pr;
            {
                nb::gil_scoped_release release;
                pr = parse_dsml_calls(s);
            }
            nb::list calls;
            for (const auto& c : pr.calls) {
                nb::dict d;
                d["name"] = make_py_bytes(c.name.data(), c.name.size());
                d["bare_name"] = make_py_bytes(c.bare_name.data(), c.bare_name.size());
                d["namespace"] = make_py_bytes(c.ns.data(), c.ns.size());
                d["arguments"] = make_py_bytes(c.arguments_json.data(), c.arguments_json.size());
                d["json_status"] = static_cast<int>(c.json_status);
                d["needs_py_fallback"] = c.needs_py_fallback;
                calls.append(std::move(d));
            }
            return nb::make_tuple(
                pr.ok,
                pr.needs_py_fallback,
                sanitize_ascii_error(pr.error),
                std::move(calls)
            );
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    });

    m.def("parse_dsml_document", [](nb::object doc_obj) {
        try {
            const std::string doc = py_obj_to_strict_utf8(doc_obj, "doc");
            std::vector<DsmlDocumentCall> calls_vec;
            size_t valid_count = 0;
            {
                nb::gil_scoped_release release;
                valid_count = parse_dsml_document(doc, calls_vec);
            }
            nb::list calls;
            for (const auto& c : calls_vec) {
                nb::dict d;
                d["name"] = make_py_bytes(c.name.data(), c.name.size());
                d["param_name"] = make_py_bytes(c.param_name.data(), c.param_name.size());
                d["value"] = make_py_bytes(c.value.data(), c.value.size());
                d["is_string"] = c.is_string;
                d["json_status"] = static_cast<int>(c.json_status);
                calls.append(std::move(d));
            }
            return nb::make_tuple(valid_count, std::move(calls));
        } catch (const nb::python_error&) {
            throw;
        } catch (const std::exception& e) {
            raise_sanitized(PyExc_ValueError, e.what());
        }
    });

    m.def(
        "format_top_logprobs_batch",
        &py_format_top_logprobs_batch,
        nb::arg("vocab"),
        nb::arg("chosen_ids"),
        nb::arg("chosen_lps"),
        nb::arg("top_ids"),
        nb::arg("top_lps"),
        nb::arg("use_f64") = true,
        nb::arg("json_null_nonfinite") = true
    );

    m.def(
        "build_sse_prefix",
        [](nb::object resp_id_obj, nb::object model_obj, int64_t created, uint8_t protocol) {
            try {
                const std::string rid = py_obj_to_strict_utf8(resp_id_obj, "resp_id");
                const std::string mdl = py_obj_to_strict_utf8(model_obj, "model");
                const std::string p = build_sse_prefix(rid, mdl, created, protocol);
                return make_py_bytes(p.data(), p.size());
            } catch (const nb::python_error&) {
                throw;
            } catch (const std::exception& e) {
                raise_sanitized(PyExc_ValueError, e.what());
            }
        }
    );
}
