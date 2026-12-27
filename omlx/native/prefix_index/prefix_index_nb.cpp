// SPDX-License-Identifier: Apache-2.0
// nanobind 3.1.0 bindings for omlx/native/prefix_index (Campaign UP-7 UP7-P6).
// Safety rules (nanobind 3.1.0 without #1455):
//   - Shape, bounds, and byte-length checks happen BEFORE nb::gil_scoped_release.
//   - Return binary digests/payloads via PyBytes_FromStringAndSize.
//   - Sanitize any C++ error message to pure ASCII before raising Python exceptions.

#include "prefix_index.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <stdexcept>

namespace nb = nanobind;
using namespace omlx::prefix_index;

namespace {

std::string sanitize_ascii(const std::string& msg) {
    std::string out;
    out.reserve(msg.size());
    for (unsigned char c : msg) {
        out.push_back((c >= 0x20u && c <= 0x7Eu) ? static_cast<char>(c) : '?');
    }
    return out;
}

nb::bytes make_bytes(const uint8_t* ptr, size_t len) {
    PyObject* obj = PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(ptr),
        static_cast<Py_ssize_t>(len));
    if (obj == nullptr) {
        throw nb::python_error();
    }
    return nb::steal<nb::bytes>(obj);
}

Digest256 bytes_to_digest256(const nb::bytes& b, const char* field_name) {
    Digest256 d{};
    const size_t n = b.size();
    if (n == 0u) {
        return d;
    }
    if (n != kSha256Bytes) {
        throw std::invalid_argument(std::string(field_name) + " must be 0 or 32 bytes");
    }
    std::memcpy(d.data(), b.c_str(), kSha256Bytes);
    return d;
}

HashV2Context parse_ctx_dict(const nb::dict& d) {
    HashV2Context ctx{};
    if (d.contains("domain_sep")) ctx.domain_sep = nb::cast<std::string>(d["domain_sep"]);
    if (d.contains("flags")) ctx.flags = nb::cast<uint16_t>(d["flags"]);
    if (d.contains("tenant_id")) ctx.tenant_id = nb::cast<std::string>(d["tenant_id"]);
    if (d.contains("model_name")) ctx.model_name = nb::cast<std::string>(d["model_name"]);
    if (d.contains("model_revision")) ctx.model_revision = nb::cast<std::string>(d["model_revision"]);
    if (d.contains("weight_fingerprint")) {
        ctx.weight_fingerprint = bytes_to_digest256(nb::cast<nb::bytes>(d["weight_fingerprint"]), "weight_fingerprint");
    }
    if (d.contains("tokenizer_sha256")) {
        ctx.tokenizer_sha256 = bytes_to_digest256(nb::cast<nb::bytes>(d["tokenizer_sha256"]), "tokenizer_sha256");
    }
    if (d.contains("kv_quant_format")) ctx.kv_quant_format = nb::cast<std::string>(d["kv_quant_format"]);
    if (d.contains("numerics")) ctx.numerics = nb::cast<std::string>(d["numerics"]);
    if (d.contains("lora_sig")) ctx.lora_sig = nb::cast<std::string>(d["lora_sig"]);
    if (d.contains("cache_layout_id")) ctx.cache_layout_id = nb::cast<std::string>(d["cache_layout_id"]);
    if (d.contains("rope_theta")) ctx.rope.rope_theta = nb::cast<double>(d["rope_theta"]);
    if (d.contains("compress_rope_theta")) ctx.rope.compress_rope_theta = nb::cast<double>(d["compress_rope_theta"]);
    if (d.contains("original_seq_len")) ctx.rope.original_seq_len = nb::cast<uint32_t>(d["original_seq_len"]);
    if (d.contains("rope_factor")) ctx.rope.rope_factor = nb::cast<double>(d["rope_factor"]);
    if (d.contains("beta_fast")) ctx.rope.beta_fast = nb::cast<double>(d["beta_fast"]);
    if (d.contains("beta_slow")) ctx.rope.beta_slow = nb::cast<double>(d["beta_slow"]);
    if (d.contains("max_seq_len")) ctx.rope.max_seq_len = nb::cast<uint32_t>(d["max_seq_len"]);
    if (d.contains("swa_window_size")) ctx.swa_window_size = nb::cast<uint32_t>(d["swa_window_size"]);
    if (d.contains("block_size")) ctx.block_size = nb::cast<uint32_t>(d["block_size"]);
    if (d.contains("has_image_mask")) ctx.has_image_mask = nb::cast<bool>(d["has_image_mask"]);
    if (d.contains("vision_feature_hash")) {
        ctx.vision_feature_hash = bytes_to_digest256(nb::cast<nb::bytes>(d["vision_feature_hash"]), "vision_feature_hash");
    }
    if (d.contains("image_mask_digest")) {
        ctx.image_mask_digest = bytes_to_digest256(nb::cast<nb::bytes>(d["image_mask_digest"]), "image_mask_digest");
    }
    if (d.contains("quant_mode")) ctx.quant_mode = nb::cast<std::string>(d["quant_mode"]);
    return ctx;
}

std::vector<ExtraKeyRange> parse_extra_key_ranges(const nb::list& raw_ranges) {
    std::vector<ExtraKeyRange> ranges;
    ranges.reserve(raw_ranges.size());
    for (nb::handle item : raw_ranges) {
        nb::tuple tup = nb::cast<nb::tuple>(item);
        if (tup.size() != 2u) {
            throw std::invalid_argument("each extra_key_range must be a (start, bytes) tuple");
        }
        ExtraKeyRange r{};
        r.start = nb::cast<uint32_t>(tup[0]);
        nb::bytes kb = nb::cast<nb::bytes>(tup[1]);
        r.canonical_keys_bytes.assign(
            reinterpret_cast<const uint8_t*>(kb.c_str()),
            reinterpret_cast<const uint8_t*>(kb.c_str()) + kb.size());
        ranges.push_back(std::move(r));
    }
    return ranges;
}

} // namespace

NB_MODULE(_omlx_prefix_index, m) {
    m.doc() = "Campaign UP-7 UP7-P6 native C++20 HashVersion=2, TokenSlab, SeqLock/HP PrefixIndex, Undo & Pin Accountant";

    m.attr("HASH_VERSION_V2") = kHashVersionV2;
    m.attr("PREFIX_SHARDS") = kPrefixShards;
    m.attr("V41_EXACT_UNDO_MAGIC") = kV41ExactUndoMagic;
    m.attr("V41_WIN_RING_SNAP_MAGIC") = kV41WinRingSnapMagic;
    m.attr("V41_MAX_LOGICAL_UNDO_BYTES") = kV41MaxLogicalUndoBytes;

    m.def("sha256_bytes", [](const nb::bytes& data) {
        Digest256 d{};
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(data.c_str());
        const size_t len = data.size();
        {
            nb::gil_scoped_release release;
            d = sha256_bytes(ptr, len);
        }
        return make_bytes(d.data(), d.size());
    }, nb::arg("data"));

    m.def("crc32c", [](const nb::bytes& data, uint32_t seed) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(data.c_str());
        const size_t len = data.size();
        nb::gil_scoped_release release;
        return crc32c(ptr, len, seed);
    }, nb::arg("data"), nb::arg("seed") = 0u);

    m.def("encode_hash_v2_tlv", [](
        const nb::dict& ctx_dict,
        const nb::bytes& parent_hash,
        const std::vector<uint32_t>& token_ids,
        const nb::list& extra_key_ranges) {
        try {
            HashV2Context ctx = parse_ctx_dict(ctx_dict);
            std::vector<ExtraKeyRange> ranges = parse_extra_key_ranges(extra_key_ranges);
            const uint8_t* p_ptr = reinterpret_cast<const uint8_t*>(parent_hash.c_str());
            const size_t p_len = parent_hash.size();
            std::vector<uint8_t> tlv;
            {
                nb::gil_scoped_release release;
                tlv = encode_hash_v2_tlv(ctx, p_ptr, p_len, token_ids.data(), token_ids.size(), ranges);
            }
            return make_bytes(tlv.data(), tlv.size());
        } catch (const std::exception& e) {
            throw std::invalid_argument(sanitize_ascii(e.what()));
        }
    }, nb::arg("ctx"), nb::arg("parent_hash"), nb::arg("token_ids"), nb::arg("extra_key_ranges"));

    m.def("compute_hash_v2", [](
        const nb::dict& ctx_dict,
        const nb::bytes& parent_hash,
        const std::vector<uint32_t>& token_ids,
        const nb::list& extra_key_ranges) {
        try {
            HashV2Context ctx = parse_ctx_dict(ctx_dict);
            std::vector<ExtraKeyRange> ranges = parse_extra_key_ranges(extra_key_ranges);
            const uint8_t* p_ptr = reinterpret_cast<const uint8_t*>(parent_hash.c_str());
            const size_t p_len = parent_hash.size();
            Digest256 d{};
            {
                nb::gil_scoped_release release;
                d = compute_hash_v2(ctx, p_ptr, p_len, token_ids.data(), token_ids.size(), ranges);
            }
            return make_bytes(d.data(), d.size());
        } catch (const std::exception& e) {
            throw std::invalid_argument(sanitize_ascii(e.what()));
        }
    }, nb::arg("ctx"), nb::arg("parent_hash"), nb::arg("token_ids"), nb::arg("extra_key_ranges"));

    m.def("compute_exact_undo_plan", [](uint32_t n, uint32_t block_size) {
        const ExactUndoPlan p = compute_exact_undo_plan(n, block_size);
        nb::dict out;
        out["valid"] = p.valid;
        out["n"] = p.n;
        out["tip"] = p.tip;
        out["tip_is_odd"] = p.tip_is_odd;
        out["tip_win_len"] = p.tip_win_len;
        out["partials_bytes"] = p.partials_bytes;
        out["evicted_bytes"] = p.evicted_bytes;
        out["evicted_abs_pos"] = p.evicted_abs_pos;
        out["evicted_ring_slot"] = p.evicted_ring_slot;
        out["logical_undo_bytes"] = p.logical_undo_bytes;
        out["wire_total_bytes"] = p.wire_total_bytes;
        out["r2_rows"] = p.r2_rows;
        out["r1_rows"] = p.r1_rows;
        out["trailing_r2_page"] = p.trailing_r2_page;
        out["trailing_r1_page"] = p.trailing_r1_page;
        out["needs_partial_cow"] = p.needs_partial_cow;
        out["is_vllm69253_boundary"] = p.is_vllm69253_boundary;
        return out;
    }, nb::arg("n"), nb::arg("block_size") = 8192u);

    m.def("encode_exact_undo_nm1", [](
        uint32_t source_n,
        const std::vector<int64_t>& engram_hist_nm1,
        const nb::bytes& evicted_row,
        const nb::bytes& odd_partials) {
        if (engram_hist_nm1.size() != 3u) {
            throw std::invalid_argument("engram_hist_nm1 must have length 3");
        }
        try {
            std::array<int64_t, 3> eh{engram_hist_nm1[0], engram_hist_nm1[1], engram_hist_nm1[2]};
            const uint8_t* ev_ptr = reinterpret_cast<const uint8_t*>(evicted_row.c_str());
            const size_t ev_len = evicted_row.size();
            const uint8_t* pt_ptr = reinterpret_cast<const uint8_t*>(odd_partials.c_str());
            const size_t pt_len = odd_partials.size();
            std::vector<uint8_t> encoded;
            {
                nb::gil_scoped_release release;
                encoded = encode_exact_undo_nm1(source_n, eh, ev_ptr, ev_len, pt_ptr, pt_len);
            }
            return make_bytes(encoded.data(), encoded.size());
        } catch (const std::exception& e) {
            throw std::invalid_argument(sanitize_ascii(e.what()));
        }
    }, nb::arg("source_n"), nb::arg("engram_hist_nm1"), nb::arg("evicted_row"), nb::arg("odd_partials"));

    m.def("decode_and_verify_exact_undo_nm1", [](const nb::bytes& buf) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(buf.c_str());
        const size_t len = buf.size();
        DecodedExactUndo dec;
        {
            nb::gil_scoped_release release;
            dec = decode_and_verify_exact_undo_nm1(ptr, len);
        }
        nb::dict out;
        out["ok"] = dec.ok;
        out["error"] = sanitize_ascii(dec.error);
        if (dec.ok) {
            out["source_token_count"] = dec.header.source_token_count;
            out["target_token_count"] = dec.header.target_token_count;
            out["evicted_abs_pos"] = dec.header.evicted_abs_pos;
            out["evicted_ring_slot"] = dec.header.evicted_ring_slot;
            nb::list eh;
            for (int i = 0; i < 3; ++i) {
                eh.append(dec.header.engram_hist_nm1[i]);
            }
            out["engram_hist_nm1"] = eh;
            out["payload_bytes"] = dec.header.payload_bytes;
            out["evicted_row"] = make_bytes(dec.evicted_row_bytes.data(), dec.evicted_row_bytes.size());
            out["odd_partials"] = make_bytes(dec.odd_partials_bytes.data(), dec.odd_partials_bytes.size());
        }
        return out;
    }, nb::arg("buf"));

    m.def("compute_slab_capacity_spec", [](uint32_t slabs) {
        const SlabCapacitySpec s = compute_slab_capacity_spec(slabs);
        nb::dict out;
        out["slabs"] = s.slabs;
        out["total_pages"] = s.total_pages;
        out["total_gib"] = s.total_gib;
        out["wm90_pages"] = s.wm90_pages;
        out["wm90_max_1m"] = s.wm90_max_1m;
        out["unified85_pages"] = s.unified85_pages;
        out["unified85_max_1m"] = s.unified85_max_1m;
        out["post_frozen_pages"] = s.post_frozen_pages;
        out["post_frozen_max_1m"] = s.post_frozen_max_1m;
        out["min_cow_pct_for_32x1m"] = s.min_cow_pct_for_32x1m;
        return out;
    }, nb::arg("slabs"));

    nb::class_<TokenSlab>(m, "TokenSlab")
        .def(nb::init<uint64_t, uint64_t, uint32_t>(),
             nb::arg("slab_id"), nb::arg("slab_gen"), nb::arg("capacity_tokens"))
        .def_prop_ro("slab_id", &TokenSlab::slab_id)
        .def_prop_ro("slab_gen", &TokenSlab::slab_gen)
        .def_prop_ro("capacity", &TokenSlab::capacity)
        .def_prop_ro("sealed_len", &TokenSlab::sealed_len)
        .def("append_tokens", [](TokenSlab& self, const std::vector<uint32_t>& tokens) {
            nb::gil_scoped_release release;
            return self.append_tokens(tokens.data(), tokens.size());
        }, nb::arg("tokens"))
        .def("copy_range", [](const TokenSlab& self, uint32_t offset, uint32_t count) {
            std::vector<uint32_t> out(count);
            bool ok = false;
            {
                nb::gil_scoped_release release;
                ok = self.copy_range(offset, count, out.data());
            }
            if (!ok) {
                throw std::out_of_range("TokenSlab range out of sealed bounds");
            }
            return out;
        }, nb::arg("offset"), nb::arg("count"))
        .def("equals_prefix", [](const TokenSlab& self, const std::vector<uint32_t>& other) {
            if (other.size() > std::numeric_limits<uint32_t>::max()) {
                return false;
            }
            nb::gil_scoped_release release;
            return self.equals_prefix(other.data(), static_cast<uint32_t>(other.size()));
        }, nb::arg("other"))
        .def("allocated_bytes", &TokenSlab::allocated_bytes);

    nb::class_<SessionHashCursorCache>(m, "SessionHashCursorCache")
        .def(nb::init<size_t, size_t, uint64_t>(),
             nb::arg("max_ram_bytes") = 1024ULL * 1024ULL * 1024ULL,
             nb::arg("max_entries") = 1024u,
             nb::arg("ttl_ns") = 300ULL * 1000000000ULL)
        .def("advance_from_slab", [](
            SessionHashCursorCache& self,
            const std::string& session_id,
            const std::shared_ptr<TokenSlab>& slab,
            const nb::dict& ctx_dict,
            uint32_t token_count,
            const nb::list& extra_key_ranges,
            uint64_t now_ns) {
            try {
                HashV2Context ctx = parse_ctx_dict(ctx_dict);
                std::vector<ExtraKeyRange> ranges = parse_extra_key_ranges(extra_key_ranges);
                CursorAdvanceResult r;
                {
                    nb::gil_scoped_release release;
                    r = self.advance_from_slab(session_id, slab, ctx, token_count, ranges, now_ns);
                }
                nb::dict out;
                out["hit_kind"] = (r.hit_kind == CursorHitKind::kSlabLineageHit)
                                      ? "slab_lineage_hit"
                                      : (r.hit_kind == CursorHitKind::kMemcmpReuseHit)
                                            ? "memcmp_reuse_hit"
                                            : "cold_miss";
                out["reused_tokens"] = r.reused_tokens;
                out["hashed_tokens"] = r.hashed_tokens;
                out["did_memcmp"] = r.did_memcmp;
                nb::list hashes;
                for (const auto& h : r.block_hashes) {
                    hashes.append(make_bytes(h.data(), h.size()));
                }
                out["block_hashes"] = hashes;
                return out;
            } catch (const std::exception& e) {
                throw std::invalid_argument(sanitize_ascii(e.what()));
            }
        }, nb::arg("session_id"), nb::arg("slab"), nb::arg("ctx"), nb::arg("token_count"),
           nb::arg("extra_key_ranges"), nb::arg("now_ns"))
        .def("advance_from_tokens", [](
            SessionHashCursorCache& self,
            const std::string& session_id,
            const std::vector<uint32_t>& tokens,
            const nb::dict& ctx_dict,
            const nb::list& extra_key_ranges,
            uint64_t now_ns) {
            try {
                HashV2Context ctx = parse_ctx_dict(ctx_dict);
                std::vector<ExtraKeyRange> ranges = parse_extra_key_ranges(extra_key_ranges);
                CursorAdvanceResult r;
                {
                    nb::gil_scoped_release release;
                    r = self.advance_from_tokens(session_id, tokens.data(), tokens.size(), ctx, ranges, now_ns);
                }
                nb::dict out;
                out["hit_kind"] = (r.hit_kind == CursorHitKind::kSlabLineageHit)
                                      ? "slab_lineage_hit"
                                      : (r.hit_kind == CursorHitKind::kMemcmpReuseHit)
                                            ? "memcmp_reuse_hit"
                                            : "cold_miss";
                out["reused_tokens"] = r.reused_tokens;
                out["hashed_tokens"] = r.hashed_tokens;
                out["did_memcmp"] = r.did_memcmp;
                nb::list hashes;
                for (const auto& h : r.block_hashes) {
                    hashes.append(make_bytes(h.data(), h.size()));
                }
                out["block_hashes"] = hashes;
                return out;
            } catch (const std::exception& e) {
                throw std::invalid_argument(sanitize_ascii(e.what()));
            }
        }, nb::arg("session_id"), nb::arg("tokens"), nb::arg("ctx"),
           nb::arg("extra_key_ranges"), nb::arg("now_ns"))
        .def("truncate_to_tokens", &SessionHashCursorCache::truncate_to_tokens,
             nb::arg("session_id"), nb::arg("kept_tokens"), nb::arg("block_size"))
        .def("publish_committed", [](
            SessionHashCursorCache& self,
            const std::string& session_id,
            int64_t committed_slot_pos,
            uint32_t block_size) {
            auto hs = self.publish_committed(session_id, committed_slot_pos, block_size);
            nb::list out;
            for (const auto& h : hs) {
                out.append(make_bytes(h.data(), h.size()));
            }
            return out;
        }, nb::arg("session_id"), nb::arg("committed_slot_pos"), nb::arg("block_size"))
        .def("remove_session", &SessionHashCursorCache::remove_session, nb::arg("session_id"))
        .def("evict_expired", &SessionHashCursorCache::evict_expired, nb::arg("now_ns"))
        .def("clear", &SessionHashCursorCache::clear)
        .def("stats", [](const SessionHashCursorCache& self) {
            const CursorCacheStats s = self.stats();
            nb::dict out;
            out["slab_lineage_hits"] = s.slab_lineage_hits;
            out["memcmp_reuse_hits"] = s.memcmp_reuse_hits;
            out["cold_misses"] = s.cold_misses;
            out["evictions"] = s.evictions;
            out["truncations"] = s.truncations;
            out["entry_count"] = s.entry_count;
            out["bytes_used"] = s.bytes_used;
            out["max_ram_bytes"] = s.max_ram_bytes;
            out["max_entries"] = s.max_entries;
            out["ttl_ns"] = s.ttl_ns;
            return out;
        });

    nb::class_<PrefixIndex>(m, "PrefixIndex")
        .def(nb::init<>())
        .def_static("shard_for_hash", [](const nb::bytes& h) {
            return PrefixIndex::shard_for_hash(bytes_to_digest256(h, "block_hash"));
        }, nb::arg("block_hash"))
        .def("lookup", [](const PrefixIndex& self, const nb::bytes& h) {
            Digest256 d = bytes_to_digest256(h, "block_hash");
            PrefixLookupResult r;
            {
                nb::gil_scoped_release release;
                r = self.lookup(d);
            }
            if (!r.found) {
                return nb::object(nb::none());
            }
            nb::dict out;
            out["handle"] = r.handle;
            out["parent_handle"] = r.parent_handle;
            out["block_id"] = r.block_id;
            out["token_count"] = r.token_count;
            out["prefix_len"] = r.prefix_len;
            out["ref_count"] = r.ref_count;
            out["child_count"] = r.child_count;
            out["gen"] = r.gen;
            out["flags"] = r.flags;
            return nb::object(out);
        }, nb::arg("block_hash"))
        .def("insert", [](
            PrefixIndex& self,
            const nb::bytes& h,
            uint64_t parent_handle,
            uint32_t block_id,
            uint32_t token_count,
            uint32_t prefix_len,
            uint64_t byte_size,
            uint8_t flags,
            uint64_t now_ns) {
            Digest256 d = bytes_to_digest256(h, "block_hash");
            nb::gil_scoped_release release;
            return self.insert(d, parent_handle, block_id, token_count, prefix_len, byte_size, flags, now_ns);
        }, nb::arg("block_hash"), nb::arg("parent_handle"), nb::arg("block_id"),
           nb::arg("token_count"), nb::arg("prefix_len"), nb::arg("byte_size"),
           nb::arg("flags") = kNodeFlagCommitted, nb::arg("now_ns") = 0ULL)
        .def("touch", [](PrefixIndex& self, const nb::bytes& h, uint64_t now_ns) {
            return self.touch(bytes_to_digest256(h, "block_hash"), now_ns);
        }, nb::arg("block_hash"), nb::arg("now_ns") = 0ULL)
        .def("set_ref_count", [](PrefixIndex& self, const nb::bytes& h, uint32_t ref_count) {
            return self.set_ref_count(bytes_to_digest256(h, "block_hash"), ref_count);
        }, nb::arg("block_hash"), nb::arg("ref_count"))
        .def("set_pinned", [](PrefixIndex& self, const nb::bytes& h, bool pinned) {
            return self.set_pinned(bytes_to_digest256(h, "block_hash"), pinned);
        }, nb::arg("block_hash"), nb::arg("pinned"))
        .def("remove_leaf", [](PrefixIndex& self, const nb::bytes& h) {
            return self.remove_leaf(bytes_to_digest256(h, "block_hash"));
        }, nb::arg("block_hash"))
        .def("remove_force", [](PrefixIndex& self, const nb::bytes& h) {
            return self.remove_force(bytes_to_digest256(h, "block_hash"));
        }, nb::arg("block_hash"))
        .def("pop_leaf_eviction_candidate", [](PrefixIndex& self) -> nb::object {
            auto v = self.pop_leaf_eviction_candidate();
            if (!v.has_value()) {
                return nb::none();
            }
            return make_bytes(v->data(), v->size());
        })
        .def("clear", &PrefixIndex::clear)
        .def("stats", [](const PrefixIndex& self) {
            const PrefixIndexStats s = self.stats();
            nb::dict out;
            out["live_nodes"] = s.live_nodes;
            out["leaf_evictable_count"] = s.leaf_evictable_count;
            out["pool_allocated_slots"] = s.pool_allocated_slots;
            out["lookups"] = s.lookups;
            out["hits"] = s.hits;
            out["inserts"] = s.inserts;
            out["evictions"] = s.evictions;
            out["hp_reclaimed_tables"] = s.hp_reclaimed_tables;
            out["hp_pending_tables"] = s.hp_pending_tables;
            return out;
        });

    nb::class_<UnifiedPinAccountant>(m, "UnifiedPinAccountant")
        .def(nb::init<uint32_t, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t>(),
             nb::arg("max_slabs") = 5u,
             nb::arg("staging_quota_pages") = kFrozenCommittingPages,
             nb::arg("max_prefetch_head_reqs") = 2u,
             nb::arg("max_head_skips") = 4u,
             nb::arg("reserve_after_ns") = 50ULL * 1000000ULL,
             nb::arg("max_defer_ns") = 5000ULL * 1000000ULL)
        .def("set_max_slabs", &UnifiedPinAccountant::set_max_slabs, nb::arg("max_slabs"))
        .def("reserve_staging", &UnifiedPinAccountant::reserve_staging, nb::arg("pages"))
        .def("release_staging", &UnifiedPinAccountant::release_staging, nb::arg("pages"))
        .def("reserve_resident", &UnifiedPinAccountant::reserve_resident, nb::arg("pages"))
        .def("release_resident", &UnifiedPinAccountant::release_resident, nb::arg("pages"))
        .def("whole_request_fits", &UnifiedPinAccountant::whole_request_fits, nb::arg("request_pages"))
        .def("allow_wait_prefetch", &UnifiedPinAccountant::allow_wait_prefetch,
             nb::arg("wait_index"), nb::arg("request_pages"))
        .def("evaluate_head", [](
            UnifiedPinAccountant& self,
            uint64_t head_req_id,
            uint32_t head_need_pages,
            uint64_t wait_elapsed_ns,
            bool has_preemptible_victim) {
            const auto d = self.evaluate_head(head_req_id, head_need_pages, wait_elapsed_ns, has_preemptible_victim);
            nb::dict out;
            out["allow_admit"] = d.allow_admit;
            out["should_preempt_victim"] = d.should_preempt_victim;
            out["shed_head"] = d.shed_head;
            out["deficit_pages"] = d.deficit_pages;
            out["reason"] = d.reason;
            return out;
        }, nb::arg("head_req_id"), nb::arg("head_need_pages"),
           nb::arg("wait_elapsed_ns"), nb::arg("has_preemptible_victim"))
        .def("allow_backfill", &UnifiedPinAccountant::allow_backfill, nb::arg("backfill_need_pages"))
        .def("clear_head_reservation", &UnifiedPinAccountant::clear_head_reservation, nb::arg("req_id"))
        .def("snapshot", [](const UnifiedPinAccountant& self) {
            const auto s = self.snapshot();
            nb::dict out;
            out["max_slabs"] = s.max_slabs;
            out["total_pages"] = s.total_pages;
            out["unified_cap_pages"] = s.unified_cap_pages;
            out["staging_quota_pages"] = s.staging_quota_pages;
            out["resident_quota_pages"] = s.resident_quota_pages;
            out["staging_used_pages"] = s.staging_used_pages;
            out["resident_used_pages"] = s.resident_used_pages;
            out["head_deficit_reserved_pages"] = s.head_deficit_reserved_pages;
            out["head_skip_count"] = s.head_skip_count;
            out["head_req_id"] = s.head_req_id;
            out["head_reservation_active"] = s.head_reservation_active;
            out["max_prefetch_head_reqs"] = s.max_prefetch_head_reqs;
            return out;
        });
}
