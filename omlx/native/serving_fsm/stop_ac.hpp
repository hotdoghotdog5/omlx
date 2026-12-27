// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

namespace omlx::serving_fsm {

struct StopACConfig {
    std::array<uint8_t, 256> eq_class{};  // bijective on stop bytes; class 0="other" iff distinct<=255
    uint32_t num_classes = 1;             // 1..256 (256 iff distinct==256)
    uint32_t num_nodes = 0;               // 0 if empty; checked < UINT32_MAX
    uint32_t max_stop_len = 0;            // ring-buffer capacity bound
    bool use_u32_go = false;              // false iff num_nodes <= 65534
    bool include_stop = false;
};

// L1D-resident collision-free StopAC256 with dynamic-width flat go[] (u16 <= 65534, u32 above).
struct StopAC256 {
    static constexpr uint32_t kU16MaxNodes = 65534u;

    struct NodeMeta {
        uint32_t fail = 0;
        uint32_t depth = 0;
        uint32_t match_len = 0;
        uint32_t proper_depth = 0;
        int32_t match_id = -1;
        uint8_t has_trie_child = 0;
    };

    std::array<uint8_t, 256> eq_class{};
    uint32_t num_classes = 1;
    std::vector<uint16_t> go16;
    std::vector<uint32_t> go32;
    std::vector<NodeMeta> nodes;
    std::vector<std::string> patterns;
    uint32_t max_stop_len = 0;
    bool use_u32_go = false;
    bool empty = true;

    void compile(const std::vector<std::string>& raw_stops) {
        patterns.clear();
        nodes.clear();
        go16.clear();
        go32.clear();
        eq_class.fill(0);
        num_classes = 1;
        max_stop_len = 0;
        use_u32_go = false;

        // Obligation O1: filter empty strings explicitly.
        size_t total_len_bound = 1;
        for (const auto& s : raw_stops) {
            if (!s.empty()) {
                if (s.size() > std::numeric_limits<uint32_t>::max()) {
                    throw std::overflow_error("stop pattern exceeds uint32_t length");
                }
                patterns.push_back(s);
                if (s.size() > max_stop_len) {
                    max_stop_len = static_cast<uint32_t>(s.size());
                }
                if (total_len_bound < static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                    total_len_bound += std::min(
                        s.size(),
                        static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - total_len_bound
                    );
                }
            }
        }
        empty = patterns.empty();
        if (empty) {
            return;
        }

        // Obligation O2: bijective eq_class[256]; class 0 reserved for "other" iff distinct <= 255.
        std::array<bool, 256> seen{};
        uint32_t distinct = 0;
        for (const auto& s : patterns) {
            for (unsigned char c : s) {
                if (!seen[c]) {
                    seen[c] = true;
                    ++distinct;
                }
            }
        }
        if (distinct == 256u) {
            num_classes = 256u;
            for (uint32_t c = 0; c < 256u; ++c) {
                eq_class[c] = static_cast<uint8_t>(c);
            }
        } else {
            num_classes = 1u + distinct;
            uint8_t next_cls = 1u;
            for (uint32_t c = 0; c < 256u; ++c) {
                if (seen[c]) {
                    eq_class[c] = next_cls++;
                }
            }
        }

        // Build trie over uint32_t node indices first, then pack into u16 iff nodes <= 65534.
        std::vector<uint32_t> tmp_go;
        tmp_go.reserve(std::min<size_t>(total_len_bound, 4096u) * num_classes);
        nodes.reserve(std::min<size_t>(total_len_bound, 4096u));

        auto add_node = [&](uint32_t depth) -> uint32_t {
            if (nodes.size() >= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                throw std::overflow_error("StopAC256 node count exceeds uint32_t");
            }
            const uint32_t id = static_cast<uint32_t>(nodes.size());
            nodes.push_back(NodeMeta{0, depth, 0, 0, -1, 0});
            tmp_go.resize(tmp_go.size() + num_classes, 0);
            return id;
        };
        add_node(0);

        for (size_t pid = 0; pid < patterns.size(); ++pid) {
            const auto& s = patterns[pid];
            uint32_t u = 0;
            for (unsigned char c : s) {
                const uint8_t cls = eq_class[c];
                uint32_t nxt = tmp_go[static_cast<size_t>(u) * num_classes + cls];
                if (nxt == 0) {
                    nxt = add_node(nodes[u].depth + 1u);
                    tmp_go[static_cast<size_t>(u) * num_classes + cls] = nxt;
                    nodes[u].has_trie_child = 1u;
                }
                u = nxt;
            }
            if (nodes[u].match_len == 0) {
                nodes[u].match_len = static_cast<uint32_t>(s.size());
                nodes[u].match_id = static_cast<int32_t>(pid);
            }
        }

        // BFS failure links & complete DFA transitions.
        std::queue<uint32_t> q;
        for (uint32_t c = 0; c < num_classes; ++c) {
            const uint32_t v = tmp_go[c];
            if (v != 0) {
                nodes[v].fail = 0;
                q.push(v);
            }
        }
        while (!q.empty()) {
            const uint32_t u = q.front();
            q.pop();
            const uint32_t f = nodes[u].fail;
            // Obligation O3: inherit longest match (earliest start at fixed end pos).
            if (nodes[f].match_len > nodes[u].match_len) {
                nodes[u].match_len = nodes[f].match_len;
                nodes[u].match_id = nodes[f].match_id;
            }
            // Obligation O4: proper_depth tracks longest proper prefix of any stop.
            nodes[u].proper_depth = (nodes[u].has_trie_child != 0)
                ? nodes[u].depth
                : nodes[f].proper_depth;

            uint32_t* u_row = tmp_go.data() + static_cast<size_t>(u) * num_classes;
            const uint32_t* f_row = tmp_go.data() + static_cast<size_t>(f) * num_classes;
            for (uint32_t c = 0; c < num_classes; ++c) {
                const uint32_t v = u_row[c];
                if (v != 0) {
                    nodes[v].fail = f_row[c];
                    q.push(v);
                } else {
                    u_row[c] = f_row[c];
                }
            }
        }

        // Obligation O9: dynamic-width flat go[] (u16 when num_nodes <= 65534, u32 above).
        if (nodes.size() <= kU16MaxNodes) {
            use_u32_go = false;
            go16.resize(tmp_go.size());
            for (size_t i = 0; i < tmp_go.size(); ++i) {
                go16[i] = static_cast<uint16_t>(tmp_go[i]);
            }
        } else {
            use_u32_go = true;
            go32.swap(tmp_go);
        }
    }

    StopACConfig config(bool include_stop = false) const noexcept {
        return StopACConfig{
            eq_class,
            num_classes,
            static_cast<uint32_t>(nodes.size()),
            max_stop_len,
            use_u32_go,
            include_stop,
        };
    }

    size_t table_bytes() const noexcept {
        const size_t go_bytes = use_u32_go
            ? (go32.size() * sizeof(uint32_t))
            : (go16.size() * sizeof(uint16_t));
        return eq_class.size() + go_bytes + nodes.size() * sizeof(NodeMeta);
    }

    uint32_t next_state(uint32_t state, uint8_t byte_val) const noexcept {
        const uint8_t cls = eq_class[byte_val];
        const size_t idx = static_cast<size_t>(state) * num_classes + cls;
        return use_u32_go ? go32[idx] : static_cast<uint32_t>(go16[idx]);
    }
};

struct StopAC256State {
    uint32_t state = 0;
    uint64_t pos = 0;
    uint64_t buf_base = 0;
    bool best_has = false;
    uint64_t best_start = 0;
    uint32_t best_len = 0;
    int32_t best_id = -1;
    bool stopped = false;
    bool include_stop = false;
    std::vector<uint8_t> ring;
    size_t head = 0;
    size_t count = 0;
    size_t mask = 0;

    void reset(const StopAC256& ac, bool inc_stop = false) {
        state = 0;
        pos = 0;
        buf_base = 0;
        best_has = false;
        best_start = 0;
        best_len = 0;
        best_id = -1;
        stopped = false;
        include_stop = inc_stop;
        head = 0;
        count = 0;
        if (!ac.empty) {
            const size_t need = static_cast<size_t>(ac.max_stop_len) + 1u;
            size_t cap = 16u;
            while (cap < need) {
                cap <<= 1u;
            }
            if (ring.size() < cap) {
                ring.resize(cap);
            }
            mask = ring.size() - 1u;
        }
    }

    template <typename EmitFn>
    void emit_from_ring(size_t n, EmitFn&& emit) {
        const size_t cap = ring.size();
        const size_t first = std::min(n, cap - head);
        emit(ring.data() + head, first);
        if (n > first) {
            emit(ring.data(), n - first);
        }
        head = (head + n) & mask;
        count -= n;
    }

    template <bool UseU32, typename EmitFn>
    bool feed_impl(const StopAC256& ac, const uint8_t* data, size_t len, EmitFn&& emit) {
        const uint32_t alpha = ac.num_classes;
        const auto* nodes = ac.nodes.data();
        const uint8_t* eq = ac.eq_class.data();
        const uint32_t* g32 = UseU32 ? ac.go32.data() : nullptr;
        const uint16_t* g16 = UseU32 ? nullptr : ac.go16.data();

        size_t i = 0;
        while (i < len) {
            // Coalesced clean-root-run emit (zero ring touches).
            if (state == 0 && !best_has && count == 0) {
                size_t clean = i;
                while (clean < len) {
                    const uint8_t cls = eq[data[clean]];
                    const uint32_t nxt = UseU32 ? g32[cls] : static_cast<uint32_t>(g16[cls]);
                    if (nxt != 0) {
                        break;
                    }
                    ++clean;
                }
                if (clean > i) {
                    emit(data + i, clean - i);
                    pos += static_cast<uint64_t>(clean - i);
                    buf_base = pos;
                    i = clean;
                    if (i >= len) {
                        return false;
                    }
                }
            }

            const uint8_t b = data[i++];
            ring[(head + count) & mask] = b;
            ++count;

            const size_t idx = static_cast<size_t>(state) * alpha + eq[b];
            state = UseU32 ? g32[idx] : static_cast<uint32_t>(g16[idx]);
            ++pos;

            const auto& nd = nodes[state];
            if (nd.match_len > 0) {
                const uint64_t c_start = pos - nd.match_len;
                if (
                    !best_has
                    || c_start < best_start
                    || (c_start == best_start && nd.match_len < best_len)
                ) {
                    best_has = true;
                    best_start = c_start;
                    best_len = nd.match_len;
                    best_id = nd.match_id;
                }
            }
            const uint64_t min_future_start = pos - nd.proper_depth;
            if (best_has && min_future_start >= best_start) {
                const uint64_t cut = best_start + (include_stop ? best_len : 0u);
                if (cut > buf_base) {
                    emit_from_ring(static_cast<size_t>(cut - buf_base), emit);
                }
                count = 0;
                head = 0;
                buf_base = cut;
                stopped = true;
                return true;
            }
            const uint64_t safe_end = best_has
                ? std::min(min_future_start, best_start)
                : min_future_start;
            if (safe_end > buf_base) {
                const size_t emit_n = static_cast<size_t>(safe_end - buf_base);
                emit_from_ring(emit_n, emit);
                buf_base = safe_end;
            }
        }
        return false;
    }

    template <typename EmitFn>
    bool feed(const StopAC256& ac, const uint8_t* data, size_t len, EmitFn&& emit) {
        if (stopped) {
            return true;
        }
        if (len == 0) {
            return false;
        }
        if (ac.empty) {
            emit(data, len);
            pos += static_cast<uint64_t>(len);
            buf_base = pos;
            return false;
        }
        if (ac.use_u32_go) {
            return feed_impl<true>(ac, data, len, emit);
        }
        return feed_impl<false>(ac, data, len, emit);
    }

    template <typename EmitFn>
    bool flush(EmitFn&& emit) {
        if (stopped) {
            return true;
        }
        if (best_has) {
            const uint64_t cut = best_start + (include_stop ? best_len : 0u);
            if (cut > buf_base) {
                emit_from_ring(static_cast<size_t>(cut - buf_base), emit);
            }
            count = 0;
            head = 0;
            buf_base = cut;
            stopped = true;
            return true;
        }
        if (count > 0) {
            emit_from_ring(count, emit);
            buf_base = pos;
        }
        return false;
    }
};

}  // namespace omlx::serving_fsm
