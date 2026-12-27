// SPDX-License-Identifier: MIT
// Pillar NP-10: Bit-Exact Canon-Mag-tANS12_2s / 2s_Par, Huff8 32-stream embed_tokens,
//               and W0-D4-4 Gated FP6_E2M3_nz_03125 / nz_0625_MSE Implementations.

#include "np10_engram_codecs.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <thread>
#include <utility>

namespace omlx::v41::codecs {

namespace {

static inline uint32_t resolve_threads(uint32_t requested, uint32_t items) {
    if (items < 512u) return 1u;
    uint32_t t = (requested == 0u) ? std::max(1u, std::thread::hardware_concurrency()) : requested;
    return std::min(t, std::max(1u, items / 256u));
}

static inline void parallel_for_ranges(uint32_t n, uint32_t num_threads, auto&& fn) {
    const uint32_t nt = resolve_threads(num_threads, n);
    if (nt <= 1u) {
        fn(0u, n, 0u);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (uint32_t t = 0u; t < nt; ++t) {
        const uint32_t lo = uint32_t((uint64_t(n) * t) / nt);
        const uint32_t hi = uint32_t((uint64_t(n) * (t + 1u)) / nt);
        threads.emplace_back([&, lo, hi, t]() { fn(lo, hi, t); });
    }
    for (auto& th : threads) th.join();
}

static inline uint32_t read_u32_le(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

static inline float bf16_to_f32_local(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16_rne_local(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

static inline void finalize_tans_tables(Tans12Model& T) {
    const uint32_t L = kTans12L;
    const uint32_t S = uint32_t(T.freq.size());
    std::vector<uint8_t> spread(L, 0u);
    const uint32_t step = (L >> 1u) + (L >> 3u) + 3u;
    uint32_t pos = 0u;
    for (uint32_t s = 0u; s < S; ++s) {
        for (uint32_t k = 0u; k < T.freq[s]; ++k) {
            spread[pos] = uint8_t(s);
            pos = (pos + step) & (L - 1u);
        }
    }
    T.sym_states.assign(S, {});
    for (uint32_t s = 0u; s < S; ++s) {
        T.sym_states[s].resize(T.freq[s]);
    }
    std::vector<uint32_t> next_k = T.freq;
    T.dec_lut.assign(L, 0u);
    for (uint32_t x = 0u; x < L; ++x) {
        const uint8_t s = spread[x];
        const uint32_t k = next_k[s]++;
        T.sym_states[s][k - T.freq[s]] = x;
        uint32_t nb = 0u;
        while ((k << nb) < L) ++nb;
        const uint32_t next_base = (k << nb) - L;
        T.dec_lut[x] = uint32_t(s) | (nb << 8u) | (next_base << 16u);
    }
}

static Tans12Model build_tans12_from_mag_hist(
    const std::array<uint64_t, 32768>& hist,
    uint32_t max_direct_mags)
{
    if (max_direct_mags == 0u || max_direct_mags > 254u) {
        max_direct_mags = 254u;
    }
    std::vector<std::pair<uint64_t, uint16_t>> items;
    uint64_t total = 0u;
    for (uint32_t m = 0u; m < 32768u; ++m) {
        if (hist[m] > 0u) {
            items.emplace_back(hist[m], uint16_t(m));
            total += hist[m];
        }
    }
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    const uint32_t n_direct = std::min<uint32_t>(uint32_t(items.size()), max_direct_mags);
    if (total == 0u || items.empty()) {
        throw std::invalid_argument("build_tans12_from_mag_hist: empty histogram (total == 0)");
    }
    Tans12Model T;
    T.esc_sym = n_direct;
    T.mag_bf16.assign(size_t(n_direct) + 1u, 0u);
    T.mag_to_sym.fill(-1);

    std::vector<uint64_t> counts(size_t(n_direct) + 1u, 0u);
    for (uint32_t s = 0u; s < n_direct; ++s) {
        const uint16_t m = items[s].second;
        T.mag_bf16[s] = m;
        T.mag_to_sym[m] = int32_t(s);
        counts[s] = items[s].first;
    }
    const uint64_t esc_cnt = std::accumulate(
        items.begin() + static_cast<ptrdiff_t>(n_direct),
        items.end(),
        uint64_t{0u},
        [](uint64_t acc, const auto& it) { return acc + it.first; });
    counts[T.esc_sym] = esc_cnt;

    const uint32_t S = uint32_t(counts.size());
    T.freq.assign(S, 1u);
    uint32_t assigned = S;
    std::vector<std::pair<double, uint32_t>> frac;
    frac.reserve(S);
    for (uint32_t s = 0u; s < S; ++s) {
        const double ideal = double(counts[s]) * double(kTans12L - S) / double(total);
        const uint32_t add = uint32_t(std::floor(ideal));
        T.freq[s] += add;
        assigned += add;
        frac.emplace_back(ideal - double(add), s);
    }
    std::sort(frac.begin(), frac.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    for (uint32_t i = 0u; assigned < kTans12L && i < S; ++i) {
        T.freq[frac[i].second] += 1u;
        ++assigned;
    }
    finalize_tans_tables(T);
    return T;
}

static inline void tans_enc_step(
    const Tans12Model& T,
    uint8_t s,
    uint16_t raw_mag,
    uint32_t& st,
    std::vector<std::pair<uint32_t, uint32_t>>& em)
{
    if (s == T.esc_sym) {
        em.emplace_back(uint32_t(raw_mag & 0x7FFFu), 15u);
    }
    const uint32_t f = T.freq[s];
    const uint32_t target = kTans12L + st;
    uint32_t nb = 0u;
    uint32_t k = target;
    while (k >= 2u * f) {
        k >>= 1u;
        ++nb;
    }
    em.emplace_back(target - (k << nb), nb);
    st = T.sym_states[s][k - f];
}

// LSB-first bit writer matching w0eng_dec_one_u32
struct LsbBitWriter {
    std::vector<uint8_t>& out;
    uint64_t bit_pos = 0u;
    uint8_t cur = 0u;
    uint32_t cur_bits = 0u;

    void write_bits(uint32_t val, uint32_t nb) {
        for (uint32_t i = 0u; i < nb; ++i) {
            cur |= uint8_t(((val >> i) & 1u) << cur_bits);
            ++cur_bits;
            ++bit_pos;
            if (cur_bits == 8u) {
                out.push_back(cur);
                cur = 0u;
                cur_bits = 0u;
            }
        }
    }
    void flush_byte() {
        if (cur_bits > 0u) {
            out.push_back(cur);
            cur = 0u;
            cur_bits = 0u;
        }
    }
};

// Matches k_w0eng_tans12_2s / _par EXACTLY (strict uint32_t nb<=16 refill, ZERO alu64!)
static inline uint16_t tans12_dec_one_u32(
    const uint32_t* tans_lut,
    const uint16_t* mag_bf16,
    uint32_t esc_sym,
    const uint8_t* bs,
    uint32_t& st,
    uint32_t& bb,
    uint32_t& nb,
    uint32_t& bp)
{
    if (nb <= 16u) {
        const uint32_t lo = uint32_t(bs[bp]);
        const uint32_t hi = uint32_t(bs[bp + 1u]);
        bp += 2u;
        bb |= ((lo | (hi << 8u)) << nb);
        nb += 16u;
    }
    const uint32_t e = tans_lut[st];
    const uint32_t sym = e & 0xFFu;
    const uint32_t nbits = (e >> 8u) & 0xFu;
    const uint32_t bits = bb & ((1u << nbits) - 1u);
    bb >>= nbits;
    nb -= nbits;
    st = ((e >> 16u) & 0xFFFu) + bits;
    if (sym == esc_sym) {
        if (nb <= 16u) {
            const uint32_t lo = uint32_t(bs[bp]);
            const uint32_t hi = uint32_t(bs[bp + 1u]);
            bp += 2u;
            bb |= ((lo | (hi << 8u)) << nb);
            nb += 16u;
        }
        const uint16_t raw = uint16_t(bb & 0x7FFFu);
        bb >>= 15u;
        nb -= 15u;
        return raw;
    }
    return mag_bf16[sym];
}

static Tans12_2sPacked pack_tans12_2s_impl(
    const uint16_t* bf16_rows,
    uint32_t num_rows,
    const Tans12Model& model,
    bool parallel_2t,
    uint32_t num_threads)
{
    Tans12_2sPacked out;
    out.num_rows = num_rows;
    out.parallel_2t = parallel_2t;
    out.esc_sym = model.esc_sym;
    out.tans_lut = model.dec_lut;
    out.mag_bf16 = model.mag_bf16;
    out.sign_u32.assign(size_t(num_rows) * 8u, 0u);
    out.u16_deltas.assign(num_rows, 0u);

    const uint32_t n_sb = (num_rows + kTans12SbRows - 1u) / kTans12SbRows;
    out.sb128_offsets.assign(size_t(n_sb) + 1u, 0u);

    struct SbChunk {
        std::vector<uint8_t> bytes;
        std::vector<uint16_t> deltas;
        uint64_t escapes = 0u;
    };
    std::vector<SbChunk> chunks(n_sb);

    parallel_for_ranges(n_sb, num_threads, [&](uint32_t sb_lo, uint32_t sb_hi, uint32_t) {
        std::vector<std::pair<uint32_t, uint32_t>> em0, em1;
        em0.reserve(512);
        em1.reserve(512);
        std::vector<uint8_t> row_bytes;
        row_bytes.reserve(512);

        for (uint32_t sb = sb_lo; sb < sb_hi; ++sb) {
            const uint32_t r_lo = sb * kTans12SbRows;
            const uint32_t r_hi = std::min(num_rows, r_lo + kTans12SbRows);
            auto& ch = chunks[sb];
            ch.deltas.reserve(r_hi - r_lo);

            for (uint32_t r = r_lo; r < r_hi; ++r) {
                if (ch.bytes.size() > 65535u) {
                    throw std::overflow_error("pack_tans12_2s: sb128 delta exceeded uint16_t (65535 B)");
                }
                ch.deltas.push_back(uint16_t(ch.bytes.size()));

                const uint16_t* row = bf16_rows + size_t(r) * 256u;
                uint32_t* sptr = out.sign_u32.data() + size_t(r) * 8u;
                uint8_t syms[256];
                uint16_t mags[256];
                for (uint32_t i = 0u; i < 256u; ++i) {
                    const uint16_t b = row[i];
                    if ((b & 0x8000u) != 0u) {
                        sptr[i >> 5u] |= (1u << (i & 31u));
                    }
                    const uint16_t mag = b & 0x7FFFu;
                    mags[i] = mag;
                    const int32_t sym = model.mag_to_sym[mag];
                    if (sym >= 0) {
                        syms[i] = uint8_t(sym);
                    } else {
                        syms[i] = uint8_t(model.esc_sym);
                        ++ch.escapes;
                    }
                }

                em0.clear();
                em1.clear();
                uint32_t st0 = 0u;
                uint32_t st1 = 0u;
                if (!parallel_2t) {
                    // Interleaved decode order: k=0..127 -> (2*k on st0, 2*k+1 on st1).
                    // Encode strictly in reverse!
                    for (int k = 127; k >= 0; --k) {
                        const uint32_t i1 = uint32_t(k * 2 + 1);
                        const uint32_t i0 = uint32_t(k * 2);
                        tans_enc_step(model, syms[i1], mags[i1], st1, em0);
                        tans_enc_step(model, syms[i0], mags[i0], st0, em0);
                    }
                } else {
                    // Independent 2-stream decode: s0=[0..127], s1=[128..255].
                    for (int i = 127; i >= 0; --i) {
                        tans_enc_step(model, syms[uint32_t(i)], mags[uint32_t(i)], st0, em0);
                    }
                    for (int i = 255; i >= 128; --i) {
                        tans_enc_step(model, syms[uint32_t(i)], mags[uint32_t(i)], st1, em1);
                    }
                }

                row_bytes.clear();
                // 3-byte initial states: st0 (12b) | (st1 (12b) << 12)
                const uint32_t h24 = (st0 & 0xFFFu) | ((st1 & 0xFFFu) << 12u);
                row_bytes.push_back(uint8_t(h24 & 0xFFu));
                row_bytes.push_back(uint8_t((h24 >> 8u) & 0xFFu));
                row_bytes.push_back(uint8_t((h24 >> 16u) & 0xFFu));

                if (!parallel_2t) {
                    LsbBitWriter bw{row_bytes};
                    for (int i = int(em0.size()) - 1; i >= 0; --i) {
                        bw.write_bits(em0[size_t(i)].first, em0[size_t(i)].second);
                    }
                    bw.flush_byte();
                } else {
                    // Reserve 2-byte boff1 placeholder
                    row_bytes.push_back(0u);
                    row_bytes.push_back(0u);
                    LsbBitWriter bw{row_bytes};
                    for (int i = int(em0.size()) - 1; i >= 0; --i) {
                        bw.write_bits(em0[size_t(i)].first, em0[size_t(i)].second);
                    }
                    if (bw.bit_pos > 65535u) {
                        throw std::overflow_error("pack_tans12_2s_par: boff1 exceeded uint16_t (65535 bits)");
                    }
                    const uint16_t boff1 = uint16_t(bw.bit_pos);
                    row_bytes[3] = uint8_t(boff1 & 0xFFu);
                    row_bytes[4] = uint8_t((boff1 >> 8u) & 0xFFu);
                    for (int i = int(em1.size()) - 1; i >= 0; --i) {
                        bw.write_bits(em1[size_t(i)].first, em1[size_t(i)].second);
                    }
                    bw.flush_byte();
                }
                ch.bytes.insert(ch.bytes.end(), row_bytes.begin(), row_bytes.end());
            }
        }
    });

    uint64_t off = 0u;
    for (uint32_t sb = 0u; sb < n_sb; ++sb) {
        out.sb128_offsets[sb] = off;
        const auto& ch = chunks[sb];
        const uint32_t r_lo = sb * kTans12SbRows;
        for (size_t i = 0u; i < ch.deltas.size(); ++i) {
            out.u16_deltas[r_lo + i] = ch.deltas[i];
        }
        out.total_escapes += ch.escapes;
        off += ch.bytes.size();
    }
    out.sb128_offsets[n_sb] = off;
    out.payload_bytes = off;
    out.tans_stream.reserve(size_t(off) + kTans12GuardBytes);
    for (uint32_t sb = 0u; sb < n_sb; ++sb) {
        out.tans_stream.insert(out.tans_stream.end(), chunks[sb].bytes.begin(), chunks[sb].bytes.end());
    }
    out.tans_stream.resize(size_t(off) + kTans12GuardBytes, 0u);
    return out;
}

// Build length-limited (<= max_len=8) canonical Huffman table for 256 BF16 exponent bytes + 1 esc symbol.
struct Huff8Codebook {
    std::array<uint8_t, 256> len{};
    std::array<uint8_t, 256> code{};
    uint8_t esc_len = 0u;
    uint8_t esc_code = 0u;
    std::array<uint16_t, 256> lut{}; // sym:8 | (len:4<<8) | (is_esc:1<<12)
};

static Huff8Codebook build_huff8_codebook_from_hist(const std::array<uint64_t, 256>& hist) {
    // Keep top symbols that fit comfortably within max code length 8 bits (Kraft sum = 256).
    // Strategy: take top K direct symbols (start K=127, shrink if length-limited Kraft fails)
    // and put the tail into esc_sym (raw 8-bit exp8 follows).
    std::vector<std::pair<uint64_t, uint32_t>> items;
    for (uint32_t e = 0u; e < 256u; ++e) {
        if (hist[e] > 0u) items.emplace_back(hist[e], e);
    }
    if (items.empty()) {
        throw std::invalid_argument("build_huff8_codebook_from_hist: empty histogram");
    }
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    // Build exact length-limited Huffman (max L=8) via package-merge / Kraft-bounded clamping!
    // Simple deterministic Kraft-exact builder: take top K (up to 64 direct + esc, or up to all 256 if all fit L<=8).
    const uint32_t max_direct = std::min<uint32_t>(uint32_t(items.size()), 64u);
    std::vector<std::pair<uint64_t, uint32_t>> syms; // second=256 => esc
    for (uint32_t i = 0u; i < max_direct; ++i) syms.push_back(items[i]);
    const uint64_t esc_cnt = std::accumulate(
        items.begin() + static_cast<ptrdiff_t>(max_direct),
        items.end(),
        uint64_t{1u},
        [](uint64_t acc, const auto& it) { return acc + it.first; });
    syms.emplace_back(esc_cnt, 256u);

    // Classic Huffman tree
    struct Node {
        uint64_t w;
        int32_t sym; // -1 internal
        int32_t l, r;
    };
    std::vector<Node> nodes;
    nodes.reserve(syms.size() * 2u);
    auto cmp = [&](int32_t a, int32_t b) {
        if (nodes[size_t(a)].w != nodes[size_t(b)].w) return nodes[size_t(a)].w > nodes[size_t(b)].w;
        return a > b;
    };
    std::priority_queue<int32_t, std::vector<int32_t>, decltype(cmp)> pq(cmp);
    for (const auto& kv : syms) {
        const int32_t id = int32_t(nodes.size());
        nodes.push_back({kv.first, int32_t(kv.second), -1, -1});
        pq.push(id);
    }
    while (pq.size() > 1u) {
        const int32_t a = pq.top(); pq.pop();
        const int32_t b = pq.top(); pq.pop();
        const int32_t id = int32_t(nodes.size());
        nodes.push_back({nodes[size_t(a)].w + nodes[size_t(b)].w, -1, a, b});
        pq.push(id);
    }
    std::vector<std::pair<uint32_t, uint32_t>> sym_lens; // (len, sym)
    auto dfs = [&](auto&& self, int32_t id, uint32_t depth) -> void {
        const auto& nd = nodes[size_t(id)];
        if (nd.sym >= 0) {
            sym_lens.emplace_back(std::max(1u, depth), uint32_t(nd.sym));
            return;
        }
        self(self, nd.l, depth + 1u);
        self(self, nd.r, depth + 1u);
    };
    dfs(dfs, pq.top(), 0u);

    // Clamp max depth to 8 bits and rebalance Kraft sum to EXACT 256/256!
    uint32_t kraft = 0u;
    for (size_t i = 0u; i < sym_lens.size(); ++i) {
        if (sym_lens[i].first > 8u) sym_lens[i].first = 8u;
        kraft += (1u << (8u - sym_lens[i].first));
    }
    // If kraft > 256, lengthen shortest-weight (longest) symbols until kraft == 256
    // (guaranteed to terminate because |syms| <= 65 <= 256!).
    std::vector<size_t> order(sym_lens.size());
    for (size_t i = 0u; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (sym_lens[a].first != sym_lens[b].first) return sym_lens[a].first > sym_lens[b].first;
        return sym_lens[a].second > sym_lens[b].second;
    });
    while (kraft > 256u) {
        bool changed = false;
        for (size_t idx : order) {
            if (sym_lens[idx].first < 8u) {
                const uint32_t old_w = 1u << (8u - sym_lens[idx].first);
                sym_lens[idx].first += 1u;
                kraft -= (old_w >> 1u);
                changed = true;
                if (kraft <= 256u) break;
            }
        }
        if (!changed) break;
    }
    while (kraft < 256u) {
        for (size_t idx : order) {
            if (sym_lens[idx].first > 1u) {
                const uint32_t add = 1u << (8u - sym_lens[idx].first);
                if (kraft + add <= 256u) {
                    sym_lens[idx].first -= 1u;
                    kraft += add;
                    if (kraft == 256u) break;
                }
            }
        }
    }

    // Assign canonical MSB-first codes and fill exact 256-entry lookup table
    std::sort(sym_lens.begin(), sym_lens.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });
    Huff8Codebook cb;
    uint32_t next_code = 0u;
    uint32_t prev_len = 0u;
    for (const auto& [ln, sym] : sym_lens) {
        next_code <<= (ln - prev_len);
        prev_len = ln;
        const uint32_t shifted = next_code << (8u - ln);
        const uint32_t span = 1u << (8u - ln);
        if (sym == 256u) {
            cb.esc_len = uint8_t(ln);
            cb.esc_code = uint8_t(next_code);
            const uint16_t entry = uint16_t((ln << 8u) | 0x1000u);
            for (uint32_t k = 0u; k < span; ++k) {
                cb.lut[shifted + k] = entry;
            }
        } else {
            cb.len[sym] = uint8_t(ln);
            cb.code[sym] = uint8_t(next_code);
            const uint16_t entry = uint16_t(sym | (ln << 8u));
            for (uint32_t k = 0u; k < span; ++k) {
                cb.lut[shifted + k] = entry;
            }
        }
        ++next_code;
    }
    return cb;
}

struct MsbBitWriter {
    std::vector<uint8_t>& out;
    uint8_t cur = 0u;
    uint32_t bits = 0u;

    void write_bits(uint32_t val, uint32_t nb) {
        for (int i = int(nb) - 1; i >= 0; --i) {
            cur = uint8_t((cur << 1u) | ((val >> uint32_t(i)) & 1u));
            ++bits;
            if (bits == 8u) {
                out.push_back(cur);
                cur = 0u;
                bits = 0u;
            }
        }
    }
    void flush_byte() {
        if (bits > 0u) {
            cur = uint8_t(cur << (8u - bits));
            out.push_back(cur);
            cur = 0u;
            bits = 0u;
        }
    }
};

static std::array<float, 32> make_e2m3_nz_pos_lut(float pos0_floor) {
    std::array<float, 32> pos{};
    for (int i = 0; i < 32; ++i) {
        const int e = (i >> 3) & 3;
        const int m = i & 7;
        pos[size_t(i)] = (e == 0) ? (float(m) * 0.125f) : std::ldexp(1.0f + float(m) * 0.125f, e - 1);
    }
    pos[0] = pos0_floor;
    std::sort(pos.begin(), pos.end());
    return pos;
}

static inline uint32_t quant_pos_idx(float mag, const std::array<float, 32>& pos, float sc, bool& is_zero_out, bool& is_clip_out) {
    const float x = mag / sc;
    if (x >= pos[31]) {
        is_zero_out = (pos[31] == 0.0f);
        is_clip_out = (x > pos[31]);
        return 31u;
    }
    is_clip_out = false;
    uint32_t lo = 0u;
    uint32_t hi = 31u;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1u;
        if (pos[mid] < x) lo = mid + 1u;
        else hi = mid;
    }
    uint32_t best = lo;
    if (lo > 0u && (x - pos[lo - 1u]) <= (pos[lo] - x)) {
        best = lo - 1u;
    }
    is_zero_out = (pos[best] == 0.0f);
    return best;
}

} // namespace

// ============================================================================
// Public API Implementations
// ============================================================================

Tans12Model build_tans12_model_from_bf16(
    const uint16_t* rows_bf16,
    uint32_t num_rows,
    uint32_t max_direct_mags)
{
    if (!rows_bf16 || num_rows == 0u) {
        throw std::invalid_argument("build_tans12_model_from_bf16: empty input");
    }
    std::array<uint64_t, 32768> hist{};
    const size_t total = size_t(num_rows) * 256u;
    for (size_t i = 0u; i < total; ++i) {
        hist[rows_bf16[i] & 0x7FFFu] += 1u;
    }
    return build_tans12_from_mag_hist(hist, max_direct_mags);
}

Tans12Model build_tans12_model_from_rows(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    uint32_t max_direct_mags)
{
    if (!w_fp8 || !s8_ue8m0 || num_rows == 0u) {
        throw std::invalid_argument("build_tans12_model_from_rows: empty input");
    }
    std::array<uint64_t, 32768> hist{};
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const uint8_t* wr = w_fp8 + size_t(r) * 256u;
        const uint8_t* sr = s8_ue8m0 + size_t(r) * 8u;
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint8_t sc = sr[g];
            for (uint32_t c = 0u; c < 32u; ++c) {
                const uint16_t bf = fp8_e4m3_scaled_to_bf16_bits(wr[g * 32u + c], sc);
                hist[bf & 0x7FFFu] += 1u;
            }
        }
    }
    return build_tans12_from_mag_hist(hist, max_direct_mags);
}

Tans12_2sPacked pack_tans12_2s_bf16_rows(
    const uint16_t* rows_bf16,
    uint32_t num_rows,
    const Tans12Model& model,
    bool parallel_2t,
    uint32_t num_threads)
{
    return pack_tans12_2s_impl(rows_bf16, num_rows, model, parallel_2t, num_threads);
}

Tans12_2sPacked pack_tans12_2s_rows(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    const Tans12Model& model,
    bool parallel_2t,
    uint32_t num_threads)
{
    std::vector<uint16_t> bf16(size_t(num_rows) * 256u);
    parallel_for_ranges(num_rows, num_threads, [&](uint32_t r_lo, uint32_t r_hi, uint32_t) {
        for (uint32_t r = r_lo; r < r_hi; ++r) {
            const uint8_t* wr = w_fp8 + size_t(r) * 256u;
            const uint8_t* sr = s8_ue8m0 + size_t(r) * 8u;
            uint16_t* dst = bf16.data() + size_t(r) * 256u;
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint8_t sc = sr[g];
                for (uint32_t c = 0u; c < 32u; ++c) {
                    dst[g * 32u + c] = fp8_e4m3_scaled_to_bf16_bits(wr[g * 32u + c], sc);
                }
            }
        }
    });
    return pack_tans12_2s_impl(bf16.data(), num_rows, model, parallel_2t, num_threads);
}

void unpack_tans12_2s_row_bf16(
    const Tans12_2sPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256])
{
    const uint8_t* p = packed.tans_stream.data()
                     + packed.sb128_offsets[row_id >> 7u]
                     + packed.u16_deltas[row_id];
    const uint32_t h24 = uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u);
    const uint32_t* sptr = packed.sign_u32.data() + size_t(row_id) * 8u;
    const uint32_t* lut = packed.tans_lut.data();
    const uint16_t* mags = packed.mag_bf16.data();

    if (!packed.parallel_2t) {
        uint32_t st0 = h24 & 0xFFFu;
        uint32_t st1 = (h24 >> 12u) & 0xFFFu;
        const uint8_t* bs = p + 3u;
        uint32_t bb = read_u32_le(bs);
        uint32_t nb = 32u;
        uint32_t bp = 4u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t sbits = sptr[w];
            for (uint32_t k = 0u; k < 16u; ++k) {
                const uint16_t m0 = tans12_dec_one_u32(lut, mags, packed.esc_sym, bs, st0, bb, nb, bp);
                const uint16_t m1 = tans12_dec_one_u32(lut, mags, packed.esc_sym, bs, st1, bb, nb, bp);
                const uint16_t sg0 = uint16_t(((sbits >> (k * 2u)) & 1u) << 15u);
                const uint16_t sg1 = uint16_t(((sbits >> (k * 2u + 1u)) & 1u) << 15u);
                out_bf16[w * 32u + k * 2u]      = m0 | sg0;
                out_bf16[w * 32u + k * 2u + 1u] = m1 | sg1;
            }
        }
    } else {
        const uint32_t boff1 = uint32_t(p[3]) | (uint32_t(p[4]) << 8u);
        for (uint32_t s_idx = 0u; s_idx < 2u; ++s_idx) {
            uint32_t st = (s_idx == 0u) ? (h24 & 0xFFFu) : ((h24 >> 12u) & 0xFFFu);
            const uint32_t bit_off = (s_idx == 0u) ? 0u : boff1;
            const uint8_t* bs = p + 5u + (bit_off >> 3u);
            const uint32_t sb = bit_off & 7u;
            uint32_t bb = read_u32_le(bs) >> sb;
            uint32_t nb = 32u - sb;
            uint32_t bp = 4u;
            for (uint32_t w = 0u; w < 4u; ++w) {
                const uint32_t sbits = sptr[s_idx * 4u + w];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const uint16_t m0 = tans12_dec_one_u32(lut, mags, packed.esc_sym, bs, st, bb, nb, bp);
                    const uint16_t m1 = tans12_dec_one_u32(lut, mags, packed.esc_sym, bs, st, bb, nb, bp);
                    const uint16_t sg0 = uint16_t(((sbits >> (k * 2u)) & 1u) << 15u);
                    const uint16_t sg1 = uint16_t(((sbits >> (k * 2u + 1u)) & 1u) << 15u);
                    out_bf16[s_idx * 128u + w * 32u + k * 2u]      = m0 | sg0;
                    out_bf16[s_idx * 128u + w * 32u + k * 2u + 1u] = m1 | sg1;
                }
            }
        }
    }
}

size_t verify_tans12_2s_exact(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    const Tans12_2sPacked& packed)
{
    size_t diffs = 0u;
    uint16_t got[256];
    for (uint32_t r = 0u; r < packed.num_rows; ++r) {
        unpack_tans12_2s_row_bf16(packed, r, got);
        const uint8_t* wr = w_fp8 + size_t(r) * 256u;
        const uint8_t* sr = s8_ue8m0 + size_t(r) * 8u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint16_t exp = fp8_e4m3_scaled_to_bf16_bits(wr[i], sr[i >> 5u]);
            if (got[i] != exp) ++diffs;
        }
    }
    return diffs;
}

uint64_t tans12_2s_footprint_bytes(const Tans12_2sPacked& packed) {
    return uint64_t(packed.sign_u32.size()) * sizeof(uint32_t)
         + packed.payload_bytes
         + uint64_t(packed.sb128_offsets.size()) * sizeof(uint64_t)
         + uint64_t(packed.u16_deltas.size()) * sizeof(uint16_t)
         + uint64_t(packed.tans_lut.size()) * sizeof(uint32_t)
         + uint64_t(packed.mag_bf16.size()) * sizeof(uint16_t);
}

// ----------------------------------------------------------------------------
// Huff8 32-Stream embed_tokens
// ----------------------------------------------------------------------------
Huff8EmbedPacked pack_huff8_embed_rows(
    const uint16_t* embed_bf16,
    uint32_t num_rows,
    uint32_t num_threads,
    uint32_t wide_hdr_threshold)
{
    if (!embed_bf16 || num_rows == 0u) {
        throw std::invalid_argument("pack_huff8_embed_rows: empty input");
    }
    std::array<uint64_t, 256> hist{};
    const size_t total = size_t(num_rows) * kHuff8EmbedCols;
    for (size_t i = 0u; i < total; ++i) {
        hist[(embed_bf16[i] >> 7u) & 0xFFu] += 1u;
    }
    const Huff8Codebook cb = build_huff8_codebook_from_hist(hist);

    Huff8EmbedPacked out;
    out.num_rows = num_rows;
    out.huff_lut = cb.lut;
    out.code_len = cb.len;
    out.code_val = cb.code;
    out.esc_code_len = cb.esc_len;
    out.esc_code_val = cb.esc_code;
    out.sm_u8.resize(total);
    out.row_off_f.assign(num_rows, 0u);

    const uint32_t n_chunks = std::min(resolve_threads(num_threads, num_rows), std::max(1u, num_rows));
    struct Chunk {
        std::vector<uint8_t> bytes;
        std::vector<uint64_t> rel_off_f;
        uint64_t escapes = 0u;
        uint64_t wide_rows = 0u;
        uint32_t max_stream = 0u;
    };
    std::vector<Chunk> chunks(n_chunks);

    parallel_for_ranges(n_chunks, n_chunks, [&](uint32_t c_lo, uint32_t c_hi, uint32_t) {
        std::array<std::vector<uint8_t>, kHuff8EmbedStreams> streams;
        for (uint32_t ci = c_lo; ci < c_hi; ++ci) {
            const uint32_t r_lo = uint32_t((uint64_t(num_rows) * ci) / n_chunks);
            const uint32_t r_hi = uint32_t((uint64_t(num_rows) * (ci + 1u)) / n_chunks);
            auto& ch = chunks[ci];
            ch.rel_off_f.reserve(r_hi - r_lo);

            for (uint32_t r = r_lo; r < r_hi; ++r) {
                const uint16_t* row = embed_bf16 + size_t(r) * kHuff8EmbedCols;
                uint8_t* sm = out.sm_u8.data() + size_t(r) * kHuff8EmbedCols;
                bool wide_hdr = false;
                for (uint32_t s = 0u; s < kHuff8EmbedStreams; ++s) {
                    streams[s].clear();
                    MsbBitWriter bw{streams[s]};
                    const uint32_t c0 = s * kHuff8EmbedPerStream;
                    for (uint32_t i = 0u; i < kHuff8EmbedPerStream; ++i) {
                        const uint16_t bf = row[c0 + i];
                        sm[c0 + i] = uint8_t(((bf >> 8u) & 0x80u) | (bf & 0x7Fu));
                        const uint8_t exp8 = uint8_t((bf >> 7u) & 0xFFu);
                        const uint8_t ln = cb.len[exp8];
                        if (ln > 0u) {
                            bw.write_bits(cb.code[exp8], ln);
                        } else {
                            bw.write_bits(cb.esc_code, cb.esc_len);
                            bw.write_bits(exp8, 8u);
                            ++ch.escapes;
                        }
                    }
                    bw.flush_byte();
                    const uint32_t slen = uint32_t(streams[s].size());
                    if (slen > ch.max_stream) ch.max_stream = slen;
                    if (s < 31u && slen > wide_hdr_threshold) {
                        wide_hdr = true;
                    }
                    if (s < 31u && slen > 65535u) {
                        throw std::overflow_error("pack_huff8_embed: stream exceeded uint16_t (65535 B)");
                    }
                }
                const uint64_t rel = uint64_t(ch.bytes.size()) | (wide_hdr ? kHuff8WideHdrFlag : 0ULL);
                ch.rel_off_f.push_back(rel);
                if (wide_hdr) {
                    ++ch.wide_rows;
                    for (uint32_t s = 0u; s < 31u; ++s) {
                        const uint16_t slen = uint16_t(streams[s].size());
                        ch.bytes.push_back(uint8_t(slen & 0xFFu));
                        ch.bytes.push_back(uint8_t((slen >> 8u) & 0xFFu));
                    }
                } else {
                    for (uint32_t s = 0u; s < 31u; ++s) {
                        ch.bytes.push_back(uint8_t(streams[s].size()));
                    }
                }
                for (uint32_t s = 0u; s < kHuff8EmbedStreams; ++s) {
                    ch.bytes.insert(ch.bytes.end(), streams[s].begin(), streams[s].end());
                }
            }
        }
    });

    uint64_t off = 0u;
    for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
        const uint32_t r_lo = uint32_t((uint64_t(num_rows) * ci) / n_chunks);
        const auto& ch = chunks[ci];
        for (size_t i = 0u; i < ch.rel_off_f.size(); ++i) {
            const uint64_t flag = ch.rel_off_f[i] & kHuff8WideHdrFlag;
            const uint64_t rel  = ch.rel_off_f[i] & ~kHuff8WideHdrFlag;
            out.row_off_f[r_lo + i] = (off + rel) | flag;
        }
        out.total_escapes += ch.escapes;
        out.wide_hdr_rows += ch.wide_rows;
        if (ch.max_stream > out.max_stream_bytes) out.max_stream_bytes = ch.max_stream;
        off += ch.bytes.size();
    }
    out.payload_bytes = off;
    out.huff_stream.reserve(size_t(off) + kHuff8GuardBytes);
    for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
        out.huff_stream.insert(out.huff_stream.end(), chunks[ci].bytes.begin(), chunks[ci].bytes.end());
    }
    out.huff_stream.resize(size_t(off) + kHuff8GuardBytes, 0u);
    return out;
}

void unpack_huff8_embed_row_bf16(
    const Huff8EmbedPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[kDim])
{
    const uint64_t rof = packed.row_off_f[row_id];
    const bool wide_hdr = (rof & kHuff8WideHdrFlag) != 0ULL;
    const size_t rp_off = static_cast<size_t>(rof & ~kHuff8WideHdrFlag);
    const uint8_t* payload = packed.huff_stream.data() + rp_off + (wide_hdr ? 62u : 31u);

    uint32_t cur_off = 0u;
    for (uint32_t s = 0u; s < kHuff8EmbedStreams; ++s) {
        const uint8_t* bs = payload + cur_off;
        if (s < 31u) {
            const uint32_t slen = wide_hdr
                ? (uint32_t(packed.huff_stream[rp_off + s * 2u]) |
                   (uint32_t(packed.huff_stream[rp_off + s * 2u + 1u]) << 8u))
                : uint32_t(packed.huff_stream[rp_off + s]);
            cur_off += slen;
        }
        uint32_t bb = (uint32_t(bs[0]) << 24u) | (uint32_t(bs[1]) << 16u) |
                      (uint32_t(bs[2]) << 8u)  | uint32_t(bs[3]);
        uint32_t bp = 4u;
        int32_t avail = 32;
        const uint32_t c0 = s * kHuff8EmbedPerStream;
        const uint8_t* sm = packed.sm_u8.data() + size_t(row_id) * kHuff8EmbedCols + c0;
        for (uint32_t i = 0u; i < kHuff8EmbedPerStream; ++i) {
            if (avail < 16) {
                bb |= (uint32_t(bs[bp++]) << uint32_t(24 - avail));
                avail += 8;
                bb |= (uint32_t(bs[bp++]) << uint32_t(24 - avail));
                avail += 8;
            }
            const uint32_t peek = bb >> 24u;
            const uint32_t entry = uint32_t(packed.huff_lut[peek]);
            const uint32_t clen = (entry >> 8u) & 0xFu;
            bb <<= clen;
            avail -= int32_t(clen);
            uint32_t exp8 = entry & 0xFFu;
            if ((entry & 0x1000u) != 0u) {
                if (avail < 8) {
                    bb |= (uint32_t(bs[bp++]) << uint32_t(24 - avail));
                    avail += 8;
                }
                exp8 = bb >> 24u;
                bb <<= 8u;
                avail -= 8;
            }
            const uint32_t sv = uint32_t(sm[i]);
            out_bf16[c0 + i] = uint16_t(((sv & 0x80u) << 8u) | (exp8 << 7u) | (sv & 0x7Fu));
        }
    }
}

size_t verify_huff8_embed_exact(
    const uint16_t* embed_bf16,
    const Huff8EmbedPacked& packed)
{
    size_t diffs = 0u;
    uint16_t got[kDim];
    for (uint32_t r = 0u; r < packed.num_rows; ++r) {
        unpack_huff8_embed_row_bf16(packed, r, got);
        const uint16_t* exp = embed_bf16 + size_t(r) * kDim;
        for (uint32_t i = 0u; i < kDim; ++i) {
            if (got[i] != exp[i]) ++diffs;
        }
    }
    return diffs;
}

uint64_t huff8_embed_footprint_bytes(const Huff8EmbedPacked& packed) {
    return uint64_t(packed.sm_u8.size())
         + packed.payload_bytes
         + uint64_t(packed.row_off_f.size()) * sizeof(uint64_t)
         + uint64_t(packed.huff_lut.size()) * sizeof(uint16_t);
}

// ----------------------------------------------------------------------------
// W0-D4-4 Gated FP6_E2M3_nz_03125 / nz_0625_MSE
// ----------------------------------------------------------------------------
Fp6E2m3NzPacked pack_fp6_e2m3_nz_rows(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    float pos0_floor,
    bool use_mse_scale,
    uint8_t base_exp,
    uint32_t num_threads)
{
    Fp6E2m3NzPacked out;
    out.num_rows = num_rows;
    out.base_exp = base_exp;
    out.pos0_floor = pos0_floor;
    out.use_mse_scale = use_mse_scale;
    out.pos_lut32 = make_e2m3_nz_pos_lut(pos0_floor);
    for (int s = 0; s < 4; ++s) {
        const float sc = std::ldexp(1.0f, int(base_exp) + s - 127);
        for (int i = 0; i < 32; ++i) {
            out.mag_bf16_lut128[size_t(s * 32 + i)] =
                f32_to_bf16_rne_local(out.pos_lut32[size_t(i)] * sc) & 0x7FFFu;
        }
    }
    out.pk6.assign(size_t(num_rows) * 192u, 0u);
    out.scales_2b.assign((size_t(num_rows) + 3u) / 4u, 0u);

    const uint32_t nt = resolve_threads(num_threads, num_rows);
    std::vector<double> t_sig(nt, 0.0), t_err(nt, 0.0), t_max(nt, 0.0);
    std::vector<uint64_t> t_zuf(nt, 0u), t_clp(nt, 0u);
    std::vector<uint8_t> row_s2(num_rows, 0u);

    parallel_for_ranges(num_rows, nt, [&](uint32_t r_lo, uint32_t r_hi, uint32_t tid) {
        double sig = 0.0, err = 0.0, mx = 0.0;
        uint64_t zuf = 0u, clp = 0u;
        uint8_t codes[256];
        float vals[256];

        for (uint32_t r = r_lo; r < r_hi; ++r) {
            const uint8_t* wr = w_fp8 + size_t(r) * 256u;
            const uint8_t* sr = s8_ue8m0 + size_t(r) * 8u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 256u; ++i) {
                const uint16_t bf = fp8_e4m3_scaled_to_bf16_bits(wr[i], sr[i >> 5u]);
                const float v = bf16_to_f32_local(bf);
                vals[i] = v;
                amax = std::max(amax, std::fabs(v));
            }
            uint32_t best_s = 3u;
            if (use_mse_scale) {
                double best_mse = std::numeric_limits<double>::infinity();
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const float sc = std::ldexp(1.0f, int(base_exp) + int(s) - 127);
                    double mse = 0.0;
                    for (uint32_t i = 0u; i < 256u; ++i) {
                        bool iz = false, ic = false;
                        const uint32_t q = quant_pos_idx(std::fabs(vals[i]), out.pos_lut32, sc, iz, ic);
                        const float y = std::copysign(bf16_to_f32_local(out.mag_bf16_lut128[s * 32u + q]), vals[i]);
                        const double d = double(y) - double(vals[i]);
                        mse += d * d;
                    }
                    if (mse < best_mse) {
                        best_mse = mse;
                        best_s = s;
                    }
                }
            } else {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const float sc = std::ldexp(1.0f, int(base_exp) + int(s) - 127);
                    if (out.pos_lut32[31] * sc >= amax) {
                        best_s = s;
                        break;
                    }
                }
            }
            row_s2[r] = uint8_t(best_s);
            const float sc = std::ldexp(1.0f, int(base_exp) + int(best_s) - 127);
            for (uint32_t i = 0u; i < 256u; ++i) {
                bool iz = false, ic = false;
                const uint32_t q = quant_pos_idx(std::fabs(vals[i]), out.pos_lut32, sc, iz, ic);
                const uint8_t sg = (std::signbit(vals[i])) ? 32u : 0u;
                codes[i] = uint8_t(sg | q);
                if (iz && vals[i] != 0.0f) ++zuf;
                if (ic) ++clp;
                const float y = std::copysign(bf16_to_f32_local(out.mag_bf16_lut128[best_s * 32u + q]), vals[i]);
                const double e = double(y) - double(vals[i]);
                sig += double(vals[i]) * double(vals[i]);
                err += e * e;
                mx = std::max(mx, std::fabs(e));
            }
            const size_t dst_off = size_t(r) * 192u;
            for (uint32_t g = 0u; g < 64u; ++g) {
                const uint32_t c0 = codes[g * 4u + 0u];
                const uint32_t c1 = codes[g * 4u + 1u];
                const uint32_t c2 = codes[g * 4u + 2u];
                const uint32_t c3 = codes[g * 4u + 3u];
                out.pk6[dst_off + g * 3u + 0u] = uint8_t(c0 | ((c1 & 0x3u) << 6u));
                out.pk6[dst_off + g * 3u + 1u] = uint8_t((c1 >> 2u) | ((c2 & 0xFu) << 4u));
                out.pk6[dst_off + g * 3u + 2u] = uint8_t((c2 >> 4u) | (c3 << 2u));
            }
        }
        t_sig[tid] = sig;
        t_err[tid] = err;
        t_max[tid] = mx;
        t_zuf[tid] = zuf;
        t_clp[tid] = clp;
    });

    for (uint32_t r = 0u; r < num_rows; ++r) {
        out.scales_2b[r >> 2u] |= uint8_t((row_s2[r] & 3u) << ((r & 3u) * 2u));
    }
    double sig = 0.0, err = 0.0, mx = 0.0;
    for (uint32_t t = 0u; t < nt; ++t) {
        sig += t_sig[t];
        err += t_err[t];
        mx = std::max(mx, t_max[t]);
        out.zero_underflow += t_zuf[t];
        out.clip_elems += t_clp[t];
    }
    out.sqnr_db = (err > 0.0) ? (10.0 * std::log10(sig / err)) : 999.0;
    out.max_abs_err = mx;
    return out;
}

void unpack_fp6_e2m3_nz_row_bf16(
    const Fp6E2m3NzPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256])
{
    const uint32_t s2 = (uint32_t(packed.scales_2b[row_id >> 2u]) >> ((row_id & 3u) * 2u)) & 3u;
    const uint16_t* lut = packed.mag_bf16_lut128.data() + s2 * 32u;
    const size_t p_off = size_t(row_id) * 192u;
    for (uint32_t g = 0u; g < 64u; ++g) {
        const uint32_t b0 = uint32_t(packed.pk6[p_off + g * 3u + 0u]);
        const uint32_t b1 = uint32_t(packed.pk6[p_off + g * 3u + 1u]);
        const uint32_t b2 = uint32_t(packed.pk6[p_off + g * 3u + 2u]);
        const uint32_t c0 = b0 & 0x3Fu;
        const uint32_t c1 = ((b0 >> 6u) | (b1 << 2u)) & 0x3Fu;
        const uint32_t c2 = ((b1 >> 4u) | (b2 << 4u)) & 0x3Fu;
        const uint32_t c3 = (b2 >> 2u) & 0x3Fu;
        out_bf16[g * 4u + 0u] = uint16_t(lut[c0 & 31u] | ((c0 & 32u) << 10u));
        out_bf16[g * 4u + 1u] = uint16_t(lut[c1 & 31u] | ((c1 & 32u) << 10u));
        out_bf16[g * 4u + 2u] = uint16_t(lut[c2 & 31u] | ((c2 & 32u) << 10u));
        out_bf16[g * 4u + 3u] = uint16_t(lut[c3 & 31u] | ((c3 & 32u) << 10u));
    }
}

uint64_t fp6_e2m3_nz_footprint_bytes(const Fp6E2m3NzPacked& packed) {
    return uint64_t(packed.pk6.size()) + uint64_t(packed.scales_2b.size());
}

} // namespace omlx::v41::codecs
