// SPDX-License-Identifier: MIT
// UP6-P12: Engram Design B (16 KiB Self-Indexed SB-AoS) Implementation
// Exact bit-exact mirror of RT2-D5 w03 Canon-Mag-tANS12_2s encoder & forward-read decoder.

#include "engram_designb_pack.h"
#include "ecf4_engram_pack.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>

namespace omlx::v41::codecs {

namespace {

inline uint16_t canon_mag_from_fp8(uint8_t w_fp8, uint8_t s_ue8m0) {
    const uint16_t bf = fp8_e4m3_scaled_to_bf16_bits(w_fp8, s_ue8m0);
    return static_cast<uint16_t>(bf & 0x7FFFu);
}

inline uint32_t read_u32_le(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline void write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = uint8_t(v & 0xFFu);
    p[1] = uint8_t((v >> 8) & 0xFFu);
    p[2] = uint8_t((v >> 16) & 0xFFu);
    p[3] = uint8_t((v >> 24) & 0xFFu);
}

inline void encode_row_tans12_2s(
    const DesignBTansModel& model,
    const uint8_t* rw_fp8,
    const uint8_t* rs_ue8m0,
    std::vector<uint8_t>& out_bytes,
    uint64_t& esc_hits_out)
{
    uint8_t signs[kDesignBRowSignBytes]{};
    uint8_t syms[256];
    uint16_t raw_mags[256];
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint8_t w = rw_fp8[i];
        const uint8_t sc = rs_ue8m0[i >> 5];
        const uint16_t bf = fp8_e4m3_scaled_to_bf16_bits(w, sc);
        if ((bf & 0x8000u) != 0u) {
            signs[i >> 3] |= uint8_t(1u << (i & 7u));
        }
        const uint16_t mag = static_cast<uint16_t>(bf & 0x7FFFu);
        raw_mags[i] = mag;
        const uint8_t s = model.mag_to_sym[mag];
        syms[i] = s;
        if (s == model.esc_sym) {
            ++esc_hits_out;
        }
    }

    // Encode in reverse decode order (pair 127..0; stream 1 then stream 0)
    // matching RT2-D5 w03 scalar_tans2s_roundtrip_verify() verbatim.
    struct Emission {
        uint32_t val;
        uint32_t nbits;
    };
    std::vector<Emission> em;
    em.reserve(512);

    uint32_t st0 = 0u;
    uint32_t st1 = 0u;
    const uint32_t L = kDesignBLutSize;
    for (int pair = 127; pair >= 0; --pair) {
        for (int stream_idx = 1; stream_idx >= 0; --stream_idx) {
            const uint32_t idx = uint32_t(pair * 2 + stream_idx);
            const uint32_t s = syms[idx];
            const uint32_t st = (stream_idx == 1) ? st1 : st0;
            if (s == model.esc_sym) {
                em.push_back(Emission{uint32_t(raw_mags[idx]) & 0x7FFFu, 15u});
            }
            const uint32_t f = uint32_t(model.freq[s]);
            const uint32_t target = L + st;
            uint32_t k = target;
            uint32_t nb = 0u;
            while (k >= 2u * f) {
                k >>= 1;
                ++nb;
            }
            em.push_back(Emission{target - (k << nb), nb});
            const uint32_t st_new = model.sym_states[s][k - f];
            if (stream_idx == 1) {
                st1 = st_new;
            } else {
                st0 = st_new;
            }
        }
    }

    const uint32_t h24 = (st0 & 0xFFFu) | ((st1 & 0xFFFu) << 12);
    out_bytes.clear();
    out_bytes.reserve(kDesignBRowMetaBytes + 200u);
    out_bytes.insert(out_bytes.end(), signs, signs + kDesignBRowSignBytes);
    out_bytes.push_back(uint8_t(h24 & 0xFFu));
    out_bytes.push_back(uint8_t((h24 >> 8) & 0xFFu));
    out_bytes.push_back(uint8_t((h24 >> 16) & 0xFFu));

    // Reverse-pack emissions into forward-read LSB-first bitstream
    uint64_t bb = 0ULL;
    uint32_t nb_acc = 0u;
    for (auto it = em.rbegin(); it != em.rend(); ++it) {
        bb |= (uint64_t(it->val) << nb_acc);
        nb_acc += it->nbits;
        while (nb_acc >= 8u) {
            out_bytes.push_back(uint8_t(bb & 0xFFu));
            bb >>= 8;
            nb_acc -= 8u;
        }
    }
    if (nb_acc > 0u) {
        out_bytes.push_back(uint8_t(bb & 0xFFu));
    }
}

} // namespace

DesignBTansModel DesignBTansModel::build_from_hist(const uint64_t hist[32768], uint32_t top_syms) {
    DesignBTansModel m;
    const uint32_t cap_top = std::min<uint32_t>(top_syms, 254u);
    std::array<uint32_t, 32768> order{};
    std::iota(order.begin(), order.end(), 0u);
    std::partial_sort(order.begin(), order.begin() + cap_top, order.end(),
                      [&](uint32_t a, uint32_t b) {
                          if (hist[a] != hist[b]) return hist[a] > hist[b];
                          return a < b;
                      });

    uint32_t n_syms = 0u;
    uint64_t tot = 0ULL;
    uint64_t top_sum = 0ULL;
    for (uint32_t i = 0u; i < 32768u; ++i) tot += hist[i];
    m.mag_to_sym.fill(uint8_t(cap_top));
    m.mag_bf16.fill(0u);
    for (uint32_t i = 0u; i < cap_top; ++i) {
        const uint32_t mag = order[i];
        m.mag_to_sym[mag] = uint8_t(i);
        m.mag_bf16[i] = uint16_t(mag);
        top_sum += hist[mag];
        ++n_syms;
    }
    const uint32_t S = n_syms + 1u; // + escape symbol
    m.esc_sym = n_syms;
    m.dec.esc_sym = m.esc_sym;
    std::memcpy(m.dec.mag_bf16, m.mag_bf16.data(), sizeof(m.dec.mag_bf16));

    std::vector<uint64_t> counts(S, 0ULL);
    for (uint32_t i = 0u; i < n_syms; ++i) counts[i] = hist[order[i]];
    counts[m.esc_sym] = std::max<uint64_t>(1ULL, (tot >= top_sum) ? (tot - top_sum) : 1ULL);
    const uint64_t ctot = std::accumulate(counts.begin(), counts.end(), 0ULL);

    const int32_t L = int32_t(kDesignBLutSize);
    m.freq.fill(0);
    int32_t assigned = int32_t(S);
    const double rem = double(L - int32_t(S));
    std::vector<std::pair<double, uint32_t>> frac(S);
    for (uint32_t s = 0u; s < S; ++s) {
        const double ideal = (ctot > 0ULL) ? (double(counts[s]) * rem / double(ctot)) : 0.0;
        const int32_t add = int32_t(std::floor(ideal));
        m.freq[s] = 1 + add;
        assigned += add;
        frac[s] = {ideal - double(add), s};
    }
    std::sort(frac.begin(), frac.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second > b.second;
    });
    for (int32_t i = 0; i < L - assigned; ++i) {
        m.freq[frac[size_t(i)].second] += 1;
    }

    // Spread table matching w03_engram_codecs_and_fp6_q6_audit.cpp:154-207
    std::array<uint8_t, kDesignBLutSize> spread{};
    const uint32_t step = (kDesignBLutSize >> 1) + (kDesignBLutSize >> 3) + 3u; // 2563
    uint32_t pos = 0u;
    for (uint32_t s = 0u; s < S; ++s) {
        for (int32_t i = 0; i < m.freq[s]; ++i) {
            spread[pos] = uint8_t(s);
            pos = (pos + step) & (kDesignBLutSize - 1u);
        }
    }

    m.sym_states.assign(S, {});
    std::vector<int32_t> next_k(S);
    for (uint32_t s = 0u; s < S; ++s) {
        m.sym_states[s].resize(size_t(m.freq[s]));
        next_k[s] = m.freq[s];
    }
    for (uint32_t x = 0u; x < kDesignBLutSize; ++x) {
        const uint32_t s = spread[x];
        const int32_t k = next_k[s]++;
        m.sym_states[s][size_t(k - m.freq[s])] = uint16_t(x);
        uint32_t nb = 0u;
        while ((uint32_t(k) << nb) < kDesignBLutSize) {
            ++nb;
        }
        const uint32_t next_base = (uint32_t(k) << nb) - kDesignBLutSize;
        m.dec.dec_lut[x] = s | (nb << 8) | (next_base << 16);
    }
    return m;
}

DesignBSlabPlan plan_designb_7set_slabs(uint32_t l1_rows, uint32_t l14_rows, uint32_t k_rows) {
    DesignBSlabPlan plan;
    plan.k_rows = designb_is_valid_k(k_rows) ? k_rows : 76u;
    plan.num_slabs = kEngramTotalResidencySets;
    const uint32_t K = plan.k_rows;

    auto fill_bounds = [&](uint32_t n_rows, std::array<uint32_t, 8>& bounds, std::array<uint64_t, 7>& blks) {
        const uint64_t total_blks = (uint64_t(n_rows) + K - 1u) / K;
        bounds[0] = 0u;
        for (uint32_t s = 1u; s < plan.num_slabs; ++s) {
            const uint64_t sb = (total_blks * s) / plan.num_slabs;
            bounds[s] = static_cast<uint32_t>(std::min<uint64_t>(sb * K, uint64_t(n_rows)));
        }
        bounds[plan.num_slabs] = n_rows;
        for (uint32_t s = 0u; s < plan.num_slabs; ++s) {
            const uint64_t rcnt = bounds[s + 1u] - bounds[s];
            blks[s] = (rcnt + K - 1u) / K;
        }
    };
    fill_bounds(l1_rows, plan.l1_row_bounds, plan.l1_block_counts);
    fill_bounds(l14_rows, plan.l14_row_bounds, plan.l14_block_counts);
    return plan;
}

bool compute_designb_minimax_base_stride(
    const uint32_t* row_lens,
    uint32_t k_rows,
    uint8_t& out_base_stride,
    std::vector<int8_t>& out_dev,
    uint32_t& out_max_abs_dev)
{
    out_dev.assign(k_rows, 0);
    if (k_rows == 0u || !row_lens) {
        out_base_stride = 0u;
        out_max_abs_dev = 0u;
        return true;
    }

    std::vector<int32_t> cum(k_rows, 0);
    for (uint32_t j = 1u; j < k_rows; ++j) {
        cum[j] = cum[j - 1u] + int32_t(row_lens[j - 1u]);
    }

    int32_t best_bs = 0;
    int32_t best_max = std::numeric_limits<int32_t>::max();
    for (int32_t bs = 0; bs <= 255; ++bs) {
        int32_t cur_max = 0;
        for (uint32_t j = 0u; j < k_rows; ++j) {
            const int32_t d = cum[j] - int32_t(j) * bs;
            const int32_t ad = (d < 0) ? -d : d;
            if (ad > cur_max) cur_max = ad;
            if (cur_max >= best_max) break;
        }
        if (cur_max < best_max) {
            best_max = cur_max;
            best_bs = bs;
        }
    }

    out_base_stride = uint8_t(best_bs);
    out_max_abs_dev = uint32_t(best_max);
    if (best_max <= 127) {
        for (uint32_t j = 0u; j < k_rows; ++j) {
            out_dev[j] = int8_t(cum[j] - int32_t(j) * best_bs);
        }
        return true;
    }
    return false;
}

DesignBEngramPacked pack_designb_engram_rows(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    uint32_t k_rows,
    const DesignBTansModel* external_model,
    std::string* err_out)
{
    DesignBEngramPacked out;
    if (!w_fp8 || !s8_ue8m0 || num_rows == 0u || !designb_is_valid_k(k_rows)) {
        if (err_out) *err_out = "pack_designb_engram_rows: invalid input or K not in {74,75,76}";
        return out;
    }

    DesignBTansModel local_model;
    const DesignBTansModel* model = external_model;
    if (!model) {
        uint64_t hist[32768]{};
        for (uint32_t r = 0u; r < num_rows; ++r) {
            const uint8_t* rw = w_fp8 + size_t(r) * 256u;
            const uint8_t* rs = s8_ue8m0 + size_t(r) * 8u;
            for (uint32_t i = 0u; i < 256u; ++i) {
                hist[canon_mag_from_fp8(rw[i], rs[i >> 5])] += 1ULL;
            }
        }
        local_model = DesignBTansModel::build_from_hist(hist, kDesignBMaxTopSyms);
        model = &local_model;
    }

    out.num_rows = num_rows;
    out.k_rows = k_rows;
    out.mulhi_magic = designb_mulhi_magic(k_rows);
    out.num_blocks = (num_rows + k_rows - 1u) / k_rows;
    out.lut = model->dec;
    out.blocks.assign(size_t(out.num_blocks) * kDesignBBlockBytes + kDesignBSlabTailBytes, 0u);

    std::vector<std::vector<uint8_t>> row_blobs(k_rows);
    std::vector<uint32_t> row_lens(k_rows, 0u);
    std::vector<int8_t> dev(k_rows, 0);

    for (uint32_t b = 0u; b < out.num_blocks; ++b) {
        const uint32_t r0 = b * k_rows;
        const uint32_t r_cnt = std::min<uint32_t>(k_rows, num_rows - r0);
        uint32_t payload_sum = 0u;
        for (uint32_t j = 0u; j < r_cnt; ++j) {
            encode_row_tans12_2s(
                *model,
                w_fp8 + size_t(r0 + j) * 256u,
                s8_ue8m0 + size_t(r0 + j) * 8u,
                row_blobs[j],
                out.total_esc_hits);
            row_lens[j] = uint32_t(row_blobs[j].size());
            payload_sum += row_lens[j];
        }
        for (uint32_t j = r_cnt; j < k_rows; ++j) {
            row_blobs[j].clear();
            row_lens[j] = 0u;
        }

        uint8_t base_stride = 0u;
        uint32_t max_abs_dev = 0u;
        const bool dev_ok = compute_designb_minimax_base_stride(row_lens.data(), r_cnt, base_stride, dev, max_abs_dev);
        out.max_abs_dev = std::max(out.max_abs_dev, max_abs_dev);

        uint8_t* blk_ptr = out.blocks.data() + size_t(b) * kDesignBBlockBytes;
        DesignBBlockHeader hdr{};
        if (payload_sum <= kDesignBMaxCapBytes && dev_ok) {
            hdr.ovf_idx = 0u;
            hdr.base_stride = base_stride;
            hdr.blk_flags = 0u;
            hdr.reserved = 0u;
            std::memcpy(blk_ptr, &hdr, sizeof(hdr));
            std::memcpy(blk_ptr + kDesignBHeaderBytes, dev.data(), r_cnt);
            uint32_t cur = kDesignBPayloadOffset;
            for (uint32_t j = 0u; j < r_cnt; ++j) {
                std::memcpy(blk_ptr + cur, row_blobs[j].data(), row_lens[j]);
                cur += row_lens[j];
            }
        } else {
            // Whole-block overflow spill into ovf_pool (4-byte aligned; 4 B row_off[K+1] + payloads)
            const size_t base_off = (out.ovf_pool.size() + 3u) & ~size_t(3u);
            if (base_off > out.ovf_pool.size()) {
                out.ovf_pool.resize(base_off, 0u);
            }
            const uint32_t ovf_idx = uint32_t(out.ovf_offsets.size());
            out.ovf_offsets.push_back(uint64_t(base_off));
            hdr.ovf_idx = ovf_idx;
            hdr.base_stride = 0u;
            hdr.blk_flags = kDesignBBlkOverflow;
            hdr.reserved = 0u;
            std::memcpy(blk_ptr, &hdr, sizeof(hdr));

            out.ovf_pool.resize(base_off + size_t(k_rows + 1u) * 4u + payload_sum, 0u);
            uint32_t cur = 0u;
            for (uint32_t j = 0u; j < k_rows; ++j) {
                write_u32_le(out.ovf_pool.data() + base_off + size_t(j) * 4u, cur);
                if (j < r_cnt && row_lens[j] > 0u) {
                    std::memcpy(out.ovf_pool.data() + base_off + size_t(k_rows + 1u) * 4u + cur,
                                row_blobs[j].data(), row_lens[j]);
                    cur += row_lens[j];
                }
            }
            write_u32_le(out.ovf_pool.data() + base_off + size_t(k_rows) * 4u, cur);
            ++out.overflow_blocks;
        }
    }

    // Ensure 64 B zero guard tail on overflow pool as well
    out.ovf_pool.resize(out.ovf_pool.size() + kDesignBSlabTailBytes, 0u);
    return out;
}

void unpack_designb_engram_row_bf16(
    const DesignBEngramPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256],
    uint32_t* out_overread_bytes)
{
    const uint32_t K = packed.k_rows;
    const uint32_t blk = designb_div_k_mulhi(row_id, K);
    const uint32_t j = row_id - blk * K;

    const uint8_t* blk_ptr = packed.blocks.data() + size_t(blk) * kDesignBBlockBytes;
    DesignBBlockHeader hdr{};
    std::memcpy(&hdr, blk_ptr, sizeof(hdr));

    const uint8_t* row_ptr = nullptr;
    uint32_t row_bytes = 0u;
    if ((hdr.blk_flags & kDesignBBlkOverflow) == 0u) {
        const uint32_t r_cnt = std::min<uint32_t>(K, packed.num_rows - blk * K);
        const int8_t* devs = reinterpret_cast<const int8_t*>(blk_ptr + kDesignBHeaderBytes);
        const int32_t rel0 = int32_t(j) * int32_t(hdr.base_stride) + int32_t(devs[j]);
        row_ptr = blk_ptr + kDesignBPayloadOffset + size_t(rel0);
        if (j + 1u < r_cnt) {
            const int32_t rel1 = int32_t(j + 1u) * int32_t(hdr.base_stride) + int32_t(devs[j + 1u]);
            row_bytes = uint32_t(std::max<int32_t>(0, rel1 - rel0));
        } else {
            row_bytes = uint32_t(kDesignBPayloadOffset + kDesignBMaxCapBytes - (kDesignBPayloadOffset + uint32_t(rel0)));
        }
    } else {
        const uint64_t base_off = packed.ovf_offsets[hdr.ovf_idx];
        const uint8_t* op = packed.ovf_pool.data() + base_off;
        const uint32_t off0 = read_u32_le(op + size_t(j) * 4u);
        const uint32_t off1 = read_u32_le(op + size_t(j + 1u) * 4u);
        row_ptr = op + size_t(K + 1u) * 4u + off0;
        row_bytes = off1 - off0;
    }

    uint8_t signs[kDesignBRowSignBytes];
    std::memcpy(signs, row_ptr, kDesignBRowSignBytes);
    const uint8_t* h24p = row_ptr + kDesignBRowSignBytes;
    const uint32_t h24 = uint32_t(h24p[0]) | (uint32_t(h24p[1]) << 8) | (uint32_t(h24p[2]) << 16);
    uint32_t st0 = h24 & 0xFFFu;
    uint32_t st1 = (h24 >> 12) & 0xFFFu;

    const uint8_t* bs = row_ptr + kDesignBRowMetaBytes;
    uint32_t dbb = read_u32_le(bs);
    uint32_t dnb = 32u;
    uint32_t dbp = 4u;
    uint32_t max_touched = 4u;

    const uint32_t esc_sym = packed.lut.esc_sym;
    auto dec_one = [&](uint32_t& st) -> uint16_t {
        if (dnb <= 16u) {
            const uint32_t lo = bs[dbp];
            const uint32_t hi = bs[dbp + 1u];
            if (dbp + 2u > max_touched) max_touched = dbp + 2u;
            dbp += 2u;
            dbb |= ((lo | (hi << 8)) << dnb);
            dnb += 16u;
        }
        const uint32_t e = packed.lut.dec_lut[st];
        const uint32_t sym = e & 0xFFu;
        const uint32_t nbits = (e >> 8) & 0xFu;
        const uint32_t mask = (nbits == 0u) ? 0u : ((1u << nbits) - 1u);
        const uint32_t bits = dbb & mask;
        dbb >>= nbits;
        dnb -= nbits;
        st = ((e >> 16) & 0xFFFu) + bits;
        if (sym == esc_sym) {
            if (dnb <= 16u) {
                const uint32_t lo = bs[dbp];
                const uint32_t hi = bs[dbp + 1u];
                if (dbp + 2u > max_touched) max_touched = dbp + 2u;
                dbp += 2u;
                dbb |= ((lo | (hi << 8)) << dnb);
                dnb += 16u;
            }
            const uint16_t raw = uint16_t(dbb & 0x7FFFu);
            dbb >>= 15;
            dnb -= 15u;
            return raw;
        }
        return packed.lut.mag_bf16[sym];
    };

    for (uint32_t pair = 0u; pair < 128u; ++pair) {
        const uint16_t m0 = dec_one(st0);
        const uint16_t m1 = dec_one(st1);
        const uint32_t i0 = pair * 2u;
        const uint32_t i1 = i0 + 1u;
        const uint16_t s0 = ((signs[i0 >> 3] >> (i0 & 7u)) & 1u) ? 0x8000u : 0u;
        const uint16_t s1 = ((signs[i1 >> 3] >> (i1 & 7u)) & 1u) ? 0x8000u : 0u;
        out_bf16[i0] = uint16_t(s0 | m0);
        out_bf16[i1] = uint16_t(s1 | m1);
    }

    if (out_overread_bytes) {
        const uint32_t payload_len = (row_bytes > kDesignBRowMetaBytes) ? (row_bytes - kDesignBRowMetaBytes) : 0u;
        *out_overread_bytes = (max_touched > payload_len) ? (max_touched - payload_len) : 0u;
    }
}

size_t verify_designb_engram_exact(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    const DesignBEngramPacked& packed,
    uint32_t* out_max_overread)
{
    size_t diffs = 0u;
    uint32_t max_ov = 0u;
    uint16_t dec_bf16[256];
    for (uint32_t r = 0u; r < packed.num_rows; ++r) {
        uint32_t ov = 0u;
        unpack_designb_engram_row_bf16(packed, r, dec_bf16, &ov);
        if (ov > max_ov) max_ov = ov;
        const uint8_t* rw = w_fp8 + size_t(r) * 256u;
        const uint8_t* rs = s8_ue8m0 + size_t(r) * 8u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint16_t exp_bf16 = fp8_e4m3_scaled_to_bf16_bits(rw[i], rs[i >> 5]);
            if (dec_bf16[i] != exp_bf16) {
                ++diffs;
            }
        }
    }
    if (out_max_overread) *out_max_overread = max_ov;
    return diffs;
}

} // namespace omlx::v41::codecs
