// SPDX-License-Identifier: MIT
// Campaign UP-6 Pillar 1 (UP6-P1): Strictly Lossless Dense MXFP8 Dual-View CPU Packers & Verifiers

#include "dense_geo4t_pack.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>

namespace omlx::v41::codecs {

namespace {

inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t gz_load_bits32_cpu(const uint32_t* base, size_t word_cap, uint32_t bit_off, bool& oob) noexcept {
    const size_t w = size_t(bit_off >> 5);
    const uint32_t b = bit_off & 31u;
    if (w >= word_cap) {
        oob = true;
        return 0u;
    }
    const uint32_t lo = base[w];
    if (b == 0u) return lo;
    if (w + 1u >= word_cap) {
        oob = true;
        return 0u;
    }
    return (lo >> b) | (base[w + 1u] << (32u - b));
}

struct Core5InvTable {
    std::array<uint8_t, 256> inv{};
    Core5InvTable() {
        inv.fill(31u);
        for (uint8_t i = 0u; i < 31u; ++i) {
            const uint8_t b = uint8_t((kPairCore5LutWords[i >> 2] >> ((i & 3u) * 8u)) & 0xFFu);
            inv[b] = i;
        }
    }
};

const Core5InvTable& core5_inv_table() noexcept {
    static const Core5InvTable kTbl;
    return kTbl;
}

inline uint32_t choose_best_shift_pair5b(const uint8_t* row_fp8, uint32_t k_cols) noexcept {
    const auto& inv = core5_inv_table().inv;
    uint32_t best_s = 0u;
    uint32_t best_hits = 0u;
    for (uint32_t s = 0u; s < 8u; ++s) {
        uint32_t hits = 0u;
        for (uint32_t k = 0u; k < k_cols; k += 2u) {
            const uint32_t e0 = (((row_fp8[k] >> 3) & 0xFu) + s) & 0xFu;
            const uint32_t e1 = (((row_fp8[k + 1u] >> 3) & 0xFu) + s) & 0xFu;
            if (inv[(e0 << 4) | e1] < 31u) ++hits;
        }
        if (hits > best_hits) {
            best_hits = hits;
            best_s = s;
        }
    }
    return best_s;
}

inline uint32_t choose_best_shift_geo4t(const uint8_t* row_fp8, uint32_t k_cols) noexcept {
    static constexpr uint32_t kCost[16] = {
        7u, 7u, 7u, 7u, 7u, 7u, 7u, 7u, 7u, 3u, 2u, 1u, 0u, 0u, 1u, 7u
    };
    uint32_t hist[16] = {};
    for (uint32_t k = 0u; k < k_cols; ++k) {
        hist[(row_fp8[k] >> 3) & 0xFu] += 1u;
    }
    uint32_t best_s = 0u;
    uint64_t best_cost = std::numeric_limits<uint64_t>::max();
    for (uint32_t s = 0u; s < 8u; ++s) {
        uint64_t cost = 0u;
        for (uint32_t e = 0u; e < 16u; ++e) {
            cost += uint64_t(hist[e]) * uint64_t(kCost[(e + s) & 0xFu]);
        }
        if (cost < best_cost) {
            best_cost = cost;
            best_s = s;
        }
    }
    return best_s;
}

inline void write_bit_stream_u32(const std::vector<uint8_t>& bits, std::vector<uint32_t>& dst) {
    const size_t n_words = (bits.size() + 31u) / 32u;
    const size_t base = dst.size();
    dst.resize(base + n_words, 0u);
    for (size_t i = 0u; i < bits.size(); ++i) {
        if (bits[i]) dst[base + (i >> 5)] |= (1u << (i & 31u));
    }
}

inline void write_nibble_stream_u32(const std::vector<uint8_t>& nibs, std::vector<uint32_t>& dst) {
    const size_t n_words = (nibs.size() * 4u + 31u) / 32u;
    const size_t base = dst.size();
    dst.resize(base + n_words, 0u);
    for (size_t i = 0u; i < nibs.size(); ++i) {
        dst[base + (i >> 3)] |= (uint32_t(nibs[i] & 0xFu) << ((i & 7u) * 4u));
    }
}

inline bool set_err(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
    return false;
}

inline void append_aligned(std::vector<uint8_t>& buf, const void* src, size_t bytes, size_t align, uint32_t& out_off) {
    const size_t off = align_up(buf.size(), align);
    if (off > buf.size()) buf.resize(off, 0u);
    out_off = static_cast<uint32_t>(off);
    if (bytes > 0u) {
        const size_t prev = buf.size();
        buf.resize(prev + bytes);
        std::memcpy(buf.data() + prev, src, bytes);
    }
}

} // namespace

uint8_t pair5b_core5_lut_lookup(uint8_t e01_enc) noexcept {
    return core5_inv_table().inv[e01_enc];
}

uint8_t pair5b_core5_lut_byte(uint8_t c5) noexcept {
    if (c5 >= 31u) return 0u;
    return uint8_t((kPairCore5LutWords[c5 >> 2] >> ((c5 & 3u) * 8u)) & 0xFFu);
}

uint32_t pair5b_lanes_for_slot(DvMatrixSlot slot, uint32_t k_cols) noexcept {
    // 8-lane 256-wt chunks (4 rows/SG, register simd_shuffle_xor(8u) Q-RoPE, 0 B TGMem)
    // on wq_b, idx_wq_b, and shared_w2; 32-lane 1024-wt elsewhere.
    if (slot == kDvSlotWqB || slot == kDvSlotIdxWqB || slot == kDvSlotSharedW2) {
        return 8u;
    }
    return (k_cols % 1024u == 0u) ? 32u : 8u;
}

uint64_t Pair5bPacked::payload_bytes() const noexcept {
    return uint64_t(sm4.size()) * sizeof(uint32_t)
         + uint64_t(lo4.size()) * sizeof(uint32_t)
         + uint64_t(hi1.size()) * sizeof(uint16_t)
         + uint64_t(row_esc_off.size()) * sizeof(uint32_t)
         + uint64_t(esc_bytes.size()) * sizeof(uint8_t);
}

uint64_t Geo4tU32Packed::payload_bytes() const noexcept {
    return uint64_t(sm4.size()) * sizeof(uint32_t)
         + uint64_t(bm.size()) * sizeof(uint32_t)
         + uint64_t(blk_hdr.size()) * sizeof(uint32_t)
         + uint64_t(row_tail_off.size()) * sizeof(uint32_t)
         + uint64_t(tail_u32.size()) * sizeof(uint32_t);
}

// ============================================================================
// PAIR-5b-256/1024 + shift_r PACKER & BIT-EXACT UNPACKER
// ============================================================================
bool pack_dense_pair5b(
    const uint8_t* fp8_w,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t lanes_per_row,
    Pair5bPacked& out,
    int forced_shift_r,
    std::string* err_out)
{
    if (!fp8_w || n_rows == 0u || k_cols == 0u) {
        return set_err(err_out, "pack_dense_pair5b: null input or zero dimension");
    }
    if (lanes_per_row != 8u && lanes_per_row != 32u) {
        return set_err(err_out, "pack_dense_pair5b: lanes_per_row must be 8 or 32");
    }
    const uint32_t chunk_wts = lanes_per_row * 32u;
    if (k_cols % chunk_wts != 0u) {
        return set_err(err_out, "pack_dense_pair5b: k_cols must be a multiple of chunk_wts");
    }
    if (forced_shift_r > 7) {
        return set_err(err_out, "pack_dense_pair5b: forced_shift_r must be in [-1, 7]");
    }

    const uint32_t n_chunks = k_cols / chunk_wts;
    const uint32_t sm4_row_u32 = k_cols / 8u;
    const size_t total_lanes = size_t(n_rows) * size_t(n_chunks) * size_t(lanes_per_row);

    out = Pair5bPacked{};
    out.n_rows = n_rows;
    out.k_cols = k_cols;
    out.lanes_per_row = lanes_per_row;
    out.chunk_wts = chunk_wts;
    out.n_chunks = n_chunks;
    out.sm4.assign(size_t(n_rows) * size_t(sm4_row_u32), 0u);
    out.lo4.assign(total_lanes * 2u, 0u);
    out.hi1.assign(total_lanes, 0u);
    out.row_esc_off.assign(size_t(n_rows) + 1u, 0u);
    out.esc_bytes.clear();

    const auto& inv = core5_inv_table().inv;

    for (uint32_t r = 0u; r < n_rows; ++r) {
        const uint8_t* row = fp8_w + size_t(r) * size_t(k_cols);
        const uint32_t shift_r = (forced_shift_r >= 0)
            ? uint32_t(forced_shift_r)
            : choose_best_shift_pair5b(row, k_cols);

        const size_t esc_start = out.esc_bytes.size();
        if (esc_start > kDvRowOffMask) {
            return set_err(err_out, "pack_dense_pair5b: esc_bytes offset exceeds 29-bit row_esc_off limit");
        }
        out.row_esc_off[r] = uint32_t(esc_start) | (shift_r << kDvRowShiftBit);

        // Trimmed row-strided sm4[N, K/8]: 8 nibbles per uint32_t (4 uint32_t = uint4 per 32-wt lane)
        uint32_t* sm4_row = out.sm4.data() + size_t(r) * size_t(sm4_row_u32);
        for (uint32_t k = 0u; k < k_cols; ++k) {
            const uint8_t b = row[k];
            const uint32_t smv = ((uint32_t(b) >> 4) & 8u) | (uint32_t(b) & 7u);
            sm4_row[k >> 3] |= smv << ((k & 7u) * 4u);
        }

        // Encode lo4 (uint2/lane), hi1 (uint16/lane), and MANDATORY (ch, p, sub) pair-step-major esc_bytes!
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            const size_t chunk_lane_base = (size_t(r) * size_t(n_chunks) + size_t(ch)) * size_t(lanes_per_row);
            for (uint32_t p = 0u; p < 16u; ++p) {
                for (uint32_t sub = 0u; sub < lanes_per_row; ++sub) {
                    const uint32_t k0 = ch * chunk_wts + sub * 32u + p * 2u;
                    const uint32_t e0 = (((uint32_t(row[k0]) >> 3) & 0xFu) + shift_r) & 0xFu;
                    const uint32_t e1 = (((uint32_t(row[k0 + 1u]) >> 3) & 0xFu) + shift_r) & 0xFu;
                    const uint8_t e01 = uint8_t((e0 << 4) | e1);
                    const uint8_t c5 = inv[e01];
                    const size_t li = chunk_lane_base + size_t(sub);
                    out.lo4[li * 2u + (p >> 3)] |= uint32_t(c5 & 0xFu) << ((p & 7u) * 4u);
                    if (c5 & 0x10u) {
                        out.hi1[li] |= uint16_t(1u << p);
                    }
                    if (c5 == 31u) {
                        out.esc_bytes.push_back(e01);
                    }
                }
            }
        }
    }

    if (out.esc_bytes.size() > kDvRowOffMask) {
        return set_err(err_out, "pack_dense_pair5b: total esc_bytes exceeds 29-bit row_esc_off limit");
    }
    out.valid_esc_bytes = static_cast<uint32_t>(out.esc_bytes.size());
    out.row_esc_off[n_rows] = out.valid_esc_bytes;
    // +4 B zero sentinel pad
    out.esc_bytes.resize(out.esc_bytes.size() + 4u, 0u);
    return true;
}

bool unpack_dense_pair5b(const Pair5bPacked& packed, uint8_t* out_fp8, std::string* err_out) {
    if (!out_fp8) return set_err(err_out, "unpack_dense_pair5b: null output");
    if (packed.lanes_per_row != 8u && packed.lanes_per_row != 32u) {
        return set_err(err_out, "unpack_dense_pair5b: invalid lanes_per_row");
    }
    const uint32_t N = packed.n_rows;
    const uint32_t K = packed.k_cols;
    const uint32_t L = packed.lanes_per_row;
    const uint32_t chunk_wts = L * 32u;
    const uint32_t n_chunks = packed.n_chunks;
    const uint32_t sm4_row_u32 = K / 8u;

    for (uint32_t r = 0u; r < N; ++r) {
        const uint32_t reo = packed.row_esc_off[r];
        const uint32_t shift_r = (reo >> kDvRowShiftBit) & kDvRowShiftMask;
        uint32_t esc_cur = reo & kDvRowOffMask;
        const uint32_t esc_end = packed.row_esc_off[r + 1u] & kDvRowOffMask;
        const uint32_t* sm4_row = packed.sm4.data() + size_t(r) * size_t(sm4_row_u32);
        uint8_t* dst = out_fp8 + size_t(r) * size_t(K);

        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            const size_t chunk_lane_base = (size_t(r) * size_t(n_chunks) + size_t(ch)) * size_t(L);
            for (uint32_t p = 0u; p < 16u; ++p) {
                uint32_t ballot = 0u;
                uint8_t c5_arr[32] = {};
                for (uint32_t sub = 0u; sub < L; ++sub) {
                    const size_t li = chunk_lane_base + size_t(sub);
                    const uint32_t lo_w = packed.lo4[li * 2u + (p >> 3)];
                    const uint32_t hi_w = uint32_t(packed.hi1[li]);
                    const uint8_t c5 = uint8_t(((lo_w >> ((p & 7u) * 4u)) & 0xFu) | (((hi_w >> p) & 1u) << 4));
                    c5_arr[sub] = c5;
                    if (c5 == 31u) ballot |= (1u << sub);
                }
                for (uint32_t sub = 0u; sub < L; ++sub) {
                    uint8_t e01 = 0u;
                    if (c5_arr[sub] == 31u) {
                        const uint32_t rank = uint32_t(std::popcount(ballot & ((1u << sub) - 1u)));
                        const uint32_t idx = esc_cur + rank;
                        if (idx >= esc_end || idx >= packed.valid_esc_bytes) {
                            return set_err(err_out, "unpack_dense_pair5b: escape index OOB");
                        }
                        e01 = packed.esc_bytes[idx];
                    } else {
                        e01 = pair5b_core5_lut_byte(c5_arr[sub]);
                    }
                    const uint32_t e0_t = (((uint32_t(e01) >> 4) & 0xFu) - shift_r) & 0xFu;
                    const uint32_t e1_t = ((uint32_t(e01) & 0xFu) - shift_r) & 0xFu;
                    const uint32_t k0 = ch * chunk_wts + sub * 32u + p * 2u;
                    const uint32_t sm0 = (sm4_row[k0 >> 3] >> ((k0 & 7u) * 4u)) & 0xFu;
                    const uint32_t sm1 = (sm4_row[(k0 + 1u) >> 3] >> (((k0 + 1u) & 7u) * 4u)) & 0xFu;
                    dst[k0]      = uint8_t(((sm0 & 8u) << 4) | (e0_t << 3) | (sm0 & 7u));
                    dst[k0 + 1u] = uint8_t(((sm1 & 8u) << 4) | (e1_t << 3) | (sm1 & 7u));
                }
                esc_cur += uint32_t(std::popcount(ballot));
            }
        }
        if (esc_cur != esc_end) {
            return set_err(err_out, "unpack_dense_pair5b: row escape cursor mismatch");
        }
    }
    return true;
}

std::vector<uint8_t> serialize_pair5b_matrix(const Pair5bPacked& packed) {
    std::vector<uint8_t> blob;
    blob.resize(sizeof(DvMatrixHeader), 0u);

    DvMatrixHeader hdr{};
    hdr.magic = kDvMatrixMagic;
    hdr.codec = kDvCodecPair5b;
    hdr.n_rows = packed.n_rows;
    hdr.k_cols = packed.k_cols;
    hdr.lanes_per_row = packed.lanes_per_row;
    hdr.chunk_wts = packed.chunk_wts;
    hdr.n_chunks = packed.n_chunks;
    hdr.tail_count = packed.valid_esc_bytes;
    hdr.flags = 1u;

    append_aligned(blob, packed.sm4.data(), packed.sm4.size() * sizeof(uint32_t), 16u, hdr.sm4_off);
    append_aligned(blob, packed.lo4.data(), packed.lo4.size() * sizeof(uint32_t), 16u, hdr.plane1_off);
    append_aligned(blob, packed.hi1.data(), packed.hi1.size() * sizeof(uint16_t), 16u, hdr.plane2_off);
    append_aligned(blob, packed.row_esc_off.data(), packed.row_esc_off.size() * sizeof(uint32_t), 16u, hdr.row_off_off);
    append_aligned(blob, packed.esc_bytes.data(), packed.esc_bytes.size(), 16u, hdr.tail_off);

    const size_t total = align_up(blob.size(), 128u);
    blob.resize(total, 0u);
    hdr.total_bytes = static_cast<uint32_t>(total);
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    return blob;
}

// ============================================================================
// TRIMMED SplitZip-Geo-4T (u32) + shift_r PACKER & BIT-EXACT UNPACKER
// ============================================================================
bool pack_dense_geo4t_u32(
    const uint8_t* fp8_w,
    uint32_t n_rows,
    uint32_t k_cols,
    Geo4tU32Packed& out,
    int forced_shift_r,
    std::string* err_out)
{
    if (!fp8_w || n_rows == 0u || k_cols == 0u || (k_cols % 32u != 0u)) {
        return set_err(err_out, "pack_dense_geo4t_u32: null input or k_cols not multiple of 32");
    }
    if (forced_shift_r > 7) {
        return set_err(err_out, "pack_dense_geo4t_u32: forced_shift_r must be in [-1, 7]");
    }

    const uint32_t n_blk = (k_cols + 1023u) / 1024u;
    const uint32_t sm4_row_u32 = k_cols / 8u;
    const uint32_t bm_row_u32 = k_cols / 16u; // trimmed: 2 x u32 per 32-wt group, 0% pad for K%32==0!

    out = Geo4tU32Packed{};
    out.n_rows = n_rows;
    out.k_cols = k_cols;
    out.n_blk = n_blk;
    out.sm4.assign(size_t(n_rows) * size_t(sm4_row_u32), 0u);
    out.bm.assign(size_t(n_rows) * size_t(bm_row_u32), 0u);
    out.blk_hdr.assign(size_t(n_rows) * size_t(n_blk), 0u);
    out.row_tail_off.assign(size_t(n_rows) + 1u, 0u);
    out.tail_u32.clear();

    std::vector<uint8_t> s10, s11, s11b, esc;
    s10.reserve(1024);
    s11.reserve(1024);
    s11b.reserve(1024);
    esc.reserve(1024);

    for (uint32_t r = 0u; r < n_rows; ++r) {
        const uint8_t* row = fp8_w + size_t(r) * size_t(k_cols);
        const uint32_t shift_r = (forced_shift_r >= 0)
            ? uint32_t(forced_shift_r)
            : choose_best_shift_geo4t(row, k_cols);

        out.row_tail_off[r] = static_cast<uint32_t>(out.tail_u32.size());

        uint32_t* sm4_row = out.sm4.data() + size_t(r) * size_t(sm4_row_u32);
        uint32_t* bm_row = out.bm.data() + size_t(r) * size_t(bm_row_u32);

        for (uint32_t b = 0u; b < n_blk; ++b) {
            const uint32_t k_blk = b * 1024u;
            const uint32_t al = std::min<uint32_t>(32u, (k_cols - k_blk) / 32u);
            s10.clear();
            s11.clear();
            s11b.clear();
            esc.clear();

            for (uint32_t l = 0u; l < al; ++l) {
                const uint32_t k0 = k_blk + l * 32u;
                uint32_t b0 = 0u, b1 = 0u;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint8_t fp8 = row[k0 + j];
                    const uint32_t smv = ((uint32_t(fp8) >> 4) & 8u) | (uint32_t(fp8) & 7u);
                    sm4_row[(k0 + j) >> 3] |= smv << (((k0 + j) & 7u) * 4u);

                    const uint32_t e = (((uint32_t(fp8) >> 3) & 0xFu) + shift_r) & 0xFu;
                    if (e == 13u) {
                        // b0=0, b1=0
                    } else if (e == 12u) {
                        b0 |= (1u << j);
                    } else if (e == 11u || e == 14u) {
                        b1 |= (1u << j);
                        s10.push_back(uint8_t(e == 14u ? 1u : 0u));
                    } else {
                        b0 |= (1u << j);
                        b1 |= (1u << j);
                        if (e == 10u) {
                            s11.push_back(0u);
                        } else {
                            s11.push_back(1u);
                            if (e == 9u) {
                                s11b.push_back(0u);
                            } else {
                                s11b.push_back(1u);
                                esc.push_back(uint8_t(e));
                            }
                        }
                    }
                }
                const uint32_t lane_idx = (k_blk / 32u) + l;
                bm_row[lane_idx * 2u + 0u] = b0;
                bm_row[lane_idx * 2u + 1u] = b1;
            }

            const uint32_t w_s10  = uint32_t((s10.size() + 31u) / 32u);
            const uint32_t w_s11  = uint32_t((s11.size() + 31u) / 32u);
            const uint32_t w_s11b = uint32_t((s11b.size() + 31u) / 32u);
            const uint32_t w_esc  = uint32_t((esc.size() * 4u + 31u) / 32u);
            if (w_s10 > 63u || w_s11 > 63u || w_s11b > 63u || w_esc > 255u) {
                return set_err(err_out, "pack_dense_geo4t_u32: block stream word count overflows blk_hdr");
            }
            out.blk_hdr[size_t(r) * size_t(n_blk) + size_t(b)] =
                dv_pack_geo4t_hdr(w_s10, w_s11, w_s11b, w_esc, shift_r);

            write_bit_stream_u32(s10, out.tail_u32);
            write_bit_stream_u32(s11, out.tail_u32);
            write_bit_stream_u32(s11b, out.tail_u32);
            write_nibble_stream_u32(esc, out.tail_u32);
        }
    }

    out.valid_tail_words = static_cast<uint32_t>(out.tail_u32.size());
    out.row_tail_off[n_rows] = out.valid_tail_words;
    // Mandatory +4 B (1 x uint32_t) zero sentinel pad (guarantees 0 OOB for b != 0 reads on final word!).
    out.tail_u32.push_back(0u);
    return true;
}

bool unpack_dense_geo4t_u32(const Geo4tU32Packed& packed, uint8_t* out_fp8, std::string* err_out) {
    if (!out_fp8) return set_err(err_out, "unpack_dense_geo4t_u32: null output");
    const uint32_t N = packed.n_rows;
    const uint32_t K = packed.k_cols;
    const uint32_t n_blk = packed.n_blk;
    const uint32_t sm4_row_u32 = K / 8u;
    const uint32_t bm_row_u32 = K / 16u;
    const size_t word_cap = packed.tail_u32.size();
    bool oob = false;

    for (uint32_t r = 0u; r < N; ++r) {
        const uint32_t* sm4_row = packed.sm4.data() + size_t(r) * size_t(sm4_row_u32);
        const uint32_t* bm_row = packed.bm.data() + size_t(r) * size_t(bm_row_u32);
        uint32_t cur_w = packed.row_tail_off[r];
        uint8_t* dst = out_fp8 + size_t(r) * size_t(K);

        for (uint32_t b = 0u; b < n_blk; ++b) {
            const uint32_t k_blk = b * 1024u;
            const uint32_t al = std::min<uint32_t>(32u, (K - k_blk) / 32u);
            const uint32_t hdr = packed.blk_hdr[size_t(r) * size_t(n_blk) + size_t(b)];
            const uint32_t w_s10  = dv_geo4t_hdr_s10(hdr);
            const uint32_t w_s11  = dv_geo4t_hdr_s11(hdr);
            const uint32_t w_s11b = dv_geo4t_hdr_s11b(hdr);
            const uint32_t w_esc  = dv_geo4t_hdr_esc(hdr);
            const uint32_t shift_r = dv_geo4t_hdr_shift_r(hdr);

            const uint32_t off_w_s10  = cur_w;
            const uint32_t off_w_s11  = off_w_s10 + w_s10;
            const uint32_t off_w_s11b = off_w_s11 + w_s11;
            const uint32_t off_w_esc  = off_w_s11b + w_s11b;
            cur_w = off_w_esc + w_esc;

            if (cur_w > packed.valid_tail_words) {
                return set_err(err_out, "unpack_dense_geo4t_u32: block stream exceeds tail_u32");
            }

            uint32_t b0[32] = {}, b1[32] = {}, m10[32] = {}, m11[32] = {};
            uint32_t n10[32] = {}, n11[32] = {}, off10[32] = {}, off11[32] = {};
            uint32_t acc10 = 0u, acc11 = 0u;
            for (uint32_t l = 0u; l < al; ++l) {
                const uint32_t gi = (k_blk / 32u) + l;
                b0[l] = bm_row[gi * 2u + 0u];
                b1[l] = bm_row[gi * 2u + 1u];
                m10[l] = b1[l] & ~b0[l];
                m11[l] = b1[l] & b0[l];
                n10[l] = uint32_t(std::popcount(m10[l]));
                n11[l] = uint32_t(std::popcount(m11[l]));
                off10[l] = acc10;
                off11[l] = acc11;
                acc10 += n10[l];
                acc11 += n11[l];
            }

            // 4-scan prefix sums with gz_load_bits32 (b==0u safe)
            uint32_t s10c[32] = {}, s11c[32] = {}, s11bc[32] = {};
            uint32_t n11b[32] = {}, off11b[32] = {}, nesc[32] = {}, offesc[32] = {};
            uint32_t acc11b = 0u, acc_esc = 0u;
            for (uint32_t l = 0u; l < al; ++l) {
                if (n10[l]) {
                    s10c[l] = gz_load_bits32_cpu(packed.tail_u32.data(), word_cap, (off_w_s10 << 5) + off10[l], oob);
                }
                if (n11[l]) {
                    s11c[l] = gz_load_bits32_cpu(packed.tail_u32.data(), word_cap, (off_w_s11 << 5) + off11[l], oob);
                    const uint32_t mask11 = (n11[l] == 32u) ? 0xFFFFFFFFu : ((1u << n11[l]) - 1u);
                    n11b[l] = uint32_t(std::popcount(s11c[l] & mask11));
                }
                off11b[l] = acc11b;
                acc11b += n11b[l];
            }
            for (uint32_t l = 0u; l < al; ++l) {
                if (n11b[l]) {
                    s11bc[l] = gz_load_bits32_cpu(packed.tail_u32.data(), word_cap, (off_w_s11b << 5) + off11b[l], oob);
                    const uint32_t mask11b = (n11b[l] == 32u) ? 0xFFFFFFFFu : ((1u << n11b[l]) - 1u);
                    nesc[l] = uint32_t(std::popcount(s11bc[l] & mask11b));
                }
                offesc[l] = acc_esc;
                acc_esc += nesc[l];
            }
            if (oob) return set_err(err_out, "unpack_dense_geo4t_u32: OOB read during gz_load_bits32");

            for (uint32_t l = 0u; l < al; ++l) {
                const uint32_t k0 = k_blk + l * 32u;
                auto get_sm = [&](uint32_t j) noexcept -> uint32_t {
                    return (sm4_row[(k0 + j) >> 3] >> (((k0 + j) & 7u) * 4u)) & 0xFu;
                };
                // 0-tail (e_enc = 13 or 12)
                uint32_t m_fast = ~b1[l];
                while (m_fast) {
                    const uint32_t j = uint32_t(std::countr_zero(m_fast));
                    m_fast &= (m_fast - 1u);
                    const uint32_t e_enc = ((b0[l] >> j) & 1u) ? 12u : 13u;
                    const uint32_t e_t = (e_enc - shift_r) & 0xFu;
                    const uint32_t smv = get_sm(j);
                    dst[k0 + j] = uint8_t(((smv & 8u) << 4) | (e_t << 3) | (smv & 7u));
                }
                // 1-tail (e_enc = 11 or 14)
                uint32_t mm = m10[l], t10 = s10c[l];
                while (mm) {
                    const uint32_t j = uint32_t(std::countr_zero(mm));
                    mm &= (mm - 1u);
                    const uint32_t e_enc = (t10 & 1u) ? 14u : 11u;
                    t10 >>= 1;
                    const uint32_t e_t = (e_enc - shift_r) & 0xFu;
                    const uint32_t smv = get_sm(j);
                    dst[k0 + j] = uint8_t(((smv & 8u) << 4) | (e_t << 3) | (smv & 7u));
                }
                // 2+/3+/esc (e_enc = 10, 9, or 4-bit escape with esc_used == 8 refill!)
                mm = m11[l];
                uint32_t t11 = s11c[l], t11b = s11bc[l];
                uint32_t ebit = (off_w_esc << 5) + (offesc[l] << 2);
                uint32_t ec = nesc[l] ? gz_load_bits32_cpu(packed.tail_u32.data(), word_cap, ebit, oob) : 0u;
                uint32_t eu = 0u;
                while (mm) {
                    const uint32_t j = uint32_t(std::countr_zero(mm));
                    mm &= (mm - 1u);
                    uint32_t e_enc = 10u;
                    if (t11 & 1u) {
                        if (t11b & 1u) {
                            if (eu == 8u) {
                                ebit += 32u;
                                ec = gz_load_bits32_cpu(packed.tail_u32.data(), word_cap, ebit, oob);
                                eu = 0u;
                            }
                            e_enc = ec & 0xFu;
                            ec >>= 4;
                            eu += 1u;
                        } else {
                            e_enc = 9u;
                        }
                        t11b >>= 1;
                    }
                    t11 >>= 1;
                    const uint32_t e_t = (e_enc - shift_r) & 0xFu;
                    const uint32_t smv = get_sm(j);
                    dst[k0 + j] = uint8_t(((smv & 8u) << 4) | (e_t << 3) | (smv & 7u));
                }
                if (oob) return set_err(err_out, "unpack_dense_geo4t_u32: OOB read during escape refill");
            }
        }
    }
    return true;
}

std::vector<uint8_t> serialize_geo4t_u32_matrix(const Geo4tU32Packed& packed) {
    std::vector<uint8_t> blob;
    blob.resize(sizeof(DvMatrixHeader), 0u);

    DvMatrixHeader hdr{};
    hdr.magic = kDvMatrixMagic;
    hdr.codec = kDvCodecGeo4tU32;
    hdr.n_rows = packed.n_rows;
    hdr.k_cols = packed.k_cols;
    hdr.lanes_per_row = 32u;
    hdr.chunk_wts = 1024u;
    hdr.n_chunks = packed.n_blk;
    hdr.tail_count = packed.valid_tail_words;
    hdr.flags = 1u;

    append_aligned(blob, packed.sm4.data(), packed.sm4.size() * sizeof(uint32_t), 16u, hdr.sm4_off);
    append_aligned(blob, packed.bm.data(), packed.bm.size() * sizeof(uint32_t), 16u, hdr.plane1_off);
    append_aligned(blob, packed.blk_hdr.data(), packed.blk_hdr.size() * sizeof(uint32_t), 16u, hdr.plane2_off);
    append_aligned(blob, packed.row_tail_off.data(), packed.row_tail_off.size() * sizeof(uint32_t), 16u, hdr.row_off_off);
    append_aligned(blob, packed.tail_u32.data(), packed.tail_u32.size() * sizeof(uint32_t), 16u, hdr.tail_off);

    const size_t total = align_up(blob.size(), 128u);
    blob.resize(total, 0u);
    hdr.total_bytes = static_cast<uint32_t>(total);
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    return blob;
}

bool unpack_serialized_dv_matrix(const uint8_t* blob, size_t blob_bytes, uint8_t* out_fp8, std::string* err_out) {
    if (!blob || !out_fp8 || blob_bytes < sizeof(DvMatrixHeader)) {
        return set_err(err_out, "unpack_serialized_dv_matrix: invalid blob");
    }
    DvMatrixHeader hdr{};
    std::memcpy(&hdr, blob, sizeof(hdr));
    if (hdr.magic != kDvMatrixMagic || hdr.total_bytes > blob_bytes) {
        return set_err(err_out, "unpack_serialized_dv_matrix: bad magic or truncated header");
    }
    const size_t sm4_u32 = size_t(hdr.n_rows) * size_t(hdr.k_cols / 8u);
    if (hdr.codec == kDvCodecPair5b) {
        const size_t lanes = size_t(hdr.n_rows) * size_t(hdr.n_chunks) * size_t(hdr.lanes_per_row);
        const size_t esc_alloc = size_t(hdr.tail_count) + 4u;
        if (hdr.sm4_off + sm4_u32 * 4u > blob_bytes ||
            hdr.plane1_off + lanes * 8u > blob_bytes ||
            hdr.plane2_off + lanes * 2u > blob_bytes ||
            hdr.row_off_off + (size_t(hdr.n_rows) + 1u) * 4u > blob_bytes ||
            hdr.tail_off + esc_alloc > blob_bytes) {
            return set_err(err_out, "unpack_serialized_dv_matrix: PAIR-5b plane bounds exceed blob");
        }
        Pair5bPacked p{};
        p.n_rows = hdr.n_rows;
        p.k_cols = hdr.k_cols;
        p.lanes_per_row = hdr.lanes_per_row;
        p.chunk_wts = hdr.chunk_wts;
        p.n_chunks = hdr.n_chunks;
        p.valid_esc_bytes = hdr.tail_count;
        p.sm4.resize(sm4_u32);
        p.lo4.resize(lanes * 2u);
        p.hi1.resize(lanes);
        p.row_esc_off.resize(size_t(hdr.n_rows) + 1u);
        p.esc_bytes.resize(esc_alloc);
        std::memcpy(p.sm4.data(), blob + hdr.sm4_off, sm4_u32 * 4u);
        std::memcpy(p.lo4.data(), blob + hdr.plane1_off, lanes * 8u);
        std::memcpy(p.hi1.data(), blob + hdr.plane2_off, lanes * 2u);
        std::memcpy(p.row_esc_off.data(), blob + hdr.row_off_off, (size_t(hdr.n_rows) + 1u) * 4u);
        std::memcpy(p.esc_bytes.data(), blob + hdr.tail_off, esc_alloc);
        return unpack_dense_pair5b(p, out_fp8, err_out);
    }
    if (hdr.codec == kDvCodecGeo4tU32) {
        const size_t bm_u32 = size_t(hdr.n_rows) * size_t(hdr.k_cols / 16u);
        const size_t hdr_u32 = size_t(hdr.n_rows) * size_t(hdr.n_chunks);
        const size_t tail_alloc_u32 = size_t(hdr.tail_count) + 1u;
        if (hdr.sm4_off + sm4_u32 * 4u > blob_bytes ||
            hdr.plane1_off + bm_u32 * 4u > blob_bytes ||
            hdr.plane2_off + hdr_u32 * 4u > blob_bytes ||
            hdr.row_off_off + (size_t(hdr.n_rows) + 1u) * 4u > blob_bytes ||
            hdr.tail_off + tail_alloc_u32 * 4u > blob_bytes) {
            return set_err(err_out, "unpack_serialized_dv_matrix: Geo-4T plane bounds exceed blob");
        }
        Geo4tU32Packed g{};
        g.n_rows = hdr.n_rows;
        g.k_cols = hdr.k_cols;
        g.n_blk = hdr.n_chunks;
        g.valid_tail_words = hdr.tail_count;
        g.sm4.resize(sm4_u32);
        g.bm.resize(bm_u32);
        g.blk_hdr.resize(hdr_u32);
        g.row_tail_off.resize(size_t(hdr.n_rows) + 1u);
        g.tail_u32.resize(tail_alloc_u32);
        std::memcpy(g.sm4.data(), blob + hdr.sm4_off, sm4_u32 * 4u);
        std::memcpy(g.bm.data(), blob + hdr.plane1_off, bm_u32 * 4u);
        std::memcpy(g.blk_hdr.data(), blob + hdr.plane2_off, hdr_u32 * 4u);
        std::memcpy(g.row_tail_off.data(), blob + hdr.row_off_off, (size_t(hdr.n_rows) + 1u) * 4u);
        std::memcpy(g.tail_u32.data(), blob + hdr.tail_off, tail_alloc_u32 * 4u);
        return unpack_dense_geo4t_u32(g, out_fp8, err_out);
    }
    return set_err(err_out, "unpack_serialized_dv_matrix: unsupported codec");
}

// ============================================================================
// PER-LAYER CONTIGUOUS DUAL-VIEW SLAB BUILDER (LayerWeightPtrs::_reserved[4])
// ============================================================================
bool build_layer_dualview_slab(
    DvCodecKind codec,
    const DvMatrixInput* inputs,
    size_t num_inputs,
    std::vector<uint8_t>& slab_out,
    std::string* err_out)
{
    if (codec != kDvCodecPair5b && codec != kDvCodecGeo4tU32) {
        return set_err(err_out, "build_layer_dualview_slab: codec must be PAIR-5b or Geo-4T u32");
    }
    if (!inputs || num_inputs == 0u) {
        return set_err(err_out, "build_layer_dualview_slab: empty inputs");
    }

    slab_out.assign(sizeof(DvLayerSlabHeader), 0u);
    DvLayerSlabHeader sh{};
    sh.magic = kDvLayerSlabMagic;
    sh.codec = uint32_t(codec);

    for (size_t i = 0u; i < num_inputs; ++i) {
        const auto& inp = inputs[i];
        const uint32_t si = uint32_t(inp.slot);
        if (si >= kDvSlotCount) {
            return set_err(err_out, "build_layer_dualview_slab: invalid slot index");
        }
        if ((sh.present_mask & (1u << si)) != 0u) {
            return set_err(err_out, "build_layer_dualview_slab: duplicate matrix slot");
        }
        std::vector<uint8_t> mblob;
        if (codec == kDvCodecPair5b) {
            const uint32_t lanes = pair5b_lanes_for_slot(inp.slot, inp.k_cols);
            Pair5bPacked pk{};
            if (!pack_dense_pair5b(inp.fp8_w, inp.n_rows, inp.k_cols, lanes, pk, -1, err_out)) {
                return false;
            }
            mblob = serialize_pair5b_matrix(pk);
        } else {
            Geo4tU32Packed gk{};
            if (!pack_dense_geo4t_u32(inp.fp8_w, inp.n_rows, inp.k_cols, gk, -1, err_out)) {
                return false;
            }
            mblob = serialize_geo4t_u32_matrix(gk);
        }
        const size_t off = align_up(slab_out.size(), 128u);
        if (off + mblob.size() > std::numeric_limits<uint32_t>::max()) {
            return set_err(err_out, "build_layer_dualview_slab: slab exceeds 4 GiB uint32_t offset range");
        }
        slab_out.resize(off, 0u);
        sh.slot_off[si] = uint32_t(off);
        sh.present_mask |= (1u << si);
        slab_out.insert(slab_out.end(), mblob.begin(), mblob.end());
    }

    const size_t total = align_up(slab_out.size(), 128u);
    slab_out.resize(total, 0u);
    sh.total_bytes = uint32_t(total);
    std::memcpy(slab_out.data(), &sh, sizeof(sh));
    return true;
}

uint32_t dualview_slab_slot_offset(const uint8_t* slab, size_t slab_bytes, DvMatrixSlot slot) noexcept {
    if (!slab || slab_bytes < sizeof(DvLayerSlabHeader) || uint32_t(slot) >= kDvSlotCount) {
        return 0u;
    }
    const uint32_t magic = load_u32_le(slab);
    if (magic != kDvLayerSlabMagic) return 0u;
    DvLayerSlabHeader sh{};
    std::memcpy(&sh, slab, sizeof(sh));
    const uint32_t si = uint32_t(slot);
    if ((sh.present_mask & (1u << si)) == 0u) return 0u;
    const uint32_t off = sh.slot_off[si];
    if (off < sizeof(DvLayerSlabHeader) || size_t(off) + sizeof(DvMatrixHeader) > slab_bytes) return 0u;
    return off;
}

bool verify_layer_dualview_slab_exact(
    const uint8_t* slab,
    size_t slab_bytes,
    const DvMatrixInput* inputs,
    size_t num_inputs,
    size_t* out_total_diffs,
    std::string* err_out)
{
    if (out_total_diffs) *out_total_diffs = 0u;
    size_t total_diffs = 0u;
    for (size_t i = 0u; i < num_inputs; ++i) {
        const auto& inp = inputs[i];
        const uint32_t off = dualview_slab_slot_offset(slab, slab_bytes, inp.slot);
        if (off == 0u) return set_err(err_out, "verify_layer_dualview_slab_exact: missing slot in slab");
        const size_t n_el = size_t(inp.n_rows) * size_t(inp.k_cols);
        std::vector<uint8_t> dec(n_el, 0u);
        if (!unpack_serialized_dv_matrix(slab + off, slab_bytes - off, dec.data(), err_out)) {
            return false;
        }
        for (size_t j = 0u; j < n_el; ++j) {
            if (dec[j] != inp.fp8_w[j]) ++total_diffs;
        }
    }
    if (out_total_diffs) *out_total_diffs = total_diffs;
    return total_diffs == 0u;
}

} // namespace omlx::v41::codecs
