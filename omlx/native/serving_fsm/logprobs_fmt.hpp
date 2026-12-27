// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include "fast_buf.hpp"
#include "utf8_fsm.hpp"
#include "vocab_table.hpp"

namespace omlx::serving_fsm {

// Zero-snprintf OpenAI ChoiceLogprobs serializer using compact FlatVocabTable (~1.82 MiB)
// + runtime ARM64 NEON JSON escaper + 256-entry ByteDecComma LUT + std::to_chars(..., general).
// Deliberately avoids pre-baked +6.11 MiB JSON snippet tables (L2->SLC thrash regression).
struct ByteDecCommaEntry {
    char chars[4];
    uint8_t len;  // 2..4 (includes leading ',')
};

inline const std::array<ByteDecCommaEntry, 256>& byte_dec_comma_lut() noexcept {
    static const std::array<ByteDecCommaEntry, 256> kTable = []() {
        std::array<ByteDecCommaEntry, 256> t{};
        for (int i = 0; i < 256; ++i) {
            if (i < 10) {
                t[i] = {{',', static_cast<char>('0' + i), 0, 0}, 2};
            } else if (i < 100) {
                t[i] = {{',', static_cast<char>('0' + i / 10), static_cast<char>('0' + i % 10), 0}, 3};
            } else {
                t[i] = {
                    {
                        ',',
                        static_cast<char>('0' + i / 100),
                        static_cast<char>('0' + (i / 10) % 10),
                        static_cast<char>('0' + i % 10),
                    },
                    4,
                };
            }
        }
        return t;
    }();
    return kTable;
}

inline uint8_t* write_json_escaped_raw(uint8_t* dst, const uint8_t* src, size_t len) noexcept {
    const uint8_t* p = src;
    const uint8_t* end = src + len;
#if defined(__ARM_NEON)
    const uint8x16_t v_ctrl = vdupq_n_u8(0x20u);
    const uint8x16_t v_quote = vdupq_n_u8('"');
    const uint8x16_t v_bsl = vdupq_n_u8('\\');
    while (static_cast<size_t>(end - p) >= 16u) {
        const uint8x16_t v = vld1q_u8(p);
        const uint8x16_t bad = vorrq_u8(
            vcltq_u8(v, v_ctrl),
            vorrq_u8(vceqq_u8(v, v_quote), vceqq_u8(v, v_bsl))
        );
        if (vmaxvq_u8(bad) == 0) {
            vst1q_u8(dst, v);
            dst += 16;
            p += 16;
        } else {
            for (int k = 0; k < 16; ++k) {
                dst = FastBuf::escape_byte(dst, *p++);
            }
        }
    }
#endif
    while (p < end) {
        dst = FastBuf::escape_byte(dst, *p++);
    }
    return dst;
}

inline uint8_t* write_token_logprob_json_fast(
    FastBuf& out,
    const FlatVocabTable& vocab,
    uint32_t token_id,
    double logprob,
    bool use_f64,
    bool json_null_nonfinite,
    std::string& utf8_tmp
) {
    static constexpr char kTokOpen[] = "{\"token\":\"";
    static constexpr size_t kTokOpenLen = sizeof(kTokOpen) - 1u;
    static constexpr char kLpMid[] = "\",\"logprob\":";
    static constexpr size_t kLpMidLen = sizeof(kLpMid) - 1u;
    static constexpr char kBytesMid[] = ",\"bytes\":";
    static constexpr size_t kBytesMidLen = sizeof(kBytesMid) - 1u;

    const TokenSpan sp = vocab.token_span(token_id);
    const bool is_valid = (sp.flags & kTokUtf8Complete) != 0;
    const bool is_clean = (sp.flags & kTokJsonClean) != 0;

    // Worst case for raw bytes -> escaped UTF-8 (invalid bytes expand up to 3B U+FFFD -> 3B each,
    // control bytes expand 6x), so reserve conservatively once per token.
    const uint8_t* tok_ptr = sp.data;
    size_t tok_len = sp.len;
    if (!is_valid) {
        utf8_tmp = Utf8StreamFsm::decode_replace(sp.data, sp.len);
        tok_ptr = reinterpret_cast<const uint8_t*>(utf8_tmp.data());
        tok_len = utf8_tmp.size();
    }
    if (
        tok_len > (std::numeric_limits<size_t>::max() - 128u) / 6u
        || sp.len > (std::numeric_limits<size_t>::max() - 128u) / 4u
    ) {
        throw std::overflow_error("logprob token length overflow");
    }
    const size_t max_tok_out = (is_valid && is_clean) ? tok_len : (tok_len * 6u);
    const size_t max_bytes_out = sp.len * 4u + 4u;
    out.reserve_more(max_tok_out + max_bytes_out + 128u);

    uint8_t* dst = out.data + out.sz;
    std::memcpy(dst, kTokOpen, kTokOpenLen);
    dst += kTokOpenLen;
    if (is_valid && is_clean) {
        if (tok_len > 0) {
            std::memcpy(dst, tok_ptr, tok_len);
            dst += tok_len;
        }
    } else {
        dst = write_json_escaped_raw(dst, tok_ptr, tok_len);
    }
    std::memcpy(dst, kLpMid, kLpMidLen);
    dst += kLpMidLen;
    if (!std::isfinite(logprob)) {
        if (json_null_nonfinite) {
            std::memcpy(dst, "null", 4u);
            dst += 4u;
        } else if (std::isnan(logprob)) {
            std::memcpy(dst, "NaN", 3u);
            dst += 3u;
        } else if (logprob > 0.0) {
            std::memcpy(dst, "Infinity", 8u);
            dst += 8u;
        } else {
            std::memcpy(dst, "-Infinity", 9u);
            dst += 9u;
        }
    } else if (use_f64) {
        auto res = std::to_chars(
            reinterpret_cast<char*>(dst),
            reinterpret_cast<char*>(dst + 32u),
            logprob,
            std::chars_format::general
        );
        if (res.ec != std::errc{}) {
            throw std::runtime_error("double to_chars failed");
        }
        dst = reinterpret_cast<uint8_t*>(res.ptr);
    } else {
        auto res = std::to_chars(
            reinterpret_cast<char*>(dst),
            reinterpret_cast<char*>(dst + 24u),
            static_cast<float>(logprob),
            std::chars_format::general
        );
        if (res.ec != std::errc{}) {
            throw std::runtime_error("float to_chars failed");
        }
        dst = reinterpret_cast<uint8_t*>(res.ptr);
    }
    std::memcpy(dst, kBytesMid, kBytesMidLen);
    dst += kBytesMidLen;
    const auto& lut = byte_dec_comma_lut();
    *dst++ = '[';
    if (sp.len > 0) {
        const auto& e0 = lut[sp.data[0]];
        std::memcpy(dst, e0.chars + 1, 3u);
        dst += e0.len - 1u;
        for (size_t i = 1; i < sp.len; ++i) {
            const auto& e = lut[sp.data[i]];
            std::memcpy(dst, e.chars, 4u);
            dst += e.len;
        }
    }
    *dst++ = ']';
    out.sz = static_cast<size_t>(dst - out.data);
    return dst;
}

inline void append_token_logprob_json(
    FastBuf& out,
    const FlatVocabTable& vocab,
    uint32_t token_id,
    double logprob,
    bool use_f64,
    bool json_null_nonfinite,
    std::string& utf8_tmp
) {
    (void)write_token_logprob_json_fast(
        out,
        vocab,
        token_id,
        logprob,
        use_f64,
        json_null_nonfinite,
        utf8_tmp
    );
}

inline void format_top_logprobs_json(
    FastBuf& out,
    const FlatVocabTable& vocab,
    const int32_t* chosen_ids,
    const double* chosen_lps,
    size_t num_tokens,
    const int32_t* top_ids,
    const double* top_lps,
    size_t top_k,
    bool use_f64,
    bool json_null_nonfinite
) {
    static constexpr char kHeader[] = "{\"content\":[";
    static constexpr size_t kHeaderLen = sizeof(kHeader) - 1u;
    static constexpr char kTopOpen[] = ",\"top_logprobs\":[";
    static constexpr size_t kTopOpenLen = sizeof(kTopOpen) - 1u;

    const size_t vcount = vocab.token_count();
    thread_local std::string utf8_tmp;
    if (utf8_tmp.capacity() < 256u) {
        utf8_tmp.reserve(256u);
    }

    out.append(kHeader, kHeaderLen);
    for (size_t i = 0; i < num_tokens; ++i) {
        if (i > 0) {
            out.reserve_more(1u);
            out.data[out.sz++] = ',';
        }
        if (chosen_ids[i] < 0 || static_cast<size_t>(chosen_ids[i]) >= vcount) {
            throw std::out_of_range("chosen token_id out of vocab bounds");
        }
        uint8_t* dst = write_token_logprob_json_fast(
            out,
            vocab,
            static_cast<uint32_t>(chosen_ids[i]),
            chosen_lps[i],
            use_f64,
            json_null_nonfinite,
            utf8_tmp
        );
        std::memcpy(dst, kTopOpen, kTopOpenLen);
        out.sz += kTopOpenLen;
        const size_t base = i * top_k;
        for (size_t k = 0; k < top_k; ++k) {
            if (k > 0) {
                out.reserve_more(1u);
                out.data[out.sz++] = ',';
            }
            const int32_t tid = top_ids[base + k];
            if (tid < 0 || static_cast<size_t>(tid) >= vcount) {
                throw std::out_of_range("top_logprob token_id out of vocab bounds");
            }
            uint8_t* tdst = write_token_logprob_json_fast(
                out,
                vocab,
                static_cast<uint32_t>(tid),
                top_lps[base + k],
                use_f64,
                json_null_nonfinite,
                utf8_tmp
            );
            *tdst = '}';
            ++out.sz;
        }
        out.reserve_more(2u);
        out.data[out.sz++] = ']';
        out.data[out.sz++] = '}';
    }
    out.reserve_more(2u);
    out.data[out.sz++] = ']';
    out.data[out.sz++] = '}';
}

}  // namespace omlx::serving_fsm
