// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string_view>

namespace omlx::serving_fsm {

struct ByteDecEntry {
    char chars[3];
    uint8_t len;
};

inline const std::array<ByteDecEntry, 256>& byte_dec_lut() noexcept {
    static const std::array<ByteDecEntry, 256> kTable = []() {
        std::array<ByteDecEntry, 256> t{};
        for (int i = 0; i < 256; ++i) {
            if (i < 10) {
                t[i] = {{static_cast<char>('0' + i), 0, 0}, 1};
            } else if (i < 100) {
                t[i] = {{static_cast<char>('0' + i / 10), static_cast<char>('0' + i % 10), 0}, 2};
            } else {
                t[i] = {
                    {
                        static_cast<char>('0' + i / 100),
                        static_cast<char>('0' + (i / 10) % 10),
                        static_cast<char>('0' + i % 10),
                    },
                    3,
                };
            }
        }
        return t;
    }();
    return kTable;
}

// Pointer-bump output buffer (ZERO memset/zero-fill resize overhead).
class FastBuf {
public:
    uint8_t* data = nullptr;
    size_t sz = 0;
    size_t cap = 0;

    explicit FastBuf(size_t initial = 65536u) : cap(initial > 0 ? initial : 64u) {
        data = static_cast<uint8_t*>(std::malloc(cap));
        if (data == nullptr) {
            cap = 0;
            throw std::bad_alloc();
        }
    }

    ~FastBuf() noexcept {
        std::free(data);
    }

    FastBuf(const FastBuf&) = delete;
    FastBuf& operator=(const FastBuf&) = delete;

    FastBuf(FastBuf&& other) noexcept : data(other.data), sz(other.sz), cap(other.cap) {
        other.data = nullptr;
        other.sz = 0;
        other.cap = 0;
    }

    FastBuf& operator=(FastBuf&& other) noexcept {
        if (this != &other) {
            std::free(data);
            data = other.data;
            sz = other.sz;
            cap = other.cap;
            other.data = nullptr;
            other.sz = 0;
            other.cap = 0;
        }
        return *this;
    }

    void clear() noexcept {
        sz = 0;
    }

    void reserve_more(size_t n) {
        if (n > std::numeric_limits<size_t>::max() - sz) {
            throw std::overflow_error("FastBuf size overflow");
        }
        const size_t need = sz + n;
        if (__builtin_expect(need > cap, 0)) {
            size_t ncap = cap > 0 ? cap : 64u;
            while (ncap < need) {
                if (ncap > std::numeric_limits<size_t>::max() / 2u) {
                    ncap = need;
                    break;
                }
                ncap *= 2u;
            }
            uint8_t* next = static_cast<uint8_t*>(std::realloc(data, ncap));
            if (next == nullptr) {
                throw std::bad_alloc();
            }
            data = next;
            cap = ncap;
        }
    }

    void append(const void* p, size_t n) {
        if (n == 0) {
            return;
        }
        reserve_more(n);
        std::memcpy(data + sz, p, n);
        sz += n;
    }

    void append_sv(std::string_view sv) {
        append(sv.data(), sv.size());
    }

    void push(char c) {
        reserve_more(1u);
        data[sz++] = static_cast<uint8_t>(c);
    }

    void append_u64_dec(uint64_t val) {
        reserve_more(24u);
        char tmp[24];
        auto res = std::to_chars(tmp, tmp + sizeof(tmp), val);
        if (res.ec != std::errc{}) {
            throw std::runtime_error("integer to_chars failed");
        }
        const size_t len = static_cast<size_t>(res.ptr - tmp);
        std::memcpy(data + sz, tmp, len);
        sz += len;
    }

    void append_hex_crlf(size_t val) {
        static constexpr char kHex[] = "0123456789abcdef";
        char tmp[18];
        int p = 18;
        tmp[--p] = '\n';
        tmp[--p] = '\r';
        if (val == 0) {
            tmp[--p] = '0';
        } else {
            while (val > 0) {
                tmp[--p] = kHex[val & 0xFu];
                val >>= 4u;
            }
        }
        append(tmp + p, static_cast<size_t>(18 - p));
    }

    static uint8_t* escape_byte(uint8_t* dst, uint8_t c) noexcept {
        static constexpr char kHex[] = "0123456789abcdef";
        if (c >= 0x20u && c != '"' && c != '\\') {
            *dst++ = c;
        } else if (c == '"') {
            *dst++ = '\\';
            *dst++ = '"';
        } else if (c == '\\') {
            *dst++ = '\\';
            *dst++ = '\\';
        } else if (c == '\b') {
            *dst++ = '\\';
            *dst++ = 'b';
        } else if (c == '\f') {
            *dst++ = '\\';
            *dst++ = 'f';
        } else if (c == '\n') {
            *dst++ = '\\';
            *dst++ = 'n';
        } else if (c == '\r') {
            *dst++ = '\\';
            *dst++ = 'r';
        } else if (c == '\t') {
            *dst++ = '\\';
            *dst++ = 't';
        } else {
            *dst++ = '\\';
            *dst++ = 'u';
            *dst++ = '0';
            *dst++ = '0';
            *dst++ = static_cast<uint8_t>(kHex[(c >> 4u) & 0xFu]);
            *dst++ = static_cast<uint8_t>(kHex[c & 0xFu]);
        }
        return dst;
    }

    void append_json_escaped_neon(const uint8_t* src, size_t len) {
        if (len == 0) {
            return;
        }
        if (len > std::numeric_limits<size_t>::max() / 6u) {
            throw std::overflow_error("JSON escape input too large");
        }
        reserve_more(len * 6u);
        uint8_t* dst = data + sz;
        const uint8_t* p = src;
        const uint8_t* end = src + len;

#if defined(__ARM_NEON)
        const uint8x16_t v_ctrl = vdupq_n_u8(0x20u);
        const uint8x16_t v_quote = vdupq_n_u8('"');
        const uint8x16_t v_bsl = vdupq_n_u8('\\');
        while (p + 16 <= end) {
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
                    dst = escape_byte(dst, *p++);
                }
            }
        }
#endif
        while (p < end) {
            dst = escape_byte(dst, *p++);
        }
        sz = static_cast<size_t>(dst - data);
    }

    void append_json_string(std::string_view sv) {
        push('"');
        append_json_escaped_neon(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
        push('"');
    }

    void append_bytes_array(const uint8_t* ptr, size_t len) {
        if (len > (std::numeric_limits<size_t>::max() - 2u) / 4u) {
            throw std::overflow_error("bytes array input too large");
        }
        reserve_more(len * 4u + 2u);
        const auto& lut = byte_dec_lut();
        uint8_t* dst = data + sz;
        *dst++ = '[';
        for (size_t i = 0; i < len; ++i) {
            if (i > 0) {
                *dst++ = ',';
            }
            const auto& e = lut[ptr[i]];
            for (uint8_t j = 0; j < e.len; ++j) {
                *dst++ = static_cast<uint8_t>(e.chars[j]);
            }
        }
        *dst++ = ']';
        sz = static_cast<size_t>(dst - data);
    }

    void append_float_to_chars(float v, bool json_null_nonfinite = true) {
        if (!std::isfinite(v)) {
            if (json_null_nonfinite) {
                append_sv("null");
            } else if (std::isnan(v)) {
                append_sv("NaN");
            } else if (v > 0.0f) {
                append_sv("Infinity");
            } else {
                append_sv("-Infinity");
            }
            return;
        }
        reserve_more(24u);
        auto res = std::to_chars(
            reinterpret_cast<char*>(data + sz),
            reinterpret_cast<char*>(data + sz + 24u),
            v,
            std::chars_format::general
        );
        if (res.ec != std::errc{}) {
            throw std::runtime_error("float to_chars failed");
        }
        sz = static_cast<size_t>(reinterpret_cast<uint8_t*>(res.ptr) - data);
    }

    void append_double_to_chars(double v, bool json_null_nonfinite = true) {
        if (!std::isfinite(v)) {
            if (json_null_nonfinite) {
                append_sv("null");
            } else if (std::isnan(v)) {
                append_sv("NaN");
            } else if (v > 0.0) {
                append_sv("Infinity");
            } else {
                append_sv("-Infinity");
            }
            return;
        }
        reserve_more(32u);
        auto res = std::to_chars(
            reinterpret_cast<char*>(data + sz),
            reinterpret_cast<char*>(data + sz + 32u),
            v,
            std::chars_format::general
        );
        if (res.ec != std::errc{}) {
            throw std::runtime_error("double to_chars failed");
        }
        sz = static_cast<size_t>(reinterpret_cast<uint8_t*>(res.ptr) - data);
    }

    std::string_view view() const noexcept {
        return std::string_view(reinterpret_cast<const char*>(data), sz);
    }
};

}  // namespace omlx::serving_fsm
