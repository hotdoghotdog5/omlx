// SPDX-License-Identifier: Apache-2.0
// Campaign UP-7 Pillar UP7-P1: GIL-free native JSON ingress parser and
// canonical per-message digest walker backed by vendored MIT yyjson 0.12.0.
//
// Safety invariants:
// - Strictly RFC-8259 UTF-8 + Python NaN/Infinity/bignum parity:
//   YYJSON_READ_ALLOW_INF_AND_NAN | YYJSON_READ_BIGNUM_AS_RAW.
//   Omits YYJSON_READ_ALLOW_INVALID_UNICODE and YYJSON_READ_ALLOW_BOM.
// - Rejects UTF-8/16/32 BOM (error_code=2) and raw WTF-8 / UTF-16LE / escaped
//   lone surrogates in BOTH dict keys and values (error_code=1) before Python
//   objects are created.
// - Zero recursion in depth check, diagnostic locator, canonical SHA-256
//   digesting, and Python materialization (iterative heap stacks only).
// - Zero Python refcount or PyObject operations while GIL is released.
// - nanobind 3.1.0 (#1455) hygiene: all error_param/error_message strings are
//   strictly ASCII/valid UTF-8 with non-ASCII / lone-surrogate bytes escaped.

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <Python.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#endif

#include "vendor/yyjson.h"

namespace nb = nanobind;

namespace omlx::ingress_json {

constexpr uint32_t kErrOk = 0u;
constexpr uint32_t kErrInvalidUtf8OrSurrogate = 1u;
constexpr uint32_t kErrBomRejected = 2u;
constexpr uint32_t kErrSyntax = 3u;
constexpr uint32_t kErrDepthExceeded = 4u;

constexpr size_t kMaxJsonDepth = 512u;
constexpr size_t kDefaultYieldNodes = 4096u;
constexpr size_t kDefaultYieldMessages = 16u;
constexpr size_t kDefaultYieldBytes = 65536u;

constexpr yyjson_read_flag kOmlxJsonFlags =
    YYJSON_READ_ALLOW_INF_AND_NAN | YYJSON_READ_BIGNUM_AS_RAW;

struct IngressParseResult {
    bool ok = false;
    uint32_t error_code = kErrOk;
    uint64_t error_byte_pos = 0u;
    std::string error_param;
    std::string error_message;
    std::vector<std::array<uint8_t, 32>> message_chain_digests;
    std::vector<std::array<uint64_t, 2>> message_raw_xxh3;
    std::array<uint8_t, 32> tools_digest{};
    bool has_tools = false;
    std::array<uint8_t, 32> response_format_digest{};
    bool has_response_format = false;
    uint64_t message_count = 0u;
};

namespace {

inline bool is_ascii_printable_key_char(unsigned char ch) {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
           (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
}

inline void append_hex_u8(std::string& out, unsigned char b) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back(kHex[(b >> 4) & 0x0Fu]);
    out.push_back(kHex[b & 0x0Fu]);
}

inline void append_hex_u16(std::string& out, uint16_t v) {
    append_hex_u8(out, static_cast<unsigned char>((v >> 8) & 0xFFu));
    append_hex_u8(out, static_cast<unsigned char>(v & 0xFFu));
}

// Escape arbitrary raw bytes into strictly ASCII printable representation so
// nanobind 3.1.0 error/attribute strings never carry invalid UTF-8 / surrogates.
inline std::string sanitize_ascii_key(const char* data, size_t len) {
    std::string out;
    out.reserve(std::min<size_t>(len, 128u));
    const size_t limit = std::min<size_t>(len, 128u);
    for (size_t i = 0; i < limit; ++i) {
        const auto ch = static_cast<unsigned char>(data[i]);
        if (ch >= 0x20u && ch <= 0x7Eu) {
            out.push_back(static_cast<char>(ch));
        } else {
            out.append("\\x");
            append_hex_u8(out, ch);
        }
    }
    if (len > limit) {
        out.append("...");
    }
    return out;
}

inline std::string join_param_path(const std::string& parent,
                                   const std::string& key,
                                   bool is_index,
                                   size_t index_val) {
    if (is_index) {
        std::string res = parent;
        res.push_back('[');
        res.append(std::to_string(index_val));
        res.push_back(']');
        return res;
    }
    std::string safe_key = sanitize_ascii_key(key.data(), key.size());
    if (parent.empty()) {
        return safe_key;
    }
    std::string res = parent;
    res.push_back('.');
    res.append(safe_key);
    return res;
}

inline bool detect_bom(const uint8_t* data, size_t len, uint32_t& code_out, std::string& msg_out) {
    if (len >= 3u && data[0] == 0xEFu && data[1] == 0xBBu && data[2] == 0xBFu) {
        code_out = kErrBomRejected;
        msg_out = "UTF-8 BOM is not allowed in strict UTF-8 JSON";
        return true;
    }
    if (len >= 4u && data[0] == 0xFFu && data[1] == 0xFEu && data[2] == 0x00u && data[3] == 0x00u) {
        code_out = kErrBomRejected;
        msg_out = "UTF-32LE BOM is not allowed; JSON must be UTF-8";
        return true;
    }
    if (len >= 4u && data[0] == 0x00u && data[1] == 0x00u && data[2] == 0xFEu && data[3] == 0xFFu) {
        code_out = kErrBomRejected;
        msg_out = "UTF-32BE BOM is not allowed; JSON must be UTF-8";
        return true;
    }
    if (len >= 2u && data[0] == 0xFFu && data[1] == 0xFEu) {
        code_out = kErrBomRejected;
        msg_out = "UTF-16LE BOM is not allowed; JSON must be UTF-8";
        return true;
    }
    if (len >= 2u && data[0] == 0xFEu && data[1] == 0xFFu) {
        code_out = kErrBomRejected;
        msg_out = "UTF-16BE BOM is not allowed; JSON must be UTF-8";
        return true;
    }
    return false;
}

// Strict RFC-3629 UTF-8 validator returning false and setting byte offset on first error.
inline bool validate_strict_utf8(const uint8_t* data, size_t len, size_t& bad_pos, bool& is_surrogate) {
    size_t i = 0;
    is_surrogate = false;
    while (i < len) {
        const uint8_t c0 = data[i];
        if (c0 < 0x80u) {
            ++i;
            continue;
        }
        if (c0 >= 0xC2u && c0 <= 0xDFu) {
            if (i + 1u >= len || (data[i + 1u] & 0xC0u) != 0x80u) {
                bad_pos = i;
                return false;
            }
            i += 2u;
            continue;
        }
        if (c0 >= 0xE0u && c0 <= 0xEFu) {
            if (i + 2u >= len || (data[i + 1u] & 0xC0u) != 0x80u || (data[i + 2u] & 0xC0u) != 0x80u) {
                bad_pos = i;
                return false;
            }
            const uint8_t c1 = data[i + 1u];
            if (c0 == 0xE0u && c1 < 0xA0u) {
                bad_pos = i;
                return false;
            }
            if (c0 == 0xEDu && c1 >= 0xA0u) {
                bad_pos = i;
                is_surrogate = true;
                return false;
            }
            i += 3u;
            continue;
        }
        if (c0 >= 0xF0u && c0 <= 0xF4u) {
            if (i + 3u >= len || (data[i + 1u] & 0xC0u) != 0x80u ||
                (data[i + 2u] & 0xC0u) != 0x80u || (data[i + 3u] & 0xC0u) != 0x80u) {
                bad_pos = i;
                return false;
            }
            const uint8_t c1 = data[i + 1u];
            if (c0 == 0xF0u && c1 < 0x90u) {
                bad_pos = i;
                return false;
            }
            if (c0 == 0xF4u && c1 > 0x8Fu) {
                bad_pos = i;
                return false;
            }
            i += 4u;
            continue;
        }
        bad_pos = i;
        return false;
    }
    return true;
}

inline bool parse_hex4(const uint8_t* p, size_t remain, uint16_t& val_out) {
    if (remain < 4u) {
        return false;
    }
    uint16_t v = 0u;
    for (size_t i = 0; i < 4u; ++i) {
        const uint8_t ch = p[i];
        uint16_t d = 0u;
        if (ch >= '0' && ch <= '9') {
            d = static_cast<uint16_t>(ch - '0');
        } else if (ch >= 'a' && ch <= 'f') {
            d = static_cast<uint16_t>(ch - 'a' + 10);
        } else if (ch >= 'A' && ch <= 'F') {
            d = static_cast<uint16_t>(ch - 'A' + 10);
        } else {
            return false;
        }
        v = static_cast<uint16_t>((v << 4) | d);
    }
    val_out = v;
    return true;
}

// Detect UTF-16LE/BE no-BOM interleaving (NUL byte inside ASCII JSON text).
inline bool looks_like_utf16_no_bom(const uint8_t* data, size_t len) {
    if (len >= 2u && (data[0] == 0x00u || data[1] == 0x00u)) {
        const size_t probe = std::min<size_t>(len, 64u);
        for (size_t i = 0; i < probe; ++i) {
            if (data[i] == 0x00u) {
                return true;
            }
        }
    }
    return false;
}

// Iterative cold-path scanner over raw JSON bytes to localize invalid UTF-8,
// lone UTF-16 surrogates (in both dict KEYS and VALUES), and excessive depth
// with an exact dot/bracket error.param path (never recurses).
struct DiagFrame {
    bool is_object = false;
    bool expect_key = false;
    bool has_key = false;
    bool expect_colon = false;
    size_t array_idx = 0u;
    std::string current_key;
    std::string parent_path;
};

inline std::string current_diag_path(const std::vector<DiagFrame>& stack) {
    if (stack.empty()) {
        return "body";
    }
    const DiagFrame& top = stack.back();
    if (top.is_object) {
        if (top.has_key) {
            return join_param_path(top.parent_path, top.current_key, false, 0u);
        }
        return top.parent_path.empty() ? "body" : top.parent_path;
    }
    return join_param_path(top.parent_path, "", true, top.array_idx);
}

inline void diagnose_parse_failure(const uint8_t* data,
                                   size_t len,
                                   uint64_t yy_pos,
                                   const char* yy_msg,
                                   IngressParseResult& out) {
    out.ok = false;
    out.error_byte_pos = yy_pos;
    if (detect_bom(data, len, out.error_code, out.error_message)) {
        out.error_param = "body";
        return;
    }
    if (looks_like_utf16_no_bom(data, len)) {
        out.error_code = kErrInvalidUtf8OrSurrogate;
        out.error_byte_pos = 0u;
        out.error_param = "body";
        out.error_message = "Non-UTF-8 (NUL-interleaved / UTF-16) JSON payload rejected";
        return;
    }

    std::vector<DiagFrame> stack;
    stack.reserve(32u);
    size_t i = 0u;
    while (i < len) {
        const uint8_t ch = data[i];
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            ++i;
            continue;
        }
        if (ch == '{') {
            std::string p = stack.empty() ? std::string() : current_diag_path(stack);
            if (p == "body") {
                p.clear();
            }
            if (stack.size() + 1u > kMaxJsonDepth) {
                out.error_code = kErrDepthExceeded;
                out.error_byte_pos = i;
                out.error_param = p.empty() ? "body" : p;
                out.error_message = "JSON nesting depth exceeds maximum allowed limit";
                return;
            }
            DiagFrame f;
            f.is_object = true;
            f.expect_key = true;
            f.parent_path = std::move(p);
            stack.push_back(std::move(f));
            ++i;
            continue;
        }
        if (ch == '[') {
            std::string p = stack.empty() ? std::string() : current_diag_path(stack);
            if (p == "body") {
                p.clear();
            }
            if (stack.size() + 1u > kMaxJsonDepth) {
                out.error_code = kErrDepthExceeded;
                out.error_byte_pos = i;
                out.error_param = p.empty() ? "body" : p;
                out.error_message = "JSON nesting depth exceeds maximum allowed limit";
                return;
            }
            DiagFrame f;
            f.is_object = false;
            f.array_idx = 0u;
            f.parent_path = std::move(p);
            stack.push_back(std::move(f));
            ++i;
            continue;
        }
        if (ch == '}' || ch == ']') {
            if (!stack.empty()) {
                stack.pop_back();
            }
            ++i;
            continue;
        }
        if (ch == ':') {
            if (!stack.empty() && stack.back().is_object) {
                stack.back().expect_colon = false;
                stack.back().expect_key = false;
            }
            ++i;
            continue;
        }
        if (ch == ',') {
            if (!stack.empty()) {
                if (stack.back().is_object) {
                    stack.back().expect_key = true;
                    stack.back().has_key = false;
                    stack.back().current_key.clear();
                } else {
                    stack.back().array_idx += 1u;
                }
            }
            ++i;
            continue;
        }
        if (ch == '"') {
            const size_t str_start = i;
            ++i;
            std::string decoded;
            bool is_key = !stack.empty() && stack.back().is_object && stack.back().expect_key;
            while (i < len) {
                const uint8_t s = data[i];
                if (s == '"') {
                    ++i;
                    break;
                }
                if (s == '\\') {
                    if (i + 1u >= len) {
                        out.error_code = kErrSyntax;
                        out.error_byte_pos = i;
                        out.error_param = current_diag_path(stack);
                        out.error_message = "Unterminated escape sequence in JSON string";
                        return;
                    }
                    const uint8_t esc = data[i + 1u];
                    if (esc == 'u') {
                        uint16_t u1 = 0u;
                        if (!parse_hex4(data + i + 2u, len - (i + 2u), u1)) {
                            out.error_code = kErrSyntax;
                            out.error_byte_pos = i;
                            out.error_param = current_diag_path(stack);
                            out.error_message = "Invalid \\uXXXX escape in JSON string";
                            return;
                        }
                        if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                            // High surrogate must be followed immediately by \uDC00..\uDFFF
                            uint16_t u2 = 0u;
                            bool valid_pair = (i + 12u <= len) &&
                                              data[i + 6u] == '\\' &&
                                              data[i + 7u] == 'u' &&
                                              parse_hex4(data + i + 8u, len - (i + 8u), u2) &&
                                              (u2 >= 0xDC00u && u2 <= 0xDFFFu);
                            if (!valid_pair) {
                                out.error_code = kErrInvalidUtf8OrSurrogate;
                                out.error_byte_pos = i;
                                if (is_key) {
                                    decoded.append("\\u");
                                    append_hex_u16(decoded, u1);
                                    out.error_param = join_param_path(
                                        stack.back().parent_path, decoded, false, 0u);
                                    out.error_message =
                                        "Invalid dict key: unpaired UTF-16 high surrogate";
                                } else {
                                    out.error_param = current_diag_path(stack);
                                    out.error_message =
                                        "Invalid string: unpaired UTF-16 high surrogate";
                                }
                                return;
                            }
                            if (decoded.size() < 128u) {
                                decoded.push_back('?');
                            }
                            i += 12u;
                            continue;
                        }
                        if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                            out.error_code = kErrInvalidUtf8OrSurrogate;
                            out.error_byte_pos = i;
                            if (is_key) {
                                decoded.append("\\u");
                                append_hex_u16(decoded, u1);
                                out.error_param = join_param_path(
                                    stack.back().parent_path, decoded, false, 0u);
                                out.error_message =
                                    "Invalid dict key: unpaired UTF-16 low surrogate";
                            } else {
                                out.error_param = current_diag_path(stack);
                                out.error_message =
                                    "Invalid string: unpaired UTF-16 low surrogate";
                            }
                            return;
                        }
                        if (decoded.size() < 128u) {
                            if (u1 < 0x80u && is_ascii_printable_key_char(static_cast<unsigned char>(u1))) {
                                decoded.push_back(static_cast<char>(u1));
                            } else {
                                decoded.append("\\u");
                                append_hex_u16(decoded, u1);
                            }
                        }
                        i += 6u;
                        continue;
                    }
                    if (decoded.size() < 128u) {
                        decoded.push_back(static_cast<char>(esc));
                    }
                    i += 2u;
                    continue;
                }
                if (s >= 0x80u) {
                    size_t seq_len = 0u;
                    bool valid_seq = false;
                    bool is_surr = false;
                    if (s >= 0xC2u && s <= 0xDFu) {
                        seq_len = 2u;
                        valid_seq = (i + 1u < len) && ((data[i + 1u] & 0xC0u) == 0x80u);
                    } else if (s >= 0xE0u && s <= 0xEFu) {
                        seq_len = 3u;
                        if (i + 2u < len && (data[i + 1u] & 0xC0u) == 0x80u &&
                            (data[i + 2u] & 0xC0u) == 0x80u) {
                            if (s == 0xEDu && data[i + 1u] >= 0xA0u) {
                                is_surr = true;
                            } else if (!(s == 0xE0u && data[i + 1u] < 0xA0u)) {
                                valid_seq = true;
                            }
                        }
                    } else if (s >= 0xF0u && s <= 0xF4u) {
                        seq_len = 4u;
                        if (i + 3u < len && (data[i + 1u] & 0xC0u) == 0x80u &&
                            (data[i + 2u] & 0xC0u) == 0x80u &&
                            (data[i + 3u] & 0xC0u) == 0x80u) {
                            if (!(s == 0xF0u && data[i + 1u] < 0x90u) &&
                                !(s == 0xF4u && data[i + 1u] > 0x8Fu)) {
                                valid_seq = true;
                            }
                        }
                    }
                    if (!valid_seq) {
                        out.error_code = kErrInvalidUtf8OrSurrogate;
                        out.error_byte_pos = i;
                        if (is_key) {
                            decoded.append("\\x");
                            append_hex_u8(decoded, s);
                            out.error_param = join_param_path(
                                stack.back().parent_path, decoded, false, 0u);
                        } else {
                            out.error_param = current_diag_path(stack);
                        }
                        out.error_message = is_surr
                                                ? "Invalid UTF-8 (WTF-8 surrogate code unit) in JSON"
                                                : "Invalid UTF-8 byte sequence in JSON";
                        return;
                    }
                    if (decoded.size() < 128u) {
                        decoded.append(reinterpret_cast<const char*>(data + i), seq_len);
                    }
                    i += seq_len;
                    continue;
                }
                if (s < 0x20u) {
                    // Unescaped control char — syntax error unless inside UTF-8 check failed earlier.
                    out.error_code = kErrSyntax;
                    out.error_byte_pos = i;
                    out.error_param = current_diag_path(stack);
                    out.error_message = "Unescaped control character in JSON string";
                    return;
                }
                if (decoded.size() < 128u) {
                    decoded.push_back(static_cast<char>(s));
                }
                ++i;
            }
            if (is_key && !stack.empty()) {
                stack.back().current_key = std::move(decoded);
                stack.back().has_key = true;
                stack.back().expect_key = false;
                stack.back().expect_colon = true;
            }
            if (i == str_start) {
                ++i;
            }
            continue;
        }
        ++i;
    }

    size_t bad_utf8_pos = 0u;
    bool is_surr = false;
    if (!validate_strict_utf8(data, len, bad_utf8_pos, is_surr)) {
        out.error_code = kErrInvalidUtf8OrSurrogate;
        out.error_byte_pos = bad_utf8_pos;
        out.error_param = "body";
        out.error_message = is_surr ? "Invalid UTF-8 (WTF-8 surrogate byte sequence)"
                                    : "Invalid UTF-8 byte sequence";
        return;
    }

    out.error_code = kErrSyntax;
    out.error_byte_pos = yy_pos;
    out.error_param = "body";
    out.error_message = (yy_msg != nullptr && yy_msg[0] != '\0')
                            ? sanitize_ascii_key(yy_msg, std::strlen(yy_msg))
                            : "Invalid JSON syntax";
}

// Fast portable SHA-256 wrapper (CommonCrypto hardware-accelerated on macOS).
struct Sha256Hasher {
#if defined(__APPLE__)
    CC_SHA256_CTX ctx{};
    Sha256Hasher() { CC_SHA256_Init(&ctx); }
    void update(const void* data, size_t len) {
        size_t offset = 0u;
        const auto* bytes = static_cast<const uint8_t*>(data);
        while (offset < len) {
            const size_t chunk = std::min<size_t>(len - offset, static_cast<size_t>(UINT32_MAX));
            CC_SHA256_Update(&ctx, bytes + offset, static_cast<CC_LONG>(chunk));
            offset += chunk;
        }
    }
    std::array<uint8_t, 32> final() {
        std::array<uint8_t, 32> digest{};
        CC_SHA256_Final(digest.data(), &ctx);
        return digest;
    }
#else
    std::array<uint8_t, 32> state{};
    uint64_t total_len = 0u;
    uint8_t buf[64]{};
    size_t buf_len = 0u;
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
    void compress(const uint8_t* p) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[i * 4]) << 24) |
                   (static_cast<uint32_t>(p[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(p[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(p[i * 4 + 3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    void update(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_len += len;
        while (len > 0) {
            const size_t n = std::min<size_t>(64u - buf_len, len);
            std::memcpy(buf + buf_len, p, n);
            buf_len += n;
            p += n;
            len -= n;
            if (buf_len == 64u) {
                compress(buf);
                buf_len = 0u;
            }
        }
    }
    std::array<uint8_t, 32> final() {
        const uint64_t bits = total_len * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1u);
        while (buf_len != 56u) {
            const uint8_t z = 0u;
            update(&z, 1u);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bits >> (56 - i * 8)) & 0xFFu);
        }
        update(len_be, 8u);
        std::array<uint8_t, 32> out{};
        for (size_t i = 0; i < 8; ++i) {
            out[i * 4] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
        }
        return out;
    }
#endif
};

// Lightweight 128-bit streaming fast hash (paired with canonical SHA-256).
struct FastHash128 {
    uint64_t lo = 0x9E3779B97F4A7C15ULL;
    uint64_t hi = 0xBF58476D1CE4E5B9ULL;
    static inline uint64_t mix64(uint64_t x) {
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        return x;
    }
    void update(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        size_t i = 0u;
        while (i + 16u <= len) {
            uint64_t a = 0u, b = 0u;
            std::memcpy(&a, p + i, 8u);
            std::memcpy(&b, p + i + 8u, 8u);
            lo = mix64(lo ^ (a * 0x9E3779B185EBCA87ULL));
            hi = mix64(hi ^ (b * 0xC2B2AE3D27D4EB4FULL));
            i += 16u;
        }
        uint64_t tail_a = 0u, tail_b = 0u;
        const size_t rem = len - i;
        if (rem > 8u) {
            std::memcpy(&tail_a, p + i, 8u);
            std::memcpy(&tail_b, p + i + 8u, rem - 8u);
        } else if (rem > 0u) {
            std::memcpy(&tail_a, p + i, rem);
        }
        lo = mix64(lo ^ tail_a ^ static_cast<uint64_t>(len));
        hi = mix64(hi ^ tail_b ^ (static_cast<uint64_t>(len) * 0x165667B19E3779F9ULL));
    }
    std::array<uint64_t, 2> final() const {
        return {mix64(lo ^ (hi >> 17)), mix64(hi ^ (lo << 13))};
    }
};

// Iterative max-depth checker (returns false if nesting exceeds kMaxJsonDepth).
inline bool check_depth_iterative(yyjson_val* root, uint64_t& depth_fail_idx) {
    struct Frame {
        yyjson_val* val;
        size_t depth;
    };
    std::vector<Frame> stack;
    stack.reserve(64u);
    stack.push_back({root, 1u});
    depth_fail_idx = 0u;
    while (!stack.empty()) {
        const Frame cur = stack.back();
        stack.pop_back();
        if (cur.depth > kMaxJsonDepth) {
            return false;
        }
        yyjson_val* v = cur.val;
        if (yyjson_is_arr(v)) {
            size_t idx = 0u, max = 0u;
            yyjson_val* item = nullptr;
            yyjson_arr_foreach(v, idx, max, item) {
                if (yyjson_is_ctn(item)) {
                    stack.push_back({item, cur.depth + 1u});
                }
            }
        } else if (yyjson_is_obj(v)) {
            size_t idx = 0u, max = 0u;
            yyjson_val* key = nullptr;
            yyjson_val* item = nullptr;
            yyjson_obj_foreach(v, idx, max, key, item) {
                if (yyjson_is_ctn(item)) {
                    stack.push_back({item, cur.depth + 1u});
                }
            }
        }
    }
    return true;
}

inline void hash_u32_le(Sha256Hasher& sha, FastHash128& fh, uint32_t v) {
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
    sha.update(b, 4u);
    fh.update(b, 4u);
}

inline void hash_tag(Sha256Hasher& sha, FastHash128& fh, char tag) {
    sha.update(&tag, 1u);
    fh.update(&tag, 1u);
}

inline void hash_bytes(Sha256Hasher& sha, FastHash128& fh, const void* data, size_t len) {
    hash_u32_le(sha, fh, static_cast<uint32_t>(len));
    if (len > 0u) {
        sha.update(data, len);
        fh.update(data, len);
    }
}

struct ObjEntry {
    const char* key;
    size_t key_len;
    yyjson_val* val;
    size_t orig_idx;
};

// Collect object entries resolving duplicate keys last-key-wins, sorted by UTF-8 key bytes.
inline std::vector<ObjEntry> canonical_sorted_entries(yyjson_val* obj) {
    const size_t n = yyjson_obj_size(obj);
    std::vector<ObjEntry> entries;
    entries.reserve(n);
    size_t idx = 0u, max = 0u;
    yyjson_val* key = nullptr;
    yyjson_val* val = nullptr;
    yyjson_obj_foreach(obj, idx, max, key, val) {
        entries.push_back({yyjson_get_str(key), yyjson_get_len(key), val, idx});
    }
    std::sort(entries.begin(), entries.end(), [](const ObjEntry& a, const ObjEntry& b) {
        const size_t m = std::min(a.key_len, b.key_len);
        const int cmp = (m > 0u) ? std::memcmp(a.key, b.key, m) : 0;
        if (cmp != 0) {
            return cmp < 0;
        }
        if (a.key_len != b.key_len) {
            return a.key_len < b.key_len;
        }
        // Keep later entry adjacent so dedup retains last-key-wins.
        return a.orig_idx < b.orig_idx;
    });
    std::vector<ObjEntry> dedup;
    dedup.reserve(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i + 1u < entries.size() &&
            entries[i].key_len == entries[i + 1u].key_len &&
            (entries[i].key_len == 0u ||
             std::memcmp(entries[i].key, entries[i + 1u].key, entries[i].key_len) == 0)) {
            continue;
        }
        dedup.push_back(entries[i]);
    }
    return dedup;
}

// Iterative canonical hash walker over a yyjson_val* subtree (zero recursion!).
// Whitespace-, key-order-, and \u0068-escape-invariant, matching last-key-wins.
inline void canonical_hash_value(yyjson_val* root, Sha256Hasher& sha, FastHash128& fh) {
    struct HashTask {
        enum Kind : uint8_t { kVal, kTagOnly, kKeyBytes };
        Kind kind = kVal;
        yyjson_val* val = nullptr;
        const char* str = nullptr;
        size_t len = 0u;
        char tag = 0;
    };
    std::vector<HashTask> stack;
    stack.reserve(64u);
    stack.push_back({HashTask::kVal, root, nullptr, 0u, 0});

    while (!stack.empty()) {
        const HashTask t = stack.back();
        stack.pop_back();
        if (t.kind == HashTask::kTagOnly) {
            hash_tag(sha, fh, t.tag);
            continue;
        }
        if (t.kind == HashTask::kKeyBytes) {
            hash_tag(sha, fh, 'K');
            hash_bytes(sha, fh, t.str, t.len);
            continue;
        }

        yyjson_val* v = t.val;
        const uint8_t type = yyjson_get_type(v);
        if (type == YYJSON_TYPE_NULL) {
            hash_tag(sha, fh, 'N');
        } else if (type == YYJSON_TYPE_BOOL) {
            hash_tag(sha, fh, yyjson_get_bool(v) ? 'T' : 'F');
        } else if (type == YYJSON_TYPE_STR) {
            hash_tag(sha, fh, 'S');
            hash_bytes(sha, fh, yyjson_get_str(v), yyjson_get_len(v));
        } else if (type == YYJSON_TYPE_NUM) {
            const uint8_t sub = yyjson_get_subtype(v);
            if (sub == YYJSON_SUBTYPE_UINT) {
                char buf[32];
                const uint64_t u = yyjson_get_uint(v);
                auto res = std::to_chars(buf, buf + sizeof(buf), u);
                hash_tag(sha, fh, 'I');
                hash_bytes(sha, fh, buf, static_cast<size_t>(res.ptr - buf));
            } else if (sub == YYJSON_SUBTYPE_SINT) {
                char buf[32];
                const int64_t s = yyjson_get_sint(v);
                auto res = std::to_chars(buf, buf + sizeof(buf), s);
                hash_tag(sha, fh, 'I');
                hash_bytes(sha, fh, buf, static_cast<size_t>(res.ptr - buf));
            } else {
                const double d = yyjson_get_real(v);
                if (std::isnan(d)) {
                    hash_tag(sha, fh, 'D');
                    hash_bytes(sha, fh, "NaN", 3u);
                } else if (std::isinf(d)) {
                    hash_tag(sha, fh, 'D');
                    if (std::signbit(d)) {
                        hash_bytes(sha, fh, "-Inf", 4u);
                    } else {
                        hash_bytes(sha, fh, "Inf", 3u);
                    }
                } else if (d == 0.0) {
                    // Normalize -0.0 and +0.0 identically.
                    hash_tag(sha, fh, 'D');
                    hash_bytes(sha, fh, "0", 1u);
                } else if (std::isfinite(d) && d == std::trunc(d) && std::fabs(d) < 1e16) {
                    // Normalize integer-valued doubles (e.g. 1.0 -> "1") identically across C++/Python.
                    char buf[32];
                    const int64_t iv = static_cast<int64_t>(d);
                    auto res = std::to_chars(buf, buf + sizeof(buf), iv);
                    hash_tag(sha, fh, 'D');
                    hash_bytes(sha, fh, buf, static_cast<size_t>(res.ptr - buf));
                } else {
                    char buf[64];
                    auto res = std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::general);
                    hash_tag(sha, fh, 'D');
                    hash_bytes(sha, fh, buf, static_cast<size_t>(res.ptr - buf));
                }
            }
        } else if (type == YYJSON_TYPE_RAW) {
            hash_tag(sha, fh, 'R');
            hash_bytes(sha, fh, yyjson_get_raw(v), yyjson_get_len(v));
        } else if (type == YYJSON_TYPE_ARR) {
            const size_t n = yyjson_arr_size(v);
            hash_tag(sha, fh, '[');
            hash_u32_le(sha, fh, static_cast<uint32_t>(n));
            stack.push_back({HashTask::kTagOnly, nullptr, nullptr, 0u, ']'});
            std::vector<yyjson_val*> items;
            items.reserve(n);
            size_t idx = 0u, max = 0u;
            yyjson_val* item = nullptr;
            yyjson_arr_foreach(v, idx, max, item) {
                items.push_back(item);
            }
            for (size_t i = items.size(); i > 0u; --i) {
                stack.push_back({HashTask::kVal, items[i - 1u], nullptr, 0u, 0});
            }
        } else if (type == YYJSON_TYPE_OBJ) {
            std::vector<ObjEntry> dedup = canonical_sorted_entries(v);
            hash_tag(sha, fh, '{');
            hash_u32_le(sha, fh, static_cast<uint32_t>(dedup.size()));
            stack.push_back({HashTask::kTagOnly, nullptr, nullptr, 0u, '}'});
            for (size_t i = dedup.size(); i > 0u; --i) {
                const ObjEntry& e = dedup[i - 1u];
                stack.push_back({HashTask::kVal, e.val, nullptr, 0u, 0});
                stack.push_back({HashTask::kKeyBytes, nullptr, e.key, e.key_len, 0});
            }
        }
    }
}

inline void populate_digests(yyjson_val* root, IngressParseResult& out) {
    if (!yyjson_is_obj(root)) {
        return;
    }
    yyjson_val* tools = yyjson_obj_get(root, "tools");
    if (tools != nullptr && !yyjson_is_null(tools)) {
        Sha256Hasher sha;
        FastHash128 fh;
        canonical_hash_value(tools, sha, fh);
        out.tools_digest = sha.final();
        out.has_tools = true;
    }
    yyjson_val* rf = yyjson_obj_get(root, "response_format");
    if (rf != nullptr && !yyjson_is_null(rf)) {
        Sha256Hasher sha;
        FastHash128 fh;
        canonical_hash_value(rf, sha, fh);
        out.response_format_digest = sha.final();
        out.has_response_format = true;
    }
    yyjson_val* messages = yyjson_obj_get(root, "messages");
    if (messages != nullptr && yyjson_is_arr(messages)) {
        const size_t count = yyjson_arr_size(messages);
        out.message_count = count;
        out.message_chain_digests.reserve(count);
        out.message_raw_xxh3.reserve(count);

        static constexpr char kChainSeed[] = "omlx-turn-chain-v1";
        Sha256Hasher seed_sha;
        seed_sha.update(kChainSeed, sizeof(kChainSeed) - 1u);
        std::array<uint8_t, 32> prev_chain = seed_sha.final();

        size_t idx = 0u, max = 0u;
        yyjson_val* msg = nullptr;
        yyjson_arr_foreach(messages, idx, max, msg) {
            Sha256Hasher msg_sha;
            FastHash128 msg_fh;
            canonical_hash_value(msg, msg_sha, msg_fh);
            const std::array<uint8_t, 32> cur_msg = msg_sha.final();

            Sha256Hasher chain_sha;
            chain_sha.update(prev_chain.data(), 32u);
            chain_sha.update(cur_msg.data(), 32u);
            prev_chain = chain_sha.final();

            out.message_chain_digests.push_back(prev_chain);
            out.message_raw_xxh3.push_back(msg_fh.final());
        }
    }
}

// Parse + validate + digest purely in C/C++ with GIL released.
inline yyjson_doc* parse_and_digest_nogil(const uint8_t* data,
                                          size_t len,
                                          IngressParseResult& out) {
    out = IngressParseResult{};
    if (detect_bom(data, len, out.error_code, out.error_message)) {
        out.error_param = "body";
        return nullptr;
    }
    if (len == 0u) {
        out.error_code = kErrSyntax;
        out.error_byte_pos = 0u;
        out.error_param = "body";
        out.error_message = "Empty JSON body";
        return nullptr;
    }
    if (looks_like_utf16_no_bom(data, len)) {
        out.error_code = kErrInvalidUtf8OrSurrogate;
        out.error_byte_pos = 0u;
        out.error_param = "body";
        out.error_message = "Non-UTF-8 (NUL-interleaved / UTF-16) JSON payload rejected";
        return nullptr;
    }

    yyjson_read_err err{};
    yyjson_doc* doc = yyjson_read_opts(
        const_cast<char*>(reinterpret_cast<const char*>(data)),
        len,
        kOmlxJsonFlags,
        nullptr,
        &err);
    if (doc == nullptr) {
        diagnose_parse_failure(data, len, static_cast<uint64_t>(err.pos), err.msg, out);
        return nullptr;
    }

    yyjson_val* root = yyjson_doc_get_root(doc);
    uint64_t depth_fail_idx = 0u;
    if (!check_depth_iterative(root, depth_fail_idx)) {
        yyjson_doc_free(doc);
        out.ok = false;
        out.error_code = kErrDepthExceeded;
        out.error_byte_pos = depth_fail_idx;
        out.error_param = "body";
        out.error_message = "JSON nesting depth exceeds maximum allowed limit";
        return nullptr;
    }

    populate_digests(root, out);
    out.ok = true;
    out.error_code = kErrOk;
    return doc;
}

inline PyObject* make_scalar_py(yyjson_val* v) {
    const uint8_t type = yyjson_get_type(v);
    if (type == YYJSON_TYPE_NULL) {
        Py_INCREF(Py_None);
        return Py_None;
    }
    if (type == YYJSON_TYPE_BOOL) {
        PyObject* b = yyjson_get_bool(v) ? Py_True : Py_False;
        Py_INCREF(b);
        return b;
    }
    if (type == YYJSON_TYPE_STR) {
        const char* s = yyjson_get_str(v);
        const size_t n = yyjson_get_len(v);
        return PyUnicode_DecodeUTF8(s, static_cast<Py_ssize_t>(n), "strict");
    }
    if (type == YYJSON_TYPE_NUM) {
        const uint8_t sub = yyjson_get_subtype(v);
        if (sub == YYJSON_SUBTYPE_UINT) {
            return PyLong_FromUnsignedLongLong(yyjson_get_uint(v));
        }
        if (sub == YYJSON_SUBTYPE_SINT) {
            return PyLong_FromLongLong(yyjson_get_sint(v));
        }
        return PyFloat_FromDouble(yyjson_get_real(v));
    }
    if (type == YYJSON_TYPE_RAW) {
        const char* raw = yyjson_get_raw(v);
        const size_t raw_len = yyjson_get_len(v);
        std::string tmp(raw, raw_len);
        char* end_ptr = nullptr;
        PyObject* num = PyLong_FromString(tmp.c_str(), &end_ptr, 10);
        if (num != nullptr && end_ptr != nullptr && *end_ptr == '\0') {
            return num;
        }
        Py_XDECREF(num);
        PyErr_Clear();
        const double d = std::strtod(tmp.c_str(), &end_ptr);
        if (end_ptr != nullptr && *end_ptr == '\0') {
            return PyFloat_FromDouble(d);
        }
        PyErr_SetString(PyExc_ValueError, "Invalid raw numeric token in JSON");
        return nullptr;
    }
    PyErr_SetString(PyExc_RuntimeError, "Unexpected yyjson scalar type");
    return nullptr;
}

// Iterative chunked GIL-yielding DOM -> Python materializer (zero recursion).
// Caller MUST hold the GIL on entry and receives the GIL held on return.
inline PyObject* materialize_yyjson_yielding(yyjson_val* root, size_t yield_every_nodes) {
    if (!yyjson_is_ctn(root)) {
        return make_scalar_py(root);
    }

    struct MatFrame {
        yyjson_val* ctn = nullptr;
        PyObject* py_obj = nullptr;
        yyjson_arr_iter arr_it{};
        yyjson_obj_iter obj_it{};
        bool is_obj = false;
        Py_ssize_t arr_idx = 0;
    };

    const size_t threshold = std::max<size_t>(256u, yield_every_nodes);
    size_t nodes_since_yield = 0u;
    size_t bytes_since_yield = 0u;
    size_t msgs_since_yield = 0u;

    auto make_container = [](yyjson_val* ctn) -> PyObject* {
        if (yyjson_is_arr(ctn)) {
            return PyList_New(static_cast<Py_ssize_t>(yyjson_arr_size(ctn)));
        }
        return PyDict_New();
    };

    PyObject* py_root = make_container(root);
    if (py_root == nullptr) {
        return nullptr;
    }

    std::vector<MatFrame> stack;
    stack.reserve(64u);
    MatFrame rf;
    rf.ctn = root;
    rf.py_obj = py_root;
    rf.is_obj = yyjson_is_obj(root);
    if (rf.is_obj) {
        yyjson_obj_iter_init(root, &rf.obj_it);
    } else {
        yyjson_arr_iter_init(root, &rf.arr_it);
    }
    stack.push_back(rf);

    auto cleanup_on_error = [&]() -> PyObject* {
        for (size_t i = stack.size(); i > 1u; --i) {
            Py_DECREF(stack[i - 1u].py_obj);
        }
        Py_DECREF(py_root);
        return nullptr;
    };

    while (!stack.empty()) {
        MatFrame& top = stack.back();
        yyjson_val* next_val = nullptr;
        yyjson_val* next_key = nullptr;
        if (top.is_obj) {
            next_key = yyjson_obj_iter_next(&top.obj_it);
            if (next_key == nullptr) {
                if (stack.size() > 1u) {
                    Py_DECREF(top.py_obj);
                }
                stack.pop_back();
                continue;
            }
            next_val = yyjson_obj_iter_get_val(next_key);
        } else {
            next_val = yyjson_arr_iter_next(&top.arr_it);
            if (next_val == nullptr) {
                if (stack.size() > 1u) {
                    Py_DECREF(top.py_obj);
                }
                stack.pop_back();
                continue;
            }
        }

        PyObject* py_key = nullptr;
        if (top.is_obj) {
            const char* kstr = yyjson_get_str(next_key);
            const size_t klen = yyjson_get_len(next_key);
            py_key = PyUnicode_DecodeUTF8(kstr, static_cast<Py_ssize_t>(klen), "strict");
            if (py_key == nullptr) {
                return cleanup_on_error();
            }
            bytes_since_yield += klen;
        }

        if (yyjson_is_ctn(next_val)) {
            PyObject* child = make_container(next_val);
            if (child == nullptr) {
                Py_XDECREF(py_key);
                return cleanup_on_error();
            }
            int rc = 0;
            if (top.is_obj) {
                rc = PyDict_SetItem(top.py_obj, py_key, child);
                Py_DECREF(py_key);
                // PyDict_SetItem increfs child; our initial ref is owned by stack frame.
            } else {
                // PyList_SET_ITEM steals reference, so incref child for stack ownership.
                Py_INCREF(child);
                PyList_SET_ITEM(top.py_obj, top.arr_idx, child);
                top.arr_idx += 1;
            }
            if (rc != 0) {
                Py_DECREF(child);
                return cleanup_on_error();
            }
            MatFrame cf;
            cf.ctn = next_val;
            cf.py_obj = child;
            cf.is_obj = yyjson_is_obj(next_val);
            if (cf.is_obj) {
                yyjson_obj_iter_init(next_val, &cf.obj_it);
            } else {
                yyjson_arr_iter_init(next_val, &cf.arr_it);
            }
            stack.push_back(cf);
        } else {
            PyObject* py_val = make_scalar_py(next_val);
            if (py_val == nullptr) {
                Py_XDECREF(py_key);
                return cleanup_on_error();
            }
            if (yyjson_is_str(next_val)) {
                bytes_since_yield += yyjson_get_len(next_val);
            }
            if (top.is_obj) {
                const int rc = PyDict_SetItem(top.py_obj, py_key, py_val);
                Py_DECREF(py_key);
                Py_DECREF(py_val);
                if (rc != 0) {
                    return cleanup_on_error();
                }
            } else {
                PyList_SET_ITEM(top.py_obj, top.arr_idx, py_val);
                top.arr_idx += 1;
            }
        }

        nodes_since_yield += 1u;
        if (stack.size() == 1u && !stack.back().is_obj) {
            msgs_since_yield += 1u;
        }
        if (nodes_since_yield >= threshold || bytes_since_yield >= kDefaultYieldBytes ||
            msgs_since_yield >= kDefaultYieldMessages) {
            nodes_since_yield = 0u;
            bytes_since_yield = 0u;
            msgs_since_yield = 0u;
            PyThreadState* tstate = PyEval_SaveThread();
            PyEval_RestoreThread(tstate);
        }
    }

    return py_root;
}

class PyBufferGuard {
public:
    Py_buffer view{};
    bool active = false;

    bool acquire(PyObject* obj) {
        if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) != 0) {
            return false;
        }
        active = true;
        return true;
    }

    ~PyBufferGuard() {
        if (active) {
            PyBuffer_Release(&view);
        }
    }

    PyBufferGuard() = default;
    PyBufferGuard(const PyBufferGuard&) = delete;
    PyBufferGuard& operator=(const PyBufferGuard&) = delete;
};

}  // namespace

IngressParseResult parse_and_digest(nb::bytes raw_bytes) {
    PyBufferGuard guard;
    if (!guard.acquire(raw_bytes.ptr())) {
        throw nb::python_error();
    }
    const auto* data = static_cast<const uint8_t*>(guard.view.buf);
    const size_t len = static_cast<size_t>(guard.view.len);
    IngressParseResult out;
    yyjson_doc* doc = nullptr;
    {
        nb::gil_scoped_release release;
        doc = parse_and_digest_nogil(data, len, out);
        if (doc != nullptr) {
            yyjson_doc_free(doc);
        }
    }
    return out;
}

IngressParseResult canonical_digest_json(nb::bytes raw_bytes) {
    return parse_and_digest(raw_bytes);
}

IngressParseResult find_lone_surrogate_utf8(nb::bytes raw_bytes) {
    PyBufferGuard guard;
    if (!guard.acquire(raw_bytes.ptr())) {
        throw nb::python_error();
    }
    const auto* data = static_cast<const uint8_t*>(guard.view.buf);
    const size_t len = static_cast<size_t>(guard.view.len);
    IngressParseResult out;
    {
        nb::gil_scoped_release release;
        if (detect_bom(data, len, out.error_code, out.error_message)) {
            out.ok = false;
            out.error_param = "body";
        } else if (looks_like_utf16_no_bom(data, len)) {
            out.ok = false;
            out.error_code = kErrInvalidUtf8OrSurrogate;
            out.error_param = "body";
            out.error_message = "Non-UTF-8 (NUL-interleaved / UTF-16) JSON payload rejected";
        } else {
            size_t bad_pos = 0u;
            bool is_surr = false;
            if (!validate_strict_utf8(data, len, bad_pos, is_surr)) {
                out.ok = false;
                out.error_code = kErrInvalidUtf8OrSurrogate;
                out.error_byte_pos = bad_pos;
                out.error_param = "body";
                out.error_message = is_surr
                                        ? "Invalid UTF-8 (WTF-8 surrogate byte sequence)"
                                        : "Invalid UTF-8 byte sequence";
            } else {
                out.ok = true;
                out.error_code = kErrOk;
            }
        }
    }
    return out;
}

nb::tuple parse_json_bytes(nb::bytes raw_bytes, size_t yield_every_nodes = kDefaultYieldNodes) {
    PyBufferGuard guard;
    if (!guard.acquire(raw_bytes.ptr())) {
        throw nb::python_error();
    }
    const auto* data = static_cast<const uint8_t*>(guard.view.buf);
    const size_t len = static_cast<size_t>(guard.view.len);
    IngressParseResult out;
    yyjson_doc* doc = nullptr;
    {
        nb::gil_scoped_release release;
        doc = parse_and_digest_nogil(data, len, out);
    }
    if (doc == nullptr) {
        return nb::make_tuple(std::move(out), nb::none());
    }
    PyObject* py_val = materialize_yyjson_yielding(yyjson_doc_get_root(doc), yield_every_nodes);
    {
        nb::gil_scoped_release release;
        yyjson_doc_free(doc);
    }
    if (py_val == nullptr) {
        throw nb::python_error();
    }
    return nb::make_tuple(std::move(out), nb::steal<nb::object>(py_val));
}

nb::tuple materialize_messages_slice(nb::bytes raw_bytes,
                                     size_t start_idx,
                                     size_t yield_every_nodes = kDefaultYieldNodes) {
    PyBufferGuard guard;
    if (!guard.acquire(raw_bytes.ptr())) {
        throw nb::python_error();
    }
    const auto* data = static_cast<const uint8_t*>(guard.view.buf);
    const size_t len = static_cast<size_t>(guard.view.len);
    IngressParseResult out;
    yyjson_doc* doc = nullptr;
    {
        nb::gil_scoped_release release;
        doc = parse_and_digest_nogil(data, len, out);
    }
    if (doc == nullptr) {
        return nb::make_tuple(std::move(out), nb::none());
    }
    yyjson_val* root = yyjson_doc_get_root(doc);
    yyjson_val* messages = yyjson_is_obj(root) ? yyjson_obj_get(root, "messages") : nullptr;
    if (messages == nullptr || !yyjson_is_arr(messages)) {
        nb::gil_scoped_release release;
        yyjson_doc_free(doc);
        return nb::make_tuple(std::move(out), nb::list());
    }
    const size_t total = yyjson_arr_size(messages);
    const size_t clamped = std::min<size_t>(start_idx, total);
    const size_t slice_len = total - clamped;
    PyObject* py_list = PyList_New(static_cast<Py_ssize_t>(slice_len));
    if (py_list == nullptr) {
        {
            nb::gil_scoped_release release;
            yyjson_doc_free(doc);
        }
        throw nb::python_error();
    }
    size_t idx = 0u, max = 0u;
    yyjson_val* msg = nullptr;
    size_t dst = 0u;
    yyjson_arr_foreach(messages, idx, max, msg) {
        if (idx < clamped) {
            continue;
        }
        PyObject* item = materialize_yyjson_yielding(msg, yield_every_nodes);
        if (item == nullptr) {
            Py_DECREF(py_list);
            {
                nb::gil_scoped_release release;
                yyjson_doc_free(doc);
            }
            throw nb::python_error();
        }
        PyList_SET_ITEM(py_list, static_cast<Py_ssize_t>(dst), item);
        dst += 1u;
    }
    {
        nb::gil_scoped_release release;
        yyjson_doc_free(doc);
    }
    return nb::make_tuple(std::move(out), nb::steal<nb::object>(py_list));
}

}  // namespace omlx::ingress_json

NB_MODULE(_omlx_ingress_json, m) {
    using namespace omlx::ingress_json;
    m.doc() = "UP7-P1 GIL-free yyjson ingress parser and canonical SHA-256 digest module";

    m.attr("ERR_OK") = kErrOk;
    m.attr("ERR_INVALID_UTF8_OR_SURROGATE") = kErrInvalidUtf8OrSurrogate;
    m.attr("ERR_BOM_REJECTED") = kErrBomRejected;
    m.attr("ERR_SYNTAX") = kErrSyntax;
    m.attr("ERR_DEPTH_EXCEEDED") = kErrDepthExceeded;
    m.attr("MAX_JSON_DEPTH") = kMaxJsonDepth;

    nb::class_<IngressParseResult>(m, "IngressParseResult")
        .def(nb::init<>())
        .def_ro("ok", &IngressParseResult::ok)
        .def_ro("error_code", &IngressParseResult::error_code)
        .def_ro("error_byte_pos", &IngressParseResult::error_byte_pos)
        .def_ro("error_param", &IngressParseResult::error_param)
        .def_ro("error_message", &IngressParseResult::error_message)
        .def_ro("message_chain_digests", &IngressParseResult::message_chain_digests)
        .def_ro("message_raw_xxh3", &IngressParseResult::message_raw_xxh3)
        .def_ro("tools_digest", &IngressParseResult::tools_digest)
        .def_ro("has_tools", &IngressParseResult::has_tools)
        .def_ro("response_format_digest", &IngressParseResult::response_format_digest)
        .def_ro("has_response_format", &IngressParseResult::has_response_format)
        .def_ro("message_count", &IngressParseResult::message_count);

    m.def("parse_and_digest", &parse_and_digest, nb::arg("raw_bytes"));
    m.def("canonical_digest_json", &canonical_digest_json, nb::arg("raw_bytes"));
    m.def("find_lone_surrogate_utf8", &find_lone_surrogate_utf8, nb::arg("raw_bytes"));
    m.def("parse_json_bytes",
          &parse_json_bytes,
          nb::arg("raw_bytes"),
          nb::arg("yield_every_nodes") = kDefaultYieldNodes);
    m.def("materialize_messages_slice",
          &materialize_messages_slice,
          nb::arg("raw_bytes"),
          nb::arg("start_idx"),
          nb::arg("yield_every_nodes") = kDefaultYieldNodes);
}
