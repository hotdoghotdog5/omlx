// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace omlx::serving_fsm {

enum TokenFlags : uint16_t {
    kTokPureAscii = 1u << 0,
    kTokJsonClean = 1u << 1,     // no '"', '\\', or byte < 0x20
    kTokSingleSpace = 1u << 2,   // raw == " " (unconditional holdback when trim_opening_space)
    kTokLeadingSpace = 1u << 3,  // raw_len > 0 && raw[0] == 0x20
    kTokHasTrigger = 1u << 4,    // '<', '[', ']', '\r', '\n', or 0xEF 0xBD 0x9C ('｜')
    kTokUtf8Complete = 1u << 5,  // valid standalone UTF-8 sequence
    kTokIsSpecial = 1u << 6,     // tokenizer.json added_tokens[special==true]
    kTokIsAdded = 1u << 7,       // ANY tokenizer.json added_tokens entry (special true OR false)
    kTokLenOverflow = 1u << 8,   // byte_len == 0xFFFF -> lookup overflow side table
};

// Bjorn Hohrmann 12-state UTF-8 DFA, strictly upstream of StopAC256.
class Utf8StreamFsm {
public:
    static constexpr uint8_t kUtf8Accept = 0;
    static constexpr uint8_t kUtf8Reject = 12;
    static constexpr uint8_t kFffd[3] = {0xEF, 0xBF, 0xBD};

    static constexpr uint8_t kUtf8d[364] = {
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,  9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,
        7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,  7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,
        8,8,2,2,2,2,2,2,2,2,2,2,2,2,2,2,  2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
        10,3,3,3,3,3,3,3,3,3,3,3,3,4,3,3, 11,6,6,6,5,8,8,8,8,8,8,8,8,8,8,8,
        0,12,24,36,60,96,84,12,12,12,48,72, 12,12,12,12,12,12,12,12,12,12,12,12,
        12, 0,12,12,12,12,12, 0,12, 0,12,12, 12,24,12,12,12,12,12,24,12,24,12,12,
        12,12,12,12,12,12,12,24,12,12,12,12, 12,24,12,12,12,12,12,12,12,24,12,12,
        12,12,12,12,12,12,12,36,12,36,12,12, 12,36,12,12,12,12,12,36,12,36,12,12,
        12,36,12,12,12,12,12,12,12,12,12,12,
    };

    uint8_t state = kUtf8Accept;
    uint8_t pending[4] = {};
    uint8_t pending_len = 0;

    void reset() noexcept {
        state = kUtf8Accept;
        pending_len = 0;
        pending[0] = 0;
        pending[1] = 0;
        pending[2] = 0;
        pending[3] = 0;
    }

    bool has_pending() const noexcept {
        return pending_len > 0 || state != kUtf8Accept;
    }

    static bool is_valid_complete_utf8(const uint8_t* data, size_t len) noexcept {
        uint8_t st = kUtf8Accept;
        for (size_t i = 0; i < len; ++i) {
            uint8_t type = kUtf8d[data[i]];
            st = kUtf8d[256u + st + type];
            if (st == kUtf8Reject) {
                return false;
            }
        }
        return st == kUtf8Accept;
    }

    template <typename EmitFn>
    void feed(const uint8_t* data, size_t len, uint16_t flags, EmitFn&& emit) {
        if (len == 0) {
            return;
        }
        if (state == kUtf8Accept && (flags & kTokUtf8Complete) != 0) {
            emit(data, len);
            return;
        }
        size_t clean_start = 0;
        for (size_t i = 0; i < len; ++i) {
            const uint8_t b = data[i];
            if (state == kUtf8Accept && b < 0x80) {
                continue;
            }
            if (state == kUtf8Accept && i > clean_start) {
                emit(data + clean_start, i - clean_start);
            }
            const uint8_t type = kUtf8d[b];
            const uint8_t next = kUtf8d[256u + state + type];
            if (next == kUtf8Accept) {
                if (pending_len > 0) {
                    if (pending_len < 4) {
                        pending[pending_len++] = b;
                    }
                    emit(pending, pending_len);
                    pending_len = 0;
                } else {
                    emit(&b, 1);
                }
                state = kUtf8Accept;
                clean_start = i + 1;
            } else if (next == kUtf8Reject) {
                emit(kFffd, 3);
                state = kUtf8Accept;
                if (pending_len > 0) {
                    pending_len = 0;
                    clean_start = i;
                    // Re-examine current byte in ground state (CPython/WHATWG parity).
                    const uint8_t retry_type = kUtf8d[b];
                    const uint8_t retry_next = kUtf8d[256u + retry_type];
                    if (b < 0x80) {
                        clean_start = i;
                    } else if (retry_next == kUtf8Reject) {
                        emit(kFffd, 3);
                        clean_start = i + 1;
                    } else {
                        pending[0] = b;
                        pending_len = 1;
                        state = retry_next;
                        clean_start = i + 1;
                    }
                } else {
                    clean_start = i + 1;
                }
            } else {
                if (pending_len < 4) {
                    pending[pending_len++] = b;
                }
                state = next;
                clean_start = i + 1;
            }
        }
        if (state == kUtf8Accept && clean_start < len) {
            emit(data + clean_start, len - clean_start);
        }
    }

    template <typename EmitFn>
    void flush(EmitFn&& emit) {
        if (pending_len > 0 || state != kUtf8Accept) {
            emit(kFffd, 3);
            pending_len = 0;
            state = kUtf8Accept;
        }
    }

    static std::string decode_replace(const uint8_t* data, size_t len) {
        std::string out;
        out.reserve(len + 8);
        Utf8StreamFsm fsm;
        auto sink = [&out](const uint8_t* p, size_t n) {
            out.append(reinterpret_cast<const char*>(p), n);
        };
        fsm.feed(data, len, 0, sink);
        fsm.flush(sink);
        return out;
    }
};

}  // namespace omlx::serving_fsm
