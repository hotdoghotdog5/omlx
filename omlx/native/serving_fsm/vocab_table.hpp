// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "utf8_fsm.hpp"

namespace omlx::serving_fsm {

struct alignas(8) TokenMeta {
    uint32_t byte_off = 0;
    uint16_t byte_len = 0;  // 0..65534 inline; 0xFFFF -> overflow_lens side table
    uint16_t flags = 0;
};
static_assert(sizeof(TokenMeta) == 8, "TokenMeta must remain exactly 8 bytes");

struct TokenSpan {
    const uint8_t* data = nullptr;
    size_t len = 0;
    uint16_t flags = 0;
};

class FlatVocabTable {
public:
    static constexpr uint32_t kBinaryMagic = 0x5456464Fu;  // "OFVT"
    static constexpr uint32_t kBinaryVersion = 1u;
    static constexpr uint16_t kLenOverflowSentinel = 0xFFFFu;

    std::vector<TokenMeta> meta;
    std::vector<uint8_t> arena;
    std::unordered_map<uint32_t, uint32_t> overflow_lens;
    uint32_t added_count = 0;
    uint32_t special_count = 0;
    uint32_t leading_space_count = 0;
    int32_t single_space_id = -1;
    uint32_t max_token_bytes = 0;
    bool byte_level_verified = false;

    static uint16_t classify_flags(
        const uint8_t* ptr,
        size_t len,
        bool is_special,
        bool is_added
    ) noexcept {
        uint16_t flags = 0;
        bool pure_ascii = true;
        bool json_clean = true;
        bool has_trigger = false;

        for (size_t i = 0; i < len; ++i) {
            const uint8_t c = ptr[i];
            if (c >= 0x80u) {
                pure_ascii = false;
            }
            if (c < 0x20u || c == '"' || c == '\\') {
                json_clean = false;
            }
            if (c == '<' || c == '[' || c == ']' || c == '\r' || c == '\n') {
                has_trigger = true;
            } else if (
                c == 0xEFu
                && i + 2 < len
                && ptr[i + 1] == 0xBDu
                && ptr[i + 2] == 0x9Cu
            ) {
                has_trigger = true;
            }
        }

        if (pure_ascii) {
            flags |= kTokPureAscii;
        }
        if (json_clean) {
            flags |= kTokJsonClean;
        }
        if (len == 1 && ptr[0] == 0x20u) {
            flags |= kTokSingleSpace;
        }
        if (len > 0 && ptr[0] == 0x20u) {
            flags |= kTokLeadingSpace;
        }
        if (has_trigger) {
            flags |= kTokHasTrigger;
        }
        if (pure_ascii || Utf8StreamFsm::is_valid_complete_utf8(ptr, len)) {
            flags |= kTokUtf8Complete;
        }
        if (is_special) {
            flags |= kTokIsSpecial;
        }
        if (is_added) {
            flags |= kTokIsAdded;
        }
        if (len >= kLenOverflowSentinel) {
            flags |= kTokLenOverflow;
        }
        return flags;
    }

    void build_from_raw(
        const std::vector<std::string>& tokens,
        const std::vector<uint8_t>& is_special,
        const std::vector<uint8_t>& is_added,
        bool is_byte_level,
        uint32_t added_collision_count
    ) {
        if (!is_byte_level) {
            throw std::invalid_argument("FlatVocabTable requires ByteLevel tokenizer decoder");
        }
        if (added_collision_count != 0) {
            throw std::invalid_argument("FlatVocabTable detected ord>=128 added_tokens collision");
        }
        if (is_special.size() != tokens.size() || is_added.size() != tokens.size()) {
            throw std::invalid_argument("FlatVocabTable flag vector size mismatch");
        }

        meta.clear();
        arena.clear();
        overflow_lens.clear();
        added_count = 0;
        special_count = 0;
        leading_space_count = 0;
        single_space_id = -1;
        max_token_bytes = 0;
        byte_level_verified = true;

        size_t total_bytes = 0;
        for (const auto& tok : tokens) {
            if (tok.size() > std::numeric_limits<uint32_t>::max()) {
                throw std::overflow_error("Token length exceeds uint32_t");
            }
            if (total_bytes > std::numeric_limits<uint32_t>::max() - tok.size()) {
                throw std::overflow_error("FlatVocabTable arena exceeds uint32_t");
            }
            total_bytes += tok.size();
        }

        meta.resize(tokens.size());
        arena.reserve(total_bytes);

        for (size_t id = 0; id < tokens.size(); ++id) {
            const auto& tok = tokens[id];
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(tok.data());
            const size_t len = tok.size();
            const uint32_t off = static_cast<uint32_t>(arena.size());
            if (len > 0) {
                arena.insert(arena.end(), ptr, ptr + len);
            }
            const bool sp = is_special[id] != 0;
            const bool ad = is_added[id] != 0;
            const uint16_t flags = classify_flags(ptr, len, sp, ad);
            uint16_t inline_len = static_cast<uint16_t>(len);
            if (len >= kLenOverflowSentinel) {
                inline_len = kLenOverflowSentinel;
                overflow_lens[static_cast<uint32_t>(id)] = static_cast<uint32_t>(len);
            }
            meta[id] = TokenMeta{off, inline_len, flags};
            if (ad) {
                ++added_count;
            }
            if (sp) {
                ++special_count;
            }
            if ((flags & kTokLeadingSpace) != 0) {
                ++leading_space_count;
            }
            if ((flags & kTokSingleSpace) != 0 && single_space_id < 0) {
                single_space_id = static_cast<int32_t>(id);
            }
            if (len > max_token_bytes) {
                max_token_bytes = static_cast<uint32_t>(len);
            }
        }
    }

    size_t token_count() const noexcept {
        return meta.size();
    }

    size_t meta_bytes() const noexcept {
        return meta.size() * sizeof(TokenMeta);
    }

    size_t arena_bytes() const noexcept {
        return arena.size();
    }

    TokenSpan token_span(uint32_t token_id) const {
        if (token_id >= meta.size()) {
            throw std::out_of_range("token_id out of FlatVocabTable bounds");
        }
        const TokenMeta& tm = meta[token_id];
        size_t len = tm.byte_len;
        if ((tm.flags & kTokLenOverflow) != 0) {
            const auto it = overflow_lens.find(token_id);
            if (it == overflow_lens.end()) {
                throw std::runtime_error("missing overflow length entry in FlatVocabTable");
            }
            len = it->second;
        }
        if (static_cast<size_t>(tm.byte_off) > arena.size() || len > arena.size() - tm.byte_off) {
            throw std::out_of_range("corrupted token span in FlatVocabTable");
        }
        return TokenSpan{arena.data() + tm.byte_off, len, tm.flags};
    }

    std::string_view token_view(uint32_t token_id) const {
        const TokenSpan sp = token_span(token_id);
        return std::string_view(reinterpret_cast<const char*>(sp.data), sp.len);
    }

    void save_to_bin(const std::string& path) const {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("failed to open FlatVocabTable binary for write");
        }
        const uint32_t magic = kBinaryMagic;
        const uint32_t ver = kBinaryVersion;
        const uint32_t vcount = static_cast<uint32_t>(meta.size());
        const uint32_t asize = static_cast<uint32_t>(arena.size());
        const uint32_t ocount = static_cast<uint32_t>(overflow_lens.size());
        const uint32_t flags_hdr = byte_level_verified ? 1u : 0u;
        out.write(reinterpret_cast<const char*>(&magic), 4);
        out.write(reinterpret_cast<const char*>(&ver), 4);
        out.write(reinterpret_cast<const char*>(&vcount), 4);
        out.write(reinterpret_cast<const char*>(&asize), 4);
        out.write(reinterpret_cast<const char*>(&ocount), 4);
        out.write(reinterpret_cast<const char*>(&flags_hdr), 4);
        if (vcount > 0) {
            out.write(
                reinterpret_cast<const char*>(meta.data()),
                static_cast<std::streamsize>(vcount * sizeof(TokenMeta))
            );
        }
        if (asize > 0) {
            out.write(reinterpret_cast<const char*>(arena.data()), static_cast<std::streamsize>(asize));
        }
        for (const auto& [tid, full_len] : overflow_lens) {
            out.write(reinterpret_cast<const char*>(&tid), 4);
            out.write(reinterpret_cast<const char*>(&full_len), 4);
        }
        if (!out) {
            throw std::runtime_error("failed writing FlatVocabTable binary");
        }
    }

    void load_from_bin(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            throw std::runtime_error("failed to open FlatVocabTable binary for read");
        }
        uint32_t magic = 0;
        uint32_t ver = 0;
        uint32_t vcount = 0;
        uint32_t asize = 0;
        uint32_t ocount = 0;
        uint32_t flags_hdr = 0;
        in.read(reinterpret_cast<char*>(&magic), 4);
        in.read(reinterpret_cast<char*>(&ver), 4);
        in.read(reinterpret_cast<char*>(&vcount), 4);
        in.read(reinterpret_cast<char*>(&asize), 4);
        in.read(reinterpret_cast<char*>(&ocount), 4);
        in.read(reinterpret_cast<char*>(&flags_hdr), 4);
        if (!in || magic != kBinaryMagic || ver != kBinaryVersion) {
            throw std::runtime_error("invalid FlatVocabTable binary header");
        }
        if ((flags_hdr & 1u) == 0) {
            throw std::runtime_error("FlatVocabTable binary missing ByteLevel verification");
        }
        meta.resize(vcount);
        arena.resize(asize);
        overflow_lens.clear();
        if (vcount > 0) {
            in.read(
                reinterpret_cast<char*>(meta.data()),
                static_cast<std::streamsize>(vcount * sizeof(TokenMeta))
            );
        }
        if (asize > 0) {
            in.read(reinterpret_cast<char*>(arena.data()), static_cast<std::streamsize>(asize));
        }
        for (uint32_t i = 0; i < ocount; ++i) {
            uint32_t tid = 0;
            uint32_t full_len = 0;
            in.read(reinterpret_cast<char*>(&tid), 4);
            in.read(reinterpret_cast<char*>(&full_len), 4);
            if (!in || tid >= vcount) {
                throw std::runtime_error("invalid overflow entry in FlatVocabTable binary");
            }
            overflow_lens[tid] = full_len;
        }
        if (!in) {
            throw std::runtime_error("truncated FlatVocabTable binary");
        }

        added_count = 0;
        special_count = 0;
        leading_space_count = 0;
        single_space_id = -1;
        max_token_bytes = 0;
        byte_level_verified = true;

        for (uint32_t id = 0; id < vcount; ++id) {
            const TokenSpan sp = token_span(id);
            if ((sp.flags & kTokIsAdded) != 0) {
                ++added_count;
            }
            if ((sp.flags & kTokIsSpecial) != 0) {
                ++special_count;
            }
            if ((sp.flags & kTokLeadingSpace) != 0) {
                ++leading_space_count;
            }
            if ((sp.flags & kTokSingleSpace) != 0 && single_space_id < 0) {
                single_space_id = static_cast<int32_t>(id);
            }
            if (sp.len > max_token_bytes) {
                max_token_bytes = static_cast<uint32_t>(sp.len);
            }
        }
    }
};

}  // namespace omlx::serving_fsm
