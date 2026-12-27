// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "dsml_parser.hpp"
#include "fast_buf.hpp"
#include "logprobs_fmt.hpp"
#include "stop_ac.hpp"
#include "utf8_fsm.hpp"
#include "vocab_table.hpp"

namespace omlx::serving_fsm {

enum Protocol : uint8_t {
    kProtoOpenAIChat = 0,
    kProtoAnthropic = 1,
    kProtoResponses = 2,
    kProtoCompletions = 3,
};

enum StopMode : uint8_t {
    kSkipLeadingThink = 0,
    kRawBeforeThink = 1,
};

enum DescFlags : uint32_t {
    kDescStopped = 1u << 0,
    kDescFinishStop = 1u << 1,
    kDescFinishLength = 1u << 2,
    kDescFinishToolCalls = 1u << 3,
    kDescNeedsPyDsmlFallback = 1u << 4,
    kDescInvalidToolCall = 1u << 5,
    kDescFallbackToolFilter = 1u << 6,
    kDescHasVisibleOutput = 1u << 7,
    kDescTruncated = 1u << 8,
};

struct SlotConfig {
    uint8_t protocol = kProtoOpenAIChat;
    uint8_t stop_mode = kSkipLeadingThink;
    bool stop_in_tool_args = false;
    bool trim_opening_space = true;
    bool include_chunk_tokens = false;
    bool json_null_nonfinite = true;
    bool start_in_thinking = false;
    bool leading_only = false;
    bool has_tools = false;
    bool ignore_eos = false;
    bool use_dsml = true;
    bool chunked_http = false;
    bool record_token_ids = false;
    bool fallback_tool_filter = false;
};

struct alignas(16) SlotDesc {
    uint32_t off = 0;
    uint32_t len = 0;
    uint32_t flags = 0;
    uint32_t emitted_tokens = 0;
};
static_assert(sizeof(SlotDesc) == 16, "SlotDesc must remain exactly 16 bytes");

inline std::string build_sse_prefix(
    std::string_view response_id,
    std::string_view model,
    int64_t created,
    uint8_t protocol
) {
    FastBuf buf(256u);
    if (protocol == kProtoOpenAIChat) {
        buf.append_sv("data: {\"id\":");
        buf.append_json_string(response_id);
        buf.append_sv(",\"object\":\"chat.completion.chunk\",\"created\":");
        buf.append_u64_dec(static_cast<uint64_t>(created >= 0 ? created : 0));
        buf.append_sv(",\"model\":");
        buf.append_json_string(model);
        buf.append_sv(",\"choices\":[{\"index\":0,\"delta\":");
    } else if (protocol == kProtoCompletions) {
        buf.append_sv("data: {\"id\":");
        buf.append_json_string(response_id);
        buf.append_sv(",\"object\":\"text_completion\",\"created\":");
        buf.append_u64_dec(static_cast<uint64_t>(created >= 0 ? created : 0));
        buf.append_sv(",\"model\":");
        buf.append_json_string(model);
        buf.append_sv(",\"choices\":[{\"index\":0,\"text\":");
    } else if (protocol == kProtoAnthropic) {
        buf.append_sv("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":");
    } else if (protocol == kProtoResponses) {
        buf.append_sv("{\"id\":");
        buf.append_json_string(response_id);
        buf.append_sv(",\"model\":");
        buf.append_json_string(model);
        buf.push('}');
    }
    return std::string(buf.view());
}

// Mirrors omlx/sse_egress.py SseContentParityFilter verbatim (incl. b7b5f2b3).
struct SseParityFsm {
    bool hold_tool_newlines = false;
    bool awaiting_post_think_content = false;
    bool content_started = false;
    std::string held_newlines;
    std::string combined_scratch;

    void reset(bool hold_nl) {
        hold_tool_newlines = hold_nl;
        awaiting_post_think_content = false;
        content_started = false;
        held_newlines.clear();
        combined_scratch.clear();
    }

    void on_thinking_closed() noexcept {
        if (!content_started) {
            awaiting_post_think_content = true;
        }
    }

    void discard_held_newlines() noexcept {
        held_newlines.clear();
    }

    void trim_post_think(std::string_view in, std::string& out) {
        out.clear();
        if (in.empty()) {
            return;
        }
        size_t start = 0;
        if (awaiting_post_think_content) {
            while (start < in.size() && (in[start] == '\r' || in[start] == '\n')) {
                ++start;
            }
            if (start >= in.size()) {
                return;
            }
            awaiting_post_think_content = false;
        }
        content_started = true;
        out.assign(in.data() + start, in.size() - start);
    }

    void filter_content(std::string_view in, std::string& out) {
        out.clear();
        if (in.empty()) {
            return;
        }
        if (!hold_tool_newlines) {
            out.assign(in.data(), in.size());
            return;
        }
        combined_scratch.clear();
        combined_scratch.reserve(held_newlines.size() + in.size());
        combined_scratch.append(held_newlines);
        combined_scratch.append(in);
        size_t end = combined_scratch.size();
        while (end > 0 && (combined_scratch[end - 1u] == '\r' || combined_scratch[end - 1u] == '\n')) {
            --end;
        }
        held_newlines.assign(combined_scratch.data() + end, combined_scratch.size() - end);
        out.assign(combined_scratch.data(), end);
    }

    void finish(bool has_tool_calls, std::string& out) {
        out.clear();
        if (!has_tool_calls && !held_newlines.empty()) {
            out.swap(held_newlines);
        } else {
            held_newlines.clear();
        }
    }
};

// Complete C++20 port of omlx/api/thinking.py ThinkingParser (incl. Hy3 & MiniMax tags & finish recovery).
struct ThinkingStage {
    static constexpr std::string_view kOpenTag = "<think>";
    static constexpr std::string_view kCloseTag = "</think>";
    static constexpr std::string_view kMinimaxOpenTag = "<mm:think>";
    static constexpr std::string_view kMinimaxCloseTag = "</mm:think>";
    static constexpr std::string_view kHy3OpenTag = "<think:opensource>";
    static constexpr std::string_view kHy3CloseTag = "</think:opensource>";

    bool in_thinking = false;
    bool leading_only = false;
    bool tags_done = false;
    bool text_seen = false;
    bool close_seen = false;
    bool content_emitted = false;
    std::string buf;
    std::string thinking_accumulated;

    void reset(bool start_in_think, bool lead_only) {
        in_thinking = start_in_think;
        leading_only = lead_only;
        tags_done = false;
        text_seen = false;
        close_seen = false;
        content_emitted = false;
        buf.clear();
        thinking_accumulated.clear();
    }

    static bool could_be_tag(std::string_view rem) noexcept {
        const size_t n = rem.size();
        if (n >= kHy3CloseTag.size()) {
            return false;
        }
        for (std::string_view tag : {
            kOpenTag,
            kCloseTag,
            kMinimaxOpenTag,
            kMinimaxCloseTag,
            kHy3OpenTag,
            kHy3CloseTag,
        }) {
            if (n < tag.size() && tag.substr(0, n) == rem) {
                return true;
            }
        }
        return false;
    }

    static bool is_ascii_ws(char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    }

    void close_thinking() noexcept {
        in_thinking = false;
        close_seen = true;
        if (leading_only) {
            tags_done = true;
        }
    }

    void feed(std::string_view chunk, std::string& think_out, std::string& content_out) {
        think_out.clear();
        content_out.clear();
        if (chunk.empty()) {
            return;
        }

        std::string combined;
        const char* ptr = chunk.data();
        size_t len = chunk.size();
        if (!buf.empty()) {
            combined.reserve(buf.size() + chunk.size());
            combined.append(buf);
            combined.append(chunk);
            buf.clear();
            ptr = combined.data();
            len = combined.size();
        }
        const std::string_view text(ptr, len);

        size_t i = 0;
        while (i < len) {
            if (tags_done) {
                content_out.append(ptr + i, len - i);
                break;
            }
            const void* lt = std::memchr(ptr + i, '<', len - i);
            const size_t next_lt = (lt == nullptr)
                ? len
                : static_cast<size_t>(static_cast<const char*>(lt) - ptr);

            if (next_lt > i) {
                const std::string_view run(ptr + i, next_lt - i);
                if (in_thinking) {
                    for (char ch : run) {
                        if (!is_ascii_ws(ch)) {
                            text_seen = true;
                            break;
                        }
                    }
                    think_out.append(run);
                    i = next_lt;
                } else if (leading_only) {
                    size_t ws_end = 0;
                    while (ws_end < run.size() && is_ascii_ws(run[ws_end])) {
                        ++ws_end;
                    }
                    if (ws_end < run.size()) {
                        text_seen = true;
                        tags_done = true;
                        content_out.append(run);
                        i = next_lt;
                        if (i < len) {
                            content_out.append(ptr + i, len - i);
                        }
                        break;
                    }
                    content_out.append(run);
                    i = next_lt;
                } else {
                    for (char ch : run) {
                        if (!is_ascii_ws(ch)) {
                            text_seen = true;
                            break;
                        }
                    }
                    content_out.append(run);
                    i = next_lt;
                }
            }

            if (i >= len) {
                break;
            }

            const std::string_view rem = text.substr(i);
            const bool can_open = !leading_only || !text_seen;
            if (can_open && rem.substr(0, kOpenTag.size()) == kOpenTag) {
                in_thinking = true;
                i += kOpenTag.size();
                continue;
            }
            if (can_open && rem.substr(0, kMinimaxOpenTag.size()) == kMinimaxOpenTag) {
                in_thinking = true;
                i += kMinimaxOpenTag.size();
                continue;
            }
            if (can_open && rem.substr(0, kHy3OpenTag.size()) == kHy3OpenTag) {
                in_thinking = true;
                i += kHy3OpenTag.size();
                continue;
            }
            if (rem.substr(0, kCloseTag.size()) == kCloseTag) {
                close_thinking();
                i += kCloseTag.size();
                continue;
            }
            if (rem.substr(0, kMinimaxCloseTag.size()) == kMinimaxCloseTag) {
                close_thinking();
                i += kMinimaxCloseTag.size();
                continue;
            }
            if (rem.substr(0, kHy3CloseTag.size()) == kHy3CloseTag) {
                close_thinking();
                i += kHy3CloseTag.size();
                continue;
            }
            if (could_be_tag(rem)) {
                buf.assign(rem.data(), rem.size());
                break;
            }
            text_seen = true;
            if (in_thinking) {
                think_out.push_back('<');
            } else {
                content_out.push_back('<');
                if (leading_only) {
                    tags_done = true;
                }
            }
            ++i;
        }

        if (!think_out.empty()) {
            thinking_accumulated.append(think_out);
        }
        if (!content_out.empty()) {
            content_emitted = true;
        }
    }

    void finish(bool truncated, bool has_tool_calls, std::string& think_out, std::string& content_out) {
        think_out.clear();
        content_out.clear();
        std::string partial;
        partial.swap(buf);

        if (
            !truncated
            && !has_tool_calls
            && in_thinking
            && !close_seen
            && !content_emitted
            && !thinking_accumulated.empty()
        ) {
            content_out.reserve(thinking_accumulated.size() + partial.size());
            content_out.append(thinking_accumulated);
            content_out.append(partial);
            content_emitted = true;
            return;
        }
        if (partial.empty()) {
            return;
        }
        if (in_thinking) {
            thinking_accumulated.append(partial);
            think_out.swap(partial);
        } else {
            content_emitted = true;
            content_out.swap(partial);
        }
    }
};

// Fast C++20 ToolCallStreamFilter suppressing raw tool-call envelopes in content/reasoning.
struct ToolFilterStage {
    struct Pair {
        std::string_view open;
        std::string_view close;
    };

    static constexpr std::array<Pair, 4> kPairs = {{
        {"]<]minimax[>[<tool_call>", "]<]minimax[>[</tool_call>"},
        {"<|tool_call_start|>", "<|tool_call_end|>"},
        {"<tool_call>", "</tool_call>"},
        {dsml_detail::kCallsStart, dsml_detail::kCallsEnd},
    }};

    bool active = false;
    bool suppressing = false;
    bool opaque_reasoning = false;
    std::string active_close;
    std::string buf;
    bool saw_suppressed_envelope = false;

    void reset(bool is_active, bool is_opaque_reasoning) {
        active = is_active;
        suppressing = false;
        opaque_reasoning = is_opaque_reasoning;
        active_close.clear();
        buf.clear();
        saw_suppressed_envelope = false;
    }

    void feed(std::string_view in, std::string& out) {
        out.clear();
        if (in.empty()) {
            return;
        }
        if (!active || opaque_reasoning) {
            out.assign(in.data(), in.size());
            return;
        }

        buf.append(in);
        size_t pos = 0;
        while (pos < buf.size()) {
            if (suppressing) {
                const size_t cpos = buf.find(active_close, pos);
                if (cpos == std::string::npos) {
                    // Retain trailing prefix matching active_close.
                    size_t keep = 0;
                    const size_t rem = buf.size() - pos;
                    const size_t max_k = std::min(rem, active_close.size() - 1u);
                    for (size_t k = max_k; k > 0; --k) {
                        if (std::memcmp(buf.data() + buf.size() - k, active_close.data(), k) == 0) {
                            keep = k;
                            break;
                        }
                    }
                    buf.erase(0, buf.size() - keep);
                    return;
                }
                pos = cpos + active_close.size();
                suppressing = false;
                active_close.clear();
                saw_suppressed_envelope = true;
                continue;
            }

            size_t best_pos = std::string::npos;
            std::string_view best_close;
            for (const auto& pair : kPairs) {
                const size_t p = buf.find(pair.open, pos);
                if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                    best_pos = p;
                    best_close = pair.close;
                }
            }
            if (best_pos != std::string::npos) {
                out.append(buf.data() + pos, best_pos - pos);
                pos = best_pos;
                size_t open_len = 0;
                for (const auto& pair : kPairs) {
                    if (pair.close == best_close) {
                        open_len = pair.open.size();
                        break;
                    }
                }
                pos += open_len;
                suppressing = true;
                active_close.assign(best_close);
                continue;
            }

            // Hold longest suffix that is a proper prefix of any open marker.
            size_t hold = 0;
            const size_t rem = buf.size() - pos;
            for (const auto& pair : kPairs) {
                const size_t max_k = std::min(rem, pair.open.size() - 1u);
                for (size_t k = max_k; k > hold; --k) {
                    if (std::memcmp(buf.data() + buf.size() - k, pair.open.data(), k) == 0) {
                        hold = k;
                        break;
                    }
                }
            }
            const size_t emit_n = rem - hold;
            if (emit_n > 0) {
                out.append(buf.data() + pos, emit_n);
            }
            buf.erase(0, pos + emit_n);
            return;
        }
        buf.clear();
    }

    void finish(std::string& out) {
        out.clear();
        if (!suppressing && !buf.empty()) {
            out.swap(buf);
        } else {
            buf.clear();
        }
    }
};

struct ServingSlot {
    SlotConfig cfg;
    StopAC256 stop_ac;
    StopAC256State stop_state;
    Utf8StreamFsm utf8_fsm;
    ThinkingStage thinking;
    ToolFilterStage content_tool_filter;
    ToolFilterStage thinking_tool_filter;
    SseParityFsm parity;

    std::string response_id;
    std::string model;
    int64_t created = 0;
    std::string sse_prefix;

    // Opening-space trim state (mirrors mlx_lm tokenizer_utils.py:229-260).
    bool emitted_any_byte = false;
    uint32_t pending_single_spaces = 0;

    // DsmlThinkStage state (mirrors omlx/patches/deepseek_v41/output_parser.py).
    enum class DsmlState : uint8_t { kContent = 0, kReasoning = 1, kTool = 2 };
    DsmlState dsml_state = DsmlState::kContent;
    std::string dsml_buf;
    bool dsml_stopped = false;
    bool stop_suppressed_by_dsml = false;

    // I11 exact per-token accounting & optional token-ID recording (default false).
    uint32_t pending_tokens = 0;
    uint32_t total_emitted_tokens = 0;
    uint32_t consumed_tokens = 0;
    uint32_t reasoning_tokens = 0;
    bool token_emitted_reasoning = false;
    uint32_t desc_flags = 0;
    bool stopped = false;
    int32_t matched_stop_id = -1;
    std::vector<int32_t> accepted_token_ids;

    // Protocol-specific streaming trackers.
    bool anthropic_thinking_started = false;
    bool anthropic_text_started = false;
    uint32_t anthropic_block_index = 0;
    uint64_t responses_seq = 0;
    bool responses_reasoning_opened = false;
    bool responses_reasoning_closed = false;
    bool responses_message_opened = false;
    bool responses_message_closed = false;
    uint32_t responses_reasoning_output_index = 0;
    uint32_t responses_message_output_index = 0;
    uint32_t responses_next_output_index = 0;
    std::string responses_reasoning_accum;
    std::string responses_content_accum;
    uint64_t usage_prompt_tokens = 0;
    uint64_t usage_completion_tokens = 0;
    uint64_t usage_cached_tokens = 0;
    bool has_usage_stats = false;
    std::string matched_stop_sequence;

    // Parsed DSML results / lazy Python json.loads fallback payload.
    std::vector<ParsedDsmlCall> parsed_calls;
    std::string py_dsml_fallback_payload;

    // Reusable scratch strings (zero steady-state heap allocs).
    std::string s_dsml;
    std::string s_think;
    std::string s_content;
    std::string s_filtered;
    std::string s_trimmed;
    std::string s_stop;
    FastBuf event_scratch;
    FastBuf slot_wire;

    ServingSlot() : event_scratch(4096u), slot_wire(4096u) {}

    void init(
        std::string_view resp_id,
        std::string_view mdl,
        int64_t created_ts,
        const SlotConfig& config,
        const std::vector<std::string>& stop_strings,
        bool include_stop
    ) {
        cfg = config;
        response_id.assign(resp_id);
        model.assign(mdl);
        created = created_ts;
        sse_prefix = build_sse_prefix(resp_id, mdl, created_ts, config.protocol);

        stop_ac.compile(stop_strings);
        stop_state.reset(stop_ac, include_stop);
        utf8_fsm.reset();
        thinking.reset(config.start_in_thinking, config.leading_only);
        content_tool_filter.reset(config.has_tools && !config.fallback_tool_filter, false);
        thinking_tool_filter.reset(
            config.has_tools && !config.fallback_tool_filter,
            config.use_dsml
        );
        parity.reset(config.has_tools);

        emitted_any_byte = false;
        pending_single_spaces = 0;
        dsml_state = config.start_in_thinking ? DsmlState::kReasoning : DsmlState::kContent;
        dsml_buf.clear();
        dsml_stopped = false;
        stop_suppressed_by_dsml = false;

        pending_tokens = 0;
        total_emitted_tokens = 0;
        consumed_tokens = 0;
        reasoning_tokens = 0;
        token_emitted_reasoning = false;
        desc_flags = config.fallback_tool_filter ? kDescFallbackToolFilter : 0u;
        stopped = false;
        matched_stop_id = -1;
        accepted_token_ids.clear();

        anthropic_thinking_started = false;
        anthropic_text_started = false;
        anthropic_block_index = 0;
        responses_seq = 0;
        responses_reasoning_opened = false;
        responses_reasoning_closed = false;
        responses_message_opened = false;
        responses_message_closed = false;
        responses_reasoning_output_index = 0;
        responses_message_output_index = 0;
        responses_next_output_index = 0;
        responses_reasoning_accum.clear();
        responses_content_accum.clear();
        usage_prompt_tokens = 0;
        usage_completion_tokens = 0;
        usage_cached_tokens = 0;
        has_usage_stats = false;
        matched_stop_sequence.clear();

        parsed_calls.clear();
        py_dsml_fallback_payload.clear();
        slot_wire.clear();
    }

    void append_chunk_framed(FastBuf& target, std::string_view sse_event) const {
        if (sse_event.empty()) {
            return;
        }
        if (cfg.chunked_http) {
            target.append_hex_crlf(sse_event.size());
            target.append_sv(sse_event);
            target.append_sv("\r\n");
        } else {
            target.append_sv(sse_event);
        }
    }

    void emit_event(
        FastBuf& target,
        std::string_view reasoning,
        std::string_view content,
        std::string_view finish_reason,
        bool has_finish_reason
    ) {
        if (reasoning.empty() && content.empty() && !has_finish_reason) {
            return;
        }
        if (!reasoning.empty() || !content.empty()) {
            desc_flags |= kDescHasVisibleOutput;
        }
        if (!reasoning.empty()) {
            token_emitted_reasoning = true;
        }
        uint32_t tok_cnt = 0;
        if (cfg.include_chunk_tokens) {
            tok_cnt = pending_tokens;
            pending_tokens = 0;
            total_emitted_tokens += tok_cnt;
        } else {
            pending_tokens = 0;
        }

        event_scratch.clear();
        FastBuf& ev = event_scratch;
        if (cfg.protocol == kProtoOpenAIChat) {
            ev.append_sv(sse_prefix);
            ev.push('{');
            bool need_comma = false;
            if (!reasoning.empty()) {
                ev.append_sv("\"reasoning_content\":");
                ev.append_json_string(reasoning);
                need_comma = true;
            }
            if (!content.empty()) {
                if (need_comma) {
                    ev.push(',');
                }
                ev.append_sv("\"content\":");
                ev.append_json_string(content);
            }
            ev.append_sv("},\"finish_reason\":");
            if (has_finish_reason) {
                ev.append_json_string(finish_reason);
            } else {
                ev.append_sv("null");
            }
            ev.append_sv("}]");
            if (cfg.include_chunk_tokens) {
                ev.append_sv(",\"x_omlx_tokens\":");
                ev.append_u64_dec(tok_cnt);
            }
            ev.append_sv("}\n\n");
            append_chunk_framed(target, ev.view());
        } else if (cfg.protocol == kProtoCompletions) {
            if (!content.empty() || has_finish_reason) {
                ev.append_sv(sse_prefix);
                ev.append_json_string(content);
                ev.append_sv(",\"finish_reason\":");
                if (has_finish_reason) {
                    ev.append_json_string(finish_reason);
                } else {
                    ev.append_sv("null");
                }
                ev.append_sv("}]");
                if (cfg.include_chunk_tokens) {
                    ev.append_sv(",\"x_omlx_tokens\":");
                    ev.append_u64_dec(tok_cnt);
                }
                ev.append_sv("}\n\n");
                append_chunk_framed(target, ev.view());
            }
        } else if (cfg.protocol == kProtoAnthropic) {
            if (!reasoning.empty()) {
                if (!anthropic_thinking_started) {
                    ev.append_sv("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":");
                    ev.append_u64_dec(anthropic_block_index);
                    ev.append_sv(",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n");
                    append_chunk_framed(target, ev.view());
                    ev.clear();
                    anthropic_thinking_started = true;
                }
                ev.append_sv(sse_prefix);
                ev.append_u64_dec(anthropic_block_index);
                ev.append_sv(",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":");
                ev.append_json_string(reasoning);
                ev.append_sv("}}\n\n");
                append_chunk_framed(target, ev.view());
                ev.clear();
            }
            if (!content.empty()) {
                if (anthropic_thinking_started && !anthropic_text_started) {
                    ev.append_sv("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":");
                    ev.append_u64_dec(anthropic_block_index);
                    ev.append_sv("}\n\n");
                    append_chunk_framed(target, ev.view());
                    ev.clear();
                    ++anthropic_block_index;
                }
                if (!anthropic_text_started) {
                    ev.append_sv("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":");
                    ev.append_u64_dec(anthropic_block_index);
                    ev.append_sv(",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n");
                    append_chunk_framed(target, ev.view());
                    ev.clear();
                    anthropic_text_started = true;
                }
                ev.append_sv(sse_prefix);
                ev.append_u64_dec(anthropic_block_index);
                ev.append_sv(",\"delta\":{\"type\":\"text_delta\",\"text\":");
                ev.append_json_string(content);
                ev.append_sv("}}\n\n");
                append_chunk_framed(target, ev.view());
                ev.clear();
            }
            if (has_finish_reason) {
                if (anthropic_thinking_started || anthropic_text_started) {
                    ev.append_sv("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":");
                    ev.append_u64_dec(anthropic_block_index);
                    ev.append_sv("}\n\n");
                    append_chunk_framed(target, ev.view());
                    ev.clear();
                }
                const bool has_stop_seq = !matched_stop_sequence.empty();
                const std::string_view stop_reason = (finish_reason == "length")
                    ? "max_tokens"
                    : (finish_reason == "tool_calls"
                        ? "tool_use"
                        : (has_stop_seq ? "stop_sequence" : "end_turn"));
                ev.append_sv("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":");
                ev.append_json_string(stop_reason);
                ev.append_sv(",\"stop_sequence\":");
                if (has_stop_seq) {
                    ev.append_json_string(matched_stop_sequence);
                } else {
                    ev.append_sv("null");
                }
                ev.push('}');
                if (has_usage_stats) {
                    ev.append_sv(",\"usage\":{\"input_tokens\":");
                    ev.append_u64_dec(usage_prompt_tokens);
                    ev.append_sv(",\"output_tokens\":");
                    ev.append_u64_dec(usage_completion_tokens);
                    ev.push('}');
                }
                ev.append_sv("}\n\n");
                append_chunk_framed(target, ev.view());
            }
        } else if (cfg.protocol == kProtoResponses) {
            auto close_responses_reasoning = [&](std::string_view item_status) {
                if (responses_reasoning_opened && !responses_reasoning_closed) {
                    ev.append_sv("event: response.reasoning_summary_text.done\ndata: {\"type\":\"response.reasoning_summary_text.done\",\"output_index\":");
                    ev.append_u64_dec(responses_reasoning_output_index);
                    ev.append_sv(",\"text\":");
                    ev.append_json_string(responses_reasoning_accum);
                    ev.append_sv(",\"sequence_number\":");
                    ev.append_u64_dec(++responses_seq);
                    ev.append_sv("}\n\n");
                    append_chunk_framed(target, ev.view());
                    ev.clear();
                    ev.append_sv("event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":");
                    ev.append_u64_dec(responses_reasoning_output_index);
                    ev.append_sv(",\"sequence_number\":");
                    ev.append_u64_dec(++responses_seq);
                    ev.append_sv(",\"item\":{\"type\":\"reasoning\",\"status\":");
                    ev.append_json_string(item_status);
                    ev.append_sv("}}\n\n");
                    append_chunk_framed(target, ev.view());
                    ev.clear();
                    responses_reasoning_closed = true;
                }
            };
            auto close_responses_message = [&](std::string_view item_status) {
                if (responses_message_opened && !responses_message_closed) {
                    ev.append_sv("event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"output_index\":");
                    ev.append_u64_dec(responses_message_output_index);
                    ev.append_sv(",\"text\":");
                    ev.append_json_string(responses_content_accum);
                    ev.append_sv(",\"sequence_number\":");
                    ev.append_u64_dec(++responses_seq);
                    ev.append_sv("}\n\n");
                    append_chunk_framed(target, ev.view());
                    ev.clear();
                    ev.append_sv("event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"output_index\":");
                    ev.append_u64_dec(responses_message_output_index);
                    ev.append_sv(",\"content_index\":0,\"sequence_number\":");
                    ev.append_u64_dec(++responses_seq);
                    ev.append_sv(",\"part\":{\"type\":\"output_text\",\"text\":");
                    ev.append_json_string(responses_content_accum);
                    ev.append_sv("}}\n\n");
                    append_chunk_framed(target, ev.view());
                    ev.clear();
                    ev.append_sv("event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":");
                    ev.append_u64_dec(responses_message_output_index);
                    ev.append_sv(",\"sequence_number\":");
                    ev.append_u64_dec(++responses_seq);
                    ev.append_sv(",\"item\":{\"type\":\"message\",\"role\":\"assistant\",\"status\":");
                    ev.append_json_string(item_status);
                    ev.append_sv(",\"content\":[{\"type\":\"output_text\",\"text\":");
                    ev.append_json_string(responses_content_accum);
                    ev.append_sv("}]}}\n\n");
                    append_chunk_framed(target, ev.view());
                    ev.clear();
                    responses_message_closed = true;
                }
            };
            if (!reasoning.empty()) {
                if (!responses_reasoning_opened) {
                    responses_reasoning_output_index = responses_next_output_index++;
                    ev.append_sv("event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":");
                    ev.append_u64_dec(responses_reasoning_output_index);
                    ev.append_sv(",\"sequence_number\":");
                    ev.append_u64_dec(++responses_seq);
                    ev.append_sv(",\"item\":{\"type\":\"reasoning\"}}\n\n");
                    append_chunk_framed(target, ev.view());
                    ev.clear();
                    responses_reasoning_opened = true;
                }
                responses_reasoning_accum.append(reasoning);
                ev.append_sv("event: response.reasoning_summary_text.delta\ndata: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":");
                ev.append_json_string(reasoning);
                ev.append_sv(",\"sequence_number\":");
                ev.append_u64_dec(++responses_seq);
                ev.append_sv("}\n\n");
                append_chunk_framed(target, ev.view());
                ev.clear();
            }
            if (!content.empty()) {
                close_responses_reasoning("completed");
                if (!responses_message_opened) {
                    responses_message_output_index = responses_next_output_index++;
                    ev.append_sv("event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":");
                    ev.append_u64_dec(responses_message_output_index);
                    ev.append_sv(",\"sequence_number\":");
                    ev.append_u64_dec(++responses_seq);
                    ev.append_sv(",\"item\":{\"type\":\"message\",\"role\":\"assistant\"}}\n\n");
                    append_chunk_framed(target, ev.view());
                    ev.clear();
                    responses_message_opened = true;
                }
                responses_content_accum.append(content);
                ev.append_sv("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":");
                ev.append_json_string(content);
                ev.append_sv(",\"sequence_number\":");
                ev.append_u64_dec(++responses_seq);
                ev.append_sv("}\n\n");
                append_chunk_framed(target, ev.view());
                ev.clear();
            }
            if (has_finish_reason) {
                const std::string_view resp_status = (finish_reason == "length")
                    ? "incomplete"
                    : "completed";
                close_responses_reasoning(resp_status);
                close_responses_message(resp_status);
                const std::string_view terminal_event = (resp_status == "incomplete")
                    ? "response.incomplete"
                    : "response.completed";
                ev.append_sv("event: ");
                ev.append_sv(terminal_event);
                ev.append_sv("\ndata: {\"type\":");
                ev.append_json_string(terminal_event);
                ev.append_sv(",\"response\":{\"id\":");
                ev.append_json_string(response_id);
                ev.append_sv(",\"object\":\"response\",\"model\":");
                ev.append_json_string(model);
                ev.append_sv(",\"status\":");
                ev.append_json_string(resp_status);
                ev.append_sv(",\"output\":[");
                bool need_comma = false;
                if (responses_reasoning_opened) {
                    ev.append_sv("{\"type\":\"reasoning\",\"status\":");
                    ev.append_json_string(resp_status);
                    ev.push('}');
                    need_comma = true;
                }
                if (responses_message_opened) {
                    if (need_comma) {
                        ev.push(',');
                    }
                    ev.append_sv("{\"type\":\"message\",\"role\":\"assistant\",\"status\":");
                    ev.append_json_string(resp_status);
                    ev.append_sv(",\"content\":[{\"type\":\"output_text\",\"text\":");
                    ev.append_json_string(responses_content_accum);
                    ev.append_sv("}]}");
                }
                ev.push(']');
                if (has_usage_stats) {
                    ev.append_sv(",\"usage\":{\"input_tokens\":");
                    ev.append_u64_dec(usage_prompt_tokens);
                    ev.append_sv(",\"output_tokens\":");
                    ev.append_u64_dec(usage_completion_tokens);
                    ev.append_sv(",\"total_tokens\":");
                    ev.append_u64_dec(usage_prompt_tokens + usage_completion_tokens);
                    ev.push('}');
                }
                ev.append_sv("},\"sequence_number\":");
                ev.append_u64_dec(++responses_seq);
                ev.append_sv("}\n\n");
                append_chunk_framed(target, ev.view());
            }
        }
    }

    void record_stop_hit() {
        stopped = true;
        matched_stop_id = stop_state.best_id;
        if (
            matched_stop_id >= 0
            && static_cast<size_t>(matched_stop_id) < stop_ac.patterns.size()
        ) {
            matched_stop_sequence = stop_ac.patterns[static_cast<size_t>(matched_stop_id)];
        }
        desc_flags |= (kDescStopped | kDescFinishStop);
    }

    // Pipeline stage after ThinkingStage: ToolFilter + StopAC256 (kSkipLeadingThink) + SseParity.
    void route_thinking_output(
        FastBuf& target,
        std::string_view think_delta,
        std::string_view content_delta
    ) {
        if (!think_delta.empty()) {
            thinking_tool_filter.feed(think_delta, s_filtered);
            if (!s_filtered.empty()) {
                emit_event(target, s_filtered, "", "", false);
            }
        }
        if (thinking.close_seen) {
            parity.on_thinking_closed();
        }
        if (content_delta.empty()) {
            return;
        }
        parity.trim_post_think(content_delta, s_trimmed);
        if (s_trimmed.empty()) {
            return;
        }
        content_tool_filter.feed(s_trimmed, s_filtered);
        if (s_filtered.empty()) {
            return;
        }
        std::string_view ready = s_filtered;
        if (cfg.stop_mode == kSkipLeadingThink && !stop_ac.empty) {
            s_stop.clear();
            const bool hit = stop_state.feed(
                stop_ac,
                reinterpret_cast<const uint8_t*>(ready.data()),
                ready.size(),
                [&](const uint8_t* p, size_t n) {
                    s_stop.append(reinterpret_cast<const char*>(p), n);
                }
            );
            ready = s_stop;
            if (hit) {
                record_stop_hit();
            }
        }
        if (!ready.empty()) {
            parity.filter_content(ready, s_content);
            if (!s_content.empty()) {
                emit_event(target, "", s_content, "", false);
            }
        }
    }

    void feed_validated_downstream(FastBuf& target, std::string_view text) {
        if (text.empty() || stopped) {
            return;
        }
        if (cfg.stop_mode == kRawBeforeThink && !stop_ac.empty && !stop_suppressed_by_dsml) {
            s_stop.clear();
            const bool hit = stop_state.feed(
                stop_ac,
                reinterpret_cast<const uint8_t*>(text.data()),
                text.size(),
                [&](const uint8_t* p, size_t n) {
                    s_stop.append(reinterpret_cast<const char*>(p), n);
                }
            );
            if (!s_stop.empty()) {
                thinking.feed(s_stop, s_think, s_content);
                route_thinking_output(target, s_think, s_content);
            }
            if (hit) {
                record_stop_hit();
                // Match test_server_sse_parity.py:1090-1134 partial-tag flush on raw stop.
                thinking.finish(true, true, s_think, s_content);
                route_thinking_output(target, s_think, s_content);
                if (!thinking.in_thinking) {
                    parity.finish(true, s_filtered);
                }
            }
            return;
        }
        thinking.feed(text, s_think, s_content);
        route_thinking_output(target, s_think, s_content);
    }

    void consume_dsml(FastBuf& target, bool final, bool ended_by_eos) {
        if (!cfg.use_dsml || stopped) {
            if (!dsml_buf.empty() && !stopped) {
                std::string chunk;
                chunk.swap(dsml_buf);
                feed_validated_downstream(target, chunk);
            }
            return;
        }

        static constexpr std::string_view kThinkOpen = "<think>";
        static constexpr std::string_view kThinkClose = "</think>";
        static constexpr std::string_view kMinimaxOpen = "<mm:think>";
        static constexpr std::string_view kMinimaxClose = "</mm:think>";
        static constexpr std::string_view kHy3Open = "<think:opensource>";
        static constexpr std::string_view kHy3Close = "</think:opensource>";

        while (!dsml_buf.empty() && !stopped) {
            if (dsml_state == DsmlState::kTool) {
                const size_t end = dsml_buf.find(dsml_detail::kCallsEnd);
                if (end == std::string::npos) {
                    if (final) {
                        if (ended_by_eos && dsml_buf.size() >= dsml_detail::kCallsStart.size()) {
                            const std::string_view inner(
                                dsml_buf.data() + dsml_detail::kCallsStart.size(),
                                dsml_buf.size() - dsml_detail::kCallsStart.size()
                            );
                            DsmlParseResult pr = parse_dsml_calls(inner);
                            if (pr.needs_py_fallback) {
                                py_dsml_fallback_payload.assign(inner.data(), inner.size());
                                desc_flags |= (kDescStopped | kDescFinishToolCalls | kDescNeedsPyDsmlFallback);
                                dsml_stopped = true;
                                stopped = true;
                                dsml_buf.clear();
                                stop_suppressed_by_dsml = false;
                                break;
                            }
                            if (pr.ok) {
                                parsed_calls = std::move(pr.calls);
                                desc_flags |= (kDescStopped | kDescFinishToolCalls);
                                dsml_stopped = true;
                                stopped = true;
                                dsml_buf.clear();
                                stop_suppressed_by_dsml = false;
                                break;
                            }
                        }
                        // Unfinished envelope kept as text through Thinking -> ToolFilter.
                        std::string tail;
                        tail.swap(dsml_buf);
                        stop_suppressed_by_dsml = false;
                        feed_validated_downstream(target, tail);
                        desc_flags |= kDescInvalidToolCall;
                    }
                    break;
                }

                const size_t cutoff = end + dsml_detail::kCallsEnd.size();
                const std::string block = dsml_buf.substr(0, cutoff);
                const std::string_view inner(
                    block.data() + dsml_detail::kCallsStart.size(),
                    end - dsml_detail::kCallsStart.size()
                );
                DsmlParseResult pr = parse_dsml_calls(inner);
                if (pr.needs_py_fallback) {
                    py_dsml_fallback_payload.assign(inner.data(), inner.size());
                    desc_flags |= (kDescStopped | kDescFinishToolCalls | kDescNeedsPyDsmlFallback);
                    dsml_stopped = true;
                    stopped = true;
                    dsml_buf.clear();
                    stop_suppressed_by_dsml = false;
                    break;
                }
                if (pr.ok) {
                    parsed_calls = std::move(pr.calls);
                    desc_flags |= (kDescStopped | kDescFinishToolCalls);
                    dsml_stopped = true;
                    stopped = true;
                    dsml_buf.clear();
                    stop_suppressed_by_dsml = false;
                    break;
                }
                // Invalid DSML envelope: re-inject into ThinkingStage -> ToolFilterStage!
                dsml_buf.erase(0, cutoff);
                dsml_state = DsmlState::kContent;
                stop_suppressed_by_dsml = false;
                desc_flags |= kDescInvalidToolCall;
                feed_validated_downstream(target, block);
                continue;
            }

            size_t best_pos = std::string::npos;
            std::string_view best_marker;
            auto consider_marker = [&](std::string_view marker) {
                const size_t p = dsml_buf.find(marker);
                if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                    best_pos = p;
                    best_marker = marker;
                }
            };
            if (dsml_state == DsmlState::kReasoning) {
                consider_marker(kThinkClose);
                consider_marker(kMinimaxClose);
                consider_marker(kHy3Close);
            } else {
                consider_marker(kThinkOpen);
                consider_marker(kMinimaxOpen);
                consider_marker(kHy3Open);
                if (cfg.has_tools) {
                    consider_marker(dsml_detail::kCallsStart);
                }
            }

            if (best_pos != std::string::npos) {
                if (best_pos > 0) {
                    const std::string prefix = dsml_buf.substr(0, best_pos);
                    feed_validated_downstream(target, prefix);
                    if (stopped) {
                        dsml_buf.clear();
                        break;
                    }
                }
                if (best_marker == dsml_detail::kCallsStart) {
                    dsml_buf.erase(0, best_pos);
                    dsml_state = DsmlState::kTool;
                    stop_suppressed_by_dsml = !cfg.stop_in_tool_args;
                } else {
                    const std::string marker_str(best_marker);
                    dsml_buf.erase(0, best_pos + best_marker.size());
                    const bool is_close = (
                        best_marker == kThinkClose
                        || best_marker == kMinimaxClose
                        || best_marker == kHy3Close
                    );
                    dsml_state = is_close ? DsmlState::kContent : DsmlState::kReasoning;
                    feed_validated_downstream(target, marker_str);
                }
                continue;
            }

            size_t hold = 0;
            if (!final) {
                const auto check_hold = [&](std::string_view marker) {
                    const size_t max_k = std::min(dsml_buf.size(), marker.size() - 1u);
                    for (size_t k = max_k; k > hold; --k) {
                        if (std::memcmp(dsml_buf.data() + dsml_buf.size() - k, marker.data(), k) == 0) {
                            hold = k;
                            break;
                        }
                    }
                };
                if (dsml_state == DsmlState::kReasoning) {
                    check_hold(kThinkClose);
                    check_hold(kMinimaxClose);
                    check_hold(kHy3Close);
                } else {
                    check_hold(kThinkOpen);
                    check_hold(kMinimaxOpen);
                    check_hold(kHy3Open);
                    if (cfg.has_tools) {
                        check_hold(dsml_detail::kCallsStart);
                    }
                }
            }
            const size_t emit_n = dsml_buf.size() - hold;
            if (emit_n > 0) {
                const std::string ready = dsml_buf.substr(0, emit_n);
                dsml_buf.erase(0, emit_n);
                feed_validated_downstream(target, ready);
            }
            break;
        }
    }

    void feed_post_utf8(FastBuf& target, const uint8_t* ptr, size_t len) {
        if (len == 0 || stopped) {
            return;
        }
        if (cfg.use_dsml) {
            dsml_buf.append(reinterpret_cast<const char*>(ptr), len);
            consume_dsml(target, false, false);
        } else {
            feed_validated_downstream(
                target,
                std::string_view(reinterpret_cast<const char*>(ptr), len)
            );
        }
    }

    void feed_raw_bytes_with_trim(FastBuf& target, const uint8_t* ptr, size_t len, uint16_t flags) {
        if (stopped || len == 0) {
            return;
        }
        if (!cfg.trim_opening_space || emitted_any_byte) {
            if (len > 0) {
                emitted_any_byte = true;
            }
            utf8_fsm.feed(ptr, len, flags, [&](const uint8_t* u8, size_t u8_len) {
                feed_post_utf8(target, u8, u8_len);
            });
            return;
        }

        // Exact mlx_lm/tokenizer_utils.py:229-260 opening-space trim semantics.
        if ((flags & kTokSingleSpace) != 0) {
            ++pending_single_spaces;
            return;
        }
        if (pending_single_spaces > 0) {
            // At least one held single space precedes this token: drop exactly 1 leading 0x20.
            const uint32_t emit_spaces = pending_single_spaces - 1u;
            pending_single_spaces = 0;
            emitted_any_byte = true;
            if (emit_spaces > 0) {
                std::string spaces(emit_spaces, ' ');
                utf8_fsm.feed(
                    reinterpret_cast<const uint8_t*>(spaces.data()),
                    spaces.size(),
                    kTokUtf8Complete | kTokPureAscii,
                    [&](const uint8_t* u8, size_t u8_len) {
                        feed_post_utf8(target, u8, u8_len);
                    }
                );
            }
            utf8_fsm.feed(ptr, len, flags, [&](const uint8_t* u8, size_t u8_len) {
                feed_post_utf8(target, u8, u8_len);
            });
            return;
        }
        if ((flags & kTokLeadingSpace) != 0) {
            ++ptr;
            --len;
            if (len == 0) {
                return;
            }
            emitted_any_byte = true;
            utf8_fsm.feed(ptr, len, 0u, [&](const uint8_t* u8, size_t u8_len) {
                feed_post_utf8(target, u8, u8_len);
            });
            return;
        }
        emitted_any_byte = true;
        utf8_fsm.feed(ptr, len, flags, [&](const uint8_t* u8, size_t u8_len) {
            feed_post_utf8(target, u8, u8_len);
        });
    }

    bool stop_ac_stays_root(const uint8_t* ptr, size_t len) const noexcept {
        if (stop_ac.empty) {
            return true;
        }
        if (stop_state.state != 0 || stop_state.best_has || stop_state.count != 0) {
            return false;
        }
        const uint8_t* eq = stop_ac.eq_class.data();
        if (stop_ac.use_u32_go) {
            const uint32_t* g32 = stop_ac.go32.data();
            for (size_t i = 0; i < len; ++i) {
                if (g32[eq[ptr[i]]] != 0) {
                    return false;
                }
            }
        } else {
            const uint16_t* g16 = stop_ac.go16.data();
            for (size_t i = 0; i < len; ++i) {
                if (g16[eq[ptr[i]]] != 0) {
                    return false;
                }
            }
        }
        return true;
    }

    void emit_clean_openai_chat(FastBuf& target, const uint8_t* ptr, size_t len) {
        static constexpr std::string_view kOpen = "{\"content\":\"";
        static constexpr std::string_view kClosePlain = "\"},\"finish_reason\":null}]}\n\n";
        static constexpr std::string_view kCloseTok = "\"},\"finish_reason\":null}],\"x_omlx_tokens\":";
        desc_flags |= kDescHasVisibleOutput;
        uint32_t tok_cnt = 0;
        if (cfg.include_chunk_tokens) {
            tok_cnt = pending_tokens;
            pending_tokens = 0;
            total_emitted_tokens += tok_cnt;
        } else {
            pending_tokens = 0;
        }
        if (!cfg.include_chunk_tokens) {
            const size_t ev_len = sse_prefix.size() + kOpen.size() + len + kClosePlain.size();
            target.reserve_more(ev_len + 20u);
            if (cfg.chunked_http) {
                target.append_hex_crlf(ev_len);
            }
            uint8_t* dst = target.data + target.sz;
            std::memcpy(dst, sse_prefix.data(), sse_prefix.size());
            dst += sse_prefix.size();
            std::memcpy(dst, kOpen.data(), kOpen.size());
            dst += kOpen.size();
            std::memcpy(dst, ptr, len);
            dst += len;
            std::memcpy(dst, kClosePlain.data(), kClosePlain.size());
            dst += kClosePlain.size();
            if (cfg.chunked_http) {
                *dst++ = '\r';
                *dst++ = '\n';
            }
            target.sz = static_cast<size_t>(dst - target.data);
            return;
        }
        event_scratch.clear();
        FastBuf& ev = event_scratch;
        ev.reserve_more(sse_prefix.size() + kOpen.size() + len + kCloseTok.size() + 24u);
        ev.append_sv(sse_prefix);
        ev.append_sv(kOpen);
        ev.append(ptr, len);
        ev.append_sv(kCloseTok);
        ev.append_u64_dec(tok_cnt);
        ev.append_sv("}\n\n");
        append_chunk_framed(target, ev.view());
    }

    void process_token(FastBuf& target, const FlatVocabTable& vocab, int32_t token_id) {
        if (stopped) {
            return;
        }
        if (token_id < 0) {
            throw std::invalid_argument("negative token_id sentinel rejected by ServingSlot");
        }
        const TokenSpan sp = vocab.token_span(static_cast<uint32_t>(token_id));
        // Obligation I11: increment pending_tokens per actually consumed token BEFORE stop break!
        ++pending_tokens;
        ++consumed_tokens;
        if (cfg.record_token_ids) {
            accepted_token_ids.push_back(token_id);
        }
        // Skip emitting raw literal bytes for special tokens (matches clean_special_tokens).
        if ((sp.flags & kTokIsSpecial) != 0) {
            return;
        }
        // Fast path for clean OpenAI chat tokens with zero active parser/UTF-8/stop state.
        static constexpr uint16_t kFastMask = kTokUtf8Complete | kTokJsonClean | kTokHasTrigger;
        static constexpr uint16_t kFastExpect = kTokUtf8Complete | kTokJsonClean;
        if (
            __builtin_expect(
                sp.len > 0
                && (sp.flags & kFastMask) == kFastExpect
                && cfg.protocol == kProtoOpenAIChat
                && !cfg.has_tools
                && !cfg.fallback_tool_filter
                && emitted_any_byte
                && pending_single_spaces == 0
                && !utf8_fsm.has_pending()
                && dsml_buf.empty()
                && dsml_state == DsmlState::kContent
                && thinking.buf.empty()
                && !thinking.in_thinking
                && (thinking.tags_done || !thinking.leading_only)
                && !parity.awaiting_post_think_content
                && stop_ac_stays_root(sp.data, sp.len),
                1
            )
        ) {
            if (!thinking.text_seen) {
                for (size_t i = 0; i < sp.len; ++i) {
                    if (!ThinkingStage::is_ascii_ws(static_cast<char>(sp.data[i]))) {
                        thinking.text_seen = true;
                        break;
                    }
                }
            }
            thinking.content_emitted = true;
            parity.content_started = true;
            if (!stop_ac.empty) {
                stop_state.pos += static_cast<uint64_t>(sp.len);
                stop_state.buf_base = stop_state.pos;
            }
            emit_clean_openai_chat(target, sp.data, sp.len);
            return;
        }
        const bool was_in_thinking = thinking.in_thinking;
        token_emitted_reasoning = false;
        feed_raw_bytes_with_trim(target, sp.data, sp.len, sp.flags);
        if (token_emitted_reasoning || (was_in_thinking && thinking.in_thinking)) {
            ++reasoning_tokens;
        }
    }

    void finish(
        FastBuf& target,
        std::string_view req_finish_reason,
        uint64_t prompt_tokens,
        uint64_t completion_tokens,
        bool include_usage,
        uint64_t cached_tokens
    ) {
        const bool ended_by_eos = (req_finish_reason == "stop");
        const bool is_truncated = (req_finish_reason == "length");
        if (is_truncated) {
            desc_flags |= kDescTruncated;
        }

        if (!stopped && pending_single_spaces > 0) {
            const uint32_t emit_spaces = emitted_any_byte
                ? pending_single_spaces
                : (pending_single_spaces - 1u);
            pending_single_spaces = 0;
            if (emit_spaces > 0) {
                std::string spaces(emit_spaces, ' ');
                emitted_any_byte = true;
                utf8_fsm.feed(
                    reinterpret_cast<const uint8_t*>(spaces.data()),
                    spaces.size(),
                    kTokUtf8Complete | kTokPureAscii,
                    [&](const uint8_t* u8, size_t u8_len) {
                        feed_post_utf8(target, u8, u8_len);
                    }
                );
            }
        }

        if (!stopped) {
            utf8_fsm.flush([&](const uint8_t* u8, size_t u8_len) {
                feed_post_utf8(target, u8, u8_len);
            });
        }
        if (!stopped && cfg.use_dsml) {
            consume_dsml(target, true, ended_by_eos);
        }

        if (!stopped && cfg.stop_mode == kRawBeforeThink && !stop_ac.empty) {
            s_stop.clear();
            const bool hit = stop_state.flush([&](const uint8_t* p, size_t n) {
                s_stop.append(reinterpret_cast<const char*>(p), n);
            });
            if (!s_stop.empty()) {
                thinking.feed(s_stop, s_think, s_content);
                route_thinking_output(target, s_think, s_content);
            }
            if (hit) {
                record_stop_hit();
                thinking.finish(true, true, s_think, s_content);
                route_thinking_output(target, s_think, s_content);
                if (!thinking.in_thinking) {
                    parity.finish(true, s_filtered);
                }
            }
        }

        const bool has_tc = !parsed_calls.empty() || ((desc_flags & kDescNeedsPyDsmlFallback) != 0);
        if (!stopped) {
            thinking.finish(is_truncated, has_tc, s_think, s_content);
            route_thinking_output(target, s_think, s_content);

            thinking_tool_filter.finish(s_filtered);
            if (!s_filtered.empty()) {
                emit_event(target, s_filtered, "", "", false);
            }
            content_tool_filter.finish(s_filtered);
            if (!s_filtered.empty()) {
                if (cfg.stop_mode == kSkipLeadingThink && !stop_ac.empty) {
                    s_stop.clear();
                    const bool hit = stop_state.feed(
                        stop_ac,
                        reinterpret_cast<const uint8_t*>(s_filtered.data()),
                        s_filtered.size(),
                        [&](const uint8_t* p, size_t n) {
                            s_stop.append(reinterpret_cast<const char*>(p), n);
                        }
                    );
                    if (!s_stop.empty()) {
                        parity.filter_content(s_stop, s_content);
                        if (!s_content.empty()) {
                            emit_event(target, "", s_content, "", false);
                        }
                    }
                    if (hit) {
                        record_stop_hit();
                    }
                } else {
                    parity.filter_content(s_filtered, s_content);
                    if (!s_content.empty()) {
                        emit_event(target, "", s_content, "", false);
                    }
                }
            }
            if (!stopped && cfg.stop_mode == kSkipLeadingThink && !stop_ac.empty) {
                s_stop.clear();
                const bool hit = stop_state.flush([&](const uint8_t* p, size_t n) {
                    s_stop.append(reinterpret_cast<const char*>(p), n);
                });
                if (!s_stop.empty()) {
                    parity.filter_content(s_stop, s_content);
                    if (!s_content.empty()) {
                        emit_event(target, "", s_content, "", false);
                    }
                }
                if (hit) {
                    record_stop_hit();
                }
            }
            parity.finish(has_tc, s_content);
            if (!s_content.empty()) {
                emit_event(target, "", s_content, "", false);
            }
        }

        // Resolve final finish_reason parity.
        std::string_view final_fr = req_finish_reason.empty() ? "stop" : req_finish_reason;
        if ((desc_flags & kDescFinishStop) != 0) {
            final_fr = "stop";
        } else if (has_tc && !is_truncated) {
            final_fr = "tool_calls";
        }
        if (final_fr == "length") {
            desc_flags |= kDescFinishLength;
        } else if (final_fr == "tool_calls") {
            desc_flags |= kDescFinishToolCalls;
        } else {
            desc_flags |= kDescFinishStop;
        }

        usage_prompt_tokens = prompt_tokens;
        usage_completion_tokens = completion_tokens;
        usage_cached_tokens = cached_tokens;
        has_usage_stats = include_usage;
        emit_event(target, "", "", final_fr, true);

        if (include_usage && (cfg.protocol == kProtoOpenAIChat || cfg.protocol == kProtoCompletions)) {
            event_scratch.clear();
            FastBuf& ub = event_scratch;
            ub.append_sv("data: {\"id\":");
            ub.append_json_string(response_id);
            ub.append_sv(
                cfg.protocol == kProtoOpenAIChat
                    ? ",\"object\":\"chat.completion.chunk\",\"created\":"
                    : ",\"object\":\"text_completion\",\"created\":"
            );
            ub.append_u64_dec(static_cast<uint64_t>(created >= 0 ? created : 0));
            ub.append_sv(",\"model\":");
            ub.append_json_string(model);
            ub.append_sv(",\"choices\":[],\"usage\":{\"prompt_tokens\":");
            ub.append_u64_dec(prompt_tokens);
            ub.append_sv(",\"completion_tokens\":");
            ub.append_u64_dec(completion_tokens);
            ub.append_sv(",\"total_tokens\":");
            ub.append_u64_dec(prompt_tokens + completion_tokens);
            ub.append_sv(",\"prompt_tokens_details\":{\"cached_tokens\":");
            ub.append_u64_dec(cached_tokens);
            ub.append_sv("}}}\n\n");
            append_chunk_framed(target, ub.view());
        }

        if (cfg.protocol == kProtoOpenAIChat || cfg.protocol == kProtoCompletions) {
            append_chunk_framed(target, "data: [DONE]\n\n");
        } else if (cfg.protocol == kProtoAnthropic) {
            append_chunk_framed(target, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        }
    }
};

class ServingFsmEngine {
public:
    std::shared_ptr<const FlatVocabTable> vocab;
    std::vector<ServingSlot> slots;
    FastBuf wire_buf;
    std::atomic_flag busy_ = ATOMIC_FLAG_INIT;

    struct BusyGuard {
        std::atomic_flag& flag;
        explicit BusyGuard(std::atomic_flag& f) : flag(f) {
            if (flag.test_and_set(std::memory_order_acquire)) {
                throw std::runtime_error("ServingFsmEngine is not reentrant");
            }
        }
        ~BusyGuard() noexcept {
            flag.clear(std::memory_order_release);
        }
    };

    ServingFsmEngine(std::shared_ptr<const FlatVocabTable> v, size_t max_slots)
        : vocab(std::move(v)), slots(max_slots), wire_buf(1024u * 1024u) {
        if (!vocab) {
            throw std::invalid_argument("ServingFsmEngine requires non-null FlatVocabTable");
        }
        if (max_slots == 0) {
            throw std::invalid_argument("ServingFsmEngine max_slots must be > 0");
        }
    }

    void check_slot(size_t slot_id) const {
        if (slot_id >= slots.size()) {
            throw std::out_of_range("slot_id out of ServingFsmEngine bounds");
        }
    }

    void init_slot(
        size_t slot_id,
        std::string_view resp_id,
        std::string_view model,
        int64_t created,
        const SlotConfig& cfg,
        const std::vector<std::string>& stop_strings,
        bool include_stop
    ) {
        BusyGuard guard(busy_);
        check_slot(slot_id);
        slots[slot_id].init(resp_id, model, created, cfg, stop_strings, include_stop);
    }

    std::string process_token(size_t slot_id, int32_t token_id) {
        BusyGuard guard(busy_);
        check_slot(slot_id);
        auto& slot = slots[slot_id];
        slot.slot_wire.clear();
        slot.process_token(slot.slot_wire, *vocab, token_id);
        return std::string(slot.slot_wire.view());
    }

    void process_batch(
        const int32_t* slot_ids,
        const uint32_t* tok_offsets,
        const int32_t* tok_ids,
        size_t n_slots,
        size_t n_toks,
        std::vector<SlotDesc>& out_descs
    ) {
        BusyGuard guard(busy_);
        wire_buf.clear();
        out_descs.resize(n_slots);
        if (n_slots == 0) {
            return;
        }
        if (tok_offsets[0] > n_toks) {
            throw std::out_of_range("tok_offsets[0] exceeds tok_ids length");
        }
        const size_t vcount = vocab->token_count();
        for (size_t b = 0; b < n_slots; ++b) {
            const int32_t sid = slot_ids[b];
            if (sid < 0 || static_cast<size_t>(sid) >= slots.size()) {
                throw std::out_of_range("slot_id out of range in process_batch");
            }
            const uint32_t start = tok_offsets[b];
            const uint32_t end = tok_offsets[b + 1u];
            if (end < start || end > n_toks) {
                throw std::out_of_range("tok_offsets invalid or out of range in process_batch");
            }
            if (wire_buf.sz > std::numeric_limits<uint32_t>::max()) {
                throw std::overflow_error("wire_buf offset exceeds uint32_t");
            }
            const uint32_t w_off = static_cast<uint32_t>(wire_buf.sz);
            ServingSlot& slot = slots[static_cast<size_t>(sid)];
            for (uint32_t k = start; k < end; ++k) {
                const int32_t tid = tok_ids[k];
                if (tid < 0 || static_cast<size_t>(tid) >= vcount) {
                    throw std::out_of_range("token_id out of range in process_batch");
                }
                if (slot.stopped) {
                    break;
                }
                slot.process_token(wire_buf, *vocab, tid);
            }
            const size_t w_len = wire_buf.sz - w_off;
            if (w_len > std::numeric_limits<uint32_t>::max()) {
                throw std::overflow_error("slot wire output exceeds uint32_t");
            }
            out_descs[b] = SlotDesc{
                w_off,
                static_cast<uint32_t>(w_len),
                slot.desc_flags,
                slot.total_emitted_tokens,
            };
        }
    }

    std::string finish_slot(
        size_t slot_id,
        std::string_view finish_reason,
        uint64_t prompt_tokens,
        uint64_t completion_tokens,
        bool include_usage,
        uint64_t cached_tokens
    ) {
        BusyGuard guard(busy_);
        check_slot(slot_id);
        auto& slot = slots[slot_id];
        slot.slot_wire.clear();
        slot.finish(
            slot.slot_wire,
            finish_reason,
            prompt_tokens,
            completion_tokens,
            include_usage,
            cached_tokens
        );
        return std::string(slot.slot_wire.view());
    }

    void discard_held_newlines(size_t slot_id) {
        BusyGuard guard(busy_);
        check_slot(slot_id);
        slots[slot_id].parity.discard_held_newlines();
    }

    std::string take_py_dsml_fallback(size_t slot_id) {
        BusyGuard guard(busy_);
        check_slot(slot_id);
        std::string out;
        out.swap(slots[slot_id].py_dsml_fallback_payload);
        return out;
    }

    std::vector<ParsedDsmlCall> take_parsed_calls(size_t slot_id) {
        BusyGuard guard(busy_);
        check_slot(slot_id);
        std::vector<ParsedDsmlCall> out;
        out.swap(slots[slot_id].parsed_calls);
        return out;
    }
};

}  // namespace omlx::serving_fsm
