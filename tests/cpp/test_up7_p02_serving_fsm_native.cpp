// SPDX-License-Identifier: Apache-2.0
// Standalone C++20 unit test for UP7-P2 omlx/native/serving_fsm headers.
// Compile & run with:
//   clang++ -std=c++20 -O3 -Wall -Wextra -Werror -fsanitize=address,undefined -Iomlx/native/serving_fsm tests/cpp/test_up7_p02_serving_fsm_native.cpp -o /tmp/test_up7_p02_native && /tmp/test_up7_p02_native
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=thread -Iomlx/native/serving_fsm tests/cpp/test_up7_p02_serving_fsm_native.cpp -o /tmp/test_up7_p02_native_tsan && /tmp/test_up7_p02_native_tsan

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "dsml_parser.hpp"
#include "fast_buf.hpp"
#include "logprobs_fmt.hpp"
#include "serving_fsm.hpp"
#include "stop_ac.hpp"
#include "utf8_fsm.hpp"
#include "vocab_table.hpp"

int main() {
    try {
        using namespace omlx::serving_fsm;

        // 1. utf8_fsm.hpp: TokenFlags, Utf8StreamFsm (is_valid_complete_utf8, decode_replace, feed, flush, reset)
        assert((kTokPureAscii | kTokJsonClean | kTokSingleSpace | kTokLeadingSpace |
                kTokHasTrigger | kTokUtf8Complete | kTokIsSpecial | kTokIsAdded | kTokLenOverflow) != 0);
        assert(Utf8StreamFsm::kUtf8Accept == 0 && Utf8StreamFsm::kUtf8Reject == 12);
        assert(Utf8StreamFsm::kFffd[0] == 0xEF && Utf8StreamFsm::kFffd[1] == 0xBF && Utf8StreamFsm::kFffd[2] == 0xBD);
        assert(Utf8StreamFsm::kUtf8d[0] == 0);
        assert(Utf8StreamFsm::is_valid_complete_utf8(reinterpret_cast<const uint8_t*>("ok"), 2));
        assert(!Utf8StreamFsm::is_valid_complete_utf8(reinterpret_cast<const uint8_t*>("\x80"), 1));
        assert(Utf8StreamFsm::decode_replace(reinterpret_cast<const uint8_t*>("\xF0\x9F"), 2) == "\xEF\xBF\xBD");

        // 2. fast_buf.hpp: ByteDecEntry, byte_dec_lut, FastBuf methods
        const std::array<ByteDecEntry, 256>& dec_lut = byte_dec_lut();
        assert(dec_lut[0].len == 1 && dec_lut[0].chars[0] == '0');
        assert(dec_lut[42].len == 2 && dec_lut[42].chars[0] == '4' && dec_lut[42].chars[1] == '2');
        assert(dec_lut[255].len == 3 && dec_lut[255].chars[0] == '2' && dec_lut[255].chars[2] == '5');
        FastBuf fb(64);
        fb.reserve_more(32);
        fb.append("ab", 2);
        fb.append_sv("cd");
        fb.push('!');
        fb.append_u64_dec(123);
        fb.append_hex_crlf(16);
        fb.append_json_string("q\"\\n");
        const uint8_t bs_in[2] = {1, 200};
        fb.append_bytes_array(bs_in, 2);
        fb.append_float_to_chars(-1.5f, true);
        fb.append_double_to_chars(-0.25, true);
        assert(fb.view().find("abcd!123") == 0);

        // 3. vocab_table.hpp: TokenMeta, TokenSpan, FlatVocabTable
        static_assert(sizeof(TokenMeta) == 8);
        assert((FlatVocabTable::classify_flags(reinterpret_cast<const uint8_t*>("a"), 1, false, false) & kTokPureAscii) != 0);
        auto vocab = std::make_shared<FlatVocabTable>();
        std::vector<std::string> toks = {"\x00", " ", " hi", "world", "\"\n", "\xF0\x9F", "<mm:think>", "</mm:think>", "<|eos|>", "a"};
        std::vector<uint8_t> is_sp(toks.size(), 0);
        std::vector<uint8_t> is_ad(toks.size(), 0);
        // Match real DeepSeek-V4.1 tokenizer.json: think tags are added (non-special), EOS is special.
        is_ad[6] = is_ad[7] = 1;
        is_sp[8] = is_ad[8] = 1;
        vocab->build_from_raw(toks, is_sp, is_ad, true, 0);
        assert(vocab->token_count() == toks.size());
        assert(vocab->meta_bytes() == toks.size() * sizeof(TokenMeta));
        assert(vocab->arena_bytes() > 0);
        assert(vocab->single_space_id == 1);
        const TokenSpan sp3 = vocab->token_span(3);
        assert(sp3.len == 5 && vocab->token_view(3) == "world");

        // 4. stop_ac.hpp: StopACConfig, StopAC256, NodeMeta, StopAC256State
        StopAC256 ac;
        ac.compile({"END", "STOP"});
        const StopACConfig ac_cfg = ac.config(false);
        assert(ac_cfg.num_nodes > 0 && ac.table_bytes() > 0);
        assert(ac.next_state(0, 'E') != 0);
        StopAC256State st;
        st.reset(ac, false);
        std::string ac_out;
        const bool ac_hit = st.feed(ac, reinterpret_cast<const uint8_t*>("helloENDx"), 9,
                                    [&](const uint8_t* p, size_t n) {
                                        ac_out.append(reinterpret_cast<const char*>(p), n);
                                    });
        assert(ac_hit && ac_out == "hello");
        st.reset(ac, false);
        ac_out.clear();
        assert(!st.feed_impl<false>(ac, reinterpret_cast<const uint8_t*>("ok"), 2,
                                    [&](const uint8_t* p, size_t n) {
                                        ac_out.append(reinterpret_cast<const char*>(p), n);
                                    }));
        const bool ac_flushed = st.flush([&](const uint8_t* p, size_t n) {
            ac_out.append(reinterpret_cast<const char*>(p), n);
        });
        assert(!ac_flushed);
        assert(ac_out == "ok");

        // 5. logprobs_fmt.hpp: ByteDecCommaEntry, byte_dec_comma_lut, write_json_escaped_raw,
        //    write_token_logprob_json_fast, append_token_logprob_json, format_top_logprobs_json
        const std::array<ByteDecCommaEntry, 256>& comma_lut = byte_dec_comma_lut();
        assert(comma_lut[0].len == 2 && comma_lut[0].chars[0] == ',' && comma_lut[0].chars[1] == '0');
        assert(comma_lut[255].len == 4 && comma_lut[255].chars[0] == ',' && comma_lut[255].chars[3] == '5');

        uint8_t esc_buf[64] = {};
        const std::string_view raw_esc = "a\"\\\n\t";
        uint8_t* esc_end = write_json_escaped_raw(
            esc_buf,
            reinterpret_cast<const uint8_t*>(raw_esc.data()),
            raw_esc.size()
        );
        const std::string_view esc_out(
            reinterpret_cast<const char*>(esc_buf),
            static_cast<size_t>(esc_end - esc_buf)
        );
        assert(esc_out == "a\\\"\\\\\\n\\t");

        FastBuf lp_buf(1024);
        std::string utf8_tmp;
        (void)write_token_logprob_json_fast(lp_buf, *vocab, 3, -0.5, true, true, utf8_tmp);
        assert(lp_buf.view().find("\"token\":\"world\"") != std::string_view::npos);
        lp_buf.clear();
        append_token_logprob_json(
            lp_buf,
            *vocab,
            4,
            -std::numeric_limits<double>::infinity(),
            false,
            false,
            utf8_tmp
        );
        assert(lp_buf.view().find("-Infinity") != std::string_view::npos);
        lp_buf.clear();
        append_token_logprob_json(lp_buf, *vocab, 5, -1.25, true, true, utf8_tmp);
        assert(lp_buf.view().find("\xEF\xBF\xBD") != std::string_view::npos);

        const int32_t chosen_ids[1] = {3};
        const double chosen_lps[1] = {-0.25};
        const int32_t top_ids[2] = {3, 4};
        const double top_lps[2] = {-0.25, -1.5};
        lp_buf.clear();
        format_top_logprobs_json(
            lp_buf,
            *vocab,
            chosen_ids,
            chosen_lps,
            1,
            top_ids,
            top_lps,
            2,
            true,
            true
        );
        assert(lp_buf.view().find("\"top_logprobs\":[") != std::string_view::npos);

        // 6. dsml_parser.hpp: trim_ascii_ws, split_tool_name, find_earliest_two,
        //    validate_rfc8259_json (incl. raw UTF-8 validation), parse_dsml_calls, parse_dsml_document
        assert(dsml_detail::trim_ascii_ws(" \t\r\nok\n ") == "ok");
        std::string ns, bare, qual, err;
        assert(dsml_detail::split_tool_name("fs::read", ns, bare, qual, err));
        assert(ns == "fs" && bare == "read" && qual == "fs::read");
        assert(!dsml_detail::split_tool_name("a::b::c", ns, bare, qual, err));

        size_t fpos = 0;
        int fwhich = -1;
        assert(dsml_detail::find_earliest_two("xxAByyCD", 0, "CD", "AB", fpos, fwhich));
        assert(fpos == 2 && fwhich == 1);

        assert(validate_rfc8259_json("{\"k\":1}") == JsonStatus::kValidObject);
        assert(validate_rfc8259_json("[1,2]") == JsonStatus::kValid);
        assert(validate_rfc8259_json("{\"x\":NaN}") == JsonStatus::kNonRfcToken);
        assert(validate_rfc8259_json("{\"x\":\"\\uD800\"}") == JsonStatus::kInvalid);
        assert(validate_rfc8259_json(std::string_view("{\"x\":\"\x80\"}", 9)) == JsonStatus::kInvalid);
        assert(validate_rfc8259_json(std::string_view("{\"x\":\"\xF0\x9F\x9A\x80\"}", 12)) == JsonStatus::kValidObject);

        const std::string dsml_inner =
            "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"ping\">\n"
            "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"n\" string=\"false\">7</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
            "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>";
        const DsmlParseResult pr = parse_dsml_calls(dsml_inner);
        assert(pr.ok && pr.calls.size() == 1 && pr.calls[0].arguments_json == "{\"n\": 7}");
        const std::string bad_pname =
            "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"ping\">\n"
            "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"a\\\"b\" string=\"false\">7</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
            "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>";
        const DsmlParseResult bad_pr = parse_dsml_calls(bad_pname);
        assert(!bad_pr.ok);

        std::vector<DsmlDocumentCall> doc_calls;
        const std::string doc =
            "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\n" + dsml_inner + "\n</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
        assert(parse_dsml_document(doc, doc_calls) == 1 && doc_calls.size() == 1);

        // 7. serving_fsm.hpp: build_sse_prefix, ThinkingStage (<mm:think>), SseParityFsm,
        //    ToolFilterStage, ServingSlot fast-path, record_stop_hit, finish_slot, BusyGuard
        const std::string pfx = build_sse_prefix("id\"1", "m\\2", 1700000000, kProtoOpenAIChat);
        assert(pfx.find("id\\\"1") != std::string::npos);
        assert(pfx.find("m\\\\2") != std::string::npos);

        ThinkingStage th;
        th.reset(false, true);
        assert(ThinkingStage::could_be_tag("<mm:th"));
        assert(ThinkingStage::is_ascii_ws('\t'));
        std::string th_r, th_c;
        th.feed("<mm:think>deep</mm:think>ans", th_r, th_c);
        assert(th_r == "deep" && th_c == "ans");
        th.close_thinking();

        SseParityFsm pf;
        pf.reset(true);
        pf.on_thinking_closed();
        std::string pf_out;
        pf.trim_post_think("\n\nok", pf_out);
        assert(pf_out == "ok");
        pf.filter_content("hi\n", pf_out);
        assert(pf_out == "hi");
        pf.discard_held_newlines();
        pf.finish(false, pf_out);
        assert(pf_out.empty());

        ToolFilterStage tf;
        tf.reset(true, false);
        std::string tf_out;
        tf.feed("a<tool_call>x</tool_call>b", tf_out);
        assert(tf_out == "ab");

        ServingFsmEngine eng(vocab, 2);
        SlotConfig cfg;
        cfg.protocol = kProtoOpenAIChat;
        cfg.stop_mode = kSkipLeadingThink;
        cfg.trim_opening_space = true;
        cfg.chunked_http = true;
        eng.init_slot(0, "r0", "m0", 1700000000, cfg, {"END"}, false);
        const std::string first = eng.process_token(0, 3);  // "world"
        assert(first.find("\"content\":\"world\"") != std::string::npos);
        assert(eng.slots[0].stop_ac_stays_root(reinterpret_cast<const uint8_t*>("abc"), 3));
        assert(!eng.slots[0].stop_ac_stays_root(reinterpret_cast<const uint8_t*>("E"), 1));
        FastBuf direct_buf(512);
        eng.slots[0].emit_clean_openai_chat(direct_buf, reinterpret_cast<const uint8_t*>("ok"), 2);
        assert(direct_buf.view().find("\"content\":\"ok\"") != std::string_view::npos);
        eng.slots[0].record_stop_hit();
        eng.discard_held_newlines(0);
        const std::string fin_ev = eng.finish_slot(0, "stop", 3, 1, true, 0);
        assert(fin_ev.find("data: [DONE]") != std::string::npos);
        assert(eng.take_py_dsml_fallback(0).empty());
        assert(eng.take_parsed_calls(0).empty());

        // Special token bytes MUST NOT be emitted literally (matches clean_special_tokens).
        const std::string sp_ev = eng.process_token(0, 8);  // "<|eos|>"
        assert(sp_ev.empty());

        // FIXABLE-06: kRawBeforeThink overlapping stops {"world", " hiworld!"} keep an
        // earlier-starting proper prefix pending so stop_state.flush() == true actually
        // executes thinking.finish(true, true, ...) on the EOF flush branch.
        SlotConfig raw_cfg;
        raw_cfg.protocol = kProtoOpenAIChat;
        raw_cfg.stop_mode = kRawBeforeThink;
        raw_cfg.use_dsml = false;
        raw_cfg.trim_opening_space = false;
        eng.init_slot(1, "r1", "m1", 1700000000, raw_cfg, {"world", " hiworld!"}, false);
        (void)eng.process_token(1, 6);  // "<mm:think>"
        (void)eng.process_token(1, 2);  // " hi" (starts earlier-matching " hiworld!")
        (void)eng.process_token(1, 3);  // "world" (matches stop 0, held for " hiworld!")
        assert(!eng.slots[1].stopped);
        const std::string raw_fin = eng.finish_slot(1, "stop", 3, 3, false, 0);
        assert(eng.slots[1].stopped && eng.slots[1].matched_stop_id == 0);
        assert(raw_fin.find("\"finish_reason\":\"stop\"") != std::string::npos);

        // Verify kProtoResponses propagates status="incomplete" and terminal event response.incomplete when truncated
        SlotConfig resp_inc_cfg;
        resp_inc_cfg.protocol = kProtoResponses;
        resp_inc_cfg.use_dsml = false;
        resp_inc_cfg.trim_opening_space = false;
        eng.init_slot(1, "ri1", "m1", 1700000000, resp_inc_cfg, {}, false);
        (void)eng.process_token(1, 3);  // "world"
        const std::string resp_inc_fin = eng.finish_slot(1, "length", 2, 1, true, 0);
        assert(resp_inc_fin.find("event: response.incomplete\n") != std::string::npos);
        assert(resp_inc_fin.find("\"type\":\"response.incomplete\"") != std::string::npos);
        assert(resp_inc_fin.find("response.completed") == std::string::npos);
        assert(resp_inc_fin.find("\"status\":\"incomplete\"") != std::string::npos);
        assert(resp_inc_fin.find("\"status\":\"completed\"") == std::string::npos);

        // Concurrent BusyGuard rejection check (clean under TSan)
        std::atomic<bool> hold{true};
        std::atomic<bool> entered{false};
        std::atomic<bool> caught_reentrant{false};
        std::thread t1([&]() {
            ServingFsmEngine::BusyGuard g(eng.busy_);
            entered.store(true, std::memory_order_release);
            while (hold.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        });
        while (!entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        try {
            ServingFsmEngine::BusyGuard g2(eng.busy_);
            assert(false && "expected reentrancy guard throw");
        } catch (const std::runtime_error&) {
            caught_reentrant.store(true, std::memory_order_release);
        }
        hold.store(false, std::memory_order_release);
        t1.join();
        assert(caught_reentrant.load(std::memory_order_acquire));

        std::cout << "UP7-P2 C++20 native unit tests PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
