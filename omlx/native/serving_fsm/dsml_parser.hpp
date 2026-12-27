// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fast_buf.hpp"
#include "utf8_fsm.hpp"

namespace omlx::serving_fsm {

enum class JsonStatus : uint8_t {
    kValidObject = 0,
    kValid = 1,
    kInvalid = 2,
    kNonRfcToken = 3,
};

struct ParsedDsmlCall {
    std::string name;            // qualified "ns::name" if ns non-empty, matching tool_parser.py
    std::string bare_name;
    std::string ns;
    std::string arguments_json;
    JsonStatus json_status = JsonStatus::kInvalid;
    bool needs_py_fallback = false;
};

struct DsmlParseResult {
    bool ok = false;
    bool needs_py_fallback = false;
    std::string error;
    std::vector<ParsedDsmlCall> calls;
};

struct DsmlDocumentCall {
    std::string name;
    std::string param_name;
    std::string value;
    bool is_string = false;
    JsonStatus json_status = JsonStatus::kInvalid;
};

// Strict iterative RFC-8259 JSON validator.
// Returns kNonRfcToken for NaN/Infinity/-Infinity, nesting depth > 64,
// or integer/exponent overflow edge cases requiring lazy Python json.loads fallback.
inline JsonStatus validate_rfc8259_json(std::string_view s) {
    static constexpr size_t kMaxDepth = 64u;
    size_t i = 0;
    const size_t n = s.size();

    auto skip_ws = [&]() noexcept {
        while (
            i < n
            && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')
        ) {
            ++i;
        }
    };

    auto parse_hex4 = [&](uint32_t& out_cp) noexcept -> bool {
        if (i + 4u > n) {
            return false;
        }
        uint32_t cp = 0;
        for (int k = 0; k < 4; ++k) {
            const char h = s[i++];
            cp <<= 4u;
            if (h >= '0' && h <= '9') {
                cp |= static_cast<uint32_t>(h - '0');
            } else if (h >= 'a' && h <= 'f') {
                cp |= static_cast<uint32_t>(h - 'a' + 10);
            } else if (h >= 'A' && h <= 'F') {
                cp |= static_cast<uint32_t>(h - 'A' + 10);
            } else {
                return false;
            }
        }
        out_cp = cp;
        return true;
    };

    auto parse_str = [&]() noexcept -> bool {
        if (i >= n || s[i] != '"') {
            return false;
        }
        ++i;
        while (i < n) {
            const unsigned char c = static_cast<unsigned char>(s[i++]);
            if (c == '"') {
                return true;
            }
            if (c < 0x20u) {
                return false;
            }
            if (c >= 0x80u) {
                uint8_t st = Utf8StreamFsm::kUtf8d[256u + Utf8StreamFsm::kUtf8d[c]];
                if (st == Utf8StreamFsm::kUtf8Reject) {
                    return false;
                }
                while (st != Utf8StreamFsm::kUtf8Accept) {
                    if (i >= n) {
                        return false;
                    }
                    const unsigned char cont = static_cast<unsigned char>(s[i++]);
                    st = Utf8StreamFsm::kUtf8d[256u + st + Utf8StreamFsm::kUtf8d[cont]];
                    if (st == Utf8StreamFsm::kUtf8Reject) {
                        return false;
                    }
                }
                continue;
            }
            if (c == '\\') {
                if (i >= n) {
                    return false;
                }
                const char e = s[i++];
                if (
                    e == '"' || e == '\\' || e == '/' || e == 'b'
                    || e == 'f' || e == 'n' || e == 'r' || e == 't'
                ) {
                    continue;
                }
                if (e == 'u') {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) {
                        return false;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (i + 2u > n || s[i] != '\\' || s[i + 1u] != 'u') {
                            return false;
                        }
                        i += 2u;
                        uint32_t lo = 0;
                        if (!parse_hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) {
                            return false;
                        }
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        return false;
                    }
                } else {
                    return false;
                }
            }
        }
        return false;
    };

    skip_ws();
    if (i >= n) {
        return JsonStatus::kInvalid;
    }
    const bool top_is_object = (s[i] == '{');

    // Frame kind: 0 = object, 1 = array.
    uint8_t stack[kMaxDepth];
    size_t depth = 0;
    bool expect_val = true;
    bool saw_non_rfc_edge = false;

    while (true) {
        if (expect_val) {
            skip_ws();
            if (i >= n) {
                return JsonStatus::kInvalid;
            }
            const char c = s[i];
            if (c == '{') {
                ++i;
                skip_ws();
                if (i < n && s[i] == '}') {
                    ++i;
                    expect_val = false;
                } else {
                    if (depth >= kMaxDepth) {
                        return JsonStatus::kNonRfcToken;
                    }
                    stack[depth++] = 0u;
                    if (!parse_str()) {
                        return JsonStatus::kInvalid;
                    }
                    skip_ws();
                    if (i >= n || s[i] != ':') {
                        return JsonStatus::kInvalid;
                    }
                    ++i;
                    expect_val = true;
                    continue;
                }
            } else if (c == '[') {
                ++i;
                skip_ws();
                if (i < n && s[i] == ']') {
                    ++i;
                    expect_val = false;
                } else {
                    if (depth >= kMaxDepth) {
                        return JsonStatus::kNonRfcToken;
                    }
                    stack[depth++] = 1u;
                    expect_val = true;
                    continue;
                }
            } else if (c == '"') {
                if (!parse_str()) {
                    return JsonStatus::kInvalid;
                }
                expect_val = false;
            } else if (c == 't') {
                if (s.substr(i, 4u) != "true") {
                    return JsonStatus::kInvalid;
                }
                i += 4u;
                expect_val = false;
            } else if (c == 'f') {
                if (s.substr(i, 5u) != "false") {
                    return JsonStatus::kInvalid;
                }
                i += 5u;
                expect_val = false;
            } else if (c == 'n') {
                if (s.substr(i, 4u) != "null") {
                    return JsonStatus::kInvalid;
                }
                i += 4u;
                expect_val = false;
            } else if (c == 'N' && s.substr(i, 3u) == "NaN") {
                return JsonStatus::kNonRfcToken;
            } else if (
                (c == 'I' && s.substr(i, 8u) == "Infinity")
                || (c == '-' && s.substr(i, 9u) == "-Infinity")
            ) {
                return JsonStatus::kNonRfcToken;
            } else if (c == '-' || (c >= '0' && c <= '9')) {
                if (c == '-') {
                    ++i;
                }
                if (i >= n) {
                    return JsonStatus::kInvalid;
                }
                size_t int_digits = 0;
                if (s[i] == '0') {
                    ++i;
                    int_digits = 1;
                } else if (s[i] >= '1' && s[i] <= '9') {
                    while (i < n && s[i] >= '0' && s[i] <= '9') {
                        ++i;
                        ++int_digits;
                    }
                } else {
                    return JsonStatus::kInvalid;
                }
                if (int_digits > 18u) {
                    saw_non_rfc_edge = true;
                }
                if (i < n && s[i] == '.') {
                    ++i;
                    if (i >= n || s[i] < '0' || s[i] > '9') {
                        return JsonStatus::kInvalid;
                    }
                    while (i < n && s[i] >= '0' && s[i] <= '9') {
                        ++i;
                    }
                }
                if (i < n && (s[i] == 'e' || s[i] == 'E')) {
                    ++i;
                    if (i < n && (s[i] == '+' || s[i] == '-')) {
                        ++i;
                    }
                    if (i >= n || s[i] < '0' || s[i] > '9') {
                        return JsonStatus::kInvalid;
                    }
                    int exp_val = 0;
                    while (i < n && s[i] >= '0' && s[i] <= '9') {
                        if (exp_val <= 1000) {
                            exp_val = exp_val * 10 + (s[i] - '0');
                        }
                        ++i;
                    }
                    if (exp_val > 300) {
                        saw_non_rfc_edge = true;
                    }
                }
                expect_val = false;
            } else {
                return JsonStatus::kInvalid;
            }
        }

        skip_ws();
        if (depth == 0) {
            if (i != n) {
                return JsonStatus::kInvalid;
            }
            if (saw_non_rfc_edge) {
                return JsonStatus::kNonRfcToken;
            }
            return top_is_object ? JsonStatus::kValidObject : JsonStatus::kValid;
        }
        if (i >= n) {
            return JsonStatus::kInvalid;
        }
        const uint8_t kind = stack[depth - 1u];
        if (kind == 0u) {
            if (s[i] == '}') {
                ++i;
                --depth;
                expect_val = false;
            } else if (s[i] == ',') {
                ++i;
                skip_ws();
                if (!parse_str()) {
                    return JsonStatus::kInvalid;
                }
                skip_ws();
                if (i >= n || s[i] != ':') {
                    return JsonStatus::kInvalid;
                }
                ++i;
                expect_val = true;
            } else {
                return JsonStatus::kInvalid;
            }
        } else {
            if (s[i] == ']') {
                ++i;
                --depth;
                expect_val = false;
            } else if (s[i] == ',') {
                ++i;
                expect_val = true;
            } else {
                return JsonStatus::kInvalid;
            }
        }
    }
}

namespace dsml_detail {

inline constexpr std::string_view kDsmlToken = "\xEF\xBD\x9C" "DSML\xEF\xBD\x9C";
inline constexpr std::string_view kCallsStart = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
inline constexpr std::string_view kCallsEnd = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
inline constexpr std::string_view kInvokeStart = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke";
inline constexpr std::string_view kInvokeEnd = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>";
inline constexpr std::string_view kParamStart = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter";
inline constexpr std::string_view kParamEnd = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>";

inline std::string_view trim_ascii_ws(std::string_view sv) noexcept {
    size_t b = 0;
    size_t e = sv.size();
    while (b < e && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) {
        ++b;
    }
    while (e > b && (sv[e - 1u] == ' ' || sv[e - 1u] == '\t' || sv[e - 1u] == '\r' || sv[e - 1u] == '\n')) {
        --e;
    }
    return sv.substr(b, e - b);
}

inline bool split_tool_name(
    std::string_view raw_name,
    std::string& out_ns,
    std::string& out_bare,
    std::string& out_qualified,
    std::string& out_err
) {
    const size_t sep = raw_name.find("::");
    if (sep == std::string_view::npos) {
        out_ns.clear();
        out_bare.assign(raw_name);
        out_qualified.assign(raw_name);
        return true;
    }
    const std::string_view ns = raw_name.substr(0, sep);
    const std::string_view bare = raw_name.substr(sep + 2u);
    if (bare.find("::") != std::string_view::npos) {
        out_err = "Tool name must not contain '::'";
        return false;
    }
    if (ns.find("::") != std::string_view::npos) {
        out_err = "Tool namespace must not contain '::'";
        return false;
    }
    out_ns.assign(ns);
    out_bare.assign(bare);
    out_qualified.assign(raw_name);
    return true;
}

inline bool find_earliest_two(
    std::string_view text,
    size_t start,
    std::string_view a,
    std::string_view b,
    size_t& out_pos,
    int& out_which
) noexcept {
    const size_t pa = text.find(a, start);
    const size_t pb = text.find(b, start);
    if (pa == std::string_view::npos && pb == std::string_view::npos) {
        return false;
    }
    if (pa != std::string_view::npos && (pb == std::string_view::npos || pa < pb)) {
        out_pos = pa;
        out_which = 0;
        return true;
    }
    out_pos = pb;
    out_which = 1;
    return true;
}

}  // namespace dsml_detail

// Exact DeepSeek-V4.1 DSML parser matching encoding.py:886-937 and tool_parser.py:13-40.
// `inner` is the payload between "<｜DSML｜ calls>" and "</｜DSML｜ calls>".
inline DsmlParseResult parse_dsml_calls(std::string_view inner) {
    DsmlParseResult result;
    const std::string_view stripped = dsml_detail::trim_ascii_ws(inner);
    if (stripped.empty()) {
        result.error = "No complete DeepSeek V4.1 tool invocation";
        return result;
    }

    // Construct the canonical wrapper matching tool_parser.py:15-19:
    //   "\n" + inner.strip() + "\n" + "</｜DSML｜ calls>"
    std::string wrapped;
    wrapped.reserve(stripped.size() + dsml_detail::kCallsEnd.size() + 2u);
    wrapped.push_back('\n');
    wrapped.append(stripped);
    wrapped.push_back('\n');
    wrapped.append(dsml_detail::kCallsEnd);

    const std::string_view text(wrapped);
    size_t pos = 0;
    FastBuf json_buf(256u);

    while (pos < text.size()) {
        size_t hit = 0;
        int which = -1;
        if (
            !dsml_detail::find_earliest_two(
                text, pos, dsml_detail::kInvokeStart, dsml_detail::kCallsEnd, hit, which
            )
        ) {
            result.error = "Missing closing DSML calls marker";
            return result;
        }
        const std::string_view sep = text.substr(pos, hit - pos);
        if (sep != "\n") {
            result.error = "Tool call format error: expected newline before invoke/end";
            return result;
        }
        if (which == 1) {
            pos = hit + dsml_detail::kCallsEnd.size();
            break;
        }
        pos = hit + dsml_detail::kInvokeStart.size();

        // Parse invoke header: ' name="TOOL_NAME">\n'
        size_t inv_hit = 0;
        int inv_which = -1;
        if (
            !dsml_detail::find_earliest_two(
                text, pos, dsml_detail::kParamStart, dsml_detail::kInvokeEnd, inv_hit, inv_which
            )
        ) {
            result.error = "Missing closing DSML invoke marker";
            return result;
        }
        std::string_view hdr = text.substr(pos, inv_hit - pos);
        while (!hdr.empty() && (hdr[0] == ' ' || hdr[0] == '\t' || hdr[0] == '\r' || hdr[0] == '\n')) {
            hdr.remove_prefix(1u);
        }
        constexpr std::string_view kNamePrefix = "name=\"";
        constexpr std::string_view kNameSuffix = "\">\n";
        if (
            hdr.size() < kNamePrefix.size() + kNameSuffix.size()
            || hdr.substr(0, kNamePrefix.size()) != kNamePrefix
            || hdr.substr(hdr.size() - kNameSuffix.size()) != kNameSuffix
        ) {
            result.error = "Tool name format error";
            return result;
        }
        const std::string_view raw_tool_name = hdr.substr(
            kNamePrefix.size(),
            hdr.size() - kNamePrefix.size() - kNameSuffix.size()
        );
        if (raw_tool_name.find('"') != std::string_view::npos) {
            result.error = "Tool name contains quote";
            return result;
        }

        std::string ns;
        std::string bare;
        std::string qualified;
        if (!dsml_detail::split_tool_name(raw_tool_name, ns, bare, qualified, result.error)) {
            return result;
        }

        pos = inv_hit + (inv_which == 0 ? dsml_detail::kParamStart.size() : dsml_detail::kInvokeEnd.size());

        std::vector<std::pair<std::string_view, std::pair<std::string_view, bool>>> params;
        while (inv_which == 0) {
            const size_t pend = text.find(dsml_detail::kParamEnd, pos);
            if (pend == std::string_view::npos) {
                result.error = "Missing closing DSML parameter marker";
                return result;
            }
            const std::string_view pbody = text.substr(pos, pend - pos);
            constexpr std::string_view kPNamePref = " name=\"";
            if (pbody.size() < kPNamePref.size() || pbody.substr(0, kPNamePref.size()) != kPNamePref) {
                result.error = "Parameter format error: missing name attribute";
                return result;
            }
            const size_t qend = pbody.find("\" string=\"", kPNamePref.size());
            if (qend == std::string_view::npos) {
                result.error = "Parameter format error: missing string attribute";
                return result;
            }
            const std::string_view pname = pbody.substr(kPNamePref.size(), qend - kPNamePref.size());
            if (pname.find('"') != std::string_view::npos) {
                result.error = "Parameter name contains quote";
                return result;
            }
            const size_t str_pos = qend + 10u;
            bool is_str = false;
            size_t gt_pos = 0;
            if (pbody.substr(str_pos, 6u) == "true\">") {
                is_str = true;
                gt_pos = str_pos + 6u;
            } else if (pbody.substr(str_pos, 7u) == "false\">") {
                is_str = false;
                gt_pos = str_pos + 7u;
            } else {
                result.error = "Parameter format error: invalid string flag";
                return result;
            }
            const std::string_view pval = pbody.substr(gt_pos);

            // Reject duplicate top-level parameter names (encoding.py:924).
            for (const auto& existing : params) {
                if (existing.first == pname) {
                    result.error = "Duplicate parameter name";
                    return result;
                }
            }
            params.push_back({pname, {pval, is_str}});

            pos = pend + dsml_detail::kParamEnd.size();
            size_t next_hit = 0;
            int next_which = -1;
            if (
                !dsml_detail::find_earliest_two(
                    text, pos, dsml_detail::kParamStart, dsml_detail::kInvokeEnd, next_hit, next_which
                )
            ) {
                result.error = "Missing next parameter or closing invoke marker";
                return result;
            }
            if (text.substr(pos, next_hit - pos) != "\n") {
                result.error = "Parameter format error: expected newline after parameter";
                return result;
            }
            inv_which = next_which;
            pos = next_hit + (inv_which == 0 ? dsml_detail::kParamStart.size() : dsml_detail::kInvokeEnd.size());
        }

        // Build JSON object: string="true" -> JSON-escaped string, string="false" -> raw verbatim splice.
        json_buf.clear();
        json_buf.push('{');
        for (size_t pi = 0; pi < params.size(); ++pi) {
            if (pi > 0) {
                json_buf.append_sv(", ");
            }
            json_buf.append_json_string(params[pi].first);
            json_buf.append_sv(": ");
            if (params[pi].second.second) {
                json_buf.append_json_string(params[pi].second.first);
            } else {
                json_buf.append_sv(params[pi].second.first);
            }
        }
        json_buf.push('}');

        const std::string_view args_sv = json_buf.view();
        const JsonStatus js = validate_rfc8259_json(args_sv);
        ParsedDsmlCall call;
        call.name = std::move(qualified);
        call.bare_name = std::move(bare);
        call.ns = std::move(ns);
        call.arguments_json.assign(args_sv);
        call.json_status = js;

        if (js == JsonStatus::kNonRfcToken) {
            call.needs_py_fallback = true;
            result.needs_py_fallback = true;
        } else if (js != JsonStatus::kValidObject) {
            result.error = "DeepSeek V4.1 tool arguments must be a JSON object";
            return result;
        }
        result.calls.push_back(std::move(call));
    }

    if (pos != text.size()) {
        result.error = "Unexpected content after DSML tool calls";
        return result;
    }
    if (result.calls.empty()) {
        result.error = "No complete DeepSeek V4.1 tool invocation";
        return result;
    }
    result.ok = !result.needs_py_fallback;
    return result;
}

// Scans a document containing zero or more "<｜DSML｜ calls>...</｜DSML｜ calls>" envelopes
// and validates each parameter / argument payload with validate_rfc8259_json.
inline size_t parse_dsml_document(
    std::string_view doc,
    std::vector<DsmlDocumentCall>& out_calls
) {
    out_calls.clear();
    size_t pos = 0;
    size_t valid_count = 0;
    static constexpr std::string_view kInvokeName = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"";
    static constexpr std::string_view kParamName = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"";

    while (pos < doc.size()) {
        const size_t s = doc.find(dsml_detail::kCallsStart, pos);
        if (s == std::string_view::npos) {
            break;
        }
        const size_t e = doc.find(dsml_detail::kCallsEnd, s + dsml_detail::kCallsStart.size());
        if (e == std::string_view::npos) {
            break;
        }
        const std::string_view block = doc.substr(
            s + dsml_detail::kCallsStart.size(),
            e - (s + dsml_detail::kCallsStart.size())
        );
        size_t bp = 0;
        while (bp < block.size()) {
            const size_t is = block.find(kInvokeName, bp);
            if (is == std::string_view::npos) {
                break;
            }
            const size_t ns = is + kInvokeName.size();
            const size_t ne = block.find('"', ns);
            if (ne == std::string_view::npos) {
                break;
            }
            const std::string_view name = block.substr(ns, ne - ns);
            const size_t ie = block.find(dsml_detail::kInvokeEnd, ne);
            if (ie == std::string_view::npos) {
                break;
            }
            const std::string_view ib = block.substr(ne, ie - ne);
            size_t pp = 0;
            while (pp < ib.size()) {
                const size_t ps = ib.find(kParamName, pp);
                if (ps == std::string_view::npos) {
                    break;
                }
                const size_t pns = ps + kParamName.size();
                const size_t pne = ib.find('"', pns);
                if (pne == std::string_view::npos) {
                    break;
                }
                const std::string_view pname = ib.substr(pns, pne - pns);
                const size_t gt = ib.find('>', pne);
                if (gt == std::string_view::npos) {
                    break;
                }
                const size_t pe = ib.find(dsml_detail::kParamEnd, gt + 1u);
                if (pe == std::string_view::npos) {
                    break;
                }
                const std::string_view attrs = ib.substr(pne, gt - pne);
                const bool is_str = attrs.find("string=\"true\"") != std::string_view::npos;
                const std::string_view val = ib.substr(gt + 1u, pe - (gt + 1u));
                const JsonStatus js = is_str
                    ? JsonStatus::kValid
                    : validate_rfc8259_json(val);
                if (js == JsonStatus::kValidObject || js == JsonStatus::kValid) {
                    ++valid_count;
                }
                out_calls.push_back(
                    DsmlDocumentCall{
                        std::string(name),
                        std::string(pname),
                        std::string(val),
                        is_str,
                        js,
                    }
                );
                pp = pe + dsml_detail::kParamEnd.size();
            }
            bp = ie + dsml_detail::kInvokeEnd.size();
        }
        pos = e + dsml_detail::kCallsEnd.size();
    }
    return valid_count;
}

}  // namespace omlx::serving_fsm
