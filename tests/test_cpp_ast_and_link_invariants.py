# SPDX-License-Identifier: MIT
"""Anti-cheat negative & positive unit tests for T1-2:
  - .clang-tidy configuration
  - ci/check_cpp_ast_invariants.py (AST-1 .. AST-6)
  - ci/check_native_link_completeness.py (nm + Clang AST modes)
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CLANG_TIDY_FILE = REPO_ROOT / ".clang-tidy"
AST_CHECKER = REPO_ROOT / "ci" / "check_cpp_ast_invariants.py"
LINK_CHECKER = REPO_ROOT / "ci" / "check_native_link_completeness.py"
HOMEBREW_CLANGPP = Path("/opt/homebrew/opt/llvm/bin/clang++")
HOMEBREW_CLANG_TIDY = Path("/opt/homebrew/opt/llvm/bin/clang-tidy")


def _run_ast_checker(
    files: list[Path],
    rules: list[str],
    tmp_path: Path,
    name: str = "report.json",
) -> tuple[subprocess.CompletedProcess[str], dict]:
    json_out = tmp_path / name
    cmd = [
        sys.executable,
        str(AST_CHECKER),
        "--files",
        *[str(f) for f in files],
        "--rules",
        *rules,
        "--json-out",
        str(json_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    data = json.loads(json_out.read_text(encoding="utf-8")) if json_out.is_file() else {}
    return proc, data


def test_clang_tidy_config_valid_and_has_required_checks() -> None:
    assert CLANG_TIDY_FILE.is_file()
    text = CLANG_TIDY_FILE.read_text(encoding="utf-8")
    required_checks = (
        "bugprone-easily-swappable-parameters",
        "bugprone-implicit-widening-of-multiplication-result",
        "bugprone-narrowing-conversions",
        "bugprone-switch-missing-default-case",
        "bugprone-use-after-move",
        "clang-analyzer-cplusplus.NewDeleteLeaks",
        "bugprone-bool-pointer-implicit-conversion",
        "bugprone-suspicious-memset-usage",
        "bugprone-sizeof-expression",
    )
    for chk in required_checks:
        assert chk in text, f"Missing required check in .clang-tidy: {chk}"
    assert "MinimumLength" in text and "value: '2'" in text

    if HOMEBREW_CLANG_TIDY.is_file():
        proc = subprocess.run(
            [str(HOMEBREW_CLANG_TIDY), "--dump-config"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert proc.returncode == 0, f"clang-tidy failed to parse .clang-tidy: {proc.stderr}"
        assert "bugprone-easily-swappable-parameters" in proc.stdout


def test_ast1_positional_int_to_bool_negative_and_positive(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast1.cpp"
    bad.write_text(
        """
        #include <cstdint>
        void dispatch_moe(uint32_t m, bool opt_in_nondet_moe_combine, uint32_t tile) {}
        void caller(uint32_t flag) {
            dispatch_moe(16u, 64u, 8u);
            dispatch_moe(16u, flag, 8u);
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-1"], tmp_path, "ast1_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-1 failure, got {proc_bad.returncode}: {proc_bad.stdout}"
    assert data_bad["counts_by_rule"]["AST-1"] == 2
    msgs = "\n".join(f["message"] for f in data_bad["findings"])
    assert "opt_in_nondet_moe_combine" in msgs
    assert "literal 64" in msgs

    good = tmp_path / "good_ast1.cpp"
    good.write_text(
        """
        #include <cstdint>
        void dispatch_moe(uint32_t m, bool opt_in_nondet_moe_combine, uint32_t tile) {}
        void caller(uint32_t flag) {
            dispatch_moe(16u, false, 64u);
            dispatch_moe(16u, flag != 0u, 8u);
            dispatch_moe(16u, static_cast<bool>(flag), 8u);
        }
        """,
        encoding="utf-8",
    )
    proc_good, data_good = _run_ast_checker([good], ["AST-1"], tmp_path, "ast1_good.json")
    assert proc_good.returncode == 0, f"Unexpected AST-1 finding: {proc_good.stdout}"
    assert data_good["total_findings"] == 0


def test_ast2_set24_single_owner_builder_negative_and_positive(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast2.cpp"
    bad.write_text(
        """
        #include <vector>
        struct MTLBuf {};
        struct ResidencyArena {
            static constexpr unsigned kScratchSetId = 24u;
            bool register_slab_buffers(unsigned set_id, const std::vector<MTLBuf*>& bufs) {
                return set_id == 24u && !bufs.empty();
            }
        };
        struct ForwardScratchArena {
            MTLBuf* input_ids = nullptr;
            MTLBuf* dspark_base_logits = nullptr;
            std::vector<MTLBuf*> all_buffers;
        };
        bool site_a(ResidencyArena& a, ForwardScratchArena& sc) {
            std::vector<MTLBuf*> v = { sc.input_ids };
            return a.register_slab_buffers(ResidencyArena::kScratchSetId, v);
        }
        bool site_b(ResidencyArena& a, ForwardScratchArena& sc) {
            std::vector<MTLBuf*> v = { sc.input_ids };
            return a.register_slab_buffers(ResidencyArena::kScratchSetId, v);
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-2"], tmp_path, "ast2_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-2 failure, got {proc_bad.stdout}"
    assert data_bad["counts_by_rule"]["AST-2"] >= 2

    good = tmp_path / "good_ast2.cpp"
    good.write_text(
        """
        #include <vector>
        struct MTLBuf {};
        struct ResidencyArena {
            static constexpr unsigned kScratchSetId = 24u;
            bool register_slab_buffers(unsigned set_id, const std::vector<MTLBuf*>& bufs) {
                return set_id == 24u && !bufs.empty();
            }
        };
        struct ForwardScratchArena {
            MTLBuf* input_ids = nullptr;
            MTLBuf* dspark_base_logits = nullptr;
            std::vector<MTLBuf*> all_buffers;
        };
        struct EngineImpl {
            MTLBuf* buf_inline_rope_params = nullptr;
            MTLBuf* buf_freed_pages_hdrs = nullptr;
            MTLBuf* buf_zero_page_ids = nullptr;
            MTLBuf* flowprefill_ckpt = nullptr;
            std::vector<MTLBuf*> build_set24_scratch_buffers(const std::vector<MTLBuf*>& extra_scratch) const {
                std::vector<MTLBuf*> out = extra_scratch;
                out.push_back(buf_inline_rope_params);
                out.push_back(buf_freed_pages_hdrs);
                out.push_back(buf_zero_page_ids);
                out.push_back(flowprefill_ckpt);
                return out;
            }
        };
        bool register_ok(ResidencyArena& a, EngineImpl& impl, ForwardScratchArena& sc) {
            auto unified = impl.build_set24_scratch_buffers(sc.all_buffers);
            return a.register_slab_buffers(ResidencyArena::kScratchSetId, unified);
        }
        """,
        encoding="utf-8",
    )
    proc_good, data_good = _run_ast_checker([good], ["AST-2"], tmp_path, "ast2_good.json")
    assert proc_good.returncode == 0, f"Unexpected AST-2 finding: {proc_good.stdout}"
    assert data_good["total_findings"] == 0


def test_ast3_close_cleanup_completeness_negative_and_positive(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast3.mm"
    bad.write_text(
        """
        #include <functional>
        #include <memory>
        #include <objc/objc.h>
        @protocol MTLBuffer
        @end
        @protocol MTLHeap
        @end
        class ResidencyArena {
        public:
            struct Impl {
                id<MTLBuffer> slab_buf = nil;
                id<MTLHeap> heap = nil;
                std::unique_ptr<int> state;
                std::function<void()> dv_shadow_detach_cb;
            };
            std::unique_ptr<Impl> impl_;
            void set_dv_shadow_detach_callback(std::function<void()> cb);
            void close();
        };
        void ResidencyArena::set_dv_shadow_detach_callback(std::function<void()> cb) {
            impl_->dv_shadow_detach_cb = std::move(cb);
        }
        void ResidencyArena::close() {
            impl_->slab_buf = nil;
            // Intentionally omits heap, state, and dv_shadow_detach_cb!
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-3"], tmp_path, "ast3_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-3 failure, got {proc_bad.stdout}"
    syms = {f["symbol"] for f in data_bad["findings"]}
    assert any("dv_shadow_detach_cb" in s for s in syms), f"Missing callback leak finding: {syms}"
    assert any("heap" in s for s in syms), f"Missing MTLHeap leak finding: {syms}"
    assert any("state" in s for s in syms), f"Missing unique_ptr leak finding: {syms}"
    assert not any("slab_buf" in s for s in syms), f"slab_buf was cleared, shouldn't flag: {syms}"

    good = tmp_path / "good_ast3.mm"
    good.write_text(
        """
        #include <functional>
        #include <memory>
        #include <objc/objc.h>
        @protocol MTLBuffer
        @end
        @protocol MTLHeap
        @end
        class ResidencyArena {
        public:
            struct Impl {
                id<MTLBuffer> slab_buf = nil;
                id<MTLHeap> heap = nil;
                std::unique_ptr<int> state;
                std::function<void()> dv_shadow_detach_cb;
            };
            std::unique_ptr<Impl> impl_;
            void set_dv_shadow_detach_callback(std::function<void()> cb);
            void close();
        };
        void ResidencyArena::set_dv_shadow_detach_callback(std::function<void()> cb) {
            impl_->dv_shadow_detach_cb = std::move(cb);
        }
        void ResidencyArena::close() {
            impl_->slab_buf = nil;
            impl_->heap = nil;
            impl_->state.reset();
            impl_->dv_shadow_detach_cb = nullptr;
        }
        """,
        encoding="utf-8",
    )
    proc_good, data_good = _run_ast_checker([good], ["AST-3"], tmp_path, "ast3_good.json")
    assert proc_good.returncode == 0, f"Unexpected AST-3 finding: {proc_good.stdout}"
    assert data_good["total_findings"] == 0


def test_ast4_capacity_vs_memcpy_width_negative_and_positive(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast4.cpp"
    bad.write_text(
        """
        #include <cstdint>
        #include <cstring>
        struct Buf { void* contents; size_t length; };
        struct Scratch { Buf dspark_base_logits; };
        void copy_logits(Scratch& sc, const void* src, size_t count) {
            if (sc.dspark_base_logits.length < count * sizeof(uint16_t)) {
                return;
            }
            std::memcpy(sc.dspark_base_logits.contents, src, count * sizeof(float));
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-4"], tmp_path, "ast4_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-4 failure, got {proc_bad.stdout}"
    assert data_bad["counts_by_rule"]["AST-4"] >= 1
    assert "dspark_base_logits" in data_bad["findings"][0]["message"]

    good = tmp_path / "good_ast4.cpp"
    good.write_text(
        """
        #include <cstdint>
        #include <cstring>
        struct Buf { void* contents; size_t length; };
        struct Scratch { Buf dspark_base_logits; };
        void copy_logits(Scratch& sc, const void* src, size_t count) {
            if (sc.dspark_base_logits.length < count * sizeof(uint16_t)) {
                return;
            }
            std::memcpy(sc.dspark_base_logits.contents, src, count * sizeof(uint16_t));
        }
        """,
        encoding="utf-8",
    )
    proc_good, data_good = _run_ast_checker([good], ["AST-4"], tmp_path, "ast4_good.json")
    assert proc_good.returncode == 0, f"Unexpected AST-4 finding: {proc_good.stdout}"
    assert data_good["total_findings"] == 0


def test_ast5_hardcoded_constants_in_dynamic_funcs_negative_and_positive(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast5.cpp"
    bad.write_text(
        """
        #include <cstdint>
        constexpr uint32_t kMaxBatch = 256u;
        constexpr uint32_t kCompRowBytes = 288u;
        constexpr uint32_t kIdxRowBytes = 68u;
        uint32_t batch_bytes(uint32_t max_slots) {
            return kMaxBatch * 16u;
        }
        uint32_t kv_bytes(uint32_t kv_codec_mode, uint32_t rows) {
            return rows * (kCompRowBytes + kIdxRowBytes);
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-5"], tmp_path, "ast5_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-5 failure, got {proc_bad.stdout}"
    assert data_bad["counts_by_rule"]["AST-5"] == 3

    good = tmp_path / "good_ast5.cpp"
    good.write_text(
        """
        #include <cstdint>
        constexpr uint32_t kMaxBatch = 256u;
        constexpr uint32_t kCompRowBytes = 288u;
        constexpr uint32_t kIdxRowBytes = 68u;
        uint32_t batch_bytes(uint32_t max_slots) {
            return max_slots * 16u;
        }
        uint32_t kv_bytes(uint32_t kv_codec_mode, uint32_t rows, uint32_t comp_b, uint32_t idx_b) {
            return rows * (comp_b + idx_b);
        }
        uint32_t static_helper(uint32_t rows) {
            return rows * kCompRowBytes;
        }
        """,
        encoding="utf-8",
    )
    proc_good, data_good = _run_ast_checker([good], ["AST-5"], tmp_path, "ast5_good.json")
    assert proc_good.returncode == 0, f"Unexpected AST-5 finding: {proc_good.stdout}"
    assert data_good["total_findings"] == 0


def test_ast6_enum_switch_fail_closed_negative_and_positive(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast6.cpp"
    bad.write_text(
        """
        #include <cstdint>
        enum class MoeScaleMode : uint8_t { A = 0, B = 1 };
        enum class KvCodecMode : uint8_t { FP4 = 0, Turbo = 1 };
        enum class RopeMode : uint32_t { Table = 0, InlineYarn = 1 };
        enum class DenseOpKind : uint32_t { Wqa = 0, Wkv = 1 };

        const char* pso_for_scale(MoeScaleMode m) {
            switch (m) {
                case MoeScaleMode::A: return "pso_a";
                default: return "pso_a"; // silent concrete fallback!
            }
        }
        const char* kv_name(KvCodecMode c) {
            switch (c) {
                case KvCodecMode::FP4: return "fp4";
                // missing Turbo and no default!
            }
            return nullptr;
        }
        uint32_t rope_id(RopeMode r) {
            switch (r) {
                case RopeMode::Table: return 10u;
                default: return 10u; // silent concrete fallback!
            }
        }
        const char* op_name(DenseOpKind op) {
            switch (op) {
                case DenseOpKind::Wqa: return "wqa";
                default: return "wqa";
            }
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-6"], tmp_path, "ast6_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-6 failure, got {proc_bad.stdout}"
    assert data_bad["counts_by_rule"]["AST-6"] == 4

    good = tmp_path / "good_ast6.cpp"
    good.write_text(
        """
        #include <cstdlib>
        #include <cstdint>
        enum class MoeScaleMode : uint8_t { A = 0, B = 1 };
        enum class KvCodecMode : uint8_t { FP4 = 0, Turbo = 1 };
        enum class RopeMode : uint32_t { Table = 0, InlineYarn = 1 };
        enum class DenseOpKind : uint32_t { Wqa = 0, Wkv = 1 };

        const char* pso_for_scale(MoeScaleMode m) {
            switch (m) {
                case MoeScaleMode::A: return "pso_a";
                case MoeScaleMode::B: return "pso_b";
                default: return nullptr;
            }
        }
        const char* kv_name(KvCodecMode c) {
            switch (c) {
                case KvCodecMode::FP4: return "fp4";
                case KvCodecMode::Turbo: return "turbo";
            }
            return nullptr;
        }
        bool rope_valid(RopeMode r) {
            switch (r) {
                case RopeMode::Table: return true;
                case RopeMode::InlineYarn: return true;
                default: return false;
            }
        }
        const char* op_name(DenseOpKind op) {
            switch (op) {
                case DenseOpKind::Wqa: return "wqa";
                case DenseOpKind::Wkv: return "wkv";
                default: std::abort();
            }
        }
        """,
        encoding="utf-8",
    )
    proc_good, data_good = _run_ast_checker([good], ["AST-6"], tmp_path, "ast6_good.json")
    assert proc_good.returncode == 0, f"Unexpected AST-6 finding: {proc_good.stdout}"
    assert data_good["total_findings"] == 0


def test_native_link_completeness_catches_missing_def_in_ast_and_nm(tmp_path: Path) -> None:
    hdr = tmp_path / "moe_c4_b2_pack.h"
    hdr.write_text(
        """
        #pragma once
        #include <cstdint>
        namespace v41::moe {
            uint8_t select_optimal_b2_base(uint32_t n);
            inline uint8_t inline_helper(uint32_t n) { return static_cast<uint8_t>(n); }
            static uint8_t static_helper(uint32_t n) { return static_cast<uint8_t>(n); }
            template <typename T> T tmpl_helper(T x) { return x; }
        }
        """,
        encoding="utf-8",
    )
    bad_cpp = tmp_path / "moe_c4_b2_pack.cpp"
    bad_cpp.write_text(
        """
        #include "moe_c4_b2_pack.h"
        namespace v41::moe {
            uint8_t unrelated_func() { return 1u; }
        }
        """,
        encoding="utf-8",
    )
    bad_obj = tmp_path / "bad_obj"
    bad_obj.mkdir()
    subprocess.run(
        [str(HOMEBREW_CLANGPP), "-std=c++20", "-c", str(bad_cpp), "-o", str(bad_obj / "moe.o")],
        check=True,
    )

    # 1. nm mode against compiled .o MUST fail closed on select_optimal_b2_base
    json_nm_bad = tmp_path / "link_nm_bad.json"
    proc_nm_bad = subprocess.run(
        [
            sys.executable,
            str(LINK_CHECKER),
            "--headers",
            str(hdr),
            "--obj-dir",
            str(bad_obj),
            "--mode",
            "nm",
            "--json-out",
            str(json_nm_bad),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_nm_bad.returncode == 1, f"Expected missing symbol failure: {proc_nm_bad.stdout}"
    nm_data = json.loads(json_nm_bad.read_text(encoding="utf-8"))
    assert nm_data["total_issues"] == 1
    assert "select_optimal_b2_base" in nm_data["issues"][0]["qualified_name"]

    # 2. AST mode MUST fail closed on select_optimal_b2_base
    proc_ast_bad = subprocess.run(
        [
            sys.executable,
            str(LINK_CHECKER),
            "--headers",
            str(hdr),
            "--sources",
            str(bad_cpp),
            "--mode",
            "ast",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ast_bad.returncode == 1, f"Expected AST missing def failure: {proc_ast_bad.stdout}"
    assert "select_optimal_b2_base" in proc_ast_bad.stdout

    # 3. Adding definition -> both nm & AST modes pass!
    good_cpp = tmp_path / "moe_c4_b2_pack_good.cpp"
    good_cpp.write_text(
        """
        #include "moe_c4_b2_pack.h"
        namespace v41::moe {
            uint8_t select_optimal_b2_base(uint32_t n) { return static_cast<uint8_t>(n & 3u); }
        }
        """,
        encoding="utf-8",
    )
    good_obj = tmp_path / "good_obj"
    good_obj.mkdir()
    subprocess.run(
        [str(HOMEBREW_CLANGPP), "-std=c++20", "-c", str(good_cpp), "-o", str(good_obj / "moe.o")],
        check=True,
    )
    proc_nm_good = subprocess.run(
        [
            sys.executable,
            str(LINK_CHECKER),
            "--headers",
            str(hdr),
            "--obj-dir",
            str(good_obj),
            "--mode",
            "nm",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_nm_good.returncode == 0, f"Unexpected nm link failure: {proc_nm_good.stdout}"

    proc_ast_good = subprocess.run(
        [
            sys.executable,
            str(LINK_CHECKER),
            "--headers",
            str(hdr),
            "--sources",
            str(good_cpp),
            "--mode",
            "ast",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ast_good.returncode == 0, f"Unexpected AST link failure: {proc_ast_good.stdout}"


def test_native_link_completeness_multi_so_and_multi_obj_dir(tmp_path: Path) -> None:
    """Audit #7 DEV-04: repeated --so and --obj-dir flags aggregate across sibling bundles."""
    hdr_a = tmp_path / "mod_a.h"
    hdr_a.write_text(
        "#pragma once\n#include <cstdint>\nnamespace v41 { uint32_t fn_a(uint32_t x); }\n",
        encoding="utf-8",
    )
    hdr_b = tmp_path / "mod_b.h"
    hdr_b.write_text(
        "#pragma once\n#include <cstdint>\nnamespace v41 { uint32_t fn_b(uint32_t x); }\n",
        encoding="utf-8",
    )
    cpp_a = tmp_path / "mod_a.cpp"
    cpp_a.write_text(
        '#include "mod_a.h"\nnamespace v41 { uint32_t fn_a(uint32_t x) { return x + 1u; } }\n',
        encoding="utf-8",
    )
    cpp_b = tmp_path / "mod_b.cpp"
    cpp_b.write_text(
        '#include "mod_b.h"\nnamespace v41 { uint32_t fn_b(uint32_t x) { return x + 2u; } }\n',
        encoding="utf-8",
    )
    obj_a = tmp_path / "obj_a"
    obj_b = tmp_path / "obj_b"
    obj_a.mkdir()
    obj_b.mkdir()
    so_a = tmp_path / "_mod_a.so"
    so_b = tmp_path / "_mod_b.so"
    subprocess.run([str(HOMEBREW_CLANGPP), "-std=c++20", "-c", str(cpp_a), "-o", str(obj_a / "a.o")], check=True)
    subprocess.run([str(HOMEBREW_CLANGPP), "-std=c++20", "-c", str(cpp_b), "-o", str(obj_b / "b.o")], check=True)
    subprocess.run([str(HOMEBREW_CLANGPP), "-std=c++20", "-shared", str(obj_a / "a.o"), "-o", str(so_a)], check=True)
    subprocess.run([str(HOMEBREW_CLANGPP), "-std=c++20", "-shared", str(obj_b / "b.o"), "-o", str(so_b)], check=True)

    # Single --so must fail on sibling header declaration
    proc_single = subprocess.run(
        [
            sys.executable,
            str(LINK_CHECKER),
            "--headers",
            str(hdr_a),
            str(hdr_b),
            "--so",
            str(so_a),
            "--mode",
            "nm",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_single.returncode == 1
    assert "fn_b" in proc_single.stdout

    # Repeated --so aggregates both bundles and passes with 0 issues
    json_multi_so = tmp_path / "multi_so.json"
    proc_multi_so = subprocess.run(
        [
            sys.executable,
            str(LINK_CHECKER),
            "--headers",
            str(hdr_a),
            str(hdr_b),
            "--so",
            str(so_a),
            "--so",
            str(so_b),
            "--mode",
            "nm",
            "--json-out",
            str(json_multi_so),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_multi_so.returncode == 0, f"Multi --so failed: {proc_multi_so.stdout}"
    data_so = json.loads(json_multi_so.read_text(encoding="utf-8"))
    assert data_so["total_issues"] == 0
    assert data_so["meta"]["unresolved_dynamic_count"] == 0
    assert len(data_so["meta"]["so_targets_checked"]) == 2

    # Repeated --obj-dir aggregates both object directories and passes with 0 issues
    proc_multi_obj = subprocess.run(
        [
            sys.executable,
            str(LINK_CHECKER),
            "--headers",
            str(hdr_a),
            str(hdr_b),
            "--obj-dir",
            str(obj_a),
            "--obj-dir",
            str(obj_b),
            "--mode",
            "nm",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_multi_obj.returncode == 0, f"Multi --obj-dir failed: {proc_multi_obj.stdout}"


def test_ast7_silent_64_to_32_narrowing_at_encode_mtl4(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast7.cpp"
    bad.write_text(
        """
        #include <cstdint>
        void encode_p5_idx_mtl4(uint32_t m, uint32_t stride, uint64_t addr) {}
        void caller(uint64_t gpu_addr) {
            encode_p5_idx_mtl4(16u, gpu_addr, 0ULL);
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-7"], tmp_path, "ast7_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-7 failure, got {proc_bad.stdout}"
    assert data_bad["counts_by_rule"]["AST-7"] == 1
    assert "64->32" in data_bad["findings"][0]["message"]
    assert "encode_p5_idx_mtl4" in data_bad["findings"][0]["symbol"]

    good = tmp_path / "good_ast7.cpp"
    good.write_text(
        """
        #include <cstdint>
        void encode_p5_idx_mtl4(uint32_t m, uint32_t stride, uint64_t addr) {}
        void caller(uint64_t gpu_addr) {
            encode_p5_idx_mtl4(16u, static_cast<uint32_t>(gpu_addr), gpu_addr);
        }
        """,
        encoding="utf-8",
    )
    proc_good, data_good = _run_ast_checker([good], ["AST-7"], tmp_path, "ast7_good.json")
    assert proc_good.returncode == 0, f"Unexpected AST-7 finding: {proc_good.stdout}"
    assert data_good["total_findings"] == 0


def test_ast8_pso_init_scratch_alloc_dead_encoder_and_vacuous_nil(tmp_path: Path) -> None:
    # AST-8a + 8b + 8d
    bad_dir = tmp_path / "codecs"
    bad_dir.mkdir()
    bad = bad_dir / "bad_ast8.mm"
    bad.write_text(
        """
        #include <objc/objc.h>
        #include <vector>
        @protocol MTLBuffer
        @end
        @protocol MTLComputePipelineState
        - (void)noop;
        @end
        @interface Enc
        - (void)setComputePipelineState:(id<MTLComputePipelineState>)p;
        @end
        struct ForwardScratchArena {
            id<MTLBuffer> alloc_ok = nil;
            id<MTLBuffer> t0_dead_shortlist = nil;
        };
        struct Disp {
            id<MTLComputePipelineState> pso_init_ok = nil;
            id<MTLComputePipelineState> pso_missing_init = nil;
            void init(id<MTLComputePipelineState> p) { pso_init_ok = p; }
            void run(Enc* enc) {
                [enc setComputePipelineState:pso_init_ok];
                [enc setComputePipelineState:pso_missing_init];
            }
        };
        void encode_unused_codec_mtl4(int x) { (void)x; }
        void fill_and_check(ForwardScratchArena& sc, id<MTLBuffer> buf, id<MTLBuffer> a) {
            sc.alloc_ok = buf;
            std::vector<id<MTLBuffer>> vec;
            if (a != nil) {
                vec.push_back(a);
            }
            for (id<MTLBuffer> b : vec) {
                if (b == nil) {
                    continue;
                }
            }
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-8"], tmp_path, "ast8_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-8 failure, got {proc_bad.stdout}"
    syms = {f["symbol"] for f in data_bad["findings"]}
    assert "PSO::pso_missing_init" in syms, f"Missing AST-8a finding: {syms}"
    assert "ForwardScratchArena::t0_dead_shortlist" in syms, f"Missing AST-8b finding: {syms}"
    assert "dead_encoder::encode_unused_codec_mtl4" in syms, f"Missing AST-8c finding: {syms}"
    assert "vec::b==nil" in syms, f"Missing AST-8d finding: {syms}"
    assert "PSO::pso_init_ok" not in syms
    assert "ForwardScratchArena::alloc_ok" not in syms

    # Positive: PSO initialized, scratch allocated, encoder called from runtime/, no vacuous nil loop
    rt_dir = tmp_path / "runtime"
    rt_dir.mkdir()
    good_enc = bad_dir / "good_enc.mm"
    good_enc.write_text(
        """
        #include <objc/objc.h>
        @protocol MTLBuffer
        @end
        struct ForwardScratchArena {
            id<MTLBuffer> alloc_ok = nil;
        };
        void encode_used_codec_mtl4(int x) { (void)x; }
        void init_sc(ForwardScratchArena& sc, id<MTLBuffer> b) { sc.alloc_ok = b; }
        """,
        encoding="utf-8",
    )
    good_rt = rt_dir / "good_rt.mm"
    good_rt.write_text(
        """
        void encode_used_codec_mtl4(int x);
        void call_it() { encode_used_codec_mtl4(1); }
        """,
        encoding="utf-8",
    )
    proc_good, data_good = _run_ast_checker([good_enc, good_rt], ["AST-8"], tmp_path, "ast8_good.json")
    assert proc_good.returncode == 0, f"Unexpected AST-8 finding: {proc_good.stdout}"
    assert data_good["total_findings"] == 0


def test_ast9_raw_moe_scale_mode_and_maybe_unused_pso(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast9.cpp"
    bad.write_text(
        """
        #include <cstdint>
        struct Layer { uint8_t moe_scale_mode; };
        constexpr uint8_t kMoeScaleB2 = 2u;
        bool bad_check(const Layer& layer) {
            [[maybe_unused]] int pso_dead = 0;
            return layer.moe_scale_mode == kMoeScaleB2;
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-9"], tmp_path, "ast9_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-9 failure, got {proc_bad.stdout}"
    syms = {f["symbol"] for f in data_bad["findings"]}
    assert "bad_check::moe_scale_mode" in syms, f"Missing AST-9a finding: {syms}"
    assert "maybe_unused::pso_dead" in syms, f"Missing AST-9b finding: {syms}"

    good = tmp_path / "good_ast9.cpp"
    good.write_text(
        """
        #include <cstdint>
        struct Layer { uint8_t moe_scale_mode; };
        constexpr uint8_t kMoeScaleB2 = 2u;
        inline uint8_t v41_resolve_layer_moe_scale_mode_w13(const Layer& layer) {
            return (layer.moe_scale_mode == kMoeScaleB2) ? kMoeScaleB2 : 0u;
        }
        bool ok_check(const Layer& layer) {
            return v41_resolve_layer_moe_scale_mode_w13(layer) == kMoeScaleB2;
        }
        """,
        encoding="utf-8",
    )
    proc_good, data_good = _run_ast_checker([good], ["AST-9"], tmp_path, "ast9_good.json")
    assert proc_good.returncode == 0, f"Unexpected AST-9 finding: {proc_good.stdout}"
    assert data_good["total_findings"] == 0


def test_ast10_prefill_active_slots_and_kmaxbatch_p2_data(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast10.cpp"
    bad.write_text(
        """
        #include <cstdint>
        constexpr uint32_t kMaxBatch = 256u;
        struct Pool { uint32_t* slot_data() { return nullptr; } };
        uint32_t bad_fn(Pool& p2_pool, bool is_prefill, const uint32_t* active_slots, uint32_t slot) {
            if (slot >= kMaxBatch) return 0u;
            uint32_t* d = p2_pool.slot_data();
            if (is_prefill) {
                return active_slots[0];
            }
            return d[slot];
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-10"], tmp_path, "ast10_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-10 failure, got {proc_bad.stdout}"
    syms = {f["symbol"] for f in data_bad["findings"]}
    assert "active_slots[]@is_prefill_or_o3b" in syms, f"Missing AST-10a: {syms}"
    assert "bad_fn::>=kMaxBatch" in syms, f"Missing AST-10b: {syms}"

    bad_o3b = tmp_path / "bad_ast10_o3b.cpp"
    bad_o3b.write_text(
        """
        #include <cstdint>
        uint32_t bad_fn(bool use_o3b_fast_verify, const uint32_t* active_slots) {
            if (use_o3b_fast_verify) {
                return active_slots[0];
            }
            return 0u;
        }
        """,
        encoding="utf-8",
    )
    proc_o3b, data_o3b = _run_ast_checker([bad_o3b], ["AST-10"], tmp_path, "ast10_o3b.json")
    assert proc_o3b.returncode == 1
    assert "active_slots[]@is_prefill_or_o3b" in {f["symbol"] for f in data_o3b["findings"]}

    good = tmp_path / "good_ast10.cpp"
    good.write_text(
        """
        #include <cstdint>
        struct Pool { uint32_t max_batch = 64u; uint32_t* slot_data() { return nullptr; } };
        uint32_t good_fn(Pool& p2_pool, bool is_prefill, const uint32_t* active_slots, uint32_t slot) {
            if (slot >= p2_pool.max_batch) return 0u;
            uint32_t* d = p2_pool.slot_data();
            if (is_prefill && active_slots != nullptr) {
                return active_slots[0];
            }
            return d[slot];
        }
        """,
        encoding="utf-8",
    )
    proc_good, data_good = _run_ast_checker([good], ["AST-10"], tmp_path, "ast10_good.json")
    assert proc_good.returncode == 0, f"Unexpected AST-10 finding: {proc_good.stdout}"
    assert data_good["total_findings"] == 0


def test_ast11_void_suppressed_feature_flags(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast11.cpp"
    bad.write_text(
        """
        void run(bool use_q_eng_overlap, bool dv_want, int x) {
            (void)use_q_eng_overlap;
            (void)dv_want;
            (void)x;
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-11"], tmp_path, "ast11_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-11 failure, got {proc_bad.stdout}"
    syms = {f["symbol"] for f in data_bad["findings"]}
    assert "(void)use_q_eng_overlap" in syms
    assert "(void)dv_want" in syms
    assert "(void)x" not in syms

    good = tmp_path / "good_ast11.cpp"
    good.write_text(
        """
        int run(bool use_q_eng_overlap, int x) {
            (void)x;
            return use_q_eng_overlap ? 1 : 0;
        }
        """,
        encoding="utf-8",
    )
    proc_good, data_good = _run_ast_checker([good], ["AST-11"], tmp_path, "ast11_good.json")
    assert proc_good.returncode == 0, f"Unexpected AST-11 finding: {proc_good.stdout}"


def test_ast12_untracked_alloc_gpu_address_without_registration(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast12.cpp"
    bad.write_text(
        """
        #include <cstdint>
        struct Buf { uint64_t gpuAddress = 0; };
        Buf* alloc_shared_untracked(unsigned sz) { (void)sz; return nullptr; }
        uint64_t bad_alloc() {
            Buf* tmp_buf = alloc_shared_untracked(4096u);
            return tmp_buf->gpuAddress;
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-12"], tmp_path, "ast12_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-12 failure, got {proc_bad.stdout}"
    assert "bad_alloc::tmp_buf" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_ast12.cpp"
    good.write_text(
        """
        #include <cstdint>
        #include <vector>
        struct Buf { uint64_t gpuAddress = 0; };
        Buf* alloc_shared_untracked(unsigned sz) { (void)sz; return nullptr; }
        void register_slab_buffers(unsigned set_id, const std::vector<Buf*>& v) { (void)set_id; (void)v; }
        uint64_t good_alloc() {
            Buf* tmp_buf = alloc_shared_untracked(4096u);
            std::vector<Buf*> all_buffers;
            all_buffers.push_back(tmp_buf);
            register_slab_buffers(24u, all_buffers);
            return tmp_buf->gpuAddress;
        }
        """,
        encoding="utf-8",
    )
    proc_good, data_good = _run_ast_checker([good], ["AST-12"], tmp_path, "ast12_good.json")
    assert proc_good.returncode == 0, f"Unexpected AST-12 finding: {proc_good.stdout}"


def test_ast13_overlap_idx_write_and_unchecked_snapshot_memcpy(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast13.cpp"
    bad.write_text(
        """
        #include <cstdint>
        #include <cstring>
        #include <vector>
        struct Snap { std::vector<uint8_t> kv_bytes; };
        struct Abi { uint32_t comp_row_bytes = 288u; };
        void emit_idx_k_pack_68() {}
        void bad_overlap(bool overlap_tx_verify_p5_comp, int pso_verify_merge_staged_idx) {
            if (overlap_tx_verify_p5_comp) {
                emit_idx_k_pack_68();
                (void)pso_verify_merge_staged_idx;
            }
        }
        void bad_restore(const Snap& s, const Abi& abi, void* dst) {
            (void)abi;
            std::memcpy(dst, s.kv_bytes.data(), 288u);
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-13"], tmp_path, "ast13_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-13 failure, got {proc_bad.stdout}"
    syms = {f["symbol"] for f in data_bad["findings"]}
    assert "bad_overlap::emit_idx_k_write" in syms, f"Missing AST-13a: {syms}"
    assert "bad_restore::snapshot_memcpy" in syms, f"Missing AST-13b: {syms}"

    good = tmp_path / "good_ast13.cpp"
    good.write_text(
        """
        #include <cstdint>
        #include <cstring>
        #include <vector>
        struct Snap { std::vector<uint8_t> kv_bytes; };
        struct Abi { uint32_t comp_row_bytes = 288u; };
        void emit_idx_k_pack_68() {}
        void emit_idx_k_write() {}
        void good_overlap(bool overlap_tx_verify_p5_comp, int pso_verify_merge_staged_idx) {
            if (overlap_tx_verify_p5_comp) {
                emit_idx_k_pack_68();
                emit_idx_k_write();
                (void)pso_verify_merge_staged_idx;
            }
        }
        void good_restore(const Snap& s, const Abi& abi, void* dst) {
            if (s.kv_bytes.size() < abi.comp_row_bytes) return;
            std::memcpy(dst, s.kv_bytes.data(), abi.comp_row_bytes);
        }
        """,
        encoding="utf-8",
    )
    proc_good, data_good = _run_ast_checker([good], ["AST-13"], tmp_path, "ast13_good.json")
    assert proc_good.returncode == 0, f"Unexpected AST-13 finding: {proc_good.stdout}"


def test_ast14_compute_to_blit_barrier_kind(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast14.cpp"
    bad.write_text(
        """
        void encode_p2_attn_mtl4() {}
        void emit_device_barrier() {}
        void copy_buffer_chunked_mtl4() {}
        void run_bad() {
            encode_p2_attn_mtl4();
            emit_device_barrier();
            copy_buffer_chunked_mtl4();
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-14"], tmp_path, "ast14_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-14 failure, got {proc_bad.stdout}"
    assert "blit_after_device_barrier::copy_buffer_chunked_mtl4" in {
        f["symbol"] for f in data_bad["findings"]
    }

    good = tmp_path / "good_ast14.cpp"
    good.write_text(
        """
        void encode_p2_attn_mtl4() {}
        void emit_blit_dispatch_barrier() {}
        void copy_buffer_chunked_mtl4() {}
        void run_good() {
            encode_p2_attn_mtl4();
            emit_blit_dispatch_barrier();
            copy_buffer_chunked_mtl4();
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-14"], tmp_path, "ast14_good.json")
    assert proc_good.returncode == 0


def test_ast15_fallthrough_duplicate_dispatch(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast15.cpp"
    bad.write_text(
        """
        void encode_p7_lm_head_mtl4() {}
        void run_bad(bool fast) {
            if (fast) {
                encode_p7_lm_head_mtl4();
            }
            encode_p7_lm_head_mtl4();
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-15"], tmp_path, "ast15_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-15 failure, got {proc_bad.stdout}"
    assert "dup_dispatch::encode_p7_lm_head_mtl4" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_ast15.cpp"
    good.write_text(
        """
        void encode_p7_lm_head_mtl4() {}
        void run_good(bool fast) {
            if (fast) {
                encode_p7_lm_head_mtl4();
                return;
            }
            encode_p7_lm_head_mtl4();
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-15"], tmp_path, "ast15_good.json")
    assert proc_good.returncode == 0


def test_dev05_disconnected_translation_units_in_build_ext(tmp_path: Path) -> None:
    root = tmp_path / "native"
    (root / "runtime").mkdir(parents=True)
    (root / "runtime" / "wired.mm").write_text("void wired() {}\n", encoding="utf-8")
    (root / "runtime" / "ane_metal41_bridge.mm").write_text("void orphan() {}\n", encoding="utf-8")
    (root / "runtime" / "build_ext.py").write_text('mm_sources = [RUNTIME_DIR / "wired.mm"]\n', encoding="utf-8")
    json_out = tmp_path / "dev05.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(LINK_CHECKER),
            "--native-root",
            str(root),
            "--check-disconnected",
            "--mode",
            "ast",
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, f"Expected DEV-05 failure, got {proc.stdout}"
    data = json.loads(json_out.read_text(encoding="utf-8"))
    disc = [i for i in data["issues"] if i["kind"] == "disconnected_translation_unit"]
    assert len(disc) == 1
    assert disc[0]["symbol"] == "ane_metal41_bridge.mm"


def test_ast16_verify_commit_engram_token_map_and_image_mask(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast16.cpp"
    bad.write_text(
        """
        #include <cstdint>
        struct V41VerifyCommitArgs {
            uint64_t token_map_ptr = 0;
            uint32_t token_map_len = 0;
            uint32_t comp_pad_id = 0;
            uint32_t flags = 0;
        };
        struct V41VerifyStageSlotHeader {
            uint32_t token_ids[8] = {};
            uint64_t image_mask_u64 = 0;
        };
        void commit_verify_accepted(V41VerifyStageSlotHeader* dst_hdr) {
            V41VerifyCommitArgs cargs{};
            cargs.flags = 1u;
            V41VerifyStageSlotHeader hdr{};
            hdr.token_ids[0] = 42u;
            *dst_hdr = hdr;
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-16"], tmp_path, "ast16_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-16 failure, got {proc_bad.stdout}"
    syms = {f["symbol"] for f in data_bad["findings"]}
    assert "commit_verify_accepted::cargs" in syms
    assert "commit_verify_accepted::hdr.image_mask_u64" in syms

    good = tmp_path / "good_ast16.cpp"
    good.write_text(
        """
        #include <cstdint>
        struct V41VerifyCommitArgs {
            uint64_t token_map_ptr = 0;
            uint32_t token_map_len = 0;
            uint32_t comp_pad_id = 0;
        };
        struct V41VerifyStageSlotHeader {
            uint32_t token_ids[8] = {};
            uint64_t image_mask_u64 = 0;
        };
        void commit_verify_accepted(V41VerifyStageSlotHeader* dst_hdr) {
            V41VerifyCommitArgs cargs{};
            cargs.token_map_ptr = 0x1000ULL;
            cargs.token_map_len = 8u;
            cargs.comp_pad_id = 1u;
            V41VerifyStageSlotHeader hdr{};
            hdr.token_ids[0] = 42u;
            hdr.image_mask_u64 = 0ULL;
            *dst_hdr = hdr;
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-16"], tmp_path, "ast16_good.json")
    assert proc_good.returncode == 0


def test_ast17_dense_gemv_geometry_and_bcap(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast17.cpp"
    bad.write_text(
        """
        #include <cstdint>
        struct Pso { int p_gemv_n32_8sg_b1 = 1; int p_gemv_n4_4sg_bn = 2; };
        void dispatch_bad(Pso* es, uint32_t B, uint32_t N) {
            int pso = 0;
            uint32_t grid_x = 0, tg_threads = 0;
            if (B <= 4u) {
                pso = es->p_gemv_n4_4sg_bn;
            }
            if (B == 1u) {
                pso = es->p_gemv_n32_8sg_b1;
                grid_x = (N + 31u) / 32u;
                tg_threads = 256u;
            }
            (void)pso; (void)grid_x; (void)tg_threads;
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-17"], tmp_path, "ast17_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-17 failure, got {proc_bad.stdout}"
    syms = {f["symbol"] for f in data_bad["findings"]}
    assert "gemv_bcap::p_gemv_n4_4sg_bn" in syms, f"Missing AST-17 B-cap: {syms}"
    assert "gemv_geom::p_gemv_n32_8sg_b1" in syms, f"Missing AST-17 geom: {syms}"

    good = tmp_path / "good_ast17.cpp"
    good.write_text(
        """
        #include <cstdint>
        struct Pso { int p_gemv_n32_8sg_b1 = 1; int p_gemv_n4_4sg_bn = 2; };
        struct Plan { uint32_t rows_per_tg = 8u; uint32_t tg_threads = 256u; };
        void dispatch_good(Pso* es, const Plan& plan, uint32_t B, uint32_t N) {
            int pso = 0;
            uint32_t grid_x = 0, tg_threads = 0;
            if (B <= 3u) {
                pso = es->p_gemv_n4_4sg_bn;
            }
            if (B == 1u) {
                pso = es->p_gemv_n32_8sg_b1;
                grid_x = (N + plan.rows_per_tg - 1u) / plan.rows_per_tg;
                tg_threads = plan.tg_threads;
            }
            (void)pso; (void)grid_x; (void)tg_threads;
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-17"], tmp_path, "ast17_good.json")
    assert proc_good.returncode == 0


def test_ast18_unchecked_commit_and_signal_q4(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast18.cpp"
    bad.write_text(
        """
        #include <cstdint>
        uint64_t commit_and_signal_q4() { return 0ULL; }
        void wait_ev(uint64_t v) { (void)v; }
        void run_bad() {
            uint64_t ev = commit_and_signal_q4();
            wait_ev(ev);
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-18"], tmp_path, "ast18_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-18 failure, got {proc_bad.stdout}"
    assert "run_bad::commit_and_signal_q4->ev" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_ast18.cpp"
    good.write_text(
        """
        #include <cstdint>
        uint64_t commit_and_signal_q4() { return 0ULL; }
        void wait_ev(uint64_t v) { (void)v; }
        void run_good() {
            uint64_t ev = commit_and_signal_q4();
            if (ev == 0ULL) return;
            wait_ev(ev);
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-18"], tmp_path, "ast18_good.json")
    assert proc_good.returncode == 0


def test_ast19_max_buffer_bind_count_vs_at_index(tmp_path: Path) -> None:
    bad = tmp_path / "dspark_q4_dispatch.mm"
    bad.write_text(
        """
        #include <objc/objc.h>
        @interface Desc
        @property int maxBufferBindCount;
        @end
        @interface Table
        - (void)setAddress:(unsigned long long)a atIndex:(int)i;
        @end
        void setup(Desc* atd, Table* at, unsigned long long a) {
            atd.maxBufferBindCount = 20;
            [at setAddress:a atIndex:20];
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-19"], tmp_path, "ast19_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-19 failure, got {proc_bad.stdout}"
    assert "maxBufferBindCount=20" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "dspark_q4_dispatch_good.mm"
    good.write_text(
        """
        #include <objc/objc.h>
        @interface Desc
        @property int maxBufferBindCount;
        @end
        @interface Table
        - (void)setAddress:(unsigned long long)a atIndex:(int)i;
        @end
        void setup(Desc* atd, Table* at, unsigned long long a) {
            atd.maxBufferBindCount = 31;
            [at setAddress:a atIndex:20];
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-19"], tmp_path, "ast19_good.json")
    assert proc_good.returncode == 0


def test_ast20_safe_addr_writable_output_guard(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast20.mm"
    bad.write_text(
        """
        #include <cstdint>
        @interface Table
        - (void)setAddress:(uint64_t)a atIndex:(int)i;
        @end
        struct Impl { uint64_t safe_addr(uint64_t a) { return a; } };
        void encode_bad(Impl* impl, Table* at, uint32_t flags, uint64_t empty_mask_rows_out_addr) {
            if ((flags & 1u) != 0u && empty_mask_rows_out_addr == 0ULL) {
                return;
            }
            [at setAddress:impl->safe_addr(empty_mask_rows_out_addr) atIndex:19];
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-20"], tmp_path, "ast20_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-20 failure, got {proc_bad.stdout}"
    assert "encode_bad::safe_addr(empty_mask_rows_out_addr)" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_ast20.mm"
    good.write_text(
        """
        #include <cstdint>
        @interface Table
        - (void)setAddress:(uint64_t)a atIndex:(int)i;
        @end
        struct Impl { uint64_t safe_addr(uint64_t a) { return a; } };
        void encode_good(Impl* impl, Table* at, uint64_t empty_mask_rows_out_addr) {
            if (empty_mask_rows_out_addr == 0ULL) return;
            [at setAddress:impl->safe_addr(empty_mask_rows_out_addr) atIndex:19];
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-20"], tmp_path, "ast20_good.json")
    assert proc_good.returncode == 0


def test_ast21_up3_p9_engram_scale_invariant(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast21.cpp"
    bad.write_text(
        """
        #include <cstdint>
        bool upload_from_host_chunked(uint32_t es) {
            if (es < 116u || es > 123u) return false;
            return true;
        }
        bool upload_streaming_slab_from_disk(uint32_t es) {
            (void)es;
            return true;
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-21"], tmp_path, "ast21_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-21 failure, got {proc_bad.stdout}"
    assert "up3_p9_scale_check::upload_streaming_slab_from_disk" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_ast21.cpp"
    good.write_text(
        """
        #include <cstdint>
        bool upload_from_host_chunked(uint32_t es) {
            if (es < 116u || es > 123u) return false;
            return true;
        }
        bool upload_streaming_slab_from_disk(uint32_t es) {
            if (es < 116u || es > 123u) return false;
            return true;
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-21"], tmp_path, "ast21_good.json")
    assert proc_good.returncode == 0


def test_ast22_layer_uses_e2m3_excludes_generic_dense(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast22.cpp"
    bad.write_text(
        """
        enum class DenseOpKind { kWoAActQuant, kGenericDense };
        bool check_bad(bool active, DenseOpKind op) {
            const bool layer_uses_e2m3 = active && (op != DenseOpKind::kWoAActQuant);
            return layer_uses_e2m3;
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-22"], tmp_path, "ast22_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-22 failure, got {proc_bad.stdout}"
    assert "layer_uses_e2m3" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_ast22.cpp"
    good.write_text(
        """
        enum class DenseOpKind { kWoAActQuant, kGenericDense };
        bool check_good(bool active, DenseOpKind op) {
            const bool layer_uses_e2m3 = active && (op != DenseOpKind::kWoAActQuant) && (op != DenseOpKind::kGenericDense);
            return layer_uses_e2m3;
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-22"], tmp_path, "ast22_good.json")
    assert proc_good.returncode == 0


def test_s0040_integrated_forward_engine_completeness(tmp_path: Path) -> None:
    root = tmp_path / "native"
    (root / "runtime").mkdir(parents=True)
    (root / "runtime" / "v41_integrated_forward.h").write_text(
        """
        #pragma once
        namespace v41 {
            class IntegratedForwardEngine {
            public:
                void init_ok();
                void submit_speculative_2deep_serial();
            };
        }
        """,
        encoding="utf-8",
    )
    (root / "runtime" / "v41_integrated_forward.mm").write_text(
        '#include "v41_integrated_forward.h"\nnamespace v41 {\nvoid IntegratedForwardEngine::init_ok() {}\n}\n',
        encoding="utf-8",
    )
    (root / "runtime" / "v41_integrated_model_exec.mm").write_text("", encoding="utf-8")
    json_out = tmp_path / "s0040.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(LINK_CHECKER),
            "--native-root",
            str(root),
            "--headers",
            str(root / "runtime" / "v41_integrated_forward.h"),
            "--sources",
            str(root / "runtime" / "v41_integrated_forward.mm"),
            str(root / "runtime" / "v41_integrated_model_exec.mm"),
            "--check-integrated-engine",
            "--mode",
            "ast",
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    data = json.loads(json_out.read_text(encoding="utf-8"))
    qnames = {i["qualified_name"] for i in data["issues"]}
    assert "v41::IntegratedForwardEngine::submit_speculative_2deep_serial" in qnames
    assert "v41::IntegratedForwardEngine::init_ok" not in qnames


def test_odr1_dual_language_objc_member_in_non_objc_struct(tmp_path: Path) -> None:
    bad_h = tmp_path / "bad_odr.h"
    bad_h.write_text(
        """
        #pragma once
        #include <cstdint>
        struct SlabSnapshot {
            uint32_t n_pages = 0u;
        #ifdef __OBJC__
            void* retained = nullptr;
        #endif
        };
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad_h], ["ODR-1"], tmp_path, "odr1_bad.json")
    assert proc_bad.returncode == 1, f"Expected ODR-1 failure, got {proc_bad.stdout}"
    assert "ODR::SlabSnapshot" in {f["symbol"] for f in data_bad["findings"]}

    good_h = tmp_path / "good_odr.h"
    good_h.write_text(
        """
        #pragma once
        #include <cstdint>
        struct SlabSnapshot {
            uint32_t n_pages = 0u;
        };
        #ifdef __OBJC__
        struct ObjCSlabOwner {
            void* retained = nullptr;
        };
        #endif
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good_h], ["ODR-1"], tmp_path, "odr1_good.json")
    assert proc_good.returncode == 0


def test_ast23_dead_config_struct_field(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast23.cpp"
    bad.write_text(
        """
        #include <cstdint>
        struct StatePoolConfig {
            uint32_t max_slots = 32u;
            uint32_t max_batch = 256u;
        };
        uint32_t init_pool(const StatePoolConfig& cfg) {
            return cfg.max_slots;
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-23"], tmp_path, "ast23_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-23 failure, got {proc_bad.stdout}"
    syms = {f["symbol"] for f in data_bad["findings"]}
    assert "StatePoolConfig::max_batch" in syms
    assert "StatePoolConfig::max_slots" not in syms

    good = tmp_path / "good_ast23.cpp"
    good.write_text(
        """
        #include <cstdint>
        struct StatePoolConfig {
            uint32_t max_slots = 32u;
            uint32_t max_batch = 256u;
        };
        uint32_t init_pool(const StatePoolConfig& cfg) {
            return cfg.max_slots + cfg.max_batch;
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-23"], tmp_path, "ast23_good.json")
    assert proc_good.returncode == 0


def test_ast24_double_find_last_of_slash(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast24.cpp"
    bad.write_text(
        """
        #include <string>
        std::string resolve_bad(const std::string& shader_path) {
            const size_t slash = shader_path.find_last_of('/');
            const std::string shd_dir = shader_path.substr(0, slash);
            const size_t pslash = shd_dir.find_last_of('/');
            return shd_dir.substr(0, pslash);
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-24"], tmp_path, "ast24_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-24 failure, got {proc_bad.stdout}"
    assert "double_find_last_of_slash" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_ast24.cpp"
    good.write_text(
        """
        #include <filesystem>
        #include <string>
        std::string resolve_good(const std::string& shader_path) {
            return std::filesystem::path(shader_path).parent_path().parent_path().string();
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-24"], tmp_path, "ast24_good.json")
    assert proc_good.returncode == 0


def test_ast25_uninit_pso_and_missing_metal_kernel(tmp_path: Path) -> None:
    (tmp_path / "shaders").mkdir()
    (tmp_path / "shaders" / "p3_moe.metal").write_text(
        "kernel void p3_real_kernel() {}\n",
        encoding="utf-8",
    )
    hdr = tmp_path / "moe_dispatch.h"
    hdr.write_text(
        """
        #pragma once
        @protocol MTLComputePipelineState
        @end
        class MoeDisp {
            id<MTLComputePipelineState> pso_real_ = nil;
            id<MTLComputePipelineState> pso_dropped_ = nil;
        };
        """,
        encoding="utf-8",
    )
    bad_mm = tmp_path / "moe_dispatch.mm"
    bad_mm.write_text(
        """
        #include "moe_dispatch.h"
        void init_bad() {
            pso_real_ = make_pso("p3_real_kernel");
            auto x = make_pso("p3_missing_kernel");
            (void)x;
        }
        """,
        encoding="utf-8",
    )
    json_out = tmp_path / "ast25_bad.json"
    proc_bad = subprocess.run(
        [
            sys.executable,
            str(AST_CHECKER),
            "--files",
            str(bad_mm),
            "--native-root",
            str(tmp_path),
            "--rules",
            "AST-25",
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc_bad.returncode == 1, f"Expected AST-25 failure, got {proc_bad.stdout}"
    data_bad = json.loads(json_out.read_text(encoding="utf-8"))
    syms = {f["symbol"] for f in data_bad["findings"]}
    assert "uninit_pso::pso_dropped_" in syms, f"Missing uninit PSO: {syms}"
    assert "missing_kernel::p3_missing_kernel" in syms, f"Missing kernel check: {syms}"
    assert "uninit_pso::pso_real_" not in syms
    assert "missing_kernel::p3_real_kernel" not in syms


def test_ast26_discarded_param_in_encode_method(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast26.cpp"
    bad.write_text(
        """
        void encode_moe_layer(bool mxfp8_y_sorted_waiver, int pad_bk_w, int live_arg) {
            (void)mxfp8_y_sorted_waiver;
            (void)pad_bk_w;
            (void)(live_arg);
        }
        void helper(int ok_unused) {
            (void)ok_unused;
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-26"], tmp_path, "ast26_bad.json")
    assert proc_bad.returncode == 1, f"Expected AST-26 failure, got {proc_bad.stdout}"
    syms = {f["symbol"] for f in data_bad["findings"]}
    assert "encode_moe_layer::(void)mxfp8_y_sorted_waiver" in syms
    assert "encode_moe_layer::(void)pad_bk_w" in syms
    assert "helper::(void)ok_unused" not in syms

    good = tmp_path / "good_ast26.cpp"
    good.write_text(
        """
        int encode_moe_layer(bool mxfp8_y_sorted_waiver, int pad_bk_w) {
            return mxfp8_y_sorted_waiver ? pad_bk_w : 0;
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-26"], tmp_path, "ast26_good.json")
    assert proc_good.returncode == 0


def test_ast27_external_residency_set_reserve_release_pairing(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast27.mm"
    bad.write_text(
        """
        void wire_bad(void* arena) {
            arena->reserve_external_set_slot("dspark");
        }
        """,
        encoding="utf-8",
    )
    json_bad = tmp_path / "ast27_bad.json"
    proc_bad = subprocess.run(
        [sys.executable, str(AST_CHECKER), "--files", str(bad), "--native-root", str(tmp_path), "--rules", "AST-27", "--json-out", str(json_bad)],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc_bad.returncode == 1
    assert "external_set_unreleased::dspark" in {f["symbol"] for f in json.loads(json_bad.read_text())["findings"]}

    good = tmp_path / "good_ast27.mm"
    good.write_text(
        """
        void wire_good(void* arena) {
            arena->reserve_external_set_slot("dspark");
        }
        void close_good(void* arena) {
            arena->release_external_set_slot("dspark");
        }
        """,
        encoding="utf-8",
    )
    proc_good = subprocess.run(
        [sys.executable, str(AST_CHECKER), "--files", str(good), "--native-root", str(tmp_path), "--rules", "AST-27"],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc_good.returncode == 0


def test_ast28_bidirectional_orphan_metal_kernel(tmp_path: Path) -> None:
    (tmp_path / "shaders").mkdir()
    (tmp_path / "shaders" / "p9_dspark.metal").write_text(
        "kernel void p9_used_kernel() {}\nkernel void p9_orphan_kernel() {}\n",
        encoding="utf-8",
    )
    disp = tmp_path / "dspark_disp.mm"
    disp.write_text('const char* k = "p9_used_kernel";\n', encoding="utf-8")
    json_out = tmp_path / "ast28.json"
    proc = subprocess.run(
        [sys.executable, str(AST_CHECKER), "--files", str(disp), "--native-root", str(tmp_path), "--rules", "AST-28", "--json-out", str(json_out)],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc.returncode == 1
    syms = {f["symbol"] for f in json.loads(json_out.read_text())["findings"]}
    assert "orphan_kernel::p9_orphan_kernel" in syms
    assert "orphan_kernel::p9_used_kernel" not in syms


def test_ast29_non_immortal_quarantine_statics(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast29.cpp"
    bad.write_text(
        """
        #include <mutex>
        #include <vector>
        std::mutex& quarantine_mutex() {
            static std::mutex mu;
            return mu;
        }
        std::vector<int>& quarantine_store() {
            static std::vector<int> v;
            return v;
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-29"], tmp_path, "ast29_bad.json")
    assert proc_bad.returncode == 1
    syms = {f["symbol"] for f in data_bad["findings"]}
    assert "quarantine_mutex::static mu" in syms
    assert "quarantine_store::static v" in syms

    good = tmp_path / "good_ast29.cpp"
    good.write_text(
        """
        #include <mutex>
        #include <vector>
        std::mutex& quarantine_mutex() {
            static std::mutex* mu = new std::mutex();
            return *mu;
        }
        std::vector<int>& quarantine_store() {
            static std::vector<int>* v = new std::vector<int>();
            return *v;
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-29"], tmp_path, "ast29_good.json")
    assert proc_good.returncode == 0


def test_ast30_abi_struct_redefinition(tmp_path: Path) -> None:
    (tmp_path / "include").mkdir()
    (tmp_path / "include" / "v41_metal41_abi.h").write_text(
        "struct V41CycleReadout { unsigned a; };\n",
        encoding="utf-8",
    )
    bad = tmp_path / "bad_sub.h"
    bad.write_text("namespace sub { struct V41CycleReadout { unsigned b; }; }\n", encoding="utf-8")
    json_bad = tmp_path / "ast30_bad.json"
    proc_bad = subprocess.run(
        [sys.executable, str(AST_CHECKER), "--files", str(bad), "--native-root", str(tmp_path), "--rules", "AST-30", "--json-out", str(json_bad)],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc_bad.returncode == 1
    assert "abi_redef::V41CycleReadout" in {f["symbol"] for f in json.loads(json_bad.read_text())["findings"]}

    good = tmp_path / "good_sub.h"
    good.write_text('#include "include/v41_metal41_abi.h"\nnamespace sub { using ::V41CycleReadout; }\n', encoding="utf-8")
    proc_good = subprocess.run(
        [sys.executable, str(AST_CHECKER), "--files", str(good), "--native-root", str(tmp_path), "--rules", "AST-30"],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc_good.returncode == 0


def test_ast31_ced_exact_propagation(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast31.cpp"
    bad.write_text(
        """
        void encode_mhc_fused_mtl4(bool flag, bool ced = false) { (void)flag; (void)ced; }
        void run_bad(bool fast, bool ced_exact) {
            if (fast) {
                encode_mhc_fused_mtl4(true, ced_exact);
            } else {
                encode_mhc_fused_mtl4(false);
            }
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-31"], tmp_path, "ast31_bad.json")
    assert proc_bad.returncode == 1
    assert "ced_exact_dropped::encode_mhc_fused_mtl4" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_ast31.cpp"
    good.write_text(
        """
        void encode_mhc_fused_mtl4(bool flag, bool ced = false) { (void)flag; (void)ced; }
        void run_good(bool fast, bool ced_exact) {
            if (fast) {
                encode_mhc_fused_mtl4(true, ced_exact);
            } else {
                encode_mhc_fused_mtl4(false, ced_exact);
            }
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-31"], tmp_path, "ast31_good.json")
    assert proc_good.returncode == 0


def test_build1_shorten_flag_and_u64_discarded_u32_sig(tmp_path: Path) -> None:
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "build_ext.py").write_text('flags = ["-Wall", "-Wextra"]\n', encoding="utf-8")
    bad_mm = tmp_path / "bad_sig.mm"
    bad_mm.write_text(
        """
        #include <cstdint>
        void encode_big(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, uint64_t f, uint32_t gen) {
            (void)a; (void)b; (void)c; (void)d; (void)e; (void)f;
            (void)gen;
        }
        """,
        encoding="utf-8",
    )
    json_bad = tmp_path / "build1_bad.json"
    proc_bad = subprocess.run(
        [sys.executable, str(AST_CHECKER), "--files", str(bad_mm), "--native-root", str(tmp_path), "--rules", "BUILD-1", "--json-out", str(json_bad)],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc_bad.returncode == 1
    syms = {f["symbol"] for f in json.loads(json_bad.read_text())["findings"]}
    assert "build_ext::missing_werror_shorten_64_to_32" in syms
    assert "u64_shift_risk::encode_big(gen)" in syms

    (tmp_path / "runtime" / "build_ext.py").write_text('flags = ["-Wall", "-Werror=shorten-64-to-32"]\n', encoding="utf-8")
    good_mm = tmp_path / "good_sig.mm"
    good_mm.write_text(
        """
        #include <cstdint>
        uint32_t encode_big(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, uint64_t f, uint32_t gen) {
            (void)a; (void)b; (void)c; (void)d; (void)e; (void)f;
            return gen;
        }
        """,
        encoding="utf-8",
    )
    proc_good = subprocess.run(
        [sys.executable, str(AST_CHECKER), "--files", str(good_mm), "--native-root", str(tmp_path), "--rules", "BUILD-1"],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc_good.returncode == 0


def test_ast32_commit_verify_token_map(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast32.cpp"
    bad.write_text(
        """
        #include <cstdint>
        struct V41VerifyCommitArgs { uint64_t token_map_ptr = 0; uint32_t flags = 0; };
        void encode_commit_verify_accepted(const V41VerifyCommitArgs&) {}
        void run_bad() {
            V41VerifyCommitArgs ca{};
            ca.flags = 1u;
            encode_commit_verify_accepted(ca);
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-32"], tmp_path, "ast32_bad.json")
    assert proc_bad.returncode == 1
    assert "run_bad::ca.token_map_ptr" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_ast32.cpp"
    good.write_text(
        """
        #include <cstdint>
        struct V41VerifyCommitArgs { uint64_t token_map_ptr = 0; };
        void encode_commit_verify_accepted(const V41VerifyCommitArgs&) {}
        void run_good() {
            V41VerifyCommitArgs ca{};
            ca.token_map_ptr = 0x1000ULL;
            encode_commit_verify_accepted(ca);
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-32"], tmp_path, "ast32_good.json")
    assert proc_good.returncode == 0


def test_ast33_discarded_bool_encode_return(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast33.cpp"
    bad.write_text(
        """
        bool encode_p7_lm_head_mtl4() { return false; }
        void run_bad() {
            encode_p7_lm_head_mtl4();
        }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-33"], tmp_path, "ast33_bad.json")
    assert proc_bad.returncode == 1
    assert "discarded_bool::encode_p7_lm_head_mtl4" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_ast33.cpp"
    good.write_text(
        """
        bool encode_p7_lm_head_mtl4() { return false; }
        bool run_good() {
            if (!encode_p7_lm_head_mtl4()) return false;
            return true;
        }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-33"], tmp_path, "ast33_good.json")
    assert proc_good.returncode == 0


def test_ast34_non_atomic_grow_lazy_kv_slab(tmp_path: Path) -> None:
    bad = tmp_path / "caller.mm"
    bad.write_text("void f(Pool& p) { p.grow_lazy_kv_slab(1); }\n", encoding="utf-8")
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-34"], tmp_path, "ast34_bad.json")
    assert proc_bad.returncode == 1
    assert "non_atomic::grow_lazy_kv_slab" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "caller_good.mm"
    good.write_text("void f(Pool& p) { p.grow_lazy_kv_slab_with_external_residency(1); }\n", encoding="utf-8")
    proc_good, _ = _run_ast_checker([good], ["AST-34"], tmp_path, "ast34_good.json")
    assert proc_good.returncode == 0


def test_ast35_fd_rule_of_five(tmp_path: Path) -> None:
    bad = tmp_path / "bad_fd.h"
    bad.write_text("struct FileHandle { int data_fd = -1; };\n", encoding="utf-8")
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-35"], tmp_path, "ast35_bad.json")
    assert proc_bad.returncode == 1
    assert "fd_rule_of_five::FileHandle::data_fd" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_fd.h"
    good.write_text(
        "struct FileHandle { int data_fd = -1; ~FileHandle(); FileHandle(const FileHandle&) = delete; };\n",
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-35"], tmp_path, "ast35_good.json")
    assert proc_good.returncode == 0


def test_ast36_u32_align_mask_on_u64(tmp_path: Path) -> None:
    bad = tmp_path / "bad_mask.cpp"
    bad.write_text(
        "#include <cstddef>\nsize_t f(size_t x) { size_t aligned = (x + 15u) & ~(15u); return aligned; }\n",
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-36"], tmp_path, "ast36_bad.json")
    assert proc_bad.returncode == 1
    assert "u32_mask_on_u64::aligned" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_mask.cpp"
    good.write_text(
        "#include <cstddef>\nsize_t f(size_t x) { size_t aligned = (x + 15ULL) & ~size_t(15u); return aligned; }\n",
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-36"], tmp_path, "ast36_good.json")
    assert proc_good.returncode == 0


def test_ast37_unchecked_base_ptr_arith(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast37.h"
    bad.write_text(
        "void* get(auto& x, unsigned off) { return reinterpret_cast<void*>(x.base_cpu() + off); }\n",
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-37"], tmp_path, "ast37_bad.json")
    assert proc_bad.returncode == 1
    assert "null_ptr_arith::base_cpu" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_ast37.h"
    good.write_text(
        "void* get(auto& x, unsigned off) { return x.base_cpu() ? reinterpret_cast<void*>(x.base_cpu() + off) : nullptr; }\n",
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-37"], tmp_path, "ast37_good.json")
    assert proc_good.returncode == 0


def test_ast38_nonatomic_bool_ready_in_impl(tmp_path: Path) -> None:
    bad = tmp_path / "bad_ast38.mm"
    bad.write_text(
        """
        struct Foo::Impl {
            bool ready = false;
        };
        bool Foo::is_ready() const noexcept { return impl_ && impl_->ready; }
        void Foo::close() { if (impl_) impl_->ready = false; }
        """,
        encoding="utf-8",
    )
    proc_bad, data_bad = _run_ast_checker([bad], ["AST-38"], tmp_path, "ast38_bad.json")
    assert proc_bad.returncode == 1
    assert "nonatomic_ready::Foo::Impl::ready" in {f["symbol"] for f in data_bad["findings"]}

    good = tmp_path / "good_ast38.mm"
    good.write_text(
        """
        #include <atomic>
        struct Foo::Impl {
            std::atomic<bool> ready{false};
        };
        bool Foo::is_ready() const noexcept { return impl_ && impl_->ready.load(); }
        void Foo::close() { if (impl_) impl_->ready.store(false); }
        """,
        encoding="utf-8",
    )
    proc_good, _ = _run_ast_checker([good], ["AST-38"], tmp_path, "ast38_good.json")
    assert proc_good.returncode == 0


def test_pass7_link_ctypes_recipe_and_decl(tmp_path: Path) -> None:
    # LINK-CTYPES-1
    (tmp_path / "omlx" / "patches" / "deepseek_v41").mkdir(parents=True)
    (tmp_path / "omlx" / "native" / "deepseek_v41_metal41").mkdir(parents=True)
    (tmp_path / "omlx" / "patches" / "deepseek_v41" / "bridge.py").write_text(
        "lib.v41_ok_fn.restype = None\nlib.v41_missing_fn.restype = None\n",
        encoding="utf-8",
    )
    (tmp_path / "omlx" / "native" / "deepseek_v41_metal41" / "api.mm").write_text(
        'extern "C" void v41_ok_fn() {}\n',
        encoding="utf-8",
    )
    proc_ct = subprocess.run(
        [
            sys.executable, str(LINK_CHECKER),
            "--repo-root", str(tmp_path),
            "--native-root", str(tmp_path / "omlx" / "native" / "deepseek_v41_metal41"),
            "--check-ctypes", "--mode", "ast",
            "--json-out", str(tmp_path / "ct.json"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_ct.returncode == 1
    ct_syms = {i["symbol"] for i in json.loads((tmp_path / "ct.json").read_text())["issues"] if i["kind"] == "LINK-CTYPES-1"}
    assert "v41_missing_fn" in ct_syms
    assert "v41_ok_fn" not in ct_syms

    # LINK-RECIPE-1
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "bad_build.py").write_text(
        'cmd = ["clang++", "-shared", "moe/moe_dispatch.mm", "-o", "out.so"]\n',
        encoding="utf-8",
    )
    proc_rc = subprocess.run(
        [
            sys.executable, str(LINK_CHECKER),
            "--repo-root", str(tmp_path),
            "--native-root", str(tmp_path / "omlx" / "native" / "deepseek_v41_metal41"),
            "--check-recipes", "--mode", "ast",
            "--json-out", str(tmp_path / "rc.json"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_rc.returncode == 1
    rc_issues = [i for i in json.loads((tmp_path / "rc.json").read_text())["issues"] if i["kind"] == "LINK-RECIPE-1"]
    assert len(rc_issues) == 1 and "moe_tb2_pack.cpp" in rc_issues[0]["message"]

    # LINK-DECL-1
    (tmp_path / "omlx" / "native" / "deepseek_v41_metal41" / "foo.h").write_text(
        "class Foo {\npublic:\n    void defined_fn();\n    void missing_fn();\n};\n",
        encoding="utf-8",
    )
    (tmp_path / "omlx" / "native" / "deepseek_v41_metal41" / "foo.mm").write_text(
        "void Foo::defined_fn() {}\n",
        encoding="utf-8",
    )
    proc_hd = subprocess.run(
        [
            sys.executable, str(LINK_CHECKER),
            "--repo-root", str(tmp_path),
            "--native-root", str(tmp_path / "omlx" / "native" / "deepseek_v41_metal41"),
            "--check-header-decls", "--mode", "ast",
            "--json-out", str(tmp_path / "hd.json"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_hd.returncode == 1
    hd_syms = {i["symbol"] for i in json.loads((tmp_path / "hd.json").read_text())["issues"] if i["kind"] == "LINK-DECL-1"}
    assert "Foo::missing_fn" in hd_syms
    assert "Foo::defined_fn" not in hd_syms


def test_pass7_ast39_to_ast43(tmp_path: Path) -> None:
    # AST-39 & AST-43 (ane_hybrid.mm)
    ane_bad = tmp_path / "ane_hybrid.mm"
    ane_bad.write_text(
        """
        void teardown() {
            objc_msgSend(model, @selector(unloadWithQoS:error:), 21, &err);
            remove_ane_staging_directory(dir, entry);
        }
        void eval(id input_obj) {
            id arr = @[ input_obj ];
            (void)arr;
        }
        """,
        encoding="utf-8",
    )
    _, d39 = _run_ast_checker([ane_bad], ["AST-39"], tmp_path, "ast39_bad.json")
    assert len(d39["findings"]) >= 2
    _, d43 = _run_ast_checker([ane_bad], ["AST-43"], tmp_path, "ast43_bad.json")
    assert "mrc_array_nil::input_obj" in {f["symbol"] for f in d43["findings"]}

    # AST-40 (decode_attn_dispatch.mm)
    da_bad = tmp_path / "decode_attn_dispatch.mm"
    da_bad.write_text(
        "void run(int B, Pool* pool) {\n    if (B > kMaxBatch) return;\n    auto p = pool->buf;\n}\n",
        encoding="utf-8",
    )
    _, d40 = _run_ast_checker([da_bad], ["AST-40"], tmp_path, "ast40_bad.json")
    assert "decode_attn::missing_max_slots_guard" in {f["symbol"] for f in d40["findings"]}

    # AST-41 (.max_batch = kMaxBatch)
    a41_bad = tmp_path / "exec41.mm"
    a41_bad.write_text("void f() { V41Args a; a.max_batch = kMaxBatch; }\n", encoding="utf-8")
    _, d41 = _run_ast_checker([a41_bad], ["AST-41"], tmp_path, "ast41_bad.json")
    assert "args_max_batch::kMaxBatch" in {f["symbol"] for f in d41["findings"]}

    # AST-42 ((void)use_*;)
    a42_bad = tmp_path / "v41_integrated_model_exec.mm"
    a42_bad.write_text("void f(bool use_q_eng_overlap) { (void)use_q_eng_overlap; }\n", encoding="utf-8")
    _, d42 = _run_ast_checker([a42_bad], ["AST-42"], tmp_path, "ast42_bad.json")
    assert "void_use::use_q_eng_overlap" in {f["symbol"] for f in d42["findings"]}



# ---------------------------------------------------------------------------
# Pass 8: AST-44..AST-54 & MERGE-CLOBBER-1
# ---------------------------------------------------------------------------


def _run_ast(files: list[Path], rule: str) -> tuple[int, dict]:
    out_dir = files[0].parent
    proc, data = _run_ast_checker(files, [rule], out_dir, f"{rule}_{len(list(out_dir.glob('*.json')))}.json")
    return proc.returncode, data


def test_ast44_forward_scratch_liveness(tmp_path: Path) -> None:
    hdr = tmp_path / "v41_integrated_forward_impl.h"
    exec_mm = tmp_path / "v41_integrated_model_exec.mm"
    sd_mm = tmp_path / "step_dispatcher.mm"

    hdr.write_text(
        "struct ForwardScratchArena {\n"
        "    id<MTLBuffer> t0_qa_i8 = nil;\n"
        "    id<MTLBuffer> live_buf = nil;\n"
        "};\n",
        encoding="utf-8",
    )
    sd_mm.write_text(
        'void build() { add("t0_qa_i8", 128); add("live_buf", 128); }\n',
        encoding="utf-8",
    )
    exec_mm.write_text(
        "bool ensure_forward_scratch_impl(ForwardScratchArena& ns) {\n"
        "    ns.live_buf = mk(128);\n"
        "    return true;\n"
        "}\n"
        "void run(ForwardScratchArena& sc) {\n"
        "    auto a = sc.t0_qa_i8.gpuAddress;\n"
        "    auto b = sc.live_buf.gpuAddress;\n"
        "    (void)a; (void)b;\n"
        "}\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([hdr, exec_mm, sd_mm], "AST-44")
    assert rc == 1
    syms = {f["symbol"] for f in data["findings"]}
    assert "scratch_field_unallocated::t0_qa_i8" in syms
    assert "scratch_field_unallocated::live_buf" not in syms

    # Fix: allocate t0_qa_i8 in ensure_forward_scratch_impl
    exec_mm.write_text(
        "bool ensure_forward_scratch_impl(ForwardScratchArena& ns) {\n"
        "    ns.live_buf = mk(128);\n"
        "    ns.t0_qa_i8 = mk(128);\n"
        "    return true;\n"
        "}\n"
        "void run(ForwardScratchArena& sc) {\n"
        "    auto a = sc.t0_qa_i8.gpuAddress;\n"
        "    auto b = sc.live_buf.gpuAddress;\n"
        "    (void)a; (void)b;\n"
        "}\n",
        encoding="utf-8",
    )
    rc_ok, data_ok = _run_ast([hdr, exec_mm, sd_mm], "AST-44")
    assert rc_ok == 0 and data_ok["total_findings"] == 0


def test_ast45_external_residency_leak(tmp_path: Path) -> None:
    bad = tmp_path / "leaky.mm"
    bad.write_text(
        "void f(Arena& arena, id rs) {\n"
        "    if (!arena.reserve_external_set_slot(rs, 4096, true, err)) return;\n"
        "}\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([bad], "AST-45")
    assert rc == 1
    assert any(f["rule"] == "AST-45" for f in data["findings"])

    good = tmp_path / "raii.mm"
    good.write_text(
        "void f(Arena& arena, id rs) {\n"
        "    if (!arena.reserve_external_set_slot(rs, 4096, true, err)) return;\n"
        "    ExternalSetLease lease(&arena, rs, 4096);\n"
        "}\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([good], "AST-45")
    assert rc_ok == 0


def test_ast46_residency_set_count_bound(tmp_path: Path) -> None:
    bad = tmp_path / "unbounded.mm"
    bad.write_text(
        "void attach(id q, std::vector<id>& sets) {\n"
        "    [q addResidencySets:sets.data() count:sets.size()];\n"
        "}\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([bad], "AST-46")
    assert rc == 1
    assert any(f["rule"] == "AST-46" for f in data["findings"])

    good = tmp_path / "bounded.mm"
    good.write_text(
        "void attach(id q, std::vector<id>& sets) {\n"
        "    if (sets.size() > kMaxResidencySets) return;\n"
        "    [q addResidencySets:sets.data() count:sets.size()];\n"
        "}\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([good], "AST-46")
    assert rc_ok == 0


def test_ast47_benchmark_unchecked_vector_access(tmp_path: Path) -> None:
    bad = tmp_path / "bench_bad.mm"
    bad.write_text(
        "double benchmark_foo(int iters) {\n"
        "    std::vector<double> samples;\n"
        "    return samples.front();\n"
        "}\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([bad], "AST-47")
    assert rc == 1
    assert any("samples.front" in f["symbol"] for f in data["findings"])

    good = tmp_path / "bench_good.mm"
    good.write_text(
        "double benchmark_foo(int iters) {\n"
        "    if (iters == 0) return 0.0;\n"
        "    std::vector<double> samples;\n"
        "    if (samples.empty()) return 0.0;\n"
        "    return samples.front();\n"
        "}\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([good], "AST-47")
    assert rc_ok == 0


def test_ast48_void_chunk_cap_silencers(tmp_path: Path) -> None:
    bad = tmp_path / "void_chunk.mm"
    bad.write_text(
        "void f(uint64_t params_chunk0_gpu_addr, uint32_t max_b_pad) {\n"
        "    (void)params_chunk0_gpu_addr;\n"
        "    (void)max_b_pad;\n"
        "}\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([bad], "AST-48")
    assert rc == 1
    syms = {f["symbol"] for f in data["findings"]}
    assert "void_chunk_cap::params_chunk0_gpu_addr" in syms
    assert "void_chunk_cap::max_b_pad" in syms

    good = tmp_path / "no_void.mm"
    good.write_text(
        "uint64_t f(uint64_t params_chunk0_gpu_addr) { return params_chunk0_gpu_addr; }\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([good], "AST-48")
    assert rc_ok == 0


def test_ast49_nanobind_gil_release(tmp_path: Path) -> None:
    ane_dir = tmp_path / "ane"
    ane_dir.mkdir()
    (ane_dir / "impl.mm").write_text(
        "int do_ane(int x) {\n"
        "    x.eval();\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    bindings = tmp_path / "bindings.cpp"
    bindings.write_text(
        "NB_MODULE(_ext, m) {\n"
        '    m.def("do_ane", &ns::do_ane, "x"_a);\n'
        "}\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([bindings], "AST-49")
    assert rc == 1
    assert any("nanobind_missing_gil_release::do_ane" == f["symbol"] for f in data["findings"])

    bindings.write_text(
        "NB_MODULE(_ext, m) {\n"
        '    m.def("do_ane", &ns::do_ane, "x"_a, nb::call_guard<nb::gil_scoped_release>());\n'
        "}\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([bindings], "AST-49")
    assert rc_ok == 0


def test_ast50_dead_forward_step_request_field(tmp_path: Path) -> None:
    ext_mm = tmp_path / "v41_metal41_ext.mm"
    exec_mm = tmp_path / "v41_integrated_model_exec.mm"
    ext_mm.write_text(
        "void call() {\n"
        "    ForwardStepRequest req{};\n"
        "    req.return_hidden_on_skip_logits = false;\n"
        "    req.live_flag = true;\n"
        "}\n",
        encoding="utf-8",
    )
    exec_mm.write_text(
        "void run(const ForwardStepRequest& req) {\n"
        "    if (req.live_flag) {}\n"
        "}\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([ext_mm, exec_mm], "AST-50")
    assert rc == 1
    syms = {f["symbol"] for f in data["findings"]}
    assert "dead_request_field::ForwardStepRequest.return_hidden_on_skip_logits" in syms
    assert "dead_request_field::ForwardStepRequest.live_flag" not in syms

    exec_mm.write_text(
        "void run(const ForwardStepRequest& req) {\n"
        "    if (req.live_flag && req.return_hidden_on_skip_logits) {}\n"
        "}\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([ext_mm, exec_mm], "AST-50")
    assert rc_ok == 0


def test_ast51_bare_mtl4_commit_no_options(tmp_path: Path) -> None:
    bad = tmp_path / "bare.mm"
    bad.write_text("void f(id q, id* cbs) { [q commit:cbs count:1]; }\n", encoding="utf-8")
    rc, data = _run_ast([bad], "AST-51")
    assert rc == 1
    assert any(f["rule"] == "AST-51" for f in data["findings"])

    good = tmp_path / "opts.mm"
    good.write_text("void f(id q, id* cbs, id co) { [q commit:cbs count:1 options:co]; }\n", encoding="utf-8")
    rc_ok, _ = _run_ast([good], "AST-51")
    assert rc_ok == 0


def test_ast52_shared_event_single_queue(tmp_path: Path) -> None:
    bad = tmp_path / "race.mm"
    bad.write_text("void f(id bench_q, Impl* impl_) { [bench_q signalEvent:impl_->shared_event value:1]; }\n", encoding="utf-8")
    rc, data = _run_ast([bad], "AST-52")
    assert rc == 1
    assert any("bench_q" in f["symbol"] for f in data["findings"])

    good = tmp_path / "owned.mm"
    good.write_text("void f(Impl* impl_) { [impl_->queue4 signalEvent:impl_->shared_event value:1]; }\n", encoding="utf-8")
    rc_ok, _ = _run_ast([good], "AST-52")
    assert rc_ok == 0


def test_ast53_raw_hardware_concurrency(tmp_path: Path) -> None:
    bad = tmp_path / "pack.cpp"
    bad.write_text("int n() { return std::thread::hardware_concurrency(); }\n", encoding="utf-8")
    rc, data = _run_ast([bad], "AST-53")
    assert rc == 1
    assert any(f["rule"] == "AST-53" for f in data["findings"])

    good = tmp_path / "v41_pack_threads.h"
    good.write_text("int n() { return std::thread::hardware_concurrency(); }\n", encoding="utf-8")
    rc_ok, _ = _run_ast([good], "AST-53")
    assert rc_ok == 0


def test_ast54_dead_encode_mtl4_wrappers(tmp_path: Path) -> None:
    disp = tmp_path / "disp.mm"
    caller = tmp_path / "exec.mm"
    disp.write_text(
        "void encode_dead_op_mtl4(int x) {}\n"
        "void encode_live_op_mtl4(int x) {}\n",
        encoding="utf-8",
    )
    caller.write_text("void run() { encode_live_op_mtl4(1); }\n", encoding="utf-8")
    rc, data = _run_ast([disp, caller], "AST-54")
    assert rc == 1
    syms = {f["symbol"] for f in data["findings"]}
    assert "dead_encode_mtl4::encode_dead_op_mtl4" in syms
    assert "dead_encode_mtl4::encode_live_op_mtl4" not in syms

    caller.write_text(
        "void run() { encode_live_op_mtl4(1); encode_dead_op_mtl4(2); }\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([disp, caller], "AST-54")
    assert rc_ok == 0


def test_merge_clobber_detector(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        res = subprocess.run(
            ["git", "-C", str(tmp_path), *args],
            check=True,
            text=True,
            capture_output=True,
        )
        return res.stdout.strip()

    git("init", "-b", "main")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")

    pkg = tmp_path / "omlx"
    pkg.mkdir()
    mod = pkg / "mod.py"
    mod.write_text("def base():\n    return 0\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "base")
    base_sha = git("rev-parse", "HEAD")

    # Branch B adds feature_b()
    git("checkout", "-b", "branch-b")
    mod.write_text("def base():\n    return 0\n\ndef feature_b():\n    return 2\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "add feature_b")

    # Branch main adds feature_a()
    git("checkout", "main")
    mod.write_text("def base():\n    return 0\n\ndef feature_a():\n    return 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "add feature_a")

    # Bad merge: takes main verbatim (-s ours), silently dropping feature_b()!
    git("merge", "--no-ff", "-s", "ours", "branch-b", "-m", "clobber merge")
    checker = REPO_ROOT / "ci" / "check_merge_clobbers.py"
    json_out = tmp_path / "clobber.json"
    res = subprocess.run(
        [
            sys.executable,
            str(checker),
            "--repo-root", str(tmp_path),
            "--rev-range", f"{base_sha}..HEAD",
            "--json-out", str(json_out),
        ],
        text=True,
        capture_output=True,
    )
    assert res.returncode == 1, res.stdout + res.stderr
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["total_findings"] == 1
    assert data["findings"][0]["file"] == "omlx/mod.py"
    assert "feature_b" in data["findings"][0]["missing_in_head_symbols"]

    # Negative check: a proper merge combining both sides is clean!
    git("reset", "--hard", "HEAD~1")
    subprocess.run(
        ["git", "-C", str(tmp_path), "merge", "--no-ff", "--no-commit", "branch-b"],
        check=False,
        text=True,
        capture_output=True,
    )
    mod.write_text(
        "def base():\n    return 0\n\ndef feature_a():\n    return 1\n\ndef feature_b():\n    return 2\n",
        encoding="utf-8",
    )
    git("add", ".")
    git("commit", "-m", "proper merge")
    res_ok = subprocess.run(
        [
            sys.executable,
            str(checker),
            "--repo-root", str(tmp_path),
            "--rev-range", f"{base_sha}..HEAD",
        ],
        text=True,
        capture_output=True,
    )
    assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr



# ---------------------------------------------------------------------------
# Pass 9: AST-55..AST-61
# ---------------------------------------------------------------------------


def test_ast55_tb3_engram_predicate_drift(tmp_path: Path) -> None:
    exec_mm = tmp_path / "v41_integrated_model_exec.mm"
    exec_mm.write_text(
        "void f(bool use_in_cb_ram_ecf4, bool use_in_cb_tb3_engram) {\n"
        "    int x = 0;\n"
        "    int y = 1;\n"
        "    (void)x; (void)y;\n"
        "    if (use_in_cb_ram_ecf4) {\n"
        "        stage_engram();\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([exec_mm], "AST-55")
    assert rc == 1
    assert any(f["rule"] == "AST-55" for f in data["findings"])

    exec_mm.write_text(
        "void f(bool use_in_cb_ram_ecf4, bool use_in_cb_tb3_engram) {\n"
        "    if (use_in_cb_ram_ecf4 || use_in_cb_tb3_engram) {\n"
        "        stage_engram();\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([exec_mm], "AST-55")
    assert rc_ok == 0


def test_ast56_runtime_max_slots_vs_kmaxbatch(tmp_path: Path) -> None:
    bad = tmp_path / "idx.mm"
    bad.write_text(
        "void f(uint32_t slot_id, Pool& p2_pool) {\n"
        "    if (slot_id >= kMaxBatch) return;\n"
        "    auto* p = p2_pool.slot_pos_data();\n"
        "    (void)p;\n"
        "}\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([bad], "AST-56")
    assert rc == 1
    assert any(f["rule"] == "AST-56" for f in data["findings"])

    good = tmp_path / "idx_ok.mm"
    good.write_text(
        "void f(uint32_t slot_id, Pool& p2_pool) {\n"
        "    if (slot_id >= p2_pool.max_slots()) return;\n"
        "    auto* p = p2_pool.slot_pos_data();\n"
        "    (void)p;\n"
        "}\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([good], "AST-56")
    assert rc_ok == 0


def test_ast57_non_transactional_kv_grow(tmp_path: Path) -> None:
    bad = tmp_path / "v41_integrated_model_exec.mm"
    bad.write_text("void f(Pool& p) { p.grow_lazy_kv_slab(1); }\n", encoding="utf-8")
    rc, data = _run_ast([bad], "AST-57")
    assert rc == 1
    assert any(f["rule"] == "AST-57" for f in data["findings"])

    bad.write_text("void f(Pool& p) { p.grow_lazy_kv_slab_with_external_residency(1); }\n", encoding="utf-8")
    rc_ok, _ = _run_ast([bad], "AST-57")
    assert rc_ok == 0


def test_ast58_dead_void_pillar_discard(tmp_path: Path) -> None:
    bad = tmp_path / "pack.cpp"
    bad.write_text(
        "void f(bool dv_want) { (void)dv_want; }\n"
        "bool build_layer_dualview_slab(int x) { return x > 0; }\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([bad], "AST-58")
    assert rc == 1
    syms = {f["symbol"] for f in data["findings"]}
    assert "dead_void_pillar::dv_want" in syms
    assert "zero_caller_pillar::build_layer_dualview_slab" in syms

    good = tmp_path / "pack_ok.cpp"
    good.write_text(
        "bool build_layer_dualview_slab(int x) { return x > 0; }\n"
        "bool use_it(bool dv_want) { return dv_want && build_layer_dualview_slab(1); }\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([good], "AST-58")
    assert rc_ok == 0


def test_ast59_pending_zero_commit_leak(tmp_path: Path) -> None:
    exec_mm = tmp_path / "v41_integrated_model_exec.mm"
    exec_mm.write_text(
        "void forward_step_inner() {\n"
        "    take_pending_zero_pages_batch(16, 0, ids);\n"
        "    rollback_guard.committed = true;\n"
        "}\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([exec_mm], "AST-59")
    assert rc == 1
    assert any(f["rule"] == "AST-59" for f in data["findings"])

    exec_mm.write_text(
        "void forward_step_inner() {\n"
        "    take_pending_zero_pages_batch(16, 0, ids);\n"
        "    mark_zero_batch_in_flight(ids, ev);\n"
        "    rollback_guard.committed = true;\n"
        "}\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([exec_mm], "AST-59")
    assert rc_ok == 0


def test_ast60_pso_count_drift_and_resolve_mode(tmp_path: Path) -> None:
    idx_mm = tmp_path / "indexer_w0p1v2_dispatch.mm"
    idx_mm.write_text(
        "bool init() {\n"
        '    pso_a_ = compile_pso(c, lib, @"k_a", nil, err);\n'
        "    if (!pso_a_) return false;\n"
        "    return true;\n"
        "}\n",
        encoding="utf-8",
    )
    moe_mm = tmp_path / "moe_dispatch.mm"
    moe_mm.write_text(
        "int resolve_mode_single(uint8_t mode_val) {\n"
        "    if (mode_val == kModeA || mode_val == kModeB) return 1;\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([idx_mm, moe_mm], "AST-60")
    assert rc == 1
    syms = {f["symbol"] for f in data["findings"]}
    assert "pso_count_drift::pso_a_" in syms
    assert "resolve_mode_alias::ret_1" in syms

    idx_mm.write_text(
        "bool init() {\n"
        '    pso_a_ = compile_pso(c, lib, @"k_a", nil, err);\n'
        "    if (!pso_a_) return false;\n"
        "    ++count;\n"
        "    return true;\n"
        "}\n",
        encoding="utf-8",
    )
    moe_mm.write_text(
        "int resolve_mode_single(uint8_t mode_val) {\n"
        "    if (mode_val == kModeA) return 1;\n"
        "    if (mode_val == kModeB) return 3;\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([idx_mm, moe_mm], "AST-60")
    assert rc_ok == 0


def test_ast61_inline_metal_tg_sram_bounds(tmp_path: Path) -> None:
    bad_py = tmp_path / "k_bad.py"
    bad_py.write_text(
        'SRC = """\n'
        "threadgroup float big_arr[9000];\n"
        "threadgroup float med_arr[5000];\n"
        '"""\n',
        encoding="utf-8",
    )
    rc, data = _run_ast([bad_py], "AST-61")
    assert rc == 1
    by_sym = {f["symbol"]: f["severity"] for f in data["findings"]}
    assert by_sym.get("tg_sram_bound::big_arr::36000B") == "error"
    assert by_sym.get("tg_sram_bound::med_arr::20000B") == "warning"

    good_py = tmp_path / "k_ok.py"
    good_py.write_text(
        'SRC = """\n'
        "threadgroup bfloat16_t k_bf[64][128];\n"
        '"""\n',
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([good_py], "AST-61")
    assert rc_ok == 0



# ---------------------------------------------------------------------------
# Pass 9 Addendum: AST-62..AST-64
# ---------------------------------------------------------------------------


def test_ast62_orphan_native_helper_header(tmp_path: Path) -> None:
    orphan = tmp_path / "admission_limit.hpp"
    orphan.write_text("#pragma once\nint limit() { return 1; }\n", encoding="utf-8")
    used = tmp_path / "used.hpp"
    used.write_text("#pragma once\nint ok() { return 1; }\n", encoding="utf-8")
    src = tmp_path / "prod.mm"
    src.write_text('#include "used.hpp"\nint main_fn() { return ok(); }\n', encoding="utf-8")

    rc, data = _run_ast([orphan, used, src], "AST-62")
    assert rc == 1
    syms = {f["symbol"] for f in data["findings"]}
    assert "orphan_helper_header::admission_limit.hpp" in syms
    assert "orphan_helper_header::used.hpp" not in syms


def test_ast63_dead_statepool_recovery_method(tmp_path: Path) -> None:
    hdr = tmp_path / "state_pool.h"
    hdr.write_text(
        "class StatePoolManager {\n"
        "public:\n"
        "    void reset_splitk_head_done_tail() noexcept;\n"
        "    void reset_slot(int id);\n"
        "};\n",
        encoding="utf-8",
    )
    rt = tmp_path / "exec.mm"
    rt.write_text("void f(StatePoolManager& p) { p.reset_slot(0); }\n", encoding="utf-8")
    rc, data = _run_ast([hdr, rt], "AST-63")
    assert rc == 1
    syms = {f["symbol"] for f in data["findings"]}
    assert "dead_statepool_recovery::reset_splitk_head_done_tail" in syms
    assert "dead_statepool_recovery::reset_slot" not in syms


def test_ast64_free_kv_pages_fsm_incomplete(tmp_path: Path) -> None:
    sp = tmp_path / "state_pool.mm"
    sp.write_text(
        "uint32_t StatePoolManager::free_kv_pages_count() const noexcept {\n"
        "    return static_cast<uint32_t>(impl_->kv_free_list.size());\n"
        "}\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([sp], "AST-64")
    assert rc == 1
    assert any(f["rule"] == "AST-64" for f in data["findings"])

    sp.write_text(
        "uint32_t StatePoolManager::free_kv_pages_count() const noexcept {\n"
        "    return static_cast<uint32_t>(impl_->kv_free_list.size() + impl_->dirty_free_list.size() + "
        "impl_->pending_zero_pages.size() + impl_->zero_in_flight_pages_count);\n"
        "}\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([sp], "AST-64")
    assert rc_ok == 0



# ---------------------------------------------------------------------------
# Pass 9 Addendum 2: AST-65..AST-67
# ---------------------------------------------------------------------------


def test_ast65_narrowing_lrintf_overflow(tmp_path: Path) -> None:
    bad = tmp_path / "quant.cpp"
    bad.write_text(
        "int f(float x) { return static_cast<int>(std::lrintf(x)); }\n"
        "int g(float x) { return (int)std::lrintf(x); }\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([bad], "AST-65")
    assert rc == 1
    assert len(data["findings"]) == 2

    good = tmp_path / "quant_ok.cpp"
    good.write_text("long f(float x) { return std::lrintf(x); }\n", encoding="utf-8")
    rc_ok, _ = _run_ast([good], "AST-65")
    assert rc_ok == 0


def test_ast66_unchecked_dspark_encode_return(tmp_path: Path) -> None:
    bad = tmp_path / "exec.mm"
    bad.write_text("void f(Disp& d) { d.encode_draft_head_foo(1); }\n", encoding="utf-8")
    rc, data = _run_ast([bad], "AST-66")
    assert rc == 1
    assert any("encode_draft_head_foo" in f["symbol"] for f in data["findings"])

    good = tmp_path / "exec_ok.mm"
    good.write_text("bool f(Disp& d) { if (!d.encode_draft_head_foo(1)) return false; return true; }\n", encoding="utf-8")
    rc_ok, _ = _run_ast([good], "AST-66")
    assert rc_ok == 0


def test_ast67_mxfp8_exact_pack_nan_guard(tmp_path: Path) -> None:
    bad = tmp_path / "dspark_pack.cpp"
    bad.write_text(
        "bool pack_bf16_woa_to_2d_mxfp8_exact(float v) { uint8_t code = 0x7Fu; return code != 0; }\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([bad], "AST-67")
    assert rc == 1
    assert any("mxfp8_exact_nan_guard::pack_bf16_woa_to_2d_mxfp8_exact" == f["symbol"] for f in data["findings"])

    good = tmp_path / "dspark_pack_ok.cpp"
    good.write_text(
        "bool pack_bf16_woa_to_2d_mxfp8_exact(float v) {\n"
        "    if (std::isnan(v)) return false;\n"
        "    uint8_t code = 0;\n"
        "    if ((code & 0x7Fu) == 0x7Fu) return false;\n"
        "    return true;\n"
        "}\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([good], "AST-67")
    assert rc_ok == 0



# ---------------------------------------------------------------------------
# Pass 10: AST-68 & AST-69
# ---------------------------------------------------------------------------


def test_ast68_mlx_contiguity_before_eval_and_0d_stride(tmp_path: Path) -> None:
    bad = tmp_path / "mlx_bad.cpp"
    bad.write_text(
        "bool row_contiguous(const array& arr) {\n"
        "    return arr.flags().row_contiguous && arr.strides(-1) == 1;\n"
        "}\n"
        "void run(const array& x) {\n"
        "    if (!row_contiguous(x)) return;\n"
        "    array input = x;\n"
        "    input.eval();\n"
        "}\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([bad], "AST-68")
    assert rc == 1
    syms = {f["symbol"] for f in data["findings"]}
    assert "mlx_0d_unguarded::strides(-1)::arr" in syms
    assert "mlx_contig_before_eval::x" in syms

    good = tmp_path / "mlx_good.cpp"
    good.write_text(
        "bool row_contiguous(const array& arr) {\n"
        "    if (arr.ndim() == 0) return true;\n"
        "    return arr.flags().row_contiguous && arr.strides(-1) == 1;\n"
        "}\n"
        "void run(const array& x) {\n"
        "    array input = x;\n"
        "    input.eval();\n"
        "    if (input.ndim() > 0 && !row_contiguous(input)) return;\n"
        "}\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([good], "AST-68")
    assert rc_ok == 0


def test_ast69_direct_node_q_bypass(tmp_path: Path) -> None:
    bad = tmp_path / "batch_generator.py"
    bad.write_text(
        "def f(plan):\n"
        "    if plan.node_q is not None:\n"
        "        return plan.node_q[0]\n",
        encoding="utf-8",
    )
    rc, data = _run_ast([bad], "AST-69")
    assert rc == 1
    assert any(f["rule"] == "AST-69" for f in data["findings"])

    good = tmp_path / "batch_generator_ok.py"
    good.write_text(
        "def f(plan):\n"
        "    nq = ensure_plan_node_q(plan)\n"
        "    return nq\n",
        encoding="utf-8",
    )
    rc_ok, _ = _run_ast([good], "AST-69")
    assert rc_ok == 0


def test_up6_p8_partial_kv_row0_stride_contract() -> None:
    """Audit #6 DEV-05: Assert UP6-P8 row-0 partial_kv/gate stride agreement across host & shaders."""
    import re

    m41 = Path(__file__).resolve().parents[1] / "omlx" / "native" / "deepseek_v41_metal41"
    state_pool_h = (m41 / "statepool" / "state_pool.h").read_text(encoding="utf-8")
    p1 = (m41 / "shaders" / "p1_barriers_common.metal").read_text(encoding="utf-8")
    p2 = (m41 / "shaders" / "p2_decode_attn_bk64.metal").read_text(encoding="utf-8")
    p8 = (m41 / "shaders" / "p8_mhc_gate_w0p3v2.metal").read_text(encoding="utf-8")

    # 1. Canonical host formula: (slot_id * kNumRatio2SrcLayers + ratio2_idx) * kHeadDim (NO * 2u)
    assert "static_cast<size_t>(slot_id) * static_cast<size_t>(kNumRatio2SrcLayers) + static_cast<size_t>(ratio2_idx)" in state_pool_h
    assert "kNumRatio2SrcLayers) * 2" not in state_pool_h

    # 2. p1_barriers_common.metal: COW copy & tree_compress_r2 use kNumRatio2SrcLayers * kHeadDim (NO * 2u)
    assert "const uint32_t part_floats = kNumRatio2SrcLayers * kHeadDim;" in p1
    assert "kNumRatio2SrcLayers * 2u * kHeadDim" not in p1
    assert "(uint64_t(slot) * uint64_t(kNumRatio2SrcLayers) + uint64_t(a.ratio2_idx)) * uint64_t(kHeadDim)" in p1

    # 3. p2_decode_attn_bk64.metal: decode compressor & verify commit use row-0 stride (NO * 2u)
    assert "((size_t)slot_id * (size_t)kNumRatio2SrcLayers + (size_t)a.ratio2_idx) * (size_t)kHeadDim + (size_t)d" in p2
    assert "((size_t)slot_id * (size_t)kNumRatio2SrcLayers + (size_t)r2) * (size_t)kHeadDim" in p2
    assert not re.search(r"partial_kv[^\n]*kNumRatio2SrcLayers\s*\*\s*2", p2)

    # 4. p8_mhc_gate_w0p3v2.metal: multiseq compressor uses row-0 stride (NO * 2ul / * 2u)
    assert "(size_t(slot) * size_t(kNumRatio2SrcLayers) + size_t(kv_src_val)) * size_t(HD) + size_t(d)" in p8
    assert not re.search(r"part_off[^\n]*\*\s*2u?l?", p8)


def test_streaming_ast_filter_drops_external_nodes_with_bounded_memory() -> None:
    """Audit #7 DEV-04: streaming top-level AST JSON filter drops system/nanobind/STL entries
    BEFORE json.loads() while preserving project nodes, macro expansionLoc, and file inheritance.
    """
    import importlib.util
    import io

    spec = importlib.util.spec_from_file_location("_ast_stream_mod", AST_CHECKER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ast_stream_mod"] = mod
    spec.loader.exec_module(mod)

    sample_ast = (
        '{\n'
        '  "id": "0x1",\n'
        '  "kind": "TranslationUnitDecl",\n'
        '  "loc": {},\n'
        '  "range": {\n'
        '    "begin": {},\n'
        '    "end": {}\n'
        '  },\n'
        '  "inner": [\n'
        '    {\n'
        '      "id": "0x2",\n'
        '      "kind": "NamespaceDecl",\n'
        '      "loc": {\n'
        '        "file": "/opt/homebrew/Cellar/llvm/23.1.7/include/c++/v1/vector",\n'
        '        "line": 10\n'
        '      },\n'
        '      "name": "std",\n'
        '      "inner": [\n'
        '        {\n'
        '          "id": "0x2a",\n'
        '          "kind": "CXXRecordDecl",\n'
        '          "name": "vector"\n'
        '        }\n'
        '      ]\n'
        '    },\n'
        '    {\n'
        '      "id": "0x3",\n'
        '      "kind": "NamespaceDecl",\n'
        '      "loc": {\n'
        '        "file": "/venv/lib/python3.12/site-packages/nanobind/include/nanobind/nb_defs.h",\n'
        '        "line": 20\n'
        '      },\n'
        '      "inner": [\n'
        '        {\n'
        '          "id": "0x3a",\n'
        '          "kind": "FunctionTemplateDecl",\n'
        '          "name": "def_huge_template"\n'
        '        }\n'
        '      ]\n'
        '    },\n'
        '    {\n'
        '      "id": "0x4",\n'
        '      "kind": "ObjCInterfaceDecl",\n'
        '      "loc": {\n'
        '        "file": "/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk/System/Library/Frameworks/Metal.framework/Headers/MTLBuffer.h",\n'
        '        "line": 5\n'
        '      },\n'
        '      "name": "MTLBuffer"\n'
        '    },\n'
        '    {\n'
        '      "id": "0x5",\n'
        '      "kind": "FunctionDecl",\n'
        '      "loc": {\n'
        '        "file": "/repo/omlx/native/foo.mm",\n'
        '        "line": 42\n'
        '      },\n'
        '      "name": "project_fn_one",\n'
        '      "inner": []\n'
        '    },\n'
        '    {\n'
        '      "id": "0x6",\n'
        '      "kind": "FunctionDecl",\n'
        '      "loc": {\n'
        '        "line": 50\n'
        '      },\n'
        '      "name": "project_fn_inherited_file"\n'
        '    },\n'
        '    {\n'
        '      "id": "0x7",\n'
        '      "kind": "FunctionDecl",\n'
        '      "loc": {\n'
        '        "spellingLoc": {\n'
        '          "file": "<scratch space>",\n'
        '          "line": 1\n'
        '        },\n'
        '        "expansionLoc": {\n'
        '          "file": "/repo/omlx/native/foo.mm",\n'
        '          "line": 99\n'
        '        }\n'
        '      },\n'
        '      "name": "nanobind_exec_impl",\n'
        '      "inner": []\n'
        '    }\n'
        '  ]\n'
        '}\n'
    ).encode("utf-8")

    ast, err = mod._stream_filter_clang_ast_json(
        io.BytesIO(sample_ast),
        keep_norm_files={"/repo/omlx/native/foo.mm"},
        external_prefixes=mod.SYSTEM_HEADER_PREFIXES,
    )
    assert err is None
    assert ast is not None
    names = [n.get("name") for n in ast["inner"]]
    assert names == ["project_fn_one", "project_fn_inherited_file", "nanobind_exec_impl"]
    # Inherited file injected onto second project node
    assert ast["inner"][1]["loc"]["file"] == "/repo/omlx/native/foo.mm"


def test_merge_clobbers_superseded_map_boilerplate_and_moved_in_tree(tmp_path: Path) -> None:
    """Audit #7 DEV-04: verify SUPERSEDED_SYMBOL_MAP requires live replacement in HEAD,
    boilerplate noise is filtered, and moved_in_tree requires real declaration+definition.
    """
    def git(*args: str) -> str:
        res = subprocess.run(
            ["git", "-C", str(tmp_path), *args],
            check=True,
            text=True,
            capture_output=True,
        )
        return res.stdout.strip()

    git("init", "-b", "main")
    git("config", "user.email", "ci@test.local")
    git("config", "user.name", "CI Test")

    base_dir = tmp_path / "omlx" / "native" / "deepseek_v41_metal41"
    moe_mm = base_dir / "moe" / "moe_dispatch.mm"
    exec_mm = base_dir / "runtime" / "exec.mm"
    sp_h = base_dir / "statepool" / "state_pool.h"
    sp_mm = base_dir / "statepool" / "state_pool.mm"
    for p in (moe_mm, exec_mm, sp_h, sp_mm):
        p.parent.mkdir(parents=True, exist_ok=True)

    moe_mm.write_text("int base_moe() { return 0; }\n", encoding="utf-8")
    exec_mm.write_text("int base_exec() { return 0; }\n", encoding="utf-8")
    sp_h.write_text("struct StatePoolManager {\n};\n", encoding="utf-8")
    sp_mm.write_text('#include "state_pool.h"\n', encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "base")
    base_sha = git("rev-parse", "HEAD")

    # Branch B adds superseded, clobbered, boilerplate, moved, and call-only symbols
    git("checkout", "-b", "branch-b")
    moe_mm.write_text(
        "int base_moe() { return 0; }\n"
        "int resolve_w13_mode(int x) { return x; }\n"
        "int resolve_w2_mode(int x) { return x; }\n"
        "int truly_clobbered_fn(int x) { return x; }\n"
        "void sort_it() { std::stable_sort(a, b, [](int x, int y) { return x < y; }); }\n",
        encoding="utf-8",
    )
    exec_mm.write_text(
        "int base_exec() { return 0; }\n"
        "int moved_helper_fn(int x) { return x + 1; }\n"
        "int only_called_fn(int x) { return x + 2; }\n",
        encoding="utf-8",
    )
    git("add", ".")
    git("commit", "-m", "branch-b additions")

    # Main refactors resolve_w13_mode -> resolve_mode_w13 (omitting resolve_mode_w2!),
    # moves moved_helper_fn to state_pool.{h,mm}, and only *calls* only_called_fn without defining it.
    git("checkout", "main")
    moe_mm.write_text(
        "int base_moe() { return 1; }\n"
        "int resolve_mode_w13(int x) { return x; }\n",
        encoding="utf-8",
    )
    exec_mm.write_text(
        "int base_exec() { return 1; }\n",
        encoding="utf-8",
    )
    sp_h.write_text(
        "struct StatePoolManager {\n"
        "    int moved_helper_fn(int x) const noexcept;\n"
        "};\n",
        encoding="utf-8",
    )
    sp_mm.write_text(
        '#include "state_pool.h"\n'
        "int StatePoolManager::moved_helper_fn(int x) const noexcept {\n"
        "    if (only_called_fn(x)) { return x + 1; }\n"
        "    return x;\n"
        "}\n",
        encoding="utf-8",
    )
    git("add", ".")
    git("commit", "-m", "main refactors")

    # One-sided clobber merge taking main verbatim
    git("merge", "--no-ff", "-s", "ours", "branch-b", "-m", "clobber merge")

    checker = REPO_ROOT / "ci" / "check_merge_clobbers.py"
    json_out = tmp_path / "clobber_superseded.json"
    res = subprocess.run(
        [
            sys.executable,
            str(checker),
            "--repo-root", str(tmp_path),
            "--rev-range", f"{base_sha}..HEAD",
            "--no-kernel-union",
            "--json-out", str(json_out),
        ],
        text=True,
        capture_output=True,
    )
    assert res.returncode == 1, res.stdout + res.stderr
    data = json.loads(json_out.read_text(encoding="utf-8"))
    by_file = {f["file"]: f for f in data["findings"]}

    moe_f = by_file["omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm"]
    assert moe_f["superseded_symbols"] == {"resolve_w13_mode": "resolve_mode_w13"}
    assert "resolve_w13_mode" not in moe_f["missing_in_head_symbols"]
    # resolve_w2_mode MUST stay missing because resolve_mode_w2 is NOT in HEAD!
    assert "resolve_w2_mode" in moe_f["missing_in_head_symbols"]
    assert "truly_clobbered_fn" in moe_f["missing_in_head_symbols"]
    assert "stable_sort" not in moe_f["dropped_symbols"]

    exec_f = by_file["omlx/native/deepseek_v41_metal41/runtime/exec.mm"]
    assert exec_f["moved_in_tree"] == {
        "moved_helper_fn": "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm"
    }
    assert "moved_helper_fn" not in exec_f["missing_in_head_symbols"]
    # Bare call site without definition MUST remain MISSING_IN_HEAD!
    assert "only_called_fn" in exec_f["missing_in_head_symbols"]


