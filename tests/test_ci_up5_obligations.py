"""Pure-CPU unit tests for Campaign UP-5 P0a CI proof scaffolding and formal rules."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

_CANDIDATE_ROOT = Path(__file__).resolve().parents[1]
# Resolve to the real repo root when verify_proof_mutations.py runs this test
# inside a symlink-mirrored temp directory (so containment checks in
# gate1b_coverage_proof_gap match the real paths instead of symlink targets).
if (_CANDIDATE_ROOT / "ci").is_symlink() and (Path.cwd() / "ci").is_dir():
    REPO_ROOT = Path.cwd()
elif (_CANDIDATE_ROOT / "ci").is_dir():
    REPO_ROOT = _CANDIDATE_ROOT
else:
    REPO_ROOT = Path.cwd()
CI_DIR = REPO_ROOT / "ci"
if str(CI_DIR) not in sys.path:
    sys.path.insert(0, str(CI_DIR))

import agent_mr_review  # noqa: E402
import gate1b_coverage_proof_gap  # noqa: E402
import run_distributed_proofs  # noqa: E402


def _load_audit_module():
    spec = importlib.util.spec_from_file_location(
        "formal.audit_real_code_up5_test",
        REPO_ROOT / "formal" / "audit_real_code.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_up5_proof_obligation_map_registered_and_preserved() -> None:
    omap_path = REPO_ROOT / "ci" / "proof_obligation_map.json"
    waivers_path = REPO_ROOT / "ci" / "proof_waivers.json"
    omap = json.loads(omap_path.read_text(encoding="utf-8"))
    by_id = {ob["id"]: ob for ob in omap["obligations"]}

    assert "p9_dspark_q4_mtp_and_spec" in by_id
    assert "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal" in by_id[
        "p9_dspark_q4_mtp_and_spec"
    ]["patterns"]
    assert "up5_adaptive_hybrid_spec" in by_id

    up5_ob = by_id["up5_adaptive_hybrid_spec"]
    for pat in (
        "omlx/speculative/up5/**",
        "omlx/native/deepseek_v41_metal41/include/v41_up5_dfly2_abi.h",
        "omlx/native/deepseek_v41_metal41/shaders/p9_up5_*.metal",
        "omlx/native/deepseek_v41_metal41/dspark/up5_dfly2_*",
        "omlx/native/deepseek_v41_metal41/spec/up5_*",
        "omlx/api/grammar.py",
        "omlx/patches/mlx_lm_mtp/pctree.py",
        "omlx/patches/deepseek_v41/metal41_engine.py",
        "tools/up5_training/**",
    ):
        assert pat in up5_ob["patterns"]

    for req_file in up5_ob["required_existing_files"]:
        assert (REPO_ROOT / req_file).is_file()

    eval_ok = gate1b_coverage_proof_gap.evaluate_proof_obligations(
        [
            "omlx/speculative/up5/adaptive_controller.py",
            "formal/z3/07_up5_dinkelbach_tile_bounds.smt2",
        ],
        omap_path,
        waivers_path,
        REPO_ROOT,
    )
    assert eval_ok["ok"] is True

    eval_missing = gate1b_coverage_proof_gap.evaluate_proof_obligations(
        ["omlx/speculative/up5/adaptive_controller.py"],
        omap_path,
        waivers_path,
        REPO_ROOT,
    )
    assert eval_missing["ok"] is False


def test_up5_branch_regex_and_subsystem_boundaries() -> None:
    expected_allowed = agent_mr_review.UP_CAMPAIGN_ALLOWED_SUBSYSTEMS["up5"]
    assert "p5" not in expected_allowed
    assert "p8" not in expected_allowed
    for branch in (
        "up5/p00-a-ci-proof-scaffolding",
        "up5/p00-b-p9-exactness-fixes",
        "up5/p01-native-metal41-dfly2-engine",
        "up5/p02-verify-scaling-r16-64",
        "up5/p03-diffusion-tree-verifier-builder",
        "up5/p04-adaptive-dinkelbach-controller",
        "up5/p05-hybrid-compositor-grammar-router",
        "up5/p06-spsc-telemetry-opd-flywheel",
        "up5/p07-training-pipelines-ready",
    ):
        scope, allowed = agent_mr_review._resolve_v3_pillar_scope(branch)
        assert scope == branch
        assert allowed == expected_allowed

    for bad_branch in (
        "up5/p00a-ci-proof-scaffolding",
        "up5/p00b-p9-exactness-fixes",
    ):
        assert agent_mr_review._resolve_v3_pillar_scope(bad_branch) == (None, None)


def test_up5_lean_z3_tla_and_cpu_manifest_registrations() -> None:
    assert "UP5_TreeHSDExactness.lean" in run_distributed_proofs.REQUIRED_LEAN_MODULES
    assert "07_up5_dinkelbach_tile_bounds.smt2" in run_distributed_proofs.REQUIRED_Z3_PROOFS

    v41_lean = (REPO_ROOT / "formal/lean/V41Formal.lean").read_text(encoding="utf-8")
    assert "import V41Formal.UP5_TreeHSDExactness" in v41_lean

    lean_mod = (REPO_ROOT / "formal/lean/V41Formal/UP5_TreeHSDExactness.lean").read_text(
        encoding="utf-8"
    )
    ns_matches = re.findall(r"^namespace\s+([\w.]+)", lean_mod, re.M)
    assert ns_matches == ["V41Formal.UP5TreeHSD"]
    theorems = re.findall(r"^theorem\s+([\w']+)", lean_mod, re.M)
    assert len(theorems) >= 18

    check_ax = (REPO_ROOT / "formal/lean/V41Formal/CheckAxioms.lean").read_text(
        encoding="utf-8"
    )
    for thm in theorems:
        assert f"#print axioms V41Formal.UP5TreeHSD.{thm}" in check_ax

    assert re.search(
        r"(theorem\s+[\w']+(?:(?!:=|\btheorem\b)[\s\S])*?:\s*[^:\n]+?)( < )([^\n]+?:=)",
        lean_mod,
    ) is not None
    assert re.search(
        r"(theorem\s+[\w']+[\s\S]{0,160}?=\s*)(\d+)(\s*:=)",
        lean_mod,
    ) is not None
    assert " = 0 :=" in lean_mod

    z3_path = REPO_ROOT / "formal/z3/07_up5_dinkelbach_tile_bounds.smt2"
    z3_lines = [ln.strip() for ln in z3_path.read_text(encoding="utf-8").splitlines()]
    check_sat_lines = [ln for ln in z3_lines if "(check-sat)" in ln]
    assert len(check_sat_lines) == 6
    assert all(ln == "(check-sat)" for ln in check_sat_lines)

    tla_txt = (REPO_ROOT / "formal/tla/V41EngineSafety.tla").read_text(encoding="utf-8")
    cfg_txt = (REPO_ROOT / "formal/tla/V41EngineSafety.cfg").read_text(encoding="utf-8")
    for inv in (
        "TreeHSDExactnessInvariant",
        "Set12SingleResidencyInvariant",
        "RaggedUnionOffsetsInvariant",
        "SpscTelemetryRingBoundsInvariant",
    ):
        assert f"{inv} ==" in tla_txt
        assert inv in cfg_txt

    work_ids = {item["id"] for item in run_distributed_proofs.discover_work_items()}
    assert "lean_up5_treehsdexactness" in work_ids
    assert "z3_07_up5_dinkelbach_tile_bounds" in work_ids

    cpu_manifest = json.loads((REPO_ROOT / "ci/cpu_unit_tests.json").read_text(encoding="utf-8"))
    assert "tests/test_ci_up5_obligations.py" in cpu_manifest["tests"]
    for rel_test in cpu_manifest["tests"]:
        assert (REPO_ROOT / rel_test).is_file()


def test_audit_real_code_r20_expanded_and_r22_to_r25(tmp_path: Path) -> None:
    audit = _load_audit_module()

    assert audit.check_r20_no_metal_bfloat_plus_eq(REPO_ROOT) == []
    assert audit.check_r22_up5_rellog_aogbv(REPO_ROOT) == []
    assert audit.check_r23_up5_graft_det_safety(REPO_ROOT) == []
    assert audit.check_r24_up5_spsc_alignas_128(REPO_ROOT) == []
    assert audit.check_r25_up5_zero_abi_edits(REPO_ROOT, check_git=True) == []

    audit_src = (REPO_ROOT / "formal/audit_real_code.py").read_text(encoding="utf-8")
    for copied_dir in ('"omlx/speculative"', '"omlx/api"', '"omlx/patches/mlx_lm_mtp"'):
        assert copied_dir in audit_src

    sh_dir = tmp_path / "omlx/native/deepseek_v41_metal41/shaders"
    sh_dir.mkdir(parents=True)
    (sh_dir / "up5_bf16.metal").write_text(
        "using bfloat16_t = bfloat;\n"
        "kernel void k_bf(\n"
        "    device bfloat16_t* out [[buffer(0)]],\n"
        "    uint tid [[thread_position_in_grid]]) {\n"
        "    bfloat16_t a = out[tid];\n"
        "    vec<bfloat16_t, 4> v = vec<bfloat16_t, 4>(a);\n"
        "    float f = 0.0f; f += float(a);\n"
        "    a -= bfloat16_t(1.0f);\n"
        "    a *= bfloat16_t(2.0f);\n"
        "    a /= bfloat16_t(2.0f);\n"
        "    a++;\n"
        "    v += vec<bfloat16_t, 4>(a);\n"
        "}\n",
        encoding="utf-8",
    )
    r20_hits = audit.check_r20_no_metal_bfloat_plus_eq(tmp_path)
    assert len(r20_hits) == 5
    assert all(f.rule == "R20_NO_METAL_BFLOAT_PLUS_EQ" for f in r20_hits)

    spec_dir = tmp_path / "omlx/native/deepseek_v41_metal41/spec"
    spec_dir.mkdir(parents=True)
    up5_py = tmp_path / "omlx/speculative/up5"
    up5_py.mkdir(parents=True)
    (spec_dir / "up5_dfly2_tree_builder.cpp").write_text(
        "void rellog_ao_gbv() { double split_level = 0.0; (void)split_level; }\n",
        encoding="utf-8",
    )
    r22_bad = audit.check_r22_up5_rellog_aogbv(tmp_path)
    assert len(r22_bad) == 4
    assert all(f.rule == "R22_UP5_RELLOG_AOGBV_NO_SPLIT_SUB" for f in r22_bad)

    (spec_dir / "up5_dfly2_tree_builder.cpp").write_text(
        "void rellog_ao_gbv(double suffix_q, double log_y, double log_g) { (void)suffix_q; (void)log_y; (void)log_g; }\n",
        encoding="utf-8",
    )
    assert audit.check_r22_up5_rellog_aogbv(tmp_path) == []

    pctree_dir = tmp_path / "omlx/patches/mlx_lm_mtp"
    pctree_dir.mkdir(parents=True)
    (pctree_dir / "pctree.py").write_text("class Plan:\n    is_graft_det = None\n", encoding="utf-8")
    (spec_dir / "o3b_spec_host.cpp").write_text("const bool graft = false;\n", encoding="utf-8")
    m41_dir = tmp_path / "omlx/patches/deepseek_v41"
    m41_dir.mkdir(parents=True)
    (m41_dir / "metal41_engine.py").write_text("def step(): pass\n", encoding="utf-8")
    (up5_py / "tree_graft_policy.py").write_text("def graft_splice():\n    return 0\n", encoding="utf-8")
    r23_bad = audit.check_r23_up5_graft_det_safety(tmp_path)
    assert len(r23_bad) == 6
    assert all(f.rule == "R23_UP5_GRAFT_DET_SAFETY" for f in r23_bad)

    (spec_dir / "up5_spsc_telemetry.h").write_text(
        "struct Up5MetricsEvent { uint64_t a; };\n"
        "struct Up5SpscRingHeader { uint64_t h; };\n"
        "struct Pool { uint64_t done_epoch[16]; };\n"
        "constexpr uint32_t kReplayCap = 12288u;\n",
        encoding="utf-8",
    )
    r24_bad = audit.check_r24_up5_spsc_alignas_128(tmp_path)
    assert len(r24_bad) == 7
    assert all(f.rule == "R24_UP5_SPSC_ALIGNAS_128_AND_POT" for f in r24_bad)

    (spec_dir / "up5_spsc_telemetry.h").write_text(
        "struct alignas(128) Up5MetricsEvent { uint8_t b[128]; };\n"
        "static_assert(sizeof(Up5MetricsEvent) == 128);\n"
        "struct alignas(128) Up5SpscRingHeader { uint8_t b[384]; };\n"
        "static_assert(sizeof(Up5SpscRingHeader) == 384);\n"
        "struct Pool { alignas(128) uint64_t done_epoch[16]; };\n"
        "inline bool ok_cap(uint32_t cap) { return (cap & (cap - 1u)) == 0u; }\n",
        encoding="utf-8",
    )
    assert audit.check_r24_up5_spsc_alignas_128(tmp_path) == []

    inc_dir = tmp_path / "omlx/native/deepseek_v41_metal41/include"
    inc_dir.mkdir(parents=True)
    (inc_dir / "v41_metal41_abi.h").write_text(
        "struct Up5MetricsEvent { uint64_t x; };\n", encoding="utf-8"
    )
    (spec_dir / "up5_pack.cpp").write_text(
        '#include "include/v41_up5_dfly2_abi.h"\n', encoding="utf-8"
    )
    r25_bad = audit.check_r25_up5_zero_abi_edits(tmp_path, check_git=False)
    assert len(r25_bad) == 2
    assert all(f.rule == "R25_UP5_ZERO_ABI_EDITS_AND_ADDITIVE_HDR" for f in r25_bad)

    (inc_dir / "v41_metal41_abi.h").write_text("struct V41Base { uint64_t x; };\n", encoding="utf-8")
    (spec_dir / "up5_pack.cpp").write_text('#include "v41_up5_dfly2_abi.h"\n', encoding="utf-8")
    assert audit.check_r25_up5_zero_abi_edits(tmp_path, check_git=False) == []
