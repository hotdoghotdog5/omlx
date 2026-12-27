#!/usr/bin/env python3
"""Gate 5: Dynamic Bare-Metal Fleet Proof Sharder & Child Pipeline Generator.

Queries the GitLab Runners API when credentials are available, then falls back
to zero-privilege fleet liveness discovery (`tailscale status --json` across
macOS/Linux/WSL2 candidate paths, followed by direct ICMP ping probes to the
configured Tailscale IPs) to detect which of the 4 bare-metal runners
(mac-studio, proxmox, kyle-desktop, macbook) are currently `online`. Weights work
proportional to verified CPU core counts and generates `generated-proof-pipeline.yml`
distributing Lean 4 modules, Z3 SMT2 files, TLA+, audit_real_code.py, AGX3/Metal 4.1
checks, and CPU unit-test shards across ALL online hosts in parallel.

Offline hosts are cleanly excluded when discovery succeeds so pipelines never stall
waiting for a sleeping laptop. If discovery itself fails completely, Gate 5 fails
closed unless `CI_ALLOW_DISCOVERY_FALLBACK=1` (or `--allow-discovery-fallback`) is
explicitly set, in which case `fallback_mac_studio_only=True` is emitted loudly.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Set

_CI_DIR = str(Path(__file__).resolve().parent)
if _CI_DIR not in sys.path:
    sys.path.insert(0, _CI_DIR)

import gate1_unit_compile

REPO_ROOT = Path(__file__).resolve().parents[1]

# Canonical required proof modules — fleet sharder fails closed if any are missing!
REQUIRED_LEAN_MODULES: tuple[str, ...] = (
    "StatePoolBounds.lean",
    "CodecAndMaskSoundness.lean",
    "ResidencyAndMemoryBudget.lean",
    "LosslessCedExactness.lean",
    "Option3bSpeculativeSafety.lean",
    "CheckAxioms.lean",
)

REQUIRED_Z3_PROOFS: tuple[str, ...] = (
    "01_tensor_strides_64bit.smt2",
    "02_tgbf16_scale_domain.smt2",
    "03_fp8_fp4_negzero_and_nan.smt2",
    "04_blit_and_scratch_bounds.smt2",
    "05_p4_scale_low_and_act_clamp.smt2",
    "06_o3b_ced_and_sparse_dir.smt2",
)


def load_fleet_config(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _record_discovery_error(errors_out: List[str] | None, msg: str) -> None:
    if errors_out is not None:
        errors_out.append(msg)
    print(f"[Fleet] {msg}", file=sys.stderr)


def query_online_runner_tags(
    api_url: str,
    project_id: str,
    token: str,
    errors_out: List[str] | None = None,
) -> Set[str]:
    """Return union of runner tags for currently online runners via GitLab API."""
    endpoints = [
        f"{api_url.rstrip('/')}/projects/{project_id}/runners?status=online&per_page=100",
        f"{api_url.rstrip('/')}/runners/all?status=online&per_page=100",
    ]
    headers = {"PRIVATE-TOKEN": token} if token else {}
    # Also support CI_JOB_TOKEN if private token absent
    job_tok = os.environ.get("CI_JOB_TOKEN", "")
    if not token and job_tok:
        headers = {"JOB-TOKEN": job_tok}

    online_tags: Set[str] = set()
    for url in endpoints:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            _record_discovery_error(errors_out, f"API query skipped ({url}): HTTP {exc.code} {exc.reason}")
            continue
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            _record_discovery_error(errors_out, f"API query skipped ({url}): {exc}")
            continue
        if isinstance(data, list):
            for r in data:
                if r.get("online") is True or r.get("status") == "online":
                    for t in r.get("tag_list", []):
                        online_tags.add(str(t))
                    desc = str(r.get("description") or "").strip().lower()
                    if desc:
                        online_tags.add(desc)
            if online_tags:
                return online_tags
        else:
            _record_discovery_error(errors_out, f"API query returned non-list payload ({url}).")
    if not online_tags and errors_out is not None and not errors_out:
        errors_out.append("API queries returned 0 online runners.")
    return online_tags


def _candidate_tailscale_binaries() -> List[str]:
    """Return ordered, deduplicated Tailscale CLI paths for macOS, Linux, and WSL2."""
    raw_candidates: List[str] = []
    which_ts = shutil.which("tailscale")
    mac_app_ts = "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
    extra_paths = [
        "/opt/homebrew/bin/tailscale",
        "/usr/local/bin/tailscale",
        "/usr/bin/tailscale",
        mac_app_ts,
        "/mnt/c/Program Files/Tailscale/tailscale.exe",
    ]
    if sys.platform == "darwin":
        # Prefer the macOS App bundle CLI on Darwin to avoid Homebrew client/daemon skew.
        if Path(mac_app_ts).is_file():
            raw_candidates.append(mac_app_ts)
        if which_ts:
            raw_candidates.append(which_ts)
    else:
        if which_ts:
            raw_candidates.append(which_ts)
    for p in extra_paths:
        if Path(p).is_file():
            raw_candidates.append(p)
    which_ts_exe = shutil.which("tailscale.exe")
    if which_ts_exe:
        raw_candidates.append(which_ts_exe)

    seen: Set[str] = set()
    candidates: List[str] = []
    for c in raw_candidates:
        if c and c not in seen:
            seen.add(c)
            candidates.append(c)
    return candidates


def query_online_runner_tags_via_tailscale(
    fleet_cfg: Dict[str, Any],
    errors_out: List[str] | None = None,
) -> Set[str]:
    """Zero-credential online fleet discovery via local `tailscale status --json`.

    Used when the GitLab Runners API is unavailable or returns 403 on unprotected
    MR pipelines (where protected GITLAB_API_TOKEN is intentionally absent).
    Tries explicit macOS/Linux/WSL2 paths (including the macOS App bundle CLI)
    until a candidate returns valid status JSON matching at least one fleet node.
    """
    candidates = _candidate_tailscale_binaries()
    if not candidates:
        _record_discovery_error(errors_out, "Tailscale CLI not found for fallback discovery.")
        return set()

    for ts_bin in candidates:
        try:
            proc = subprocess.run(
                [ts_bin, "status", "--json"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode != 0:
                _record_discovery_error(
                    errors_out,
                    f"Tailscale status ({ts_bin}) exited {proc.returncode}: {proc.stderr.strip()}",
                )
                continue
            data = json.loads(proc.stdout)
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            _record_discovery_error(errors_out, f"Tailscale status ({ts_bin}) failed: {exc}")
            continue
        if not isinstance(data, dict) or ("Self" not in data and "Peer" not in data):
            _record_discovery_error(
                errors_out,
                f"Tailscale status ({ts_bin}) JSON missing Self/Peer keys.",
            )
            continue

        online_ips: Set[str] = set()
        online_dns: Set[str] = set()
        self_info = data.get("Self")
        if isinstance(self_info, dict) and self_info.get("Online") is True:
            for ip in self_info.get("TailscaleIPs") or []:
                online_ips.add(str(ip).strip())
            dns = str(self_info.get("DNSName") or "").strip().rstrip(".").lower()
            if dns:
                online_dns.add(dns)

        peers = data.get("Peer")
        if isinstance(peers, dict):
            for peer in peers.values():
                if isinstance(peer, dict) and peer.get("Online") is True:
                    for ip in peer.get("TailscaleIPs") or []:
                        online_ips.add(str(ip).strip())
                    dns = str(peer.get("DNSName") or "").strip().rstrip(".").lower()
                    if dns:
                        online_dns.add(dns)

        online_tags: Set[str] = set()
        matched_names: List[str] = []
        for node in fleet_cfg.get("nodes", []):
            tip = str(node.get("tailscale_ip") or "").strip()
            host_dns = str(node.get("hostname") or "").strip().rstrip(".").lower()
            if (tip and tip in online_ips) or (host_dns and host_dns in online_dns):
                name = str(node.get("name") or "").strip()
                if name:
                    online_tags.add(name)
                    matched_names.append(name)
                for tag in node.get("tags") or []:
                    online_tags.add(str(tag))

        if matched_names:
            print(
                f"[Fleet] Using Tailscale status JSON ({ts_bin}): online_nodes={matched_names}",
                file=sys.stderr,
            )
            return online_tags
        _record_discovery_error(
            errors_out,
            f"Tailscale status ({ts_bin}) returned 0 online configured fleet nodes.",
        )

    return set()


def query_online_runner_tags_via_ping(
    fleet_cfg: Dict[str, Any],
    errors_out: List[str] | None = None,
) -> Set[str]:
    """Zero-privilege ICMP probe across configured Tailscale fleet IPs.

    Secondary fallback when neither the GitLab API nor `tailscale status --json`
    succeeds (for example on minimal runners or WSL2 hosts without CLI interop).
    """
    ping_bin = shutil.which("ping")
    if not ping_bin:
        for fallback in ("/sbin/ping", "/bin/ping", "/usr/bin/ping"):
            if Path(fallback).is_file():
                ping_bin = fallback
                break
    if not ping_bin:
        _record_discovery_error(errors_out, "Direct ping probe skipped: ping binary not found.")
        return set()

    timeout_flag = "-t" if sys.platform == "darwin" else "-W"
    online_tags: Set[str] = set()
    matched_names: List[str] = []
    for node in fleet_cfg.get("nodes", []):
        tip = str(node.get("tailscale_ip") or "").strip()
        if not tip:
            continue
        cmd = [ping_bin, "-c", "1", timeout_flag, "2", tip]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            _record_discovery_error(
                errors_out,
                f"Direct ping probe ({node.get('name', tip)}) failed: {exc}",
            )
            continue
        if proc.returncode == 0:
            name = str(node.get("name") or "").strip()
            if name:
                online_tags.add(name)
                matched_names.append(name)
            for tag in node.get("tags") or []:
                online_tags.add(str(tag))

    if matched_names:
        print(
            f"[Fleet] Using direct ICMP ping probe: online_nodes={matched_names}",
            file=sys.stderr,
        )
        return online_tags

    _record_discovery_error(errors_out, "Direct ping probe: 0 configured fleet hosts responded.")
    return set()


def discover_work_items() -> List[Dict[str, Any]]:
    """Build weighted proof & validation work queue from real repo files."""
    items: List[Dict[str, Any]] = []

    # 1. Lean 4 individual module builds + axiom & anticheat verification (fail closed if absent)
    lean_dir = REPO_ROOT / "formal/lean/V41Formal"
    if not lean_dir.is_dir():
        raise FileNotFoundError(f"Required Lean 4 proof directory missing: {lean_dir}")
    found_lean = {lf.name for lf in lean_dir.glob("*.lean")}
    missing_lean = [m for m in REQUIRED_LEAN_MODULES if m not in found_lean]
    if missing_lean:
        raise FileNotFoundError(
            f"Missing required Lean 4 proof module(s) in {lean_dir}: {missing_lean}"
        )
    for lf in sorted(lean_dir.glob("*.lean")):
        if lf.name == "CheckAxioms.lean":
            lean_cmd = "cd formal/lean && lake build && lake env lean V41Formal/CheckAxioms.lean"
        else:
            lean_cmd = f"cd formal/lean && lake build V41Formal.{lf.stem}"
        items.append({
            "id": f"lean_{lf.stem.lower()}",
            "requires": ["lean4"],
            "cost": 25 if lf.name != "CheckAxioms.lean" else 20,
            "script": [
                'export PATH="$PATH:$HOME/.elan/bin:$HOME/.local/bin:/opt/homebrew/bin"',
                lean_cmd,
            ],
        })
    items.append({
        "id": "lean_full_build_and_anticheat",
        "requires": ["lean4"],
        "cost": 70,
        "script": [
            'export PATH="$PATH:$HOME/.elan/bin:$HOME/.local/bin:/opt/homebrew/bin"',
            "bash formal/lean/verify_anticheat.sh",
        ],
    })

    # 2. Z3 SMT2 files + anticheat (fail closed if absent)
    z3_dir = REPO_ROOT / "formal/z3"
    if not z3_dir.is_dir():
        raise FileNotFoundError(f"Required Z3 proof directory missing: {z3_dir}")
    found_z3 = {zf.name for zf in z3_dir.glob("*.smt2")}
    missing_z3 = [z for z in REQUIRED_Z3_PROOFS if z not in found_z3]
    if missing_z3:
        raise FileNotFoundError(
            f"Missing required Z3 SMT2 proof file(s) in {z3_dir}: {missing_z3}"
        )
    for zf in sorted(z3_dir.glob("*.smt2")):
        items.append({
            "id": f"z3_{zf.stem.lower()}",
            "requires": ["z3"],
            "cost": 12,
            "script": [
                'export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"',
                f"z3 -T:30 formal/z3/{zf.name}",
            ],
        })
    items.append({
        "id": "z3_anticheat",
        "requires": ["z3"],
        "cost": 30,
        "script": [
            'export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"',
            "bash formal/z3/verify_anticheat.sh",
        ],
    })

    # 3. TLA+ model checking (tlc)
    if (REPO_ROOT / "formal/tla/verify_anticheat.sh").is_file():
        items.append({
            "id": "tla_model_check_anticheat",
            "requires": ["tlc"],
            "cost": 55,
            "script": [
                'export PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"',
                "bash formal/tla/verify_anticheat.sh",
            ],
        })

    # 4. Real-code formal invariants & 36+ anti-cheat mutators
    if (REPO_ROOT / "formal/audit_real_code.py").is_file():
        items.append({
            "id": "audit_real_code_and_anticheat",
            "requires": ["python"],
            "cost": 30,
            "script": [
                "python3 formal/audit_real_code.py",
                "python3 formal/audit_real_code.py --anticheat",
            ],
        })

    # 5. Apple Silicon AGX3 / Metal 4.1 -Werror & 0-spill verification
    if (REPO_ROOT / "formal/silicon/check_applegpu_nt.py").is_file():
        items.append({
            "id": "silicon_metal41_werror_agx3",
            "requires": ["agx3"],
            "cost": 40,
            "script": [
                "python3 formal/silicon/check_applegpu_nt.py --fail-on-spill",
            ],
        })

    # 6. Cross-platform pure-CPU unit test shards (4 shards from ci/cpu_unit_tests.json)
    # Reuse gate1_unit_compile.load_cpu_unit_tests as single source of truth with typed errors.
    cpu_manifest = REPO_ROOT / "ci/cpu_unit_tests.json"
    cpu_tests, _ = gate1_unit_compile.load_cpu_unit_tests(
        cpu_manifest, repo_root=REPO_ROOT, raise_on_error=True
    )
    if len(cpu_tests) < 4:
        raise ValueError(f"Pure-CPU unit test manifest {cpu_manifest} must contain at least 4 tests")
    for shard in range(4):
        items.append({
            "id": f"pytest_cpu_shard_{shard}",
            "requires": ["python"],
            "cost": 18,
            "script": [
                'export PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"',
                f"python3 -c \"import pathlib, sys; sys.path.insert(0, 'ci'); import gate1_unit_compile; files = gate1_unit_compile.load_cpu_unit_tests(pathlib.Path('ci/cpu_unit_tests.json'), repo_root=pathlib.Path('.'), raise_on_error=True)[0][{shard}::4]; res = gate1_unit_compile.check_cpu_unit_tests(files, require_pytest=True, noconftest=True) if files else None; print(res.get('summary_tail') or res.get('reason') or res.get('errors') if res else 'empty shard'); sys.exit(0 if res and res.get('ok') is True and res.get('skipped') is False else 1)\"",
            ],
        })

    return items


def assign_items_weighted(
    items: List[Dict[str, Any]],
    online_nodes: List[Dict[str, Any]],
    unassigned_out: List[Dict[str, Any]] | None = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Weighted Least-Finish-Time (WLFT) scheduler proportional to node CPU core weight.

    Fails closed if any work item has no eligible online runner advertising its required
    capabilities. When ``unassigned_out`` is supplied, records each unassigned item there
    instead of raising so callers can emit structured JSON diagnostics before exiting non-zero.
    """
    assignments: Dict[str, List[Dict[str, Any]]] = {n["name"]: [] for n in online_nodes}
    load_cost: Dict[str, float] = {n["name"]: 0.0 for n in online_nodes}
    unassigned: List[Dict[str, Any]] = []

    # Heavy items first for tightest makespan across heterogeneous core counts
    for item in sorted(items, key=lambda x: x["cost"], reverse=True):
        req = set(item["requires"])
        eligible = [n for n in online_nodes if req.issubset(set(n["capabilities"]))]
        if not eligible:
            err = {
                "id": item["id"],
                "requires": sorted(req),
                "reason": "no online runner advertises required capabilities",
            }
            unassigned.append(err)
            print(
                f"[Fleet] ERROR: no online node advertises {sorted(req)} for {item['id']}.",
                file=sys.stderr,
            )
            continue
        # Keep mac-studio free for GPU/AGX3 work whenever another online runner qualifies.
        if "agx3" not in req:
            non_studio = [n for n in eligible if n["name"] != "mac-studio"]
            if non_studio:
                eligible = non_studio
        best = min(
            eligible,
            key=lambda n: (load_cost[n["name"]] + item["cost"]) / max(1.0, float(n["weight"])),
        )
        assignments[best["name"]].append(item)
        load_cost[best["name"]] += item["cost"]

    if unassigned:
        if unassigned_out is not None:
            unassigned_out.extend(unassigned)
        else:
            ids = ", ".join(f"{u['id']}({','.join(u['requires'])})" for u in unassigned)
            raise ValueError(f"Unassigned proof item(s) with no eligible online runner: {ids}")
    return assignments


def render_child_pipeline_yaml(
    online_nodes: List[Dict[str, Any]],
    assignments: Dict[str, List[Dict[str, Any]]],
) -> str:
    """Emit valid GitLab CI YAML string for the dynamic child pipeline (no PyYAML dep)."""
    lines: List[str] = [
        "# Auto-generated by ci/run_distributed_proofs.py — DO NOT EDIT MANUALLY",
        "workflow:",
        "  rules:",
        "    - if: '$CI_PIPELINE_SOURCE == \"parent_pipeline\"'",
        "",
        "stages:",
        "  - fleet-proofs",
        "",
        "variables:",
        '  GIT_STRATEGY: "fetch"',
        '  GIT_DEPTH: "20"',
        "",
    ]
    emitted = 0
    for node in online_nodes:
        node_name = node["name"]
        jobs = assignments.get(node_name, [])
        if not jobs:
            continue
        tag = node_name
        # Group into per-host parallel jobs (one job per logical proof item so GitLab shows granular matrix)
        for item in jobs:
            job_id = f"fleet_{node_name.replace('-', '_')}_{item['id']}"
            lines.append(f"{job_id}:")
            lines.append("  stage: fleet-proofs")
            lines.append("  rules:")
            lines.append("    - if: '$CI_PIPELINE_SOURCE == \"parent_pipeline\"'")
            lines.append("  tags:")
            lines.append(f"    - {tag}")
            lines.append("    - bare-metal")
            lines.append("  script:")
            for cmd in item["script"]:
                escaped = cmd.replace('"', '\\"')
                lines.append(f'    - "{escaped}"')
            lines.append("  timeout: 30m")
            lines.append("")
            emitted += 1

    if emitted == 0:
        lines.append("fleet_fail_no_eligible_nodes:")
        lines.append("  stage: fleet-proofs")
        lines.append("  rules:")
        lines.append("    - if: '$CI_PIPELINE_SOURCE == \"parent_pipeline\"'")
        lines.append("  script:")
        lines.append('    - "echo ERROR: No eligible online fleet runners matched proof requirements >&2; exit 1"')
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet-config", default="ci/fleet_config.json")
    ap.add_argument("--out-yaml", default="generated-proof-pipeline.yml")
    ap.add_argument("--out-summary", default="artifacts/gate5_fleet_plan.json")
    ap.add_argument("--online-hosts", default="", help="Comma-separated host names overriding GitLab API")
    ap.add_argument(
        "--allow-discovery-fallback",
        action="store_true",
        help="Allow DEGRADED fallback to mac-studio only if all fleet discovery methods fail (also CI_ALLOW_DISCOVERY_FALLBACK=1).",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    allow_fallback = bool(
        args.allow_discovery_fallback
        or os.environ.get("CI_ALLOW_DISCOVERY_FALLBACK", "0").strip().lower() in ("1", "true", "yes")
    )

    cfg = load_fleet_config(REPO_ROOT / args.fleet_config)
    all_nodes: List[Dict[str, Any]] = cfg["nodes"]
    discovery_errors: List[str] = []
    discovery_ok = False
    fallback_mac_studio_only = False

    if args.online_hosts:
        wanted = {x.strip() for x in args.online_hosts.split(",") if x.strip()}
        online_nodes = [n for n in all_nodes if n["name"] in wanted]
        if not online_nodes:
            print(
                f"[Fleet] ERROR: --online-hosts {sorted(wanted)} matched 0 configured fleet runners.",
                file=sys.stderr,
            )
            return 2
        detection_source = "cli_override"
        discovery_ok = True
    else:
        api_url = os.environ.get("CI_API_V4_URL", "")
        proj_id = os.environ.get("CI_PROJECT_ID", "")
        token = os.environ.get("GITLAB_API_TOKEN", "")
        job_token = os.environ.get("CI_JOB_TOKEN", "")
        online_nodes = []
        detection_source = ""
        if api_url and proj_id and (token or job_token):
            online_tags = query_online_runner_tags(api_url, proj_id, token, errors_out=discovery_errors)
            online_nodes = [n for n in all_nodes if n["name"] in online_tags]
            if online_nodes:
                detection_source = "gitlab_runners_api"
                discovery_ok = True
        else:
            missing_api = [
                k for k, v in (
                    ("CI_API_V4_URL", api_url),
                    ("CI_PROJECT_ID", proj_id),
                    ("GITLAB_API_TOKEN/CI_JOB_TOKEN", token or job_token),
                )
                if not v
            ]
            discovery_errors.append(f"GitLab API skipped (unset: {', '.join(missing_api)}).")
        if not online_nodes:
            ts_tags = query_online_runner_tags_via_tailscale(cfg, errors_out=discovery_errors)
            online_nodes = [n for n in all_nodes if n["name"] in ts_tags]
            if online_nodes:
                detection_source = "tailscale_status_json"
                discovery_ok = True
        if not online_nodes:
            ping_tags = query_online_runner_tags_via_ping(cfg, errors_out=discovery_errors)
            online_nodes = [n for n in all_nodes if n["name"] in ping_tags]
            if online_nodes:
                detection_source = "direct_ping_probe"
                discovery_ok = True
        if not online_nodes:
            if not allow_fallback:
                detection_source = "discovery_failed"
                discovery_ok = False
                fallback_mac_studio_only = False
                offline_names = [n["name"] for n in all_nodes]
                print(
                    "[Fleet] ERROR: All fleet discovery methods failed (fail-closed; "
                    "set CI_ALLOW_DISCOVERY_FALLBACK=1 to permit DEGRADED mac-studio-only fallback). "
                    f"errors={discovery_errors}",
                    file=sys.stderr,
                )
                out_yaml = REPO_ROOT / args.out_yaml
                out_yaml.write_text(render_child_pipeline_yaml([], {}), encoding="utf-8")
                summary = {
                    "gate": "gate5_distributed_fleet_proofs",
                    "detection_source": detection_source,
                    "discovery_mode": detection_source,
                    "discovery_ok": False,
                    "fallback_mac_studio_only": False,
                    "discovery_errors": discovery_errors,
                    "online_hosts": [],
                    "offline_hosts": offline_names,
                    "online_nodes": [],
                    "offline_nodes": offline_names,
                    "total_online_cores": 0,
                    "total_work_items": 0,
                    "unassigned_items": [],
                    "estimated_speedup_vs_mac_studio_only": 0.0,
                    "overall_ok": False,
                }
                out_sum = REPO_ROOT / args.out_summary
                out_sum.parent.mkdir(parents=True, exist_ok=True)
                out_sum.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                return 1
            print(
                "[Fleet] WARN: All fleet discovery methods failed; CI_ALLOW_DISCOVERY_FALLBACK=1 "
                "enabled — falling back to mac-studio only (DEGRADED). "
                f"errors={discovery_errors}",
                file=sys.stderr,
            )
            online_nodes = [n for n in all_nodes if n["name"] == "mac-studio"]
            detection_source = "fallback_mac_studio_only"
            discovery_ok = False
            fallback_mac_studio_only = True

    online_names = [n["name"] for n in online_nodes]
    offline_nodes = [n["name"] for n in all_nodes if n not in online_nodes]
    work_items = discover_work_items()
    unassigned_items: List[Dict[str, Any]] = []
    assignments = assign_items_weighted(work_items, online_nodes, unassigned_out=unassigned_items)
    overall_ok = len(unassigned_items) == 0

    total_cost = sum(i["cost"] for i in work_items)
    total_cores = sum(int(n["cpu_cores"]) for n in online_nodes)
    max_node_time = max(
        sum(i["cost"] for i in assignments[n["name"]]) / max(1.0, float(n["weight"]))
        for n in online_nodes
    )
    single_studio_time = total_cost / 36.0
    est_speedup = round(single_studio_time / max_node_time, 2) if max_node_time > 0 else 1.0

    yaml_text = render_child_pipeline_yaml(online_nodes, assignments)
    out_yaml = REPO_ROOT / args.out_yaml
    out_yaml.write_text(yaml_text, encoding="utf-8")

    summary = {
        "gate": "gate5_distributed_fleet_proofs",
        "detection_source": detection_source,
        "discovery_mode": detection_source,
        "discovery_ok": discovery_ok,
        "fallback_mac_studio_only": fallback_mac_studio_only,
        "discovery_errors": discovery_errors,
        "online_hosts": online_names,
        "offline_hosts": offline_nodes,
        "online_nodes": [
            {
                "name": n["name"],
                "cpu_cores": n["cpu_cores"],
                "weight": n["weight"],
                "assigned_jobs": [j["id"] for j in assignments[n["name"]]],
                "assigned_cost": sum(j["cost"] for j in assignments[n["name"]]),
            }
            for n in online_nodes
        ],
        "offline_nodes": offline_nodes,
        "total_online_cores": total_cores,
        "total_work_items": len(work_items),
        "unassigned_items": unassigned_items,
        "estimated_speedup_vs_mac_studio_only": est_speedup,
        "overall_ok": overall_ok,
    }
    out_sum = REPO_ROOT / args.out_summary
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    out_sum.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    degraded_tag = " DEGRADED(single-host fallback)" if fallback_mac_studio_only else ""
    print(
        f"[Gate 5] discovery_mode={detection_source} discovery_ok={discovery_ok} "
        f"fallback_mac_studio_only={fallback_mac_studio_only} online={online_names} "
        f"offline={offline_nodes} total_cores={total_cores} unassigned={len(unassigned_items)} "
        f"overall_ok={overall_ok}{degraded_tag} est_speedup={est_speedup}x -> {args.out_yaml}"
    )
    for n in summary["online_nodes"]:
        print(f"  - {n['name']} ({n['cpu_cores']}C, cost={n['assigned_cost']}): {len(n['assigned_jobs'])} job(s)")
    for u in unassigned_items:
        print(f"  - UNASSIGNED: {u['id']} requires={u['requires']} ({u['reason']})", file=sys.stderr)
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
