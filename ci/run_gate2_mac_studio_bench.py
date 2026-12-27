#!/usr/bin/env python3
"""Gate 2: Real Mac Studio Exclusive Benchmark & Exact Float64 KLD Runner.

Invoked via CI_GATE2_BENCH_CMD inside /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh.

Key guarantees:
  1. MLX residency & production env vars set via os.environ.setdefault(...) at the
     very top of the file BEFORE any mlx or omlx import, plus strict REPO_ROOT
     sys.path[0] isolation verified against omlx.__file__.
  2. Explicit --backend {native,python} (default: native):
     - native: verifies _v41_metal41_ext*.so under REPO_ROOT/build (optional --auto-build-ext),
       loads with OMLX_V41_NATIVE_METAL41=1 and asserts active native engine with loaded
       weights, profiles B=1 via IntegratedForwardEngine::profile_b1_stages (zero sync
       inflation), and fails closed if any required stage label is missing/invalid.
     - python: sets OMLX_V41_NATIVE_METAL41=0 BEFORE importing omlx, asserts native engine
       is inactive, instruments Python MLX hooks (including Engram.__call__ on the class),
       and fails closed if any core hook records 0 calls.
  3. Cold real-token prefill throughput: m4096 (single M=4096 chunk, skip_logits=True)
     and long_ctx (16,384 = 4x4096 chunks, skip_logits=True on intermediate chunks).
  4. Exact float64 log_softmax Forward KL(P_ref || Q), Reverse KL(Q || P_ref), and
     argmax_match_pct on N >= GATE2_MIN_TOKENS (default 2,000; 16x128 = 2,048) real
     teacher-forced tokens drawn deterministically from dsp41_regen_val500.jsonl.
  5. Cached mmap-friendly golden reference logits (.npy + .json sidecar) verified on
     npy_sha256, prompt_ids, prompts_sha256, prefix_len, cont_len, and engine_backend.
  6. Pure-CPU --self-test mode (zero MLX/omlx/GPU import).
"""
from __future__ import annotations

import os

# Must execute BEFORE any mlx or omlx import so Metal residency and kernel flags lock in.
# Note: head.py permanently enforces exact full-vocab FP32 lm_head (Q4 shortlist deleted
# in v3 Pillar 7); OMLX_V41_SHORTLIST_HEAD="0" is pinned explicitly as defense-in-depth.
PROD_ENV: dict[str, str] = {
    "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS": "1000",
    "OMLX_V41_GATE25_FAST_DENSE": "1",
    "OMLX_V41_MOE_TILED_MODE": "auto",
    "OMLX_V41_SHARED_KV_VERIFY_ATTN": "1",
    "OMLX_DSV41_MAX_VERIFY_ROWS": "256",
    "OMLX_V41_SHORTLIST_HEAD": "0",
}
for _env_k, _env_v in PROD_ENV.items():
    os.environ.setdefault(_env_k, _env_v)

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# Enforce REPO_ROOT at sys.path[0] ahead of site-packages to prevent silent
# imports from another checkout (e.g. /Users/omlx/dsp41-dspine/omlx-085).
REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT_STR = str(REPO_ROOT)
if _REPO_ROOT_STR in sys.path:
    sys.path.remove(_REPO_ROOT_STR)
sys.path.insert(0, _REPO_ROOT_STR)


def _load_gate2_bench_kld() -> Any:
    mod_path = REPO_ROOT / "ci" / "gate2_bench_kld.py"
    spec = importlib.util.spec_from_file_location("gate2_bench_kld", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load gate2_bench_kld from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gate2_bench_kld"] = mod
    spec.loader.exec_module(mod)
    return mod


gate2_bench_kld = _load_gate2_bench_kld()

DEFAULT_MODEL_PATH = "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
DEFAULT_VAL_JSONL = "/Users/omlx/dsp41-dspine/dsp41_regen_val500.jsonl"
DEFAULT_GOLDEN_NPY = "/Users/omlx/.cache/omlx-ci/golden_logits_1214_val500_2048.npy"
DEFAULT_OUT_JSON = "artifacts/gate2_candidate_raw.json"
DEFAULT_NUM_PROMPTS = 16
DEFAULT_PREFIX_LEN = 64
DEFAULT_CONT_LEN = 128
DEFAULT_MIN_TOKENS = 2000
DEFAULT_BOS_TOKEN_ID = 0
DEFAULT_MAX_GT_PPL = 25.0
WIRED_LIMIT_CAP_BYTES = 440 * 1024**3
WIRED_LIMIT_CAP_RAM_ENGRAM_BYTES = 472 * 1024**3


def _resolve_wired_limit_cap_bytes(ram_engram: bool) -> int:
    """Return Metal wired-limit cap bytes (472 GiB for RAM ECF4, 440 GiB default)."""
    return WIRED_LIMIT_CAP_RAM_ENGRAM_BYTES if bool(ram_engram) else WIRED_LIMIT_CAP_BYTES

BACKEND_CLI_TO_ENGINE: dict[str, str] = {
    "native": "native_metal41",
    "python": "python_mlx",
}

DECODE_SUBCOMPONENTS_7: tuple[str, ...] = (
    "attention",
    "moe",
    "dense",
    "indexer",
    "mhc",
    "lm_head",
    "engram",
)

# Exact 15 required B=1 stage labels emitted by IntegratedForwardEngine::profile_b1_stages
# (omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm).
REQUIRED_NATIVE_B1_STAGES: tuple[str, ...] = (
    "embed_plus_init_h4",
    "mhc_attn_40l",
    "wq_a_wkv_40l",
    "attn_mid_40l",
    "wq_b_rope_winring_40l",
    "compressor_4l",
    "indexer_proj_8l",
    "p2_decode_attn_40l",
    "wo_a_40l",
    "wo_b_40l",
    "mhc_ffn_40l",
    "gate_plus_p3_b1_40l",
    "engram_gpu_2l",
    "hc_post_3l_and_final_norm",
    "lm_head_1x",
)

REQUIRED_PYTHON_HOOK_BUCKETS: tuple[str, ...] = (
    "mhc",
    "moe",
    "dense",
    "attention",
    "indexer",
    "lm_head",
    "engram",
)


def _log(msg: str) -> None:
    print(f"[Gate2-Bench {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _run_cmd(cmd: list[str], *, allow_error: bool = False) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        if allow_error:
            return ""
        raise RuntimeError(f"Command failed ({cmd}): {exc}") from exc


def _get_omlx_tree_sha(repo_root: Path) -> str:
    """Return the validated 40-hex lowercase git tree SHA for repo_root/omlx."""
    sha = _run_cmd(["git", "-C", str(repo_root), "rev-parse", "HEAD:omlx"])
    if not gate2_bench_kld._HEX40_RE.match(sha):
        raise RuntimeError(f"Invalid omlx tree SHA from git rev-parse HEAD:omlx: {sha!r}")
    return sha


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sidecar_path(npy_path: Path) -> Path:
    return npy_path.with_suffix(".json")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.npy")
    np.save(tmp, arr, allow_pickle=False)
    os.replace(tmp, path)


def _is_pos_finite(val: Any) -> bool:
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
        and float(val) > 0.0
    )


def _is_nonneg_finite(val: Any) -> bool:
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
        and float(val) >= 0.0
    )


def validate_min_tokens(num_prompts: int, cont_len: int, min_tokens: int) -> int:
    """Fail closed if configured KLD token count is below GATE2_MIN_TOKENS."""
    if num_prompts <= 0 or cont_len <= 0:
        raise ValueError(f"num_prompts ({num_prompts}) and cont_len ({cont_len}) must be > 0")
    if min_tokens <= 0:
        raise ValueError(f"min_tokens ({min_tokens}) must be > 0")
    total = int(num_prompts) * int(cont_len)
    if total < int(min_tokens):
        raise ValueError(
            f"KLD token count {total} ({num_prompts}x{cont_len}) < GATE2_MIN_TOKENS={min_tokens}"
        )
    return total


def validate_python_hook_counts(bucket_counts: Mapping[str, int]) -> None:
    """Fail closed if any core Python MLX hook recorded 0 calls."""
    zero_buckets = [b for b in REQUIRED_PYTHON_HOOK_BUCKETS if int(bucket_counts.get(b, 0)) <= 0]
    if zero_buckets:
        raise RuntimeError(
            f"Python MLX decode instrumentation recorded 0 calls for core bucket(s): {zero_buckets}. "
            f"Counts={dict(bucket_counts)}"
        )


def _verify_omlx_from_repo_root(omlx_module: Any) -> Path:
    """Ensure Python imported `omlx` strictly from REPO_ROOT, never another checkout."""
    mod_file = getattr(omlx_module, "__file__", None)
    if not mod_file:
        raise RuntimeError("Imported omlx module has no __file__ attribute")
    resolved = Path(mod_file).resolve()
    repo_resolved = REPO_ROOT.resolve()
    if not resolved.is_relative_to(repo_resolved):
        raise RuntimeError(
            f"Import isolation violation: omlx loaded from {resolved}, expected under {repo_resolved}"
        )
    return resolved


def _resolve_repo_build_ext(find_fn: Any, build_dir: Path) -> Path | None:
    """Return built _v41_metal41_ext*.so strictly inside build_dir, else None.

    Prevents falling back to a stale .so in _RUNTIME_DIR or an external
    OMLX_V41_METAL41_BUILD_DIR so Gate 2 always benchmarks the MR branch build.
    """
    cand = find_fn(build_dir)
    if cand is None:
        return None
    resolved_cand = Path(cand).resolve()
    resolved_dir = build_dir.resolve()
    if not resolved_cand.is_relative_to(resolved_dir):
        _log(
            f"Ignoring extension binary outside {resolved_dir}: {resolved_cand}"
        )
        return None
    return resolved_cand


def _extract_row_text(row: dict[str, Any]) -> str:
    convs = row.get("conversations")
    if isinstance(convs, list) and convs:
        parts = []
        for msg in convs:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).strip()
            content = str(msg.get("content", "")).strip()
            if content:
                parts.append(f"{role}: {content}" if role else content)
        return "\n".join(parts)
    for key in ("text", "prompt", "content"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def resolve_bos_token_id(model_path: Path) -> int:
    """Read bos_token_id from model config.json (defaulting to DeepSeek V4.1's 0)."""
    cfg_path = model_path / "config.json"
    if not cfg_path.is_file():
        return DEFAULT_BOS_TOKEN_ID
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    val = cfg.get("bos_token_id")
    if val is None and isinstance(cfg.get("text_config"), dict):
        val = cfg["text_config"].get("bos_token_id")
    if val is None:
        return DEFAULT_BOS_TOKEN_ID
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"Invalid bos_token_id in {cfg_path}: {val!r}")
    return int(val)


def _ensure_bos(ids: list[int], bos_token_id: int) -> list[int]:
    """Guarantee leading BOS attention-sink token (critical for DeepSeek V4.1)."""
    if not ids or ids[0] != bos_token_id:
        ids = [int(bos_token_id), *ids]
    if ids[0] != bos_token_id:
        raise AssertionError(f"Failed to prepend BOS token {bos_token_id}: got {ids[0]}")
    return ids


def _tokenize_text(tokenizer: Any, text: str, *, bos_token_id: int | None = None) -> list[int]:
    """Support both HuggingFace PreTrainedTokenizer and tokenizers.Tokenizer."""
    enc = tokenizer.encode(text)
    ids = [int(x) for x in (enc.ids if hasattr(enc, "ids") else enc)]
    if bos_token_id is not None:
        ids = _ensure_bos(ids, bos_token_id)
    return ids


def select_val500_prompts(
    val_jsonl: Path,
    tokenizer: Any,
    *,
    num_prompts: int = DEFAULT_NUM_PROMPTS,
    prefix_len: int = DEFAULT_PREFIX_LEN,
    cont_len: int = DEFAULT_CONT_LEN,
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID,
) -> tuple[list[dict[str, Any]], str]:
    """Deterministically select `num_prompts` stratified real prompts from val500.

    Always prepends `bos_token_id` when missing (DeepSeek V4.1 tokenizer_config.json
    sets add_bos_token=False, which otherwise triggers a 20x PPL attention-sink collapse).
    """
    if not val_jsonl.is_file():
        raise FileNotFoundError(f"Validation dataset not found: {val_jsonl}")
    if num_prompts <= 0 or prefix_len <= 0 or cont_len <= 0:
        raise ValueError("num_prompts, prefix_len, and cont_len must be positive integers")

    min_len = prefix_len + cont_len
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with val_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rid = str(row.get("id", "")).strip()
            if not rid:
                continue
            src = str(row.get("source", "unknown")).strip() or "unknown"
            text = _extract_row_text(row)
            if not text:
                continue
            by_source[src].append({"id": rid, "source": src, "text": text})

    for src in by_source:
        by_source[src].sort(key=lambda r: r["id"])

    selected: list[dict[str, Any]] = []
    source_names = sorted(by_source.keys())
    cursors = {src: 0 for src in source_names}
    while len(selected) < num_prompts:
        progressed = False
        for src in source_names:
            if len(selected) >= num_prompts:
                break
            rows = by_source[src]
            cur = cursors[src]
            while cur < len(rows):
                cand = rows[cur]
                cur += 1
                ids = _tokenize_text(tokenizer, cand["text"], bos_token_id=bos_token_id)
                if len(ids) >= min_len:
                    prompt_seq = ids[:min_len]
                    if not prompt_seq or prompt_seq[0] != int(bos_token_id):
                        raise ValueError(
                            f"Prompt {cand['id']} missing leading BOS {bos_token_id}"
                        )
                    selected.append({
                        "id": cand["id"],
                        "source": cand["source"],
                        "token_ids": prompt_seq,
                    })
                    progressed = True
                    break
            cursors[src] = cur
        if not progressed:
            break

    if len(selected) != num_prompts:
        raise RuntimeError(
            f"Only found {len(selected)}/{num_prompts} val500 prompts with >= {min_len} tokens "
            f"in {val_jsonl}"
        )

    manifest = [
        {
            "id": p["id"],
            "source": p["source"],
            "bos_token_id": int(bos_token_id),
            "token_ids": p["token_ids"],
        }
        for p in selected
    ]
    return selected, _sha256_json(manifest)


def build_prefill_tokens(
    val_jsonl: Path,
    tokenizer: Any,
    total_tokens: int,
    *,
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID,
) -> list[int]:
    """Deterministically concatenate real val500 conversations to exact `total_tokens`,
    starting with a single leading `bos_token_id` attention sink.
    """
    if total_tokens <= 0:
        raise ValueError(f"total_tokens must be > 0 (got {total_tokens})")
    if not val_jsonl.is_file():
        raise FileNotFoundError(f"Validation dataset not found: {val_jsonl}")
    rows: list[dict[str, Any]] = []
    with val_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rid = str(row.get("id", "")).strip()
            text = _extract_row_text(row)
            if rid and text:
                rows.append({"id": rid, "text": text})
    rows.sort(key=lambda r: r["id"])

    out: list[int] = [int(bos_token_id)]
    for row in rows:
        row_ids = _tokenize_text(tokenizer, row["text"])
        while row_ids and row_ids[0] == int(bos_token_id):
            row_ids = row_ids[1:]
        out.extend(row_ids)
        if len(out) >= total_tokens:
            result = out[:total_tokens]
            if not result or result[0] != int(bos_token_id):
                raise ValueError(f"Prefill token stream missing leading BOS {bos_token_id}")
            return result
    raise RuntimeError(
        f"val500 yielded only {len(out)} real tokens, need {total_tokens} for prefill benchmark"
    )


def compute_ground_truth_nll_ppl(
    logits: np.ndarray,
    target_ids: Sequence[int],
    *,
    chunk_rows: int = 64,
) -> tuple[float, float]:
    """Compute exact float64 mean negative log-likelihood and perplexity on ground-truth tokens."""
    if chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be > 0 (got {chunk_rows})")
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D [N, V] logits, got {logits.shape}")
    n, v = logits.shape
    if n == 0 or len(target_ids) != n:
        raise ValueError(f"target_ids length {len(target_ids)} != logits rows {n}")
    nll_sum = 0.0
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        q = np.asarray(logits[start:end], dtype=np.float64)
        if not np.all(np.isfinite(q)):
            raise ValueError(f"Non-finite values in logits rows [{start}, {end})")
        t = np.asarray(target_ids[start:end], dtype=np.int64)
        if np.any(t < 0) or np.any(t >= v):
            raise ValueError(f"Target token ID out of range [0, {v}) in rows [{start}, {end})")
        q_shift = q - np.max(q, axis=-1, keepdims=True)
        log_z = np.log(np.sum(np.exp(q_shift), axis=-1))
        rows = np.arange(end - start)
        log_p_target = q_shift[rows, t] - log_z
        nll_sum += float(-np.sum(log_p_target))
    mean_nll = nll_sum / float(n)
    gt_ppl = float(math.exp(min(mean_nll, 709.0)))
    return mean_nll, gt_ppl


def validate_gt_ppl_sanity(gt_ppl: float, max_gt_ppl: float = DEFAULT_MAX_GT_PPL) -> None:
    """Fail closed if ground-truth continuation perplexity signals corruption (e.g. unresident buffers/missing BOS)."""
    if isinstance(max_gt_ppl, bool) or not isinstance(max_gt_ppl, (int, float)) or not math.isfinite(float(max_gt_ppl)) or float(max_gt_ppl) <= 0.0:
        raise ValueError(f"Invalid max_gt_ppl={max_gt_ppl!r}; must be positive finite number")
    if isinstance(gt_ppl, bool) or not isinstance(gt_ppl, (int, float)) or not math.isfinite(float(gt_ppl)) or float(gt_ppl) <= 0.0:
        raise RuntimeError(
            f"Ground-truth perplexity sanity FAIL (non-finite/non-positive gt_ppl={gt_ppl!r}); "
            "refusing to write golden logits or baseline metrics."
        )
    if float(gt_ppl) > float(max_gt_ppl):
        raise RuntimeError(
            f"Ground-truth perplexity sanity FAIL (gt_ppl={float(gt_ppl):.4f} > max_gt_ppl={float(max_gt_ppl):.4f}); "
            "likely cross-slot/state/BOS/residency corruption! Refusing to write golden logits or baseline metrics."
        )


def compute_exact_kld_arrays(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    *,
    chunk_rows: int = 64,
) -> tuple[list[float], list[float], list[bool]]:
    """Compute per-token exact float64 Forward KL(P_ref || Q), Reverse KL(Q || P_ref),
    and argmax match over [N, V] logits using chunked stabilized log_softmax.
    """
    if ref_logits.ndim != 2 or cand_logits.ndim != 2:
        raise ValueError(
            f"Expected 2D [N, V] logits, got ref={ref_logits.shape} cand={cand_logits.shape}"
        )
    if ref_logits.shape != cand_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: ref={ref_logits.shape} vs cand={cand_logits.shape}"
        )
    n, v = ref_logits.shape
    if n == 0 or v == 0:
        raise ValueError(f"Empty logits array: shape={ref_logits.shape}")

    fwd_kl: list[float] = []
    rev_kl: list[float] = []
    matches: list[bool] = []

    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        r = np.asarray(ref_logits[start:end], dtype=np.float64)
        q = np.asarray(cand_logits[start:end], dtype=np.float64)
        if not np.all(np.isfinite(r)):
            raise ValueError(f"Non-finite values in reference logits rows [{start}, {end})")
        if not np.all(np.isfinite(q)):
            raise ValueError(f"Non-finite values in candidate logits rows [{start}, {end})")

        r_shift = r - np.max(r, axis=-1, keepdims=True)
        log_p = r_shift - np.log(np.sum(np.exp(r_shift), axis=-1, keepdims=True))
        p = np.exp(log_p)

        q_shift = q - np.max(q, axis=-1, keepdims=True)
        log_q = q_shift - np.log(np.sum(np.exp(q_shift), axis=-1, keepdims=True))
        q_prob = np.exp(log_q)

        diff = log_p - log_q
        fk = np.sum(p * diff, axis=-1)
        rk = np.sum(q_prob * (-diff), axis=-1)

        fk = np.where((fk < 0.0) & (fk >= -1e-9), 0.0, fk)
        rk = np.where((rk < 0.0) & (rk >= -1e-9), 0.0, rk)
        if np.any(fk < 0.0) or np.any(rk < 0.0):
            raise ValueError(
                f"Materially negative KL in rows [{start}, {end}): "
                f"min_fwd={float(np.min(fk))}, min_rev={float(np.min(rk))}"
            )

        am = np.argmax(r, axis=-1) == np.argmax(q, axis=-1)
        fwd_kl.extend(float(x) for x in fk)
        rev_kl.extend(float(x) for x in rk)
        matches.extend(bool(x) for x in am)

    return fwd_kl, rev_kl, matches


def normalize_decode_components(
    raw_components_ms: Mapping[str, float],
    instrumented_total_ms: float,
    uninstrumented_total_ms: float,
    *,
    host_overhead_base_ms: float = 0.0,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Normalize synced 8-bucket decode costs so they sum precisely to uninstrumented total_step_ms."""
    if not _is_pos_finite(uninstrumented_total_ms):
        raise ValueError(f"Invalid uninstrumented_total_ms={uninstrumented_total_ms!r}")
    if not _is_pos_finite(instrumented_total_ms):
        raise ValueError(f"Invalid instrumented_total_ms={instrumented_total_ms!r}")
    if not _is_nonneg_finite(host_overhead_base_ms):
        raise ValueError(f"Invalid host_overhead_base_ms={host_overhead_base_ms!r}")
    for k in DECODE_SUBCOMPONENTS_7:
        if k not in raw_components_ms:
            raise ValueError(f"Missing decode subcomponent {k!r}")
        if not _is_nonneg_finite(raw_components_ms[k]):
            raise ValueError(f"Invalid raw_components_ms[{k!r}]={raw_components_ms[k]!r}")

    raw_7_sum = sum(float(raw_components_ms[k]) for k in DECODE_SUBCOMPONENTS_7)
    raw_residual_ms = float(instrumented_total_ms) - raw_7_sum - float(host_overhead_base_ms)
    raw_host_total = float(host_overhead_base_ms) + max(raw_residual_ms, 0.0)
    sync_barrier_delta_ms = float(instrumented_total_ms) - float(uninstrumented_total_ms)

    raw_nonneg = {k: max(float(raw_components_ms[k]), 0.0) for k in DECODE_SUBCOMPONENTS_7}
    raw_nonneg["host_overhead"] = max(raw_host_total, 0.0)

    eps_raw = max(raw_7_sum, float(uninstrumented_total_ms), 1.0) * 1e-6
    positive_raw = {k: (v if v > 0.0 else eps_raw) for k, v in raw_nonneg.items()}
    scale = float(uninstrumented_total_ms) / sum(positive_raw.values())

    norm: dict[str, float] = {
        k: round(positive_raw[k] * scale, 6) for k in DECODE_SUBCOMPONENTS_7
    }
    total_rounded = round(float(uninstrumented_total_ms), 6)
    rem = round(total_rounded - sum(norm[k] for k in DECODE_SUBCOMPONENTS_7), 6)
    if rem <= 0.0:
        largest_k = max(DECODE_SUBCOMPONENTS_7, key=lambda k: norm[k])
        need = max(1e-6, round(abs(rem) + 1e-6, 6))
        eps_norm = min(need, round(norm[largest_k] * 0.5, 6))
        norm[largest_k] = round(norm[largest_k] - eps_norm, 6)
        rem = round(total_rounded - sum(norm[k] for k in DECODE_SUBCOMPONENTS_7), 6)
        if rem <= 0.0:
            raise ValueError(
                f"Failed to normalize decode_ms with positive host_overhead "
                f"(total={total_rounded}, rem={rem}, norm={norm})"
            )
    norm["host_overhead"] = rem
    norm["total_step_ms"] = total_rounded

    meta = {
        "instrumented_total_ms": round(float(instrumented_total_ms), 6),
        "uninstrumented_total_ms": total_rounded,
        "subop_sum_ms": round(raw_7_sum, 6),
        "host_overhead_base_ms": round(float(host_overhead_base_ms), 6),
        "raw_residual_ms": round(raw_residual_ms, 6),
        "sync_barrier_delta_ms": round(sync_barrier_delta_ms, 6),
        "normalization_scale": round(scale, 8),
        "raw_synced_components_ms": {
            **{k: round(float(raw_components_ms[k]), 6) for k in DECODE_SUBCOMPONENTS_7},
            "host_overhead_raw": round(float(host_overhead_base_ms) + raw_residual_ms, 6),
        },
        "residual_clamped_to_positive_floor": raw_host_total <= 0.0,
        "zero_components_floored": [k for k, v in raw_nonneg.items() if v <= 0.0],
    }
    return norm, meta


def _validate_native_profile_stage_pairs(
    stage_pairs: Sequence[tuple[str, float]],
    *,
    rep_label: str = "profile_b1_stages",
) -> dict[str, float]:
    """Validate a single profile_b1_stages result (no duplicates, missing, non-finite, or <=0 required)."""
    stage_map: dict[str, float] = {}
    for entry in stage_pairs:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise RuntimeError(f"Malformed {rep_label} entry: {entry!r}")
        label, val = entry
        if not isinstance(label, str) or not label:
            raise RuntimeError(f"Invalid {rep_label} label: {label!r}")
        if label in stage_map:
            raise RuntimeError(f"Duplicate native stage label: {label}")
        if not (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))):
            raise RuntimeError(f"Non-finite {rep_label} value for {label!r}: {val!r}")
        stage_map[label] = float(val)

    missing = [s for s in REQUIRED_NATIVE_B1_STAGES if s not in stage_map]
    if missing:
        raise RuntimeError(
            f"{rep_label} missing required stage label(s): {missing}. "
            f"Observed={sorted(stage_map.keys())}"
        )
    nonpos = [s for s in REQUIRED_NATIVE_B1_STAGES if stage_map[s] <= 0.0]
    if nonpos:
        raise RuntimeError(
            f"{rep_label} returned non-positive timing for required stage(s): "
            f"{ {s: stage_map[s] for s in nonpos} }"
        )
    return stage_map


def _collect_native_profile_stage_medians(
    profile_fn: Any,
    *,
    slot_id: int,
    warmup_iters: int,
    bench_iters: int,
    profile_reps: int,
) -> tuple[list[tuple[str, float]], list[dict[str, float]]]:
    """Run profile_b1_stages `profile_reps` times, validate every rep, return per-stage medians."""
    if isinstance(warmup_iters, bool) or not isinstance(warmup_iters, int) or warmup_iters < 0:
        raise ValueError(f"profile_warmup_iters must be a non-negative int (got {warmup_iters!r})")
    if isinstance(bench_iters, bool) or not isinstance(bench_iters, int) or bench_iters <= 0:
        raise ValueError(f"profile_bench_iters must be a positive int (got {bench_iters!r})")
    if isinstance(profile_reps, bool) or not isinstance(profile_reps, int) or profile_reps <= 0:
        raise ValueError(f"profile_reps must be a positive int (got {profile_reps!r})")

    rep_stage_vals: dict[str, list[float]] = defaultdict(list)
    rep_maps: list[dict[str, float]] = []
    stage_order: list[str] = []
    expected_labels: set[str] | None = None

    for rep_i in range(profile_reps):
        rep_pairs = profile_fn(
            slot_id=slot_id,
            warmup_iters=int(warmup_iters),
            bench_iters=int(bench_iters),
        )
        rep_map = _validate_native_profile_stage_pairs(
            rep_pairs,
            rep_label=f"profile_b1_stages[rep={rep_i}]",
        )
        rep_labels = set(rep_map.keys())
        if expected_labels is None:
            expected_labels = rep_labels
            stage_order = [lbl for lbl, _ in rep_pairs]
        elif rep_labels != expected_labels:
            missing = sorted(expected_labels - rep_labels)
            extra = sorted(rep_labels - expected_labels)
            raise RuntimeError(
                f"profile_b1_stages[rep={rep_i}] stage label set mismatch "
                f"(missing={missing}, extra={extra})"
            )
        rep_maps.append(rep_map)
        for lbl in stage_order:
            rep_stage_vals[lbl].append(rep_map[lbl])

    median_pairs = [
        (lbl, float(np.median(np.asarray(rep_stage_vals[lbl], dtype=np.float64))))
        for lbl in stage_order
    ]
    return median_pairs, rep_maps


def aggregate_native_b1_stages(
    stage_pairs: Sequence[tuple[str, float]],
    total_step_ms: float,
    disk_engram_ms: float = 0.0,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Map exact profile_b1_stages() GPU timings into the 9-key Gate 2 decode_ms schema.

    Fails closed (RuntimeError) if any of the 15 required stage labels is missing,
    non-finite, or <= 0.0.
    """
    if not _is_pos_finite(total_step_ms):
        raise RuntimeError(f"Invalid native total_step_ms={total_step_ms!r}")
    if not _is_nonneg_finite(disk_engram_ms):
        raise RuntimeError(f"Invalid native disk_engram_ms={disk_engram_ms!r}")

    stage_map = _validate_native_profile_stage_pairs(stage_pairs)

    raw_7 = {
        "attention": stage_map["attn_mid_40l"] + stage_map["p2_decode_attn_40l"],
        "dense": (
            stage_map["wq_a_wkv_40l"]
            + stage_map["wq_b_rope_winring_40l"]
            + stage_map["wo_a_40l"]
            + stage_map["wo_b_40l"]
        ),
        "indexer": stage_map["compressor_4l"] + stage_map["indexer_proj_8l"],
        "moe": stage_map["gate_plus_p3_b1_40l"],
        "mhc": (
            stage_map["mhc_attn_40l"]
            + stage_map["mhc_ffn_40l"]
            + stage_map["hc_post_3l_and_final_norm"]
        ),
        "lm_head": stage_map["lm_head_1x"],
        "engram": stage_map["engram_gpu_2l"] + max(0.0, float(disk_engram_ms)),
    }
    embed_ms = stage_map["embed_plus_init_h4"]
    raw_sum_all = sum(raw_7.values()) + embed_ms

    norm_decode, norm_meta = normalize_decode_components(
        raw_7,
        instrumented_total_ms=max(raw_sum_all, float(total_step_ms)),
        uninstrumented_total_ms=float(total_step_ms),
        host_overhead_base_ms=embed_ms,
    )
    norm_meta["profiler"] = "IntegratedForwardEngine.profile_b1_stages"
    norm_meta["disk_engram_ms"] = round(float(disk_engram_ms), 6)
    norm_meta["embed_plus_init_h4_ms"] = round(embed_ms, 6)
    norm_meta["native_b1_stages_sum_ms"] = round(raw_sum_all, 6)
    norm_meta["native_b1_stages_ms"] = {k: round(v, 6) for k, v in stage_map.items()}
    return norm_decode, norm_meta


def save_golden_logits(
    golden_npy: Path,
    logits_f32: np.ndarray,
    *,
    prompt_ids: list[str],
    prompt_sources: list[str],
    prompts_sha256: str,
    prefix_len: int,
    cont_len: int,
    model_path: str,
    git_commit: str,
    val_jsonl: str,
    engine_backend: str,
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID,
    mean_gt_nll: float | None = None,
    gt_ppl: float | None = None,
    ext_so_sha256: str | None = None,
) -> dict[str, Any]:
    """Persist golden FP32 [N, V] logits (.npy) and SHA-256 verified sidecar (.json)."""
    arr = np.ascontiguousarray(logits_f32, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != len(prompt_ids) * cont_len:
        raise ValueError(
            f"Unexpected golden logits shape {arr.shape} for "
            f"{len(prompt_ids)} prompts x {cont_len} cont tokens"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Refusing to save golden logits containing NaN/Inf")

    _atomic_save_npy(golden_npy, arr)
    npy_sha = _sha256_file(golden_npy)
    meta: dict[str, Any] = {
        "schema_version": 3,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "golden_npy": str(golden_npy),
        "npy_sha256": npy_sha,
        "dtype": "float32",
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "tokens_evaluated": int(arr.shape[0]),
        "num_prompts": len(prompt_ids),
        "prefix_len": int(prefix_len),
        "cont_len": int(cont_len),
        "bos_token_id": int(bos_token_id),
        "mean_gt_nll": round(float(mean_gt_nll), 6) if mean_gt_nll is not None else None,
        "gt_ppl": round(float(gt_ppl), 6) if gt_ppl is not None else None,
        "prompt_ids": list(prompt_ids),
        "prompt_sources": list(prompt_sources),
        "prompts_sha256": prompts_sha256,
        "engine_backend": engine_backend,
        "ext_so_sha256": ext_so_sha256,
        "model_path": model_path,
        "val_jsonl": val_jsonl,
        "baseline_commit": git_commit,
    }
    _atomic_write_text(_sidecar_path(golden_npy), json.dumps(meta, indent=2) + "\n")
    return meta


def load_and_verify_golden_logits(
    golden_npy: Path,
    *,
    expected_prompt_ids: list[str],
    expected_prompts_sha256: str,
    expected_tokens: int,
    expected_prefix_len: int,
    expected_cont_len: int,
    expected_engine_backend: str,
    expected_bos_token_id: int = DEFAULT_BOS_TOKEN_ID,
    expected_vocab: int | None = None,
    verify_npy_sha256: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fail-closed loader for cached golden FP32 logits (.npy mmap) + sidecar (.json)."""
    sidecar = _sidecar_path(golden_npy)
    if not golden_npy.is_file():
        raise FileNotFoundError(
            f"Golden reference logits file missing: {golden_npy}. "
            "Run once on baseline main with --generate-golden."
        )
    if not sidecar.is_file():
        raise FileNotFoundError(
            f"Golden reference metadata sidecar missing: {sidecar}. "
            "Regenerate with --generate-golden."
        )
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    if meta.get("prompt_ids") != expected_prompt_ids:
        raise ValueError(
            "Golden prompt_ids mismatch against current val500 selection; "
            "regenerate golden logits on matching dataset/parameters."
        )
    if meta.get("prompts_sha256") != expected_prompts_sha256:
        raise ValueError(
            f"Golden prompts_sha256 mismatch ({meta.get('prompts_sha256')} != {expected_prompts_sha256})"
        )
    if int(meta.get("prefix_len", -1)) != int(expected_prefix_len):
        raise ValueError(
            f"Golden prefix_len mismatch ({meta.get('prefix_len')} != {expected_prefix_len})"
        )
    if int(meta.get("cont_len", -1)) != int(expected_cont_len):
        raise ValueError(
            f"Golden cont_len mismatch ({meta.get('cont_len')} != {expected_cont_len})"
        )
    got_bos = meta.get("bos_token_id")
    if isinstance(got_bos, bool) or not isinstance(got_bos, int) or got_bos != int(expected_bos_token_id):
        raise ValueError(
            f"Golden bos_token_id mismatch ({got_bos!r} != {int(expected_bos_token_id)!r})"
        )
    if meta.get("engine_backend") != expected_engine_backend:
        raise ValueError(
            f"Golden engine_backend mismatch ({meta.get('engine_backend')!r} != {expected_engine_backend!r})"
        )
    shape = meta.get("shape")
    if not isinstance(shape, list) or len(shape) != 2 or int(shape[0]) != expected_tokens:
        raise ValueError(f"Golden shape {shape!r} does not match expected tokens={expected_tokens}")
    if expected_vocab is not None and int(shape[1]) != expected_vocab:
        raise ValueError(f"Golden vocab {shape[1]} != expected vocab {expected_vocab}")

    if verify_npy_sha256:
        want_sha = meta.get("npy_sha256")
        if not want_sha or not isinstance(want_sha, str):
            raise ValueError(f"Golden sidecar missing npy_sha256: {sidecar}")
        got_sha = _sha256_file(golden_npy)
        if got_sha != want_sha:
            raise ValueError(
                f"Golden logits SHA-256 mismatch ({got_sha} != {want_sha}); cache corrupted!"
            )

    arr = np.load(golden_npy, mmap_mode="r", allow_pickle=False)
    if arr.dtype != np.float32 or list(arr.shape) != [int(shape[0]), int(shape[1])]:
        raise ValueError(
            f"Loaded golden array dtype/shape mismatch: {arr.dtype} {list(arr.shape)} vs float32 {shape}"
        )
    return arr, meta


def _eval_any(mx: Any, obj: Any) -> None:
    if isinstance(obj, mx.array):
        mx.eval(obj)
    elif isinstance(obj, (tuple, list)):
        arrs = [x for x in obj if isinstance(x, mx.array)]
        if arrs:
            mx.eval(*arrs)


def _extract_native_slot_id(cache: Any) -> int:
    """Read the active native StatePool slot ID attached to cache[0]."""
    if not cache:
        raise RuntimeError("Native decode cache is empty; cannot extract _v41_native_slot_id")
    c0 = cache[0]
    sid = getattr(c0, "_v41_native_slot_id", None)
    if sid is None:
        rows = getattr(c0, "_rows", None)
        if rows:
            sid = getattr(rows[0], "_v41_native_slot_id", None)
    if sid is None or int(sid) < 0:
        raise RuntimeError(
            f"Native Metal 4.1 cache[0] missing valid _v41_native_slot_id (got {sid!r})"
        )
    return int(sid)


def _release_cache(mx: Any, native_eng: Any, cache: Any) -> None:
    if native_eng is not None and cache is not None:
        try:
            native_eng.free_cache_slots(cache)
        except Exception as exc:
            _log(f"free_cache_slots warning: {exc}")
    del cache
    mx.clear_cache()


def _measure_decode_native(
    mx: Any,
    lm: Any,
    native_eng: Any,
    prompt_ids: list[int],
    *,
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID,
    warmup_steps: int = 5,
    timed_steps: int = 15,
    profile_warmup_iters: int = 10,
    profile_bench_iters: int = 25,
    profile_reps: int = 3,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Measure uninstrumented B=1 decode step time + native profile_b1_stages breakdown."""
    cache = lm.make_cache()
    try:
        seed_seq = prompt_ids[:128]
        if not seed_seq or seed_seq[0] != int(bos_token_id):
            raise ValueError(
                f"Native decode seed prompt missing BOS {bos_token_id}"
            )
        prefill_inp = mx.array([seed_seq], dtype=mx.int32)
        logits = lm(prefill_inp, cache=cache, skip_logits=False)
        mx.eval(logits)
        next_tok = int(mx.argmax(logits[0, -1]).item())

        for _ in range(warmup_steps):
            logits = lm(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            mx.eval(logits)
            next_tok = int(mx.argmax(logits[0, -1]).item())

        uninst_ms: list[float] = []
        disk_engram_samples: list[float] = []
        for _ in range(timed_steps):
            mx.synchronize()
            t0 = time.perf_counter()
            logits = lm(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            mx.eval(logits)
            mx.synchronize()
            uninst_ms.append((time.perf_counter() - t0) * 1000.0)
            tel = getattr(native_eng, "_last_forward_telemetry", None) or {}
            de = tel.get("disk_engram_ms", 0.0)
            if _is_nonneg_finite(de):
                disk_engram_samples.append(float(de))
            next_tok = int(mx.argmax(logits[0, -1]).item())

        total_step_ms = float(np.median(np.asarray(uninst_ms, dtype=np.float64)))
        disk_engram_ms = (
            float(np.median(np.asarray(disk_engram_samples, dtype=np.float64)))
            if disk_engram_samples
            else 0.0
        )

        slot_id = _extract_native_slot_id(cache)
        _log(
            f"Calling native_eng._integrated.profile_b1_stages("
            f"slot_id={slot_id}, warmup_iters={profile_warmup_iters}, "
            f"bench_iters={profile_bench_iters}, reps={profile_reps})"
        )
        stage_pairs, rep_maps = _collect_native_profile_stage_medians(
            native_eng._integrated.profile_b1_stages,
            slot_id=slot_id,
            warmup_iters=int(profile_warmup_iters),
            bench_iters=int(profile_bench_iters),
            profile_reps=int(profile_reps),
        )
        norm_decode, norm_meta = aggregate_native_b1_stages(
            stage_pairs,
            total_step_ms=total_step_ms,
            disk_engram_ms=disk_engram_ms,
        )
        norm_meta["slot_id"] = slot_id
        norm_meta["uninst_samples_ms"] = [round(x, 4) for x in uninst_ms]
        norm_meta["disk_engram_samples_ms"] = [round(x, 4) for x in disk_engram_samples]
        norm_meta["profile_warmup_iters"] = int(profile_warmup_iters)
        norm_meta["profile_bench_iters"] = int(profile_bench_iters)
        norm_meta["profile_reps"] = int(profile_reps)
        norm_meta["profile_rep_stages_ms"] = [
            {k: round(v, 6) for k, v in rm.items()} for rm in rep_maps
        ]
        return norm_decode, norm_meta
    finally:
        _release_cache(mx, native_eng, cache)


def _measure_decode_python(
    mx: Any,
    lm: Any,
    prompt_ids: list[int],
    *,
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID,
    warmup_steps: int = 5,
    timed_steps: int = 15,
    profile_steps: int = 5,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Measure uninstrumented total_step_ms + synced 7-bucket breakdown via Python MLX hooks."""
    seed_seq = prompt_ids[:128]
    if not seed_seq or seed_seq[0] != int(bos_token_id):
        raise ValueError(
            f"Python decode seed prompt missing BOS {bos_token_id}"
        )
    from omlx.patches.deepseek_v41 import decode_fused as DF
    from omlx.patches.deepseek_v41 import decode_moe as DM
    from omlx.patches.deepseek_v41 import language as DLANG

    cache = lm.make_cache()
    prefill_inp = mx.array([seed_seq], dtype=mx.int32)
    logits = lm(prefill_inp, cache=cache)
    mx.eval(logits)
    next_tok = int(mx.argmax(logits[0, -1]).item())

    for _ in range(warmup_steps):
        logits = lm(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
        mx.eval(logits)
        next_tok = int(mx.argmax(logits[0, -1]).item())

    uninst_ms: list[float] = []
    for _ in range(timed_steps):
        mx.synchronize()
        t0 = time.perf_counter()
        logits = lm(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
        mx.eval(logits)
        mx.synchronize()
        uninst_ms.append((time.perf_counter() - t0) * 1000.0)
        next_tok = int(mx.argmax(logits[0, -1]).item())

    uninst_median = float(np.median(np.asarray(uninst_ms, dtype=np.float64)))

    engram_id_map = {
        id(lm.layers[lid].engram): lid for lid in lm._config.engram_layer_ids
    }
    orig = {
        "mix": DF.mix,
        "gemv_fp8": DF.gemv_fp8,
        "attn_mid": DF.attn_mid,
        "wqb_rope": DF.wqb_rope,
        "compress_index": DF.compress_index,
        "split_attention": DF.split_attention,
        "woa": DF.woa,
        "hc_post": DF.hc_post,
        "fused_decode_moe": DM.fused_decode_moe,
        "fused_decode_moe_nb": DM.fused_decode_moe_nb,
        "project_logits": DLANG.project_logits,
        "engram_call": DLANG.Engram.__call__,
    }

    acc: dict[str, float] = defaultdict(float)
    timings: dict[str, list[float]] = defaultdict(list)
    call_counts: dict[str, int] = defaultdict(int)

    def _sync_wrap(bucket: str, fn: Any):
        def _wrapped(*args: Any, **kwargs: Any):
            mx.synchronize()
            t0 = time.perf_counter()
            res = fn(*args, **kwargs)
            _eval_any(mx, res)
            mx.synchronize()
            acc[bucket] += (time.perf_counter() - t0) * 1000.0
            call_counts[bucket] += 1
            return res

        return _wrapped

    def _wrap_gemv_fp8(x: Any, a: Any, b: Any = None, tiles: bool = False):
        key = "dense_qakv" if b is not None else "dense_wob"
        mx.synchronize()
        t0 = time.perf_counter()
        res = orig["gemv_fp8"](x, a, b, tiles)
        _eval_any(mx, res)
        mx.synchronize()
        acc[key] += (time.perf_counter() - t0) * 1000.0
        call_counts[key] += 1
        return res

    def _wrap_mix(blk: Any, kind: str, *args: Any, **kwargs: Any):
        key = f"mhc_mix_{kind}"
        mx.synchronize()
        t0 = time.perf_counter()
        res = orig["mix"](blk, kind, *args, **kwargs)
        _eval_any(mx, res)
        mx.synchronize()
        acc[key] += (time.perf_counter() - t0) * 1000.0
        call_counts[key] += 1
        return res

    def _wrap_engram(self_eng: Any, *args: Any, **kwargs: Any):
        lid = engram_id_map.get(id(self_eng))
        if lid is None:
            return orig["engram_call"](self_eng, *args, **kwargs)
        mx.synchronize()
        t0 = time.perf_counter()
        res = orig["engram_call"](self_eng, *args, **kwargs)
        _eval_any(mx, res)
        mx.synchronize()
        acc["engram"] += (time.perf_counter() - t0) * 1000.0
        call_counts[f"engram_L{lid}"] += 1
        return res

    try:
        DF.mix = _wrap_mix
        DF.gemv_fp8 = _wrap_gemv_fp8
        DF.attn_mid = _sync_wrap("attn_mid", orig["attn_mid"])
        DF.wqb_rope = _sync_wrap("dense_wqb_rope", orig["wqb_rope"])
        DF.compress_index = _sync_wrap("indexer", orig["compress_index"])
        DF.split_attention = _sync_wrap("attn_split_sdpa", orig["split_attention"])
        DF.woa = _sync_wrap("dense_woa", orig["woa"])
        DF.hc_post = _sync_wrap("mhc_hc_post", orig["hc_post"])
        DM.fused_decode_moe = _sync_wrap("moe", orig["fused_decode_moe"])
        DM.fused_decode_moe_nb = _sync_wrap("moe", orig["fused_decode_moe_nb"])
        DLANG.project_logits = _sync_wrap("lm_head", orig["project_logits"])
        DLANG.Engram.__call__ = _wrap_engram

        for _ in range(profile_steps):
            acc.clear()
            call_counts.clear()
            mx.synchronize()
            t0 = time.perf_counter()
            logits = lm(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            mx.eval(logits)
            mx.synchronize()
            acc["instrumented_total_ms"] = (time.perf_counter() - t0) * 1000.0
            next_tok = int(mx.argmax(logits[0, -1]).item())
            for k, v in acc.items():
                timings[k].append(v)
    finally:
        DF.mix = orig["mix"]
        DF.gemv_fp8 = orig["gemv_fp8"]
        DF.attn_mid = orig["attn_mid"]
        DF.wqb_rope = orig["wqb_rope"]
        DF.compress_index = orig["compress_index"]
        DF.split_attention = orig["split_attention"]
        DF.woa = orig["woa"]
        DF.hc_post = orig["hc_post"]
        DM.fused_decode_moe = orig["fused_decode_moe"]
        DM.fused_decode_moe_nb = orig["fused_decode_moe_nb"]
        DLANG.project_logits = orig["project_logits"]
        DLANG.Engram.__call__ = orig["engram_call"]

    bucket_counts = {
        "mhc": call_counts.get("mhc_mix_attn", 0) + call_counts.get("mhc_mix_ffn", 0) + call_counts.get("mhc_hc_post", 0),
        "moe": call_counts.get("moe", 0),
        "dense": call_counts.get("dense_qakv", 0) + call_counts.get("dense_wqb_rope", 0) + call_counts.get("dense_woa", 0) + call_counts.get("dense_wob", 0),
        "attention": call_counts.get("attn_mid", 0) + call_counts.get("attn_split_sdpa", 0),
        "indexer": call_counts.get("indexer", 0),
        "lm_head": call_counts.get("lm_head", 0),
        "engram": sum(v for k, v in call_counts.items() if k.startswith("engram_L")),
    }
    validate_python_hook_counts(bucket_counts)

    def _med(key: str) -> float:
        vals = timings.get(key)
        return float(np.median(np.asarray(vals, dtype=np.float64))) if vals else 0.0

    raw_components = {
        "attention": _med("attn_mid") + _med("attn_split_sdpa"),
        "moe": _med("moe"),
        "dense": _med("dense_qakv") + _med("dense_wqb_rope") + _med("dense_woa") + _med("dense_wob"),
        "indexer": _med("indexer"),
        "mhc": _med("mhc_mix_attn") + _med("mhc_mix_ffn") + _med("mhc_hc_post"),
        "lm_head": _med("lm_head"),
        "engram": _med("engram"),
    }
    inst_total_ms = _med("instrumented_total_ms")
    norm_decode, norm_meta = normalize_decode_components(
        raw_components, inst_total_ms, uninst_median
    )
    norm_meta["profiler"] = "python_mlx_synced_hooks"
    norm_meta["uninst_samples_ms"] = [round(x, 4) for x in uninst_ms]
    norm_meta["call_counts_last_profile_step"] = dict(call_counts)
    norm_meta["bucket_call_counts_last_profile_step"] = bucket_counts
    del cache
    mx.clear_cache()
    return norm_decode, norm_meta


def compute_incremental_kld_if_requested(
    parent_golden_npy: str,
    cand_logits: np.ndarray,
    *,
    prompt_ids: list[str],
    prompts_sha256: str,
    expected_tokens: int,
    prefix_len: int,
    cont_len: int,
    engine_backend: str,
    bos_token_id: int,
    vocab_size: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Compute per-MR incremental KLD vs parent-tip golden logits when requested."""
    parent_npy_raw = (parent_golden_npy or "").strip()
    if not parent_npy_raw:
        return None, None
    parent_mmap, parent_golden_meta = load_and_verify_golden_logits(
        Path(parent_npy_raw),
        expected_prompt_ids=prompt_ids,
        expected_prompts_sha256=prompts_sha256,
        expected_tokens=expected_tokens,
        expected_prefix_len=prefix_len,
        expected_cont_len=cont_len,
        expected_engine_backend=engine_backend,
        expected_bos_token_id=bos_token_id,
        expected_vocab=vocab_size,
        verify_npy_sha256=True,
    )
    inc_fwd, inc_rev, inc_matches = compute_exact_kld_arrays(parent_mmap, cand_logits)
    inc_kld = gate2_bench_kld.compute_kld_summary(inc_fwd, inc_rev, inc_matches)
    return inc_kld, parent_golden_meta


def _measure_decode_b4_native(
    mx: Any,
    lm: Any,
    native_eng: Any,
    prompt_ids: list[int],
    *,
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID,
    warmup_steps: int = 4,
    timed_steps: int = 16,
    batch_size: int = 4,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Measure B=4 concurrent native decode step_ms and aggregate tok/s on 4 active slots."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive int (got {batch_size!r})")
    if isinstance(timed_steps, bool) or not isinstance(timed_steps, int) or timed_steps <= 0:
        raise ValueError(f"timed_steps must be a positive int (got {timed_steps!r})")
    if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 0:
        raise ValueError(f"warmup_steps must be a non-negative int (got {warmup_steps!r})")
    fwd_batch = getattr(native_eng, "forward_verify_batch", None)
    if not callable(fwd_batch):
        raise RuntimeError(
            "Native engine missing forward_verify_batch(); cannot measure B=4 concurrent decode."
        )
    row_caches: list[Any] = []
    try:
        cur_tokens: list[int] = []
        for s_idx in range(batch_size):
            cc = lm.make_cache()
            row_caches.append(cc)
            start = s_idx * 16
            seed_body = prompt_ids[start + 1 : start + 128]
            seed_seq = [int(bos_token_id), *seed_body] if start > 0 else prompt_ids[:128]
            if not seed_seq or seed_seq[0] != int(bos_token_id):
                raise ValueError(f"B=4 seed slot {s_idx} missing leading BOS {bos_token_id}")
            logits = lm(mx.array([seed_seq], dtype=mx.int32), cache=cc, skip_logits=False)
            mx.eval(logits)
            cur_tokens.append(int(mx.argmax(logits[0, -1]).item()))
            del logits

        for _ in range(warmup_steps):
            inp = mx.array([[t] for t in cur_tokens], dtype=mx.int32)
            out_logits, _extra, _aux = fwd_batch(
                inp, row_caches, skip_logits=False, use_tree_verify=False
            )
            mx.eval(out_logits)
            cur_tokens = [int(mx.argmax(out_logits[i, -1]).item()) for i in range(batch_size)]
            del out_logits

        samples_ms: list[float] = []
        for _ in range(timed_steps):
            inp = mx.array([[t] for t in cur_tokens], dtype=mx.int32)
            mx.synchronize()
            t0 = time.perf_counter()
            out_logits, _extra, _aux = fwd_batch(
                inp, row_caches, skip_logits=False, use_tree_verify=False
            )
            mx.eval(out_logits)
            mx.synchronize()
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
            cur_tokens = [int(mx.argmax(out_logits[i, -1]).item()) for i in range(batch_size)]
            del out_logits

        step_ms = float(np.median(np.asarray(samples_ms, dtype=np.float64)))
        if not _is_pos_finite(step_ms):
            raise RuntimeError(f"Invalid B=4 step_ms={step_ms!r}")
        agg_tok_s = float(batch_size) * 1000.0 / step_ms
        return (
            {
                "step_ms": round(step_ms, 6),
                "agg_tok_s": round(agg_tok_s, 4),
            },
            {
                "batch_size": int(batch_size),
                "warmup_steps": int(warmup_steps),
                "timed_steps": int(timed_steps),
                "samples_ms": [round(x, 4) for x in samples_ms],
            },
        )
    finally:
        for cc in row_caches:
            _release_cache(mx, native_eng, cc)


def _measure_prefill(
    mx: Any,
    lm: Any,
    native_eng: Any,
    prefill_tokens_16k: list[int],
    *,
    reps: int = 3,
    measure_ced: bool = False,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Measure cold M=4096 prefill (skip_logits=True) and cold 16,384 (4x4096) prefill."""
    if isinstance(reps, bool) or not isinstance(reps, int) or reps <= 0:
        raise ValueError(f"prefill reps must be a positive int (got {reps!r})")
    inp_4k = mx.array([prefill_tokens_16k[:4096]], dtype=mx.int32)
    wc = lm.make_cache()
    try:
        out_w = lm(inp_4k, cache=wc, skip_logits=True)
        mx.eval(out_w)
        del out_w
    finally:
        _release_cache(mx, native_eng, wc)

    m4096_ms: list[float] = []
    for _ in range(reps):
        cc = lm.make_cache()
        try:
            mx.synchronize()
            t0 = time.perf_counter()
            out = lm(inp_4k, cache=cc, skip_logits=True)
            mx.eval(out)
            mx.synchronize()
            m4096_ms.append((time.perf_counter() - t0) * 1000.0)
            del out
        finally:
            _release_cache(mx, native_eng, cc)
    m4096_med_ms = float(np.median(np.asarray(m4096_ms, dtype=np.float64)))
    if not _is_pos_finite(m4096_med_ms):
        raise RuntimeError(f"Invalid m4096_med_ms={m4096_med_ms!r}")
    m4096_tps = 4096.0 * 1000.0 / m4096_med_ms

    long_ms: list[float] = []
    last_chunk_ms: list[float] = []
    for _ in range(reps):
        cc = lm.make_cache()
        chunks_t: list[float] = []
        try:
            mx.synchronize()
            t_all0 = time.perf_counter()
            out = None
            for ci in range(4):
                s = ci * 4096
                chunk = mx.array([prefill_tokens_16k[s : s + 4096]], dtype=mx.int32)
                skip = ci < 3
                t0 = time.perf_counter()
                out = lm(chunk, cache=cc, skip_logits=skip)
                mx.eval(out)
                mx.synchronize()
                chunks_t.append((time.perf_counter() - t0) * 1000.0)
            long_ms.append((time.perf_counter() - t_all0) * 1000.0)
            last_chunk_ms = chunks_t
            del out
        finally:
            _release_cache(mx, native_eng, cc)
    long_med_ms = float(np.median(np.asarray(long_ms, dtype=np.float64)))
    if not _is_pos_finite(long_med_ms):
        raise RuntimeError(f"Invalid long_med_ms={long_med_ms!r}")
    long_tps = 16384.0 * 1000.0 / long_med_ms

    prefill_tok_s = {
        "m4096": round(m4096_tps, 4),
        "long_ctx": round(long_tps, 4),
    }
    meta = {
        "m4096_samples_ms": [round(x, 4) for x in m4096_ms],
        "m4096_median_ms": round(m4096_med_ms, 4),
        "long_ctx_samples_ms": [round(x, 4) for x in long_ms],
        "long_ctx_median_ms": round(long_med_ms, 4),
        "long_ctx_last_rep_chunk_ms": [round(x, 4) for x in last_chunk_ms],
    }
    if measure_ced:
        ced_4k_ms: list[float] = []
        for _ in range(reps):
            cc = lm.make_cache()
            try:
                mx.synchronize()
                t0 = time.perf_counter()
                out = lm(inp_4k, cache=cc, skip_logits=True, lossless_ced_prefill=True)
                mx.eval(out)
                mx.synchronize()
                ced_4k_ms.append((time.perf_counter() - t0) * 1000.0)
                del out
            finally:
                _release_cache(mx, native_eng, cc)
        ced_4k_med = float(np.median(np.asarray(ced_4k_ms, dtype=np.float64)))
        if not _is_pos_finite(ced_4k_med):
            raise RuntimeError(f"Invalid m4096_ced_med_ms={ced_4k_med!r}")
        prefill_tok_s["m4096_ced"] = round(4096.0 * 1000.0 / ced_4k_med, 4)

        ced_long_ms: list[float] = []
        for _ in range(reps):
            cc = lm.make_cache()
            try:
                mx.synchronize()
                t_all0 = time.perf_counter()
                out = None
                for ci in range(4):
                    s = ci * 4096
                    chunk = mx.array([prefill_tokens_16k[s : s + 4096]], dtype=mx.int32)
                    out = lm(
                        chunk,
                        cache=cc,
                        skip_logits=(ci < 3),
                        lossless_ced_prefill=True,
                        next_prefill_tokens=(4096 * (3 - ci)),
                        ced_total_prompt_len=16384,
                    )
                    mx.eval(out)
                    mx.synchronize()
                ced_long_ms.append((time.perf_counter() - t_all0) * 1000.0)
                del out
            finally:
                _release_cache(mx, native_eng, cc)
        ced_long_med = float(np.median(np.asarray(ced_long_ms, dtype=np.float64)))
        if not _is_pos_finite(ced_long_med):
            raise RuntimeError(f"Invalid long_ctx_ced_med_ms={ced_long_med!r}")
        prefill_tok_s["long_ctx_ced"] = round(16384.0 * 1000.0 / ced_long_med, 4)
        meta["m4096_ced_samples_ms"] = [round(x, 4) for x in ced_4k_ms]
        meta["m4096_ced_median_ms"] = round(ced_4k_med, 4)
        meta["long_ctx_ced_samples_ms"] = [round(x, 4) for x in ced_long_ms]
        meta["long_ctx_ced_median_ms"] = round(ced_long_med, 4)
    return prefill_tok_s, meta


def _collect_teacher_forced_logits(
    mx: Any,
    lm: Any,
    native_eng: Any,
    prompts: list[dict[str, Any]],
    *,
    prefix_len: int,
    cont_len: int,
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID,
) -> tuple[np.ndarray, list[int]]:
    """Run exact full-vocab FP32 teacher-forced forward passes on selected val500 prompts."""
    os.environ["OMLX_V41_SHORTLIST_HEAD"] = "0"
    vocab_size = int(lm._config.vocab_size)
    total_tokens = len(prompts) * cont_len
    out = np.empty((total_tokens, vocab_size), dtype=np.float32)
    target_ids: list[int] = []

    for idx, p in enumerate(prompts):
        ids = p["token_ids"]
        if len(ids) < prefix_len + cont_len:
            raise ValueError(
                f"Prompt {p['id']} too short ({len(ids)} < {prefix_len + cont_len})"
            )
        seq = ids[: prefix_len + cont_len]
        if not seq or seq[0] != int(bos_token_id):
            raise ValueError(
                f"Prompt {p['id']} missing leading BOS token {bos_token_id} (got {seq[0] if seq else None})"
            )
        # Position t predicts token t+1; slice [prefix_len-1 : prefix_len+cont_len-1]
        # predicts seq[prefix_len : prefix_len+cont_len].
        target_ids.extend(int(t) for t in seq[prefix_len : prefix_len + cont_len])
        cc = lm.make_cache()
        try:
            inp = mx.array([seq], dtype=mx.int32)
            logits = lm(inp, cache=cc, skip_logits=False)
            sliced = logits[0, prefix_len - 1 : prefix_len + cont_len - 1, :].astype(mx.float32)
            mx.eval(sliced)
            arr = np.asarray(sliced, dtype=np.float32)
            if arr.shape != (cont_len, vocab_size):
                raise RuntimeError(
                    f"Unexpected teacher-forced slice shape {arr.shape}, expected {(cont_len, vocab_size)}"
                )
            out[idx * cont_len : (idx + 1) * cont_len] = arr
            del logits, sliced
        finally:
            _release_cache(mx, native_eng, cc)

    return out, target_ids


def run_live_benchmark(args: argparse.Namespace) -> int:
    """Execute real Mac Studio GPU benchmark & exact KLD evaluation."""
    expected_tokens = validate_min_tokens(args.num_prompts, args.cont_len, args.min_tokens)
    engine_backend = BACKEND_CLI_TO_ENGINE[args.backend]

    # Set backend selection env BEFORE importing omlx.
    os.environ["OMLX_V41_NATIVE_METAL41"] = "1" if args.backend == "native" else "0"
    os.environ["OMLX_V41_SHORTLIST_HEAD"] = "0"

    import mlx.core as mx
    import omlx

    omlx_file = _verify_omlx_from_repo_root(omlx)
    _log(f"Verified omlx import isolation: {omlx_file}")

    from omlx.patches.deepseek_v41.loading import load
    from omlx.patches.deepseek_v41.metal41_engine import find_extension_binary

    ext_so_path: Path | None = None
    ext_so_sha256: str | None = None
    if args.backend == "native":
        build_dir = (REPO_ROOT / "build").resolve()
        os.environ["OMLX_V41_METAL41_BUILD_DIR"] = str(build_dir)
        ext_so_path = _resolve_repo_build_ext(find_extension_binary, build_dir)
        if ext_so_path is None:
            if not args.auto_build_ext:
                raise FileNotFoundError(
                    f"Native Metal 4.1 extension (_v41_metal41_ext*.so) not found strictly inside {build_dir}. "
                    "Build via omlx/native/deepseek_v41_metal41/runtime/build_ext.py or pass --auto-build-ext."
                )
            build_script = REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/build_ext.py"
            _log(f"Building native extension via {build_script}...")
            subprocess.run([sys.executable, str(build_script)], cwd=REPO_ROOT, check=True)
            ext_so_path = _resolve_repo_build_ext(find_extension_binary, build_dir)
            if ext_so_path is None:
                raise FileNotFoundError(
                    f"build_ext.py completed but extension missing strictly inside {build_dir}"
                )
        ext_so_sha256 = _sha256_file(ext_so_path)
        _log(f"Verified native extension: {ext_so_path} (sha256={ext_so_sha256[:16]}...)")

    model_path = Path(args.model_path)
    val_jsonl = Path(args.val_jsonl)
    golden_npy = Path(args.golden_npy)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path

    if not model_path.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_path}")
    if not val_jsonl.is_file():
        raise FileNotFoundError(f"Validation dataset not found: {val_jsonl}")

    max_rec = int(mx.device_info()["max_recommended_working_set_size"])
    target_wired = min(max_rec, _resolve_wired_limit_cap_bytes(bool(args.ram_engram)))
    _prev_wired: int | None = None
    model = None
    try:
        _prev_wired = mx.set_wired_limit(target_wired)
        _log(
            f"Wired limit set to {target_wired / (1024**3):.2f} GiB "
            f"(previous={_prev_wired / (1024**3):.2f} GiB)"
        )
        t_load0 = time.perf_counter()
        engram_ssd = not bool(args.ram_engram)
        want_native = args.backend == "native"
        _log(
            f"Loading {model_path} (backend={engine_backend}, engram_ssd_offload={engram_ssd}, "
            f"native_metal41_only={want_native}, preserve_mtp=False, ced_prefill=False, a8_prefill=False)"
        )
        model, processor = load(
            str(model_path),
            engram_ssd_offload=engram_ssd,
            preserve_mtp=False,
            ced_prefill=False,
            a8_prefill=False,
            native_metal41_only=want_native,
        )
        load_s = time.perf_counter() - t_load0
        lm = model.language_model
        tok = processor.tokenizer
        vocab_size = int(lm._config.vocab_size)

        native_eng = getattr(lm, "_native_metal41_engine", None)
        if want_native:
            if native_eng is None or not bool(getattr(native_eng, "has_loaded_weights", False)):
                raise RuntimeError(
                    "Requested --backend native, but lm._native_metal41_engine is missing or has_loaded_weights=False "
                    "(refusing silent fallback to Python MLX)."
                )
        else:
            if native_eng is not None and bool(getattr(native_eng, "has_loaded_weights", False)):
                raise RuntimeError(
                    "Requested --backend python, but native Metal 4.1 engine loaded unexpectedly."
                )
            native_eng = None

        bos_token_id = resolve_bos_token_id(model_path)
        _log(f"Loaded in {load_s:.2f}s (backend={engine_backend}, vocab_size={vocab_size}, bos_token_id={bos_token_id})")

        prompts, prompts_sha = select_val500_prompts(
            val_jsonl,
            tok,
            num_prompts=args.num_prompts,
            prefix_len=args.prefix_len,
            cont_len=args.cont_len,
            bos_token_id=bos_token_id,
        )
        prompt_ids = [p["id"] for p in prompts]
        prompt_sources = [p["source"] for p in prompts]

        if not args.generate_golden:
            ref_logits_mmap, golden_meta = load_and_verify_golden_logits(
                golden_npy,
                expected_prompt_ids=prompt_ids,
                expected_prompts_sha256=prompts_sha,
                expected_tokens=expected_tokens,
                expected_prefix_len=args.prefix_len,
                expected_cont_len=args.cont_len,
                expected_engine_backend=engine_backend,
                expected_bos_token_id=bos_token_id,
                expected_vocab=vocab_size,
                verify_npy_sha256=True,
            )
            _log(f"Verified golden logits cache: {golden_npy} shape={golden_meta['shape']}")
        else:
            ref_logits_mmap = None
            golden_meta = {}

        prefill_tokens_16k = build_prefill_tokens(
            val_jsonl, tok, 16384, bos_token_id=bos_token_id
        )
        if not prefill_tokens_16k or prefill_tokens_16k[0] != int(bos_token_id):
            raise ValueError(f"Prefill token stream missing leading BOS {bos_token_id}")

        # Warm GPU clocks/fabric via prefill before B=1/B=4 decode & profile_b1_stages.
        ced_supported_fn = getattr(getattr(lm, "_config", None), "ced_layout_supported", None)
        measure_ced = not bool(args.no_ced_prefill) and (
            bool(args.ced_prefill)
            or bool(native_eng is not None and getattr(native_eng, "_lossless_ced_enabled", False))
            or bool(callable(ced_supported_fn) and ced_supported_fn())
        )
        _log(f"Measuring cold M=4096 and 16K (4x4096) prefill throughput (measure_ced={measure_ced})...")
        prefill_tok_s, prefill_meta = _measure_prefill(
            mx, lm, native_eng, prefill_tokens_16k, reps=args.prefill_reps, measure_ced=measure_ced
        )
        _log(
            f"Prefill m4096={prefill_tok_s['m4096']:.2f} tok/s, "
            f"long_ctx={prefill_tok_s['long_ctx']:.2f} tok/s"
            + (
                f", m4096_ced={prefill_tok_s['m4096_ced']:.2f} tok/s, "
                f"long_ctx_ced={prefill_tok_s['long_ctx_ced']:.2f} tok/s"
                if "m4096_ced" in prefill_tok_s and "long_ctx_ced" in prefill_tok_s
                else ""
            )
        )

        _log(f"Measuring B=1 decode total_step_ms + breakdown (backend={engine_backend})...")
        decode_b4: dict[str, float] | None = None
        decode_b4_meta: dict[str, Any] | None = None
        if want_native:
            decode_ms, decode_meta = _measure_decode_native(
                mx,
                lm,
                native_eng,
                prefill_tokens_16k,
                bos_token_id=bos_token_id,
                warmup_steps=args.warmup_steps,
                timed_steps=args.decode_steps,
                profile_warmup_iters=args.profile_warmup_iters,
                profile_bench_iters=args.profile_bench_iters,
                profile_reps=args.profile_reps,
            )
            _log(f"Measuring B=4 concurrent decode (warmup={args.b4_warmup_steps}, steps={args.b4_decode_steps})...")
            decode_b4, decode_b4_meta = _measure_decode_b4_native(
                mx,
                lm,
                native_eng,
                prefill_tokens_16k,
                bos_token_id=bos_token_id,
                warmup_steps=args.b4_warmup_steps,
                timed_steps=args.b4_decode_steps,
            )
            _log(f"Decode B=4 step_ms={decode_b4['step_ms']:.3f} ms, agg_tok_s={decode_b4['agg_tok_s']:.2f}")
        else:
            decode_ms, decode_meta = _measure_decode_python(
                mx,
                lm,
                prefill_tokens_16k,
                bos_token_id=bos_token_id,
                warmup_steps=args.warmup_steps,
                timed_steps=args.decode_steps,
                profile_steps=args.profile_steps,
            )
        _log(f"Decode total_step_ms={decode_ms['total_step_ms']:.3f} ms")

        git_commit_short = _run_cmd(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"])
        git_commit_full = _run_cmd(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"])

        _log(
            f"Collecting exact FP32 logits for N={expected_tokens} real tokens "
            f"({args.num_prompts}x{args.cont_len}, backend={engine_backend}, OMLX_V41_SHORTLIST_HEAD=0)..."
        )
        cand_logits, target_ids = _collect_teacher_forced_logits(
            mx,
            lm,
            native_eng,
            prompts,
            prefix_len=args.prefix_len,
            cont_len=args.cont_len,
            bos_token_id=bos_token_id,
        )
        mean_gt_nll, gt_ppl = compute_ground_truth_nll_ppl(cand_logits, target_ids)
        _log(f"Ground-truth continuation N={len(target_ids)}: mean_gt_nll={mean_gt_nll:.6f}, gt_ppl={gt_ppl:.4f}")
        validate_gt_ppl_sanity(gt_ppl, args.max_gt_ppl)

        if args.generate_golden:
            golden_meta = save_golden_logits(
                golden_npy,
                cand_logits,
                prompt_ids=prompt_ids,
                prompt_sources=prompt_sources,
                prompts_sha256=prompts_sha,
                prefix_len=args.prefix_len,
                cont_len=args.cont_len,
                model_path=str(model_path),
                git_commit=git_commit_short,
                val_jsonl=str(val_jsonl),
                engine_backend=engine_backend,
                bos_token_id=bos_token_id,
                mean_gt_nll=mean_gt_nll,
                gt_ppl=gt_ppl,
                ext_so_sha256=ext_so_sha256,
            )
            _log(f"Saved golden logits -> {golden_npy} (sha256={golden_meta['npy_sha256'][:16]}...)")
            fwd_kl, rev_kl, matches = compute_exact_kld_arrays(cand_logits, cand_logits)
        else:
            assert ref_logits_mmap is not None
            fwd_kl, rev_kl, matches = compute_exact_kld_arrays(ref_logits_mmap, cand_logits)

        kld_summary = gate2_bench_kld.compute_kld_summary(fwd_kl, rev_kl, matches)
        incremental_kld, parent_golden_meta = compute_incremental_kld_if_requested(
            args.parent_golden_npy,
            cand_logits,
            prompt_ids=prompt_ids,
            prompts_sha256=prompts_sha,
            expected_tokens=expected_tokens,
            prefix_len=args.prefix_len,
            cont_len=args.cont_len,
            engine_backend=engine_backend,
            bos_token_id=bos_token_id,
            vocab_size=vocab_size,
        )
        if incremental_kld is not None:
            _log(
                f"Incremental KLD vs parent N={incremental_kld['tokens_evaluated']}: "
                f"fwd_p50={incremental_kld['forward_kl_nats']['p50']:.6g}, "
                f"fwd_p99={incremental_kld['forward_kl_nats']['p99']:.6g}"
            )
        _log(
            f"KLD N={kld_summary['tokens_evaluated']}: "
            f"fwd_p50={kld_summary['forward_kl_nats']['p50']:.6g}, "
            f"fwd_p99={kld_summary['forward_kl_nats']['p99']:.6g}, "
            f"rev_p99={kld_summary['reverse_kl_nats']['p99']:.6g}, "
            f"argmax={kld_summary['argmax_match_pct']:.3f}%"
        )

        hw_model = _run_cmd(["sysctl", "-n", "hw.model"])
        hw_ncpu = _run_cmd(["sysctl", "-n", "hw.ncpu"])
        hw_mem_raw = _run_cmd(["sysctl", "-n", "hw.memsize"])
        mem_gib = round(int(hw_mem_raw) / (1024**3)) if hw_mem_raw.isdigit() else 0

        payload: dict[str, Any] = {
            "schema_version": 3,
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_commit": git_commit_short,
            "git_commit_full": git_commit_full,
            "engine_backend": engine_backend,
            "ext_so_sha256": ext_so_sha256,
            "model_path": str(model_path),
            "engram_ssd_offload": engram_ssd,
            "hardware": f"{hw_model} ({hw_ncpu} CPU, {mem_gib} GiB)",
            "decode_ms": decode_ms,
            "prefill_tok_s": prefill_tok_s,
            "kld": kld_summary,
            "metadata": {
                "load_s": round(load_s, 3),
                "engine_backend": engine_backend,
                "omlx_file": str(omlx_file),
                "ext_so_path": str(ext_so_path) if ext_so_path else None,
                "ext_so_sha256": ext_so_sha256,
                "bos_token_id": int(bos_token_id),
                "mean_gt_nll": round(mean_gt_nll, 6),
                "gt_ppl": round(gt_ppl, 6),
                "env_vars": {k: os.environ.get(k) for k in sorted(PROD_ENV)},
                "native_metal41_env": os.environ.get("OMLX_V41_NATIVE_METAL41"),
                "min_tokens_required": int(args.min_tokens),
                "decode_attribution": decode_meta,
                "decode_b4_detail": decode_b4_meta,
                "prefill_detail": prefill_meta,
                "parent_golden_logits": parent_golden_meta,
                "golden_logits": {
                    "npy_path": str(golden_npy),
                    "npy_sha256": golden_meta.get("npy_sha256"),
                    "prompts_sha256": prompts_sha,
                    "prefix_len": int(args.prefix_len),
                    "cont_len": int(args.cont_len),
                    "bos_token_id": int(bos_token_id),
                    "engine_backend": engine_backend,
                    "prompt_ids": prompt_ids,
                    "prompt_sources": prompt_sources,
                },
            },
        }
        if decode_b4 is not None:
            payload["decode_b4"] = decode_b4
        if incremental_kld is not None:
            payload["incremental_kld"] = incremental_kld
        _atomic_write_text(out_path, json.dumps(payload, indent=2) + "\n")
        _log(f"Wrote candidate benchmark JSON -> {out_path}")

        target_baseline = (args.update_baseline or args.write_baseline or "").strip()
        if target_baseline:
            base_path = Path(target_baseline)
            if not base_path.is_absolute():
                base_path = REPO_ROOT / base_path
            baseline_obj: dict[str, Any] = {
                "schema_version": 3,
                "baseline_commit": git_commit_short,
                "baseline_commit_full": git_commit_full,
                "omlx_tree_sha": _get_omlx_tree_sha(REPO_ROOT),
                "status": "locked_mac_studio_exclusive_baseline",
                "generated_utc": payload["generated_utc"],
                "note": "Generated on mac-studio inside run_exclusive.sh by ci/run_gate2_mac_studio_bench.py.",
                "hardware": payload["hardware"],
                "engine_backend": engine_backend,
                "ext_so_sha256": ext_so_sha256,
                "bos_token_id": int(bos_token_id),
                "mean_gt_nll": round(mean_gt_nll, 6),
                "gt_ppl": round(gt_ppl, 6),
                "model_path": str(model_path),
                "engram_ssd_offload": engram_ssd,
                "decode_ms": decode_ms,
                "prefill_tok_s": prefill_tok_s,
                "kld": kld_summary,
                "golden_logits_meta": payload["metadata"]["golden_logits"],
            }
            if decode_b4 is not None:
                baseline_obj["decode_b4"] = decode_b4
            base_errs = gate2_bench_kld.validate_baseline(baseline_obj)
            if base_errs:
                raise RuntimeError(f"Generated baseline failed validation: {base_errs}")
            _atomic_write_text(base_path, json.dumps(baseline_obj, indent=2) + "\n")
            _log(f"Wrote locked baseline JSON -> {base_path}")
        return 0
    finally:
        if model is not None:
            try:
                model.close()
            except Exception as exc:
                _log(f"model.close() warning: {exc}")
        gc.collect()
        mx.clear_cache()
        if _prev_wired is not None:
            try:
                mx.set_wired_limit(_prev_wired)
            except Exception as exc:
                _log(f"set_wired_limit restore warning: {exc}")
        _log("GPU cleanup complete.")


def _synthetic_native_stage_pairs() -> list[tuple[str, float]]:
    return [
        ("embed_plus_init_h4", 0.25),
        ("mhc_attn_40l", 0.55),
        ("wq_a_wkv_40l", 0.80),
        ("attn_mid_40l", 0.35),
        ("wq_b_rope_winring_40l", 0.90),
        ("compressor_4l", 0.15),
        ("indexer_proj_8l", 0.25),
        ("p2_decode_attn_40l", 1.40),
        ("wo_a_40l", 0.65),
        ("wo_b_40l", 0.70),
        ("mhc_ffn_40l", 0.50),
        ("gate_plus_p3_b1_40l", 4.10),
        ("engram_gpu_2l", 0.30),
        ("hc_post_3l_and_final_norm", 0.20),
        ("lm_head_1x", 0.85),
        ("calib_bar_40", 0.04),
    ]


def run_self_test() -> int:
    """Pure-CPU verification of exact float64 KLD, native/python breakdown, golden checks, schema."""
    rng = np.random.default_rng(20261222)
    n_tok = 2048
    vocab = 64

    ref = rng.standard_normal((n_tok, vocab)).astype(np.float32)

    # 1. Identical logits => exact 0.0 KL and 100.0% argmax match.
    fwd0, rev0, am0 = compute_exact_kld_arrays(ref, ref.copy())
    s0 = gate2_bench_kld.compute_kld_summary(fwd0, rev0, am0)
    assert s0["tokens_evaluated"] == n_tok
    assert all(v == 0.0 for v in s0["forward_kl_nats"].values())
    assert all(v == 0.0 for v in s0["reverse_kl_nats"].values())
    assert s0["argmax_match_pct"] == 100.0

    # 2. Perturbed logits => exact match against independent float64 reference.
    cand = (ref + 0.02 * rng.standard_normal((n_tok, vocab))).astype(np.float32)
    fwd1, rev1, am1 = compute_exact_kld_arrays(ref, cand)
    r64 = ref.astype(np.float64)
    q64 = cand.astype(np.float64)
    lp = r64 - np.max(r64, axis=-1, keepdims=True)
    lp -= np.log(np.sum(np.exp(lp), axis=-1, keepdims=True))
    lq = q64 - np.max(q64, axis=-1, keepdims=True)
    lq -= np.log(np.sum(np.exp(lq), axis=-1, keepdims=True))
    exp_fwd = np.sum(np.exp(lp) * (lp - lq), axis=-1)
    exp_rev = np.sum(np.exp(lq) * (lq - lp), axis=-1)
    exp_am = np.argmax(r64, axis=-1) == np.argmax(q64, axis=-1)
    assert np.allclose(fwd1, exp_fwd, rtol=1e-12, atol=1e-14)
    assert np.allclose(rev1, exp_rev, rtol=1e-12, atol=1e-14)
    assert am1 == [bool(x) for x in exp_am]

    # 3. Native profile_b1_stages aggregation (valid + missing-stage fail-closed).
    stages = _synthetic_native_stage_pairs()
    nat_dec, nat_meta = aggregate_native_b1_stages(stages, total_step_ms=12.6, disk_engram_ms=0.2)
    assert set(nat_dec.keys()) == set(gate2_bench_kld.DECODE_COMPONENTS)
    assert all(_is_pos_finite(v) for v in nat_dec.values())
    assert math.isclose(
        sum(nat_dec[k] for k in gate2_bench_kld.DECODE_COMPONENTS if k != "total_step_ms"),
        nat_dec["total_step_ms"],
        abs_tol=1e-5,
    )
    assert nat_meta["native_b1_stages_ms"]["calib_bar_40"] == 0.04
    assert nat_meta["disk_engram_ms"] == 0.2

    try:
        aggregate_native_b1_stages(stages[1:], total_step_ms=12.6)
        raise AssertionError("Expected RuntimeError when embed_plus_init_h4 is missing")
    except RuntimeError as exc:
        assert "embed_plus_init_h4" in str(exc)

    # 4. Python hook zero-call check & GATE2_MIN_TOKENS check fail closed.
    assert "indexer" in REQUIRED_PYTHON_HOOK_BUCKETS
    validate_python_hook_counts({b: 1 for b in REQUIRED_PYTHON_HOOK_BUCKETS})
    for missing_b in ("engram", "indexer"):
        try:
            validate_python_hook_counts({**{b: 1 for b in REQUIRED_PYTHON_HOOK_BUCKETS}, missing_b: 0})
            raise AssertionError(f"Expected RuntimeError for 0 {missing_b} hook calls")
        except RuntimeError as exc:
            assert missing_b in str(exc)

    assert validate_min_tokens(16, 128, 2000) == 2048
    try:
        validate_min_tokens(8, 128, 2000)
        raise AssertionError("Expected ValueError for token count < GATE2_MIN_TOKENS")
    except ValueError:
        pass

    # 5. Decode normalization with negative raw-residual jitter.
    raw = {
        "attention": 2.0,
        "moe": 6.5,
        "dense": 3.0,
        "indexer": 0.4,
        "mhc": 1.1,
        "lm_head": 0.9,
        "engram": 0.6,
    }
    norm_neg, meta_neg = normalize_decode_components(raw, instrumented_total_ms=14.0, uninstrumented_total_ms=12.5)
    assert meta_neg["residual_clamped_to_positive_floor"] is True
    assert meta_neg["raw_residual_ms"] < 0.0
    assert all(_is_pos_finite(v) for v in norm_neg.values())

    # 5a. Cumulative 6-decimal rounding edge case (rem = -2e-6 -> host_overhead stays strictly > 0).
    raw_round = {
        "attention": 0.14285651,
        "moe": 0.14285651,
        "dense": 0.14285651,
        "indexer": 0.14285651,
        "mhc": 0.14285651,
        "lm_head": 0.14285651,
        "engram": 0.14285994,
    }
    norm_round, _ = normalize_decode_components(raw_round, instrumented_total_ms=0.999999, uninstrumented_total_ms=1.0)
    assert norm_round["host_overhead"] > 0.0
    assert math.isclose(
        sum(norm_round[k] for k in (*DECODE_SUBCOMPONENTS_7, "host_overhead")),
        norm_round["total_step_ms"],
        abs_tol=1e-9,
    )

    # 5b. BOS token prepending + ground-truth NLL/PPL calculation.
    class _FakeTokNoBos:
        def encode(self, _text: str):
            return [42, 43, 44]

    bos_ids = _tokenize_text(_FakeTokNoBos(), "hello", bos_token_id=0)
    assert bos_ids == [0, 42, 43, 44]
    already_bos = _ensure_bos([0, 99, 100], 0)
    assert already_bos == [0, 99, 100]

    uniform_logits = np.zeros((4, 8), dtype=np.float32)
    u_nll, u_ppl = compute_ground_truth_nll_ppl(uniform_logits, [0, 1, 2, 3])
    assert math.isclose(u_nll, math.log(8.0), rel_tol=1e-12)
    assert math.isclose(u_ppl, 8.0, rel_tol=1e-12)
    validate_gt_ppl_sanity(3.54, DEFAULT_MAX_GT_PPL)
    for bad_ppl in (1053.92, float("inf"), float("nan")):
        try:
            validate_gt_ppl_sanity(bad_ppl, DEFAULT_MAX_GT_PPL)
            raise AssertionError(f"Expected RuntimeError for bad gt_ppl={bad_ppl!r}")
        except RuntimeError:
            pass

    # 6. Golden cache round-trip + fail-closed mismatch checks.
    thresholds = json.loads((REPO_ROOT / "ci/kld_thresholds.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        gnpy = tmp / "golden_test.npy"
        prompt_ids = [f"p_{i:02d}" for i in range(16)]
        prompt_sources = ["synthetic"] * 16
        psha = _sha256_json(prompt_ids)

        try:
            load_and_verify_golden_logits(
                gnpy,
                expected_prompt_ids=prompt_ids,
                expected_prompts_sha256=psha,
                expected_tokens=n_tok,
                expected_prefix_len=64,
                expected_cont_len=128,
                expected_engine_backend="native_metal41",
                expected_bos_token_id=0,
                expected_vocab=vocab,
            )
            raise AssertionError("Expected FileNotFoundError for missing golden logits")
        except FileNotFoundError:
            pass

        save_golden_logits(
            gnpy,
            ref,
            prompt_ids=prompt_ids,
            prompt_sources=prompt_sources,
            prompts_sha256=psha,
            prefix_len=64,
            cont_len=128,
            model_path="synthetic-selftest",
            git_commit="selftest",
            val_jsonl="synthetic-selftest",
            engine_backend="native_metal41",
            bos_token_id=0,
            mean_gt_nll=u_nll,
            gt_ppl=u_ppl,
            ext_so_sha256="abc123",
        )
        loaded, meta = load_and_verify_golden_logits(
            gnpy,
            expected_prompt_ids=prompt_ids,
            expected_prompts_sha256=psha,
            expected_tokens=n_tok,
            expected_prefix_len=64,
            expected_cont_len=128,
            expected_engine_backend="native_metal41",
            expected_bos_token_id=0,
            expected_vocab=vocab,
        )
        assert np.array_equal(loaded, ref)
        assert meta["engine_backend"] == "native_metal41"
        assert meta["bos_token_id"] == 0
        assert math.isclose(meta["gt_ppl"], 8.0, rel_tol=1e-6)

        for kwargs, err_sub in (
            ({"expected_prompts_sha256": "deadbeef"}, "prompts_sha256"),
            ({"expected_prefix_len": 32}, "prefix_len"),
            ({"expected_cont_len": 64}, "cont_len"),
            ({"expected_bos_token_id": 1}, "bos_token_id"),
            ({"expected_engine_backend": "python_mlx"}, "engine_backend"),
        ):
            call_kw = {
                "expected_prompt_ids": prompt_ids,
                "expected_prompts_sha256": psha,
                "expected_tokens": n_tok,
                "expected_prefix_len": 64,
                "expected_cont_len": 128,
                "expected_engine_backend": "native_metal41",
                "expected_bos_token_id": 0,
                "expected_vocab": vocab,
            }
            call_kw.update(kwargs)
            try:
                load_and_verify_golden_logits(gnpy, **call_kw)
                raise AssertionError(f"Expected ValueError for {err_sub} mismatch")
            except ValueError as exc:
                assert err_sub in str(exc)

        baseline = {
            "status": "locked_mac_studio_exclusive_baseline",
            "decode_ms": nat_dec,
            "prefill_tok_s": {"m4096": 1200.0, "long_ctx": 950.0},
            "kld": s0,
        }
        assert gate2_bench_kld.validate_baseline(baseline) == []
        res_ok = gate2_bench_kld.evaluate_against_gates(baseline, baseline, thresholds)
        assert res_ok["overall_ok"] is True, f"Unexpected Gate 2 failure: {res_ok['failures']}"

    print(
        "[Gate2-Bench] self-test PASS "
        "(exact float64 KLD, native profile_b1_stages, python hook guard, "
        "GATE2_MIN_TOKENS, golden cache fail-closed, gate2 schema)."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Gate 2 Mac Studio Benchmark & Exact KLD Runner")
    ap.add_argument("--backend", choices=("native", "python"), default="native")
    ap.add_argument(
        "--auto-build-ext",
        action="store_true",
        help="Build _v41_metal41_ext*.so via build_ext.py if missing in REPO_ROOT/build",
    )
    ap.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--val-jsonl", default=os.environ.get("GATE2_VAL_JSONL", DEFAULT_VAL_JSONL))
    ap.add_argument("--golden-npy", default=os.environ.get("GATE2_GOLDEN_NPY", DEFAULT_GOLDEN_NPY))
    ap.add_argument("--parent-golden-npy", default=os.environ.get("CI_GATE2_PARENT_GOLDEN_NPY", ""))
    ap.add_argument("--out", default=os.environ.get("GATE2_OUT_JSON", DEFAULT_OUT_JSON))
    ap.add_argument("--write-baseline", default="")
    ap.add_argument("--update-baseline", default="", help="Alias for --write-baseline (ratchet baseline JSON).")
    ap.add_argument("--generate-golden", action="store_true")
    ap.add_argument("--ced-prefill", action="store_true", help="Force benchmarking lossless CED prefill throughput.")
    ap.add_argument("--no-ced-prefill", action="store_true", help="Disable automatic lossless CED prefill benchmarking.")
    ap.add_argument("--ram-engram", action="store_true", help="Disable engram_ssd_offload")
    ap.add_argument("--num-prompts", type=int, default=DEFAULT_NUM_PROMPTS)
    ap.add_argument("--prefix-len", type=int, default=DEFAULT_PREFIX_LEN)
    ap.add_argument("--cont-len", type=int, default=DEFAULT_CONT_LEN)
    ap.add_argument(
        "--min-tokens",
        type=int,
        default=int(os.environ.get("GATE2_MIN_TOKENS", str(DEFAULT_MIN_TOKENS))),
    )
    ap.add_argument(
        "--max-gt-ppl",
        type=float,
        default=float(os.environ.get("GATE2_MAX_GT_PPL", str(DEFAULT_MAX_GT_PPL))),
        help="Fail closed before saving golden/baseline if gt_ppl exceeds this bound",
    )
    ap.add_argument("--warmup-steps", type=int, default=5)
    ap.add_argument("--decode-steps", type=int, default=15)
    ap.add_argument("--b4-warmup-steps", type=int, default=4)
    ap.add_argument("--b4-decode-steps", type=int, default=16)
    ap.add_argument("--profile-steps", type=int, default=5)
    ap.add_argument("--profile-warmup-iters", type=int, default=10)
    ap.add_argument("--profile-bench-iters", type=int, default=25)
    ap.add_argument("--profile-reps", type=int, default=3)
    ap.add_argument("--prefill-reps", type=int, default=3)
    ap.add_argument("--self-test", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()
    return run_live_benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
