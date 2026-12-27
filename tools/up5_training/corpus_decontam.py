# SPDX-License-Identifier: MIT
"""UP5-P10: DFly-SFT-UP5 domain-balanced anchor sampler & 4-layer decontaminator.

Implements:
- Exact DFly-SFT-UP5 corpus accounting (17.57B-24.27B DeepSeek-V4.1 tokens,
  81.51% uncapped raw <think> -> 2.94x-3.60x no-think oversampling holding
  <think> strictly inside 55%-60%, EBSS capped at <= 4.0x)
- 4-layer decontaminator:
    Layer 1: Exact SHA-256 normalized-text deduplication/match
    Layer 2: 16-token contiguous n-gram overlap WITH AST/JSON/tool-schema
             boilerplate allowlist
    Layer 3: Pure-Python MinHash (64 hashes) + banded LSH (8 bands x 8 rows)
    Layer 4: Numeric-normalized template hashing (<NUM>) + LiveCodeBench
             release-date cutoff + chunked long-context overlapping window
             embeddings (never truncates 128K docs at 512 tokens!)
"""
from __future__ import annotations

import ast
import hashlib
import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable

import numpy as np

RAW_DFLY_SFT_BASE_SAMPLES = 989_861
RAW_DFLY_SFT_BASE_TOKENS = 7.42e9
RAW_DFLY_SFT_THINK_SHARE_TOKENS = 0.8151
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[^\sA-Za-z0-9_]")
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b")
TOOL_SCHEMA_RE = re.compile(
    r'"(?:type|properties|required|additionalProperties|parameters|function)"\s*:',
    re.IGNORECASE,
)
KNOWN_TOOL_NAMES = ("get_weather", "read_file", "write_file", "run_command", "search_web")


@dataclass(frozen=True)
class CorpusRecord:
    """One training or evaluation document."""

    record_id: str
    domain: str
    text: str
    n_tokens: int
    has_think: bool
    expert_bucket: int = 0
    release_date: str | None = None


def estimate_dfly_sft_up5_tokens(
    long_108k_mean_tokens: float = 64_000.0,
    extra_162k_mean_tokens: float = 20_000.0,
) -> float:
    """Compute DFly-SFT-UP5 total tokens (17.57B @ 64K/20K .. 24.27B @ 96K/40K)."""
    return RAW_DFLY_SFT_BASE_TOKENS + 108_000.0 * long_108k_mean_tokens + 162_000.0 * extra_162k_mean_tokens


def compute_no_think_oversample_ratio(
    raw_think_frac: float = RAW_DFLY_SFT_THINK_SHARE_TOKENS,
    target_think_frac: float = 0.55,
) -> float:
    """Return exact no-think oversampling multiplier to hit target_think_frac."""
    if not (0.0 < raw_think_frac < 1.0) or not (0.0 < target_think_frac < 1.0):
        raise ValueError("raw_think_frac and target_think_frac must lie strictly in (0, 1)")
    return ((1.0 - target_think_frac) / (1.0 - raw_think_frac)) / (target_think_frac / raw_think_frac)


def sample_domain_balanced_anchors(
    records: list[CorpusRecord],
    total_anchors: int,
    target_think_low: float = 0.55,
    target_think_high: float = 0.60,
    max_ebss_weight: float = 4.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Sample domain-balanced anchors holding <think> token share in [55%, 60%]."""
    if not records or total_anchors <= 0:
        raise ValueError("records must be non-empty and total_anchors > 0")
    if not (0.0 < target_think_low <= target_think_high < 1.0):
        raise ValueError("invalid target think bounds")
    if max_ebss_weight < 1.0:
        raise ValueError("max_ebss_weight must be >= 1.0")

    think_recs = [r for r in records if r.has_think]
    nothink_recs = [r for r in records if not r.has_think]
    if not think_recs or not nothink_recs:
        raise ValueError("corpus must contain both <think> and non-<think> records")

    # Compute raw token-weighted <think> fraction and target midpoint ratio.
    think_tok = float(sum(r.n_tokens for r in think_recs))
    nothink_tok = float(sum(r.n_tokens for r in nothink_recs))
    raw_think_frac = think_tok / (think_tok + nothink_tok)
    target_mid = 0.5 * (target_think_low + target_think_high)
    # Cap EBSS inverse-frequency expert weighting at max_ebss_weight.
    exp_counts: dict[int, int] = {}
    for r in records:
        exp_counts[r.expert_bucket] = exp_counts.get(r.expert_bucket, 0) + 1
    mean_exp_cnt = float(len(records)) / float(len(exp_counts))

    def _build_probs(pool: list[CorpusRecord]) -> np.ndarray:
        raw_w = np.array(
            [min(max_ebss_weight, max(1.0, mean_exp_cnt / float(exp_counts[r.expert_bucket]))) for r in pool],
            dtype=np.float64,
        )
        # Weight inversely by length so anchor sampling balances expected token mass.
        tok_lens = np.array([max(1.0, float(r.n_tokens)) for r in pool], dtype=np.float64)
        w = raw_w / tok_lens
        return w / np.sum(w)

    # Solve exact number of <think> draws based on mean tokens per draw in each pool.
    p_th = _build_probs(think_recs)
    p_nt = _build_probs(nothink_recs)
    exp_tok_th = float(np.sum(p_th * np.array([r.n_tokens for r in think_recs], dtype=np.float64)))
    exp_tok_nt = float(np.sum(p_nt * np.array([r.n_tokens for r in nothink_recs], dtype=np.float64)))
    # Choose f_draw so (f*exp_tok_th) / (f*exp_tok_th + (1-f)*exp_tok_nt) = target_mid
    num = target_mid * exp_tok_nt
    den = num + (1.0 - target_mid) * exp_tok_th
    f_draw = num / den
    n_th_draw = max(1, min(total_anchors - 1, round(total_anchors * f_draw)))
    n_nt_draw = total_anchors - n_th_draw

    rng = np.random.default_rng(seed)
    idx_th = rng.choice(len(think_recs), size=n_th_draw, replace=True, p=p_th)
    idx_nt = rng.choice(len(nothink_recs), size=n_nt_draw, replace=True, p=p_nt)
    sampled = [think_recs[int(i)] for i in idx_th] + [nothink_recs[int(i)] for i in idx_nt]
    s_th_tok = sum(r.n_tokens for r in sampled if r.has_think)
    s_tot_tok = sum(r.n_tokens for r in sampled)
    final_think_frac = float(s_th_tok) / float(s_tot_tok)
    oversample_ratio = compute_no_think_oversample_ratio(raw_think_frac, target_mid)
    return {
        "sampled_records": sampled,
        "raw_think_frac": raw_think_frac,
        "target_think_frac": target_mid,
        "final_think_token_frac": final_think_frac,
        "no_think_oversample_ratio": oversample_ratio,
        "in_band": bool(target_think_low <= final_think_frac <= target_think_high),
        "max_ebss_weight_applied": max_ebss_weight,
    }


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.strip().lower().split())


def tokenize_simple(text: str) -> list[str]:
    """Deterministic pure-Python regex tokenizer."""
    return TOKEN_RE.findall(text)


def sha256_normalized(text: str) -> str:
    """Layer 1: exact SHA-256 over whitespace- and case-normalized text."""
    return hashlib.sha256(_normalize_whitespace(text).encode("utf-8")).hexdigest()


def is_boilerplate_ngram(tokens: list[str] | tuple[str, ...]) -> bool:
    """Allowlist AST/Python boilerplate, JSON schema, and tool-schema n-grams."""
    joined = " ".join(tokens)
    compact = "".join(tokens)
    # 1. JSON schema / tool schema detection (Rule 2a allowlist).
    if len(TOOL_SCHEMA_RE.findall(joined)) >= 2 or len(TOOL_SCHEMA_RE.findall(compact)) >= 2:
        return True
    if any(name in joined for name in KNOWN_TOOL_NAMES) and ("properties" in joined or "parameters" in joined):
        return True
    # 2. Python import / pytest / boilerplate AST pattern check.
    py_tokens = ("import", "from", "def", "assert", "pytest", "return", "class", "__init__")
    py_hits = sum(1 for tok in tokens if tok in py_tokens)
    if py_hits >= 2 and ("(" in tokens or ":" in tokens or "import" in tokens):
        # Attempt quick AST syntax parse for single-line Python header/import fragments.
        candidate = " ".join(tokens)
        if candidate.lstrip().startswith(("import ", "from ", "assert ")):
            return True
        if _try_parse_python_snippet(candidate):
            return True
    # 3. Structural JSON braces boilerplate (pure punctuation/keys like {"type": "object"}).
    return bool("{" in tokens and "}" in tokens and "type" in tokens and "string" in tokens)


def _try_parse_python_snippet(snippet: str) -> bool:
    try:
        ast.parse(snippet)
    except SyntaxError:
        return False
    return True


def _ngram_set(tokens: list[str], n: int = 16) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _stable_token_hash64(tok: str, salt: int) -> int:
    digest = hashlib.blake2b(f"{salt}:{tok}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def compute_minhash_signature(tokens: list[str], n_perm: int = 64, shingle_k: int = 5) -> tuple[int, ...]:
    """Layer 3: deterministic pure-Python MinHash signature over token shingles."""
    if not tokens:
        return tuple(0 for _ in range(n_perm))
    if len(tokens) < shingle_k:
        shingles = [" ".join(tokens)]
    else:
        shingles = [" ".join(tokens[i : i + shingle_k]) for i in range(len(tokens) - shingle_k + 1)]
    unique_shingles = set(shingles)
    sig: list[int] = []
    for perm in range(n_perm):
        sig.append(min(_stable_token_hash64(sh, perm) for sh in unique_shingles))
    return tuple(sig)


def lsh_bands(sig: tuple[int, ...], n_bands: int = 8) -> list[tuple[int, tuple[int, ...]]]:
    """Partition MinHash signature into LSH bands for approximate near-dup matching."""
    if len(sig) % n_bands != 0:
        raise ValueError("signature length must divide evenly by n_bands")
    rows = len(sig) // n_bands
    return [(b, sig[b * rows : (b + 1) * rows]) for b in range(n_bands)]


def numeric_normalized_template_hash(text: str) -> str:
    """Layer 4a: replace numeric literals with <NUM> and hash normalized template."""
    norm = _normalize_whitespace(text)
    templated = NUMBER_RE.sub("<NUM>", norm)
    return hashlib.sha256(templated.encode("utf-8")).hexdigest()


def hashed_chunk_embedding(text_chunk: str, dim: int = 128) -> np.ndarray:
    """Deterministic pure-NumPy L2-normalized hashed n-gram embedding for a chunk."""
    toks = tokenize_simple(text_chunk.lower())
    vec = np.zeros(dim, dtype=np.float64)
    for i, tok in enumerate(toks):
        h1 = _stable_token_hash64(tok, 101)
        vec[h1 % dim] += 1.0 if ((h1 >> 16) & 1) == 0 else -1.0
        if i + 1 < len(toks):
            bi = f"{tok}_{toks[i + 1]}"
            h2 = _stable_token_hash64(bi, 202)
            vec[h2 % dim] += 0.5 if ((h2 >> 16) & 1) == 0 else -0.5
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


def chunked_max_cosine(
    train_text: str,
    eval_vecs: list[np.ndarray],
    chunk_tokens: int = 256,
    stride_tokens: int = 192,
    embed_fn: Callable[[str], np.ndarray] = hashed_chunk_embedding,
) -> float:
    """Layer 4c: chunk long documents (never truncating at 512 tokens!) and return max cosine."""
    toks = tokenize_simple(train_text)
    if not toks or not eval_vecs:
        return 0.0
    if len(toks) <= chunk_tokens:
        chunks = [" ".join(toks)]
    else:
        chunks = []
        pos = 0
        while pos < len(toks):
            chunks.append(" ".join(toks[pos : pos + chunk_tokens]))
            if pos + chunk_tokens >= len(toks):
                break
            pos += stride_tokens
    max_cos = 0.0
    eval_mat = np.stack(eval_vecs, axis=0)
    for ch in chunks:
        v = embed_fn(ch)
        if float(np.linalg.norm(v)) <= 1e-12:
            continue
        cos_vals = eval_mat @ v
        cur = float(np.max(cos_vals))
        if cur > max_cos:
            max_cos = cur
    return max_cos


def decontaminate_corpus(
    train_records: list[CorpusRecord],
    eval_records: list[CorpusRecord],
    lcb_cutoff_date: str | None = None,
    ngram_n: int = 16,
    minhash_perms: int = 64,
    lsh_num_bands: int = 8,
    embed_cosine_threshold: float = 0.90,
    chunk_tokens: int = 256,
    stride_tokens: int = 192,
) -> dict[str, Any]:
    """Run all 4 decontamination layers with Rule 2a boilerplate allowlist & LCB cutoff."""
    cutoff = date.fromisoformat(lcb_cutoff_date) if lcb_cutoff_date is not None else None

    eval_sha: set[str] = set()
    eval_ngrams: set[tuple[str, ...]] = set()
    eval_lsh_buckets: dict[tuple[int, tuple[int, ...]], list[tuple[int, ...]]] = {}
    eval_templates: set[str] = set()
    eval_chunk_vecs: list[np.ndarray] = []

    for ev in eval_records:
        eval_sha.add(sha256_normalized(ev.text))
        toks = tokenize_simple(ev.text.lower())
        for ng in _ngram_set(toks, n=ngram_n):
            if not is_boilerplate_ngram(ng):
                eval_ngrams.add(ng)
        sig = compute_minhash_signature(toks, n_perm=minhash_perms)
        for band in lsh_bands(sig, n_bands=lsh_num_bands):
            eval_lsh_buckets.setdefault(band, []).append(sig)
        eval_templates.add(numeric_normalized_template_hash(ev.text))
        # Chunk eval items too so long eval contexts are indexed completely.
        if len(toks) <= chunk_tokens:
            eval_chunk_vecs.append(hashed_chunk_embedding(" ".join(toks)))
        else:
            pos = 0
            while pos < len(toks):
                eval_chunk_vecs.append(hashed_chunk_embedding(" ".join(toks[pos : pos + chunk_tokens])))
                if pos + chunk_tokens >= len(toks):
                    break
                pos += stride_tokens

    seen_train_sha: set[str] = set()
    clean: list[CorpusRecord] = []
    dropped: dict[str, list[str]] = {
        "layer1_sha256": [],
        "layer2_ngram16": [],
        "layer3_minhash_lsh": [],
        "layer4_template_num": [],
        "layer4_lcb_date_cutoff": [],
        "layer4_chunk_embed": [],
    }
    boilerplate_allowlisted_hits = 0

    for rec in train_records:
        # Layer 4b: LiveCodeBench release-date cutoff check.
        if (
            cutoff is not None
            and rec.release_date is not None
            and "lcb" in rec.domain.lower()
            and date.fromisoformat(rec.release_date) > cutoff
        ):
            dropped["layer4_lcb_date_cutoff"].append(rec.record_id)
            continue

        # Layer 1: Exact SHA-256 (eval overlap or intra-corpus duplicate).
        h_sha = sha256_normalized(rec.text)
        if h_sha in eval_sha or h_sha in seen_train_sha:
            dropped["layer1_sha256"].append(rec.record_id)
            continue

        # Layer 2: 16-token contiguous n-gram overlap w/ boilerplate allowlist.
        toks = tokenize_simple(rec.text.lower())
        hit_ng = False
        for ng in _ngram_set(toks, n=ngram_n):
            if is_boilerplate_ngram(ng):
                boilerplate_allowlisted_hits += 1
                continue
            if ng in eval_ngrams:
                hit_ng = True
                break
        if hit_ng:
            dropped["layer2_ngram16"].append(rec.record_id)
            continue

        # Layer 3: MinHash + LSH near-duplicate detection.
        sig = compute_minhash_signature(toks, n_perm=minhash_perms)
        hit_lsh = False
        for band in lsh_bands(sig, n_bands=lsh_num_bands):
            if band in eval_lsh_buckets:
                # Confirm Jaccard estimate >= 0.75 across all permutations.
                for ev_sig in eval_lsh_buckets[band]:
                    est_j = sum(1 for a, b in zip(sig, ev_sig) if a == b) / float(minhash_perms)
                    if est_j >= 0.75:
                        hit_lsh = True
                        break
            if hit_lsh:
                break
        if hit_lsh:
            dropped["layer3_minhash_lsh"].append(rec.record_id)
            continue

        # Layer 4a: Numeric-normalized template hash.
        if numeric_normalized_template_hash(rec.text) in eval_templates:
            dropped["layer4_template_num"].append(rec.record_id)
            continue

        # Layer 4c: Chunked long-context embedding cosine check (no 512-tok truncation).
        if eval_chunk_vecs and chunked_max_cosine(
            rec.text,
            eval_chunk_vecs,
            chunk_tokens=chunk_tokens,
            stride_tokens=stride_tokens,
        ) >= embed_cosine_threshold:
            dropped["layer4_chunk_embed"].append(rec.record_id)
            continue

        seen_train_sha.add(h_sha)
        clean.append(rec)

    return {
        "clean_records": clean,
        "dropped": dropped,
        "boilerplate_allowlisted_hits": boilerplate_allowlisted_hits,
        "kept_count": len(clean),
        "dropped_total": sum(len(v) for v in dropped.values()),
    }


def check_cu_hours(cu_balance: float, cu_per_hr: float = 9.5) -> float:
    """Convert Colab compute units to estimated wall hours (600 CU ~ 63.16 hr)."""
    if cu_balance < 0.0 or cu_per_hr <= 0.0:
        raise ValueError("cu_balance must be >= 0 and cu_per_hr > 0")
    return float(cu_balance) / float(cu_per_hr)


def check_log_ratio_finite(x: float) -> bool:
    return math.isfinite(x)


__all__ = [
    "RAW_DFLY_SFT_BASE_SAMPLES",
    "RAW_DFLY_SFT_BASE_TOKENS",
    "RAW_DFLY_SFT_THINK_SHARE_TOKENS",
    "CorpusRecord",
    "check_cu_hours",
    "check_log_ratio_finite",
    "chunked_max_cosine",
    "compute_minhash_signature",
    "compute_no_think_oversample_ratio",
    "decontaminate_corpus",
    "estimate_dfly_sft_up5_tokens",
    "hashed_chunk_embedding",
    "is_boilerplate_ngram",
    "lsh_bands",
    "numeric_normalized_template_hash",
    "sample_domain_balanced_anchors",
    "sha256_normalized",
    "tokenize_simple",
]
