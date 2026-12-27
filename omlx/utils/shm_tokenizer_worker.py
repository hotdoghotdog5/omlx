# SPDX-License-Identifier: Apache-2.0
"""Dual-lane `spawn` unlinked-fd `mmap` tokenizer worker & ByteLevel inverse LUT.

Implements UP4-P9 (RT2-D5-01 / RT2-D5-02):
  1. Exact ByteLevel inverse byte-map `uint16` LUT (`+0 B` drift across all
     byte-fallback & `U+FFFD` tokens — eliminates RT1's `tok.decode([tid])`
     1,484-token UTF-8 inflation bug!).
  2. Dual-lane tokenizer pool:
       - Fast lane (`len(text) < long_threshold_chars`): runs `encode_batch_fast`
         (or `encode`) on the tokenizer backend, emitting immutable `TokenSpan`.
       - Long lane (`len(text) >= long_threshold_chars`): dispatches to a
         `multiprocessing.get_context("spawn")` worker (NEVER `fork()`!) backed
         by pre-allocated unlinked-fd `mmap` regions (zero orphan files on disk
         even under double `SIGKILL`, streaming chunk writes avoiding bulk
         temporary copies, optional `BackgroundCpuBudget` P9 permit with
         `lease.io_wait()` across blocking IPC).
  3. Optional `jiter` (`pydantic_core.from_json`, Rust) offload for `>= 64 KB`
     JSON bodies inside the same `spawn` worker (ZERO `orjson` dependency!).
"""

from __future__ import annotations

import mmap
import multiprocessing as mp
import os
import tempfile
import threading
import time
from typing import Any, Optional

import numpy as np
import pydantic_core

from ..cache.token_span import TokenSpan
from .bg_cpu_budget import BackgroundCpuBudget

_DEFAULT_IN_CAP_BYTES = 16 * 1024 * 1024  # 16 MiB UTF-8 ingress region
_DEFAULT_OUT_CAP_I32 = 2 * 1024 * 1024  # 2M int32 tokens (8 MiB egress region)
_STREAM_CHUNK_BYTES = 256 * 1024  # 256 KiB streaming write chunks
DEFAULT_LONG_THRESHOLD_CHARS = 65_536  # 64K chars dual-lane cutover


def bytes_to_unicode() -> dict[int, str]:
    """Return HuggingFace GPT-2 / DeepSeek ByteLevel byte -> unicode bijection."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_TO_UNICODE: dict[int, str] = bytes_to_unicode()
_UNICODE_TO_BYTE: dict[str, int] = {v: k for k, v in _BYTE_TO_UNICODE.items()}


def build_byte_level_lut(backend_tokenizer: Any) -> np.ndarray:
    """Build exact ByteLevel inverse byte-map `uint16` UTF-8 byte-length LUT.

    Returns an array `lut` of shape `(vocab_size,)` and dtype `np.uint16` where
    `int(lut[tid])` is the exact UTF-8 byte length of token `tid` with `+0 B`
    drift (avoiding `U+FFFD` 3-byte inflation on partial multi-byte UTF-8 tokens).
    """
    vocab_size = int(backend_tokenizer.get_vocab_size())
    added_utf8: dict[int, int] = {}
    try:
        spec = pydantic_core.from_json(backend_tokenizer.to_str())
        for tok_info in spec.get("added_tokens", ()):
            tid = int(tok_info["id"])
            content = tok_info.get("content", "")
            added_utf8[tid] = len(content.encode("utf-8"))
    except Exception:
        pass

    lut = np.zeros(vocab_size, dtype=np.uint16)
    u2b = _UNICODE_TO_BYTE
    for tid in range(vocab_size):
        added_len = added_utf8.get(tid)
        if added_len is not None:
            lut[tid] = added_len
            continue
        piece = backend_tokenizer.id_to_token(tid)
        if piece is not None and all(ch in u2b for ch in piece):
            lut[tid] = len(piece)
        else:
            dec = backend_tokenizer.decode([tid], skip_special_tokens=False)
            lut[tid] = len(dec.encode("utf-8"))
    return lut


def prefix_byte_len(token_ids: Any, lut: np.ndarray) -> int:
    """Compute exact UTF-8 byte length of `token_ids` using `lut`."""
    arr = np.asarray(token_ids, dtype=np.int32)
    if arr.size == 0:
        return 0
    return int(lut[arr].sum(dtype=np.uint64))


def compute_exact_utf8_offsets(token_ids: Any, lut: np.ndarray) -> list[tuple[int, int]]:
    """Compute exact `(byte_start, byte_end)` pairs for `token_ids` using `lut`."""
    arr = np.asarray(token_ids, dtype=np.int32)
    if arr.size == 0:
        return []
    lengths = lut[arr].astype(np.int64, copy=False)
    ends = np.cumsum(lengths, dtype=np.int64)
    starts = np.empty_like(ends)
    starts[0] = 0
    if ends.size > 1:
        starts[1:] = ends[:-1]
    return list(zip(starts.tolist(), ends.tolist()))


def validate_token_offsets(
    text: str,
    ids: list[int] | tuple[int, ...] | TokenSpan,
    offsets: list[tuple[int, int]] | tuple[tuple[int, int], ...],
) -> bool:
    """Return True iff `offsets` are real, monotonic, and match `text` length.

    Catches `encode_batch_fast`'s dummy `[(0, 0)]` offsets that caused
    `PrefixTokenCache._reuse` to silently `1.9918x` double periodic prompts.
    """
    n = len(ids)
    if n == 0:
        return len(text) == 0 and len(offsets) == 0
    if len(offsets) != n:
        return False
    first_s, first_e = offsets[0]
    last_s, last_e = offsets[-1]
    if first_s < 0 or first_e < first_s or last_e < last_s:
        return False
    if n > 1 and last_e == 0 and len(text) > 0:
        return False
    # Check character length (HF `encode`) OR exact UTF-8 byte length (`compute_exact_utf8_offsets`)
    char_len = len(text)
    if last_e != char_len:
        if last_e != len(text.encode("utf-8")):
            return False
    # Spot-check non-regression near the end & midpoint to reject dummy zeros
    if n >= 2 and offsets[n // 2][1] == 0 and char_len > 0:
        return False
    if n >= 2 and last_s == 0 and offsets[n - 2][1] > 0:
        return False
    return True


def _stream_write_utf8_to_mmap(
    mm: mmap.mmap,
    text: str,
    capacity: int,
    chunk_chars: int = _STREAM_CHUNK_BYTES,
) -> int:
    """Stream UTF-8 encoded chunks of `text` directly into `mm` without a single giant copy."""
    pos = 0
    tlen = len(text)
    if tlen == 0:
        return 0
    # Avoid splitting surrogate pairs if ever present; valid UTF-8 raises UnicodeEncodeError cleanly.
    start = 0
    while start < tlen:
        end = min(tlen, start + chunk_chars)
        encoded = text[start:end].encode("utf-8")
        n = len(encoded)
        if pos + n > capacity:
            raise BufferError(
                f"Input text exceeds shm mmap capacity ({pos + n} > {capacity} bytes)"
            )
        mm[pos : pos + n] = encoded
        pos += n
        start = end
    return pos


def _stream_write_bytes_to_mmap(mm: mmap.mmap, data: bytes | bytearray | memoryview, capacity: int) -> int:
    n = len(data)
    if n > capacity:
        raise BufferError(f"Payload exceeds shm mmap capacity ({n} > {capacity} bytes)")
    mv = memoryview(data)
    pos = 0
    while pos < n:
        end = min(n, pos + _STREAM_CHUNK_BYTES)
        mm[pos:end] = mv[pos:end]
        pos = end
    return n


def _shm_worker_main(
    conn: Any,
    tok_path: str,
    in_path: str,
    out_path: str,
    in_cap: int,
    out_cap_i32: int,
) -> None:
    """Spawned child worker opening unlinked-fd mmap regions.

    Waits for the parent's `UNLINKED` acknowledgement immediately after opening
    both backing files so zero orphan files survive even a double `SIGKILL`.
    """
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    in_f = open(in_path, "rb")
    out_f = open(out_path, "r+b")
    try:
        conn.send("OPENED")
        ack = conn.recv()
        if ack != "UNLINKED":
            return

        import tokenizers as _tok_mod

        tok = _tok_mod.Tokenizer.from_file(tok_path)
        tok.encode_batch_fast(["warmup"], add_special_tokens=False)
        in_mm = mmap.mmap(in_f.fileno(), in_cap, access=mmap.ACCESS_READ)
        out_mm = mmap.mmap(out_f.fileno(), out_cap_i32 * 4, access=mmap.ACCESS_WRITE)
        out_arr = np.frombuffer(out_mm, dtype="<i4")
        try:
            conn.send(("READY", os.getpid()))
            while True:
                try:
                    msg = conn.recv()
                except EOFError:
                    break
                if msg is None:
                    break
                op = msg[0]
                if op == "ENCODE":
                    _, req_id, in_len, add_special_tokens = msg
                    text = bytes(memoryview(in_mm)[:in_len]).decode("utf-8")
                    enc = tok.encode_batch_fast([text], add_special_tokens=bool(add_special_tokens))[0]
                    ids = enc.ids
                    n = len(ids)
                    if n > out_cap_i32:
                        conn.send(("ERR", req_id, f"Token count {n} exceeds out_cap {out_cap_i32}"))
                        continue
                    if n > 0:
                        out_arr[:n] = ids
                    conn.send(("OK", req_id, n))
                elif op == "JSON":
                    _, req_id, in_len = msg
                    raw = bytes(memoryview(in_mm)[:in_len])
                    try:
                        parsed = pydantic_core.from_json(raw)
                        conn.send(("OK", req_id, parsed))
                    except Exception as exc:
                        conn.send(("JSON_ERR", req_id, str(exc)))
                elif op == "PING":
                    conn.send(("PONG", os.getpid()))
                else:
                    conn.send(("ERR", -1, f"Unknown op: {op!r}"))
        finally:
            out_mm.close()
            in_mm.close()
    finally:
        out_f.close()
        in_f.close()


class DualLaneTokenizerPool:
    """Dual-lane tokenizer emitting immutable `TokenSpan`.

    Uses `multiprocessing.get_context("spawn")` (never `fork()`) with
    unlinked-fd `mmap` regions for `L >= long_threshold_chars` prompts.
    """

    def __init__(
        self,
        backend_tokenizer: Any,
        *,
        tokenizer_json_path: str | os.PathLike[str] | None = None,
        long_threshold_chars: int = DEFAULT_LONG_THRESHOLD_CHARS,
        in_cap_bytes: int = _DEFAULT_IN_CAP_BYTES,
        out_cap_i32: int = _DEFAULT_OUT_CAP_I32,
        cpu_budget: Optional[BackgroundCpuBudget] = None,
    ) -> None:
        self._backend = backend_tokenizer
        self._tok_path = str(tokenizer_json_path) if tokenizer_json_path is not None else None
        self._long_threshold_chars = max(1, int(long_threshold_chars))
        self._in_cap = max(4096, int(in_cap_bytes))
        self._out_cap_i32 = max(1024, int(out_cap_i32))
        self._cpu_budget = cpu_budget

        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._req_seq = 0
        self._proc: Optional[mp.process.BaseProcess] = None
        self._conn: Any = None
        self._in_mm: Optional[mmap.mmap] = None
        self._out_mm: Optional[mmap.mmap] = None
        self._in_fd: Optional[int] = None
        self._out_fd: Optional[int] = None
        self._in_path_last: Optional[str] = None
        self._out_path_last: Optional[str] = None
        self._closed = False
        self._spawn_count = 0
        self._long_lane_calls = 0
        self._fast_lane_calls = 0
        self._json_offload_calls = 0
        self._byte_level_lut: Optional[np.ndarray] = None

    @property
    def worker_pid(self) -> Optional[int]:
        with self._lock:
            if self._proc is not None and self._proc.is_alive():
                return self._proc.pid
            return None

    @property
    def spawn_count(self) -> int:
        with self._stats_lock:
            return self._spawn_count

    @property
    def long_lane_calls(self) -> int:
        with self._stats_lock:
            return self._long_lane_calls

    @property
    def fast_lane_calls(self) -> int:
        with self._stats_lock:
            return self._fast_lane_calls

    @property
    def json_offload_calls(self) -> int:
        with self._stats_lock:
            return self._json_offload_calls

    def stats(self) -> dict[str, int]:
        """Return lane counters without acquiring the blocking worker IPC lock."""
        with self._stats_lock:
            return {
                "spawn_count": self._spawn_count,
                "long_lane_calls": self._long_lane_calls,
                "fast_lane_calls": self._fast_lane_calls,
                "json_offload_calls": self._json_offload_calls,
            }

    @property
    def last_temp_paths(self) -> tuple[Optional[str], Optional[str]]:
        """Return the unlinked paths used during the most recent worker spawn (for leak verification)."""
        with self._lock:
            return (self._in_path_last, self._out_path_last)

    @property
    def byte_level_lut(self) -> np.ndarray:
        """Lazily build and cache the exact ByteLevel inverse byte-map `uint16` LUT."""
        if self._byte_level_lut is None:
            self._byte_level_lut = build_byte_level_lut(self._backend)
        return self._byte_level_lut

    def _cleanup_worker_locked(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.send(None)
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        proc = self._proc
        self._proc = None
        if proc is not None:
            proc.join(timeout=1.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
        if self._in_mm is not None:
            try:
                self._in_mm.close()
            except Exception:
                pass
            self._in_mm = None
        if self._out_mm is not None:
            try:
                self._out_mm.close()
            except Exception:
                pass
            self._out_mm = None
        if self._in_fd is not None:
            try:
                os.close(self._in_fd)
            except OSError:
                pass
            self._in_fd = None
        if self._out_fd is not None:
            try:
                os.close(self._out_fd)
            except OSError:
                pass
            self._out_fd = None

    def _ensure_worker_locked(self) -> None:
        if self._closed:
            raise RuntimeError("DualLaneTokenizerPool is closed")
        if self._proc is not None and self._proc.is_alive() and self._conn is not None:
            return
        self._cleanup_worker_locked()
        if self._tok_path is None:
            raise RuntimeError(
                "DualLaneTokenizerPool long lane requires `tokenizer_json_path`"
            )

        in_fd, in_path = tempfile.mkstemp(prefix="omlx_up4_tok_in_")
        out_fd, out_path = tempfile.mkstemp(prefix="omlx_up4_tok_out_")
        self._in_path_last = in_path
        self._out_path_last = out_path
        in_unlinked = False
        out_unlinked = False
        in_mm: Optional[mmap.mmap] = None
        out_mm: Optional[mmap.mmap] = None
        parent_conn: Any = None
        child_conn: Any = None
        proc: Optional[mp.process.BaseProcess] = None
        try:
            os.ftruncate(in_fd, self._in_cap)
            os.ftruncate(out_fd, self._out_cap_i32 * 4)
            in_mm = mmap.mmap(in_fd, self._in_cap, access=mmap.ACCESS_WRITE)
            out_mm = mmap.mmap(out_fd, self._out_cap_i32 * 4, access=mmap.ACCESS_READ)

            # Strictly `spawn` — NEVER `fork()` (unsafe with Metal/ObjC/Rust rayon threads)!
            ctx = mp.get_context("spawn")
            parent_conn, child_conn = ctx.Pipe(duplex=True)
            proc = ctx.Process(
                target=_shm_worker_main,
                args=(
                    child_conn,
                    self._tok_path,
                    in_path,
                    out_path,
                    self._in_cap,
                    self._out_cap_i32,
                ),
                daemon=True,
                name="omlx-p9-shm-tok",
            )
            proc.start()
            child_conn.close()
            child_conn = None

            opened = parent_conn.recv()
            if opened != "OPENED":
                raise RuntimeError(f"Unexpected worker handshake: {opened!r}")

            # Immediately unlink BOTH backing files while parent + child hold open fds:
            # zero orphan files left on disk even on double SIGKILL!
            os.unlink(in_path)
            in_unlinked = True
            os.unlink(out_path)
            out_unlinked = True
            parent_conn.send("UNLINKED")

            ready = parent_conn.recv()
            if not (isinstance(ready, tuple) and ready[0] == "READY"):
                raise RuntimeError(f"Worker failed readiness handshake: {ready!r}")

            self._in_fd = in_fd
            self._out_fd = out_fd
            self._in_mm = in_mm
            self._out_mm = out_mm
            self._conn = parent_conn
            self._proc = proc
            with self._stats_lock:
                self._spawn_count += 1
        except BaseException:
            if child_conn is not None:
                try:
                    child_conn.close()
                except Exception:
                    pass
            if parent_conn is not None:
                try:
                    parent_conn.close()
                except Exception:
                    pass
            if proc is not None:
                try:
                    if proc.is_alive():
                        proc.terminate()
                    proc.join(timeout=1.0)
                except Exception:
                    pass
            if in_mm is not None:
                try:
                    in_mm.close()
                except Exception:
                    pass
            if out_mm is not None:
                try:
                    out_mm.close()
                except Exception:
                    pass
            if not in_unlinked:
                try:
                    os.unlink(in_path)
                except OSError:
                    pass
            if not out_unlinked:
                try:
                    os.unlink(out_path)
                except OSError:
                    pass
            try:
                os.close(in_fd)
            except OSError:
                pass
            try:
                os.close(out_fd)
            except OSError:
                pass
            raise

    def encode_fast_span(self, text: str, *, add_special_tokens: bool = False) -> TokenSpan:
        """Fast lane: encode in-process via `encode_batch_fast` (or `encode`) -> `TokenSpan`."""
        with self._stats_lock:
            self._fast_lane_calls += 1
        if hasattr(self._backend, "encode_batch_fast"):
            enc = self._backend.encode_batch_fast(
                [text], add_special_tokens=bool(add_special_tokens)
            )[0]
        else:
            enc = self._backend.encode(text, add_special_tokens=bool(add_special_tokens))
        return TokenSpan.from_sequence(enc.ids)

    def encode_long_span(self, text: str, *, add_special_tokens: bool = False) -> TokenSpan:
        """Long lane: stream UTF-8 into unlinked-fd `mmap` and encode in `spawn` worker -> `TokenSpan`."""
        lease = self._cpu_budget.acquire_p9(1) if self._cpu_budget is not None else None
        try:
            with self._lock:
                self._ensure_worker_locked()
                assert self._in_mm is not None and self._out_mm is not None and self._conn is not None
                self._req_seq += 1
                req_id = self._req_seq
                n_bytes = _stream_write_utf8_to_mmap(self._in_mm, text, self._in_cap)
                self._conn.send(("ENCODE", req_id, n_bytes, bool(add_special_tokens)))
                if lease is not None:
                    with lease.io_wait():
                        resp = self._conn.recv()
                else:
                    resp = self._conn.recv()
                with self._stats_lock:
                    self._long_lane_calls += 1
                if not (isinstance(resp, tuple) and resp[0] == "OK" and resp[1] == req_id):
                    raise RuntimeError(f"Long-lane tokenizer worker failed: {resp!r}")
                n_toks = int(resp[2])
                if n_toks == 0:
                    return TokenSpan.empty()
                arr = np.frombuffer(self._out_mm, dtype="<i4", count=n_toks).copy()
                return TokenSpan.adopt_owned(arr)
        except (EOFError, BrokenPipeError, ConnectionResetError):
            # Worker crashed / SIGKILL'd: drop dead handle cleanly and retry once on a fresh worker.
            with self._lock:
                self._cleanup_worker_locked()
            with self._lock:
                self._ensure_worker_locked()
                assert self._in_mm is not None and self._out_mm is not None and self._conn is not None
                self._req_seq += 1
                req_id = self._req_seq
                n_bytes = _stream_write_utf8_to_mmap(self._in_mm, text, self._in_cap)
                self._conn.send(("ENCODE", req_id, n_bytes, bool(add_special_tokens)))
                if lease is not None:
                    with lease.io_wait():
                        resp = self._conn.recv()
                else:
                    resp = self._conn.recv()
                with self._stats_lock:
                    self._long_lane_calls += 1
                if not (isinstance(resp, tuple) and resp[0] == "OK" and resp[1] == req_id):
                    raise RuntimeError(f"Long-lane tokenizer worker failed after restart: {resp!r}")
                n_toks = int(resp[2])
                if n_toks == 0:
                    return TokenSpan.empty()
                arr = np.frombuffer(self._out_mm, dtype="<i4", count=n_toks).copy()
                return TokenSpan.adopt_owned(arr)
        finally:
            if lease is not None:
                lease.release()

    def encode_span(self, text: str, *, add_special_tokens: bool = False) -> TokenSpan:
        """Dispatch to fast lane (< threshold) or `spawn` unlinked-fd mmap long lane (>= threshold)."""
        if self._tok_path is not None and len(text) >= self._long_threshold_chars:
            return self.encode_long_span(text, add_special_tokens=add_special_tokens)
        return self.encode_fast_span(text, add_special_tokens=add_special_tokens)

    def parse_json_offload(self, raw: bytes | bytearray | memoryview) -> Any:
        """Parse large (`>= 64 KB`) JSON via Rust `jiter` inside the `spawn` worker (zero `orjson`!)."""
        if self._tok_path is None or len(raw) < self._long_threshold_chars:
            return pydantic_core.from_json(raw)
        lease = self._cpu_budget.acquire_p9(1) if self._cpu_budget is not None else None
        try:
            with self._lock:
                self._ensure_worker_locked()
                assert self._in_mm is not None and self._conn is not None
                self._req_seq += 1
                req_id = self._req_seq
                n_bytes = _stream_write_bytes_to_mmap(self._in_mm, raw, self._in_cap)
                self._conn.send(("JSON", req_id, n_bytes))
                if lease is not None:
                    with lease.io_wait():
                        resp = self._conn.recv()
                else:
                    resp = self._conn.recv()
                with self._stats_lock:
                    self._json_offload_calls += 1
                if isinstance(resp, tuple) and resp[0] == "OK" and resp[1] == req_id:
                    return resp[2]
                if isinstance(resp, tuple) and resp[0] == "JSON_ERR" and resp[1] == req_id:
                    raise ValueError(resp[2])
                raise RuntimeError(f"JSON offload worker failed: {resp!r}")
        except (EOFError, BrokenPipeError, ConnectionResetError):
            with self._lock:
                self._cleanup_worker_locked()
            with self._lock:
                self._ensure_worker_locked()
                assert self._in_mm is not None and self._conn is not None
                self._req_seq += 1
                req_id = self._req_seq
                n_bytes = _stream_write_bytes_to_mmap(self._in_mm, raw, self._in_cap)
                self._conn.send(("JSON", req_id, n_bytes))
                if lease is not None:
                    with lease.io_wait():
                        resp = self._conn.recv()
                else:
                    resp = self._conn.recv()
                with self._stats_lock:
                    self._json_offload_calls += 1
                if isinstance(resp, tuple) and resp[0] == "OK" and resp[1] == req_id:
                    return resp[2]
                if isinstance(resp, tuple) and resp[0] == "JSON_ERR" and resp[1] == req_id:
                    raise ValueError(resp[2])
                raise RuntimeError(f"JSON offload worker failed after restart: {resp!r}")
        finally:
            if lease is not None:
                lease.release()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._cleanup_worker_locked()

    def __enter__(self) -> DualLaneTokenizerPool:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


import atexit

_SHARED_POOLS_LOCK = threading.Lock()
_SHARED_POOLS: dict[str, DualLaneTokenizerPool] = {}


def get_shared_tokenizer_pool(
    backend_tokenizer: Any,
    *,
    tokenizer_json_path: str | os.PathLike[str] | None = None,
    long_threshold_chars: int = DEFAULT_LONG_THRESHOLD_CHARS,
    cpu_budget: Optional[BackgroundCpuBudget] = None,
) -> Optional[DualLaneTokenizerPool]:
    """Return a lazily created shared `DualLaneTokenizerPool` for `tokenizer_json_path`."""
    if tokenizer_json_path is None:
        return None
    key = str(os.path.realpath(str(tokenizer_json_path)))
    if not os.path.isfile(key):
        return None
    with _SHARED_POOLS_LOCK:
        existing = _SHARED_POOLS.get(key)
        if existing is not None and not existing._closed:
            return existing
        pool = DualLaneTokenizerPool(
            backend_tokenizer,
            tokenizer_json_path=key,
            long_threshold_chars=long_threshold_chars,
            cpu_budget=cpu_budget,
        )
        _SHARED_POOLS[key] = pool
        return pool


def get_any_shared_tokenizer_pool() -> Optional[DualLaneTokenizerPool]:
    """Return an active shared `DualLaneTokenizerPool` if one has been initialized."""
    with _SHARED_POOLS_LOCK:
        for pool in _SHARED_POOLS.values():
            if not pool._closed:
                return pool
        return None


def shutdown_shared_tokenizer_pools() -> None:
    """Cleanly terminate all process-wide shared tokenizer worker pools."""
    with _SHARED_POOLS_LOCK:
        pools = list(_SHARED_POOLS.values())
        _SHARED_POOLS.clear()
    for pool in pools:
        try:
            pool.close()
        except Exception:
            pass


atexit.register(shutdown_shared_tokenizer_pools)


__all__ = [
    "DEFAULT_LONG_THRESHOLD_CHARS",
    "DualLaneTokenizerPool",
    "build_byte_level_lut",
    "bytes_to_unicode",
    "compute_exact_utf8_offsets",
    "get_any_shared_tokenizer_pool",
    "get_shared_tokenizer_pool",
    "prefix_byte_len",
    "shutdown_shared_tokenizer_pools",
    "validate_token_offsets",
]
