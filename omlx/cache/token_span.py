# SPDX-License-Identifier: MIT
"""Immutable zero-copy int32 TokenSpan v2 (PR-ABI-2 shared primitive).

Hardens all 8 RT2-D5 defects identified against the RT1 prototype:
  1. Empty singleton + compact copy on `len <= 64` or `len * 8 < backing_len`
     (checked against the root NumPy base array to block chained-slice leaks).
  2. Defensive copy in `from_sequence()` (never mutates caller arrays or
     leaves writable alias corruption); explicit `adopt_owned()` for zero-copy
     ownership transfer of owned contiguous int32 arrays or readonly memoryviews.
  3. Exact-int, int32-range-checked `__eq__` (no float coercion, no bool match,
     no ValueError on strings, no OverflowError on big ints).
  4. Lazy `map(int, self._arr)` iteration when `len > 4096` (eliminating the
     ~39.99 MiB peak from `tolist()` on `next(iter(sp1m))`).
  5. Full `collections.abc.Sequence[int]` compliance plus `__add__`, `__radd__`,
     vectorized chunked `index()`, `count()`, `__contains__()`, and
     `common_prefix_len()`.
  6. Compact `__reduce__` serializing only active slice bytes (4 B for `sp[-1:]`),
     O(1) immutable `__copy__`/`__deepcopy__`, and bounded `__repr__`.
  7. Unhashable (`__hash__ = None`, matching `list`), zero-copy readonly
     `as_memoryview()` / `as_array()`, `<i4` `tobytes()`, and `to_list()`.
  8. Strict `__slots__ = ("_arr",)` footprint (4 B/token backing vs ~36-40 B/token
     for Python `list[int]`).
"""

from __future__ import annotations

import array
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, overload

import numpy as np

_I4_DTYPE = np.dtype("<i4")
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_COMPACT_MAX_LEN = 64
_COMPACT_RATIO = 8
_ITER_TOLIST_THRESHOLD = 4096
_CHUNK_SIZE = 8192
_REPR_FULL_LIMIT = 16
_REPR_EDGE = 4
_I4_MV_FORMATS = ("i", "<i", "l", "<l")


def _is_strict_int(value: Any) -> bool:
    return type(value) is int or (
        isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
    )


def _root_len(arr: np.ndarray) -> int:
    base = arr.base
    while isinstance(base, np.ndarray) and base.base is not None:
        base = base.base
    if isinstance(base, np.ndarray):
        return int(base.size)
    if base is not None:
        target = base.obj if isinstance(base, memoryview) and base.obj is not None else base
        try:
            return max(int(arr.size), memoryview(target).nbytes // 4)
        except TypeError:
            pass
    return int(arr.size)


def _check_int_array_bounds(arr: np.ndarray) -> None:
    if arr.size == 0:
        return
    if arr.dtype == _I4_DTYPE:
        return
    if arr.dtype.kind == "i":
        if arr.dtype.itemsize <= 4:
            return
        if int(arr.min()) < _INT32_MIN or int(arr.max()) > _INT32_MAX:
            raise OverflowError("TokenSpan integer value out of int32 range")
    elif arr.dtype.kind == "u":
        if arr.dtype.itemsize <= 2:
            return
        if int(arr.max()) > _INT32_MAX:
            raise OverflowError("TokenSpan unsigned integer value out of int32 range")
    else:
        raise TypeError(f"TokenSpan requires signed/unsigned integer dtype, got {arr.dtype}")


def _unpickle_token_span(raw: bytes) -> TokenSpan:
    if not raw:
        return _EMPTY_SPAN
    if len(raw) % 4 != 0:
        raise ValueError(f"Corrupted TokenSpan pickle payload length: {len(raw)}")
    arr = np.frombuffer(raw, dtype=_I4_DTYPE).copy()
    arr.flags.writeable = False
    return TokenSpan._wrap_readonly(arr)


class TokenSpan(Sequence[int]):
    """Immutable 1D little-endian int32 token sequence with zero-copy views."""

    __slots__ = ("_arr",)
    __hash__ = None  # type: ignore[assignment]

    _arr: np.ndarray

    def __new__(cls, tokens: Iterable[int] | None = None) -> TokenSpan:
        if tokens is None:
            return _EMPTY_SPAN
        if isinstance(tokens, TokenSpan):
            return tokens
        return cls.from_sequence(tokens)

    @classmethod
    def _wrap_readonly(cls, arr: np.ndarray) -> TokenSpan:
        obj = object.__new__(cls)
        obj._arr = arr
        return obj

    @classmethod
    def empty(cls) -> TokenSpan:
        return _EMPTY_SPAN

    @classmethod
    def from_sequence(cls, seq: Iterable[int]) -> TokenSpan:
        """Construct an immutable TokenSpan by copying `seq` into readonly `<i4`."""
        if isinstance(seq, TokenSpan):
            return seq
        if isinstance(seq, (str, bytes, bytearray)):
            raise TypeError("TokenSpan expects integer token IDs, not str/bytes")

        if isinstance(seq, memoryview):
            if seq.ndim != 1:
                raise ValueError(f"TokenSpan requires 1D memoryview, got ndim={seq.ndim}")
            if seq.itemsize != 4 or seq.format not in _I4_MV_FORMATS:
                raise TypeError(
                    f"TokenSpan memoryview requires 4-byte little-endian int32, got format={seq.format!r}"
                )
            if len(seq) == 0:
                return _EMPTY_SPAN
            arr = np.frombuffer(seq, dtype=_I4_DTYPE).copy()
            arr.flags.writeable = False
            return cls._wrap_readonly(arr)

        if isinstance(seq, np.ndarray):
            if seq.ndim != 1:
                raise ValueError(f"TokenSpan requires 1D array, got ndim={seq.ndim}")
            if seq.dtype.kind not in ("i", "u"):
                raise TypeError(f"TokenSpan requires integer ndarray, got dtype={seq.dtype}")
            if seq.size == 0:
                return _EMPTY_SPAN
            _check_int_array_bounds(seq)
            arr = np.array(seq, dtype=_I4_DTYPE, order="C", copy=True)
            arr.flags.writeable = False
            return cls._wrap_readonly(arr)

        if isinstance(seq, array.array):
            if seq.typecode not in ("b", "B", "h", "H", "i", "I", "l", "L", "q", "Q"):
                raise TypeError(f"TokenSpan requires integer array.array, got typecode={seq.typecode!r}")
            if len(seq) == 0:
                return _EMPTY_SPAN
            tmp = np.asarray(seq)
            _check_int_array_bounds(tmp)
            arr = np.array(tmp, dtype=_I4_DTYPE, order="C", copy=True)
            arr.flags.writeable = False
            return cls._wrap_readonly(arr)

        items = seq if isinstance(seq, Sequence) else list(seq)
        n = len(items)
        if n == 0:
            return _EMPTY_SPAN
        for x in items:
            if not _is_strict_int(x):
                raise TypeError(f"TokenSpan elements must be exact int (got {type(x).__name__})")
            xv = int(x)
            if xv < _INT32_MIN or xv > _INT32_MAX:
                raise OverflowError(f"TokenSpan element {xv} out of int32 range")
        arr = np.fromiter((int(x) for x in items), dtype=_I4_DTYPE, count=n)
        arr.flags.writeable = False
        return cls._wrap_readonly(arr)

    @classmethod
    def adopt_owned(cls, buf: np.ndarray | memoryview) -> TokenSpan:
        """Zero-copy ownership transfer of an owned contiguous `<i4` array or readonly memoryview.

        Rejects writable views/aliases to guarantee immutability and prevent cache corruption.
        """
        if isinstance(buf, memoryview):
            if not buf.readonly:
                raise ValueError("adopt_owned() rejects writable memoryview; use from_sequence() to copy")
            if buf.ndim != 1 or not buf.c_contiguous:
                raise ValueError("adopt_owned() requires a 1D C-contiguous readonly memoryview")
            if buf.itemsize != 4 or buf.format not in _I4_MV_FORMATS:
                raise TypeError(
                    f"adopt_owned() requires 4-byte little-endian int32 memoryview, got format={buf.format!r}"
                )
            if len(buf) == 0:
                return _EMPTY_SPAN
            arr = np.frombuffer(buf, dtype=_I4_DTYPE)
            if arr.flags.writeable:
                raise ValueError("adopt_owned() backing buffer must be read-only")
            return cls._wrap_readonly(arr)

        if not isinstance(buf, np.ndarray):
            raise TypeError(f"adopt_owned() expects np.ndarray or readonly memoryview, got {type(buf).__name__}")
        if buf.ndim != 1 or not buf.flags.c_contiguous:
            raise ValueError("adopt_owned() requires a 1D C-contiguous ndarray")
        if buf.dtype != _I4_DTYPE:
            raise TypeError(f"adopt_owned() requires dtype=<i4 (int32), got {buf.dtype}")
        if buf.size == 0:
            return _EMPTY_SPAN
        if not buf.flags.owndata and buf.flags.writeable:
            raise ValueError("adopt_owned() rejects writable non-owning ndarray view (alias corruption guard)")
        if buf.flags.writeable:
            buf.flags.writeable = False
        return cls._wrap_readonly(buf)

    @property
    def nbytes(self) -> int:
        return int(self._arr.nbytes)

    @property
    def backing_nbytes(self) -> int:
        return _root_len(self._arr) * 4

    def as_array(self) -> np.ndarray:
        """Return the read-only zero-copy `<i4` NumPy view."""
        return self._arr

    def as_memoryview(self) -> memoryview:
        """Return a read-only zero-copy `memoryview` over the `<i4` backing."""
        return memoryview(self._arr)

    def tobytes(self) -> bytes:
        """Return exact little-endian `<i4` bytes (matches Format '6' CC_SHA256 framing)."""
        return self._arr.tobytes()

    def to_list(self) -> list[int]:
        """Materialize a Python `list[int]` (e.g. for JSON serialization)."""
        return self._arr.tolist()

    def common_prefix_len(self, other: Sequence[int]) -> int:
        """Vectorized common-prefix length against another TokenSpan or Sequence[int]."""
        if isinstance(other, TokenSpan):
            a = self._arr
            b = other._arr
            n = min(int(a.size), int(b.size))
            if n == 0:
                return 0
            pos = 0
            while pos < n:
                end = min(n, pos + _CHUNK_SIZE)
                diff = np.flatnonzero(a[pos:end] != b[pos:end])
                if diff.size:
                    return pos + int(diff[0])
                pos = end
            return n
        n = min(len(self._arr), len(other))
        for i in range(n):
            ov = other[i]
            if not _is_strict_int(ov) or int(self._arr[i]) != int(ov):
                return i
        return n

    def __len__(self) -> int:
        return int(self._arr.size)

    def __bool__(self) -> bool:
        return bool(self._arr.size != 0)

    @overload
    def __getitem__(self, key: int) -> int: ...

    @overload
    def __getitem__(self, key: slice) -> TokenSpan: ...

    def __getitem__(self, key: int | slice) -> int | TokenSpan:
        if isinstance(key, slice):
            sub = self._arr[key]
            new_len = int(sub.size)
            if new_len == 0:
                return _EMPTY_SPAN
            root = _root_len(self._arr)
            needs_compact = (
                (not sub.flags.c_contiguous)
                or new_len <= _COMPACT_MAX_LEN
                or (new_len * _COMPACT_RATIO < root)
            )
            if needs_compact:
                arr = np.array(sub, dtype=_I4_DTYPE, order="C", copy=True)
                arr.flags.writeable = False
                return TokenSpan._wrap_readonly(arr)
            return TokenSpan._wrap_readonly(sub)

        if not _is_strict_int(key):
            raise TypeError(f"TokenSpan indices must be integers or slices, not {type(key).__name__}")
        idx = int(key)
        n = int(self._arr.size)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError("TokenSpan index out of range")
        return int(self._arr[idx])

    def __iter__(self) -> Iterator[int]:
        if self._arr.size <= _ITER_TOLIST_THRESHOLD:
            return iter(self._arr.tolist())
        return map(int, self._arr)

    def __reversed__(self) -> Iterator[int]:
        rev = self._arr[::-1]
        if rev.size <= _ITER_TOLIST_THRESHOLD:
            return iter(rev.tolist())
        return map(int, rev)

    def __contains__(self, value: object) -> bool:
        if not _is_strict_int(value):
            return False
        iv = int(value)  # type: ignore[arg-type]
        if iv < _INT32_MIN or iv > _INT32_MAX:
            return False
        a = self._arr
        n = int(a.size)
        pos = 0
        while pos < n:
            end = min(n, pos + _CHUNK_SIZE)
            if bool(np.any(a[pos:end] == iv)):
                return True
            pos = end
        return False

    def index(self, value: Any, start: int = 0, stop: int | None = None) -> int:
        n = int(self._arr.size)
        s, e, _ = slice(start, n if stop is None else stop).indices(n)
        if not _is_strict_int(value):
            raise ValueError(f"{value!r} is not in TokenSpan")
        iv = int(value)
        if iv < _INT32_MIN or iv > _INT32_MAX:
            raise ValueError(f"{value!r} is not in TokenSpan")
        a = self._arr
        pos = s
        while pos < e:
            end = min(e, pos + _CHUNK_SIZE)
            hits = np.flatnonzero(a[pos:end] == iv)
            if hits.size:
                return pos + int(hits[0])
            pos = end
        raise ValueError(f"{value!r} is not in TokenSpan")

    def count(self, value: Any) -> int:
        if not _is_strict_int(value):
            return 0
        iv = int(value)
        if iv < _INT32_MIN or iv > _INT32_MAX:
            return 0
        return int(np.count_nonzero(self._arr == iv))

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, TokenSpan):
            return bool(np.array_equal(self._arr, other._arr))
        if isinstance(other, (str, bytes, bytearray)):
            return False
        if isinstance(other, np.ndarray):
            if other.ndim != 1 or other.dtype.kind not in ("i", "u"):
                return False
            if int(other.size) != int(self._arr.size):
                return False
            if self._arr.size == 0:
                return True
            if other.dtype == _I4_DTYPE:
                return bool(np.array_equal(self._arr, other))
            try:
                _check_int_array_bounds(other)
            except (OverflowError, TypeError):
                return False
            return bool(np.array_equal(self._arr, other.astype(_I4_DTYPE, copy=False)))
        if isinstance(other, Sequence):
            n = int(self._arr.size)
            if len(other) != n:
                return False
            if n == 0:
                return True
            for x in other:
                if not _is_strict_int(x):
                    return False
                xv = int(x)
                if xv < _INT32_MIN or xv > _INT32_MAX:
                    return False
            rhs = np.fromiter((int(x) for x in other), dtype=_I4_DTYPE, count=n)
            return bool(np.array_equal(self._arr, rhs))
        return NotImplemented  # type: ignore[return-value]

    def __add__(self, other: Any) -> TokenSpan:
        if isinstance(other, TokenSpan):
            if self._arr.size == 0:
                return other
            if other._arr.size == 0:
                return self
            arr = np.concatenate((self._arr, other._arr))
            arr.flags.writeable = False
            return TokenSpan._wrap_readonly(arr)
        if isinstance(other, (str, bytes, bytearray)):
            return NotImplemented
        if isinstance(other, Sequence):
            rhs = TokenSpan.from_sequence(other)
            return self + rhs
        return NotImplemented

    def __radd__(self, other: Any) -> TokenSpan:
        if isinstance(other, (str, bytes, bytearray)):
            return NotImplemented
        if isinstance(other, Sequence):
            lhs = TokenSpan.from_sequence(other)
            return lhs + self
        return NotImplemented

    def __reduce__(self) -> tuple[Any, tuple[bytes]]:
        return (_unpickle_token_span, (self._arr.tobytes(),))

    def __copy__(self) -> TokenSpan:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> TokenSpan:
        return self

    def __repr__(self) -> str:
        n = int(self._arr.size)
        if n <= _REPR_FULL_LIMIT:
            return f"TokenSpan({self._arr.tolist()})"
        head = self._arr[:_REPR_EDGE].tolist()
        tail = self._arr[-_REPR_EDGE:].tolist()
        return f"TokenSpan(len={n}, head={head}, tail={tail})"


_EMPTY_ARR = np.empty(0, dtype=_I4_DTYPE)
_EMPTY_ARR.flags.writeable = False
_EMPTY_SPAN = TokenSpan._wrap_readonly(_EMPTY_ARR)

__all__ = ["TokenSpan"]
