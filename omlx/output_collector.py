# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-mlx (https://github.com/vllm-project/vllm-mlx).
"""
Output collector for streaming with low-latency optimizations.

This module implements the RequestOutputCollector pattern from vLLM,
providing non-blocking output collection with intelligent aggregation.
"""

import asyncio
from dataclasses import dataclass, replace
from typing import List, Optional

from .request import RequestOutput
from .utils.spsc_egress import (
    EGRESS_FLAG_ERROR,
    EGRESS_FLAG_FINISHED,
    EGRESS_FLAG_NONE,
    EGRESS_FLAG_TOOL_CALL,
    SPSCEgressRing,
)


class RequestOutputCollector:
    """
    Per-request output collector with smart buffering.

    This class implements the vLLM pattern for efficient streaming:
    - Non-blocking get_nowait() to avoid unnecessary task switches
    - Output aggregation when producer is faster than consumer
    - Event-based signaling for efficient waiting
    - Tracking of active consumers for yield optimization

    Usage:
        collector = RequestOutputCollector()

        # Producer side (engine loop)
        collector.put(output)

        # Consumer side (streaming generator)
        output = collector.get_nowait() or await collector.get()
    """

    # Global counter of collectors with waiting consumers
    # Used to optimize: only yield when someone is waiting
    _waiting_consumers: int = 0

    def __init__(self, aggregate: bool = True):
        """
        Initialize the collector.

        Args:
            aggregate: If True, merge outputs when producer gets ahead.
                       This prevents buffer explosion under load.
        """
        self.output: Optional[RequestOutput] = None
        self.ready = asyncio.Event()
        self.aggregate = aggregate
        self._is_waiting = False
        self._terminal = False
        self._terminal_reason: Optional[str] = None
        self._egress_ring: Optional[SPSCEgressRing] = None
        self._slot_id: int = -1

    def attach_egress_ring(self, ring: SPSCEgressRing, *, slot_id: int = 0) -> None:
        """Attach an SPSC egress ring for ~5 us critical-path token handoff (UP4-P9)."""
        self._egress_ring = ring
        self._slot_id = int(slot_id)

    def try_push_token_fast(
        self,
        tok_id: int,
        flags: int = EGRESS_FLAG_NONE,
        payload: object = None,
    ) -> bool:
        """Push `(slot_id, tok_id, flags)` onto the attached SPSC ring without blocking."""
        ring = self._egress_ring
        if ring is None:
            return False
        return ring.try_push(self._slot_id, int(tok_id), int(flags), payload)

    def _drain_ring_into_output(self) -> None:
        """Drain any queued SPSC ring entries into `self.output` (deferred consumer-side merge)."""
        ring = self._egress_ring
        if ring is None or ring.empty:
            return
        items: list = []
        ring.drain_into(items)
        for item in items:
            payload = item[3]
            if payload is None:
                continue
            if self.output is None:
                self.output = payload
            elif self.aggregate:
                self.output = self._merge_outputs(self.output, payload)
            else:
                existing = self.output
                if existing.finished and (
                    not payload.finished
                    or existing.finish_reason in ("abort", "error")
                    or (
                        existing.finish_reason in ("stop", "length")
                        and payload.finish_reason not in ("abort", "error")
                    )
                ):
                    continue
                self.output = payload

    def put(self, output: RequestOutput) -> None:
        """
        Put an output into the collector (non-blocking).

        If aggregation is enabled and an output already exists,
        the new output is merged with the existing one. Once a terminal
        output (``finished=True``) has been observed, late non-terminal
        outputs are dropped even after the consumer has drained the buffer.

        Args:
            output: The RequestOutput to store
        """
        if self._terminal:
            if not output.finished:
                return
            if self._terminal_reason in ("abort", "error"):
                return
            if (
                self._terminal_reason in ("stop", "length")
                and output.finish_reason not in ("abort", "error")
            ):
                return
        ring = self._egress_ring
        if ring is not None:
            flags = EGRESS_FLAG_NONE
            if output.finished:
                flags |= EGRESS_FLAG_FINISHED
            if output.error is not None:
                flags |= EGRESS_FLAG_ERROR
            if output.tool_calls:
                flags |= EGRESS_FLAG_TOOL_CALL
            tok_id = output.new_token_ids[-1] if output.new_token_ids else -1
            if ring.try_push(self._slot_id, int(tok_id), flags, output):
                if output.finished:
                    self._terminal = True
                    self._terminal_reason = output.finish_reason
                self.ready.set()
                return
            # Backpressure fallback: preserve FIFO order by draining ring before merging.
            self._drain_ring_into_output()
        if self.output is None:
            self.output = output
        elif self.aggregate:
            # Merge: combine tokens when producer is ahead
            self.output = self._merge_outputs(self.output, output)
        else:
            existing = self.output
            if existing.finished and (
                not output.finished
                or existing.finish_reason in ("abort", "error")
                or (
                    existing.finish_reason in ("stop", "length")
                    and output.finish_reason not in ("abort", "error")
                )
            ):
                return
            # Replace: just use the new output
            self.output = output
        if output.finished:
            self._terminal = True
            self._terminal_reason = output.finish_reason
        self.ready.set()

    def get_nowait(self) -> Optional[RequestOutput]:
        """
        Get output without blocking.

        This avoids task switching when output is available,
        reducing latency under load.

        Returns:
            The output if available, None otherwise
        """
        self._drain_ring_into_output()
        output = self.output
        if output is not None:
            self.output = None
            self.ready.clear()
        return output

    async def get(self) -> RequestOutput:
        """
        Get output, blocking only if none available.

        This method blocks until an output is available.
        For low-latency streaming, prefer:
            output = collector.get_nowait() or await collector.get()

        Returns:
            The RequestOutput
        """
        # Track that we're waiting (for yield optimization)
        if not self._is_waiting:
            self._is_waiting = True
            RequestOutputCollector._waiting_consumers += 1
        try:
            while self.output is None and (
                self._egress_ring is None or self._egress_ring.empty
            ):
                await self.ready.wait()
            output = self.get_nowait()
            # This should never be None after wait, but satisfy type checker
            if output is None:
                raise RuntimeError(
                    "RequestOutputCollector.get() woke with empty output"
                )
            return output
        finally:
            if self._is_waiting:
                self._is_waiting = False
                RequestOutputCollector._waiting_consumers -= 1

    def _merge_outputs(
        self,
        existing: RequestOutput,
        new: RequestOutput,
    ) -> RequestOutput:
        """
        Merge two outputs when producer gets ahead of consumer.

        Enforces monotonic terminal protection across all 4 finish reasons
        (``stop``, ``length``, ``abort``, ``error``), keeps the
        ``(error, error_code, error_metadata)`` triple atomic, prevents
        post-terminal token/text/logprob appends, and preserves accumulated
        metadata on reverse-order abort/error merges.

        Args:
            existing: The existing output in the buffer
            new: The new output to merge

        Returns:
            Merged RequestOutput
        """
        err_triple: tuple[str | None, str | None, dict[str, object] | None]
        if existing.finished:
            if not new.finished:
                return existing
            if (
                existing.finish_reason in ("abort", "error")
                and new.finish_reason not in ("abort", "error")
            ):
                return existing
            if (
                existing.finish_reason in ("stop", "length")
                and new.finish_reason not in ("abort", "error")
            ):
                return existing
            if existing.error is not None and new.error is None:
                err_triple = (
                    existing.error,
                    existing.error_code,
                    existing.error_metadata,
                )
            elif new.error is not None:
                err_triple = (new.error, new.error_code, new.error_metadata)
            else:
                err_triple = (
                    existing.error,
                    existing.error_code,
                    existing.error_metadata,
                )
            return replace(
                existing,
                finish_reason=new.finish_reason or existing.finish_reason,
                output_token_ids=existing.output_token_ids or new.output_token_ids,
                output_text=existing.output_text or new.output_text,
                prompt_tokens=existing.prompt_tokens or new.prompt_tokens,
                completion_tokens=existing.completion_tokens or new.completion_tokens,
                cached_tokens=existing.cached_tokens or new.cached_tokens,
                first_token_at=(
                    existing.first_token_at
                    if existing.first_token_at is not None
                    else new.first_token_at
                ),
                tool_calls=(
                    existing.tool_calls
                    if existing.tool_calls is not None
                    else new.tool_calls
                ),
                error=err_triple[0],
                error_code=err_triple[1],
                error_metadata=err_triple[2],
                benchmark_prefill_chunks=(
                    existing.benchmark_prefill_chunks
                    or new.benchmark_prefill_chunks
                ),
                benchmark_requested_steps=(
                    existing.benchmark_requested_steps
                    or new.benchmark_requested_steps
                ),
                benchmark_boundary_enabled=(
                    existing.benchmark_boundary_enabled
                    or new.benchmark_boundary_enabled
                ),
                benchmark_cache_block_size=(
                    existing.benchmark_cache_block_size
                    or new.benchmark_cache_block_size
                ),
            )

        # Combine new tokens
        merged_new_token_ids = existing.new_token_ids + new.new_token_ids
        merged_new_text = existing.new_text + new.new_text
        merged_logprobs = (
            (existing.logprobs or []) + (new.logprobs or [])
            if existing.logprobs or new.logprobs
            else None
        )
        if new.error is not None:
            err_triple = (new.error, new.error_code, new.error_metadata)
        else:
            err_triple = (
                existing.error,
                existing.error_code,
                existing.error_metadata,
            )

        if new.finished and new.finish_reason in ("abort", "error"):
            return replace(
                new,
                new_token_ids=merged_new_token_ids,
                new_text=merged_new_text,
                output_token_ids=new.output_token_ids or existing.output_token_ids,
                output_text=new.output_text or existing.output_text,
                prompt_tokens=new.prompt_tokens or existing.prompt_tokens,
                completion_tokens=new.completion_tokens or existing.completion_tokens,
                cached_tokens=new.cached_tokens or existing.cached_tokens,
                generated_at=(
                    existing.generated_at
                    if existing.generated_at is not None
                    else new.generated_at
                ),
                generated_until=(
                    new.generated_until
                    if new.generated_until is not None
                    else existing.generated_until
                ),
                first_token_at=(
                    new.first_token_at
                    if new.first_token_at is not None
                    else existing.first_token_at
                ),
                tool_calls=(
                    new.tool_calls
                    if new.tool_calls is not None
                    else existing.tool_calls
                ),
                logprobs=merged_logprobs,
                error=err_triple[0],
                error_code=err_triple[1],
                error_metadata=err_triple[2],
                benchmark_prefill_chunks=(
                    new.benchmark_prefill_chunks
                    or existing.benchmark_prefill_chunks
                ),
                benchmark_requested_steps=(
                    new.benchmark_requested_steps
                    or existing.benchmark_requested_steps
                ),
                benchmark_boundary_enabled=(
                    new.benchmark_boundary_enabled
                    or existing.benchmark_boundary_enabled
                ),
                benchmark_cache_block_size=(
                    new.benchmark_cache_block_size
                    or existing.benchmark_cache_block_size
                ),
            )

        return replace(
            new,
            new_token_ids=merged_new_token_ids,
            new_text=merged_new_text,
            generated_at=(
                existing.generated_at
                if existing.generated_at is not None
                else new.generated_at
            ),
            generated_until=(
                new.generated_until
                if new.generated_until is not None
                else existing.generated_until
            ),
            logprobs=merged_logprobs,
            error=err_triple[0],
            error_code=err_triple[1],
            error_metadata=err_triple[2],
        )

    def clear(self) -> None:
        """Clear any pending output."""
        if self._egress_ring is not None:
            self._egress_ring.clear()
        self.output = None
        self._terminal = False
        self._terminal_reason = None
        self.ready.clear()
        if self._is_waiting:
            self._is_waiting = False
            RequestOutputCollector._waiting_consumers -= 1

    @classmethod
    def has_waiting_consumers(cls) -> bool:
        """Check if any collector has waiting consumers.

        Used by engine to optimize: only yield when someone is waiting.
        """
        return cls._waiting_consumers > 0


@dataclass
class RequestStreamState:
    """
    Tracks streaming state for a request.

    This is used to implement stream_interval batching,
    allowing tokens to be accumulated before sending.
    """

    stream_interval: int = 1
    sent_tokens: int = 0

    def should_send(self, total_tokens: int, finished: bool) -> bool:
        """
        Determine if output should be sent based on stream_interval.

        Args:
            total_tokens: Total tokens generated so far
            finished: Whether generation is complete

        Returns:
            True if output should be sent
        """
        # Always send on finish
        if finished:
            return True
        # Always send first token (for low TTFT)
        if self.sent_tokens == 0:
            return True
        # Send if we've accumulated enough tokens
        return (total_tokens - self.sent_tokens) >= self.stream_interval

    def mark_sent(self, total_tokens: int) -> None:
        """
        Update state after sending output.

        Args:
            total_tokens: Total tokens at time of send
        """
        self.sent_tokens = total_tokens
