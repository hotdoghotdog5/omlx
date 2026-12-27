# SPDX-License-Identifier: Apache-2.0
"""
Cache Recovery Manager for oMLX.

This module handles error recovery for cache corruption and other cache-related
failures, enabling the scheduler to continue processing after encountering errors.
"""

from __future__ import annotations

import gc
import logging
from typing import TYPE_CHECKING, Any

from ..exceptions import is_cache_corruption_error

if TYPE_CHECKING:
    from ..request import Request, RequestStatus
    from ..prefix_cache import BlockAwarePrefixCache

logger = logging.getLogger(__name__)


class CacheRecoveryManager:
    """
    Manages cache error recovery for the scheduler.

    This class provides methods to detect and recover from cache corruption,
    including clearing caches and rescheduling affected requests.
    """

    def __init__(
        self,
        block_aware_cache: Optional["BlockAwarePrefixCache"] = None,
    ):
        """
        Initialize the cache recovery manager.

        Args:
            block_aware_cache: Block-aware prefix cache (paged SSD-based).
        """
        self.block_aware_cache = block_aware_cache

    def is_cache_corruption(self, error: Exception) -> bool:
        """
        Check if an error indicates cache corruption.

        Args:
            error: The exception to check.

        Returns:
            True if the error appears to be cache corruption.
        """
        return is_cache_corruption_error(error)

    def recover(
        self,
        batch_generator_holder: Any,
        request_id_to_uid: Dict[str, int],
        uid_to_request_id: Dict[int, str],
        request_detokenizers: Dict[str, Any],
    ) -> None:
        """
        Recover from cache corruption error.

        This method clears the batch generator and all caches, resetting
        the system to a clean state.

        Args:
            batch_generator_holder: Object holding the batch_generator reference.
            request_id_to_uid: Mapping of request IDs to UIDs.
            uid_to_request_id: Mapping of UIDs to request IDs.
            request_detokenizers: Dict of request detokenizers.
        """
        # Clear batch generator (this is the source of the corruption)
        batch_generator_holder.batch_generator = None
        if hasattr(batch_generator_holder, '_current_sampler_params'):
            batch_generator_holder._current_sampler_params = None

        # Clear cache
        if self.block_aware_cache is not None:
            self.block_aware_cache.clear()

        # Clear UID mappings
        request_id_to_uid.clear()
        uid_to_request_id.clear()

        # Clear detokenizer state to prevent contamination after recovery
        request_detokenizers.clear()

        # Force garbage collection
        gc.collect()

        logger.info("Cache recovery completed")

    def recover_request(
        self,
        request: Request,
        *,
        running: dict[str, Request] | None = None,
        waiting: Any = None,
        request_status_waiting: RequestStatus | None = None,
        request_id_to_uid: dict[str, int] | None = None,
        uid_to_request_id: dict[int, str] | None = None,
        request_detokenizers: dict[str, Any] | None = None,
        corrupt_block_hash: bytes | None = None,
    ) -> bool:
        """omlx#5763 row-isolated recovery for a single corrupt request/block.

        Drops only the offending request's block table, session cursor hashes,
        UID mapping, and detokenizer state (plus force-removing ``corrupt_block_hash``
        if supplied), leaving all healthy concurrent requests intact.
        """
        req_id = request.request_id
        cache = self.block_aware_cache
        if cache is not None:
            paged = getattr(cache, "paged_cache", None)
            if paged is not None:
                if corrupt_block_hash is not None:
                    bmap = getattr(paged, "cached_block_hash_to_block", None)
                    if bmap is not None:
                        remove_hash = getattr(bmap, "remove_hash", None)
                        if callable(remove_hash):
                            remove_hash(bytes(corrupt_block_hash))
                        else:
                            radix = getattr(bmap, "_radix_index", None)
                            if radix is not None:
                                radix.remove_force(bytes(corrupt_block_hash))
                delete_bt = getattr(paged, "delete_block_table", None)
                if callable(delete_bt):
                    delete_bt(req_id)
            truncate_fn = getattr(cache, "truncate_session_hashes", None)
            if callable(truncate_fn):
                truncate_fn(req_id, 0)

        if request_id_to_uid is not None:
            uid = request_id_to_uid.pop(req_id, None)
            if uid is not None and uid_to_request_id is not None:
                uid_to_request_id.pop(uid, None)
        if request_detokenizers is not None:
            request_detokenizers.pop(req_id, None)

        request.batch_uid = None
        request.prompt_cache = None
        if hasattr(request, "block_table"):
            request.block_table = None
        request.cached_tokens = 0
        request.prefill_resumed_tokens = 0
        if hasattr(request, "shared_prefix_blocks"):
            request.shared_prefix_blocks = 0
        request.remaining_tokens = request.prompt_token_ids
        if request_status_waiting is not None:
            request.status = request_status_waiting

        if running is not None and req_id in running:
            del running[req_id]
        if waiting is not None:
            waiting.appendleft(request)

        logger.warning(
            "Row-isolated cache recovery completed for request %s (healthy requests preserved)",
            req_id,
        )
        return True

    def isolate_corrupt_requests(
        self,
        corrupt_request_ids: list[str],
        running: dict[str, Request],
        waiting: Any,
        request_status_waiting: RequestStatus,
        *,
        request_id_to_uid: dict[str, int] | None = None,
        uid_to_request_id: dict[int, str] | None = None,
        request_detokenizers: dict[str, Any] | None = None,
        corrupt_hashes_by_req: dict[str, bytes] | None = None,
    ) -> int:
        """Isolate a batch of affected requests without clearing healthy peers."""
        isolated = 0
        for req_id in corrupt_request_ids:
            req = running.get(req_id)
            if req is None:
                continue
            bad_hash = corrupt_hashes_by_req.get(req_id) if corrupt_hashes_by_req else None
            if self.recover_request(
                req,
                running=running,
                waiting=waiting,
                request_status_waiting=request_status_waiting,
                request_id_to_uid=request_id_to_uid,
                uid_to_request_id=uid_to_request_id,
                request_detokenizers=request_detokenizers,
                corrupt_block_hash=bad_hash,
            ):
                isolated += 1
        return isolated

    def reschedule_running_requests(
        self,
        running: Dict[str, "Request"],
        waiting: Any,  # deque[Request]
        request_status_waiting: "RequestStatus",
    ) -> int:
        """
        Move running requests back to waiting queue for retry.

        Args:
            running: Dictionary of running requests by ID.
            waiting: Deque of waiting requests.
            request_status_waiting: The WAITING status enum value.

        Returns:
            Number of requests rescheduled.
        """
        count = len(running)

        for request_id, request in list(running.items()):
            # Reset request state
            request.status = request_status_waiting
            request.batch_uid = None
            request.prompt_cache = None
            request.cached_tokens = 0
            request.prefill_resumed_tokens = 0
            request.remaining_tokens = request.prompt_token_ids

            # Move to waiting queue (at front for priority)
            waiting.appendleft(request)
            del running[request_id]

        if count > 0:
            logger.info(f"Rescheduled {count} requests for retry")

        return count
