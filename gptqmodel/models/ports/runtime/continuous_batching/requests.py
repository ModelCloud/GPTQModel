# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Continuous-batching request containers.

Adapted from ``transformers.generation.continuous_batching.requests``
(Apache-2.0, Copyright The HuggingFace Team). The request state machine lives
in :mod:`runtime.paged_attention_cache`; this module adds the future-state
containers used by the scheduler and runner.
"""

from __future__ import annotations

import warnings

from ..paged_attention_cache import GenerationOutput, RequestState, RequestStatus
from .utils import get_device_and_memory_breakdown as _utils_get_device_and_memory_breakdown
from .utils import logger


# Temporary token ID representing a token that has not been generated yet.
TMP_TOKEN_ID = -1


def get_device_and_memory_breakdown():
    warnings.warn(
        "`get_device_and_memory_breakdown` has been moved to continuous_batching/utils.py and will be deleted from "
        "requests.py in v5.24. Please import it from there instead.",
        FutureWarning,
        stacklevel=2,
    )
    return _utils_get_device_and_memory_breakdown()


class FutureRequestState:
    """Tracks the current state of a request and the relevant information to update it."""

    __slots__ = ("state", "has_new_token", "complete_blocks", "query_length")

    def __init__(
        self, state: RequestState, has_new_token: bool, complete_blocks: dict[str, int], query_length: int
    ) -> None:
        self.state = state
        self.has_new_token = has_new_token
        self.complete_blocks = complete_blocks
        self.query_length = query_length


class FutureBatch:
    """A container to describe a batch to be scheduled."""

    __slots__ = ("requests", "token_budget", "cache_budget")

    def __init__(self, requests: list[FutureRequestState], token_budget: int, cache_budget: int) -> None:
        self.requests = requests
        self.token_budget = token_budget
        self.cache_budget = cache_budget


def create_warmup_future_states(
    num: int,
    status: RequestStatus,
    num_q_tokens: int,
    max_kv_read: int,
    cache,
) -> list[FutureRequestState]:
    """Create a list of FutureRequestStates for the warmup of continuous batching."""
    request_ids = [f"__warmup_{status.name}_{i}__" for i in range(num)]
    total_tokens = num_q_tokens + max_kv_read
    future_states = []
    for req_id in request_ids:
        state = RequestState(request_id=req_id, initial_tokens=[0] * total_tokens, max_new_tokens=1)
        state._status = status  # bypass the property setter to avoid the lifecycle side effects
        state.tokens_to_process = [0] * num_q_tokens
        state.position_offset = max_kv_read
        # Stop if allocation fails for any request. Since position_offset acts as the past length, this allocates
        # enough cache for the whole fake request (past + query).
        if not cache.can_store_request_tokens(state, num_q_tokens):
            return future_states
        future_states.append(
            FutureRequestState(state, has_new_token=True, complete_blocks=0, query_length=num_q_tokens)
        )
    return future_states


__all__ = [
    "TMP_TOKEN_ID",
    "FutureBatch",
    "FutureRequestState",
    "GenerationOutput",
    "RequestState",
    "RequestStatus",
    "create_warmup_future_states",
    "get_device_and_memory_breakdown",
    "logger",
]
