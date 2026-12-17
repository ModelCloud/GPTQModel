# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned continuous-batching runtime.

Adapted from ``transformers.generation.continuous_batching`` (Apache-2.0,
Copyright The HuggingFace Team). The scheduler, request containers, logits
processors, input/output buffers, initialization, offloading, model runner,
manager, and mixin are all package-owned here.
"""

from .cb_logits_processors import (
    ContinuousBatchingLogitsProcessor,
    ContinuousBatchingLogitsProcessorList,
    ContinuousBatchingTemperatureLogitsWarper,
    ContinuousBatchingTopKLogitsWarper,
    ContinuousBatchingTopPLogitsWarper,
)
from .continuous_api import (
    BackgroundThreadStatus,
    ContinuousBatchingManager,
    ContinuousBatchProcessor,
    ContinuousMixin,
    OutputRouter,
    ProtoPretrainedModel,
)
from .distributed import DistributedHelper
from .initialization import (
    BOUNDS,
    FALLBACK_DEFAULTS,
    check_cb_values_bounds,
    decide_use_async_batching,
    decide_use_cuda_graphs,
    ensure_decode_fast_path_is_available,
    resolve_compile_configs,
    resolve_continuous_batching_config,
    resolve_max_memory_percent,
    resolve_using_hints,
    resolve_without_hints,
    update_cb_config_after_cache_creation,
)
from .input_outputs import (
    ContinuousBatchingAsyncIOs,
    ContinuousBatchingIOs,
    HostDeviceIOPair,
    PagedAttentionArgs,
)
from .model_runner import ModelRunner, infer_max_single_request_tokens
from .offloading_manager import OffloadingManager, contiguous_runs
from .requests import (
    TMP_TOKEN_ID,
    FutureBatch,
    FutureRequestState,
    GenerationOutput,
    RequestState,
    RequestStatus,
    create_warmup_future_states,
)
from .scheduler import (
    SCHEDULER_MAPPING,
    FIFOScheduler,
    PrefillFirstScheduler,
    Scheduler,
)
from .utils import (
    CudaGraphBuffer,
    ThreadLocalCounter,
    WorkloadHints,
    aligned_divide,
    attn_mask_is_needed,
    build_attention_mask,
    drain_queue,
    exact_div,
    find_head_dim,
    find_num_key_value_heads,
    get_accelerator_graph_name,
    get_available_devices,
    get_device_and_memory_breakdown,
    is_psutil_available,
    pad_to_interval,
    pad_to_pow2,
)


__all__ = [
    "BOUNDS",
    "FALLBACK_DEFAULTS",
    "SCHEDULER_MAPPING",
    "TMP_TOKEN_ID",
    "BackgroundThreadStatus",
    "ContinuousBatchProcessor",
    "ContinuousBatchingAsyncIOs",
    "ContinuousBatchingIOs",
    "ContinuousBatchingLogitsProcessor",
    "ContinuousBatchingLogitsProcessorList",
    "ContinuousBatchingManager",
    "ContinuousMixin",
    "ContinuousBatchingTemperatureLogitsWarper",
    "ContinuousBatchingTopKLogitsWarper",
    "ContinuousBatchingTopPLogitsWarper",
    "CudaGraphBuffer",
    "DistributedHelper",
    "FIFOScheduler",
    "FutureBatch",
    "FutureRequestState",
    "GenerationOutput",
    "HostDeviceIOPair",
    "ModelRunner",
    "OffloadingManager",
    "OutputRouter",
    "PagedAttentionArgs",
    "PrefillFirstScheduler",
    "ProtoPretrainedModel",
    "RequestState",
    "RequestStatus",
    "Scheduler",
    "ThreadLocalCounter",
    "WorkloadHints",
    "aligned_divide",
    "attn_mask_is_needed",
    "build_attention_mask",
    "check_cb_values_bounds",
    "contiguous_runs",
    "create_warmup_future_states",
    "decide_use_async_batching",
    "decide_use_cuda_graphs",
    "drain_queue",
    "ensure_decode_fast_path_is_available",
    "exact_div",
    "find_head_dim",
    "find_num_key_value_heads",
    "get_accelerator_graph_name",
    "get_available_devices",
    "get_device_and_memory_breakdown",
    "infer_max_single_request_tokens",
    "is_psutil_available",
    "pad_to_interval",
    "pad_to_pow2",
    "resolve_compile_configs",
    "resolve_continuous_batching_config",
    "resolve_max_memory_percent",
    "resolve_using_hints",
    "resolve_without_hints",
    "update_cb_config_after_cache_creation",
]
