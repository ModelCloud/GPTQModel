# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# Torch runtime for VPTQ (Vector Post-Training Quantization) checkpoints.
# Codebook / index layout follows the VPTQ reference implementation
# (https://github.com/microsoft/VPTQ, MIT licensed) so checkpoints stay
# interoperable with the upstream ecosystem.

from __future__ import annotations

import math
from ctypes import c_float
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.python import has_gil_disabled
from ...utils.rocm import IS_ROCM
from ...utils.torch import dynamo_is_compiling, torch_compile
from ...utils.vptq import (
    unpack_vptq_indices,
    vptq_group_setting,
    vptq_index_bits,
    vptq_outlier_enabled,
    vptq_packed_words,
    vptq_weight_is_finite,
)
from . import WeightOnlyQuantLinear
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._numerics import (
    bias_narrows_losslessly,
    codebook_rounding_dtype,
    linear_fp32_reduce,
    linear_needs_wide_bias,
    linear_wide_bias,
)
from ._runtime_cache import tensor_cache_key


log = setup_logger()


# Round-to-nearest overflow midpoints. FP32 arithmetic has already rounded
# the bound, so wider activations only need it to be finite.
_FP16_OVERFLOW = 65520.0
_BF16_OVERFLOW = 2.0**128 - 2.0**119
# BF16 rounds this midpoint between 65280 and 65536 up to 65536,
# which overflows the subsequent FP16 cast.
_BF16_TO_FP16_OVERFLOW = 65408.0

# Limit decoded weight scratch during autoregressive decode. Keep a single
# GEMM for prefill, where splitting output rows can select a slower GEMM.
_VPTQ_FORWARD_TILE_BYTES = 96 * 1024 * 1024
_VPTQ_FORWARD_TILE_MAX_ROWS = 4096
_VPTQ_TILED_MAX_TOKENS = 16
# Bound the FP32 reduction product plane of the CUDA prefill path without
# splitting the reconstructed weight. Row chunks follow the measured CUDA
# regime: narrow outputs use 2048 rows, wide outputs 1024 rows.
_VPTQ_PREFILL_PRODUCT_BYTES = 32 * 1024 * 1024
_VPTQ_PREFILL_CHUNK_ROWS = 2048
_VPTQ_PREFILL_CHUNK_ROWS_WIDE_OUT = 1024
_VPTQ_PREFILL_WIDE_OUT_THRESHOLD = 8192
# Bound the residual gather temporary added to the already-materialized main
# tile. The main gather stays live until the residual add finishes, so a
# full-size residual copy doubles the decode scratch on the default residual
# configuration.
_VPTQ_RESIDUAL_TILE_BYTES = 16 * 1024 * 1024


def _codebook_absmax(weight: torch.Tensor) -> torch.Tensor:
    # Avoid a codebook-sized absolute-value copy on large tables. Keep the
    # simpler reduction for small tables and devices without native aminmax.
    if weight.device.type in ("cpu", "cuda") and weight.nbytes >= 1024 * 1024:
        low, high = torch.aminmax(weight)
        return torch.maximum(low.abs(), high).float()
    return weight.abs().max().float()


def _vptq_prefill_chunk_rows(module: "VPTQLinear", x: torch.Tensor, rows: int):
    """Return the prefill row chunk for the FP32 reduction product plane."""

    if x.device.type != "cuda" or IS_ROCM:
        return None
    if x.dtype not in (torch.float16, torch.bfloat16):
        return None
    out_features = module.out_features
    if rows * out_features * 4 <= _VPTQ_PREFILL_PRODUCT_BYTES:
        return None
    chunk_rows = (
        _VPTQ_PREFILL_CHUNK_ROWS_WIDE_OUT
        if out_features > _VPTQ_PREFILL_WIDE_OUT_THRESHOLD
        else _VPTQ_PREFILL_CHUNK_ROWS
    )
    return chunk_rows if rows > chunk_rows else None


def _vptq_row_chunks(x: torch.Tensor, chunk_rows: int):
    """Slice leading axes before flattening so a copy spans at most one chunk."""
    if x.is_contiguous() or x.ndim <= 2:
        flat = x.reshape(-1, x.shape[-1])
        for start in range(0, flat.shape[0], chunk_rows):
            yield flat[start : start + chunk_rows]
        return

    inner_rows = math.prod(x.shape[1:-1])
    if inner_rows > chunk_rows:
        for index in range(x.shape[0]):
            yield from _vptq_row_chunks(x[index], chunk_rows)
        return

    step = chunk_rows // inner_rows
    for start in range(0, x.shape[0], step):
        yield x[start : start + step]


def _vptq_chunked_fp32_reduce(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    rows: int,
    chunk_rows: int,
):
    """Reduce bounded row chunks into one output without a full product plane."""

    out = torch.empty(
        (rows, weight.shape[0]), dtype=x.dtype, device=x.device
    )
    start = 0
    for chunk in _vptq_row_chunks(x, chunk_rows):
        flat = chunk.reshape(-1, x.shape[-1])
        stop = start + flat.shape[0]
        out[start:stop] = linear_fp32_reduce(flat, weight, bias)
        del flat
        start = stop
    return out.reshape(x.shape[:-1] + (weight.shape[0],))


def _as_pair(value: Any, name: str) -> List[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"VPTQLinear: `{name}` must be a 2-item list/tuple, got `{value}`.")
    return [int(item) for item in value]


class VPTQLinear(WeightOnlyQuantLinear):
    """Portable VPTQ linear layer. See docs/vptq.md for the forward contract."""

    # Packed codebook indices plus the codebooks that decode them. The
    # residual/outlier codebooks, their indices, the norm scales and the
    # permutation exist only when the layer was configured with them, so the
    # validator skips a suffix whose live tensor is absent.
    CHECKPOINT_REQUIRED_BUFFERS = (
        "indices",
        "centroids.weight",
        "res_centroids.weight",
        "outlier_centroids.weight",
        "outlier_indices",
        "weight_scale",
        "weight_bias",
        "perm",
    )

    # Measured on GB10 (sm_121), torch 2.11.0+cu130: eager, dynamo, aot_eager,
    # inductor and reduce-overhead pass, and an explicit torch.cuda.graph
    # capture succeeds with output matching eager.
    # CPU, torch 2.16.0.dev20261021+cpu: eager=True, graph_breaks=0, and
    # dynamo/aot_eager/inductor all pass. CUDA-graph capture is CUDA-only, so
    # the portable CPU forward's ceiling is INDUCTOR.
    # Static-cache `generate()` adds one model graph with zero breaks and
    # decodes 3.5-5.0x faster than eager: Qwen2.5-0.5B-Instruct VPTQ, fp16,
    # RTX 4090 (sm_89), torch 2.15.0+cu132, 4 left-padded prompts x 32 greedy
    # tokens: 0.70 s -> 0.14 s (#5102). The layer-local `dequantize` compile
    # exists on both paths, so the model graph is the delta. AUTO selects this
    # kernel on ROCm (the CUDA kernel cannot run there), so the previous
    # unmeasured opt-out cost every ROCm VPTQ checkpoint by default.




    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.COMPILE,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.CUDAGRAPH,
        compile_level_by_device={"cpu": COMPILE_LEVEL.INDUCTOR},
        backends=(BACKEND.VPTQ_TORCH,),
        methods=(METHOD.VPTQ,),
        formats={FORMAT.VPTQ: 100},
        bits=(1, 2, 3, 4, 5, 6, 7, 8),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU, DEVICE.MPS),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )

    QUANT_TYPE = "vptq"

    # The activation-independent decode bound derived from the packed payload.
    _codebook_range_key = None
    _codebook_bound = math.inf
    _codebook_bound_precomputed = None

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter: Adapter = None,
        register_buffers: bool = True,
        vector_lens=(8, 8),
        num_centroids=(4096, 4096),
        num_res_centroids=(-1, -1),
        npercent: float = 0.0,
        group_size: int = -1,
        group_num: int = -1,
        kmeans_mode: str = "",
        kmeans_iters: int = 100,
        kmeans_tol: float = 1e-5,
        kmeans_seed: int = 0,
        enable_norm: bool = False,
        norm_dim: int = 0,
        enable_perm: bool = False,
        block_size: int = 128,
        percdamp: float = 0.01,
        dtype: Optional[torch.dtype] = None,
        **kwargs,
    ):
        super().__init__(
            bits=int(bits),
            in_features=int(in_features),
            out_features=int(out_features),
            bias=bias,
            backend=kwargs.pop("backend", BACKEND.VPTQ_TORCH),
            adapter=adapter,
            register_buffers=False,
            pack_dtype=pack_dtype,
            **kwargs,
        )

        if not bias and "bias" not in self._buffers and "bias" not in self._parameters:
            self.bias = None

        self.vector_lens = _as_pair(vector_lens, "vector_lens")
        self.num_centroids_pair = _as_pair(num_centroids, "num_centroids")
        self.num_res_centroids_pair = _as_pair(num_res_centroids, "num_res_centroids")
        self.npercent = float(npercent)
        self.kmeans_mode = kmeans_mode
        self.kmeans_iters = int(kmeans_iters)
        self.kmeans_tol = float(kmeans_tol)
        self.kmeans_seed = int(kmeans_seed)
        self.enable_norm = bool(enable_norm)
        self.norm_dim = int(norm_dim)
        self.enable_perm = bool(enable_perm)
        self.block_size = int(block_size)
        self.percdamp = float(percdamp)
        self.codebook_dtype = dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16

        self.vector_len = self.vector_lens[1]
        self.outlier_vector_len = self.vector_lens[0] if self.vector_lens[0] > 0 else 0
        self.num_centroids = self.num_centroids_pair[1]
        self.num_res_centroids = self.num_res_centroids_pair[1]
        if self.num_res_centroids == 1:
            raise ValueError(
                "VPTQLinear: `num_res_centroids[1]` must be -1 (disabled) or a power-of-two "
                "integer of at least 2; a one-entry residual codebook has no index bits and "
                "cannot be packed."
            )
        self.enable_residual = self.num_res_centroids > 1
        self.enable_outlier = vptq_outlier_enabled(
            npercent=self.npercent,
            outlier_vector_len=self.outlier_vector_len,
            outlier_num_centroids=self.num_centroids_pair[0],
        )
        if self.npercent > 0 and not self.enable_outlier:
            raise ValueError(
                "VPTQLinear: `npercent` > 0 requires positive `vector_lens[0]` and `num_centroids[0]` > 1."
            )
        # Preserve the compiled group-major gather for plain NVIDIA codebooks.
        # Its single GEMM avoids the measured launch overhead of tiled decode.
        self._cuda_group_major_eligible = not IS_ROCM and not (
            self.enable_residual or self.enable_norm or self.enable_outlier or self.enable_perm
        )
        self.outlier_size, self.group_size, self.group_num = vptq_group_setting(
            self.in_features,
            npercent=self.npercent,
            group_size=group_size,
            group_num=group_num,
            enable_outlier=self.enable_outlier,
        )
        if self.outlier_size + self.group_num * self.group_size < self.in_features:
            raise ValueError(
                f"VPTQLinear: the resolved group layout covers "
                f"{self.outlier_size + self.group_num * self.group_size} of {self.in_features} input channels."
            )

        self.index_bits = vptq_index_bits(self.num_centroids)
        self.res_index_bits = vptq_index_bits(self.num_res_centroids) if self.enable_residual else 0
        self.num_indices = math.ceil(self.out_features / self.vector_len)
        self.row_padding = self.num_indices * self.vector_len - self.out_features
        self.packed_words = vptq_packed_words(self.group_size, self.index_bits + self.res_index_bits)

        if self.enable_outlier:
            self.outlier_num_centroids = self.num_centroids_pair[0]
            self.outlier_num_indices = math.ceil(self.out_features / self.outlier_vector_len)
            self.outlier_row_padding = (
                self.outlier_num_indices * self.outlier_vector_len - self.out_features
            )
        else:
            self.outlier_num_centroids = 0
            self.outlier_num_indices = 0
            self.outlier_row_padding = 0

        self.centroids = nn.Embedding(self.group_num, self.num_centroids * self.vector_len)
        self.centroids.weight.requires_grad_(False)
        if self.enable_residual:
            self.res_centroids = nn.Embedding(self.group_num, self.num_res_centroids * self.vector_len)
            self.res_centroids.weight.requires_grad_(False)
        else:
            self.res_centroids = None
        if self.enable_outlier:
            self.outlier_centroids = nn.Embedding(
                1, self.outlier_num_centroids * self.outlier_vector_len
            )
            self.outlier_centroids.weight.requires_grad_(False)
        else:
            self.outlier_centroids = None

        if register_buffers:
            self._allocate_buffers(bias=bias)
        elif not bias:
            # Keep `bias` defined so `forward`/`dequantize` can query it before
            # `pack()` allocates the real buffers.
            self.bias = None

    # ------------------------------------------------------------------
    # buffer management
    # ------------------------------------------------------------------
    def _allocate_buffers(self, *, bias: bool) -> None:
        """Create the codebook parameters and packed-index buffers.

        The quantization looper runs under `torch.inference_mode()`, and tensors
        born inside that mode keep inference-only bookkeeping even after a
        later `.data` assignment or device move, which breaks `.view()` and
        in-place updates during inference. Rebuild the storage explicitly
        outside inference mode.
        """

        dtype = self.codebook_dtype
        device = self.centroids.weight.device

        with torch.inference_mode(False):
            self.centroids = nn.Embedding(
                self.group_num, self.num_centroids * self.vector_len, dtype=dtype, device=device
            )
            self.centroids.weight.requires_grad_(False)
            if self.enable_residual:
                self.res_centroids = nn.Embedding(
                    self.group_num, self.num_res_centroids * self.vector_len, dtype=dtype, device=device
                )
                self.res_centroids.weight.requires_grad_(False)
            if self.enable_outlier:
                self.outlier_centroids = nn.Embedding(
                    1, self.outlier_num_centroids * self.outlier_vector_len, dtype=dtype, device=device
                )
                self.outlier_centroids.weight.requires_grad_(False)

            self.register_buffer(
                "indices",
                torch.zeros(
                    (self.group_num, self.num_indices, self.packed_words),
                    dtype=torch.int32,
                    device=device,
                ),
            )
            if self.enable_outlier:
                self.register_buffer(
                    "outlier_indices",
                    torch.zeros(
                        (1, self.outlier_num_indices, self.outlier_size),
                        # int32: an outlier codebook may hold more than 32768
                        # entries, and Torch gather cannot read a wrapped
                        # int16 the way the reference CUDA kernel reads uint16.
                        dtype=torch.int32,
                        device=device,
                    ),
                )
            if self.enable_norm:
                size = self.in_features if self.norm_dim == 0 else self.out_features
                self.register_buffer("weight_scale", torch.zeros(size, dtype=dtype, device=device))
                self.register_buffer("weight_bias", torch.zeros(size, dtype=dtype, device=device))
            if self.enable_perm:
                self.register_buffer(
                    "perm",
                    torch.arange(self.in_features, dtype=torch.int32, device=device),
                    persistent=True,
                )
                self.register_buffer(
                    "inverse_perm",
                    torch.arange(self.in_features, dtype=torch.int32, device=device),
                    persistent=False,
                )
            if bias:
                # `bias` may already exist as a plain attribute from `__init__`.
                # Preserve the FP32 source range: the forward path decides
                # which precision the epilogue needs, and narrowing here would
                # be irreversible for an FP32 checkpoint bias.
                self.__dict__.pop("bias", None)
                self.register_buffer(
                    "bias",
                    torch.zeros(self.out_features, dtype=torch.float32, device=device),
                )
            else:
                self.bias = None

    def post_init(self):
        self._validate_loaded_state()
        super().post_init()
        self._refresh_codebook_bound()
        self.optimize()

    def optimize(self, backend: str = None, mode: str = None, fullgraph: bool = False):
        # Direct optimization can precede post_init. Tracing cannot inspect live codebook values.
        if self._codebook_bound_precomputed is None and hasattr(self, "indices"):
            self._refresh_codebook_bound()
        if self.optimized:
            return

        # Compile only the decode graph. The dense result is intentionally not
        # memoized: every forward still reconstructs weights from packed
        # indices and the live codebooks.
        buffers = self.list_buffers()
        device_type = buffers[0].device.type if buffers else "cpu"
        if device_type == "npu":
            # torch.compile/inductor is not reliable on torch-npu in supported
            # deployments; keep the portable eager path there.
            self.optimized = True
            log.info.once("Optimize: `VPTQLinear` torch.compile skipped on NPU.")
            return

        if has_gil_disabled():
            # `dequantize` is one code object shared by every VPTQ layer, so a
            # per-module `torch.compile` wrapper makes dynamo trace and guard
            # that code object once per layer. Under free-threading a compiled
            # call on one layer can then read the cache entry another thread is
            # still tracing and return silently wrong tensors (#5228); the
            # model-level forward compile still serves the graph. Re-enable
            # once dynamo's per-code-object cache is thread-safe.
            self.optimized = True
            log.info.once(
                "Optimize: `VPTQLinear` per-layer torch.compile skipped on "
                "free-threaded Python (GIL disabled)."
            )
            return

        if backend is None:
            backend = "inductor" if device_type != "mps" else "aot_eager"
        # A tiled layer calls ``dequantize`` once per bounded tile with
        # different Python integer bounds. Let Dynamo reuse a graph across
        # equal-shaped interior tiles. The initial slice or padded tail can
        # still require a specialization.
        if self._cuda_group_major_eligible and device_type == "cuda":
            self._dequantize_cuda_group_major = torch_compile(
                self._dequantize_cuda_group_major,
                backend=backend,
                mode=mode,
                fullgraph=fullgraph,
            )
        else:
            self.dequantize = torch_compile(
                self.dequantize,
                backend=backend,
                mode=mode,
                fullgraph=fullgraph,
                dynamic=True if self._forward_tile_bounds() is not None else None,
            )
        super().optimize()

    def _promote_stored_bias(
        self, x: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Narrow a wide stored bias only when the cast is exact.

        The buffer is FP32 so an out-of-range checkpoint value survives, but a
        wide buffer would otherwise take the FP32 epilogue on every forward.
        An exact cast preserves every value, so the cheap narrow epilogue is
        used instead; an inexact one is returned unchanged.
        """

        if bias is None or not linear_needs_wide_bias(x, bias):
            return bias
        # The optional exact-cast check uses FP64. Devices without
        # guaranteed FP64 support can pass the stored bias to the wide epilogue.
        if bias.device.type in ("cpu", "cuda") and bias_narrows_losslessly(bias, x.dtype):
            return bias.to(dtype=x.dtype)
        return bias

    def _validate_loaded_state(self) -> None:
        if self.indices.shape != (self.group_num, self.num_indices, self.packed_words):
            raise ValueError(
                f"VPTQLinear `{self.name}`: unexpected `indices` shape {tuple(self.indices.shape)}; "
                f"expected {(self.group_num, self.num_indices, self.packed_words)}."
            )
        centroids = getattr(self, "centroids", None)
        if centroids is not None:
            expected_centroids = self.group_num * self.num_centroids * self.vector_len
            if centroids.weight.numel() < expected_centroids:
                raise ValueError(
                    f"VPTQLinear `{self.name}`: `centroids` has {centroids.weight.numel()} elements; "
                    f"expected at least {expected_centroids}."
                )
        if getattr(self, "enable_residual", False):
            res_centroids = getattr(self, "res_centroids", None)
            if res_centroids is not None:
                expected_res = self.group_num * self.num_res_centroids * self.vector_len
                if res_centroids.weight.numel() < expected_res:
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: `res_centroids` has {res_centroids.weight.numel()} elements; "
                        f"expected at least {expected_res}."
                    )
        # Outlier codes are codebook rows read by the CUDA kernel. The
        # quantizer bounds them; a checkpoint does not have to.
        if getattr(self, "enable_outlier", False):
            outlier_num_indices = getattr(self, "outlier_num_indices", None)
            outlier_size = getattr(self, "outlier_size", None)
            if outlier_num_indices is not None and outlier_size is not None:
                expected_outlier_indices = outlier_num_indices * outlier_size
                if self.outlier_indices.numel() < expected_outlier_indices:
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: `outlier_indices` has {self.outlier_indices.numel()} elements; "
                        f"expected at least {expected_outlier_indices}."
                    )
            outlier_centroids = getattr(self, "outlier_centroids", None)
            if outlier_centroids is not None:
                expected_outlier_centroids = self.outlier_num_centroids * self.outlier_vector_len
                if outlier_centroids.weight.numel() < expected_outlier_centroids:
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: `outlier_centroids` has {outlier_centroids.weight.numel()} elements; "
                        f"expected at least {expected_outlier_centroids}."
                    )
            if self.outlier_indices.numel() > 0:
                low = int(self.outlier_indices.min())
                high = int(self.outlier_indices.max())
                if low < 0 or high >= self.outlier_num_centroids:
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: outlier index is outside "
                        f"[0, {self.outlier_num_centroids}): got min={low} max={high}."
                    )
        if getattr(self, "enable_norm", False):
            expected_norm = self.in_features if self.norm_dim == 0 else self.out_features
            if self.weight_scale.numel() < expected_norm:
                raise ValueError(
                    f"VPTQLinear `{self.name}`: `weight_scale` has {self.weight_scale.numel()} elements; "
                    f"expected at least {expected_norm}."
                )
            if self.weight_bias.numel() < expected_norm:
                raise ValueError(
                    f"VPTQLinear `{self.name}`: `weight_bias` has {self.weight_bias.numel()} elements; "
                    f"expected at least {expected_norm}."
                )
        # Non-power-of-two codebooks admit packed bit-patterns >= num_centroids.
        index_bits = getattr(self, "index_bits", None)
        group_size = getattr(self, "group_size", None)
        num_centroids = getattr(self, "num_centroids", None)
        if (
            index_bits is not None
            and group_size is not None
            and num_centroids is not None
            and self.indices.numel() > 0
        ):
            enable_residual = getattr(self, "enable_residual", False)
            res_bits = self.res_index_bits if enable_residual else 0
            num_res_centroids = getattr(self, "num_res_centroids", 0) if enable_residual else 0
            check_main = num_centroids < (1 << index_bits)
            check_res = enable_residual and res_bits > 0 and num_res_centroids < (1 << res_bits)
            if check_main or check_res:
                main_idx, res_idx = unpack_vptq_indices(
                    self.indices,
                    index_bits,
                    group_size,
                    res_bits=res_bits,
                )
                in_features = getattr(self, "in_features", self.group_num * group_size)
                outlier_size = getattr(self, "outlier_size", 0) if getattr(self, "enable_outlier", False) else 0
                main_channels = max(0, in_features - outlier_size)
                if main_channels > 0:
                    flat_main = main_idx.permute(1, 0, 2).reshape(self.num_indices, -1)[:, :main_channels]
                    if check_main and int(flat_main.max()) >= num_centroids:
                        raise ValueError(
                            f"VPTQLinear `{self.name}`: packed main index {int(flat_main.max())} "
                            f"is outside [0, {num_centroids})."
                        )
                    if check_res and res_idx is not None:
                        flat_res = res_idx.permute(1, 0, 2).reshape(self.num_indices, -1)[:, :main_channels]
                        if int(flat_res.max()) >= num_res_centroids:
                            raise ValueError(
                                f"VPTQLinear `{self.name}`: packed residual index {int(flat_res.max())} "
                                f"is outside [0, {num_res_centroids})."
                            )
        if self.enable_perm:
            in_features = getattr(self, "in_features", None)
            if in_features is not None:
                if self.perm.numel() != in_features:
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: `perm` has {self.perm.numel()} elements; "
                        f"expected {in_features}."
                    )
                if self.perm.shape != (in_features,):
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: `perm` has shape {tuple(self.perm.shape)}; "
                        f"expected ({in_features},)."
                    )
                if self.perm.is_floating_point() or self.perm.is_complex():
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: `perm` must use an integer dtype, "
                        f"got {self.perm.dtype}."
                    )
                perm = self.perm.to(torch.int64)
                expected_perm = torch.arange(
                    in_features, dtype=torch.int64, device=perm.device
                )
                if not torch.equal(torch.sort(perm, stable=True).values, expected_perm):
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: `perm` must be a permutation of "
                        f"0..{in_features - 1} without duplicates or out-of-range entries."
                    )
                if self.inverse_perm.numel() != in_features:
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: `inverse_perm` has {self.inverse_perm.numel()} elements; "
                        f"expected {in_features}."
                    )
                if self.inverse_perm.shape != (in_features,):
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: `inverse_perm` has shape "
                        f"{tuple(self.inverse_perm.shape)}; expected ({in_features},)."
                    )
            self.inverse_perm.copy_(torch.argsort(self.perm.to(torch.int64), stable=True).to(torch.int32))

    # ------------------------------------------------------------------
    # packing API
    # ------------------------------------------------------------------
    def pack(self, linear: nn.Module = None, *, vptq_result=None, **kwargs):
        """Fill the VPTQ buffers from a :class:`VPTQQuantResult`.

        `linear` is accepted for API compatibility with other kernels; VPTQ
        quantization is Hessian-driven and is performed by `VPTQProcessor`, so
        the source module only contributes its bias.
        """

        del kwargs
        if vptq_result is None:
            raise ValueError(
                "VPTQLinear.pack requires a `vptq_result` produced by the VPTQ quantizer."
            )
        bias = None if linear is None else getattr(linear, "bias", None)
        if not hasattr(self, "indices"):
            self._allocate_buffers(bias=bias is not None)
        self.load_quant_result(vptq_result, bias=bias)

    @torch.no_grad()
    def load_quant_result(self, result, bias: Optional[torch.Tensor] = None) -> None:
        """Copy a `VPTQQuantResult` into this module's buffers."""

        if not hasattr(result, "centroids") or not hasattr(result, "indices"):
            raise ValueError(
                f"VPTQLinear `{self.name}`: `vptq_result` must provide codebooks and indices."
            )
        quantized_weight = getattr(result, "quantized_weight", None)
        if quantized_weight is not None and not vptq_weight_is_finite(
            quantized_weight
        ):
            raise ValueError(
                f"VPTQLinear `{self.name}`: `quantized_weight` contains non-finite values."
            )
        stats = getattr(result, "stats", None)
        if isinstance(stats, dict) and stats.get("loss") is not None:
            try:
                loss_value = float(stats["loss"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"VPTQLinear `{self.name}`: `loss` must be a finite scalar."
                ) from exc
            if not math.isfinite(loss_value):
                raise ValueError(f"VPTQLinear `{self.name}`: `loss` must be finite.")

        device = self.centroids.weight.device
        codebooks = []
        for cidx in range(1, self.group_num + 1):
            codebook = result.centroids.get(cidx)
            if codebook is None:
                raise ValueError(f"VPTQLinear `{self.name}`: missing codebook for group {cidx}.")
            converted = codebook.to(device=device, dtype=self.codebook_dtype)
            if not bool(torch.isfinite(converted).all()):
                raise ValueError(
                    f"VPTQLinear `{self.name}`: codebook for group {cidx} cannot be "
                    f"represented as finite {self.codebook_dtype} values."
                )
            codebooks.append(converted)

        res_codebooks = None
        if self.enable_residual:
            res_codebooks = []
            for cidx in range(1, self.group_num + 1):
                codebook = result.res_centroids.get(cidx)
                if codebook is None:
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: missing residual codebook for group {cidx}."
                    )
                converted = codebook.to(device=device, dtype=self.codebook_dtype)
                if not bool(torch.isfinite(converted).all()):
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: residual codebook for group {cidx} "
                        f"cannot be represented as finite {self.codebook_dtype} values."
                    )
                res_codebooks.append(converted)

        outlier_codebook_buffer = None
        outlier_indices_buffer = None
        if self.enable_outlier:
            codebook = result.centroids.get(0)
            if codebook is None:
                raise ValueError(f"VPTQLinear `{self.name}`: missing outlier codebook.")
            outlier_codebook_buffer = codebook.to(
                device=device, dtype=self.codebook_dtype
            ).reshape(1, -1)
            if not bool(torch.isfinite(outlier_codebook_buffer).all()):
                raise ValueError(
                    f"VPTQLinear `{self.name}`: outlier codebook cannot be represented "
                    f"as finite {self.codebook_dtype} values."
                )
            outlier_indices = result.indices.get(0)
            if outlier_indices is None:
                raise ValueError(f"VPTQLinear `{self.name}`: missing outlier indices.")
            if int(outlier_indices.max().item()) >= self.outlier_num_centroids:
                raise ValueError(
                    f"VPTQLinear `{self.name}`: outlier index exceeds the "
                    f"{self.outlier_num_centroids}-entry outlier codebook."
                )
            outlier_indices_buffer = outlier_indices.to(
                device=device, dtype=torch.int32
            ).reshape(
                1, self.outlier_num_indices, self.outlier_size
            )

        from ...utils.vptq import pack_vptq_indices

        index_rows = []
        for cidx in range(1, self.group_num + 1):
            group_indices = result.indices.get(cidx)
            if group_indices is None:
                raise ValueError(f"VPTQLinear `{self.name}`: missing indices for group {cidx}.")
            if group_indices.shape[1] < self.group_size:
                pad = torch.zeros(
                    (group_indices.shape[0], self.group_size - group_indices.shape[1]),
                    dtype=group_indices.dtype,
                    device=group_indices.device,
                )
                group_indices = torch.cat([group_indices, pad], dim=1)
            res_group_indices = None
            if self.enable_residual:
                res_group_indices = result.res_indices.get(cidx)
                if res_group_indices is None:
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: missing residual indices for group {cidx}."
                    )
                if res_group_indices.shape[1] < self.group_size:
                    pad = torch.zeros(
                        (res_group_indices.shape[0], self.group_size - res_group_indices.shape[1]),
                        dtype=res_group_indices.dtype,
                        device=res_group_indices.device,
                    )
                    res_group_indices = torch.cat([res_group_indices, pad], dim=1)
            index_rows.append(
                pack_vptq_indices(
                    group_indices,
                    self.index_bits,
                    res_indices=res_group_indices,
                    res_bits=self.res_index_bits,
                )
            )

        weight_scale_buffer = None
        weight_bias_buffer = None
        if self.enable_norm:
            if result.weight_scale is None:
                raise ValueError(
                    f"VPTQLinear `{self.name}`: missing `weight_scale` for a normalized layer."
                )
            if result.weight_bias is None:
                raise ValueError(
                    f"VPTQLinear `{self.name}`: missing `weight_bias` for a normalized layer."
                )
            weight_scale_buffer = result.weight_scale.to(
                device=device, dtype=self.codebook_dtype
            )
            if not bool(torch.isfinite(weight_scale_buffer).all()) or not bool(
                (weight_scale_buffer > 0).all()
            ):
                raise ValueError(
                    f"VPTQLinear `{self.name}`: `weight_scale` must remain finite and positive "
                    f"when stored as {self.codebook_dtype}."
                )
            weight_bias_buffer = result.weight_bias.to(
                device=device, dtype=self.codebook_dtype
            )
            if not bool(torch.isfinite(weight_bias_buffer).all()):
                raise ValueError(
                    f"VPTQLinear `{self.name}`: `weight_bias` cannot be represented as "
                    f"finite {self.codebook_dtype} values."
                )
        perm_buffer = None
        inverse_perm_buffer = None
        if self.enable_perm:
            perm = result.perm
            if perm is None:
                raise ValueError(f"VPTQLinear `{self.name}`: missing permutation.")
            perm_buffer = perm.to(device=device, dtype=torch.int32)
            inverse_perm_buffer = torch.argsort(
                perm_buffer.to(torch.int64), stable=True
            ).to(torch.int32)

        bias_buffer = None
        if bias is not None:
            if getattr(self, "bias", None) is None:
                raise ValueError(
                    f"VPTQLinear `{self.name}`: received a bias but the module was built without one."
                )
            # The buffer is FP32, so every supported checkpoint width survives
            # the copy. Reject only values that FP32 cannot represent exactly
            # instead of silently rounding them.
            source = bias.detach().to(device=device)
            stored = source.to(dtype=self.bias.dtype)
            if not torch.equal(stored.to(torch.float64), source.to(torch.float64)):
                raise ValueError(
                    f"VPTQLinear `{self.name}`: bias values cannot be stored exactly "
                    f"as {self.bias.dtype}."
                )
            bias_buffer = stored

        # Copy each group directly into its retained row. Stacking the group
        # tensors first would allocate a second full codebook/index buffer on
        # the source device and a third one on the target device.
        for group, converted in enumerate(codebooks):
            self.centroids.weight[group].copy_(converted.reshape(-1))
        if res_codebooks is not None:
            for group, converted in enumerate(res_codebooks):
                self.res_centroids.weight[group].copy_(converted.reshape(-1))
        if outlier_codebook_buffer is not None:
            self.outlier_centroids.weight.data.copy_(outlier_codebook_buffer)
            self.outlier_indices.data.copy_(outlier_indices_buffer)
        for group, packed in enumerate(index_rows):
            # pack_vptq_indices already returns int32. Transfer directly into
            # the registered row without staging another copy on the device.
            self.indices[group].copy_(packed)
        if weight_scale_buffer is not None:
            self.weight_scale.data.copy_(weight_scale_buffer)
            self.weight_bias.data.copy_(weight_bias_buffer)
        if perm_buffer is not None:
            self.perm.data.copy_(perm_buffer)
            self.inverse_perm.copy_(inverse_perm_buffer)
        if bias_buffer is not None:
            self.bias.data.copy_(bias_buffer)

        # ``.data.copy_`` does not bump the version counter of an inference
        # tensor, so any derived key over these buffers must be dropped here
        # rather than rely on the cache key alone.
        self._clear_runtime_weight_cache()

    # ------------------------------------------------------------------
    # codebook decode range
    # ------------------------------------------------------------------
    def _compute_codebook_bound(self) -> float:
        """Bound the magnitude after FP32 reconstruction and normalization."""

        weight = self.centroids.weight
        if weight.numel() == 0 or weight.device.type == "meta":
            return 0.0
        with torch.no_grad():
            bound = _codebook_absmax(weight.detach())
            if self.enable_residual:
                bound = bound + _codebook_absmax(self.res_centroids.weight.detach())
            if self.enable_outlier:
                outlier = _codebook_absmax(self.outlier_centroids.weight.detach())
                bound = torch.maximum(bound, outlier)
            if not self.enable_norm:
                return float(bound.item())
            scale = self.weight_scale.detach().abs().max().float()
            offset = self.weight_bias.detach().abs().max().float()
            decoded, scale, offset = torch.stack((bound, scale, offset)).cpu().tolist()

        # Mirror each FP32 rounding before the output casts. Normalization
        # can shrink the weight, but cannot recover an overflowing decode.
        if not all(map(math.isfinite, (decoded, scale, offset))):
            return math.inf
        product = decoded * scale
        separate = c_float(c_float(product).value + offset).value
        # Compilers can fuse the affine operations. The FP32 scalar product
        # is exact in FP64; advance the sum to cover a rounded-down FP64 add.
        fused = c_float(math.nextafter(product + offset, math.inf)).value
        return max(separate, fused)

    def _refresh_codebook_bound(self) -> None:
        # Compilation and CUDA graph capture use a host scalar prepared after
        # load and device moves. Neither path performs a device-to-host read.
        self._codebook_range_key = None
        self._codebook_bound_precomputed = self._compute_codebook_bound()

    def clear_weight_cache(self) -> None:
        """Drop the derived decode-range bound after a load, move or mutation."""

        self._codebook_range_key = None
        self._codebook_bound = math.inf
        # A module built with register_buffers=False has no packed payload yet.
        if hasattr(self, "indices"):
            self._refresh_codebook_bound()

    def _codebook_magnitude_bound(self) -> float:
        weight = self.centroids.weight
        if weight.device.type == "meta":
            return 0.0
        if dynamo_is_compiling() or (
            weight.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        ):
            precomputed = self._codebook_bound_precomputed
            return math.inf if precomputed is None else precomputed
        key = (
            tensor_cache_key(weight),
            tensor_cache_key(self.res_centroids.weight) if self.enable_residual else None,
            tensor_cache_key(self.outlier_centroids.weight) if self.enable_outlier else None,
            tensor_cache_key(self.weight_scale) if self.enable_norm else None,
            tensor_cache_key(self.weight_bias) if self.enable_norm else None,
        )
        if key == self._codebook_range_key:
            return self._codebook_bound
        bound = self._compute_codebook_bound()
        self._codebook_bound = bound
        self._codebook_range_key = key
        if self._codebook_bound_precomputed is not None:
            self._codebook_bound_precomputed = bound
        return bound

    def _codebook_range_fits_dtype(
        self, dtype: torch.dtype, rounding_dtype: torch.dtype | None = None
    ) -> bool:
        if rounding_dtype is None:
            rounding_dtype = codebook_rounding_dtype(dtype, self.centroids.weight.dtype)
        bound = self._codebook_magnitude_bound()
        if dtype == torch.float16:
            limit = _BF16_TO_FP16_OVERFLOW if rounding_dtype == torch.bfloat16 else _FP16_OVERFLOW
        elif rounding_dtype == torch.float16:
            limit = _FP16_OVERFLOW
        elif dtype == torch.bfloat16 or rounding_dtype == torch.bfloat16:
            limit = _BF16_OVERFLOW
        else:
            limit = math.inf
        return bound < limit

    def _forward_tile_rows(
        self, *, wide: bool = False, per_element: Optional[int] = None
    ) -> int:
        """Return the output-row count decoded by one forward tile."""

        # Budget for the gathered values, the contiguous tile and unpacked
        # indices. Use the padded input width, which is decoded before trim.
        stored_bytes = self.centroids.weight.element_size()
        if per_element is None:
            if wide:
                # Arithmetic, outlier concatenation, and permutation can each
                # hold two FP64 tiles at once.
                two_wide_tiles = (
                    self.enable_residual
                    or self.enable_norm
                    or self.enable_outlier
                    or self.enable_perm
                )
                per_element = 18 if two_wide_tiles else 10 + stored_bytes
            else:
                per_element = (
                    10
                    if (self.enable_residual or self.enable_norm)
                    else 2 * stored_bytes + 2
                )
        columns = self.outlier_size + self.group_num * self.group_size
        budget = _VPTQ_FORWARD_TILE_BYTES // (per_element * columns)
        rows = min(_VPTQ_FORWARD_TILE_MAX_ROWS, budget)
        return max(self.vector_len, (rows // self.vector_len) * self.vector_len)

    def _forward_tile_bounds(
        self, *, wide: bool = False, per_element: Optional[int] = None
    ) -> Optional[List[tuple[int, int, int, int]]]:
        """Return per-tile index-row and output-row bounds, or None if one tile."""

        tile_indices = (
            self._forward_tile_rows(wide=wide, per_element=per_element)
            // self.vector_len
        )
        if self.num_indices <= tile_indices:
            return None
        bounds = []
        for start in range(0, self.num_indices, tile_indices):
            end = min(self.num_indices, start + tile_indices)
            bounds.append(
                (
                    start,
                    end,
                    start * self.vector_len,
                    min(end * self.vector_len, self.out_features),
                )
            )
        return bounds

    # ------------------------------------------------------------------
    # runtime
    # ------------------------------------------------------------------
    @torch.no_grad()
    def dequantize(
        self,
        dtype: Optional[torch.dtype] = None,
        *,
        device: torch.device | None = None,
        index_start: int = 0,
        index_end: Optional[int] = None,
    ) -> torch.Tensor:
        """Reconstruct the dense weight matrix from codebooks and indices.

        The codebook reduction runs in FP32 unless FP64 is requested.
        An explicit ``device`` moves the packed operands before decoding.
        When ``dtype`` is omitted the historical codebook storage dtype is
        returned. Rounding to a narrower dtype is only safe when that dtype can
        represent the result, so callers that need a wider range (for example
        BF16 inference from an FP16 checkpoint) must pass it here instead of
        narrowing and widening again (#5609).

        ``index_start``/``index_end`` optionally restrict the decode to an
        output-index range ``[index_start, index_end)`` over ``num_indices``.
        The result then contains only the corresponding output rows (the last
        row padding is trimmed), which lets :meth:`forward` reconstruct bounded
        tiles instead of the whole layer (#10601).
        """

        if device is None:
            device = self.centroids.weight.device
        if index_end is None:
            index_end = self.num_indices
        if not (0 <= index_start <= index_end <= self.num_indices):
            raise ValueError(
                f"VPTQLinear `{self.name}`: invalid index range "
                f"[{index_start}, {index_end}) for {self.num_indices} indices."
            )
        chunk = index_end - index_start
        row_start = index_start * self.vector_len
        row_end = min(index_end * self.vector_len, self.out_features)
        out_dtype = self.centroids.weight.dtype if dtype is None else dtype
        if chunk == 0:
            return torch.empty((0, self.in_features), dtype=out_dtype, device=device)
        valid_rows = row_end - row_start
        arithmetic_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        # Residual addition and normalization need the wide arithmetic dtype.
        # Without them the decoded values are just gathered codebook entries,
        # so casting each codebook once (a tiny table) avoids materializing a
        # full FP32 copy of the layer.
        needs_arithmetic = self.enable_residual or self.enable_norm
        gather_dtype = arithmetic_dtype if needs_arithmetic else self.centroids.weight.dtype
        centroids = self.centroids.weight.to(device=device).view(
            self.group_num, self.num_centroids, self.vector_len
        )
        packed = self.indices[:, index_start:index_end, :].to(device=device)
        indices, res_indices = unpack_vptq_indices(
            packed,
            self.index_bits,
            self.group_size,
            res_bits=self.res_index_bits,
        )
        del packed

        # Transpose the codebook to [vector_len, group, centroid] so a tile
        # gather already places the vector lanes in row order. Keep the group
        # axis separate so indexing does not materialize a full offset tensor.
        table = centroids.permute(2, 0, 1)
        if gather_dtype != self.centroids.weight.dtype:
            table = table.to(gather_dtype)
        table = table.contiguous()

        # Index each group separately so the gather needs no flattened
        # per-element offset tensor. Advanced indexing is faster than an
        # expanded gather on CPU.
        group_index = (
            torch.arange(self.group_num, device=device, dtype=torch.int64)[:, None, None]
        )
        selected = table[:, group_index, indices]
        del indices

        if self.enable_residual:
            res_centroids = self.res_centroids.weight.to(device=device).view(
                self.group_num, self.num_res_centroids, self.vector_len
            )
            res_table = res_centroids.permute(2, 0, 1)
            if gather_dtype != self.res_centroids.weight.dtype:
                res_table = res_table.to(gather_dtype)
            res_table = res_table.contiguous()
            # Add residual codebook rows in bounded index-row chunks so the
            # temporary never becomes a second full decoded tile next to
            # `selected`.
            residual_row_bytes = (
                self.vector_len * self.group_num * self.group_size * res_table.element_size()
            )
            residual_rows = max(
                1, _VPTQ_RESIDUAL_TILE_BYTES // max(1, residual_row_bytes)
            )
            index_count = res_indices.shape[1]
            for start in range(0, index_count, residual_rows):
                stop = min(start + residual_rows, index_count)
                selected[:, :, start:stop, :].add_(
                    res_table[:, group_index, res_indices[:, start:stop, :]]
                )
        del res_indices, group_index

        # The gathered tile is ordered [vector_len, group, index_row, channel]
        # and is non-contiguous once the row dimensions move to the front.
        # Copy it once, straight into the final dtype when no arithmetic norm
        # still has to run on the wide values.
        layout = selected.permute(2, 0, 1, 3)
        if self.enable_norm:
            qweight = layout.contiguous()
        else:
            qweight = torch.empty(layout.shape, dtype=out_dtype, device=layout.device)
            qweight.copy_(layout)
        del selected, layout
        qweight = qweight.reshape(
            chunk * self.vector_len, self.group_num * self.group_size
        )

        if self.row_padding > 0 or valid_rows != qweight.shape[0]:
            qweight = qweight[:valid_rows]

        if self.enable_outlier:
            outlier_centroids = self.outlier_centroids.weight.to(device=device).view(
                1, self.outlier_num_centroids, self.outlier_vector_len
            )
            outlier_first = row_start // self.outlier_vector_len
            outlier_last = (row_end - 1) // self.outlier_vector_len + 1
            outlier_indices = self.outlier_indices[
                :, outlier_first:outlier_last, :
            ].to(device=device, dtype=torch.int64)
            flat_outlier_centroids = outlier_centroids.reshape(-1, self.outlier_vector_len)
            selected_outlier = flat_outlier_centroids[outlier_indices.reshape(1, -1)]
            selected_outlier = selected_outlier.view(
                1,
                outlier_last - outlier_first,
                self.outlier_size,
                self.outlier_vector_len,
            ).permute(0, 1, 3, 2)
            qweight_outlier = selected_outlier.reshape(-1, self.outlier_size)
            local_start = row_start - outlier_first * self.outlier_vector_len
            qweight_outlier = qweight_outlier[
                local_start : local_start + valid_rows
            ]
            qweight = torch.cat([qweight_outlier, qweight], dim=1)

        if qweight.shape[1] > self.in_features:
            # The last group is zero-padded up to `group_size`; those padding
            # columns carry no quantized channel and must not reach the weight.
            qweight = qweight[:, : self.in_features]

        if self.enable_perm:
            qweight = qweight[:, self.inverse_perm.to(device=device, dtype=torch.int64)]

        if self.enable_norm:
            scale = self.weight_scale.to(device=device, dtype=arithmetic_dtype)
            offset = self.weight_bias.to(device=device, dtype=arithmetic_dtype)
            if self.norm_dim != 0:
                scale = scale[row_start:row_end].unsqueeze(1)
                offset = offset[row_start:row_end].unsqueeze(1)
            qweight.mul_(scale).add_(offset)

        return qweight.to(out_dtype)

    @torch.no_grad()
    def _dequantize_cuda_group_major(self, dtype: torch.dtype) -> torch.Tensor:
        """Decode the whole weight with the group-major CUDA gather."""

        device = self.centroids.weight.device
        flat_centroids = self.centroids.weight.view(-1, self.vector_len)
        indices, _ = unpack_vptq_indices(self.indices, self.index_bits, self.group_size)
        offsets = torch.arange(self.group_num, device=device, dtype=torch.int64)[:, None]
        offsets = offsets * self.num_centroids
        selected = flat_centroids[indices.reshape(self.group_num, -1) + offsets]
        selected = selected.view(
            self.group_num, self.num_indices, self.group_size, self.vector_len
        ).permute(1, 3, 0, 2)
        # Materialize row, vector lane, group and column in one copy.
        del indices
        weight = selected.to(dtype=dtype, memory_format=torch.contiguous_format).contiguous()
        weight = weight.view(-1, self.group_num * self.group_size)
        if self.row_padding:
            weight = weight[:-self.row_padding]
        return weight[:, :self.in_features]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = getattr(self, "bias", None)
        rows = self.input_rows(x)
        if rows == 0:
            return self.empty_linear_output(x)

        rounding_dtype = codebook_rounding_dtype(x.dtype, self.centroids.weight.dtype)
        wide = not self._codebook_range_fits_dtype(x.dtype, rounding_dtype)
        use_group_major = self._cuda_group_major_eligible and x.is_cuda
        tile_bounds = (
            self._forward_tile_bounds(wide=wide)
            if not use_group_major and rows <= _VPTQ_TILED_MAX_TOKENS
            else None
        )
        if not wide:
            promoted_bias = self._promote_stored_bias(x, bias)
            if tile_bounds is None:
                decode = self._dequantize_cuda_group_major if use_group_major else self.dequantize
                weight = decode(dtype=rounding_dtype).to(dtype=x.dtype, device=x.device)
                chunk_rows = _vptq_prefill_chunk_rows(self, x, rows)
                if chunk_rows is None:
                    out = linear_fp32_reduce(x, weight, promoted_bias)
                else:
                    out = _vptq_chunked_fp32_reduce(
                        x, weight, promoted_bias, rows, chunk_rows
                    )
            else:
                tiles = []
                for index_start, index_end, row_start, row_end in tile_bounds:
                    weight = self.dequantize(
                        dtype=rounding_dtype,
                        index_start=index_start,
                        index_end=index_end,
                    ).to(dtype=x.dtype, device=x.device)
                    tile_bias = (
                        None if promoted_bias is None else promoted_bias[row_start:row_end]
                    )
                    tiles.append(linear_fp32_reduce(x, weight, tile_bias))
                    del weight
                out = torch.cat(tiles, dim=-1)
        else:
            # Use the host for wide arithmetic on devices where FP64 is
            # unavailable or optional. Only packed operands cross devices
            # before reconstruction, and the result returns in the input dtype.
            device = x.device if x.device.type in ("cpu", "cuda") else torch.device("cpu")
            if tile_bounds is None:
                if use_group_major and self.centroids.weight.device == device:
                    weight = self._dequantize_cuda_group_major(torch.float64)
                else:
                    weight = self.dequantize(dtype=torch.float64, device=device)
                out = linear_wide_bias(x.to(device=device), weight, bias).to(
                    device=x.device
                )
            else:
                wide_x = x.to(device=device)
                tiles = []
                for index_start, index_end, row_start, row_end in tile_bounds:
                    weight = self.dequantize(
                        dtype=torch.float64,
                        device=device,
                        index_start=index_start,
                        index_end=index_end,
                    )
                    tile_bias = None if bias is None else bias[row_start:row_end]
                    tiles.append(linear_wide_bias(wide_x, weight, tile_bias))
                    del weight
                out = torch.cat(tiles, dim=-1).to(device=x.device)
        return finish_adapter(x, out, self.adapter)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={getattr(self, 'bias', None) is not None}, vector_lens={self.vector_lens}, "
            f"num_centroids={self.num_centroids_pair}, "
            f"num_res_centroids={self.num_res_centroids_pair}, "
            f"group_size={self.group_size}, group_num={self.group_num}, "
            f"npercent={self.npercent}"
        )

    # `select_quant_linear` validates the VPTQ contract instead of the generic
    # GPTQ-style bits/group-size contract.
    @classmethod
    def _validate(
        cls,
        bits: int = 4,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = True,
        pack_dtype: torch.dtype = None,
        dtype: Optional[torch.dtype] = None,
        dynamic: Optional[Dict[str, Any]] = None,
        in_features: int = None,
        out_features: int = None,
        device: Optional[DEVICE | torch.device] = None,
        trainable: Optional[bool] = None,
        adapter: Optional[Adapter] = None,
    ):
        del group_size, desc_act, sym, dynamic, in_features, out_features
        ok, err = cls._validate_shared(
            pack_dtype=pack_dtype,
            dtype=dtype,
            device=device,
            trainable=trainable,
            adapter=adapter,
        )
        if not ok:
            return ok, err
        if bits not in cls.CONSTRAINTS.bits:
            return False, NotImplementedError(
                f"{cls} only supports `{cls.CONSTRAINTS.bits}` nominal bits: actual bits = `{bits}`"
            )
        return True, None
