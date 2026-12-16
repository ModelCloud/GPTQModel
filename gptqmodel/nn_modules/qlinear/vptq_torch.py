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
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.python import has_gil_disabled
from ...utils.torch import dynamo_is_compiling, torch_compile
from ...utils.vptq import (
    unpack_vptq_indices,
    vptq_group_setting,
    vptq_index_bits,
    vptq_outlier_enabled,
    vptq_packed_words,
)
from . import WeightOnlyQuantLinear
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


# FP16 is the only activation dtype this gate widens: a BF16 activation over
# an FP16 checkpoint already has the range (#5609), and FP32/FP64 keep the
# historical codebook-dtype rounding. The answer is computed eagerly so a
# compiled forward reads it as a Python constant, the same contract as the
# MacaQ decode-range cache (#5754).
_RANGE_GATE_DTYPE = torch.float16


def _as_pair(value: Any, name: str) -> List[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"VPTQLinear: `{name}` must be a 2-item list/tuple, got `{value}`.")
    return [int(item) for item in value]


class VPTQLinear(WeightOnlyQuantLinear):
    """Weight-only VPTQ linear layer with the portable Torch implementation."""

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
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.CUDAGRAPH
    # CPU, torch 2.16.0.dev20261021+cpu: eager=True, graph_breaks=0, and
    # dynamo/aot_eager/inductor all pass. CUDA-graph capture is CUDA-only, so
    # the portable CPU forward's ceiling is INDUCTOR.
    SUPPORTS_COMPILE_LEVEL_BY_DEVICE = {"cpu": COMPILE_LEVEL.INDUCTOR}
    SUPPORTS_GRAPH_CAPTURE = True
    # Static-cache `generate()` adds one model graph with zero breaks and
    # decodes 3.5-5.0x faster than eager: Qwen2.5-0.5B-Instruct VPTQ, fp16,
    # RTX 4090 (sm_89), torch 2.15.0+cu132, 4 left-padded prompts x 32 greedy
    # tokens: 0.70 s -> 0.14 s (#5102). The layer-local `dequantize` compile
    # exists on both paths, so the model graph is the delta. AUTO selects this
    # kernel on ROCm (the CUDA kernel cannot run there), so the previous
    # unmeasured opt-out cost every ROCm VPTQ checkpoint by default.
    SUPPORTS_COMPILE = True

    SUPPORTS_BACKENDS = [BACKEND.VPTQ_TORCH]
    SUPPORTS_METHODS = [METHOD.VPTQ]
    SUPPORTS_FORMATS = {FORMAT.VPTQ: 100}
    SUPPORTS_BITS = [1, 2, 3, 4, 5, 6, 7, 8]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_AUTO_PADDING = True
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [1]

    SUPPORTS_DEVICES = [DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU, DEVICE.MPS]
    SUPPORTS_PLATFORM = [PLATFORM.ALL]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = [Lora]

    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

    REQUIRES_FORMAT_V2 = False

    QUANT_TYPE = "vptq"

    # The FP16 and CPU FP32 decode-range answers derived from the codebooks and norm
    # buffers. The class defaults keep a module usable before the first
    # refresh; `clear_weight_cache()` recomputes them on every load, move and
    # state-dict copy (#5754).
    _codebook_range_key = None
    _codebook_range_fits = (True, True, True)
    _codebook_range_fits_precomputed = None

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
        self._refresh_codebook_range_fits()
        self.optimize()

    def optimize(self, backend: str = None, mode: str = None, fullgraph: bool = False):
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
        self.dequantize = torch_compile(
            self.dequantize,
            backend=backend,
            mode=mode,
            fullgraph=fullgraph,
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
        # Not cached: an in-place ``.data`` write does not bump a version
        # counter, and the check is a few microseconds on a device.
        if bias_narrows_losslessly(bias, x.dtype):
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
                if self.inverse_perm.numel() != in_features:
                    raise ValueError(
                        f"VPTQLinear `{self.name}`: `inverse_perm` has {self.inverse_perm.numel()} elements; "
                        f"expected {in_features}."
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
        if quantized_weight is not None and not bool(
            torch.isfinite(quantized_weight).all()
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
        codebook_buffer = torch.stack(codebooks, dim=0).reshape(self.group_num, -1)

        res_codebook_buffer = None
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
            res_codebook_buffer = torch.stack(res_codebooks, dim=0).reshape(self.group_num, -1)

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
        index_buffer = torch.stack(index_rows, dim=0).to(
            device=device, dtype=torch.int32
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

        self.centroids.weight.data.copy_(codebook_buffer)
        if res_codebook_buffer is not None:
            self.res_centroids.weight.data.copy_(res_codebook_buffer)
        if outlier_codebook_buffer is not None:
            self.outlier_centroids.weight.data.copy_(outlier_codebook_buffer)
            self.outlier_indices.data.copy_(outlier_indices_buffer)
        self.indices.data.copy_(index_buffer)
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
    def _compute_codebook_range_fits(self) -> tuple[bool, bool, bool]:
        """Return checkpoint range verdicts for FP16, CPU FP32 and CPU BF16.

        ``dequantize`` sums the base and residual codebooks in FP32 and the
        norm epilogue multiplies by ``weight_scale`` before adding
        ``weight_bias``. A conservative absolute bound is enough to decide
        whether rounding the reconstruction to FP16 can produce ``inf``:
        the largest base magnitude plus the largest residual magnitude,
        scaled by the largest norm scale and offset by the largest norm bias.
        Outlier columns replace base+residual columns, so their bound is
        compared rather than added. A non-finite input selects the wide path:
        widening cannot make a NaN finite, but it stays correct.
        """

        dtype = _RANGE_GATE_DTYPE
        centroids = getattr(self, "centroids", None)
        if centroids is None:
            return True, True, True
        weight = centroids.weight
        if weight.numel() == 0 or weight.device.type == "meta":
            return True, True, True
        with torch.no_grad():
            bound = weight.detach().abs().max().double()
            if self.enable_residual:
                bound = bound + self.res_centroids.weight.detach().abs().max().double()
            if self.enable_outlier:
                outlier = self.outlier_centroids.weight.detach().abs().max().double()
                bound = torch.maximum(bound, outlier)
            decoded_bound = bound
            if self.enable_norm:
                scale = self.weight_scale.detach().abs().max().double()
                offset = self.weight_bias.detach().abs().max().double()
                bound = bound * scale + offset
            fits_fp32 = fits_bf16 = True
            if weight.device.type == "cpu":
                # Normalization may shrink the final weights, but its input
                # must first hold the entire centroid sum.
                fits_fp32 = bool(torch.maximum(decoded_bound, bound).float().isfinite().item())
                # The product can be finite even when rounding an already
                # finite FP32 reconstruction to BF16 would create infinity.
                fits_bf16 = fits_fp32 and bool(bound.float().to(torch.bfloat16).isfinite().item())
            # Rounding the conservative bound is itself a valid upper bound:
            # every dtype cast is monotone, and ``dequantize`` rounds to
            # ``codebook_rounding_dtype`` before the activation dtype. A
            # coarser intermediate -- a BF16 codebook with an FP16 activation
            # -- can round a value below FP16's max up to 65536, so test the
            # value after that intermediate rounding, not the raw bound.
            rounded = bound.to(codebook_rounding_dtype(dtype, weight.dtype))
            return bool(rounded.to(dtype).isfinite().item()), fits_fp32, fits_bf16

    def _refresh_codebook_range_fits(self) -> None:
        """Precompute the range verdicts that a compiled forward reads.

        A host reduction is neither traceable nor legal during CUDA-graph
        capture, so the compiled path reads a plain Python constant (dynamo
        guards on it, and a change recompiles). This runs wherever the
        codebooks or norm buffers can change: ``post_init()`` and every
        ``clear_weight_cache()`` (load, move and state-dict copy).
        """

        self._codebook_range_key = None
        self._codebook_range_fits_precomputed = self._compute_codebook_range_fits()

    def clear_weight_cache(self) -> None:
        """Drop the derived decode-range answer after a load, move or mutation."""

        self._codebook_range_key = None
        self._codebook_range_fits = (True, True, True)
        # A module built with ``register_buffers=False`` has codebooks but no
        # ``indices``/norm buffers until ``pack()`` allocates them; a move or
        # state-dict copy before that must not read them.
        if hasattr(self, "indices"):
            self._refresh_codebook_range_fits()

    def _codebook_range_fits_dtype(self, dtype: torch.dtype) -> bool:
        """Whether the decoded weight rounds into ``dtype`` without overflow."""

        if dtype not in (_RANGE_GATE_DTYPE, torch.float32, torch.bfloat16):
            return True
        index = (_RANGE_GATE_DTYPE, torch.float32, torch.bfloat16).index(dtype)
        centroids = getattr(self, "centroids", None)
        if centroids is None or centroids.weight.device.type == "meta":
            return True
        if dynamo_is_compiling() or (
            centroids.weight.device.type == "cuda"
            and torch.cuda.is_current_stream_capturing()
        ):
            precomputed = self._codebook_range_fits_precomputed
            if precomputed is None:
                # A caller that skipped `post_init`: the wide decode is always
                # correct, so do not guess from a host read here.
                return False
            return precomputed[index]
        key = (
            tensor_cache_key(centroids.weight),
            tensor_cache_key(self.res_centroids.weight) if self.enable_residual else None,
            tensor_cache_key(self.outlier_centroids.weight) if self.enable_outlier else None,
            tensor_cache_key(self.weight_scale) if self.enable_norm else None,
            tensor_cache_key(self.weight_bias) if self.enable_norm else None,
        )
        if key == self._codebook_range_key:
            return self._codebook_range_fits[index]
        fits = self._compute_codebook_range_fits()
        self._codebook_range_key = key
        self._codebook_range_fits = fits
        # Keep the compiled-region answer in step with an eager recompute (a
        # caller that mutates the codebooks in place and runs an eager forward
        # before compiling).
        if self._codebook_range_fits_precomputed is not None:
            self._codebook_range_fits_precomputed = fits
        return fits[index]

    # ------------------------------------------------------------------
    # runtime
    # ------------------------------------------------------------------
    @torch.no_grad()
    def dequantize(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Reconstruct the dense weight matrix from codebooks and indices.

        The codebook reduction runs in FP32. ``dtype`` is the dtype the caller
        needs; when it is omitted the historical codebook storage dtype is
        returned. Rounding to a narrower dtype is only safe when that dtype can
        represent the result, so callers that need a wider range (for example
        BF16 inference from an FP16 checkpoint) must pass it here instead of
        narrowing and widening again (#5609).
        """

        device = self.centroids.weight.device
        arithmetic_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        centroids = self.centroids.weight.view(self.group_num, self.num_centroids, self.vector_len)

        indices, res_indices = unpack_vptq_indices(
            self.indices,
            self.index_bits,
            self.group_size,
            res_bits=self.res_index_bits,
        )

        # Flatten the codebook and add one group offset per row. Advanced
        # indexing is faster than an expanded gather on CPU and avoids the
        # per-element broadcast tensor.
        flat_centroids = centroids.reshape(-1, self.vector_len)
        group_offsets = (
            torch.arange(self.group_num, device=device, dtype=torch.int64)[:, None]
            * self.num_centroids
        )
        selected = flat_centroids[indices.reshape(self.group_num, -1) + group_offsets]
        selected = selected.view(
            self.group_num, self.num_indices, self.group_size, self.vector_len
        ).permute(0, 1, 3, 2)
        qweight = selected.to(arithmetic_dtype).reshape(self.group_num, -1, self.group_size)
        qweight = qweight.permute(1, 0, 2).reshape(-1, self.group_num * self.group_size)

        if self.enable_residual:
            res_centroids = self.res_centroids.weight.view(
                self.group_num, self.num_res_centroids, self.vector_len
            )
            flat_res_centroids = res_centroids.reshape(-1, self.vector_len)
            res_group_offsets = (
                torch.arange(self.group_num, device=device, dtype=torch.int64)[:, None]
                * self.num_res_centroids
            )
            selected_res = flat_res_centroids[
                res_indices.reshape(self.group_num, -1) + res_group_offsets
            ]
            selected_res = selected_res.view(
                self.group_num, self.num_indices, self.group_size, self.vector_len
            ).permute(0, 1, 3, 2)
            res_qweight = selected_res.to(arithmetic_dtype).reshape(self.group_num, -1, self.group_size)
            qweight = qweight + res_qweight.permute(1, 0, 2).reshape(
                -1, self.group_num * self.group_size
            )

        if self.row_padding > 0:
            qweight = qweight[: -self.row_padding]

        if self.enable_outlier:
            outlier_centroids = self.outlier_centroids.weight.view(
                1, self.outlier_num_centroids, self.outlier_vector_len
            )
            outlier_indices = self.outlier_indices.to(torch.int64)
            flat_outlier_centroids = outlier_centroids.reshape(-1, self.outlier_vector_len)
            selected_outlier = flat_outlier_centroids[outlier_indices.reshape(1, -1)]
            selected_outlier = selected_outlier.view(
                1, self.outlier_num_indices, self.outlier_size, self.outlier_vector_len
            ).permute(0, 1, 3, 2)
            qweight_outlier = selected_outlier.reshape(-1, self.outlier_size)
            if self.outlier_row_padding > 0:
                qweight_outlier = qweight_outlier[: -self.outlier_row_padding]
            qweight = torch.cat([qweight_outlier, qweight], dim=1)

        if qweight.shape[1] > self.in_features:
            # The last group is zero-padded up to `group_size`; those padding
            # columns carry no quantized channel and must not reach the weight.
            qweight = qweight[:, : self.in_features]

        if self.enable_perm:
            qweight = qweight[:, self.inverse_perm.to(torch.int64)]

        if self.enable_norm:
            if self.norm_dim == 0:
                qweight = qweight * self.weight_scale.to(arithmetic_dtype) + self.weight_bias.to(arithmetic_dtype)
            else:
                qweight = qweight * self.weight_scale.to(arithmetic_dtype).unsqueeze(1) + self.weight_bias.to(arithmetic_dtype).unsqueeze(1)

        if qweight.device != device:
            qweight = qweight.to(device)
        return qweight.to(self.centroids.weight.dtype if dtype is None else dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = getattr(self, "bias", None)
        if self.input_rows(x) == 0:
            out = self.empty_linear_output(x)
            if self.adapter is not None:
                out = self.adapter.apply(x=x, out=out)
            return out

        # Round the FP32 codebook reduction once, to a dtype that can hold it.
        # An FP16 checkpoint whose two finite codebooks sum above 65504 must
        # not narrow to FP16 before a BF16 activation consumes it, while an
        # FP32 activation keeps the historical codebook-dtype rounding (#5609).
        bias = self._promote_stored_bias(x, bias)
        cpu_range_dtype = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
        if x.device.type == "cpu" and not self._codebook_range_fits_dtype(cpu_range_dtype):
            # Keep the decoded weights wide if reconstruction or its BF16
            # conversion can overflow before a finite product.
            weight = self.dequantize(dtype=torch.float64).to(device=x.device)
            out = linear_wide_bias(x, weight, bias)
        elif x.dtype == torch.float16 and not self._codebook_range_fits_dtype(
            torch.float16
        ):
            # The reconstruction is outside FP16's finite range, so narrowing
            # it before the dot turns every zero lane into ``0 * inf = NaN``
            # (#5754). Keep the weight and the product wide, and round the
            # visible result once instead.
            weight = self.dequantize(dtype=torch.float32).to(device=x.device)
            out = linear_wide_bias(x, weight, bias)
        else:
            weight = self.dequantize(
                dtype=codebook_rounding_dtype(x.dtype, self.centroids.weight.dtype)
            ).to(dtype=x.dtype, device=x.device)
            out = linear_fp32_reduce(x, weight, bias)
        if self.adapter is not None:
            out = self.adapter.apply(x=x, out=out)
        return out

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
        if bits not in cls.SUPPORTS_BITS:
            return False, NotImplementedError(
                f"{cls} only supports `{cls.SUPPORTS_BITS}` nominal bits: actual bits = `{bits}`"
            )
        return True, None
