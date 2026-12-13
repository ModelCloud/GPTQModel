# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CUDA inference implementation for VPTQ linear layers."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ...models._const import DEVICE
from ...quantization import FORMAT, METHOD
from ...utils.arch import cuda_capability
from ...utils.backend import BACKEND
from ...utils.rocm import IS_ROCM
from ...utils.torch import dynamo_is_compiling
from ...utils.vptq_cuda import vptq_cuda_runtime_available, vptq_cuda_runtime_error
from ._compile_support import COMPILE_LEVEL
from ._numerics import bias_narrows_losslessly, linear_fp32_reduce, linear_needs_wide_bias
from ._runtime_cache import tensor_cache_key
from .vptq_torch import VPTQLinear


# Default crossover for CUDA devices and shapes outside the measured bands.
_VPTQ_CUDA_FUSED_MAX_ROWS = 4


def _vptq_cuda_fused_max_rows(module: VPTQLinear) -> int:
    if module.in_features != 4096 or module.enable_outlier:
        return _VPTQ_CUDA_FUSED_MAX_ROWS
    centroids = module.centroids.weight
    if centroids.dtype != torch.float16 or cuda_capability(centroids.device) not in ((8, 9), (12, 0)):
        return _VPTQ_CUDA_FUSED_MAX_ROWS
    if module.vector_len == 4 and 1024 <= module.out_features <= 4096:
        # The vec4 kernel reconstructs each code once for four output rows.
        return 8
    if module.vector_len == 8 and module.out_features == 4096:
        # The generic kernel reconstructs codes separately for each output row.
        return 3
    return _VPTQ_CUDA_FUSED_MAX_ROWS


class VPTQCudaLinear(VPTQLinear):
    """VPTQ layer using native CUDA ops, following upstream quant_gemm dispatch."""

    # Measured on sm_80 (A100-class, torch 2.15.0.dev20260928+cu130): eager and an explicit
    # ``torch.cuda.graph`` capture both run with matching output. Dynamo stops
    # at EAGER on the lazy ``import_module`` in the op loader.
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = True
    # The portable sibling opts in (#5102), but the fused CUDA kernel does not:
    # Qwen2.5-0.5B-Instruct VPTQ, fp16, RTX 4090 (sm_89), torch 2.15.0+cu132,
    # 4 prompts x 32 greedy tokens: static-cache generate recompiles to 23
    # graphs with 33 breaks (28 on the lazy op-loader ``import_module``, 5 on
    # custom ops without fake tensors) and decodes 1.69 s vs 0.60 s eager.
    # AUTO selects this kernel on CUDA, so it keeps the #4669 policy off.
    SUPPORTS_COMPILE = False
    SUPPORTS_COMPILE_EAGER_REASON = (
        "static-cache generate recompiles the lazy op loader per step "
        "(23 graphs, 33 breaks) and decodes 1.7x slower than eager (#5102)"
    )

    SUPPORTS_BACKENDS = [BACKEND.VPTQ_CUDA]
    SUPPORTS_METHODS = [METHOD.VPTQ]
    # Rank above the portable Torch kernel (100) so AUTO loads a VPTQ
    # checkpoint on the fused native kernel instead of the reference
    # implementation. ``validate_once`` rejects ROCm and a host where the
    # extension cannot run, so AUTO still falls back to ``VPTQLinear`` there.
    SUPPORTS_FORMATS = {FORMAT.VPTQ: 110}
    SUPPORTS_BITS = VPTQLinear.SUPPORTS_BITS
    SUPPORTS_SHARDS = VPTQLinear.SUPPORTS_SHARDS
    SUPPORTS_TRAINING = VPTQLinear.SUPPORTS_TRAINING
    SUPPORTS_AUTO_PADDING = VPTQLinear.SUPPORTS_AUTO_PADDING
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = VPTQLinear.SUPPORTS_IN_FEATURES_DIVISIBLE_BY
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = VPTQLinear.SUPPORTS_OUT_FEATURES_DIVISIBLE_BY
    SUPPORTS_PACK_DTYPES = VPTQLinear.SUPPORTS_PACK_DTYPES
    SUPPORTS_ADAPTERS = VPTQLinear.SUPPORTS_ADAPTERS
    SUPPORTS_DEVICES = [DEVICE.CUDA]
    SUPPORTS_PLATFORM = VPTQLinear.SUPPORTS_PLATFORM
    SUPPORTS_DTYPES = VPTQLinear.SUPPORTS_DTYPES
    QUANT_TYPE = "vptq_cuda"

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        """Reject ROCm with an actionable message so AUTO falls back to VPTQ_TORCH.

        The VPTQ extension is built from CUDA sources (``vptq_kernel.cu``) and
        relies on CUDA-only intrinsics, so it cannot be compiled by hipcc.  ROCm
        exposes the CUDA device namespace through HIP, which makes
        ``torch.cuda.is_available()`` true there; an explicit architecture check
        is therefore required instead of relying on the torch device type.

        The runtime probe is what keeps AUTO safe now that this kernel outranks
        the portable one: without it, a host where the JIT build fails (no
        toolchain, unsupported compute capability) would load the checkpoint and
        only raise on the first forward instead of selecting ``VPTQLinear``.
        """
        if IS_ROCM:
            return False, NotImplementedError(
                "VPTQ_CUDA is not available on ROCm: its extension is built from CUDA sources "
                "and CUDA-only intrinsics. Use BACKEND.VPTQ_TORCH (the portable Torch kernel), "
                "which is selected automatically for AUTO on AMD GPUs."
            )
        if not torch.cuda.is_available():
            return False, RuntimeError("VPTQ_CUDA requires an available CUDA device.")
        if not vptq_cuda_runtime_available():
            return False, ImportError(vptq_cuda_runtime_error())
        return True, None

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("backend", BACKEND.VPTQ_CUDA)
        super().__init__(*args, **kwargs)

    def post_init(self):
        super().post_init()
        # The checkpoint lifecycle has validated these operands. Raw inputs
        # and replacements still need an immediate error on the first use.
        has_value_checks = (
            self.enable_perm or self.enable_outlier
            or self.num_centroids < (1 << self.index_bits)
            or (self.enable_residual and self.num_res_centroids < (1 << self.res_index_bits))
        )
        self._validated_native_bounds = self._native_bounds_key() if has_value_checks else None

    def _native_bounds_key(self):
        return (
            tensor_cache_key(self.indices),
            tensor_cache_key(self.inverse_perm) if self.enable_perm else None,
            tensor_cache_key(self.outlier_indices) if self.enable_outlier else None,
        )

    def clear_weight_cache(self):
        self._validated_native_bounds = None
        super().clear_weight_cache()

    def optimize(self, backend: str = None, mode: str = None, fullgraph: bool = False):
        # CUDA inference uses the fused native kernel (or its native
        # dequantizer for larger batches), so the portable Torch dequantize
        # graph is never on the hot path.
        del backend, mode, fullgraph
        self.optimized = True

    def _cuda_half_range_fits(self) -> bool:
        # The shared range check handles cold starts, untracked tensors and
        # capture. A warmed native prefill can compare the tracked versions
        # without going through its general storage/capture checks each call.
        payload = (
            self.centroids.weight,
            self.res_centroids.weight if self.enable_residual else None,
            self.outlier_centroids.weight if self.enable_outlier else None,
            self.weight_scale if self.enable_norm else None,
            self.weight_bias if self.enable_norm else None,
        )
        cache = getattr(self, "_native_half_range", None)
        if cache is not None and cache[0] is self._codebook_range_fits_precomputed:
            tracked, fits = cache[1:]
            if all(tensor is former and (tensor is None or tensor._version == version)
                   for tensor, (former, version) in zip(payload, tracked)):
                return fits
        fits = self._codebook_range_fits_dtype(torch.float16)
        if not any(tensor is not None and tensor.is_inference() for tensor in payload):
            tracked = tuple((tensor, tensor._version if tensor is not None else None) for tensor in payload)
            self._native_half_range = (self._codebook_range_fits_precomputed, tracked, fits)
        return fits

    @torch.no_grad()
    def _dequantize_cuda(self, *, preserve_half_range: bool = False) -> torch.Tensor:
        """Reconstruct weights with the native CUDA kernel for GEMM."""
        from ...utils.vptq_cuda import vptq_cuda_dequantize

        return vptq_cuda_dequantize(
            self.indices,
            self.centroids.weight,
            self.res_centroids.weight if self.enable_residual else None,
            self.outlier_indices if self.enable_outlier else None,
            self.outlier_centroids.weight if self.enable_outlier else None,
            self.inverse_perm if self.enable_perm else None,
            self.weight_scale if self.enable_norm else None,
            self.weight_bias if self.enable_norm else None,
            group_size=self.group_size,
            in_features=self.in_features,
            out_features=self.out_features,
            vector_len=self.vector_len,
            outlier_size=self.outlier_size,
            outlier_vector_len=self.outlier_vector_len,
            num_centroids=self.num_centroids,
            num_res_centroids=self.num_res_centroids,
            index_bits=self.index_bits,
            res_bits=self.res_index_bits,
            norm_dim=self.norm_dim,
            preserve_half_range=preserve_half_range,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = getattr(self, "bias", None)
        rows = self.input_rows(x)
        if rows == 0:
            out = self.empty_linear_output(x)
            if self.adapter is not None:
                out = self.adapter.apply(x=x, out=out)
            return out

        if not x.is_cuda:
            raise RuntimeError("VPTQ_CUDA requires CUDA activations; select VPTQ_TORCH for CPU inference.")
        if self.indices.device != x.device or self.centroids.weight.device != x.device:
            raise RuntimeError("VPTQ_CUDA requires VPTQ buffers and activations on the same CUDA device.")

        fused_max_rows = _vptq_cuda_fused_max_rows(self)
        # A stored bias that FP16/BF16 cannot represent exactly keeps the FP32
        # epilogue. An exactly representable one may still take the fused kernel:
        # it adds the bias after its own FP32 (BF16: FP64) accumulation, so only
        # the storage dtype changes, never the arithmetic.
        wide_bias = linear_needs_wide_bias(x, bias) and not bias_narrows_losslessly(
            bias, x.dtype
        )
        if x.dtype == self.centroids.weight.dtype and rows <= fused_max_rows and not wide_bias:
            from ...utils.vptq_cuda import vptq_cuda_linear

            validated = getattr(self, "_validated_native_bounds", None)
            device_validation = (
                validated is not None and not dynamo_is_compiling() and validated == self._native_bounds_key()
            )
            out = vptq_cuda_linear(
                x.contiguous(),
                self.indices,
                self.centroids.weight,
                self.res_centroids.weight if self.enable_residual else None,
                self.outlier_indices if self.enable_outlier else None,
                self.outlier_centroids.weight if self.enable_outlier else None,
                self.inverse_perm if self.enable_perm else None,
                self.weight_scale if self.enable_norm else None,
                self.weight_bias if self.enable_norm else None,
                None if bias is None else bias.to(dtype=x.dtype),
                group_size=self.group_size,
                in_features=self.in_features,
                out_features=self.out_features,
                vector_len=self.vector_len,
                outlier_size=self.outlier_size,
                outlier_vector_len=self.outlier_vector_len,
                num_centroids=self.num_centroids,
                num_res_centroids=self.num_res_centroids,
                index_bits=self.index_bits,
                res_bits=self.res_index_bits,
                norm_dim=self.norm_dim,
                validate_on_device=device_validation,
            )
        else:
            # The fused GEMV repeats weight reconstruction across activation
            # rows. For larger M, reconstruct once and let cuBLAS reuse weight.
            storage_dtype = self.centroids.weight.dtype
            preserve_half_range = torch.float16 in (x.dtype, storage_dtype) and not self._cuda_half_range_fits()
            weight = self._dequantize_cuda(preserve_half_range=preserve_half_range)
            execution_bias = self._promote_stored_bias(x, bias)
            if preserve_half_range:
                from ._numerics import linear_wide_bias

                out = linear_wide_bias(x, weight, execution_bias)
            else:
                out = linear_fp32_reduce(x, weight.to(dtype=x.dtype), execution_bias)

        if self.adapter is not None:
            out = self.adapter.apply(x=x, out=out)
        return out


__all__ = ["VPTQCudaLinear"]
