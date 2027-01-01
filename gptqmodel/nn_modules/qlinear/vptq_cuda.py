# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CUDA inference implementation for VPTQ linear layers."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE
from ...quantization import FORMAT, METHOD
from ...utils.arch import cuda_capability
from ...utils.backend import BACKEND
from ...utils.rocm import IS_ROCM
from ...utils.torch import dynamo_is_compiling
from ...utils.vptq_cuda import vptq_cuda_runtime_available, vptq_cuda_runtime_error
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._numerics import codebook_rounding_dtype, linear_fp32_reduce, linear_wide_bias
from ._runtime_cache import tensor_cache_key
from .vptq_torch import VPTQLinear, _vptq_row_chunks


# Default crossover for CUDA devices and shapes outside the measured bands.
_VPTQ_CUDA_FUSED_MAX_ROWS = 4
# Decode batches larger than this keep one full-weight GEMM: splitting the
# output rows of a large prefill adds GEMM launches without reducing the
# steady-state arithmetic. Smaller batches are weight-bound, so bounded tiles
# cut the transient weight while remaining within the performance noise floor.
_VPTQ_CUDA_TILED_MAX_TOKENS = 64
# Tile only layers whose full weight exceeds this many bytes. Measured smaller
# layers keep the single full-width GEMM because the extra launches and smaller
# GEMM tiles cost more than the bounded scratch saves.
_VPTQ_CUDA_TILED_MIN_BYTES = 80 * 1024 * 1024
# Dense prefill keeps one full-weight GEMM, but its FP32 reduction product
# still grows with the token batch. Bound that plane by splitting the rows of
# the single-GEMM path after the weight is reconstructed once. The chunk width
# follows the measured GEMM regime: narrow outputs use 2048-row chunks and wide
# outputs use 1024-row chunks; both stay inside the 3% noise floor.
_VPTQ_CUDA_PREFILL_PRODUCT_BYTES = 32 * 1024 * 1024
_VPTQ_CUDA_PREFILL_CHUNK_ROWS = 2048
_VPTQ_CUDA_PREFILL_CHUNK_ROWS_WIDE_OUT = 1024
_VPTQ_CUDA_PREFILL_WIDE_OUT_THRESHOLD = 8192


def _vptq_cuda_prefill_chunk_rows(module: VPTQLinear, x: torch.Tensor, rows: int):
    """Return the prefill row chunk for the FP32 reduction product plane."""

    if x.dtype not in (torch.float16, torch.bfloat16):
        return None
    out_features = module.out_features
    if rows * out_features * 4 <= _VPTQ_CUDA_PREFILL_PRODUCT_BYTES:
        return None
    chunk_rows = (
        _VPTQ_CUDA_PREFILL_CHUNK_ROWS_WIDE_OUT
        if out_features > _VPTQ_CUDA_PREFILL_WIDE_OUT_THRESHOLD
        else _VPTQ_CUDA_PREFILL_CHUNK_ROWS
    )
    return chunk_rows if rows > chunk_rows else None


def _vptq_cuda_chunked_reduce(
    module: VPTQLinear,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    rows: int,
    chunk_rows: int,
):
    """Run the single-GEMM reduction over bounded row chunks of the activation."""

    out = torch.empty(
        (rows, module.out_features), dtype=x.dtype, device=x.device
    )
    start = 0
    for chunk in _vptq_row_chunks(x, chunk_rows):
        flat = chunk.reshape(-1, x.shape[-1])
        stop = start + flat.shape[0]
        out[start:stop] = linear_fp32_reduce(flat, weight, bias)
        del flat
        start = stop
    return out.reshape(x.shape[:-1] + (module.out_features,))


def _vptq_cuda_fused_max_rows(module: VPTQLinear) -> int:
    if module.in_features != 4096 or module.enable_outlier:
        return _VPTQ_CUDA_FUSED_MAX_ROWS
    centroids = module.centroids.weight
    if centroids.dtype != torch.float16:
        return _VPTQ_CUDA_FUSED_MAX_ROWS
    capability = cuda_capability(centroids.device)
    out_features = module.out_features
    if capability == (8, 9) and 1024 <= out_features <= 4096:
        # The vec4 kernel reconstructs each code once for four output rows;
        # the generic kernel repeats the reconstruction for every output row.
        if module.vector_len == 4:
            if out_features <= 1024:
                return 8
            if out_features <= 2304:
                return 6
            return 5
        if out_features <= 1280:
            return 2
        return 1
    if capability == (12, 0):
        # Prior SM 12.0 measurements; not re-measured after the dense path
        # stopped waiting on host validation.
        if module.vector_len == 4 and 1024 <= out_features <= 4096:
            return 8
        if module.vector_len == 8 and out_features == 4096:
            return 3
    return _VPTQ_CUDA_FUSED_MAX_ROWS


class VPTQCudaLinear(VPTQLinear):
    """VPTQ layer using native CUDA ops, following upstream quant_gemm dispatch."""

    # Measured on sm_80 (A100-class, torch 2.15.0.dev20260928+cu130): eager and an explicit
    # ``torch.cuda.graph`` capture both run with matching output. Dynamo stops
    # at EAGER on the lazy ``import_module`` in the op loader.
    # The portable sibling opts in (#5102), but the fused CUDA kernel does not:
    # Qwen2.5-0.5B-Instruct VPTQ, fp16, RTX 4090 (sm_89), torch 2.15.0+cu132,
    # 4 prompts x 32 greedy tokens: static-cache generate recompiles to 23
    # graphs with 33 breaks (28 on the lazy op-loader ``import_module``, 5 on
    # custom ops without fake tensors) and decodes 1.69 s vs 0.60 s eager.
    # AUTO selects this kernel on CUDA, so it keeps the #4669 policy off.

    # Rank above the portable Torch kernel (100) so AUTO loads a VPTQ
    # checkpoint on the fused native kernel instead of the reference
    # implementation. ``validate_once`` rejects ROCm and a host where the
    # extension cannot run, so AUTO still falls back to ``VPTQLinear`` there.
    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="static-cache generate recompiles the lazy op loader per step "
            "(23 graphs, 33 breaks) and decodes 1.7x slower than eager (#5102)",
        backends=(BACKEND.VPTQ_CUDA,),
        methods=(METHOD.VPTQ,),
        formats={FORMAT.VPTQ: 110},
        bits=VPTQLinear.CONSTRAINTS.bits,
        in_features_divisible_by=VPTQLinear.CONSTRAINTS.in_features_divisible_by,
        out_features_divisible_by=VPTQLinear.CONSTRAINTS.out_features_divisible_by,
        pack_dtypes=VPTQLinear.CONSTRAINTS.pack_dtypes,
        adapters=VPTQLinear.CONSTRAINTS.adapters,
        devices=(DEVICE.CUDA,),
        platforms=VPTQLinear.CONSTRAINTS.platforms,
        dtypes=VPTQLinear.CONSTRAINTS.dtypes,
    )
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

    def _can_validate_native_bounds_on_device(self) -> bool:
        validated = getattr(self, "_validated_native_bounds", None)
        return validated is not None and not dynamo_is_compiling() and validated == self._native_bounds_key()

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
        if cache is not None and cache[0] is self._codebook_bound_precomputed:
            tracked, fits = cache[1:]
            if all(tensor is former and (tensor is None or tensor._version == version)
                   for tensor, (former, version) in zip(payload, tracked)):
                return fits
        fits = self._codebook_range_fits_dtype(torch.float16)
        if not any(tensor is not None and tensor.is_inference() for tensor in payload):
            tracked = tuple((tensor, tensor._version if tensor is not None else None) for tensor in payload)
            self._native_half_range = (self._codebook_bound_precomputed, tracked, fits)
        return fits

    @torch.no_grad()
    def _dequantize_cuda(
        self,
        *,
        out_dtype: torch.dtype | None = None,
        preserve_half_range: bool = False,
        index_start: int = 0,
        index_end: int | None = None,
    ) -> torch.Tensor:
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
            validate_on_device=self._can_validate_native_bounds_on_device(),
            out_dtype=out_dtype,
            index_start=index_start,
            index_end=index_end,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = getattr(self, "bias", None)
        rows = self.input_rows(x)
        if rows == 0:
            return self.empty_linear_output(x)

        if not x.is_cuda:
            raise RuntimeError("VPTQ_CUDA requires CUDA activations; select VPTQ_TORCH for CPU inference.")
        if self.indices.device != x.device or self.centroids.weight.device != x.device:
            raise RuntimeError("VPTQ_CUDA requires VPTQ buffers and activations on the same CUDA device.")

        fused_max_rows = _vptq_cuda_fused_max_rows(self)
        native_bias = bias is None or bias.dtype in (x.dtype, torch.float32)
        if x.dtype == self.centroids.weight.dtype and rows <= fused_max_rows and native_bias:
            from ...utils.vptq_cuda import vptq_cuda_linear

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
                None if bias is None else bias.contiguous(),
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
                validate_on_device=self._can_validate_native_bounds_on_device(),
            )
        else:
            # The fused GEMV repeats weight reconstruction across activation
            # rows. For larger M, reconstruct once and let cuBLAS reuse weight.
            storage_dtype = self.centroids.weight.dtype
            # Round the reconstructed codebook sum once, to the dtype the
            # activation consumes. A BF16 activation over FP16 codebooks must
            # not pass through FP16 first.
            rounding_dtype = codebook_rounding_dtype(x.dtype, storage_dtype)
            needs_wide = (
                torch.float16 in (x.dtype, rounding_dtype)
                and not self._cuda_half_range_fits()
            )
            weight_bytes = (
                self.out_features
                * self.in_features
                * self.centroids.weight.element_size()
            )
            tiled_decode = (
                rows <= _VPTQ_CUDA_TILED_MAX_TOKENS
                and weight_bytes > _VPTQ_CUDA_TILED_MIN_BYTES
            )
            if needs_wide:
                # Match packed GEMV: keep finite FP16 overflows wide while
                # retaining codebook rounding for the other coefficients. The
                # decoded weight is FP32, so a decode-sized batch can tile the
                # output rows without changing the reduction; larger batches
                # keep the single full-width GEMM.
                tile_bounds = (
                    # The native tile writes FP32 directly; reserve twice the
                    # output width for the reduction and staging overhead.
                    self._forward_tile_bounds(per_element=8)
                    if tiled_decode
                    else None
                )
                if tile_bounds is None:
                    weight = self._dequantize_cuda(preserve_half_range=True)
                    out = linear_wide_bias(x, weight, bias)
                else:
                    tiles = []
                    for index_start, index_end, row_start, row_end in tile_bounds:
                        tile_bias = None if bias is None else bias[row_start:row_end]
                        weight = self._dequantize_cuda(
                            preserve_half_range=True,
                            index_start=index_start,
                            index_end=index_end,
                        )
                        tiles.append(linear_wide_bias(x, weight, tile_bias))
                        del weight
                    out = torch.cat(tiles, dim=-1)
            else:
                # When the codebook rounding target differs from the activation
                # dtype, ask the kernel to round to the codebook dtype and
                # write the activation dtype directly. The previous path
                # materialized a full codebook-dtype weight and then a second
                # full activation-dtype copy.
                out_dtype = x.dtype
                preserve_codebook_rounding = rounding_dtype != out_dtype
                tile_per_element = (
                    2 * x.element_size() if x.element_size() > 2 else None
                )
                tile_bounds = (
                    self._forward_tile_bounds(per_element=tile_per_element)
                    if tiled_decode
                    else None
                )
                if tile_bounds is None:
                    weight = self._dequantize_cuda(
                        out_dtype=out_dtype,
                        preserve_half_range=preserve_codebook_rounding,
                    )
                    chunk_rows = _vptq_cuda_prefill_chunk_rows(self, x, rows)
                    if chunk_rows is None:
                        out = linear_fp32_reduce(x, weight, bias)
                    else:
                        out = _vptq_cuda_chunked_reduce(
                            self, x, weight, bias, rows, chunk_rows
                        )
                else:
                    tiles = []
                    for index_start, index_end, row_start, row_end in tile_bounds:
                        tile_bias = None if bias is None else bias[row_start:row_end]
                        weight = self._dequantize_cuda(
                            out_dtype=out_dtype,
                            preserve_half_range=preserve_codebook_rounding,
                            index_start=index_start,
                            index_end=index_end,
                        )
                        tiles.append(linear_fp32_reduce(x, weight, tile_bias))
                        del weight
                    out = torch.cat(tiles, dim=-1)

        return finish_adapter(x, out, self.adapter)


__all__ = ["VPTQCudaLinear"]
