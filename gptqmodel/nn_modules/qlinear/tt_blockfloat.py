# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tenstorrent block-float inference layers.

The weights of a Tenstorrent accelerator are stored as blocks of 16 values that
share one exponent, with a fixed number of mantissa bits per value:
``bf4_b`` keeps 2 and ``bf8_b`` keeps 6. That is a storage format the hardware
unpacks natively, so a checkpoint written this way is already in the layout the
device wants and does not need a host-side requantisation step. ``ttnn`` spells
these ``bfloat4_b`` / ``bfloat8_b``; ``bf4_b``/``bf8_b`` are this repository's names
for the same thing, defined at the bit level in ``hw/dtypes.md``.

Every module here keeps that representation: packed mantissa codes plus int8
exponents are the module's state, and a dense weight only exists for the
duration of one forward pass. Nothing is cached between calls, so the
quantized-storage invariant holds for these paths exactly as it does for the
packed GPTQ kernels.

The storage is named after the buffers the module owns -- ``codes``,
``exponents``, ``code_shape`` -- so a checkpoint loads through plain
``load_state_dict`` with no name translation. That is what lets the same files
be read by this library, by a Tenstorrent kernel, or by the modeling file the
checkpoint ships for ``transformers``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ...utils.torch import dynamo_is_compiling
from . import BaseQuantLinear
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context, recover_nonfinite_cpu_linear


#: Values per shared exponent. The hardware format fixes this; a checkpoint
#: whose block size differs cannot be fed to a device kernel unchanged.
BLOCKFLOAT_BLOCK = 16

#: Upper bound for the dense fallback's decoded weight tile.  Output rows are
#: independent, so the dense linear decodes and multiplies one row tile at a
#: time instead of holding the whole expanded weight beside the activation.
_DENSE_LINEAR_SCRATCH_BUDGET_BYTES = 32 * 1024 * 1024


def packed_code_bytes(numel: int, bits: int) -> int:
    """Bytes needed to store ``numel`` codes at ``bits`` per value.

    4-bit packs two codes per byte and 8-bit one, matching
    :func:`~gptqmodel.utils.tt_blockfloat_quant._pack_codes`. That packer pads
    an odd number of codes with one spare nibble, so the byte count rounds up:
    rounding down would declare a buffer one byte smaller than the tensor the
    packer produces, and the checkpoint would fail to load for an odd
    ``out_features * in_features``.  2-bit packs four per byte and pads the same
    way.
    """

    if bits == 2:
        return (numel + 3) // 4
    if bits == 4:
        return (numel + 1) // 2
    if bits == 8:
        return numel
    raise ValueError(f"no Tenstorrent block-float format at {bits!r} bits; supported widths are 2, 4 and 8")


#: Axes a block of 16 shared-exponent values may run along. ``"in"`` stores
#: ``W [out, in]`` blocked along ``in_features`` for the CUDA/HIP extension.
#: ``"out"`` stores ``W^T [in, out]`` blocked along ``out_features``, the
#: operand ``ttnn.linear(x, W^T)`` consumes. Its CUDA fast path reads that
#: layout directly.
BLOCK_AXES = ("in", "out")


def stored_shape(out_features: int, in_features: int, block_axis: str = "in"):
    """``[rows, cols]`` of the matrix whose codes are stored (blocks along cols)."""

    if block_axis not in BLOCK_AXES:
        raise ValueError(f"block_axis must be one of {BLOCK_AXES}, got {block_axis!r}")
    return (out_features, in_features) if block_axis == "in" else (in_features, out_features)


def _buffer_shape(out_features: int, in_features: int, bits: int, block: int, block_axis: str = "in"):
    """Shapes the three storage buffers must have for this geometry."""

    rows, cols = stored_shape(out_features, in_features, block_axis)
    if cols % block:
        axis = "in_features" if block_axis == "in" else "out_features"
        raise ValueError(f"{axis}={cols} must be a multiple of the block size {block}")
    return (
        torch.Size([packed_code_bytes(out_features * in_features, bits)]),
        torch.Size([rows, cols // block]),
    )


class _BlockfloatStorage(nn.Module):
    """Codes plus exponents, with a dense view computed only when needed."""

    def _init_storage(
        self,
        out_features: int,
        in_features: int,
        bits: int,
        block: int,
        block_axis: str = "in",
        checkpoint_payload: Optional[dict] = None,
    ):
        codes_shape, exponents_shape = _buffer_shape(out_features, in_features, bits, block, block_axis)
        self.block_axis = block_axis
        checkpoint_payload = checkpoint_payload or {}

        def register_storage(name, shape, dtype, default=None):
            source = checkpoint_payload.get(name)
            if (
                isinstance(source, torch.Tensor)
                and source.shape == shape
                and source.dtype == dtype
                and source.device.type == "cpu"
                and source.is_contiguous()
            ):
                self.register_buffer(name, source)
                return
            # Legacy payloads still go through load_state_dict's usual
            # shape checks and dtype conversion.
            initial = torch.zeros(shape, dtype=dtype) if default is None else torch.tensor(default, dtype=dtype)
            self.register_buffer(name, initial)

        register_storage("codes", codes_shape, torch.uint8)
        register_storage("exponents", exponents_shape, torch.int8)
        # The stored matrix is [out, in] for input-axis blocks and
        # [in, out] for output-axis blocks.
        register_storage("code_shape", (2,), torch.int64, stored_shape(out_features, in_features, block_axis))
        # ``_kernel_linear`` reads the cuBLAS execution policy off this storage
        # owner. A ``BaseQuantLinear`` subclass has already resolved its own
        # policy before storage is initialised; an embedding table is a plain
        # ``nn.Module``, so it must snapshot the process policy here. Without
        # this, a tied head sharing the table's codes reached
        # ``self.kernel.blockfloat_cublas`` on an undefined attribute and failed
        # before the native matmul.
        if not hasattr(self, "kernel"):
            from ...utils.kernel import snapshot_kernel_config

            self.kernel = snapshot_kernel_config()

    def hip_dispatch(self, tensor: torch.Tensor) -> bool:
        """Whether the HIP kernels can serve ``tensor`` for this storage.

        The kernels bind one exponent per 16 values, so storage with a wider
        ``block`` must stay on the Torch path even when the device and dtype
        are supported. Call sites that bind an activation flatten it to 2-D
        themselves.
        """

        from ...utils import tt_blockfloat_hip

        return (
            tensor.is_cuda
            and getattr(self, "block_axis", "in") == "in"
            and self.block == BLOCKFLOAT_BLOCK
            and tt_blockfloat_hip.available(tensor.device)
            and tt_blockfloat_hip.supports_bits(self.bits)
        )

    def cuda_dispatch(self, tensor: torch.Tensor) -> bool:
        """Whether the CUDA kernels can serve ``tensor`` for this storage.

        Like the HIP kernels, the CUDA kernels bind one exponent per 16 values.
        Storage with a wider ``block`` therefore has no native geometry and must
        stay on the Torch path even when the device, bits and dtype are
        supported.
        """

        if tensor.device.type != "cuda" or self.codes.device != tensor.device:
            return False
        # The CUDA kernels index exponents as one per 16 inputs of a row.
        if getattr(self, "block_axis", "in") != "in":
            return False
        if self.block != BLOCKFLOAT_BLOCK:
            return False
        if self.bits not in (4, 8):
            return False

        from ...utils import tt_blockfloat_cuda

        return tt_blockfloat_cuda.ready(tensor.device)

    def dequantize(self, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Rebuild the exact grid weights as ``[out_features, in_features]``.

        For ``block_axis="out"`` the stored ``W^T`` is decoded and transposed, so
        callers always see the logical orientation.
        """

        from ...utils import tt_blockfloat_hip
        from ...utils.tt_blockfloat_quant import _unpack_codes, recompose_blockfloat

        shape = tuple(int(v) for v in self.code_shape)
        if self.hip_dispatch(self.codes):
            # The HIP kernel expands the packed stream directly, so the host
            # never materialises the unpacked uint8 code matrix.
            return tt_blockfloat_hip.dequantize(self.codes, self.exponents, self.bits, shape, dtype)
        codes = _unpack_codes(self.codes, self.bits, shape)
        weight = recompose_blockfloat(codes, self.exponents, bits=self.bits, block=self.block)
        if getattr(self, "block_axis", "in") == "out":
            weight = weight.T.contiguous()
        return weight.to(dtype)

    def set_quantized_state(self, codes: torch.Tensor, exponents: torch.Tensor) -> None:
        """Install packed codes and exponents directly (used by the writer)."""

        from ...utils.tt_blockfloat_quant import _pack_codes

        # Encoder output is already byte storage; widening it to int64 just to
        # repack the nibbles allocated a full-size copy per install (#8979).
        # Other dtypes keep the historical coercion.
        if codes.dtype != torch.uint8:
            codes = codes.to(torch.int64)
        expected_codes, expected_exponents = _buffer_shape(
            self.out_features,
            self.in_features,
            self.bits,
            self.block,
            getattr(self, "block_axis", "in"),
        )
        if tuple(exponents.shape) != tuple(expected_exponents):
            raise ValueError(
                f"{self.name}: exponent shape {tuple(exponents.shape)} does not "
                f"match {tuple(expected_exponents)} (one exponent per {self.block} values)"
            )
        packed = _pack_codes(codes, self.bits)
        if packed.untyped_storage().data_ptr() == codes.untyped_storage().data_ptr():
            # A one-byte format returns the input unchanged; keep the installed
            # state independent of a caller-owned tensor.
            packed = packed.clone()
        packed = packed.contiguous()
        if tuple(packed.shape) != tuple(expected_codes):
            raise ValueError(
                f"{self.name}: code shape {tuple(codes.shape)} does not match "
                f"{stored_shape(self.out_features, self.in_features, getattr(self, 'block_axis', 'in'))}"
            )
        self.codes = packed
        self.exponents = exponents.to(torch.int8).contiguous()

    def set_packed_state(self, packed_codes: torch.Tensor, exponents: torch.Tensor) -> None:
        """Install codes that are already packed at the storage density."""

        expected_codes, expected_exponents = _buffer_shape(
            self.out_features,
            self.in_features,
            self.bits,
            self.block,
            getattr(self, "block_axis", "in"),
        )
        packed_codes = packed_codes.to(torch.uint8).contiguous()
        if tuple(packed_codes.shape) != tuple(expected_codes):
            raise ValueError(
                f"{self.name}: packed code shape {tuple(packed_codes.shape)} does not match {tuple(expected_codes)}"
            )
        if tuple(exponents.shape) != tuple(expected_exponents):
            raise ValueError(
                f"{self.name}: exponent shape {tuple(exponents.shape)} does not "
                f"match {tuple(expected_exponents)} (one exponent per {self.block} values)"
            )
        self.codes = packed_codes
        self.exponents = exponents.to(torch.int8).contiguous()

    def dense_weight(self) -> torch.Tensor:
        """Dense view of the weights, computed on demand and never retained.

        Deliberately not named ``weight``: a ``weight`` attribute would read as
        a dense parameter to module-tree code that tests ``module.weight.dim()``
        and would invite callers to hold the expanded tensor.
        """

        return self.dequantize()

    def _dequantize_rows(self, start: int, stop: int, dtype: torch.dtype) -> torch.Tensor:
        """Decode ``[start, stop)`` output rows without expanding the layer.

        ``start``/``stop`` are output-row indices in the logical
        ``[out_features, in_features]`` orientation.  Software block sizes may share
        a byte across rows. Output-axis storage is
        sliced on ``block`` boundaries so the packed exponent fields stay
        whole.
        """

        from ...utils.tt_blockfloat_quant import _unpack_codes, recompose_blockfloat

        rows = stop - start
        if getattr(self, "block_axis", "in") == "out":
            if start % self.block or stop % self.block:
                raise ValueError("out-axis weight slices must align to the block size")
            per_byte = 8 // self.bits
            if self.out_features % per_byte or start % per_byte or stop % per_byte:
                # A tied embedding can use a software block narrower than
                # one packed byte. Locate just this tile in the flat stream.
                offsets = torch.arange(self.in_features, device=self.codes.device)[:, None] * self.out_features
                indices = offsets + torch.arange(start, stop, device=self.codes.device)
                words = self.codes.flatten()[indices // per_byte]
                shifts = (indices % per_byte).to(torch.uint8) * self.bits
                codes = (words >> shifts) & ((1 << self.bits) - 1)
                exponents = self.exponents[:, start // self.block : stop // self.block]
                return recompose_blockfloat(codes, exponents, bits=self.bits, block=self.block).T.contiguous().to(dtype)
            bytes_per_row = self.out_features * self.bits // 8
            packed = self.codes.reshape(self.in_features, bytes_per_row)[
                :, start * self.bits // 8 : stop * self.bits // 8
            ]
            codes = _unpack_codes(packed, self.bits, (self.in_features, rows))
            exponents = self.exponents[:, start // self.block : stop // self.block]
            weight = recompose_blockfloat(codes, exponents, bits=self.bits, block=self.block).T.contiguous()
            return weight.to(dtype)

        per_byte = 8 // self.bits
        if self.in_features % per_byte:
            first, skip = divmod(start * self.in_features, per_byte)
            count = rows * self.in_features
            packed = self.codes.flatten()[first:first + packed_code_bytes(skip + count, self.bits)]
            codes = _unpack_codes(packed, self.bits, (1, skip + count))[:, skip:].reshape(rows, self.in_features)
            return recompose_blockfloat(codes, self.exponents[start:stop], bits=self.bits, block=self.block).to(dtype)
        bytes_per_row = self.in_features * self.bits // 8
        packed = self.codes.reshape(self.out_features, bytes_per_row)[start:stop]
        codes = _unpack_codes(packed, self.bits, (rows, self.in_features))
        exponents = self.exponents[start:stop]
        weight = recompose_blockfloat(codes, exponents, bits=self.bits, block=self.block)
        return weight.to(dtype)

    def _weight_tile_rows(self, dtype: torch.dtype) -> int:
        """Output rows whose decoded weight fits the dense fallback budget."""

        row_bytes = self.in_features * dtype.itemsize
        budget_rows = max(1, _DENSE_LINEAR_SCRATCH_BUDGET_BYTES // max(1, row_bytes))
        # Align to the shared-exponent block so output-axis slicing can keep
        # the packed exponent fields whole; cap at a few thousand rows so
        # CPU BLAS keeps a large enough tile to stay efficient.
        block = self.block
        aligned = (budget_rows // block) * block if budget_rows >= block else budget_rows
        if getattr(self, "block_axis", "in") == "out":
            aligned = max(block, aligned)
        return max(1, min(aligned, self.out_features))

    def _dense_linear(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode only for this call and defer rounding until after bias."""
        dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        out_dtype = x.dtype
        shape = x.shape
        flat_x = x.reshape(-1, shape[-1])
        operand = flat_x.to(dtype)
        compute_bias = None if bias is None else bias.to(dtype)
        out = torch.empty((flat_x.shape[0], self.out_features), dtype=out_dtype, device=x.device)
        tile_rows = self._weight_tile_rows(dtype)
        with fp32_epilogue_context(x.device.type):
            for start in range(0, self.out_features, tile_rows):
                stop = min(start + tile_rows, self.out_features)
                weight = self._dequantize_rows(start, stop, dtype)
                tile_bias = None if compute_bias is None else compute_bias[start:stop]
                tile_out = F.linear(operand, weight, tile_bias)
                if x.device.type == "cpu" and dtype == torch.float32:
                    tile_out = recover_nonfinite_cpu_linear(tile_out, operand, weight, tile_bias)
                out[:, start:stop] = tile_out.to(out_dtype)
                # Release the tile before decoding the next one; otherwise the
                # previous weight stays bound while the next is constructed.
                del weight, tile_out, tile_bias
        return out.reshape(*shape[:-1], self.out_features)

    def _kernel_linear(self, x: torch.Tensor, bias: Optional[torch.Tensor] = None):
        """Run the block-float GEMM on this device, or return ``None``.

        The kernel reads the packed codes and exponents directly, so no dense
        weight is built.  That is the whole point of the emulation: on a CUDA
        part a ``bf4_b`` layer then costs what it will cost on Tensix,
        rather than what a dequantise-then-matmul costs.

        Returning ``None`` keeps every other device on the dense path.
        """

        if self.block_axis == "out" and self.block == BLOCKFLOAT_BLOCK and x.device.type == "cuda":
            from ...utils.tt_blockfloat_out_cuda import linear_out_axis

            return linear_out_axis(x, self.codes, self.exponents, self.bits, bias)

        from ...utils import tt_blockfloat_hip

        if self.hip_dispatch(x):
            # Fused unpack + GEMM: the packed weight is read once and expanded
            # only into shared memory, so no dense weight is created here.
            # The binding takes a 2-D activation, so flatten the leading
            # dimensions and restore them afterwards; transformers pass
            # [batch, sequence, hidden] and F.linear accepted that.
            out = tt_blockfloat_hip.linear(
                x.reshape(-1, x.shape[-1]),
                self.codes,
                self.exponents,
                self.bits,
                bias,
            )
            # Restore the caller's leading dimensions, including the 1-D case
            # where there are none and F.linear returns [out_features].
            return out.reshape(*x.shape[:-1], out.shape[-1])

        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return None

        if not self.cuda_dispatch(x):
            return None

        from ...utils import tt_blockfloat_cuda as bf_cuda

        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        out = bf_cuda.linear(
            flat,
            self.codes,
            self.exponents,
            self.bits,
            bias,
            cublas=self.kernel.blockfloat_cublas,
        )
        return out.reshape(*shape[:-1], out.shape[-1])


class TTBlockfloatLinear(_BlockfloatStorage, BaseQuantLinear):
    """Linear over Tenstorrent block-float weights."""

    # `codes`/`exponents` are the payload; `code_shape` is geometry the
    # constructor already derives, so it stays optional.
    CHECKPOINT_REQUIRED_BUFFERS = ("codes", "exponents")

    # CPU, torch 2.16.0.dev20261021+cpu: eager=True, graph_breaks=2,
    # dynamo/aot_eager/inductor all reach it (the breaks are the
    # `lru_cache`-wrapped quantize helpers on the cold path, which dynamo
    # inlines). The native block-float CUDA kernel is a custom op without
    # fake/meta support, so CUDA stays eager; the CPU dense decode is plain
    # tensor math. No CUDA-graph capture: the dequantize path reads
    # `code_shape` with `int()` (host sync).

    TRAITS = frozenset()
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.EAGER,
        compile_level_by_device={"cpu": COMPILE_LEVEL.INDUCTOR},
        compile_eager_reason="static-cache generate() auto-compile stays off: the portable CPU "
            "block-float decode has no measured static-cache win (#4984).",
        backends=(BACKEND.TT_BLOCKFLOAT,),
        methods=(METHOD.TT_BLOCKFLOAT,),
        formats={FORMAT.TT_BLOCKFLOAT: 100},
        bits=(4, 8),
        in_features_divisible_by=(BLOCKFLOAT_BLOCK,),
        out_features_divisible_by=(1,),
        pack_dtypes=(torch.uint8,),
        adapters=(Lora,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU, DEVICE.MPS),
        platforms=(PLATFORM.ALL,),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool,
        backend: BACKEND,
        adapter: Optional[Adapter] = None,
        name: str = None,
        dtype: Optional[torch.dtype] = None,
        block: int = BLOCKFLOAT_BLOCK,
        pack_dtype: torch.dtype = torch.uint8,
        block_axis: str = "in",
        bias_dtype: Optional[torch.dtype] = None,
        checkpoint_payload: Optional[dict] = None,
        **kwargs,
    ):
        if block != BLOCKFLOAT_BLOCK:
            raise NotImplementedError(
                f"{type(self).__name__} stores one exponent per {BLOCKFLOAT_BLOCK} "
                f"values; block={block} is not a hardware format"
            )
        super().__init__(
            bits=bits,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            backend=backend,
            adapter=adapter,
            name=name,
            register_buffers=False,
            dtype=dtype,
            validate_kwargs={
                "pack_dtype": pack_dtype,
                # The storage check below validates N for output-axis blocks.
                "in_features": in_features if block_axis == "in" else None,
            },
            **kwargs,
        )
        self.block = block
        self.pack_dtype = pack_dtype
        self._init_storage(out_features, in_features, bits, block, block_axis, checkpoint_payload)
        if bias:
            # Bias is not quantized, so keep the precision of the checkpoint it
            # came from. The loader passes that dtype explicitly when the saved
            # bias is wider than the weights (issue #5650); otherwise follow the
            # model dtype. Narrowing to float16 here would overflow large finite
            # values and round ordinary ones even for a float32 checkpoint.
            resolved_bias_dtype = (
                bias_dtype
                if isinstance(bias_dtype, torch.dtype)
                else dtype
                if isinstance(dtype, torch.dtype)
                else torch.float16
            )
            self.register_buffer("bias", torch.zeros(out_features, dtype=resolved_bias_dtype))
        else:
            self.bias = None

    def pack(self, linear: nn.Module, scales=None, zeros=None, g_idx=None, **kwargs):
        """Quantise a dense ``linear`` onto the block-float grid."""

        from ...utils import tt_blockfloat_hip
        from ...utils.tt_blockfloat_quant import quantize_blockfloat

        weight = linear.weight.detach().to(torch.float32)
        if self.block_axis == "out":
            self.load_codes_from(quantize_blockfloat(weight.T.contiguous(), self.bits, block=self.block)[0].T)
        elif self.hip_dispatch(weight):
            # Quantise on the GPU: the exponent search and packing stay on the
            # device instead of round-tripping a dense fp32 copy through torch.
            codes, exponents = tt_blockfloat_hip.quantize(weight, self.bits)
            self.set_packed_state(codes, exponents)
        else:
            self.load_codes_from(quantize_blockfloat(weight, self.bits, block=self.block)[0])
        if getattr(linear, "bias", None) is not None:
            # Preserve the source dtype exactly: this buffer is dense state,
            # not a quantized payload, so there is nothing to gain by narrowing.
            self.bias = linear.bias.detach().clone(memory_format=torch.contiguous_format)
        return self

    def load_codes_from(self, grid_weight: torch.Tensor) -> None:
        """Store an already-on-grid ``[out, in]`` weight as packed codes plus exponents."""

        from ...utils.tt_blockfloat_quant import decompose_blockfloat

        weight = grid_weight.detach().to(torch.float32)
        if self.block_axis == "out":
            weight = weight.T.contiguous()
        codes, exponents = decompose_blockfloat(weight, bits=self.bits, block=self.block)
        self.set_quantized_state(codes, exponents)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return self.empty_linear_output(x)

        out_dtype = x.dtype
        # The stored bias is dense state, not a quantized payload, so keep its
        # precision all the way into the epilogue.  Narrowing it to the
        # activation dtype first rounds ordinary values and turns a finite
        # float32 bias into inf in float16, which makes a cancelling result
        # come back as 0.0 or -inf instead of the value the checkpoint
        # describes.
        bias = self.bias
        out = self._kernel_linear(x, bias)
        if out is None:
            out = self._dense_linear(x, bias)

        out = out.to(out_dtype)
        return finish_adapter(x, out, self.adapter)


class TTBlockfloatEmbedding(_BlockfloatStorage, nn.Module):
    """Embedding lookup over block-float weights.

    An embedding is a lookup table, so its cost is bytes rather than arithmetic.
    Storing it as codes keeps it at ``bf8_b`` density instead of a dense
    float16 table: 266.16 MiB against 501.00 MiB for Llama-3.2-1B, measured
    from the shard headers (250.50 MiB codes + 15.66 MiB exponents).
    """

    CHECKPOINT_REQUIRED_BUFFERS = ("codes", "exponents")

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        bits: int = 8,
        block: int = BLOCKFLOAT_BLOCK,
        name: str = None,
        dtype: Optional[torch.dtype] = None,
        block_axis: str = "in",
        checkpoint_payload: Optional[dict] = None,
    ):
        super().__init__()
        self.name = name or type(self).__name__
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # The table owns no float parameter, so it cannot read the activation
        # dtype off itself the way ``TTBlockfloatLinear`` does. A plain attribute
        # would also be frozen at construction -- ``.to()``, ``.float()`` and
        # ``.bfloat16()`` only convert parameters and buffers -- leaving the
        # table emitting bf16 into fp32 linears after a cast. A zero-element
        # non-persistent buffer is converted by ``Module.to``, so the table stays
        # in step without adding a key to the checkpoint.
        output_dtype = dtype if isinstance(dtype, torch.dtype) else torch.float32
        self.register_buffer(
            "_output_dtype_anchor",
            torch.zeros(0, dtype=output_dtype),
            persistent=False,
        )
        # ``_BlockfloatStorage`` reads ``out_features``/``in_features``; for a
        # table the rows are the outputs.
        self.out_features = num_embeddings
        self.in_features = embedding_dim
        self.bits = bits
        self.block = block
        self.pack_dtype = torch.uint8
        self._init_storage(num_embeddings, embedding_dim, bits, block, block_axis, checkpoint_payload)

    @property
    def output_dtype(self) -> torch.dtype:
        """Precision the table dequantizes into; follows ``Module.to``."""

        return self._output_dtype_anchor.dtype

    def _kernel_embedding(self, input_ids: torch.Tensor):
        """Gather-and-dequantise on the block-float kernels, or return ``None``."""

        from ...utils import tt_blockfloat_hip

        if self.hip_dispatch(input_ids):
            # F.embedding accepts int32 or int64; the binding indexes with
            # int64, so widen the narrower width instead of failing.
            if input_ids.dtype == torch.int32:
                input_ids = input_ids.to(torch.int64)
            if input_ids.numel() == 0:
                # An empty batch has null data pointers, which the launcher
                # would reject; F.embedding returned an empty table slice.
                return torch.empty(
                    *input_ids.shape,
                    self.in_features,
                    dtype=self.output_dtype,
                    device=input_ids.device,
                )
            # Dequantise only the gathered rows; the table is never expanded.
            # The output precision follows the module, as the Torch path does.
            return tt_blockfloat_hip.embedding(
                input_ids,
                self.codes,
                self.exponents,
                self.bits,
                self.out_features,
                self.in_features,
                self.output_dtype,
            )

        if self.output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return None

        if not self.cuda_dispatch(input_ids):
            return None

        from ...utils import tt_blockfloat_cuda as bf_cuda

        shape = input_ids.shape
        flat = input_ids.reshape(-1).to(torch.int64)
        out = bf_cuda.embedding(
            flat,
            self.codes,
            self.exponents,
            self.bits,
            self.out_features,
            self.in_features,
            self.output_dtype,
        )
        return out.reshape(*shape, self.in_features)

    def _embedding_row_stride(self) -> Optional[int]:
        """Bytes per stored row, or ``None`` when a row is not byte-aligned.

        The compact gather slices the packed stream at row boundaries, which is
        only exact when one row occupies a whole number of bytes. Every width
        here (2, 4, 8 bits) divides a byte, so the requirement reduces to the
        row's bit length; the default 16-value block satisfies it for every
        realistic geometry, and the whole-table path covers the rest.
        """

        if getattr(self, "block_axis", "in") != "in":
            # ``block_axis="out"`` stores W^T, so a token id selects a column of
            # the packed stream instead of a contiguous row slice.
            return None
        if (self.in_features * self.bits) % 8:
            return None
        return packed_code_bytes(self.in_features, self.bits)

    def _gather_embedding_rows(self, input_ids: torch.Tensor) -> Optional[torch.Tensor]:
        """Decode only the requested rows of the packed table, or ``None``.

        A lookup table is read, not multiplied, so the dense table is never
        built here: the compact code and exponent rows are gathered first and
        decoded afterwards. One token then costs one row of scratch instead of
        the whole vocabulary, and prefill costs its own rows. Past a query
        wider than the table the whole-table decode reads each row once
        instead of repeatedly, so that crossover keeps the dense path.
        """

        from ...utils.tt_blockfloat_quant import _unpack_codes, recompose_blockfloat

        # ``F.embedding`` rejects non-integer ids; without this the cast below
        # would truncate a float query instead of raising.
        if input_ids.dtype not in (torch.int32, torch.int64):
            return None
        out_axis = getattr(self, "block_axis", "in") == "out"
        if out_axis:
            if self.codes.device.type != "cpu" or input_ids.device != self.codes.device or dynamo_is_compiling():
                return None
            if (self.out_features * self.bits) % 8:
                return None
            stride = packed_code_bytes(self.out_features, self.bits)
        else:
            stride = self._embedding_row_stride()
            if stride is None:
                return None
        flat = input_ids.reshape(-1)
        if flat.numel() > self.out_features:
            return None
        # An out-of-range id must keep ``F.embedding``'s IndexError. Declining
        # here hands the query to the whole-table path, which raises it, rather
        # than letting ``index_select`` wrap a negative id or depend on its own
        # bounds check matching across Torch versions.
        if int(flat.min()) < 0 or int(flat.max()) >= self.out_features:
            return None
        index = flat.to(torch.int64)
        if out_axis:
            per_byte = 8 // self.bits
            words = self.codes.reshape(self.in_features, stride).index_select(1, index // per_byte)
            shifts = (index % per_byte).to(torch.uint8) * self.bits
            codes = (words >> shifts) & ((1 << self.bits) - 1)
            exponents = self.exponents.index_select(1, index // self.block)
            # Each gathered column now has one exponent for each code.
            rows = recompose_blockfloat(codes, exponents, bits=self.bits, block=1).T.contiguous()
        else:
            packed = self.codes.reshape(self.out_features, stride).index_select(0, index)
            codes = _unpack_codes(packed, self.bits, (index.numel(), self.in_features))
            exponents = self.exponents.index_select(0, index)
            rows = recompose_blockfloat(codes, exponents, bits=self.bits, block=self.block)
        return rows.reshape(*input_ids.shape, self.in_features).to(self.output_dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.numel() == 0:
            # An empty gather still has a shape and a dtype to preserve; the
            # table's own precision, and a zero-block launch is an error.
            return torch.empty(
                *input_ids.shape,
                self.in_features,
                dtype=self.output_dtype,
                device=input_ids.device,
            )
        kernel = self._kernel_embedding(input_ids)
        if kernel is not None:
            return kernel
        gathered = self._gather_embedding_rows(input_ids)
        if gathered is not None:
            return gathered
        weight = self.dequantize(dtype=self.output_dtype)
        return F.embedding(input_ids, weight)


class TTBlockfloatTiedHead(nn.Module):
    """Output projection that shares an embedding's codes instead of copying them.

    When ``tie_word_embeddings`` is set the head is the same matrix as the
    embedding. Keeping a second dense copy would defeat the point of storing the
    embedding as codes, so this reads the embedding's storage.

    The embedding is held in a list rather than as an attribute so it is not
    registered a second time: a submodule reference would duplicate every
    ``.codes`` key in the state dict.
    """

    def __init__(self, embedding: TTBlockfloatEmbedding, name: str = None):
        super().__init__()
        self.name = name or type(self).__name__
        self._embedding = [embedding]

    @property
    def embedding(self) -> TTBlockfloatEmbedding:
        return self._embedding[0]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.numel() == 0:
            return torch.empty(
                *hidden_states.shape[:-1],
                self.embedding.out_features,
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
        embedding = self.embedding
        kernel = embedding._kernel_linear(hidden_states)
        if kernel is not None:
            return kernel
        return embedding._dense_linear(hidden_states).to(hidden_states.dtype)

    def tie_weights(self) -> None:
        """No-op: the tie is the shared storage, not a parameter copy."""

        return None


def output_head_path(model: nn.Module) -> Optional[str]:
    """Return the registered path of the model's output projection.

    BioGPT and GPT-NeoX Japanese expose their head through a read-only
    ``lm_head`` property that aliases ``output_projection`` / ``embed_out``.
    Writing to ``model.lm_head`` would register a shadowed module and leave the
    real head in use, so resolve the registered module returned by
    ``get_output_embeddings()`` (or the ``lm_head`` property) instead.
    """

    getter = getattr(model, "get_output_embeddings", None)
    head = getter() if callable(getter) else None
    if not isinstance(head, nn.Module):
        head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Module):
        return None
    return next((name for name, module in model.named_modules() if module is head), None)


def _output_head_is_tied(model: nn.Module, head_path: Optional[str] = None) -> bool:
    config = getattr(model, "config", None)
    if config is None or not bool(getattr(config, "tie_word_embeddings", False)):
        return False
    head_path = head_path or output_head_path(model)
    if head_path is None:
        return False
    from ...utils.tied_weights import lm_head_is_tied

    verdict = lm_head_is_tied(model, head_path)
    return True if verdict is None else bool(verdict)


def tied_output_head_weight_names(model: nn.Module) -> set[str]:
    """State-dict weight keys that duplicate a tied input embedding."""

    if not _output_head_is_tied(model):
        return set()
    head_path = output_head_path(model)
    return {f"{head_path}.weight"} if head_path is not None else set()


def swap_blockfloat_modules(
    model: nn.Module,
    *,
    bits_per_layer: Optional[dict] = None,
    default_bits: int = 4,
    embed_bits: int = 8,
    block: int = BLOCKFLOAT_BLOCK,
    quantized_prefixes: Optional[list] = None,
    block_axis: str = "in",
    bias_dtypes: Optional[dict] = None,
    checkpoint_state: Optional[dict] = None,
) -> dict:
    """Replace quantized modules on an already-built model with block-float ones.

    A module is quantized if its name is in ``quantized_prefixes`` or in
    ``bits_per_layer``. Returns ``{prefix: [out_features, in_features]}`` for
    everything swapped. Used by the library loader and by the modeling file the
    checkpoint ships, so both produce the same object graph.

    ``bias_dtypes`` maps a prefix to the dtype its checkpoint stores the bias
    in. A checkpoint may keep a float32 bias alongside bfloat16 weights, and
    sizing the fresh bias buffer at the weight dtype would narrow it during
    ``load_state_dict`` (issue #5650). The activation dtype is unaffected.
    When supplied, ``checkpoint_state`` lets compatible packed storage
    become the fresh module's backing buffers.
    """

    bits_per_layer = dict(bits_per_layer or {})
    bias_dtypes = dict(bias_dtypes or {})
    targets = list(quantized_prefixes or bits_per_layer)

    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    get_input_embeddings = getattr(model, "get_input_embeddings", None)
    input_embedding = get_input_embeddings() if tied and callable(get_input_embeddings) else None
    packed_input_embedding = None
    restored = {}
    for prefix in targets:
        try:
            module = model.get_submodule(prefix)
        except AttributeError:
            continue
        bits = int(bits_per_layer.get(prefix, default_bits))
        parent_name, _, attr = prefix.rpartition(".")
        checkpoint_payload = None
        if checkpoint_state is not None:
            checkpoint_payload = {
                name: checkpoint_state.get(f"{prefix}.{name}") for name in ("codes", "exponents", "code_shape")
            }

        if isinstance(module, nn.Embedding):
            replacement = TTBlockfloatEmbedding(
                num_embeddings=int(module.num_embeddings),
                embedding_dim=int(module.embedding_dim),
                bits=bits,
                block=block,
                name=prefix,
                # Follow the precision the model was built at, so the table does
                # not upcast the rest of the forward to float32.
                dtype=module.weight.dtype,
                block_axis=block_axis,
                checkpoint_payload=checkpoint_payload,
            )
        elif isinstance(module, nn.Linear):
            replacement = TTBlockfloatLinear(
                bits=bits,
                in_features=int(module.in_features),
                out_features=int(module.out_features),
                bias=module.bias is not None,
                backend=BACKEND.TT_BLOCKFLOAT,
                adapter=None,
                name=prefix,
                # Follow the precision the model was built at; the source bias
                # is dense state and must not be narrowed on the way in.
                dtype=module.weight.dtype,
                block=block,
                block_axis=block_axis,
                bias_dtype=bias_dtypes.get(prefix),
                checkpoint_payload=checkpoint_payload,
            )
        else:
            continue

        if parent_name:
            setattr(model.get_submodule(parent_name), attr, replacement)
        else:
            setattr(model, attr, replacement)
        if isinstance(replacement, TTBlockfloatEmbedding) and module is input_embedding:
            packed_input_embedding = replacement
        restored[prefix] = [int(replacement.out_features), int(replacement.in_features)]

    # A tied head must follow the embedding it shares, or it keeps a stale dense
    # copy of the table. Install it at the registered output-head path rather
    # than assuming ``model.lm_head`` is a writable attribute: BioGPT and
    # GPT-NeoX Japanese expose their head through a read-only ``lm_head``
    # property, so assigning ``model.lm_head`` would only add a shadowed module.
    head_path = output_head_path(model) if packed_input_embedding is not None else None
    if head_path is not None and _output_head_is_tied(model, head_path):
        head = model.get_submodule(head_path)
        if head is not input_embedding and head is not packed_input_embedding:
            parent_name, _, attr = head_path.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, TTBlockfloatTiedHead(packed_input_embedding, name=head_path))

    return restored


__all__ = [
    "BLOCKFLOAT_BLOCK",
    "BLOCK_AXES",
    "TTBlockfloatEmbedding",
    "TTBlockfloatLinear",
    "TTBlockfloatTiedHead",
    "output_head_path",
    "packed_code_bytes",
    "stored_shape",
    "swap_blockfloat_modules",
    "tied_output_head_weight_names",
]
