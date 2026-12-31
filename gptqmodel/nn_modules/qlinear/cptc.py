# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.cptc import (
    CPTC_CODEBOOK_BF16,
    CPTC_CODEBOOK_E2M5,
    CPTC_CODEBOOK_INSTREAM,
    CPTCSpec,
    decode_codebook,
    decode_weight,
    quantize_weight,
    validate_codebook_format,
)
from ...quantization.cptc_parity import decode_scale_codes, packed_scale_codes
from ...quantization.cptc_yaqa import (
    TILE_COLUMNS,
    _hadamard_owned,
    hadamard,
    quantize_calibrated_weight,
    rotate_matrix,
    validate_tile_shape,
)
from ...quantization.nf12 import weight_to_matrix
from ...utils.arch import cuda_capability
from ...utils.backend import BACKEND
from ...utils.cptc import native_ops
from ...utils.torch import as_torch_device
from . import COMPILE_LEVEL, WeightOnlyQuantLinear
from ._adapter_output import finish_adapter
from ._checkpoint_layout import CPTC_BIAS_DTYPES, cptc_tensor_rules
from ._numerics import linear_wide_bias, tensor_device_context


class CPTCPackJob(NamedTuple):
    """Picklable description of one CPTC encode (process-pool payload)."""

    weight: torch.Tensor
    spec: CPTCSpec
    sketch: object
    device: str
    seed: int
    name: str
    codebook_format: str
    yaqa: bool
    storage_device: str


class CPTCPackResult(NamedTuple):
    """Encoded CPTC payload, independent of the owning module."""

    packed: torch.Tensor
    table: torch.Tensor
    coeffs: torch.Tensor
    scale: Optional[torch.Tensor]
    signs: Tuple[torch.Tensor, ...] = ()


def _repair_nonfinite_torch(output, x, weight, bias):
    """Recompute only nonfinite entries in FP64 for a dense fallback tile."""
    flat_out = output.reshape(-1, output.shape[-1])
    bad = ~torch.isfinite(flat_out)
    if not bool(bad.any()):
        return output
    bad_rows = bad.any(dim=1)
    flat_x = x.reshape(-1, x.shape[-1])
    reference = flat_x[bad_rows].double() @ weight.double().T
    if bias is not None:
        reference = reference + bias.to(device=reference.device, dtype=torch.float64)
    reference = reference.to(flat_out.dtype)
    repaired = flat_out.clone()
    repaired[bad_rows] = torch.where(bad[bad_rows], reference, flat_out[bad_rows])
    return repaired.reshape(output.shape)


def _mma_narrowing_is_safe(activations, mma_input, dtype, *, chunk_values: int = 1 << 21) -> bool:
    """Check the YAQA narrow-to-MMA guard in bounded activation chunks.

    The unbounded expression materializes FP32 copies of both ``abs`` and the
    cast-back comparison beside the full activation and its narrowed copy.
    Rows are independent, so chunking keeps the same boolean result while
    bounding the transient masks.
    """

    tiny = torch.finfo(dtype).tiny
    width = activations.shape[-1]
    flat_activations = activations.reshape(-1, width)
    flat_narrowed = mma_input.reshape(-1, width)
    rows = flat_activations.shape[0]
    chunk_rows = max(1, chunk_values // width)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        source = flat_activations[start:stop]
        narrowed = flat_narrowed[start:stop]
        if not bool(torch.isfinite(narrowed).all()):
            return False
        inexact_subnormal = (source.abs() < tiny) & (narrowed.float() != source)
        if bool(inexact_subnormal.any()):
            return False
    return True


def encode_cptc_pack(job: CPTCPackJob) -> CPTCPackResult:
    """Encode one CPTC weight; the process-pool entry point.

    Deliberately module-level and free of any model/module state so ``spawn``
    workers can run it from a pickled job alone.
    """

    if job.yaqa:
        if job.sketch is None:
            raise ValueError("CPTC YAQA packing requires a two-sided Hessian sketch")
        packed, table, coeffs, scale, *signs = quantize_calibrated_weight(
            job.weight,
            job.spec,
            job.sketch,
            device=job.device,
            seed=job.seed,
            name=job.name,
            codebook_format=job.codebook_format,
        )
        return CPTCPackResult(packed, table, coeffs, scale, tuple(signs))
    # Allocate regular checkpoint tensors so registration can reuse their
    # storage when the caller is inside an inference-mode scope.
    with torch.inference_mode(False):
        packed, table, coeffs, scale = quantize_weight(
            job.weight,
            job.spec,
            device=job.device,
            storage_device=job.storage_device,
            codebook_format=job.codebook_format,
        )
    return CPTCPackResult(packed, table, coeffs, scale, ())


class CPTCLinear(WeightOnlyQuantLinear):
    """Linear layer over packed tail-biting CPTC blocks."""

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32

    QUANT_TYPE = "cptc"
    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.CPTC,),
        methods=(METHOD.CPTC,),
        formats={FORMAT.CPTC: 100},
        bits=(1, 2, 3, 4, 5, 6),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int8, torch.int16, torch.int32, torch.int64),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        compile_level=COMPILE_LEVEL.EAGER,
    )
    CHECKPOINT_REQUIRED_BUFFERS = ("cptc_packed", "cptc_table", "cptc_coeffs", "cptc_scale_bits")
    YAQA_BUFFERS = ("cptc_input_signs", "cptc_output_signs")
    MODEL_DTYPE_BUFFERS = ()
    CHECKPOINT_EXACT_DTYPE_BUFFERS = ("bias",)

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return cptc_tensor_rules(module_config)

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        *,
        backend: BACKEND = BACKEND.CPTC,
        adapter=None,
        register_buffers: bool = True,
        pack_dtype: torch.dtype = torch.int32,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = True,
        trellis_depth: int = 16,
        table_q: int = 6,
        codebook_format: str = CPTC_CODEBOOK_E2M5,
        block_size: int = 128,
        yaqa: bool = False,
        yaqa_seed: int = 0,
        dtype: torch.dtype | None = None,
        bias_dtype: torch.dtype | None = None,
        **kwargs,
    ):
        if group_size != -1 or desc_act or not sym:
            raise ValueError("CPTC requires group_size=-1, desc_act=False and sym=True")
        if in_features < 1 or out_features < 1:
            raise ValueError("CPTC requires positive in_features and out_features")
        effective_bias_dtype = bias_dtype or dtype or torch.float32
        if bias_dtype is not None and bias_dtype not in CPTC_BIAS_DTYPES:
            raise ValueError(
                f"CPTCLinear: unsupported bias dtype {bias_dtype}; "
                "expected float16, bfloat16 or float32"
            )
        if bias and effective_bias_dtype not in CPTC_BIAS_DTYPES:
            raise ValueError(
                f"CPTCLinear: unsupported bias dtype {effective_bias_dtype}; "
                "expected float16, bfloat16 or float32"
            )
        super().__init__(
            bits=bits, in_features=in_features, out_features=out_features, bias=bias,
            backend=backend, adapter=adapter, register_buffers=False, pack_dtype=pack_dtype,
            dtype=dtype, bias_dtype=effective_bias_dtype, **kwargs,
        )
        self.spec = CPTCSpec(bits, trellis_depth, table_q, block_size)
        validate_codebook_format(codebook_format)
        self.codebook_format = codebook_format
        self._fp16_table_exact = codebook_format == CPTC_CODEBOOK_E2M5
        self.yaqa = yaqa
        self.yaqa_seed = yaqa_seed
        self.tile_rows = validate_tile_shape(in_features, out_features, block_size) if yaqa else 1
        self.bias = None
        if register_buffers:
            for name, (shape, storage_dtype) in self._payload_layout().items():
                self.register_buffer(name, torch.zeros(shape, dtype=storage_dtype))
            if bias:
                del self.bias
                self.register_buffer("bias", torch.zeros(out_features, dtype=self.bias_dtype))

    def _payload_layout(self):
        if self.yaqa:
            shape = (self.out_features // self.tile_rows, self.in_features // TILE_COLUMNS)
        else:
            shape = (self.out_features, self.spec.blocks(self.in_features))
        layout = {
            "cptc_packed": ((*shape, self.spec.block_bytes), torch.uint8),
            "cptc_table": ((self.spec.table_size,),
                           torch.int16 if self.codebook_format == CPTC_CODEBOOK_BF16 else torch.uint8),
            "cptc_coeffs": ((2,), torch.int32),
        }
        if self.codebook_format == CPTC_CODEBOOK_E2M5:
            layout["cptc_scale_bits"] = (shape, torch.int32)
        elif self.codebook_format == CPTC_CODEBOOK_INSTREAM:
            layout["cptc_scale_anchor_bits"] = ((), torch.int32)
        if self.yaqa:
            layout[self.YAQA_BUFFERS[0]] = ((self.in_features,), torch.int8)
            layout[self.YAQA_BUFFERS[1]] = ((self.out_features,), torch.int8)
        return layout

    def checkpoint_required_buffers(self):
        return tuple(self._payload_layout())

    def post_init(self):
        for name, (shape, dtype) in self._payload_layout().items():
            tensor = self._buffers.get(name)
            if tensor is None or tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
                raise ValueError(f"CPTCLinear `{self.name}` requires contiguous `{name}` with shape {shape} and {dtype}")
        self._validate_loaded_state()
        super().post_init()

    def _validate_bias_dtype(self, bias) -> None:
        if bias is not None and bias.dtype not in CPTC_BIAS_DTYPES:
            raise ValueError(
                f"CPTCLinear `{self.name}`: unsupported bias dtype {bias.dtype}; "
                "expected float16, bfloat16 or float32"
            )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        bias = state_dict.get(prefix + "bias") if state_dict is not None else None
        if isinstance(bias, torch.Tensor):
            self._validate_bias_dtype(bias)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def _validate_loaded_state(self) -> None:
        bias = getattr(self, "bias", None)
        self._validate_bias_dtype(bias)
        if bias is not None and bias.device.type != "meta":
            if not bool(torch.isfinite(bias).all()):
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: bias contains non-finite values."
                )
        if self.codebook_format == CPTC_CODEBOOK_E2M5:
            scales = self.cptc_scale_bits.view(torch.float32)
            valid = torch.isfinite(scales) & (scales >= 0)
            if not bool(valid.all()):
                index = tuple(int(value) for value in (~valid).nonzero()[0].tolist())
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: buffer `cptc_scale_bits` must contain "
                    f"finite non-negative scales (first invalid at {index})."
                )
            scale_max = scales.amax()
        elif self.codebook_format == CPTC_CODEBOOK_INSTREAM:
            anchor = self.cptc_scale_anchor_bits.view(torch.float32)
            if not bool(torch.isfinite(anchor) & (anchor > 0) & (anchor <= torch.finfo(torch.float32).max / 128)):
                raise ValueError(f"CPTCLinear `{self.name}` requires a positive, finite in-stream scale anchor in range")
            decoded_scales = decode_scale_codes(
                packed_scale_codes(self.cptc_packed, self.bits), anchor
            )
            if not bool(torch.isfinite(decoded_scales).all()):
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: decoded scale codes are non-finite."
                )
            scale_max = decoded_scales.amax()
        else:
            scale_max = None
        table = decode_codebook(self.cptc_table)
        if not bool(torch.isfinite(table).all()):
            index = int((~torch.isfinite(table)).nonzero()[0].item())
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: buffer `cptc_table` contains the "
                f"non-finite codebook entry at index {index}."
            )
        self._fp16_table_exact = torch.equal(table, table.half().float())
        expected = self.spec.coefficients()
        actual = tuple(int(value) for value in self.cptc_coeffs.tolist())
        if actual != expected:
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: buffer `cptc_coeffs` must be "
                f"{expected}, got {actual}."
            )
        if scale_max is not None and not bool(torch.isfinite(table.abs().amax() * scale_max)):
            # The largest table entry need not occur in the block with the largest scale.
            rows = max(1, (1 << 20) // (self.in_features * self.tile_rows)) * self.tile_rows
            for start in range(0, self.out_features, rows):
                end = min(start + rows, self.out_features)
                decoded = self._decode_rows(start, end, self.cptc_packed.device, ops=None)
                if not bool(torch.isfinite(decoded).all()):
                    raise ValueError(
                        f"{type(self).__name__} `{self.name}`: decoded weights exceed the finite FP32 range."
                    )
        if self.yaqa:
            for name in self.YAQA_BUFFERS:
                signs = getattr(self, name)
                invalid = (signs != 1) & (signs != -1)
                if bool(invalid.any()):
                    index = int(invalid.nonzero()[0].item())
                    raise ValueError(
                        f"{type(self).__name__} `{self.name}`: buffer `{name}` must contain "
                        f"only +1/-1 values (first invalid at index {index})."
                    )

    def _weight_to_matrix(self, linear):
        return weight_to_matrix(linear)

    def pack(self, linear, scales=None, zeros=None, g_idx=None, **kwargs):
        self.pack_original(linear, scales, zeros, g_idx, **kwargs)

    def pack_job(self, weight, *, device, sketch=None) -> CPTCPackJob:
        """Describe this module's encode so it can run in a worker process."""

        weight = weight.detach()
        if weight.is_inference():
            # Inference tensors reject in-place updates outside inference mode,
            # which is where the worker process runs; hand it an ordinary copy.
            with torch.inference_mode(False):
                weight = weight.clone()
        target = self.runtime_device() or weight.device
        return CPTCPackJob(
            weight=weight,
            spec=self.spec,
            sketch=sketch,
            device=str(as_torch_device(device)),
            seed=self.yaqa_seed,
            name=self.name or "",
            codebook_format=self.codebook_format,
            yaqa=self.yaqa,
            storage_device=str(target),
        )

    @torch.no_grad()
    def pack_original(self, linear, scales=None, zeros=None, g_idx=None, *, smooth=None, device=None, sketch=None):
        if any(value is not None for value in (scales, zeros, g_idx, smooth)):
            raise ValueError("CPTC packs original weights and does not use external scales, zeros, indices or smoothing")
        self._validate_bias_dtype(getattr(linear, "bias", None))
        weight = self._weight_to_matrix(linear)
        if weight.shape != (self.out_features, self.in_features):
            raise ValueError(f"CPTCLinear `{self.name}` cannot pack weight shape {tuple(weight.shape)}")
        device = weight.device if device is None else as_torch_device(device)
        self.install_pack_tensors(encode_cptc_pack(self.pack_job(weight, device=device, sketch=sketch)), linear)

    @torch.no_grad()
    def install_pack_tensors(self, result: CPTCPackResult, linear) -> None:
        """Register an already-encoded payload as this module's checkpoint buffers.

        Split from :meth:`pack_original` so the encode can run in a worker
        process (see :func:`encode_cptc_pack`) while buffer registration and
        module installation stay in the quantizing process.
        """

        self._validate_bias_dtype(getattr(linear, "bias", None))
        weight = getattr(linear, "weight", None)
        source = weight.device if isinstance(weight, torch.Tensor) else torch.device("cpu")
        target = self.runtime_device() or source
        if target.type == "meta":
            target = source
        packed, table, coeffs, scale, signs = result
        # Direct-pack may be called inside the looper's inference_mode scope.
        # Keep checkpoint buffers usable by ordinary state_dict and move APIs.
        with torch.inference_mode(False):
            scales = () if scale is None else (scale.view(torch.int32),)
            tensors = (packed, table, coeffs, *scales, *signs)
            for name, tensor in zip(self.checkpoint_required_buffers(), tensors, strict=True):
                # Pool results use CPU IPC storage. A CPU kernel must own
                # its checkpoint buffers independently of the worker pool.
                shared_cpu = target.type == tensor.device.type == "cpu" and tensor.is_shared()
                value = tensor.to(target, copy=tensor.is_inference() or shared_cpu).contiguous()
                self.register_buffer(name, value)
            if self.codebook_format == CPTC_CODEBOOK_BF16:
                values = decode_codebook(self.cptc_table)
                self._fp16_table_exact = torch.equal(values, values.half().float())
            bias = getattr(linear, "bias", None)
            if bias is not None:
                if "bias" not in self._buffers:
                    del self.bias
                self.register_buffer("bias", bias.detach().to(target, copy=True).contiguous())
            else:
                self.bias = None

    def _decode_rows(self, start, end, device, ops):
        tiles = slice(start // self.tile_rows, end // self.tile_rows)
        packed = self.cptc_packed[tiles].to(device)
        table = self.cptc_table.to(device)
        coefficients = self.cptc_coeffs.to(device)
        if self.codebook_format == CPTC_CODEBOOK_INSTREAM:
            anchor = self.cptc_scale_anchor_bits.to(device).view(torch.float32)
            scales = decode_scale_codes(packed_scale_codes(packed, self.bits), anchor)
        else:
            scales = self._scale_values(tiles)
            if scales is not None:
                scales = scales.to(device)
        if ops is not None:
            return ops.decode(
                packed, table, coefficients, scales, self.bits, self.spec.trellis_depth,
                self.spec.shift, self.in_features, self.tile_rows,
            )
        if not self.yaqa:
            return decode_weight(packed, table, coefficients, scales, self.spec, self.in_features)
        n, k, _ = packed.shape
        decoded = decode_weight(packed, table, coefficients, scales, self.spec, k * self.spec.block_size)
        return decoded.reshape(n, k, self.tile_rows, TILE_COLUMNS).transpose(1, 2).reshape(end - start, self.in_features)

    def _scale_values(self, tiles=slice(None)):
        if self.codebook_format == CPTC_CODEBOOK_E2M5:
            return self.cptc_scale_bits[tiles].view(torch.float32)
        return None

    def _repair_scales(self):
        if self.codebook_format == CPTC_CODEBOOK_INSTREAM:
            anchor = self.cptc_scale_anchor_bits.view(torch.float32)
            return decode_scale_codes(packed_scale_codes(self.cptc_packed, self.bits), anchor)
        return self._scale_values()

    @torch.no_grad()
    def dequantize_weight(self, *, device=None, dtype=torch.float32):
        """Return a dense [out_features, in_features] matrix for explicit export."""
        target = self.cptc_packed.device if device is None else as_torch_device(device)
        weight = self._decode_rows(0, self.out_features, target, native_ops(target))
        if self.yaqa:
            weight = rotate_matrix(weight, self.cptc_input_signs.to(target),
                                   self.cptc_output_signs.to(target), inverse=True)
        return weight.to(dtype=dtype)

    def dequantize(self, *, dtype=torch.float32):
        return self.dequantize_weight(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = self.input_rows(x)
        if x.shape[-1] != self.in_features:
            raise ValueError(f"CPTCLinear expected {self.in_features} input features, got {x.shape[-1]}")
        self._validate_bias_dtype(getattr(self, "bias", None))
        if rows == 0:
            return self.empty_linear_output(x)
        if x.dtype not in self.CONSTRAINTS.dtypes:
            raise TypeError(f"CPTCLinear does not support input dtype {x.dtype}")
        if self.yaqa:
            signs = self.cptc_input_signs.to(x.device)
            activations = torch.empty(x.shape, dtype=torch.float32, device=x.device)
            activations.copy_(x)
            if torch.is_grad_enabled() and (x.requires_grad or signs.requires_grad):
                activations = hadamard(activations * signs)
            else:
                # Fold the sign multiply into the owned FP32 copy before the
                # butterfly instead of materializing a second full activation.
                activations.mul_(signs)
                activations = _hadamard_owned(activations)
            del signs
        else:
            activations = x
        bias = None if self.yaqa else self.bias
        ops = native_ops(x.device)
        use_mma = (ops is not None and self.cptc_packed.device == x.device
                   and self.codebook_format != CPTC_CODEBOOK_INSTREAM
                   and x.dtype in (torch.float16, torch.bfloat16)
                   and (x.dtype == torch.bfloat16 or self._fp16_table_exact)
                   and not (torch.is_grad_enabled() and x.requires_grad))
        if use_mma and rows > 16:
            # Ada's third 8-row tile wins against tiled decode for these BF16 projections.
            use_mma = (
                        rows == 17 and not self.yaqa and x.dtype == torch.bfloat16
                        and self.codebook_format == CPTC_CODEBOOK_BF16
                        and self.bits == 4 and self.spec.trellis_depth == 16
                        and self.spec.block_size == 128 and self.spec.table_q == 6
                        and self.in_features == 4096 and self.out_features in (4096, 11008)
                        and cuda_capability(x.device) == (8, 9)
            )
        mma_input = None
        if use_mma and self.yaqa:
            # Narrowing can overflow or round a tiny rotation by a large
            # fraction, even when the narrowed value stays nonzero. Captured
            # or compiled calls use wide decode without a device scalar check.
            if torch.compiler.is_compiling():
                use_mma = False
            else:
                with tensor_device_context(x):
                    use_mma = not torch.cuda.is_current_stream_capturing()
                    if use_mma:
                        mma_input = activations.to(x.dtype)
                        use_mma = _mma_narrowing_is_safe(activations, mma_input, x.dtype)
                        if not use_mma:
                            mma_input = None
        if use_mma:
            if mma_input is None:
                mma_input = activations.to(x.dtype)
            mma_input = mma_input.reshape(rows, self.in_features).contiguous()
            if self.yaqa:
                # ``mma_input`` is the only activation the MMA and repair
                # kernels read; release the wider rotated tensor before them.
                del activations
            output = ops.mma(
                mma_input, self.cptc_packed, self.cptc_table,
                self.cptc_coeffs, self._scale_values(), self.bits,
                self.spec.trellis_depth, self.spec.shift, self.tile_rows,
            )
            bias32 = None if bias is None else bias.to(device=x.device, dtype=torch.float32).contiguous()
            if bias is not None:
                output = output + bias32
            output = ops.repair(
                output.contiguous(), mma_input, self.cptc_packed, self.cptc_table,
                self.cptc_coeffs, self._repair_scales(), bias32, self.bits,
                self.spec.trellis_depth, self.spec.shift, self.tile_rows,
            )
            output = output.reshape(*x.shape[:-1], self.out_features)
        else:
            # Process the out_features axis in tiles so even a wide prefill
            # only holds a bounded dense FP32 weight scratch tile at a time.
            tile_values = (1 << 22) if ops is not None else (1 << 18)
            tile_rows = max(1, tile_values // (self.in_features * self.tile_rows)) * self.tile_rows
            native_repair = (
                ops is not None
                and self.cptc_packed.device == x.device
                and not (torch.is_grad_enabled() and x.requires_grad)
            )
            track_grad = torch.is_grad_enabled() and (
                x.requires_grad or (bias is not None and bias.requires_grad)
            )
            # YAQA rotations already run the output at FP32. When the visible
            # output is larger than one decoded weight tile, write every tile
            # straight into one buffer instead of retaining every tile and a
            # concatenated copy. Smaller outputs keep the tiled list: the
            # preallocated buffer would overlap the weight-tile peak. Non-YAQA
            # keeps the original list because its dtype matches the output.
            staged = (
                None
                if (
                    track_grad
                    or not self.yaqa
                    or self.out_features <= tile_rows
                    or rows * self.out_features <= tile_rows * self.in_features
                )
                else activations.new_empty((*x.shape[:-1], self.out_features))
            )
            tiles = []
            for start in range(0, self.out_features, tile_rows):
                end = min(start + tile_rows, self.out_features)
                weight = self._decode_rows(start, end, x.device, ops)
                tile_bias = bias[start:end] if bias is not None else None
                tile = linear_wide_bias(activations, weight, tile_bias)
                if not native_repair:
                    tile = _repair_nonfinite_torch(tile, activations, weight, tile_bias)
                if staged is not None:
                    staged[..., start:end].copy_(tile)
                    del tile
                else:
                    tiles.append(tile)
                del weight
            output = staged if staged is not None else (
                tiles[0] if len(tiles) == 1 else torch.cat(tiles, dim=-1)
            )
            del tiles, staged
            if native_repair:
                bias32 = None if bias is None else bias.to(device=x.device, dtype=torch.float32).contiguous()
                flat_input = activations.reshape(rows, self.in_features).contiguous()
                flat_output = output.contiguous().reshape(rows, self.out_features)
                output = ops.repair(
                    flat_output, flat_input, self.cptc_packed, self.cptc_table,
                    self.cptc_coeffs, self._repair_scales(), bias32, self.bits,
                    self.spec.trellis_depth, self.spec.shift, self.tile_rows,
                ).reshape(*x.shape[:-1], self.out_features)
                del flat_input, flat_output
        if self.yaqa:
            signs = self.cptc_output_signs.to(x.device)
            if torch.is_grad_enabled() and (output.requires_grad or signs.requires_grad):
                output = hadamard(output.float(), transpose=True) * signs
                if self.bias is not None:
                    output = output + self.bias.float().to(x.device)
            else:
                output = _hadamard_owned(output.float())
                output.mul_(signs)
                if self.bias is not None:
                    output.add_(self.bias.float().to(x.device))
            del signs
        output = output.to(x.dtype)
        return finish_adapter(x, output, self.adapter)

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, "
            f"bits={self.bits}, depth={self.spec.trellis_depth}, table_q={self.spec.table_q}, "
            f"block_size={self.spec.block_size}, codebook_format={self.codebook_format}"
        )
