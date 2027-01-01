# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MDBF v1 Torch inference. Layout and dispatch contract in docs/onecompression-ptq.md."""

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints
from gptqmodel.quantization.config import OffloadConfig
from gptqmodel_torch.conv1d import Conv1D

from ...models._const import DEVICE, PLATFORM
from ...quantization.config import FORMAT, METHOD, MDBFConfig
from ...quantization.mdbf import encode_mdbf, mdbf_rank, mdbf_shapes
from ...utils.backend import BACKEND
from ...utils.p2p import safe_move_to
from ...utils.torch import as_torch_device
from . import WeightOnlyQuantLinear, empty_linear_output
from ._checkpoint_layout import TensorRule
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


_DECODE_CHUNK_BYTES = 16 * 1024 * 1024
_DECODE_CHUNK_MAX_ROWS = 1024


def _decode_factor(signs, row_envelopes, rank_envelopes):
    """Decode one factor while bounding the sign-mask scratch.

    ``decode_factor`` materializes the full ``[rows, rank]`` sign mask, its
    float copy, and the signed amplitude product together.  Here the amplitude
    is computed once in its final buffer, then sign bits are unpacked and
    applied in bounded row chunks.  The result is bitwise identical to
    ``decode_factor``.
    """

    rows, rank = row_envelopes.shape[0], rank_envelopes.shape[0]
    amplitude = row_envelopes.float() @ rank_envelopes.float().T
    if rows == 0 or rank == 0:
        return amplitude

    chunk_rows = min(
        _DECODE_CHUNK_MAX_ROWS,
        max(1, _DECODE_CHUNK_BYTES // (rank * 4)),
    )
    shifts = torch.arange(8, dtype=torch.uint8, device=signs.device)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        start_bit = start * rank
        stop_bit = stop * rank
        packed = signs[start_bit // 8 : (stop_bit + 7) // 8]
        bits = ((packed[:, None] >> shifts) & 1).flatten()
        offset = start_bit % 8
        negative = bits[offset : offset + (stop - start) * rank].view(stop - start, rank)
        sign = negative.float()
        sign.mul_(-2.0).add_(1.0)
        amplitude[start:stop].mul_(sign)
        # Drop the sign tile and both views of its mask before unpacking the next chunk.
        del sign, negative, bits
    return amplitude


class MDBFLinear(WeightOnlyQuantLinear):
    """Run each double-binary path as two eager GEMMs with local unpacking."""

    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.MDBF_TORCH,),
        methods=(METHOD.MDBF,),
        formats={FORMAT.MDBF: 100},
        bits=(1,),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="MDBF v1 uses eager factor reconstruction.",
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.MPS),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        adapters=(),
    )

    QUANT_TYPE = "mdbf"
    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "mdbf_u_signs", "mdbf_v_signs", "mdbf_u_row", "mdbf_u_rank", "mdbf_v_row", "mdbf_v_rank", "bias",
    )
    CHECKPOINT_REQUIRED_BUFFERS = CHECKPOINT_EXACT_DTYPE_BUFFERS

    def __init__(
        self, bits, in_features, out_features, bias=False, *, adapter=None,
        register_buffers=True, dtype=None, pack_dtype=torch.int32, backend=BACKEND.MDBF_TORCH,
        target_bits=1.0, envelope_rank=2, paths=1, admm_steps=16, admm_inner_iters=3,
        admm_reg=0.03, seed=0, **kwargs,
    ):
        super().__init__(
            bits=bits, in_features=in_features, out_features=out_features, bias=bias,
            backend=backend, adapter=adapter, dtype=dtype, pack_dtype=pack_dtype,
            register_buffers=False, **kwargs,
        )
        self._recipe = MDBFConfig(
            target_bits=target_bits, envelope_rank=envelope_rank, paths=paths, seed=seed,
            admm_steps=admm_steps, admm_inner_iters=admm_inner_iters, admm_reg=admm_reg,
            offload=OffloadConfig(enabled=False),
        )
        self._rank = mdbf_rank(out_features, in_features, target_bits, envelope_rank, paths)
        if register_buffers:
            for name, (shape, storage_dtype) in mdbf_shapes(
                out_features, in_features, self._rank, envelope_rank, paths
            ).items():
                self.register_buffer(name, torch.zeros(shape, dtype=storage_dtype))
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32) if bias else None)

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        rows, columns = module_config["out_features"], module_config["in_features"]
        options = module_config.get("options", module_config)
        rank = mdbf_rank(rows, columns, options["target_bits"], options["envelope_rank"], options["paths"])
        layout = mdbf_shapes(rows, columns, rank, options["envelope_rank"], options["paths"])
        result = {name: TensorRule.fixed(shape, (storage_dtype,)) for name, (shape, storage_dtype) in layout.items()}
        if module_config.get("bias"):
            result["bias"] = TensorRule.fixed((rows,), (torch.float32,))
        return result

    def _weight_to_matrix(self, linear):
        return linear.weight.T if isinstance(linear, Conv1D) else linear.weight

    @torch.no_grad()
    def pack_original(self, linear, scales=None, zeros=None, g_idx=None, *, device=None, **kwargs):
        weight = self._weight_to_matrix(linear)
        if weight.shape != (self.out_features, self.in_features) or weight.dtype not in self.CONSTRAINTS.dtypes:
            raise ValueError("MDBF pack requires a matching FP16, BF16 or FP32 projection.")
        bias = linear.bias
        if bias is not None:
            bias = bias.detach().to(device="cpu", dtype=torch.float32, copy=True)
            if not bool(torch.isfinite(bias).all()):
                raise ValueError("MDBF requires a finite bias.")
        target = weight.device if device is None else as_torch_device(device)
        # The factor fitter needs both a local Generator and SVD. Metal
        # executes the packed inference path while these solves run on CPU.
        if target.type == "mps":
            target = torch.device("cpu")
        packed = encode_mdbf(safe_move_to(weight, target), self._rank, self._recipe)
        for name, value in packed.items():
            self.register_buffer(name, value)
        self.register_buffer("bias", bias)

    pack = pack_original

    def checkpoint_options(self):
        return {
            name: getattr(self._recipe, name)
            for name in ("target_bits", "envelope_rank", "paths")
        }

    def validate_decode_range(self):
        for name in ("mdbf_u_row", "mdbf_v_row", "mdbf_u_rank", "mdbf_v_rank", "bias"):
            value = getattr(self, name)
            if value is not None and not bool(torch.isfinite(value).all()):
                raise ValueError(f"MDBF checkpoint buffer {name} must be finite.")

    def _factors(self, path):
        return (
            _decode_factor(self.mdbf_u_signs[path], self.mdbf_u_row[path], self.mdbf_u_rank[path]),
            _decode_factor(self.mdbf_v_signs[path], self.mdbf_v_row[path], self.mdbf_v_rank[path]),
        )

    def dequantize_weight(self, dtype=None):
        with fp32_epilogue_context(self.mdbf_u_signs.device.type):
            weight = self.mdbf_u_row.new_zeros((self.out_features, self.in_features), dtype=torch.float32)
            for path in range(self._recipe.paths):
                left, right = self._factors(path)
                weight.addmm_(left, right.T)
        return weight if dtype is None else weight.to(dtype=dtype)

    def _decode_model_frame_source(self, *, dtype=None):
        return self.dequantize_weight(dtype=dtype)

    def forward(self, x):
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError(f"MDBF expected an input with {self.in_features} features.")
        if x.numel() == 0:
            return empty_linear_output(x, self.out_features)
        with fp32_epilogue_context(x.device.type):
            rows = x.reshape(-1, self.in_features).float()
            output = rows.new_zeros((rows.shape[0], self.out_features))
            for path in range(self._recipe.paths):
                right = _decode_factor(self.mdbf_v_signs[path], self.mdbf_v_row[path], self.mdbf_v_rank[path])
                projected = rows @ right
                del right
                left = _decode_factor(self.mdbf_u_signs[path], self.mdbf_u_row[path], self.mdbf_u_rank[path])
                output.addmm_(projected, left.T)
                del left, projected
            if self.bias is not None:
                output.add_(self.bias.float())
        return output.to(x.dtype).reshape(*x.shape[:-1], self.out_features)
