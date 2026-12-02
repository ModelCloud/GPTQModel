# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FITQ linear layer: a ``packed`` FITQ record (FORMAT.md §5.1) per module.

Buffers (all integer, so no loader dtype cast can round them):

* ``fitq_streams`` ``[(N/16)*(K/16), W]`` int32 - tile streams, row-major tile order
* ``fitq_s_row``   ``[N]`` int16 - fp16 bit patterns of the row scales
* ``fitq_sign_in`` ``[ceil(K/32)]`` int32 - input sign bits (§5.5)
* ``fitq_sign_out`` ``[ceil(N/32)]`` int32 - output sign bits
* ``fitq_meta``    ``[4]`` int32 - code index, ``rot_in``, ``rot_out``, fp32 bits of ``unit``

``y = R_out^-1( W~ R_in(x) ) + b`` (§7.2). The Torch path decodes ``W~``
once and caches it; the native path (``gptqmodel_ext/fitq``) decodes tiles
inside the GEMM/GEMV.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization import fitq_codec as codec
from ...quantization.config import fitq_code_name
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


CODE_ORDER = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6")


def _f32_bits(value: float) -> int:
    return int(torch.tensor([value], dtype=torch.float32).view(torch.int32).item())


def _bits_f32(bits: int) -> float:
    return float(torch.tensor([bits], dtype=torch.int32).view(torch.float32).item())


class FITQLinear(WeightOnlyQuantLinear):
    """FITQ linear with the portable Torch decode (dequantize once, cached)."""

    CHECKPOINT_REQUIRED_BUFFERS = (
        "fitq_streams",
        "fitq_s_row",
        "fitq_sign_in",
        "fitq_sign_out",
        "fitq_meta",
        "bias",
    )

    SUPPORTS_BACKENDS = [BACKEND.FITQ_TORCH]
    SUPPORTS_METHODS = [METHOD.FITQ]
    SUPPORTS_FORMATS = {FORMAT.FITQ: 100}
    SUPPORTS_BITS = [2, 2.5, 3, 3.5, 4, 5, 6]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_COMPILE_EAGER_REASON = "FITQ decodes tiles outside the compiled graph."
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [16]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [16]
    SUPPORTS_DEVICES = [DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.MPS]
    SUPPORTS_PLATFORM = [PLATFORM.ALL]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

    REQUIRES_FORMAT_V2 = False
    QUANT_TYPE = "fitq"

    def __init__(
        self,
        bits: Any,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.FITQ_TORCH,
        name: Optional[str] = None,
        **kwargs,
    ):
        self.fitq_code = fitq_code_name(bits)
        super().__init__(
            bits=bits,
            in_features=int(in_features),
            out_features=int(out_features),
            bias=bias,
            backend=backend,
            adapter=adapter,
            name=name,
            register_buffers=False,
            pack_dtype=pack_dtype,
            dtype=dtype,
            bias_dtype=bias_dtype,
            **kwargs,
        )
        self.code = codec.get_code(self.fitq_code)
        self._weight_cache: Optional[torch.Tensor] = None
        if register_buffers:
            self._allocate_buffers(bias=bias)
        elif not bias:
            self.bias = None

    # ------------------------------------------------------------------ buffers
    def _allocate_buffers(self, *, bias: bool) -> None:
        n, k = self.out_features, self.in_features
        tiles = (n // codec.TILE) * (k // codec.TILE)
        device = torch.device("cpu")
        with torch.inference_mode(False):
            self.register_buffer("fitq_streams", torch.zeros((tiles, self.code.W), dtype=torch.int32, device=device))
            self.register_buffer("fitq_s_row", torch.zeros(n, dtype=torch.int16, device=device))
            self.register_buffer("fitq_sign_in", torch.zeros(-(-k // 32), dtype=torch.int32, device=device))
            self.register_buffer("fitq_sign_out", torch.zeros(-(-n // 32), dtype=torch.int32, device=device))
            meta = torch.tensor(
                [CODE_ORDER.index(self.fitq_code), 1, 1, _f32_bits(self.code.default_unit)],
                dtype=torch.int32,
                device=device,
            )
            self.register_buffer("fitq_meta", meta)
            if bias:
                self.register_buffer("bias", torch.zeros(n, dtype=torch.float32, device=device))
            else:
                self.bias = None

    @property
    def rot_in(self) -> int:
        return int(self.fitq_meta[1].item())

    @property
    def rot_out(self) -> int:
        return int(self.fitq_meta[2].item())

    @property
    def unit(self) -> float:
        return _bits_f32(int(self.fitq_meta[3].item()))

    def s_row_f16(self) -> torch.Tensor:
        return self.fitq_s_row.view(torch.float16)

    def clear_weight_cache(self) -> None:
        self._weight_cache = None

    def _apply(self, fn, recurse=True):
        self._weight_cache = None
        return super()._apply(fn, recurse=recurse)

    # ------------------------------------------------------------------ packing
    def pack(self, linear: nn.Module = None, *, fitq_result=None, **kwargs):
        """Copy a :class:`~gptqmodel.quantization.fitq.FITQQuantResult` into the buffers."""

        del kwargs
        if fitq_result is None:
            raise ValueError("FITQLinear.pack requires a `fitq_result` from the FITQ quantizer.")
        if fitq_result.code != self.fitq_code:
            raise ValueError(
                f"FITQLinear `{self.name}`: built for `{self.fitq_code}` but the result is `{fitq_result.code}`."
            )
        bias = None if linear is None else getattr(linear, "bias", None)
        if not hasattr(self, "fitq_streams"):
            self._allocate_buffers(bias=bias is not None)
        device = self.fitq_streams.device
        self.fitq_streams.data.copy_(fitq_result.streams.to(device=device, dtype=torch.int32))
        self.fitq_s_row.data.copy_(fitq_result.s_row.to(device=device, dtype=torch.float16).view(torch.int16))
        self.fitq_sign_in.data.copy_(fitq_result.sign_in.to(device=device, dtype=torch.int32))
        self.fitq_sign_out.data.copy_(fitq_result.sign_out.to(device=device, dtype=torch.int32))
        self.fitq_meta.data.copy_(
            torch.tensor(
                [
                    CODE_ORDER.index(self.fitq_code),
                    int(fitq_result.rot_in),
                    int(fitq_result.rot_out),
                    _f32_bits(float(fitq_result.unit)),
                ],
                dtype=torch.int32,
                device=device,
            )
        )
        if bias is not None:
            if getattr(self, "bias", None) is None:
                raise ValueError(f"FITQLinear `{self.name}`: received a bias but was built without one.")
            self.bias.data.copy_(bias.detach().to(device=device, dtype=torch.float32))
        self.clear_weight_cache()

    # ------------------------------------------------------------------ decode
    def validate_meta(self) -> None:
        code_index, rot_in, rot_out, _ = (int(v) for v in self.fitq_meta.tolist())
        if CODE_ORDER[code_index] != self.fitq_code:
            raise ValueError(
                f"FITQLinear `{self.name}`: checkpoint code `{CODE_ORDER[code_index]}` != config `{self.fitq_code}`."
            )
        for side, block, width in (("rot_in", rot_in, self.in_features), ("rot_out", rot_out, self.out_features)):
            if block < 1 or block & (block - 1) or width % block:
                raise ValueError(f"FITQLinear `{self.name}`: {side}={block} must be a power of two dividing {width}.")

    def signs(self, side: str) -> Optional[torch.Tensor]:
        if side == "in":
            return None if self.rot_in == 1 else codec.unpack_signs(self.fitq_sign_in, self.in_features)
        return None if self.rot_out == 1 else codec.unpack_signs(self.fitq_sign_out, self.out_features)

    def dequantize_rotated(self) -> torch.Tensor:
        """``W~`` ``[N, K]`` fp32 exactly per §6.7."""

        return codec.dequantize_rotated(
            self.fitq_streams, self.code, self.unit, self.s_row_f16(), self.out_features, self.in_features
        )

    def dequantize_weight(self) -> torch.Tensor:
        """Original-basis weight ``W`` ``[N, K]`` (fp32)."""

        rotated = self.dequantize_rotated()
        device = rotated.device
        sign_in = self.signs("in")
        sign_out = self.signs("out")
        return codec.from_rotated_basis(
            rotated,
            None if sign_in is None else sign_in.to(device),
            self.rot_in,
            None if sign_out is None else sign_out.to(device),
            self.rot_out,
        )

    def _cached_rotated(self) -> torch.Tensor:
        if self._weight_cache is None or self._weight_cache.device != self.fitq_streams.device:
            self._weight_cache = self.dequantize_rotated()
        return self._weight_cache

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_rows(x) == 0:
            out = self.empty_linear_output(x)
            if self.adapter is not None:
                out = self.adapter.apply(x=x, out=out)
            return out
        dtype = x.dtype
        with fp32_epilogue_context(x.device.type):
            sign_in = self.signs("in")
            sign_out = self.signs("out")
            xr = codec.rotate(
                x.to(torch.float32), None if sign_in is None else sign_in.to(x.device), self.rot_in
            )
            y = torch.nn.functional.linear(xr, self._cached_rotated())
            y = codec.unrotate(y, None if sign_out is None else sign_out.to(x.device), self.rot_out)
            if self.bias is not None:
                y = y + self.bias.float()
        if self.adapter is not None:
            y = self.adapter.apply(x=x, out=y)
        return y.to(dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, code={self.fitq_code}, "
            f"bias={getattr(self, 'bias', None) is not None}"
        )

    @classmethod
    def _validate(
        cls,
        bits: Any = 3,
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
        adapter=None,
    ):
        del group_size, desc_act, sym, dynamic
        ok, err = cls._validate_shared(
            pack_dtype=pack_dtype, dtype=dtype, device=device, trainable=trainable, adapter=adapter
        )
        if not ok:
            return ok, err
        try:
            fitq_code_name(bits)
        except ValueError as exc:
            return False, NotImplementedError(str(exc))
        for label, value in (("in_features", in_features), ("out_features", out_features)):
            if value is not None and int(value) % 16:
                return False, NotImplementedError(f"{cls}: {label}={value} is not a multiple of 16.")
        return True, None


GEMV_MAX_TOKENS = 8


def _chunk(width: int, block: int) -> int:
    """Rotation block, or for an unrotated side the largest power of two <= 1024 dividing ``width``."""

    if block > 1:
        return block
    return min(width & -width, 1024)


class FITQCudaLinear(FITQLinear):
    """FITQ linear with native CUDA / ROCm RDNA4 kernels (``gptqmodel_ext/fitq``).

    Up to 8 tokens use a register-decode GEMV (no weight materialization).
    Larger batches decode the tiles to a bf16 workspace and run one BLAS GEMM;
    the decode is amortized over the batch. Both paths share the native input
    rotation and the fused epilogue (centre, row scale, inverse output
    rotation, bias, cast).
    """

    SUPPORTS_BACKENDS = [BACKEND.FITQ_CUDA]
    SUPPORTS_METHODS = [METHOD.FITQ]
    SUPPORTS_FORMATS = {FORMAT.FITQ: 0}
    SUPPORTS_BITS = [2, 2.5, 3, 3.5, 4, 5, 6]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_COMPILE_EAGER_REASON = "FITQ native kernels are opaque torch.ops calls."
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [16]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [16]
    SUPPORTS_DEVICES = [DEVICE.CUDA, DEVICE.ROCM]
    SUPPORTS_PLATFORM = [PLATFORM.LINUX]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
    QUANT_TYPE = "fitq_cuda"

    def __init__(self, *args, backend: BACKEND = BACKEND.FITQ_CUDA, **kwargs):
        super().__init__(*args, backend=backend, **kwargs)
        self._native_state = None

    def clear_weight_cache(self) -> None:
        super().clear_weight_cache()
        self._native_state = None

    def _apply(self, fn, recurse=True):
        self._native_state = None
        return super()._apply(fn, recurse=recurse)

    def _state(self):
        if self._native_state is None or self._native_state["device"] != self.fitq_streams.device:
            self.validate_meta()
            code = self.code
            centre_int = float(int(code.centre))
            family = 0 if not code.split else (1 if code.is_q2 else 2)
            bias = None
            if getattr(self, "bias", None) is not None:
                bias = self.bias.detach().to(torch.float32).contiguous()
            self._native_state = {
                "device": self.fitq_streams.device,
                "code_args": (
                    family, code.L, code.trellis_kS, code.W, code.coarse_words(codec.TILE_VALUES),
                    code.f_bits, code.sc, code.delta,
                ),
                "centre_int": centre_int,
                "centre_frac": code.centre - centre_int,
                "s_row": self.fitq_s_row.view(torch.float16).contiguous(),
                "streams": self.fitq_streams.contiguous(),
                "chunk_in": _chunk(self.in_features, self.rot_in),
                "chunk_out": _chunk(self.out_features, self.rot_out),
                "bias": bias,
                "unit": self.unit,
                "rot_in": self.rot_in,
                "rot_out": self.rot_out,
                "sign_in": self.fitq_sign_in.contiguous(),
                "sign_out": self.fitq_sign_out.contiguous(),
                "splits": None,
            }
        return self._native_state

    def _splits(self, state, device, rows: int) -> int:
        cache = state.setdefault("splits_by_rows", {})
        splits = cache.get(rows)
        if splits is None:
            sms = torch.cuda.get_device_properties(device).multi_processor_count
            row_blocks = -(-(self.out_features // codec.TILE) // 4)
            tiles_k = self.in_features // codec.TILE
            want = max(1, (2 * sms + row_blocks - 1) // row_blocks)
            # Keep at least 4 tiles per warp so the prefetch has work to hide.
            splits = max(1, min(want, tiles_k // 4 or 1))
            # The block's activation slice (rows x tiles x 16 fp32) must fit 48 KiB.
            max_tiles = max(1, (48 * 1024) // (rows * codec.TILE * 4))
            splits = max(splits, -(-tiles_k // max_tiles))
            cache[rows] = splits
        return splits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        st = self._native_state
        if st is None or st["device"] != x.device:
            if x.device.type != "cuda" or self.adapter is not None:
                return super().forward(x)
            from ...utils.fitq import native_ops

            ops = native_ops(x.device)
            if ops is None:
                return super().forward(x)
            if x.device != self.fitq_streams.device:
                return super().forward(x)
            st = self._state()
            st["ops"] = ops
        ops = st["ops"]
        shape = x.shape
        x2 = x.reshape(-1, self.in_features)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        rows = x2.shape[0]
        if rows == 0:
            return self.empty_linear_output(x)
        out_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
        xr, sum_parts = ops.rotate_in(x2, st["sign_in"], st["chunk_in"], st["rot_in"] > 1)
        if rows <= GEMV_MAX_TOKENS:
            partial = ops.gemv(
                xr, st["streams"], self.out_features, *st["code_args"], st["centre_int"], self._splits(st, x.device, rows)
            )
            raw = True
        else:
            w = ops.dequant(
                st["streams"], st["s_row"], self.out_features, self.in_features, *st["code_args"],
                self.code.centre, st["unit"],
            )
            partial = torch.mm(xr.to(torch.bfloat16), w.t()).to(torch.float32).unsqueeze(0)
            raw = False
        y = ops.finish(
            partial, sum_parts, st["s_row"], st["sign_out"], st["bias"], st["chunk_out"], st["rot_out"] > 1,
            raw, st["centre_frac"], st["unit"], out_dtype,
        )
        return y.view(*shape[:-1], self.out_features)
