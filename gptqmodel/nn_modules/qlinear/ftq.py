# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed PyTorch inference and Safetensors interchange for FTQ v1 linear weights."""

import json
import math
import struct
from pathlib import Path

import torch
from datashoal import SafeTensors
from torch import nn
from torch.nn import functional as F

from ...quantization.fitq_codec import hadamard_blocks
from ...quantization.ftq import _DEFAULT_FINE_DELTA, _builtin_lut, _decode_tiles, _encode_tiles, _rate_layout
from ...weight_loader import safe_open
from ..forward_dtype_lock import ForwardDtypeLockMixin
from ._numerics import fp32_epilogue_context


_ROT_IN, _ROT_OUT, _VAR_RATE, _CUSTOM_LUT = 1, 2, 4, 8
_BANDS_PER_CHUNK = 8
_ENCODE_BATCH = 32
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _align(value: int, block: int) -> int:
    return (value + block - 1) // block * block


def _check_tensor(tensor, shape, dtype, name):
    if tensor is None or tensor.shape != shape or tensor.dtype != dtype:
        raise ValueError(f"FTQ {name} must have shape {shape} and dtype {dtype}")


def _signs(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(8, device=packed.device)
    return (1 - 2 * ((packed[:, None].long() >> shifts) & 1)).flatten().float()


class FTQLinear(ForwardDtypeLockMixin, nn.Module):
    """Inference-only linear with packed FTQ weights and bounded decode scratch."""

    def __init__(
        self,
        *,
        shape: tuple[int, int],
        rate_q3: int,
        payload: torch.Tensor,
        scales: torch.Tensor,
        lut_kind: int,
        fine_delta: float,
        flags: int = 0,
        lut: torch.Tensor | None = None,
        signs_in: torch.Tensor | None = None,
        signs_out: torch.Tensor | None = None,
        row_meta: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ):
        super().__init__()
        if len(shape) != 2 or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError("FTQ linear requires a positive two-dimensional logical shape")
        if type(flags) is not int or not 0 <= flags < 16:
            raise ValueError("FTQ linear supports v1 16×16 tiles (flags 0–15)")
        if type(lut_kind) is not int or not 0 <= lut_kind <= 3:
            raise ValueError("Unknown FTQ codebook kind")
        _rate_layout(rate_q3)
        if not math.isfinite(fine_delta) or fine_delta < 0:
            raise ValueError("FTQ fine_delta must be finite and nonnegative")

        self.out_features, self.in_features = shape
        self._padded_rows = _align(self.out_features, 128 if flags & _ROT_OUT else 16)
        self._padded_cols = _align(self.in_features, 128 if flags & _ROT_IN else 16)
        self._flags = flags
        self._rate = rate_q3
        self._fine_delta = fine_delta
        self._lut_kind = lut_kind
        self._scale_kind = int(scales.dtype == torch.float32)
        if payload.ndim != 1 or payload.dtype != torch.uint8:
            raise ValueError("FTQ payload must be a one-dimensional U8 tensor")
        _check_tensor(scales, (self._padded_rows,), (torch.float16, torch.float32)[self._scale_kind], "scales")
        if not torch.isfinite(scales).all() or (scales < 0).any():
            raise ValueError("FTQ scales must be finite and nonnegative")

        tile_rows = self._padded_rows // 16
        self._bands = None
        if flags & _VAR_RATE:
            _check_tensor(row_meta, (tile_rows, 16), torch.uint8, "row_meta")
            bands = []
            offset = 0
            for start, delta, rate, reserved in struct.iter_unpack("<QfH2s", bytes(row_meta.cpu().flatten().tolist())):
                _rate_layout(rate)
                if start != offset or reserved != b"\x00\x00" or not math.isfinite(delta) or delta < 0:
                    raise ValueError("Invalid FTQ row_meta record")
                offset += self._padded_cols // 16 * 4 * rate
                bands.append((start, offset, rate, delta))
            self._bands = tuple(bands)
            expected_bytes = offset
        else:
            if row_meta is not None:
                raise ValueError("FTQ row_meta requires the variable-rate flag")
            expected_bytes = tile_rows * (self._padded_cols // 16) * 4 * rate_q3
        if payload.numel() != expected_bytes:
            raise ValueError(f"FTQ payload has {payload.numel()} bytes, expected {expected_bytes}")

        if flags & _CUSTOM_LUT:
            dtype = torch.int8 if lut_kind < 2 else torch.float16
            _check_tensor(lut, (512 if lut_kind & 1 else 1024, 2), dtype, "lut")
            if not torch.isfinite(lut).all() or (lut < 0).any():
                raise ValueError("FTQ codebook magnitudes must be finite and nonnegative")
        else:
            if lut is not None:
                raise ValueError("FTQ embedded codebooks require the custom codebook flag")
            lut = _builtin_lut(lut_kind, payload.device)

        for tensor, flag, size, name in (
            (signs_in, _ROT_IN, self._padded_cols, "signs_in"),
            (signs_out, _ROT_OUT, self._padded_rows, "signs_out"),
        ):
            if flags & flag:
                _check_tensor(tensor, (size // 8,), torch.uint8, name)
            elif tensor is not None:
                raise ValueError(f"FTQ {name} requires the corresponding rotation flag")

        if bias is not None and (bias.shape != (self.out_features,) or bias.dtype not in _FLOAT_DTYPES):
            raise ValueError("FTQ bias must be a floating-point vector of length out_features")
        for name, tensor in (
            ("payload", payload),
            ("row_meta", row_meta),
            ("_scales_wire", scales.contiguous().view((torch.int16, torch.int32)[self._scale_kind])),
            ("_lut_wire", lut.contiguous().view(torch.int16) if lut_kind >= 2 else lut),
            ("signs_in", signs_in),
            ("signs_out", signs_out),
            ("bias", bias),
        ):
            if tensor is not None and tensor.device != payload.device:
                raise ValueError(f"FTQ {name} must be on the same device as the payload")
            self.register_buffer(name, None if tensor is None else tensor.detach().contiguous(), persistent=True)

    @property
    def scales(self) -> torch.Tensor:
        # Preserve wire precision when a parent module is cast before inference.
        return self._scales_wire.view((torch.float16, torch.float32)[self._scale_kind])

    @property
    def lut(self) -> torch.Tensor:
        return self._lut_wire.view(torch.float16) if self._lut_kind >= 2 else self._lut_wire

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, *, bits: float = 4.0):
        """Encode an ordinary PyTorch linear at a fixed FTQ bitrate."""
        if not math.isfinite(bits) or not 1 <= bits <= 8 or bits * 8 != int(bits * 8):
            raise ValueError("FTQ bits must be in [1, 8] in increments of 0.125")
        rate = int(bits * 8)
        _, fine_bits = _rate_layout(rate)
        kind = 2 if fine_bits else 0
        delta = (1 / (1 << fine_bits)) if fine_bits else 0.0
        # Fractional scales in float64 avoid overflow/underflow while finding the RMS.
        weight = linear.weight.detach().float()
        if not torch.isfinite(weight).all():
            raise ValueError("FTQ encoding requires finite weights representable in FP32")
        rows, cols = weight.shape
        if not rows or not cols:
            raise ValueError("FTQ linear requires positive in_features and out_features")
        lut = _builtin_lut(kind, weight.device)
        lut_values = lut.double() / 64 if lut.dtype == torch.int8 else lut.double()
        scales = (weight.double().square().mean(dim=1).sqrt() / lut_values.square().mean().sqrt()).float()
        if not torch.isfinite(scales).all():
            raise ValueError("FTQ encoding requires FP32-representable row scales")
        normalizer = torch.where(scales == 0, 1, scales)
        dense = F.pad(weight / normalizer[:, None], (0, -cols % 16, 0, -rows % 16))
        tiles = dense.reshape(dense.shape[0] // 16, 16, dense.shape[1] // 16, 16).transpose(1, 2).reshape(-1, 16, 16)
        payload = torch.cat([_encode_tiles(batch, rate, delta, lut) for batch in tiles.split(_ENCODE_BATCH)]).flatten()
        return cls(
            shape=(rows, cols),
            rate_q3=rate,
            payload=payload,
            scales=F.pad(scales, (0, -rows % 16)),
            lut_kind=kind,
            fine_delta=delta,
            bias=None if linear.bias is None else linear.bias.detach().clone(),
        )

    def _stored_rows(self):
        tile_cols = self._padded_cols // 16
        records = self._bands
        if records is None:
            tiles_per_chunk = _BANDS_PER_CHUNK * tile_cols
            packed_tiles = self.payload.reshape(-1, 4 * self._rate)
            chunks = ((part, self._rate, self._fine_delta) for part in packed_tiles.split(tiles_per_chunk))
        else:
            chunks = ((self.payload[start:end].view(-1, 4 * rate), rate, delta) for start, end, rate, delta in records)
        row = 0
        for tiles, rate, delta in chunks:
            weights = _decode_tiles(tiles, rate, delta or _DEFAULT_FINE_DELTA[_rate_layout(rate)[1]], self.lut)
            weights = weights.reshape(-1, tile_cols, 16, 16).transpose(1, 2).reshape(-1, self._padded_cols)
            end = row + weights.shape[0]
            yield weights * self.scales[row:end, None].float()
            row = end

    @torch.no_grad()
    def dequantize_weight(self) -> torch.Tensor:
        """Return the logical FP32 weight matrix for inspection or export."""
        weight = torch.cat(tuple(self._stored_rows()))
        if self.signs_in is not None:
            weight = hadamard_blocks(weight, 128) * _signs(self.signs_in)
        if self.signs_out is not None:
            weight = (hadamard_blocks(weight.T, 128) * _signs(self.signs_out)).T
        return weight[: self.out_features, : self.in_features].contiguous()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype not in _FLOAT_DTYPES or x.shape[-1:] != (self.in_features,) or x.device != self.payload.device:
            raise ValueError("FTQ input must match in_features and device and use FP16, BF16 or FP32")
        if not x.numel():
            return x.new_empty((*x.shape[:-1], self.out_features))
        with fp32_epilogue_context(x.device.type):
            activation = F.pad(x.float(), (0, self._padded_cols - self.in_features))
            if self.signs_in is not None:
                activation = hadamard_blocks(activation * _signs(self.signs_in), 128)
            output = torch.cat([F.linear(activation, rows) for rows in self._stored_rows()], dim=-1)
            if self.signs_out is not None:
                output = hadamard_blocks(output, 128) * _signs(self.signs_out)
            output = output[..., : self.out_features]
            if self.bias is not None:
                output = output + self.bias.float()
        return output.to(x.dtype)

    @classmethod
    def from_safetensors(cls, path: str | Path, weight_name: str, *, device: str | torch.device = "cpu"):
        """Load a named linear weight and its optional sibling bias from an FTQ v1 file."""
        with safe_open(path, device=str(device)) as reader:
            metadata = reader.metadata() or {}
            if metadata.get("ftq.schema") != "1":
                raise ValueError("Expected FTQ Safetensors schema v1")
            manifest = json.loads(metadata["ftq.manifest"])[weight_name]
            flags = manifest["flags"]
            custom = flags & _CUSTOM_LUT
            provenance = manifest["lut_id"], manifest["lut_version"]
            if manifest["format_version"] != 1 or provenance != ((0, 0) if custom else (1, 1)):
                raise ValueError("Unsupported FTQ format or codebook revision")
            if manifest.get("shard") is not None:
                raise ValueError("FTQ tensor-parallel shard metadata requires an assembled logical weight")
            components = dict(manifest["components"])
            keys = set(reader.keys())
            for role in ("signs_in", "signs_out"):
                if role not in components:
                    key = manifest.get(f"{role}_key", f"{weight_name}.ftq.{role}")
                    components[role] = key if key in keys else f"{weight_name}.{role}"
            sections = {
                "payload": 1,
                "scales": 1,
                "lut": custom,
                "signs_in": flags & _ROT_IN,
                "signs_out": flags & _ROT_OUT,
                "row_meta": flags & _VAR_RATE,
            }
            buffers = {role: reader.get_tensor(components[role]) for role, present in sections.items() if present}
            scale_kind = manifest["scale_kind"]
            if scale_kind not in (0, 1) or buffers["scales"].dtype != (torch.float16, torch.float32)[scale_kind]:
                raise ValueError("FTQ scale_kind does not match stored scales")
            stem, _, _ = weight_name.rpartition(".")
            bias_key = f"{stem}.bias" if stem else "bias"
            bias = reader.get_tensor(bias_key) if bias_key in keys else None
        return cls(
            shape=tuple(manifest["logical_shape"]),
            rate_q3=manifest["rate_q3"],
            flags=flags,
            lut_kind=manifest["lut_kind"],
            fine_delta=struct.unpack("<f", struct.pack("<I", manifest["fine_delta_bits"]))[0],
            bias=bias,
            **buffers,
        )

    def save_safetensors(self, path: str | Path, weight_name: str = "weight"):
        """Save this packed linear as a single entry in FTQ Safetensors v1."""
        tensors = {}
        components = {}
        for role in ("payload", "scales", "lut", "signs_in", "signs_out", "row_meta"):
            tensor = getattr(self, role)
            if tensor is not None and (role != "lut" or self._flags & _CUSTOM_LUT):
                key = f"{weight_name}.ftq.{role}"
                tensors[key] = tensor.cpu().contiguous()
                components[role] = key
        if self.bias is not None:
            stem, _, _ = weight_name.rpartition(".")
            tensors[f"{stem}.bias" if stem else "bias"] = self.bias.cpu().contiguous()
        custom = bool(self._flags & _CUSTOM_LUT)
        manifest = {
            weight_name: {
                "format_version": 1,
                "logical_shape": [self.out_features, self.in_features],
                "flags": self._flags,
                "rate_q3": self._rate,
                "scale_kind": self._scale_kind,
                "lut_kind": self._lut_kind,
                "lut_id": int(not custom),
                "lut_version": int(not custom),
                "components": components,
                "fine_delta_bits": struct.unpack("<I", struct.pack("<f", self._fine_delta))[0],
            }
        }
        SafeTensors.save(
            path, tensors, metadata={"ftq.schema": "1", "ftq.manifest": json.dumps(manifest)}, durable=True
        )
