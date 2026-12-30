# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Portable Torch runtime for Tetra (arXiv:2609.35465) checkpoints."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.tetra_codec import (
    DIM,
    tetra_decode_weights,
    tetra_decode_words,
    tetra_rotation_width_error,
    tetra_tables,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import tetra_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import cast_fp64_to_dtype, fp32_epilogue_context


def _wht(x: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
    """Scaled Walsh-Hadamard transform along the last axis.

    ``inplace`` lets a caller that owns ``x`` donate its storage as one of the
    two butterfly buffers. The differentiable path ignores it so autograd
    keeps the original functional graph.
    """

    n = x.shape[-1]
    if n == 1:
        return x / math.sqrt(n)
    # Autograd and Dynamo's tracing rules both need the functional graph.
    if (torch.is_grad_enabled() and x.requires_grad) or torch.compiler.is_compiling():
        width = 1
        while width < n:
            x = x.reshape(*x.shape[:-1], n // (2 * width), 2, width)
            left = x[..., 0, :]
            right = x[..., 1, :]
            x = torch.stack((left + right, left - right), dim=-2)
            x = x.reshape(*x.shape[:-3], n)
            width *= 2
        return x / math.sqrt(n)
    source = x if x.is_contiguous() else x.contiguous()
    shape = source.shape
    current = source
    result = torch.empty_like(source)
    spare = source if inplace else torch.empty_like(source)
    width = 1
    while width < n:
        src = current.view(*shape[:-1], n // (2 * width), 2, width)
        dst = result.view(*shape[:-1], n // (2 * width), 2, width)
        torch.add(src[..., 0, :], src[..., 1, :], out=dst[..., 0, :])
        torch.sub(src[..., 0, :], src[..., 1, :], out=dst[..., 1, :])
        current = result
        result, spare = spare, result
        width *= 2
    return current.div_(math.sqrt(n))


class TetraLinear(WeightOnlyQuantLinear):
    """Tetra linear layer with the portable Torch decode and GEMM."""

    MIN_ROTATION_MAGNITUDE = 1.0
    CODE_BUFFER = "codes"
    CHECKPOINT_REQUIRED_BUFFERS = (
        "codes",
        "row_scales",
        "gain_centroids",
        "rotation_signs",
        "rotation_small",
        "tail",
        "bias",
    )

    # Tetra rotates, decodes and adds the bias in FP32. Every floating buffer
    # is storage precision, not an activation-side operand, so a model dtype
    # cast must not narrow it.
    MODEL_DTYPE_BUFFERS = ()
    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "row_scales",
        "gain_centroids",
        "rotation_signs",
        "rotation_small",
        "tail",
        "bias",
    )

    SUPPORTS_BACKENDS = [BACKEND.TETRA_TORCH]
    SUPPORTS_METHODS = [METHOD.TETRA]
    SUPPORTS_FORMATS = {FORMAT.TETRA: 100}
    SUPPORTS_BITS = [2]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    # The full-graph CPU compile probe reaches Inductor with PyTorch 2.15.
    SUPPORTS_COMPILE_LEVEL_BY_DEVICE = {"cpu": COMPILE_LEVEL.INDUCTOR}
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_COMPILE_EAGER_REASON = "Tetra uses eager generation pending a static-cache generation benchmark."
    SUPPORTS_AUTO_PADDING = True
    # Any width is divisible by 1.  `validate` additionally bounds the odd
    # rotation factor (TETRA_MAX_ROTATION_K), because `rotation_small` is a
    # dense k x k checkpoint payload.
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_DEVICES = [
        DEVICE.CPU,
        DEVICE.CUDA,
        DEVICE.ROCM,
        DEVICE.XPU,
        DEVICE.NPU,
        DEVICE.MPS,
    ]
    SUPPORTS_PLATFORM = [PLATFORM.ALL]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

    REQUIRES_FORMAT_V2 = False
    QUANT_TYPE = "tetra"

    # Bound the decoded-weight scratch to about 4 MiB of FP32 per tile.  The
    # tile loop only pays off on CPU while the intra-op pool is small; wider
    # pools spend more time setting up parallel regions than they save on a
    # tile, so they take the single full decode instead.
    DECODE_TILE_VALUES = 1 << 20
    DECODE_TILE_MAX_THREADS = 8
    # Accelerators decode a wider tile quickly, so they use a larger budget.
    # The transient FP32 tile stays bounded instead of scaling with the layer.
    DECODE_TILE_VALUES_ACCEL = 1 << 22

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return tetra_tensor_rules(module_config, code_buffer=cls.CODE_BUFFER)

    @classmethod
    def validate(
        cls,
        bits: int,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = True,
        in_features: int = None,
        out_features: int = None,
        pack_dtype: torch.dtype = None,
        dtype: Optional[torch.dtype] = None,
        dynamic: Optional[dict] = None,
        device: Optional[DEVICE | torch.device] = None,
        trainable: Optional[bool] = None,
        adapter=None,
    ) -> Tuple[bool, Optional[Exception]]:
        """Reject a width whose dense odd rotation factor would be oversized."""

        ok, error = super().validate(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            in_features=in_features,
            out_features=out_features,
            pack_dtype=pack_dtype,
            dtype=dtype,
            dynamic=dynamic,
            device=device,
            trainable=trainable,
            adapter=adapter,
        )
        if not ok:
            return ok, error
        if in_features is not None:
            error = tetra_rotation_width_error(in_features, context=cls.__name__)
            if error is not None:
                return False, NotImplementedError(error)
        return True, None

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        rotation_seed: int = 1234,
        search_effort: str = "balanced",
        percdamp: float = 0.01,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: Optional[BACKEND] = None,
        name: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(
            bits=int(bits),
            in_features=int(in_features),
            out_features=int(out_features),
            bias=bias,
            backend=backend or self.SUPPORTS_BACKENDS[0],
            adapter=adapter,
            name=name,
            register_buffers=False,
            pack_dtype=pack_dtype,
            dtype=dtype,
            bias_dtype=bias_dtype,
            **kwargs,
        )
        self.rotation_seed = int(rotation_seed)
        self.search_effort = search_effort
        self.percdamp = float(percdamp)
        self.nblocks = self.in_features // DIM
        self.tail_len = self.in_features % DIM
        self.rotation_m = self.in_features & -self.in_features
        self.rotation_k = self.in_features // self.rotation_m
        self._tables = None
        self._tables_device = None

        if register_buffers:
            self._allocate_buffers(bias=bias)
        elif not bias:
            self.bias = None

    def _allocate_buffers(self, *, bias: bool) -> None:
        device = torch.get_default_device()
        with torch.inference_mode(False):
            self.register_buffer(
                self.CODE_BUFFER,
                torch.zeros((self.out_features, self.nblocks, 6), dtype=torch.uint8, device=device),
            )
            self.register_buffer(
                "row_scales", torch.ones(self.out_features, dtype=torch.float32, device=device)
            )
            self.register_buffer(
                "gain_centroids", torch.ones(2, dtype=torch.float32, device=device)
            )
            if self.tail_len:
                self.register_buffer(
                    "tail",
                    torch.zeros(
                        (self.out_features, self.tail_len), dtype=torch.float32, device=device
                    ),
                )
            self.register_buffer(
                "rotation_signs",
                torch.ones(self.in_features, dtype=torch.float32, device=device),
            )
            self.register_buffer(
                "rotation_small",
                torch.eye(self.rotation_k, dtype=torch.float32, device=device),
            )
            if bias:
                self.register_buffer(
                    "bias", torch.zeros(self.out_features, dtype=torch.float32, device=device)
                )
            else:
                self.bias = None

    def _validate_loaded_state(self) -> None:
        expected = {
            self.CODE_BUFFER: (self.out_features, self.nblocks, 6),
            "row_scales": (self.out_features,),
            "gain_centroids": (2,),
            "rotation_signs": (self.in_features,),
            "rotation_small": (self.rotation_k, self.rotation_k),
        }
        if self.tail_len:
            expected["tail"] = (self.out_features, self.tail_len)
        for name, shape in expected.items():
            tensor = getattr(self, name, None)
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: missing buffer `{name}`."
                )
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: buffer `{name}` has shape "
                    f"{tuple(tensor.shape)}, expected {shape}."
                )
        if self.rotation_m * self.rotation_k != self.in_features:
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: rotation factors do not span in_features."
            )
        for name in ("row_scales", "gain_centroids"):
            tensor = getattr(self, name)
            if not bool((torch.isfinite(tensor) & (tensor > 0)).all()):
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: buffer `{name}` must be "
                    "finite and positive."
                )
        signs = self.rotation_signs
        magnitude = signs.abs()
        if not bool(((magnitude >= self.MIN_ROTATION_MAGNITUDE) & (magnitude <= 1)).all()):
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: buffer `rotation_signs` must "
                f"have magnitudes in [{self.MIN_ROTATION_MAGNITUDE}, 1]."
            )
        small = self.rotation_small
        if not bool((torch.isfinite(small) & (small.abs() <= 1.0 + 1e-5)).all()):
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: buffer `rotation_small` must be "
                "finite with entries in [-1, 1]."
            )
        if self.tail_len and not bool(torch.isfinite(self.tail).all()):
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: buffer `tail` contains non-finite values."
            )
        bias = getattr(self, "bias", None)
        if bias is not None and bias.device.type != "meta":
            if not bool(torch.isfinite(bias).all()):
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: bias contains non-finite values."
                )
        self._validate_decoded_range()

    def _validate_decoded_range(self) -> None:
        """Reject row/gain products whose FP32 decode overflows."""

        if (
            self.row_scales.device.type == "meta"
            or self.gain_centroids.device.type == "meta"
            or self.row_scales.numel() == 0
            or self.gain_centroids.numel() == 0
        ):
            return
        row_max = float(self.row_scales.double().amax().item())
        gain_max = float(self.gain_centroids.double().amax().item())
        safe_limit = float(torch.finfo(torch.float32).max) * (1.0 - 2.0**-20)
        if row_max * gain_max <= safe_limit:
            return
        block = self.nblocks * DIM
        chunk = max(1, (1 << 20) // max(1, block))
        for start in range(0, self.out_features, chunk):
            end = min(self.out_features, start + chunk)
            decoded = self._decode_rows(start, end)
            if not bool(torch.isfinite(decoded).all()):
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: packed weights decode to "
                    "non-finite values."
                )

    def post_init(self, **kwargs):
        self._validate_loaded_state()
        super().post_init(**kwargs)

    codec_tables = staticmethod(tetra_tables)
    decode_words = staticmethod(tetra_decode_words)
    decode_weights = staticmethod(tetra_decode_weights)

    def _get_tables(self):
        device = self.codes.device
        if self._tables is None or self._tables_device != device:
            self._tables = self.codec_tables(device)
            self._tables_device = device
        return self._tables

    def _apply(self, fn, recurse=True):
        # Module.to()/half()/bfloat16() normally casts every floating buffer.
        # The FP32 decode and rotation state and the wide-epilogue bias are
        # storage precision; move their bytes without changing their dtypes.
        preserve = {
            id(self._buffers[name])
            for name in self.CHECKPOINT_EXACT_DTYPE_BUFFERS
            if isinstance(self._buffers.get(name), torch.Tensor)
        }

        def preserve_storage(tensor):
            if id(tensor) not in preserve:
                return fn(tensor)
            dtype = tensor.dtype
            shape = tensor.shape
            raw = tensor.contiguous().reshape(-1).view(torch.uint8)
            moved = fn(raw)
            if moved.dtype != torch.uint8:
                raise RuntimeError(
                    f"TetraLinear `{self.name}`: a module cast changed a "
                    f"{dtype} buffer's byte representation."
                )
            return moved.reshape(-1).view(dtype).reshape(shape)

        return super()._apply(preserve_storage, recurse=recurse)

    def clear_weight_cache(self) -> None:
        """No decoded-weight cache is retained; the tables are read-only metadata."""

    def pack(self, linear: nn.Module = None, *, tetra_result=None, **kwargs):
        """Copy a :class:`TetraQuantResult` into this module's buffers."""

        del kwargs
        if tetra_result is None:
            raise ValueError("TetraLinear.pack requires a `tetra_result` from the Tetra quantizer.")
        bias = None if linear is None else getattr(linear, "bias", None)
        if not hasattr(self, "codes"):
            self._allocate_buffers(bias=bias is not None)
        device = self.codes.device
        self.codes.data.copy_(
            tetra_result.codes.to(device=device, dtype=torch.uint8)
        )
        self.row_scales.data.copy_(
            tetra_result.row_scales.to(device=device, dtype=torch.float32)
        )
        self.gain_centroids.data.copy_(
            tetra_result.gain_centroids.to(device=device, dtype=torch.float32)
        )
        self.rotation_signs.data.copy_(
            tetra_result.rotation_signs.to(device=device, dtype=torch.float32)
        )
        self.rotation_small.data.copy_(
            tetra_result.rotation_small.to(device=device, dtype=torch.float32)
        )
        if self.tail_len:
            self.tail.data.copy_(
                tetra_result.tail.to(device=device, dtype=torch.float32)
            )
        if bias is not None:
            if getattr(self, "bias", None) is None:
                raise ValueError(
                    f"TetraLinear `{self.name}`: received a bias but the module was built without one."
                )
            source = bias.detach().to(device=device)
            stored = source.to(torch.float32)
            if not torch.equal(stored.to(torch.float64), source.to(torch.float64)):
                raise ValueError(
                    f"TetraLinear `{self.name}`: bias values cannot be stored exactly as float32."
                )
            self.bias.data.copy_(stored)
        self._validate_loaded_state()
        self.clear_weight_cache()

    def _unpack_words(self, codes: Optional[torch.Tensor] = None) -> torch.Tensor:
        codes = self.codes if codes is None else codes
        codes = codes.to(torch.int64)
        words = torch.zeros(codes.shape[:-1], dtype=torch.int64, device=codes.device)
        for index in range(6):
            words |= codes[..., index] << (8 * index)
        return words.reshape(-1)

    def _decode_tile_rows(self) -> int:
        """Rows decoded per GEMM tile; ``out_features`` means one full decode."""

        block = self.nblocks * DIM
        if block == 0:
            return self.out_features
        if self.codes.device.type == "cpu":
            if torch.get_num_threads() > int(self.DECODE_TILE_MAX_THREADS):
                return self.out_features
            budget = int(self.DECODE_TILE_VALUES)
        else:
            budget = int(self.DECODE_TILE_VALUES_ACCEL)
        rows = max(1, budget // block)
        return min(rows, self.out_features)

    def _decode_rows(self, start: int, end: int) -> torch.Tensor:
        if self.nblocks == 0:
            return torch.empty(
                (end - start, 0), dtype=torch.float32, device=self.codes.device
            )
        words = self._unpack_words(self.codes[start:end])
        row_scales = (
            self.row_scales[start:end]
            .unsqueeze(1)
            .expand(end - start, self.nblocks)
            .reshape(-1)
        )
        if self.codes.device.type == "cpu":
            # The blockwise decoder is tuned for CPU caches and avoids the
            # int64 point copy on the tiled path.
            weights = self.decode_weights(
                words,
                row_scales,
                self.gain_centroids.float(),
                self._get_tables(),
            )
        else:
            # Accelerators run the vectorized gather an order of magnitude
            # faster, and it matches the full-layer decode exactly.
            weights, _ = self.decode_words(
                words,
                row_scales,
                self.gain_centroids.float(),
                self._get_tables(),
            )
        return weights.reshape(end - start, self.nblocks * DIM)

    def _decode_weights(self) -> torch.Tensor:
        """Decode the whole layer; used when tiling would not pay off."""

        if self.nblocks == 0:
            return torch.empty(
                (self.out_features, 0), dtype=torch.float32, device=self.codes.device
            )
        words = self._unpack_words()
        row_scales = (
            self.row_scales.unsqueeze(1)
            .expand(self.out_features, self.nblocks)
            .reshape(-1)
        )
        weights, _ = self.decode_words(
            words,
            row_scales,
            self.gain_centroids.float(),
            self._get_tables(),
        )
        return weights.reshape(self.out_features, self.nblocks * DIM)

    @torch.no_grad()
    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Decode model-frame weights in bounded FP64 tiles, then cast the result."""

        target_dtype = torch.float32 if dtype is None else dtype
        device = self.codes.device
        weight = torch.empty((self.out_features, self.in_features), dtype=target_dtype, device=device)
        if self.out_features == 0:
            return weight

        # Some supported devices cannot perform FP64 arithmetic.
        compute_device = device if device.type in ("cpu", "cuda") else torch.device("cpu")
        tables = None
        if self.nblocks:
            tables = self._get_tables() if compute_device == device else self.codec_tables(compute_device)
        gains = self.gain_centroids.to(device=compute_device, dtype=torch.float64)
        small = self.rotation_small.to(device=compute_device, dtype=torch.float64)
        signs = self.rotation_signs.to(device=compute_device, dtype=torch.float64)

        # A scaled lattice point or an intermediate rotation can exceed FP32
        # even when the final model-frame coefficient fits.
        tile_rows = max(1, self.DECODE_TILE_VALUES // self.in_features)
        for start in range(0, self.out_features, tile_rows):
            stop = min(self.out_features, start + tile_rows)
            rows = stop - start
            if self.nblocks:
                words = self._unpack_words(self.codes[start:stop].to(compute_device))
                scales = self.row_scales[start:stop].to(device=compute_device, dtype=torch.float64)
                scales = scales.repeat_interleave(self.nblocks)
                blocks, _ = self.decode_words(words, scales, gains, tables, dtype=torch.float64)
                decoded = blocks.reshape(rows, self.nblocks * DIM)
                if self.tail_len:
                    decoded = torch.cat((decoded, self.tail[start:stop].to(compute_device)), dim=1)
            else:
                decoded = self.tail[start:stop].to(device=compute_device, dtype=torch.float64)

            rotated = decoded.reshape(rows, self.rotation_k, self.rotation_m)
            if self.rotation_k > 1:
                rotated = (rotated.transpose(1, 2) @ small).transpose(1, 2)
            restored = _wht(rotated, inplace=True).reshape(rows, self.in_features) * signs
            weight[start:stop].copy_(cast_fp64_to_dtype(restored, target_dtype))
        return weight

    def _rotate_activations(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        y = x.reshape(-1, self.in_features) * self.rotation_signs
        y = y.reshape(y.shape[0], self.rotation_k, self.rotation_m)
        y = _wht(y, inplace=True)
        if self.rotation_k > 1:
            y = y.transpose(1, 2) @ self.rotation_small.t()
            y = y.transpose(1, 2)
        return y.reshape(shape)

    def _validate_input_width(self, x: torch.Tensor) -> None:
        if x.ndim == 0:
            raise ValueError("Linear input must have at least one dimension")
        if x.shape[-1] != self.in_features:
            raise RuntimeError(
                f"{type(self).__name__}({self.name}) expected input width "
                f"{self.in_features}, got {x.shape[-1]}."
            )

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input_width(x)
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)

        dtype = x.dtype
        with fp32_epilogue_context(x.device.type):
            # ``rotation_signs`` is FP32, so the elementwise multiply already
            # produces the wide working activation for FP16/BF16 inputs. A
            # separate ``to`` cast only adds a full activation-sized copy.
            # Dtypes wider than FP32 keep the old narrowing behavior.
            working = (
                x
                if x.dtype in (torch.float16, torch.bfloat16, torch.float32)
                else x.to(torch.float32)
            )
            x_rot = self._rotate_activations(working)
            if self.nblocks:
                x_main = x_rot[..., : self.nblocks * DIM]
                tile_rows = self._decode_tile_rows()
                if tile_rows >= self.out_features:
                    out = torch.nn.functional.linear(x_main, self._decode_weights())
                else:
                    tiles = []
                    for start in range(0, self.out_features, tile_rows):
                        end = min(start + tile_rows, self.out_features)
                        weight = self._decode_rows(start, end)
                        tiles.append(torch.nn.functional.linear(x_main, weight))
                        del weight
                    out = torch.cat(tiles, dim=-1)
                    del tiles
            else:
                out = torch.zeros(
                    (*x_rot.shape[:-1], self.out_features),
                    dtype=torch.float32,
                    device=x.device,
                )
            if self.tail_len:
                out.add_(torch.nn.functional.linear(
                    x_rot[..., self.nblocks * DIM :], self.tail.float()
                ))
            if self.bias is not None:
                out.add_(self.bias.float())
            # Release the rotated activation and its view before the final
            # dtype cast allocates the public output.
            x_main = None
            x_rot = None
        if self.adapter is not None:
            out = self.adapter.apply(x=x, out=out)
        return out.to(dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={getattr(self, 'bias', None) is not None}, nblocks={self.nblocks}, "
            f"tail={self.tail_len}, search_effort={self.search_effort}"
        )

    @classmethod
    def _validate(
        cls,
        bits: int = 2,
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
        if int(bits) != 2:
            return False, NotImplementedError(
                f"{cls} only supports the fixed 2-bit Tetra format: actual bits = {bits}"
            )
        return True, None
