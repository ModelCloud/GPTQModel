# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Portable Torch runtime for Tetra (arXiv:2609.35465) checkpoints."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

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
from ...utils.hadamard_numerics import (
    hadamard_autograd,
    hadamard_functional,
    row_scales,
)
from . import WeightOnlyQuantLinear
from ._adapter_output import finish_adapter
from ._checkpoint_layout import tetra_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import cast_fp64_to_dtype, fp32_epilogue_context
from ._pack_validation import prepare_pack_bias, validate_pack_tensor


def _wht(x: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
    """Scaled Walsh-Hadamard transform along the last axis.

    ``inplace`` lets a caller that owns ``x`` donate its storage as one of the
    two butterfly buffers. The differentiable path ignores it so autograd
    keeps the original functional graph.
    """

    n = x.shape[-1]
    if n == 1:
        return x / math.sqrt(n)
    if torch.is_grad_enabled() and x.requires_grad:
        return hadamard_autograd(x, n, True)
    if torch.compiler.is_compiling():
        return hadamard_functional(x, n, True)
    source = x if x.is_contiguous() else x.contiguous()
    shape = source.shape
    flat = source.reshape(-1, n)
    pre, post = row_scales(flat, n)
    pre = pre.reshape(shape[:-1])
    post = post.reshape(shape[:-1])
    if inplace:
        source.mul_(pre.unsqueeze(-1))
        current = source
    else:
        current = source * pre.unsqueeze(-1)
    result = torch.empty_like(source)
    spare = current
    width = 1
    while width < n:
        src = current.view(*shape[:-1], n // (2 * width), 2, width)
        dst = result.view(*shape[:-1], n // (2 * width), 2, width)
        torch.add(src[..., 0, :], src[..., 1, :], out=dst[..., 0, :])
        torch.sub(src[..., 0, :], src[..., 1, :], out=dst[..., 1, :])
        current = result
        result, spare = spare, result
        width *= 2
    current.div_(math.sqrt(n))
    current.mul_(post.unsqueeze(-1))
    return current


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

    # The full-graph CPU compile probe reaches Inductor with PyTorch 2.15.
    # Any width is divisible by 1.  `validate` additionally bounds the odd
    # rotation factor (TETRA_MAX_ROTATION_K), because `rotation_small` is a
    # dense k x k checkpoint payload.

    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.TETRA_TORCH,),
        methods=(METHOD.TETRA,),
        formats={FORMAT.TETRA: 100},
        bits=(2,),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_level_by_device={"cpu": COMPILE_LEVEL.INDUCTOR},
        compile_eager_reason="Tetra uses eager generation pending a static-cache generation benchmark.",
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU, DEVICE.MPS),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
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
            backend=backend or self.CONSTRAINTS.backends[0],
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
        context = f"{type(self).__name__} `{self.name}`"
        if self.rotation_m * self.rotation_k != self.in_features:
            raise ValueError(
                f"{context}: rotation factors do not span in_features."
            )
        required = [
            self.CODE_BUFFER,
            "row_scales",
            "gain_centroids",
            "rotation_signs",
            "rotation_small",
        ]
        if self.tail_len:
            required.append("tail")
        for name in required:
            if not isinstance(getattr(self, name, None), torch.Tensor):
                raise ValueError(f"{context}: missing buffer `{name}`.")
        tail = getattr(self, "tail", None) if self.tail_len else None
        self._validate_payload_tensors(
            context=context,
            codes=getattr(self, self.CODE_BUFFER, None),
            row_scales=getattr(self, "row_scales", None),
            gain_centroids=getattr(self, "gain_centroids", None),
            rotation_signs=getattr(self, "rotation_signs", None),
            rotation_small=getattr(self, "rotation_small", None),
            tail=tail,
            bias=getattr(self, "bias", None),
            validate_dtypes=False,
        )

    def _validate_payload_tensors(
        self,
        *,
        context: str,
        codes,
        row_scales,
        gain_centroids,
        rotation_signs,
        rotation_small,
        tail,
        bias=None,
        validate_dtypes: bool = True,
    ) -> None:
        code_dtype = torch.uint8 if validate_dtypes else None
        float_dtype = torch.float32 if validate_dtypes else None
        validate_pack_tensor(
            codes,
            context=context,
            field=self.CODE_BUFFER,
            shape=(self.out_features, self.nblocks, 6),
            dtype=code_dtype,
        )
        validate_pack_tensor(
            row_scales,
            context=context,
            field="row_scales",
            shape=(self.out_features,),
            dtype=float_dtype,
        )
        validate_pack_tensor(
            gain_centroids,
            context=context,
            field="gain_centroids",
            shape=(2,),
            dtype=float_dtype,
        )
        validate_pack_tensor(
            rotation_signs,
            context=context,
            field="rotation_signs",
            shape=(self.in_features,),
            dtype=float_dtype,
        )
        validate_pack_tensor(
            rotation_small,
            context=context,
            field="rotation_small",
            shape=(self.rotation_k, self.rotation_k),
            dtype=float_dtype,
        )
        if self.tail_len or tail is not None:
            validate_pack_tensor(
                tail,
                context=context,
                field="tail",
                shape=(self.out_features, self.tail_len),
                dtype=float_dtype,
            )
        if bias is not None:
            validate_pack_tensor(
                bias,
                context=context,
                field="bias",
                shape=(self.out_features,),
                dtype=float_dtype,
            )
        for name in ("row_scales", "gain_centroids"):
            tensor = row_scales if name == "row_scales" else gain_centroids
            if not bool((torch.isfinite(tensor) & (tensor > 0)).all()):
                raise ValueError(
                    f"{context}: buffer `{name}` must be "
                    "finite and positive."
                )
        signs = rotation_signs
        magnitude = signs.abs()
        if not bool(((magnitude >= self.MIN_ROTATION_MAGNITUDE) & (magnitude <= 1)).all()):
            raise ValueError(
                f"{context}: buffer `rotation_signs` must "
                f"have magnitudes in [{self.MIN_ROTATION_MAGNITUDE}, 1]."
            )
        small = rotation_small
        if not bool((torch.isfinite(small) & (small.abs() <= 1.0 + 1e-5)).all()):
            raise ValueError(
                f"{context}: buffer `rotation_small` must be "
                "finite with entries in [-1, 1]."
            )
        if tail is not None and not bool(torch.isfinite(tail).all()):
            raise ValueError(
                f"{context}: buffer `tail` contains non-finite values."
            )
        if bias is not None and bias.device.type != "meta":
            if not bool(torch.isfinite(bias).all()):
                raise ValueError(
                    f"{context}: bias contains non-finite values."
                )
        self._validate_packed_codes(codes, gain_centroids)
        self._validate_decoded_range(
            codes=codes,
            row_scales=row_scales,
            gain_centroids=gain_centroids,
        )

    def _validate_packed_codes(self, codes: torch.Tensor, gain_centroids: torch.Tensor) -> None:
        """Tetra accepts every 48-bit word. Subclasses may reserve some values."""

    def _validate_decoded_range(self, *, codes=None, row_scales=None, gain_centroids=None) -> None:
        """Reject row/gain products whose FP32 decode overflows."""

        codes = self.codes if codes is None else codes
        row_scales = self.row_scales if row_scales is None else row_scales
        gain_centroids = self.gain_centroids if gain_centroids is None else gain_centroids
        if (
            codes.device.type == "meta"
            or row_scales.device.type == "meta"
            or gain_centroids.device.type == "meta"
            or row_scales.numel() == 0
            or gain_centroids.numel() == 0
        ):
            return
        row_max = float(row_scales.double().amax().item())
        gain_max = float(gain_centroids.double().amax().item())
        safe_limit = float(torch.finfo(torch.float32).max) * (1.0 - 2.0**-20)
        if row_max * gain_max <= safe_limit:
            return
        block = self.nblocks * DIM
        chunk = max(1, (1 << 20) // max(1, block))
        tables = self.codec_tables(codes.device)
        row_scales = row_scales.to(device=codes.device)
        gain_centroids = gain_centroids.to(device=codes.device)
        for start in range(0, self.out_features, chunk):
            end = min(self.out_features, start + chunk)
            decoded = self._decode_tensor_rows(
                codes, row_scales, gain_centroids, tables, start, end
            )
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
        context = f"{type(self).__name__} `{self.name}`"
        bias = None if linear is None else getattr(linear, "bias", None)
        if (
            tetra_result.rotation_m != self.rotation_m
            or tetra_result.rotation_k != self.rotation_k
        ):
            raise ValueError(
                f"{context}: rotation factors ({tetra_result.rotation_m}, "
                f"{tetra_result.rotation_k}) do not match ({self.rotation_m}, "
                f"{self.rotation_k})."
            )
        self._validate_payload_tensors(
            context=context,
            codes=tetra_result.codes,
            row_scales=tetra_result.row_scales,
            gain_centroids=tetra_result.gain_centroids,
            rotation_signs=tetra_result.rotation_signs,
            rotation_small=tetra_result.rotation_small,
            tail=tetra_result.tail,
        )
        stored_bias = None
        if bias is not None:
            if hasattr(self, "codes") and getattr(self, "bias", None) is None:
                raise ValueError(
                    f"{context}: received a bias but the module was built without one."
                )
            stored_bias = prepare_pack_bias(bias, context=context, out_features=self.out_features)

        allocate = not hasattr(self, "codes")
        device = torch.get_default_device() if allocate else self.codes.device
        codes = tetra_result.codes.to(device=device)
        row_scales = tetra_result.row_scales.to(device=device)
        gain_centroids = tetra_result.gain_centroids.to(device=device)
        rotation_signs = tetra_result.rotation_signs.to(device=device)
        rotation_small = tetra_result.rotation_small.to(device=device)
        tail = tetra_result.tail.to(device=device) if self.tail_len else None
        if stored_bias is not None:
            stored_bias = stored_bias.to(device=device)
        if allocate:
            self._allocate_buffers(bias=bias is not None)
        self.codes.data.copy_(codes)
        self.row_scales.data.copy_(row_scales)
        self.gain_centroids.data.copy_(gain_centroids)
        self.rotation_signs.data.copy_(rotation_signs)
        self.rotation_small.data.copy_(rotation_small)
        if self.tail_len:
            self.tail.data.copy_(tail)
        if stored_bias is not None:
            self.bias.data.copy_(stored_bias)
        self.clear_weight_cache()

    @staticmethod
    def _unpack_codes(codes: torch.Tensor) -> torch.Tensor:
        codes = codes.to(torch.int64)
        words = torch.zeros(codes.shape[:-1], dtype=torch.int64, device=codes.device)
        for index in range(6):
            words |= codes[..., index] << (8 * index)
        return words.reshape(-1)

    def _unpack_words(self, codes: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self._unpack_codes(self.codes if codes is None else codes)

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

    def _decode_tensor_rows(
        self,
        codes: torch.Tensor,
        row_scales: torch.Tensor,
        gain_centroids: torch.Tensor,
        tables,
        start: int,
        end: int,
    ) -> torch.Tensor:
        if self.nblocks == 0:
            return torch.empty(
                (end - start, 0), dtype=torch.float32, device=codes.device
            )
        words = self._unpack_codes(codes[start:end])
        scales = (
            row_scales[start:end]
            .unsqueeze(1)
            .expand(end - start, self.nblocks)
            .reshape(-1)
        )
        if codes.device.type == "cpu":
            # The blockwise decoder is tuned for CPU caches and avoids the
            # int64 point copy on the tiled path.
            weights = self.decode_weights(
                words,
                scales,
                gain_centroids.float(),
                tables,
            )
        else:
            # Accelerators run the vectorized gather an order of magnitude
            # faster, and it matches the full-layer decode exactly.
            weights, _ = self.decode_words(
                words,
                scales,
                gain_centroids.float(),
                tables,
            )
        return weights.reshape(end - start, self.nblocks * DIM)

    def _decode_rows(self, start: int, end: int) -> torch.Tensor:
        return self._decode_tensor_rows(
            self.codes,
            self.row_scales,
            self.gain_centroids,
            self._get_tables(),
            start,
            end,
        )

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
                blocks, points = self.decode_words(words, scales, gains, tables, dtype=torch.float64)
                del words, scales, points
                decoded = blocks.reshape(rows, self.nblocks * DIM)
                del blocks
                if self.tail_len:
                    decoded = torch.cat((decoded, self.tail[start:stop].to(compute_device)), dim=1)
            else:
                decoded = self.tail[start:stop].to(device=compute_device, dtype=torch.float64)

            rotated = decoded.reshape(rows, self.rotation_k, self.rotation_m)
            if self.rotation_k > 1:
                rotated = (rotated.transpose(1, 2) @ small).transpose(1, 2)
            restored = _wht(rotated, inplace=True).reshape(rows, self.in_features) * signs
            weight[start:stop].copy_(cast_fp64_to_dtype(restored, target_dtype))
            # Drop all FP64 views before the next tile allocates its lattice points.
            del decoded, rotated, restored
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
                    out = torch.empty(
                        (*x_rot.shape[:-1], self.out_features),
                        dtype=torch.float32,
                        device=x.device,
                    )
                    flat_x = x_rot.reshape(-1, self.in_features)[
                        :, : self.nblocks * DIM
                    ]
                    flat_out = out.reshape(-1, self.out_features)
                    for start in range(0, self.out_features, tile_rows):
                        end = min(start + tile_rows, self.out_features)
                        weight = self._decode_rows(start, end)
                        flat_out[:, start:end].addmm_(
                            flat_x, weight.t(), beta=0.0, alpha=1.0
                        )
                        del weight
            else:
                flat_x = None
                flat_out = None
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
            flat_x = None
            flat_out = None
            x_rot = None
        return finish_adapter(x, out, self.adapter, output_dtype=dtype)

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
