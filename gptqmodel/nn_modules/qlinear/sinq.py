# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Portable SINQ inference kernel.

The checkpoint stores ordinary GPTQ-shaped ``qweight`` / ``qzeros`` /
``scales`` / ``g_idx`` tensors plus one input-column ``sinq_scale``.  The
stored affine scale already includes SINQ's output-row scale. The 1D affine
forward passes the column scale into the shared GPTQ Torch fast paths (fused
GEMV, small-M GEMM and streaming decoder); 2D tiling and the codebook paths
decode bounded output-column tiles and reduce each one in wide precision, so
no forward materializes the full-layer weight.

With one-dimensional tiling ``sinq_scale`` is ``[in_features]``. With
two-dimensional tiling it is ``[ceil(out_features / group_size),
in_features]`` and each row block uses its own input-column scale.
"""

from __future__ import annotations

import math

import torch
from torch.nn.modules.conv import _ConvNd

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints
from gptqmodel_torch.layout import is_transformers_conv1d

from ...adapter.adapter import Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD, SINQ_SUPPORTED_GROUP_SIZES
from ...quantization.sinq import codebook_tensor, normalize_sinq_codebook
from ...utils.backend import BACKEND
from ._adapter_output import finish_adapter
from ._checkpoint_layout import TensorRule, _effective_group_size, gptq_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._decode_dtype import decode_dtype_for_scales, scale_magnitude_extremes
from ._g_idx import canonical_g_idx
from ._runtime_cache import tensor_cache_key
from .torch import TorchLinear


def validate_sinq_scale(
    scale: torch.Tensor,
    in_features: int,
    name: str,
    *,
    out_features: int | None = None,
    tile_rows: int | None = None,
) -> None:
    """Validate a 1D or 2D SINQ column scale against the layer geometry."""

    if not isinstance(scale, torch.Tensor) or scale.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError(
            f"{name} must be an FP16, BF16 or FP32 tensor, got "
            f"{getattr(scale, 'dtype', type(scale).__name__)}."
        )
    if scale.ndim == 1:
        expected = (in_features,)
    elif scale.ndim == 2:
        if out_features is None or tile_rows is None or int(tile_rows) <= 0:
            raise ValueError(
                f"{name} is a 2D SINQ column scale, but the layer geometry is unknown."
            )
        expected = (math.ceil(int(out_features) / int(tile_rows)), in_features)
    else:
        raise ValueError(f"{name} must be a 1D or 2D tensor.")
    if tuple(scale.shape) != expected:
        raise ValueError(f"{name} must have shape {expected}, got {tuple(scale.shape)}.")
    if not bool((torch.isfinite(scale) & (scale > 0)).all()):
        raise ValueError(f"{name} values must be finite and positive.")


def validate_sinq_zero(
    zero: torch.Tensor,
    num_groups: int,
    out_features: int,
    name: str,
) -> None:
    if zero.shape != (num_groups, out_features) or zero.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError(
            f"{name} must be an FP16, BF16 or FP32 tensor of shape "
            f"({num_groups}, {out_features})."
        )
    if not bool(torch.isfinite(zero).all()):
        raise ValueError(f"{name} values must be finite.")


class SinqLinear(TorchLinear):
    """SINQ weight-only linear backed by the portable GPTQ Torch decoder."""

    tp_layout = None

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "in_out"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32

    # 2/4/8-bit layouts accept any width; 3-bit additionally requires
    # 32-aligned axes (`GPTQQuantLinear.packed_dimension_error`).


    QUANT_TYPE = "sinq"

    # At most 2^20 FP32 values (~4 MiB) of decoded weight per forward tile.
    DECODE_TILE_VALUES = 1 << 20
    # Codebook distance chunks target at most 2^20 FP32 values (~4 MiB), but
    # keep at least 24 input columns so wide output layers do not degrade into
    # tiny per-column launches.  The floor bounds the plane by 24 * out * levels.
    CODEBOOK_DISTANCE_VALUES = 1 << 20
    CODEBOOK_DISTANCE_MIN_COLS = 24
    # At most 8 MiB of FP32 activation scratch per row chunk in tiled forward.
    DECODE_ACT_CHUNK_BYTES = 8 * 1024 * 1024
    # CPU GEMM loses more to repeated launch overhead, so chunk twice as wide.
    DECODE_ACT_CHUNK_BYTES_CPU = 16 * 1024 * 1024

    PACK_ARGS = ("scales", "zeros", "g_idx", "s_extra", "codes")
    CHECKPOINT_REQUIRED_BUFFERS = ("qweight", "scales", "qzeros", "sinq_scale")
    CHECKPOINT_EXACT_DTYPE_BUFFERS = ("scales", "bias", "sinq_scale", "sinq_zero")

    TRAITS = frozenset({
        KERNEL_TRAIT.REQUIRES_FORMAT_V2,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
        KERNEL_FEATURE.PARTIAL_GROUPS,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.GPTQ_TORCH,),
        methods=(METHOD.SINQ,),
        formats={FORMAT.SINQ: 20},
        bits=(2, 3, 4, 8),
        group_sizes=tuple(SINQ_SUPPORTED_GROUP_SIZES),
        desc_act=(False,),
        sym=(False,),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="The first SINQ version keeps the portable Torch decode and does not "
            "opt into static-cache auto-compile; no compiled-generation win has "
            "been established for this path.",
    )

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        rules = gptq_tensor_rules(module_config)
        in_features = int(module_config["in_features"])
        options = module_config.get("options") or {}
        if not isinstance(options, dict):
            options = dict(options)
        tiling_mode = str(options.get("tiling_mode", "1d")).strip().lower()
        if tiling_mode == "2d":
            tile_rows = _effective_group_size(
                in_features, module_config.get("group_size")
            )
            shape = (
                math.ceil(int(module_config["out_features"]) / tile_rows),
                in_features,
            )
        else:
            shape = (in_features,)
        rules["sinq_scale"] = TensorRule.fixed(
            shape,
            (torch.float16, torch.bfloat16, torch.float32),
        )
        codebook = normalize_sinq_codebook(options.get("codebook", "uniform"))
        if codebook != "uniform":
            out_features = int(module_config["out_features"])
            group_size = module_config.get("group_size")
            groups = (
                1
                if group_size in (None, -1)
                else math.ceil(in_features / int(group_size))
            )
            rules["sinq_zero"] = TensorRule.fixed(
                (groups, out_features),
                (torch.float16, torch.bfloat16, torch.float32),
            )
        return rules

    def __init__(
        self,
        bits: int,
        group_size: int,
        desc_act: bool,
        sym: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        format=None,
        codebook: str = "uniform",
        tiling_mode: str = "1d",
        **kwargs,
    ):
        if format not in (None, FORMAT.SINQ):
            raise ValueError(f"SinqLinear requires the SINQ checkpoint format, got {format!r}.")
        codebook = normalize_sinq_codebook(codebook)
        if codebook == "nf4" and bits != 4:
            raise ValueError(f"SinqLinear: codebook='nf4' requires bits=4, got {bits}.")
        if codebook == "nf3" and bits != 3:
            raise ValueError(f"SinqLinear: codebook='nf3' requires bits=3, got {bits}.")
        self.codebook = codebook
        tiling_mode = str(tiling_mode).strip().lower()
        if tiling_mode not in ("1d", "2d"):
            raise ValueError(
                f"SinqLinear requires tiling_mode '1d' or '2d', got {tiling_mode!r}."
            )
        self.tiling_mode = tiling_mode
        super().__init__(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            adapter=adapter,
            register_buffers=register_buffers,
            format=FORMAT.SINQ,
            **kwargs,
        )
        if self.tiling_mode == "2d":
            initial_scale = torch.ones(
                (math.ceil(self.out_features / self.sinq_tile_rows), self.in_features),
                dtype=torch.float32,
            )
        else:
            initial_scale = torch.ones(self.in_features, dtype=torch.float32)
        self.register_buffer(
            "sinq_scale",
            initial_scale,
            persistent=True,
        )
        if self.codebook != "uniform":
            groups = math.ceil(self.in_features / self.group_size)
            self.register_buffer(
                "sinq_zero",
                torch.zeros((groups, self.out_features), dtype=torch.float32),
                persistent=True,
            )

    def checkpoint_required_buffers(self):
        required = super().checkpoint_required_buffers()
        if self.codebook != "uniform" and "sinq_zero" not in required:
            required = required + ("sinq_zero",)
        return required

    @property
    def sinq_tile_rows(self) -> int:
        """Output rows covered by one 2D tile (``group_size`` for SINQ)."""

        group_size = self.group_size
        return self.in_features if group_size is None or group_size <= 0 else int(group_size)

    @torch.no_grad()
    @torch.inference_mode(False)
    def pack(
        self,
        linear,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor | None = None,
        block_in: int = 8192,
        workers: int = 1,
        s_extra: torch.Tensor | None = None,
        codes: torch.Tensor | None = None,
    ):
        """Pack SINQ operands, optionally using fitted NF4/NF3 indices in [out, in] order."""

        if s_extra is None:
            raise ValueError(
                "SinqLinear.pack requires `s_extra` (the per-input-channel "
                "SINQ scale). Pass `q_scales_extra` through `pack_module` or "
                "`scales_extra` through `hf_pack_layer`."
            )
        scale = torch.as_tensor(s_extra, dtype=torch.float32, device="cpu")
        if self.tiling_mode == "2d":
            expected = (
                math.ceil(self.out_features / self.sinq_tile_rows)
                * self.in_features
            )
            if scale.numel() != expected:
                raise ValueError(
                    "SinqLinear.pack s_extra must contain "
                    f"{expected} values for 2D tiling, got {scale.numel()}."
                )
            scale = scale.reshape(
                math.ceil(self.out_features / self.sinq_tile_rows),
                self.in_features,
            )
        else:
            if scale.numel() != self.in_features:
                raise ValueError(
                    "SinqLinear.pack s_extra must contain "
                    f"{self.in_features} values, got {scale.numel()}."
                )
            scale = scale.reshape(self.in_features)
        validate_sinq_scale(
            scale,
            self.in_features,
            "SinqLinear.pack s_extra",
            out_features=self.out_features,
            tile_rows=self.sinq_tile_rows,
        )

        # Packing runs on CPU. Callers such as a direct quantizer handoff may
        # still hold the affine tensors on the quantization device, so move
        # every operand before either packer allocates its CPU intermediates.
        scales = scales.detach().to(device="cpu")
        zeros = zeros.detach().to(device="cpu")
        if g_idx is None:
            # `group_size=-1` means one group spanning every input channel.
            # Derive the canonical mapping instead of dividing by the raw
            # sentinel: `arange // -1` yields negative group indices, which
            # address the wrong scale row. The base constructor normally
            # normalizes the sentinel, but a caller or an older runtime can
            # still set the raw value on the module.
            if self.group_size == -1:
                self.group_size = self.in_features
            g_idx = canonical_g_idx(
                self.in_features,
                self.group_size,
                device="cpu",
                dtype=torch.int32,
            )
        else:
            g_idx = g_idx.detach().to(device="cpu")

        if self.codebook == "uniform":
            if codes is not None:
                raise ValueError("SinqLinear.pack only accepts explicit codes for NF4 or NF3.")
            # The shared block packer is the fastest path, but it requires both
            # matrix axes to be 32-aligned. SINQ's GPTQ-shaped layout can store
            # partial final words on either axis for 2/4/8-bit weights. Use the
            # original packer for those widths.
            if self.in_features % 32 == 0 and self.out_features % 32 == 0:
                super().pack(
                    linear=linear,
                    scales=scales,
                    zeros=zeros,
                    g_idx=g_idx,
                    block_in=block_in,
                    workers=workers,
                )
            else:
                self.pack_original(
                    linear=linear,
                    scales=scales,
                    zeros=zeros,
                    g_idx=g_idx,
                )
        else:
            self._pack_codebook(
                linear=linear,
                scales=scales,
                zeros=zeros,
                g_idx=g_idx,
                block_in=block_in,
                workers=workers,
                codes=codes,
            )

        self.register_buffer("sinq_scale", scale.clone(), persistent=True)

    def _codebook_source(
        self,
        linear,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor,
    ):
        """Prepare bounded metadata for recovering codebook indices."""

        weight = linear.weight.detach()
        if isinstance(linear, _ConvNd):
            weight = weight.flatten(1)
        if is_transformers_conv1d(linear):
            weight = weight.T
        device = torch.device("cpu")
        scales_g = (
            scales.detach().to(device=device, dtype=torch.float32).T.contiguous()
        )
        zeros_g = (
            zeros.detach().to(device=device, dtype=torch.float32).T.contiguous()
        )
        g_idx = g_idx.detach().to(device=device, dtype=torch.int64)
        levels = codebook_tensor(self.codebook, device=device, dtype=torch.float32)
        return weight, scales_g, zeros_g, g_idx, levels

    def _codebook_codes(
        self,
        weight: torch.Tensor,
        scales_g: torch.Tensor,
        zeros_g: torch.Tensor,
        g_idx: torch.Tensor,
        levels: torch.Tensor,
        start: int,
        stop: int,
    ) -> torch.Tensor:
        """Recover NF4/NF3 level indices for input columns ``[start, stop)``.

        The source weight is widened to FP32 and compared with every codebook
        level one input-column chunk at a time.  The distance plane is bounded
        by :data:`CODEBOOK_DISTANCE_VALUES` (or one minimum-width column chunk
        for wide outputs), and only the requested input columns are returned
        as one-byte indices.
        """

        out_features = int(weight.shape[0])
        codes = torch.empty(
            (out_features, stop - start),
            dtype=torch.uint8,
            device="cpu",
        )
        chunk = max(
            1,
            self.CODEBOOK_DISTANCE_VALUES
            // max(out_features * levels.numel(), 1),
        )
        chunk = max(chunk, min(self.CODEBOOK_DISTANCE_MIN_COLS, stop - start))
        for col_start in range(start, stop, chunk):
            col_stop = min(col_start + chunk, stop)
            group = g_idx[col_start:col_stop].long()
            step = scales_g[group]
            zero = zeros_g[group]
            chunk_weight = weight[:, col_start:col_stop].T.to(
                device="cpu", dtype=torch.float32
            )
            normalized = chunk_weight / step + zero
            del chunk_weight
            distances = normalized.unsqueeze(-1).sub(levels)
            distances.abs_()
            nearest = distances.argmin(dim=-1)
            del distances
            codes[:, col_start - start : col_stop - start] = nearest.T.to(
                torch.uint8
            )
        return codes

    def _pack_codebook(
        self,
        *,
        linear,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor,
        block_in: int,
        workers: int,
        codes: torch.Tensor | None,
    ) -> None:
        """Pack explicit codebook indices without a full FP32 weight copy.

        The shared packers only accept explicit integer codes as an int32
        matrix or quantize a dense FP32 source weight.  The codebook path
        therefore packs its uint8 indices in input-axis blocks with the same
        word packers the shared packers use, so the packed ``qweight`` bytes
        are unchanged while the full FP32 source and int32 code planes are
        gone.
        """

        if codes is not None:
            shape = (self.out_features, self.in_features)
            if codes.shape != shape or codes.dtype != torch.uint8:
                raise ValueError(
                    f"SinqLinear.pack codes must have shape {shape} and dtype uint8."
                )
            codes = codes.detach()
        else:
            codes = None

        from . import (
            _pack_block_block_in,
            _pack_codes_to_words,
            _pack_original_block_rows,
            _pack_rows_3,
            _pack_shifts,
            _scales_for_storage,
        )

        in_features = int(self.in_features)
        out_features = int(self.out_features)
        bits = int(self.bits)
        word_bits = int(self.pack_dtype_bits)
        group_size = int(self.group_size or in_features)
        if group_size <= 0:
            group_size = in_features
        num_groups = (in_features + group_size - 1) // group_size
        expected_table = (out_features, num_groups)
        if tuple(scales.shape) != expected_table:
            raise ValueError(
                f"scales must have shape {expected_table} in [out, groups] order, "
                f"got {tuple(scales.shape)}"
            )
        if tuple(zeros.shape) != expected_table:
            raise ValueError(
                f"zeros must have shape {expected_table} in [out, groups] order, "
                f"got {tuple(zeros.shape)}"
            )
        if g_idx.ndim != 1 or g_idx.numel() != in_features:
            raise ValueError(
                f"g_idx must be one-dimensional with length {in_features}, "
                f"got shape {tuple(g_idx.shape)}"
            )
        g_long = g_idx.detach().to(device="cpu", dtype=torch.int64)
        g_neg = g_long < 0
        if bool(g_neg.any()):
            g_long = g_long.clone()
            g_long[g_neg] += num_groups
        if g_long.numel() and (
            int(g_long.min()) < 0 or int(g_long.max()) >= num_groups
        ):
            raise IndexError(
                "pack_block: g_idx values out of range after normalization "
                f"(min={int(g_long.min())}, max={int(g_long.max())}, groups={num_groups})."
            )

        if bits == 3:
            if in_features % 32 != 0:
                raise ValueError(
                    "3-bit packing expects a 32-aligned input width, "
                    f"got in_features={in_features}"
                )
            if out_features % 32 != 0:
                raise ValueError(
                    "3-bit packing requires out_features to be divisible by 32, "
                    f"got out_features={out_features}"
                )
        elif bits != 4:
            raise NotImplementedError(f"SINQ codebook packing does not support bits={bits}")

        # Reproduce the shared packer's output exactly, but consume one uint8
        # input-column block at a time.
        if codes is None:
            weight, scales_g, zeros_g, g_idx_cpu, levels = self._codebook_source(
                linear, scales, zeros, g_idx
            )
        else:
            weight = scales_g = zeros_g = g_idx_cpu = levels = None
        code_limit = 1 << bits

        def _get_codes(start: int, stop: int) -> torch.Tensor:
            if codes is not None:
                block = codes[:, start:stop]
                if block.device.type != "cpu":
                    block = block.to(device="cpu")
                if block.numel() and bool((block >= code_limit).any()):
                    raise ValueError(
                        f"SinqLinear.pack codes exceed the {bits}-bit codebook range."
                    )
                return block
            return self._codebook_codes(
                weight, scales_g, zeros_g, g_idx_cpu, levels, start, stop
            )

        qweight_rows = math.ceil(in_features * bits / word_bits)
        qweight = torch.empty((qweight_rows, out_features), dtype=torch.int32)
        aligned = in_features % 32 == 0 and out_features % 32 == 0
        def _run_blocks(ranges, pack_block):
            workers_eff = max(1, min(int(workers or 1), len(ranges)))
            if workers_eff == 1:
                for i0, i1 in ranges:
                    pack_block(i0, i1)
                return
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(
                max_workers=workers_eff, thread_name_prefix="pack codebook"
            ) as ex:
                futures = [ex.submit(pack_block, i0, i1) for i0, i1 in ranges]
                for future in futures:
                    future.result()

        if bits == 4:
            pack_factor = word_bits // bits
            shifts = _pack_shifts(bits, pack_factor)
            aligned_in = (in_features // pack_factor) * pack_factor
            block = (
                _pack_block_block_in(out_features, block_in, word_bits)
                if aligned
                else _pack_original_block_rows(out_features, pack_factor)
            )
            block = max(pack_factor, (block // pack_factor) * pack_factor)
            ranges = [
                (i0, min(i0 + block, aligned_in))
                for i0 in range(0, aligned_in, block)
            ]

            def pack_block(i0, i1):
                chunk = _get_codes(i0, i1).T.contiguous()
                packed = _pack_codes_to_words(
                    chunk, pack_factor, word_bits, shifts
                )
                dst = i0 // pack_factor
                qweight[dst:dst + packed.shape[0]] = packed

            _run_blocks(ranges, pack_block)
            if aligned_in < in_features:
                first_row = aligned_in // pack_factor
                qweight[first_row:qweight_rows] = 0
                tail = _get_codes(aligned_in, in_features).T.to(torch.int32).contiguous()
                for lane in range(in_features - aligned_in):
                    qweight[first_row] |= tail[lane] << (bits * lane)
        else:
            block = (
                _pack_block_block_in(out_features, block_in, word_bits)
                if aligned
                else _pack_original_block_rows(out_features, 32)
            )
            block = max(32, (block // 32) * 32)
            ranges = [
                (i0, min(i0 + block, in_features))
                for i0 in range(0, in_features, block)
            ]

            def pack_block(i0, i1):
                chunk = _get_codes(i0, i1).T.contiguous()
                packed = _pack_rows_3(chunk)
                dst = (i0 // 32) * 3
                qweight[dst:dst + packed.shape[0]] = packed

            _run_blocks(ranges, pack_block)

        qzeros = torch.zeros(
            (num_groups, math.ceil(out_features * bits / word_bits)),
            dtype=torch.int32,
        )
        real_scales = (
            scales.detach().to(device="cpu", dtype=torch.float32).T.contiguous()
        )
        real_zero = (
            zeros.detach().to(device="cpu", dtype=torch.float32).T.contiguous()
        )
        stored_scales = _scales_for_storage(
            real_scales, name=f"{self.name}.scales"
        )

        bias = getattr(linear, "bias", None)
        self._register_pack_g_idx(g_idx)
        self.register_buffer("scales", stored_scales)
        if bias is not None:
            self.register_buffer(
                "bias", bias.detach().to(device="cpu").clone()
            )
        elif not hasattr(self, "bias"):
            self.bias = None
        self.register_buffer("qweight", qweight.to(dtype=self.pack_dtype))
        self.register_buffer("qzeros", qzeros.to(dtype=self.pack_dtype))
        self.qzero_format(format=2)
        self.register_buffer("sinq_zero", real_zero)

    def post_init(self):
        validate_sinq_scale(
            self.sinq_scale,
            self.in_features,
            f"{self.name}.sinq_scale",
            out_features=self.out_features,
            tile_rows=self.sinq_tile_rows,
        )
        expected_dim = 2 if self.tiling_mode == "2d" else 1
        if self.sinq_scale.ndim != expected_dim:
            raise ValueError(
                f"{self.name}.sinq_scale must be {expected_dim}D for "
                f"tiling_mode={self.tiling_mode!r}, got shape "
                f"{tuple(self.sinq_scale.shape)}."
            )
        if self.codebook != "uniform":
            validate_sinq_zero(
                self.sinq_zero,
                math.ceil(self.in_features / self.group_size),
                self.out_features,
                f"{self.name}.sinq_zero",
            )
        self._validate_loaded_state()
        super().post_init()
        # SINQ is inference-only; the Triton/fused gates and the streaming
        # decoder are eval-mode paths. A freshly packed module otherwise stays
        # in the constructor's training mode until the loader calls eval().
        self.eval()

    def _validate_loaded_state(self) -> None:
        scales = getattr(self, "scales", None)
        if not isinstance(scales, torch.Tensor) or scales.device.type == "meta":
            return
        if not bool((torch.isfinite(scales) & (scales > 0)).all()):
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: scales must be finite and positive."
            )
        bias = getattr(self, "bias", None)
        if bias is not None and bias.device.type != "meta":
            if not bool(torch.isfinite(bias).all()):
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: bias must be finite."
                )

    def clear_weight_cache(self):
        # The scaled-range answer depends on both the stored affine scales and
        # the input-column scale, so refresh it with the other decode caches.
        self._sinq_scaled_fit_cache = None
        super().clear_weight_cache()

    def _input_channel_scale(self):
        """Return the Sinkhorn input-column scale for the 1D affine path."""

        if self.codebook != "uniform" or self.sinq_scale.ndim != 1:
            # The fused/streaming scale argument is one value per input
            # channel; 2D tiling varies it per output-row block.
            return None
        return self.sinq_scale

    def _decoded_weight_fits(self, activation_dtype: torch.dtype) -> bool:
        """Whether both affine and folded weights fit the requested dtype."""

        if not super()._decoded_weight_fits(activation_dtype):
            return False
        if self.codebook != "uniform":
            # The codebook decoder reconstructs wide and never stages a tile
            # in the activation dtype.
            return True
        return self._scaled_decode_fits(activation_dtype)

    def _scaled_decode_fits(self, activation_dtype: torch.dtype) -> bool:
        if activation_dtype not in self._DECODE_FIT_ACTIVATIONS:
            return True

        scale = getattr(self, "sinq_scale", None)
        scales = getattr(self, "scales", None)
        if (
            scale is None
            or scales is None
            or scale.ndim not in (1, 2)
            or scale.shape[-1] != self.in_features
            or scale.device.type == "meta"
            or scales.device.type == "meta"
        ):
            return False
        cache_key = (tensor_cache_key(scale), tensor_cache_key(scales))
        cached = getattr(self, "_sinq_scaled_fit_cache", None)
        if cached is not None and cached[0] == cache_key:
            cache = cached[1]
        else:
            column_max, column_min = scale_magnitude_extremes(scale).tolist()
            affine_max, affine_min = scale_magnitude_extremes(scales).tolist()
            # Unsigned codes and zero points differ by at most maxq. Every
            # nonzero decoded weight is at least one code step times the
            # smallest nonzero factors.
            largest = column_max * affine_max * self.maxq
            smallest = column_min * affine_min
            cache = {}
            for dtype in self._DECODE_FIT_ACTIVATIONS:
                info = torch.finfo(dtype)
                # Half the smallest normal limits relative rounding error to
                # eps even for subnormals. Checking only for rounding to zero
                # would admit much larger errors near the smallest subnormal.
                cache[dtype] = largest <= info.max and smallest >= info.tiny * 0.5
            self._sinq_scaled_fit_cache = (cache_key, cache)
        return cache[activation_dtype]

    def _fused_weight_fits(self, activation_dtype: torch.dtype, *, for_gemm: bool) -> bool:
        # GEMV consumes the folded weight in FP32. GEMM casts it to the
        # activation dtype for the dot product.
        return self._decoded_weight_fits(activation_dtype if for_gemm else torch.float32)

    def _scale_operands_requires_grad(self) -> bool:
        if super()._scale_operands_requires_grad():
            return True
        scale = getattr(self, "sinq_scale", None)
        return scale is not None and scale.requires_grad

    def _extra_dispatch_state(self):
        # The scaled range answer depends on both stored scale tensors.
        scale = getattr(self, "sinq_scale", None)
        return (
            self.codebook,
            tensor_cache_key(scale),
            None if scale is None else scale.requires_grad,
        )

    def _fused_dispatch(self, x: torch.Tensor) -> tuple[bool, bool]:
        """Return the fused GEMV/GEMM decisions for this activation signature.

        A decode loop calls the same layer with the same shape and dtype on
        every token, so re-running the full gate list per token is pure
        dispatch overhead. The shared TorchLinear dispatch cache validates
        the module state and ``_extra_dispatch_state`` on every call, so flag,
        buffer and scale changes invalidate the verdict instead of going stale.
        """

        if self.codebook != "uniform" or self.sinq_scale.ndim != 1:
            # The codebook decoder is a Torch gather; no affine fused kernel
            # understands its index layout. A 2D column scale varies per
            # output-row block, which the 1D fused scale argument cannot
            # represent.
            return False, False
        gemv = TorchLinear._can_use_rocm_gemv(self, x)
        gemm = False if gemv else TorchLinear._can_use_rocm_gemm(self, x)
        return gemv, gemm

    def _can_use_rocm_gemv(self, x: torch.Tensor) -> bool:
        return self._fused_dispatch(x)[0]

    def _can_use_rocm_gemm(self, x: torch.Tensor) -> bool:
        return self._fused_dispatch(x)[1]

    def _forward(self, x, out_shape):
        if self.codebook != "uniform" or self.sinq_scale.ndim != 1:
            # The affine fused/streaming decoders do not understand codebook
            # indices, and their input-column scale is one value per input
            # channel. Decode bounded output-column tiles instead of building
            # the full-layer weight, which the wide reduction would only read
            # once.
            return self._forward_tiled(x, out_shape)
        # SINQ checkpoints carry no online rotation.
        return self._forward_dispatch(x, out_shape)

    def _decode_tile_cols(self) -> int:
        """Output columns decoded into one transient weight tile.

        The tile is the unit of scratch: ``DECODE_TILE_VALUES`` bounds the FP32
        weight it produces, and a final tile may be narrower. Nothing decoded
        here outlives the reduction that consumes it.
        """

        budget = max(1, self.DECODE_TILE_VALUES // max(self.in_features, 1))
        return min(self.out_features, budget)

    def _decode_row_chunk_rows(self, rows: int, compute_dtype: torch.dtype) -> int:
        """Rows per activation chunk in the tiled wide reduction."""

        if rows <= 0:
            return 1
        itemsize = max(1, torch.finfo(compute_dtype).bits // 8)
        bytes_per_row = max(1, self.in_features * itemsize)
        chunk_bytes = (
            self.DECODE_ACT_CHUNK_BYTES_CPU
            if self.qweight.device.type == "cpu"
            else self.DECODE_ACT_CHUNK_BYTES
        )
        budget = max(1, chunk_bytes // bytes_per_row)
        return min(rows, budget)

    def _decode_weight_tile(
        self,
        start: int,
        stop: int,
        g_idx: torch.Tensor,
        zeros: torch.Tensor | None,
    ) -> torch.Tensor:
        """Decode output columns ``[start, stop)`` into one FP32 weight tile.

        Only those columns are unpacked and gathered, so the transient weight
        is bounded by the tile instead of the full layer. The stored affine
        factors are applied here; the SINQ column scale is folded by
        :meth:`_apply_column_scale`.
        """

        device = self.qweight.device
        dtype = torch.float32
        codes = self._unpack_weight_codes(columns=(start, stop))[: self.in_features]
        sinq_zero = getattr(self, "sinq_zero", None)
        in_place = not (
            torch.is_grad_enabled()
            and (
                self.scales.requires_grad
                or (sinq_zero is not None and sinq_zero.requires_grad)
            )
        )
        if self.codebook != "uniform":
            levels = codebook_tensor(self.codebook, device=device, dtype=dtype)
            zero = self.sinq_zero[:, start:stop].to(device=device, dtype=dtype)
            scale = self.scales[:, start:stop].to(device=device, dtype=dtype)
            indices = codes.to(torch.int64).clamp_(0, levels.numel() - 1)
            if in_place:
                # Widen the indices once, then fold the gather and scale in
                # place so only one tile-sized temporary is live at a time.
                codes = None
                weight = levels[indices]
                del indices
                weight.sub_(zero[g_idx])
                weight.mul_(scale[g_idx])
            else:
                weight = (levels[indices] - zero[g_idx]) * scale[g_idx]
                del indices
        else:
            zeros = zeros[:, start:stop].to(device=device)
            scales = self.scales[:, start:stop].to(device=device)
            # Match `_dequantize_from_codes`: widen the integer lanes only when
            # the stored scale is not already FP32.
            if scales.dtype != dtype:
                scales = scales.to(dtype=dtype)
                zeros = zeros.to(dtype=dtype)
            if in_place:
                # Integer codes are exact in FP32; folding in place avoids
                # holding both the gathered difference and the product.
                weight = codes.to(dtype=dtype)
                codes = None
                weight.sub_(zeros[g_idx])
                weight.mul_(scales[g_idx])
            else:
                if scales.dtype != dtype:
                    codes = codes.to(dtype=dtype)
                weight = scales[g_idx] * (codes - zeros[g_idx])
        del codes
        return self._apply_column_scale(weight, start, stop)

    def _apply_column_scale(
        self,
        weight: torch.Tensor,
        start: int,
        stop: int,
    ) -> torch.Tensor:
        """Fold ``sinq_scale`` into one decoded tile.

        A 1D scale is one value per input channel. A 2D scale is one such row
        per output-row block, so a tile that crosses a block boundary applies
        each block's row to its own columns. The multiply stays on the FP32
        tile; a half-precision activation would round the product.
        """

        scale = self.sinq_scale.to(device=weight.device, dtype=weight.dtype)
        if torch.is_grad_enabled() and (weight.requires_grad or scale.requires_grad):
            # The in-place slice writes below invalidate views saved for the
            # scale gradient, so use an out-of-place multiply when autograd
            # tracks either operand.
            if scale.ndim == 1:
                return weight * scale.unsqueeze(-1)
            block_ids = torch.arange(start, stop, device=weight.device) // self.sinq_tile_rows
            return weight * scale[block_ids].T
        if scale.ndim == 1:
            weight *= scale.unsqueeze(-1)
            return weight
        rows = self.sinq_tile_rows
        first = start // rows
        last = (stop - 1) // rows
        if first == last:
            weight *= scale[first].unsqueeze(-1)
            return weight

        first_end = min((first + 1) * rows, stop)
        weight[:, : first_end - start] *= scale[first].unsqueeze(-1)
        last_start = max(start, last * rows)
        weight[:, last_start - start :] *= scale[last].unsqueeze(-1)
        if first + 1 < last:
            # The complete blocks between the two partial edges share one
            # broadcast; only the first and last blocks need a scalar loop.
            mid_start = first_end
            mid_stop = last_start
            blocks = (mid_stop - mid_start) // rows
            mid = weight[:, mid_start - start : mid_stop - start]
            scaled = mid.reshape(weight.shape[0], blocks, rows) * scale[
                first + 1 : last
            ].T.unsqueeze(-1)
            weight[:, mid_start - start : mid_stop - start] = scaled.reshape(
                weight.shape[0], mid_stop - mid_start
            )
        return weight

    def _forward_tiled(self, x: torch.Tensor, out_shape) -> torch.Tensor:
        """Reduce one bounded weight tile at a time.

        Each tile decodes in FP32, multiplies in the same wide reduction, and
        is released before the next tile. The stored bias is added once to the
        complete reduction and the visible output is rounded once, exactly as
        the previous full-layer path did.
        """

        compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        tile = self._decode_tile_cols()
        x_flat = x.reshape(-1, x.shape[-1])
        adapter = self.adapter
        bias = self.bias
        epilogue_dtype = compute_dtype
        if adapter is not None and bias is not None and bias.dtype in (torch.float32, torch.float64):
            # Preserve the wider accumulation for FP32 and FP64 bias.
            epilogue_dtype = torch.float64
        # Decode metadata once per forward, not once per tile.
        g_idx = self.g_idx.to(device=self.qweight.device).long()
        zeros = None if self.codebook != "uniform" else self.unpack_zero_points()
        sinq_zero = getattr(self, "sinq_zero", None)
        track_grad = torch.is_grad_enabled() and (
            x_flat.requires_grad
            or self.sinq_scale.requires_grad
            or self.scales.requires_grad
            or (sinq_zero is not None and sinq_zero.requires_grad)
            or (bias is not None and bias.requires_grad)
        )
        # Autocast would narrow the FP32 operands again, which is the round
        # this path exists to defer.
        with torch.autocast(device_type=x.device.type, enabled=False):
            wide_bias = None if bias is None else bias.to(device=x.device, dtype=epilogue_dtype)
            # Even a half-precision bias can disappear against a large base.
            # LoRA is additive, so let it cancel the base before adding bias.
            defer_bias = isinstance(adapter, Lora) and wide_bias is not None
            if not track_grad:
                # Write each rounded tile straight into the visible output
                # when no adapter follows: the per-column bias and dtype cast
                # are elementwise, so this avoids a full compute-dtype output
                # and a second copy. With an adapter, keep the base in the
                # epilogue dtype so bias and LoRA cancellation happen before
                # the single final rounding. The activation is cast in bounded
                # row chunks, so the wide reduction does not materialize a
                # full FP32 activation plane.
                rows = x_flat.shape[0]
                row_chunk = self._decode_row_chunk_rows(rows, compute_dtype)
                output_dtype = epilogue_dtype if adapter is not None else x.dtype
                output = torch.empty(
                    (rows, self.out_features),
                    dtype=output_dtype,
                    device=x_flat.device,
                )
                for start in range(0, self.out_features, tile):
                    stop = min(start + tile, self.out_features)
                    weight = self._decode_weight_tile(start, stop, g_idx, zeros)
                    if weight.device != x_flat.device:
                        weight = weight.to(device=x_flat.device)
                    if weight.dtype != compute_dtype:
                        weight = weight.to(dtype=compute_dtype)
                    for row_start in range(0, rows, row_chunk):
                        row_stop = min(row_start + row_chunk, rows)
                        chunk = x_flat[row_start:row_stop].to(compute_dtype)
                        piece = torch.mm(chunk, weight)
                        del chunk
                        if wide_bias is not None and not defer_bias:
                            if piece.dtype != epilogue_dtype:
                                piece = piece.to(epilogue_dtype)
                            piece.add_(wide_bias[start:stop])
                        output[row_start:row_stop, start:stop].copy_(piece)
                        del piece
                    del weight
                output = output.reshape(out_shape)
            else:
                flat_x = x_flat.to(compute_dtype)
                pieces = []
                for start in range(0, self.out_features, tile):
                    stop = min(start + tile, self.out_features)
                    weight = self._decode_weight_tile(start, stop, g_idx, zeros)
                    if weight.device != flat_x.device:
                        weight = weight.to(device=flat_x.device)
                    if weight.dtype != compute_dtype:
                        weight = weight.to(dtype=compute_dtype)
                    pieces.append(torch.mm(flat_x, weight))
                    del weight
                # Concatenate the tile products rather than writing into a
                # preallocated buffer: an in-place copy from a differentiable
                # product would not track a gradient with respect to the input.
                output = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)
                output = output.reshape(out_shape).to(epilogue_dtype)
                if wide_bias is not None and not defer_bias:
                    output = output + wide_bias
            if adapter is not None:
                output = finish_adapter(x, output, adapter)
                if defer_bias:
                    output = output + wide_bias
            if output.dtype != x.dtype:
                output = output.to(x.dtype)
            return output

    def _should_use_streaming(self, x: torch.Tensor) -> bool:
        if self.codebook != "uniform" or self.sinq_scale.ndim != 1:
            return False
        return super()._should_use_streaming(x)

    def dequantize_weight(self, num_itr: int = 1, dtype: torch.dtype | None = None):
        if self.codebook == "uniform":
            return super().dequantize_weight(num_itr=num_itr, dtype=dtype)
        if num_itr != 1:
            raise NotImplementedError(
                "SINQ NF4/NF3 checkpoints use a single contiguous group layout."
            )
        return self._dequantize_codebook_weight(
            self._unpack_weight_codes(),
            dtype=dtype,
        )

    def optimize(self, *args, **kwargs):
        """Keep the codebook decoder; the compiled path is affine-only."""

        if self.codebook != "uniform":
            self.optimized = True
            return None
        super().optimize(*args, **kwargs)
        return None

    def _dequantize_codebook_weight(
        self,
        codes: torch.Tensor,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if codes.shape[0] > self.in_features:
            codes = codes[: self.in_features]
        if dtype is None:
            dtype = decode_dtype_for_scales(self.scales, self.bits)
        device = codes.device
        levels = codebook_tensor(self.codebook, device=device, dtype=dtype)
        scales = self.scales.to(device=device, dtype=dtype)
        zero = self.sinq_zero.to(device=device, dtype=dtype)
        g_idx = self.g_idx.to(device=device).long()
        indices = codes.to(torch.int64).clamp_(0, levels.numel() - 1)
        return (levels[indices] - zero[g_idx]) * scales[g_idx]

    def forward(self, x: torch.Tensor):
        """Reduce through the shared Torch fast paths."""

        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"SinqLinear expected {self.in_features} input features, got shape {tuple(x.shape)}."
            )
        scale = self.sinq_scale
        if scale is None or scale.shape[-1] != self.in_features:
            raise RuntimeError(
                f"{type(self).__name__}: `sinq_scale` is missing or has the wrong "
                "length; reload the checkpoint or repack the layer."
            )
        if self.input_rows(x) == 0 or self.out_features == 0:
            return self.empty_linear_output(
                x,
                operands=(
                    self.scales,
                    self.sinq_scale,
                    getattr(self, "sinq_zero", None),
                    self.bias,
                ),
            )
        out_shape = x.shape[:-1] + (self.out_features,)
        return self._forward(x.reshape(-1, x.shape[-1]), out_shape)

    def model_frame_weight_dtype(self) -> torch.dtype | None:
        return torch.float32

    def effective_weight(self, num_itr: int = 1, dtype: torch.dtype | None = None):
        """Reconstruct the weight and fold the column scale before any cast."""

        decode_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        weight = self.dequantize_weight(num_itr=num_itr, dtype=decode_dtype)
        scale = self.sinq_scale.to(device=weight.device, dtype=weight.dtype)
        if scale.ndim == 1:
            weight.mul_(scale.unsqueeze(-1))
        else:
            # ``dequantize_weight`` returns ``[in_features, out_features]``;
            # the 2D scale's rows are output-channel blocks.
            tile = self.sinq_tile_rows
            out_features = weight.shape[1]
            full_cols = (out_features // tile) * tile
            if full_cols:
                full_tiles = full_cols // tile
                block = weight.narrow(1, 0, full_cols)
                if block.is_contiguous():
                    block.view(weight.shape[0], full_tiles, tile).mul_(
                        scale[:full_tiles].T.unsqueeze(-1)
                    )
                else:
                    for row_tile in range(full_tiles):
                        start = row_tile * tile
                        weight[:, start:start + tile].mul_(
                            scale[row_tile].unsqueeze(-1)
                        )
            if full_cols < out_features:
                weight.narrow(1, full_cols, out_features - full_cols).mul_(
                    scale[full_cols // tile].unsqueeze(-1)
                )
        return weight if dtype is None else weight.to(dtype=dtype)


__all__ = ["SinqLinear"]
