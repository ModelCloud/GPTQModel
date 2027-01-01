# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# Adapted from vllm at https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/gptq_marlin.py

from typing import Optional, Tuple

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import AWQuantLinear
from ...quantization import FORMAT, METHOD
from ...quantization.awq.modules import dequant as awq_decode
from ...quantization.awq.utils.packing_utils import dequantize_gemm
from ...utils.arch import tuning_family
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.marlin import (
    _marlin_all_visible_devices_supported,
    apply_awq_marlin_linear,
    apply_awq_marlin_linear_padded,
    awq_marlin_repack,
    awq_to_marlin_zero_points,
    marlin_import_exception,
    marlin_is_tile_aligned,
    marlin_make_workspace_new,
    marlin_pad_awq_qweight,
    marlin_pad_awq_qzeros,
    marlin_pad_scales,
    marlin_padded_nk,
    marlin_permute_scales,
    marlin_runtime_available,
    marlin_runtime_error,
    marlin_scale_cast_is_exact,
    marlin_stream_workspace,
    marlin_validate_runtime_device,
    replace_parameter,
)
from ...utils.marlin_scalar_type import scalar_types
from ...utils.rocm import IS_ROCM
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._fusion_layout import FusionKernelSpec
from ._numerics import (
    linear_wide_bias,
    linear_wide_bias_tiled,
    wide_bias_is_tileable,
)
from .gemm_awq_triton import AwqGEMMTritonLinear
from .torch_awq import AwqTorchLinear


log = setup_logger()

_AWQ_MARLIN_MIN_CAPABILITY = (8, 0)
_AWQ_MARLIN_FALLBACK_WEIGHT_TILE_BYTES = 32 * 1024 * 1024
_AWQ_MARLIN_FALLBACK_LARGE_WEIGHT_TILE_BYTES = 64 * 1024 * 1024
_AWQ_MARLIN_FALLBACK_LARGE_WEIGHT_BYTES = 128 * 1024 * 1024
_AWQ_MARLIN_FALLBACK_TILE_MAX_ROWS = 64
_AWQ_MARLIN_FALLBACK_LARGE_TILE_MAX_ROWS = 32


def _awq_marlin_fallback_tile_budget(
    in_features: int,
    out_features: int,
    rows: int,
    family: str,
) -> Optional[int]:
    """Return the FP32 weight-tile budget in bytes, or ``None`` for the full path.

    Ada keeps its original ``rows <= 64`` 32 MiB tile for every weight size.
    Blackwell ``rows <= 32`` uses a 64 MiB tile only for a full FP32 weight of
    at least 128 MiB; larger batches and other families keep the legacy
    full-weight path where the measured tiled path regressed.
    """

    if family == "ada" and rows <= _AWQ_MARLIN_FALLBACK_TILE_MAX_ROWS:
        return _AWQ_MARLIN_FALLBACK_WEIGHT_TILE_BYTES
    if family != "blackwell" or rows > _AWQ_MARLIN_FALLBACK_LARGE_TILE_MAX_ROWS:
        return None
    if in_features * out_features * 4 < _AWQ_MARLIN_FALLBACK_LARGE_WEIGHT_BYTES:
        return None
    return _AWQ_MARLIN_FALLBACK_LARGE_WEIGHT_TILE_BYTES


def _awq_marlin_fallback_tile_width(
    in_features: int,
    out_features: int,
    pack_factor: int,
    element_bytes: int = 4,
    tile_bytes: int = _AWQ_MARLIN_FALLBACK_WEIGHT_TILE_BYTES,
) -> int:
    if out_features % pack_factor:
        return out_features
    budget_columns = tile_bytes // max(1, in_features * element_bytes)
    tile_width = max(pack_factor, (budget_columns // pack_factor) * pack_factor)
    return min(out_features, tile_width)


class AwqMarlinLinear(AWQuantLinear):
    # AWQ sub-kernel of the shared Marlin backend. ``BACKEND.MARLIN`` plus the
    # checkpoint method/format selects this class; no separate AWQ-specific
    # backend name is required.




    # The Marlin evaluator adds the bias to its FP32 accumulator before the
    # visible cast, so the buffer keeps its checkpoint width instead of
    # following the model dtype at load time.
    FUSION_LAYOUT = FusionKernelSpec('marlin')
    MODEL_DTYPE_BUFFERS = ()

    # for transformers/optimum tests compat
    QUANT_TYPE = "awq_marlin"

    POST_INIT_REFRESHES_OFFLOAD_SNAPSHOT = True
    OFFLOAD_REPLACEMENT = (METHOD.AWQ, FORMAT.GEMM, (None, FORMAT.GEMM),
                           BACKEND.AWQ_TORCH, (AwqGEMMTritonLinear, AwqTorchLinear))

    # Measured on sm_80 (A100-class, torch 2.15.0.dev20260928+cu130): eager and an explicit
    # ``torch.cuda.graph`` capture both run with matching output. The Marlin
    # custom op reached through ``apply_awq_marlin_linear`` has no fake/meta
    # kernel, so ``torch.compile`` stops at EAGER.
    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.MARLIN,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMM: 90, FORMAT.MARLIN: 90},
        bits=(4, 8),
        group_sizes=(-1, 32, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CUDA,),
        platforms=(PLATFORM.LINUX,),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16),
        compile_level=COMPILE_LEVEL.EAGER,
    )

    # num_bits -> type
    TYPE_MAP = {
        4: scalar_types.uint4,
        8: scalar_types.uint8,
    }

    def __init__(
            self, bits: int,
            group_size: int,
            desc_act: bool,
            sym: bool,
            in_features: int,
            out_features: int,
            bias: bool = False,
            pack_dtype: torch.dtype = torch.int32,
            adapter: Adapter = None,
            register_buffers=False,
            **kwargs):
        self.max_par = 8  # partitioning for large inputs
        self.compute_dtype = kwargs.get("dtype") or torch.float16

        selected_backend = kwargs.pop("backend", BACKEND.MARLIN)
        # Keep runtime padding opt-in until tail-shape performance is measured.
        if selected_backend in (BACKEND.AUTO, BACKEND.AUTO_TRAINABLE) and not marlin_is_tile_aligned(
            out_features, in_features
        ):
            raise NotImplementedError(
                "Automatic AWQ Marlin selection keeps tile-misaligned shapes "
                "on the next compatible backend; request BACKEND.MARLIN explicitly "
                "to enable runtime tile padding."
            )

        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=selected_backend,
            adapter=adapter,
            register_buffers=False,
            **kwargs)

        # Same reduction policy as GPTQ Marlin (`MarlinConfig(fp32=...)`).
        self.fp32 = self.kernel.marlin_fp32

        if register_buffers:
            self.register_parameter(
                "qweight",
                torch.nn.Parameter(
                    torch.empty(
                        self.in_features,
                        self.out_features // self.pack_factor,
                        dtype=torch.int32,
                    ),
                    requires_grad=False
                ),
            )
            self.register_parameter(
                "qzeros",
                torch.nn.Parameter(
                    torch.empty(
                        self.in_features // self.group_size,
                        self.out_features // self.pack_factor,
                        dtype=torch.int32,
                    ),
                    requires_grad=False
                )
            )

            self.register_parameter(
                "scales",
                torch.nn.Parameter(
                    torch.empty(
                        self.in_features // self.group_size,
                        self.out_features,
                        dtype=self.compute_dtype,
                    ),
                    requires_grad=False
                )
            )

            if bias:
                self.register_buffer(
                    "bias",
                    torch.zeros(
                        (out_features),
                        dtype=self.compute_dtype,
                    ),
                )
            else:
                self.bias = None

        # Runtime-only buffers must follow device-map and later module moves.
        self.register_buffer(
            "workspace", torch.empty(0, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "g_idx", torch.empty(0, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "g_idx_sort_indices",
            torch.empty(0, dtype=torch.int32),
            persistent=False,
        )

        self.is_lm_head = False
        if kwargs.get("name") is not None and kwargs.get("lm_head_name") is not None:
            self.is_lm_head = kwargs["name"] == kwargs["lm_head_name"]

        if self.bits not in self.TYPE_MAP:
            raise ValueError(f"Unsupported num_bits = {self.bits}. "
                             f"Supported num_bits = {self.TYPE_MAP.keys()}")

        self.weight_type = self.TYPE_MAP[self.bits]

    # def optimize(self, backend: str = "inductor", mode: str = None, fullgraph: bool = False):
    #     if self.optimized:
    #         return
    #
    #     # compile dequantize
    #     self.forward = torch_compile(self.forward, backend=backend, mode=mode, fullgraph=fullgraph)
    #
    #     super().optimize()

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        if marlin_import_exception is not None:
            return False, ImportError(marlin_import_exception)
        return True, None

    @classmethod
    def _validate(cls, **args) -> Tuple[bool, Optional[Exception]]:
        ok, err = super()._validate(**args)
        if not ok:
            return ok, err

        bits = args.get("bits", 4)
        in_features = args.get("in_features")
        out_features = args.get("out_features")
        if out_features is None:
            return True, None

        # AWQ packs N into int32 words; padding cannot repair a partial word.
        pack_factor = 32 // bits
        if out_features % pack_factor != 0:
            return False, NotImplementedError(
                "AWQ Marlin out_features must be divisible by "
                f"pack_factor={pack_factor}; got N={out_features}."
            )

        # Keep uint8 tails on fallback until zero-point thread configs are validated.
        if bits != 4 and in_features is not None and not marlin_is_tile_aligned(
            out_features, in_features
        ):
            return False, NotImplementedError(
                "AWQ Marlin runtime tile padding is enabled only for 4-bit "
                f"weights; got bits={bits}."
            )

        return True, None

    @classmethod
    def validate_device(cls, device: DEVICE | torch.device):
        super().validate_device(device)
        if (device.type if isinstance(device, torch.device) else device) in ("cuda", DEVICE.CUDA):
            if IS_ROCM:
                raise NotImplementedError("Marlin kernel is not supported on ROCm.")
            if isinstance(device, DEVICE):
                if not _marlin_all_visible_devices_supported(_AWQ_MARLIN_MIN_CAPABILITY):
                    raise NotImplementedError("Marlin kernel only supports compute capability >= 8.0.")
                return
            target = device if isinstance(device, torch.device) else device.to_torch_device()
            try:
                marlin_validate_runtime_device(
                    target,
                    min_capability=_AWQ_MARLIN_MIN_CAPABILITY,
                    backend_name="AWQ Marlin",
                )
            except ValueError as exc:
                raise NotImplementedError(str(exc)) from exc

    def post_init(self):
        device = self.qweight.device
        marlin_validate_runtime_device(
            device,
            min_capability=_AWQ_MARLIN_MIN_CAPABILITY,
            backend_name="AWQ Marlin",
        )

        if not marlin_runtime_available(self.compute_dtype):
            raise ModuleNotFoundError(
                "Marlin torch.ops kernels are not properly installed. Error: "
                + marlin_runtime_error(self.compute_dtype)
            )

        # Preserve the packed checkpoint when Marlin's activation-matched
        # scale dtype cannot represent its weight reconstruction.
        if not marlin_scale_cast_is_exact(self.scales, self.compute_dtype):
            self._marlin_scale_fallback = True
            super().post_init()
            return

        # Allocate marlin workspace. Each CUDA stream that runs this module
        # gets its own zeroed copy of these lock counters (#4683).
        self.workspace = marlin_make_workspace_new(device)
        self._marlin_stream_workspaces = {}

        # group_size=K and group_size=-1 both mean one channelwise group.
        marlin_group_size = (
            -1
            if self.requested_group_size == self.in_features
            else self.requested_group_size
        )
        padded_n, padded_k = marlin_padded_nk(
            self.out_features,
            self.in_features,
            marlin_group_size,
        )
        self._marlin_tile_padding = (
            None
            if (padded_n, padded_k) == (self.out_features, self.in_features)
            else (padded_n, padded_k)
        )

        # Repack weights from AWQ format to marlin format.
        padded_qweight = marlin_pad_awq_qweight(
            self.qweight.contiguous(),
            self.out_features,
            self.in_features,
            padded_n,
            padded_k,
            self.bits,
        )
        marlin_qweight = awq_marlin_repack(
            padded_qweight,
            padded_k,
            padded_n,
            self.bits,
            dtype=self.compute_dtype)
        # Release the pre-repack staging (or the replaced checkpoint tensor)
        # before allocating the remaining repack buffers.
        del padded_qweight
        replace_parameter(self, "qweight", marlin_qweight)

        # Permute scales from AWQ format to marlin format.
        padded_scales = marlin_pad_scales(
            self.scales.to(self.compute_dtype).contiguous(),
            self.out_features,
            self.in_features,
            padded_n,
            padded_k,
            marlin_group_size,
        )
        marlin_scales = marlin_permute_scales(
            padded_scales,
            size_k=padded_k,
            size_n=padded_n,
            group_size=marlin_group_size)
        del padded_scales
        replace_parameter(self, "scales", marlin_scales)

        # Permute zero-points from AWQ format to marlin format.
        padded_qzeros = marlin_pad_awq_qzeros(
            self.qzeros.contiguous(),
            self.out_features,
            self.in_features,
            padded_n,
            padded_k,
            marlin_group_size,
            self.bits,
        )
        padded_groups = 1 if marlin_group_size == -1 else padded_k // marlin_group_size
        marlin_zp = awq_to_marlin_zero_points(
            padded_qzeros,
            size_k=padded_groups,
            size_n=padded_n,
            num_bits=self.bits)
        del padded_qzeros
        replace_parameter(self, "qzeros", marlin_zp)

        # AWQ does not use activation-order indices.
        self.g_idx = torch.empty(0, dtype=torch.int, device=device)
        self.g_idx_sort_indices = torch.empty(0, dtype=torch.int, device=device)

        if hasattr(self, "bias") and self.bias is not None:
            # The kernel applies the padded tile permutation to the
            # checkpoint-order bias in its FP32 epilogue. ``self.bias``
            # therefore keeps the checkpoint width and order.
            self._marlin_bias_padding = (self.out_features, padded_n)

        # AWQ words are now repacked and permuted into Marlin's runtime layout;
        # the original checkpoint tensors are no longer recoverable.
        self._marlin_repacked = True

        super().post_init()

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if getattr(self, "_marlin_repacked", False):
            from ...utils.checkpoint_state import is_checkpoint_serialization

            if is_checkpoint_serialization():
                raise RuntimeError(
                    "AWQ Marlin rewrites `qweight`/`qzeros` into its runtime layout; the "
                    "original checkpoint tensors cannot be reconstructed. Use "
                    "`model.save()` for a loadable checkpoint, or "
                    "reload the original checkpoint."
                )
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def _kernel_bias(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """Return the checkpoint-order bias operand for this call.

        ``self.bias`` keeps the checkpoint width and order. The native bias
        stage applies the fixed Marlin tile permutation, widens an
        activation-dtype operand to FP32, and supplies zero for the padded
        tail, so no padded/permuted operand is rebuilt per call.
        """

        bias = self.bias
        if bias is None:
            return None
        if bias.device != x.device:
            bias = bias.to(device=x.device)
        # The kernel stages an activation-dtype bias in FP32 while it loads
        # the tile, so only a foreign dtype needs a host-side widening here.
        if bias.dtype != torch.float32 and bias.dtype != x.dtype:
            bias = bias.to(dtype=torch.float32)
        return bias.reshape(-1)

    def forward(self, x: torch.Tensor):
        rows = self.input_rows(x)
        if rows == 0:
            return self.empty_linear_output(x)
        if self.__dict__.get("_marlin_scale_fallback", False):
            pack_factor = 32 // self.bits
            tile_bytes = (
                _awq_marlin_fallback_tile_budget(
                    self.in_features,
                    self.out_features,
                    rows,
                    tuning_family(x.device),
                )
                if rows <= _AWQ_MARLIN_FALLBACK_TILE_MAX_ROWS
                else None
            )
            can_tile = (
                tile_bytes is not None
                and wide_bias_is_tileable(self.bias, self.out_features)
                and self.out_features % pack_factor == 0
                and not (
                    torch.is_grad_enabled()
                    and (
                        x.requires_grad
                        or self.scales.requires_grad
                        or self.qweight.requires_grad
                        or self.qzeros.requires_grad
                        or (self.bias is not None and self.bias.requires_grad)
                    )
                )
            )
            use_cuda_decode = (
                self.bits == 4
                and self.scales.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and awq_decode.native_available(self.qweight.device)
            )
            if can_tile:
                def weight_tile(start, stop):
                    word_start = start // pack_factor
                    word_stop = stop // pack_factor
                    if use_cuda_decode:
                        return awq_decode.awq_dequantize(
                            self.qweight[:, word_start:word_stop].contiguous(),
                            self.scales[:, start:stop].contiguous(),
                            self.qzeros[:, word_start:word_stop].contiguous(),
                            output_dtype=torch.float32,
                        )
                    return dequantize_gemm(
                        self.qweight[:, word_start:word_stop],
                        self.qzeros[:, word_start:word_stop],
                        self.scales[:, start:stop].float(),
                        self.bits,
                        self.group_size,
                    )

                out = linear_wide_bias_tiled(
                    x,
                    weight_tile,
                    self.out_features,
                    self.bias,
                    tile_width=_awq_marlin_fallback_tile_width(
                        self.in_features,
                        self.out_features,
                        pack_factor,
                        tile_bytes=tile_bytes,
                    ),
                    weight_dtype=torch.float32,
                )
            else:
                if use_cuda_decode:
                    weight = awq_decode.awq_dequantize(
                        self.qweight.contiguous(),
                        self.scales.contiguous(),
                        self.qzeros.contiguous(),
                        output_dtype=torch.float32,
                    )
                else:
                    weight = dequantize_gemm(
                        self.qweight,
                        self.qzeros,
                        self.scales.float(),
                        self.bits,
                        self.group_size,
                    )
                out = linear_wide_bias(x, weight.t(), self.bias)
            return finish_adapter(x, out, self.adapter)

        assert self.workspace.numel() > 0, (
            "module.post_init() must be called before module.forward(). "
            "Use marlin_post_init() on the whole model."
        )

        x = x.contiguous() if self.is_lm_head else x

        scales = self.scales
        if scales.dtype != x.dtype:
            scales = scales.to(x.dtype)
        bias = self._kernel_bias(x)
        workspace = marlin_stream_workspace(self)

        # Aligned layers retain the original decode-sensitive call path.
        if self._marlin_tile_padding is None:
            out = apply_awq_marlin_linear(
                input=x,
                weight=self.qweight,
                weight_scale=scales,
                weight_zp=self.qzeros,
                g_idx=self.g_idx,
                g_idx_sort_indices=self.g_idx_sort_indices,
                workspace=workspace,
                quant_type=self.weight_type,
                output_size_per_partition=self.out_features,
                input_size_per_partition=self.in_features,
                bias=bias,
                use_fp32_reduce=self.fp32,
            )
        else:
            out = apply_awq_marlin_linear_padded(
                tile_padding=self._marlin_tile_padding,
                input=x,
                weight=self.qweight,
                weight_scale=scales,
                weight_zp=self.qzeros,
                g_idx=self.g_idx,
                g_idx_sort_indices=self.g_idx_sort_indices,
                workspace=workspace,
                quant_type=self.weight_type,
                output_size_per_partition=self.out_features,
                input_size_per_partition=self.in_features,
                bias=bias,
                use_fp32_reduce=self.fp32,
            )

        return finish_adapter(x, out, self.adapter)


__all__ = ["AwqMarlinLinear"]
