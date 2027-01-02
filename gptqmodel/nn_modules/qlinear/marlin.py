# Copyright 2024-2025 ModelCloud.ai
# Copyright 2024-2025 qubitium@modelcloud.ai
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from vllm at https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/gptq_marlin.py

from typing import Optional, Tuple

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints
from gptqmodel_torch.projection_traits import PackedShardTraits

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import GPTQQuantLinear, unpack_qzero_lanes
from ...quantization import FORMAT, METHOD
from ...utils.arch import tuning_family
from ...utils.backend import BACKEND
from ...utils.kernel import resolve_kernel_config
from ...utils.logger import setup_logger
from ...utils.marlin import (
    _marlin_all_visible_devices_supported,
    _transform_param,
    apply_gptq_marlin_linear,
    apply_gptq_marlin_linear_padded,
    gptq_marlin_repack,
    marlin_import_exception,
    marlin_is_k_full,
    marlin_is_tile_aligned,
    marlin_make_empty_g_idx,
    marlin_make_workspace_new,
    marlin_pad_packed_qzeros,
    marlin_pad_qweight,
    marlin_pad_scales,
    marlin_padded_nk,
    marlin_permute_scales,
    marlin_repeat_scales_on_all_ranks,
    marlin_runtime_available,
    marlin_runtime_error,
    marlin_scale_cast_is_exact,
    marlin_sort_g_idx,
    marlin_stream_workspace,
    marlin_validate_runtime_device,
    packed_to_marlin_zero_points,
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
from .torch import TorchLinear, triton_dequant


log = setup_logger()

_MARLIN_MIN_CAPABILITY = (8, 0)
_MARLIN_FALLBACK_WEIGHT_TILE_BYTES = 32 * 1024 * 1024
_MARLIN_FALLBACK_LARGE_WEIGHT_TILE_BYTES = 48 * 1024 * 1024
_MARLIN_FALLBACK_LARGE_WEIGHT_BYTES = 128 * 1024 * 1024
_MARLIN_FALLBACK_CHUNK_BYTES = 16 * 1024 * 1024
_MARLIN_FALLBACK_TILE_MAX_ROWS = 64
_MARLIN_FALLBACK_LARGE_TILE_MAX_ROWS = 128


def _marlin_fallback_tile_budget(
    in_features: int,
    out_features: int,
    rows: int,
    family: str,
) -> Optional[int]:
    """Return the FP32 weight-tile budget in bytes, or ``None`` for the full path.

    Ada keeps its original ``rows <= 64`` 32 MiB tile for every weight size.
    Ada ``rows`` 65..128 and Blackwell ``rows`` 1..128 use a 48 MiB tile only
    when the full FP32 weight is at least 128 MiB; smaller weights and larger
    batches keep the legacy full-weight path so decode and prefill do not
    regress outside the measured cells.
    """

    if family == "ada" and rows <= _MARLIN_FALLBACK_TILE_MAX_ROWS:
        return _MARLIN_FALLBACK_WEIGHT_TILE_BYTES
    if family not in ("ada", "blackwell"):
        return None
    if rows > _MARLIN_FALLBACK_LARGE_TILE_MAX_ROWS:
        return None
    if in_features * out_features * 4 < _MARLIN_FALLBACK_LARGE_WEIGHT_BYTES:
        return None
    return _MARLIN_FALLBACK_LARGE_WEIGHT_TILE_BYTES


def _marlin_fallback_tile_width(
    in_features: int,
    out_features: int,
    pack_factor: int,
    tile_bytes: int = _MARLIN_FALLBACK_WEIGHT_TILE_BYTES,
) -> int:
    budget_columns = tile_bytes // max(1, in_features * 4)
    tile_width = max(
        pack_factor,
        (budget_columns // pack_factor) * pack_factor,
    )
    return min(out_features, tile_width)


def _g_idx_is_contiguous(g_idx: Optional[torch.Tensor], in_features: int, group_size: int) -> bool:
    """Return whether ``g_idx`` describes plain contiguous groups.

    ``desc_act=False`` checkpoints normally store ``arange(K) // group_size``.
    A third-party writer can leave the field describing a block permutation
    while still declaring ``desc_act=False``; that index is authoritative and
    must not be discarded. An empty index is the runtime layout of a kernel
    that already dropped it, so keep the historical contiguous assumption.
    """

    if g_idx is None or g_idx.numel() == 0:
        return True
    if g_idx.numel() != in_features:
        return False
    group = group_size if group_size and group_size > 0 else in_features
    # Normal checkpoint indices and all reference positions fit INT32.
    # Divide the private reference in place and compare without widening.
    if g_idx.dtype == torch.int32 and in_features < 2**31 and isinstance(group, int) and group < 2**31:
        expected = torch.arange(in_features, device=g_idx.device, dtype=torch.int32)
        return torch.equal(g_idx, expected.floor_divide_(group))
    expected = torch.arange(in_features, device=g_idx.device, dtype=torch.long) // group
    return torch.equal(g_idx.to(torch.long), expected)


class MarlinLinear(GPTQQuantLinear):
    # GPTQ sub-kernel of the shared Marlin backend. ``BACKEND.MARLIN`` plus the
    # checkpoint method/format selects this class; no separate GPTQ-specific
    # backend name is required.
    # Asymmetric checkpoints reach the native ``kU4``/``kU8`` zero-point
    # kernels for every generated group size; activation order has no
    # zero-point instantiation and stays on the fallbacks (``_validate``).
    # Tile padding is handled below; group boundaries must still divide K.



    # The asymmetric path decodes logical zero points (``w = (q - z) * s``),
    # so a v1 checkpoint (stored zero minus one) is converted once at load
    # time instead of being shifted per layer. Symmetric layers keep their
    # implicit ``uint4b8``/``uint8b128`` zero point and never read the words.

    # Measured on sm_80 (A100-class, torch 2.15.0.dev20260928+cu130): the eager forward and an explicit
    # ``torch.cuda.graph`` capture both run, and the replayed output matches
    # eager. ``apply_gptq_marlin_linear`` has no fake/meta implementation, so
    # ``torch.compile`` still stops at EAGER.
    tp_layout = PackedShardTraits(input_tile=16, output_tile=64, words_per_column=2, permuted_scales=True)

    FUSION_LAYOUT = FusionKernelSpec("marlin", zero_name=None)
    TRAITS = frozenset({
        KERNEL_TRAIT.REQUIRES_FORMAT_V2,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SIGNED_SCALES,
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.MARLIN,),
        methods=(METHOD.GPTQ,),
        formats={FORMAT.GPTQ: 90, FORMAT.GPTQ_V2: 90, FORMAT.MARLIN: 90},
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

    # The Marlin evaluator adds the bias to its FP32 accumulator before the
    # visible cast, so the buffer keeps its checkpoint width instead of
    # following the model dtype at load time.
    MODEL_DTYPE_BUFFERS = ()

    # for transformers/optimum tests compat
    QUANT_TYPE = "marlin"

    POST_INIT_REFRESHES_OFFLOAD_SNAPSHOT = True
    # Optimum converts a v1 checkpoint to the v2 zero-point layout before the
    # HF bridge runs, so the live buffers are v2.
    OFFLOAD_REPLACEMENT = (METHOD.GPTQ, FORMAT.GPTQ_V2, (None, FORMAT.GPTQ, FORMAT.GPTQ_V2),
                           BACKEND.GPTQ_TORCH, (TorchLinear,))

    # (num_bits, is_sym) -> quant_type. The symmetric types carry an implicit
    # ``2 ** (bits - 1)`` zero point; the asymmetric types read the packed
    # zero-point table built by ``post_init``.
    TYPE_MAP = {
        (4, True): scalar_types.uint4b8,
        (8, True): scalar_types.uint8b128,
        (4, False): scalar_types.uint4,
        (8, False): scalar_types.uint8,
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
            register_buffers: bool = False,
            adapter: Adapter = None,
            **kwargs):
        if marlin_import_exception is not None:
            raise ValueError(
                "Trying to use the marlin backend, but the runtime requirements were not met: "
                f"{marlin_import_exception}"
            )

        self.gptq_signed_scales = kwargs.pop("gptq_signed_scales", False)
        if not isinstance(self.gptq_signed_scales, bool):
            raise TypeError("gptq_signed_scales must be a boolean.")
        if self.gptq_signed_scales and (
            kwargs.get("format") != FORMAT.GPTQ_V2 or bits != 4 or not sym or desc_act or group_size != 128
            or in_features % 128 or out_features % 8 or pack_dtype != torch.int32 or kwargs.get("dtype") != torch.float16
        ):
            raise ValueError("Signed Marlin requires symmetric W4 G128 GPTQ_V2, int32 packing and FP16 compute.")

        # self.original_in_features = in_features
        # self.original_out_features = out_features

        if desc_act and group_size in (-1, in_features):
            # In this case, act_order == True is the same as act_order == False
            # (since we have only one group per output channel)
            desc_act = False

        if not sym and desc_act:
            # ``generate_kernels.py`` has no activation-order instantiation of
            # the integer zero-point types. Raising here is what lets
            # ``create_quant_layer`` keep an AUTO-selected layer on the next
            # compatible backend; an explicit BACKEND.MARLIN surfaces it.
            raise NotImplementedError(
                "Marlin asymmetric zero-point kernels are not generated for "
                f"activation-order layers (desc_act=True, group_size={group_size}); "
                "load with ExLlamaV2/Triton or re-quantize with desc_act=False."
            )

        selected_backend = kwargs.pop("backend", BACKEND.MARLIN)
        # Padding adds work to every forward, so automatic selection stays conservative.
        if selected_backend in (BACKEND.AUTO, BACKEND.AUTO_TRAINABLE) and not marlin_is_tile_aligned(
            out_features, in_features
        ):
            raise NotImplementedError(
                "Automatic Marlin selection keeps tile-misaligned shapes on "
                "the next compatible backend; request BACKEND.MARLIN explicitly "
                "to enable runtime tile padding."
            )

        self.compute_dtype = kwargs.get("dtype") or torch.float16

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
            register_buffers=False, # do not register buffers in super()
            **kwargs)

        self.fp32 = resolve_kernel_config(self).marlin_fp32
        if not self.fp32:
            log.warn.once(
                "Kernel: KernelConfig.marlin_fp32 is disabled. Marlin will use reduced-precision reduction.")

        # Determine sharding
        if marlin_repeat_scales_on_all_ranks(desc_act,
                                             self.group_size,
                                             is_row_parallel=False):
            # By setting scale_dim == None, weight_loader will
            # repeat the scales on each GPU in TP>1 case.
            scales_and_zp_size = self.in_features // self.group_size
        else:
            # By setting scale_dim == 0, weight_loader will
            # shard the scales in TP>1 case.
            scales_and_zp_size = self.in_features // self.group_size

        # Quantized weights
        self.register_parameter(
            "qweight",
            torch.nn.Parameter(
                torch.empty(
                    self.in_features // self.pack_factor,
                    self.out_features,
                    dtype=torch.int32,
                ),
                requires_grad=False
            ),
        )

        # Activation order. ``post_init()`` inspects ``g_idx`` to tell a real
        # activation-order checkpoint from a plain ``desc_act=False`` layer, so
        # the placeholder must never be uninitialised memory. Seed it with the
        # canonical contiguous mapping (``arange(K) // group_size``) that the
        # base class stores for ``desc_act=False``: it is the identity ordering,
        # a valid shape for ``load_state_dict()``, and it keeps a checkpoint
        # that omits ``g_idx`` on the contiguous fast path.
        self.register_parameter(
            "g_idx",
            torch.nn.Parameter(
                data=torch.arange(
                    self.in_features,
                    dtype=torch.int32,
                ) // self.group_size,
                requires_grad=False,
            ),
        )

        # Scales
        self.register_parameter(
            "scales",
            torch.nn.Parameter(
                torch.empty(
                    scales_and_zp_size,
                    self.out_features,
                    dtype=self.compute_dtype,
                ),
                requires_grad=False
            ),
        )

        # Quantized zero-points
        self.register_parameter(
            "qzeros",
            torch.nn.Parameter(
                torch.empty(
                    scales_and_zp_size,
                    self.out_features // self.pack_factor,
                    dtype=torch.int32,
                ),
                requires_grad=False,
            )
        )

        # Runtime-only buffers must follow device-map and later module moves.
        self.register_buffer(
            "workspace", torch.empty(0, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "g_idx_sort_indices",
            torch.empty(0, dtype=torch.int32),
            persistent=False,
        )

        if bias:
            self.register_buffer("bias", torch.zeros((self.out_features), dtype=self.compute_dtype))
        else:
            self.bias = None

        self.is_lm_head = False
        if kwargs.get("name") is not None and kwargs.get("lm_head_name") is not None:
            self.is_lm_head = kwargs["name"] == kwargs["lm_head_name"]

        if (self.bits, sym) not in self.TYPE_MAP:
            raise ValueError("Unsupported quantization config: "
                             f"bits={self.bits}, sym={sym}")

        self.weight_type = self.TYPE_MAP[(self.bits, sym)]

        # auto-optimize on post init
        # self.optimize()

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
        desc_act = args.get("desc_act", False)
        group_size = args.get("group_size", -1)
        sym = args.get("sym", True)

        # Activation order is a no-op when the whole input is one group, but
        # class-level selection (the HF bridge) passes no shapes, so it cannot
        # prove ``group_size == in_features``. Treat unknown shapes as
        # activation-order and reject the contract before the shape
        # early-return; otherwise the bridge selects a kernel whose constructor
        # raises and has no per-layer fallback (#6131).
        unknown_shapes = in_features is None or out_features is None
        effective_desc_act = desc_act and group_size != -1 and (
            unknown_shapes or group_size != in_features
        )
        if not sym and effective_desc_act:
            # ``generate_kernels.py`` instantiates the integer zero-point types
            # only for ``group_blocks`` in ``-1/2/4/8``; ``0`` is the
            # activation-order tile and exists for ``kU4B8``/``kU8B128`` only.
            # Reject the contract here so AUTO keeps the layer on the next
            # compatible backend instead of selecting a missing kernel.
            return False, NotImplementedError(
                "Marlin asymmetric zero-point kernels are not generated for "
                f"activation-order layers (desc_act=True, group_size={group_size}); "
                "load with ExLlamaV2/Triton or re-quantize with desc_act=False."
            )

        if unknown_shapes:
            return True, None

        pack_factor = 32 // bits
        # Tile padding cannot repair a partially packed int32 row or column.
        if in_features % pack_factor != 0 or out_features % pack_factor != 0:
            return False, NotImplementedError(
                "Marlin packed dimensions must be divisible by "
                f"pack_factor={pack_factor}; got K={in_features}, "
                f"N={out_features}."
            )

        # Act-order indices only describe the original K dimension.
        if effective_desc_act and not marlin_is_tile_aligned(
            out_features, in_features
        ):
            return False, NotImplementedError(
                "Marlin activation-order weights require an aligned thread "
                f"tile; got K={in_features}, N={out_features}."
            )

        return True, None

    @classmethod
    def validate_device(cls, device: DEVICE | torch.device):
        super().validate_device(device)
        if (device.type if isinstance(device, torch.device) else device) in ("cuda", DEVICE.CUDA):
            if IS_ROCM:
                raise NotImplementedError("Marlin kernel is not supported on ROCm.")
            if isinstance(device, DEVICE):
                if not _marlin_all_visible_devices_supported(_MARLIN_MIN_CAPABILITY):
                    raise NotImplementedError("Marlin kernel only supports compute capability >= 8.0.")
                return
            target = device if isinstance(device, torch.device) else device.to_torch_device()
            try:
                marlin_validate_runtime_device(
                    target,
                    min_capability=_MARLIN_MIN_CAPABILITY,
                    backend_name="GPTQ Marlin",
                )
            except ValueError as exc:
                raise NotImplementedError(str(exc)) from exc

    def post_init(self):
        device = self.qweight.device
        marlin_validate_runtime_device(
            device,
            min_capability=_MARLIN_MIN_CAPABILITY,
            backend_name="GPTQ Marlin",
        )

        if self.gptq_signed_scales:
            from ._signed_scales import validate_signed_grid

            # The symmetric kernel discards qzeros and uses an implicit midpoint.
            # Check the original checkpoint before repacking any operand.
            if self.scales.dtype != torch.float16:
                raise ValueError(f"{self.name}: signed Marlin requires FP16 scales.")
            zeros = unpack_qzero_lanes(
                self.qzeros, torch.arange(0, 32, 4, device=device, dtype=torch.int32),
                pack_factor=8, maxq=15, dtype=torch.int32, out_features=self.out_features,
            )
            validate_signed_grid(self.scales, zeros, self.g_idx, midpoint=8, name=self.name)
            # The symmetric kernel uses an implicit midpoint. Release the
            # decoded INT32 table before allocating the repacked weight.
            del zeros

        if not marlin_runtime_available(self.compute_dtype):
            raise ModuleNotFoundError(
                "Marlin torch.ops kernels are not properly installed. Error: "
                + marlin_runtime_error(self.compute_dtype)
            )

        # A non-contiguous ``g_idx`` is an activation-order checkpoint even
        # when it declares ``desc_act=False``. Trust the stored index instead
        # of silently replacing it with an empty one.
        effective_desc_act = self.desc_act
        if not effective_desc_act and not _g_idx_is_contiguous(
            getattr(self, "g_idx", None),
            self.in_features,
            self.requested_group_size,
        ):
            if not self.sym:
                # Fail closed: the activation-order flip below has no integer
                # zero-point kernel, and silently dropping the index would
                # decode a permuted weight with the wrong order.
                raise NotImplementedError(
                    "GPTQ Marlin: checkpoint g_idx is non-contiguous while "
                    "`desc_act=False`, but the asymmetric zero-point kernels "
                    "have no activation-order instantiation. Load this layer "
                    "with a non-Marlin backend."
                )
            if not marlin_is_tile_aligned(self.out_features, self.in_features):
                raise NotImplementedError(
                    "GPTQ Marlin: checkpoint g_idx is non-contiguous but "
                    "`desc_act` is False. Activation-order decoding requires "
                    f"tile-aligned shapes; got K={self.in_features}, "
                    f"N={self.out_features}. Load with a non-Marlin backend."
                )
            log.warn.once(
                "Kernel: checkpoint g_idx is non-contiguous while "
                "`desc_act=False`; decoding with the Marlin activation-order path."
            )
            effective_desc_act = True
            self.desc_act = True

        if not self.sym and effective_desc_act:
            # Covers a caller that mutated ``desc_act`` after construction.
            raise NotImplementedError(
                "Marlin asymmetric zero-point kernels have no activation-order "
                "instantiation; load this layer with a non-Marlin backend."
            )

        # The native Marlin kernel requires the activation and scales to
        # share a dtype. Keep the original packed layout when a conversion
        # would change the reconstructed checkpoint weight.
        if not marlin_scale_cast_is_exact(self.scales, self.compute_dtype):
            self._marlin_scale_fallback = True
            super().post_init()
            return

        self.is_k_full = marlin_is_k_full(effective_desc_act, is_row_parallel=False)

        # Allocate marlin workspace. Each CUDA stream that runs this module
        # gets its own zeroed copy of these lock counters (#4683).
        self.workspace = marlin_make_workspace_new(device)
        self._marlin_stream_workspaces = {}

        # GPTQModel also accepts group_size=K as channelwise quantization.
        marlin_group_size = (
            -1
            if self.requested_group_size == self.in_features
            else self.requested_group_size
        )
        # Validation keeps act-order shapes aligned; other shapes may use zero padding.
        if effective_desc_act:
            padded_n, padded_k = self.out_features, self.in_features
        else:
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

        def transform_w_q(x):
            # Pad in GPTQ layout before converting to Marlin layout.
            padded = marlin_pad_qweight(
                x.data.contiguous(),
                self.out_features,
                self.in_features,
                padded_n,
                padded_k,
            )
            # Once padding owns the packed words, drop the checkpoint storage
            # before the native repacker allocates another full weight plane.
            if self._marlin_tile_padding is not None:
                # Keep the logical checkpoint shape and values if repack fails.
                x.data = padded[:x.size(0), :x.size(1)]
            x.data = gptq_marlin_repack(padded,
                                        perm=self.g_idx_sort_indices,
                                        size_k=padded_k,
                                        size_n=padded_n,
                                        num_bits=self.bits,
                                        dtype=self.compute_dtype)
            return x

        def transform_w_s(x):
            padded = marlin_pad_scales(
                x.data.to(self.compute_dtype).contiguous(),
                self.out_features,
                self.in_features,
                padded_n,
                padded_k,
                marlin_group_size,
            )
            x.data = marlin_permute_scales(
                padded,
                size_k=padded_k,
                size_n=padded_n,
                group_size=marlin_group_size,
            )
            return x

        # Handle sorting for activation reordering if needed.
        if effective_desc_act:
            g_idx, g_idx_sort_indices = marlin_sort_g_idx(getattr(self, "g_idx"))
            _transform_param(self, "g_idx", lambda _: g_idx)
            self.g_idx_sort_indices = g_idx_sort_indices
        else:
            setattr(self, "g_idx", marlin_make_empty_g_idx(device))
            self.g_idx_sort_indices = torch.empty(0, dtype=torch.int, device=device)

        if self.sym:
            # ``uint4b8``/``uint8b128`` carry the zero point in the scalar
            # type and the kernel never reads the words.
            setattr(self, "qzeros", marlin_make_empty_g_idx(device))
        else:
            replace_parameter(
                self,
                "qzeros",
                self._marlin_zero_points(marlin_group_size, padded_n, padded_k),
            )

        _transform_param(self, "qweight", transform_w_q)
        _transform_param(self, "scales", transform_w_s)

        if hasattr(self, "bias") and self.bias is not None:
            # The kernel applies the padded tile permutation to the
            # checkpoint-order bias in its FP32 epilogue. ``self.bias``
            # therefore keeps the checkpoint width and order, and a value the
            # activation dtype cannot hold is never narrowed here.
            self._marlin_bias_padding = (self.out_features, padded_n)

        # The checkpoint's GPTQ words are now Marlin-tile-permuted and the
        # original zero points are gone. Mark the module so a state-dict save
        # fails closed instead of writing this runtime layout as a checkpoint.
        self._marlin_repacked = True

        super().post_init()

    def _marlin_zero_points(self, marlin_group_size: int, padded_n: int,
                            padded_k: int) -> torch.Tensor:
        """Permute GPTQ packed zero points into Marlin's runtime layout.

        GPTQ words use natural column order. Gather their lanes directly in
        Marlin order without staging a full logical plane on CPU or GPU.
        """

        padded_groups = 1 if marlin_group_size == -1 else padded_k // marlin_group_size
        padded = marlin_pad_packed_qzeros(
            self.qzeros.contiguous(),
            self.out_features,
            self.in_features,
            padded_n,
            padded_k,
            marlin_group_size,
            self.bits,
            layout="GPTQ",
        )
        return packed_to_marlin_zero_points(padded, padded_groups, padded_n, self.bits, awq=False)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if getattr(self, "_marlin_repacked", False):
            from ...utils.checkpoint_state import is_checkpoint_serialization

            if is_checkpoint_serialization():
                raise RuntimeError(
                    "Marlin rewrites `qweight` into its runtime tile layout and replaces "
                    "`qzeros`/`g_idx`; the original checkpoint tensors cannot be "
                    "reconstructed. Use `model.save()` for a "
                    "loadable checkpoint, or reload the original checkpoint."
                )
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def _kernel_bias(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """Return the checkpoint-order bias operand for this call.

        ``self.bias`` keeps the checkpoint width and order. The native bias
        stage maps each padded Marlin tile column through the fixed 32-column
        permutation and widens an activation-dtype operand to FP32 while it
        stages the tile, so no padded/permuted operand is rebuilt on the Python
        path and a wide FP32 checkpoint value still reaches the launch.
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

    def _forward_checkpoint_scales(self, x: torch.Tensor) -> torch.Tensor:
        groups = self.g_idx
        if groups is None or groups.numel() == 0:
            groups = torch.arange(self.in_features, device=x.device, dtype=torch.int32) // self.group_size
        rows = self.input_rows(x)
        tile_bytes = (
            _marlin_fallback_tile_budget(
                self.in_features,
                self.out_features,
                rows,
                tuning_family(x.device),
            )
            if rows <= _MARLIN_FALLBACK_LARGE_TILE_MAX_ROWS
            else None
        )
        can_tile = (
            tile_bytes is not None
            and wide_bias_is_tileable(self.bias, self.out_features)
            and self.out_features % self.pack_factor == 0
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
        if can_tile:
            tile_width = _marlin_fallback_tile_width(
                self.in_features,
                self.out_features,
                self.pack_factor,
                tile_bytes,
            )

            def weight_tile(start, stop):
                return self._decode_checkpoint_weight(groups, (start, stop))

            return linear_wide_bias_tiled(
                x,
                weight_tile,
                self.out_features,
                self.bias,
                tile_width=tile_width,
                weight_dtype=torch.float32,
            )
        weight = self._decode_checkpoint_weight(groups)
        return linear_wide_bias(x, weight.t(), self.bias)

    def _decode_checkpoint_weight(self, groups, columns=None):
        """Read full-width packed operands directly into a dense FP32 tile."""
        from ._packed_cuda import decode

        if self.pack_dtype_bits == 32 and self.bits in (4, 8) and not torch.compiler.is_compiling():
            weight = decode(
                torch.float32, self.qweight, self.scales, None if self.sym else self.qzeros,
                groups, self.bits, columns=columns,
            )
            if weight is not None:
                return weight
        if triton_dequant is not None and (self.sym or self.out_features % self.pack_factor == 0) and (
            columns is None or (
                self.pack_dtype_bits == 32
                and self.bits in (2, 4, 8)
                and all(t.is_contiguous() and t.device == groups.device for t in (self.qweight, self.scales, self.qzeros))
                and max(self.in_features * (columns[1] - columns[0]), self.qweight.numel(), self.scales.numel()) < 2**31
            )
        ):
            return triton_dequant(
                torch.float32, self.qweight, self.scales, self.qzeros, groups,
                self.bits, self.pack_dtype_bits, self.maxq, implicit_zero=self.sym, columns=columns,
            )
        return self._unpack_checkpoint_weight(groups, columns=columns)

    def _unpack_checkpoint_weight(
        self, groups: torch.Tensor, columns=None
    ) -> torch.Tensor:
        from ...utils.model_dequant import unpack_cols as unpack_checkpoint_cols
        from ...utils.model_dequant import unpack_rows

        qweight = self.qweight
        qzeros = self.qzeros
        scales = self.scales
        if columns is not None:
            start, stop = columns
            word_start = start // self.pack_factor
            word_stop = stop // self.pack_factor
            qweight = qweight[:, start:stop]
            if not self.sym and qzeros.ndim == 2:
                qzeros = qzeros[:, word_start:word_stop]
            scales = scales[:, start:stop]
        tile_width = qweight.shape[1]
        if not self.sym:
            zeros = unpack_checkpoint_cols(qzeros, self.bits)[:, :tile_width]
        scales_f = scales.float()
        pack_factor = self.pack_factor
        chunk_rows = _MARLIN_FALLBACK_CHUNK_BYTES // max(
            1, tile_width * 4
        )
        chunk_rows = max(
            pack_factor, (chunk_rows // pack_factor) * pack_factor
        )
        chunk_words = chunk_rows // pack_factor
        weight = torch.empty(
            (self.in_features, tile_width),
            dtype=torch.float32,
            device=qweight.device,
        )
        for word_start in range(0, qweight.shape[0], chunk_words):
            word_stop = min(word_start + chunk_words, qweight.shape[0])
            row_start = word_start * pack_factor
            row_stop = min(word_stop * pack_factor, self.in_features)
            if row_stop <= row_start:
                break
            codes = unpack_rows(qweight[word_start:word_stop], self.bits)
            codes = codes[: row_stop - row_start]
            row_groups = groups[row_start:row_stop]
            # This fresh FP32 slice can hold the equally wide INT32 zeros
            # until subtraction, then scales until the final multiplication.
            rows = weight[row_start:row_stop]
            if self.sym:
                codes.sub_(1 << (self.bits - 1))
            else:
                zero_rows = rows.view(torch.int32)
                torch.index_select(zeros, 0, row_groups, out=zero_rows)
                codes.sub_(zero_rows)
            torch.index_select(scales_f, 0, row_groups, out=rows)
            torch.mul(codes, rows, out=rows)
            del codes
        return weight

    def forward(self, x: torch.Tensor):
        # TODO FIXME: parent should never call us if there is no data to process
        # check: https://github.com/ModelCloud/GPTQModel/issues/1361
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)

        if self.__dict__.get("_marlin_scale_fallback", False):
            out = self._forward_checkpoint_scales(x)
            return finish_adapter(x, out, self.adapter)

        scales = self.scales
        if scales.dtype != x.dtype:
            scales = scales.to(x.dtype)
        bias = self._kernel_bias(x)
        workspace = marlin_stream_workspace(self)

        # Keep aligned layers on the original decode-sensitive call path.
        if self._marlin_tile_padding is None:
            out = apply_gptq_marlin_linear(
                input=x.contiguous() if self.is_lm_head else x,
                weight=self.qweight,
                weight_scale=scales,
                weight_zp=self.qzeros,
                g_idx=self.g_idx,
                g_idx_sort_indices=self.g_idx_sort_indices,
                workspace=workspace,
                wtype=self.weight_type,
                output_size_per_partition=self.out_features,
                input_size_per_partition=self.in_features,
                is_k_full=self.is_k_full,
                bias=bias,
                use_fp32_reduce=self.fp32,
                use_atomics=False, # reduces accuracy with slightly faster performance
            )
        else:
            out = apply_gptq_marlin_linear_padded(
                tile_padding=self._marlin_tile_padding,
                input=x.contiguous() if self.is_lm_head else x,
                weight=self.qweight,
                weight_scale=scales,
                weight_zp=self.qzeros,
                g_idx=self.g_idx,
                g_idx_sort_indices=self.g_idx_sort_indices,
                workspace=workspace,
                wtype=self.weight_type,
                output_size_per_partition=self.out_features,
                input_size_per_partition=self.in_features,
                is_k_full=self.is_k_full,
                bias=bias,
                use_fp32_reduce=self.fp32,
                use_atomics=False,
            )

        return finish_adapter(x, out, self.adapter)


# Precompute permutations for Marlin weight and scale shuffling
def _get_perms():
    perm = []
    for i in range(32):
        perm1 = []
        col = i // 4
        for block in [0, 1]:
            for row in [
                2 * (i % 4),
                2 * (i % 4) + 1,
                2 * (i % 4 + 4),
                2 * (i % 4 + 4) + 1,
            ]:
                perm1.append(16 * row + col + 8 * block)
        for j in range(4):
            perm.extend([p + 256 * j for p in perm1])

    interleave = [0, 2, 4, 6, 1, 3, 5, 7]
    perm = [
        perm[row * 8 + column]
        for row in range(len(perm) // 8)
        for column in interleave
    ]
    perm = torch.tensor(perm, dtype=torch.long)
    scale_perm = []
    for i in range(8):
        scale_perm.extend([i + 8 * j for j in range(8)])
    scale_perm_single = []
    for i in range(4):
        scale_perm_single.extend([2 * i + j for j in [0, 1, 8, 9, 16, 17, 24, 25]])
    return perm, scale_perm, scale_perm_single


def unpack_qzeros(qzeros):
    unpacked_zeros = torch.zeros(
        (qzeros.shape[0], qzeros.shape[1] * 8),
        dtype=torch.int8,
        device=qzeros.device,
        requires_grad=False,
    )

    for col in range(unpacked_zeros.shape[1]):
        i = col % 8
        unpacked_zeros[:, col] = (qzeros[:, col // 8] >> (4 * i)) & 0xF

    return unpacked_zeros


def dequantize_qzeros(layer):
    qzeros = layer.qzeros
    unpacked_qzeros = unpack_qzeros(qzeros)
    group_size = layer.group_size
    unpacked_qzeros = unpacked_qzeros.repeat_interleave(group_size, dim=0)

    return unpacked_qzeros


__all__ = ["MarlinLinear"]
