# SPDX-FileCopyrightText: 2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AllSpark AWQ W8A16 linear (RDNA4 gfx1200/gfx1201 and Ampere+ CUDA).

The AllSpark GEMM already had a zero-point branch (``has_zp``); this module adds
the missing half: AWQ's on-disk layout. GPTQ-8bit and AWQ-8bit differ only by a
per-group zero point, so both share one kernel:

* GPTQ 8-bit: codes packed along K, neutral zero point 128, per-channel or grouped scale.
* AWQ 8-bit: codes packed along N, arbitrary per-group zero point and scale.

The AWQ tensors are unpacked with the shared AWQ packer helpers, then repacked
into the fragment order of the active extension: the WMMA order in
``gptqmodel_ext/allspark_hip`` on ROCm, the N32K16 order in
``gptqmodel_ext/allspark`` on CUDA. The dense weight never exists outside
``post_init``.

``qweight``/``qzeros``/``scales`` remain registered as the canonical
checkpoint layout; ``qweight_packed``/``scales_packed``/``zeros_packed`` are a
non-persistent derived cache keyed on them. Deleting the checkpoint tensors
would drop the weight out of ``state_dict()``/``get_state_dict_for_save()`` and
break a strict reload of the checkpoint the module was loaded from.

The two kernels apply the zero point at different points, which is the one
device-specific detail here:

* HIP subtracts the zero inside the fp32 dequant, ``(code - zero) * scale``, so
  it consumes the raw AWQ zero code.
* CUDA subtracts it after its bias-128 conversion, ``((code - 128) - zero) *
  scale``, so it consumes ``zero - 128``.
"""

from __future__ import annotations

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import AWQuantLinear
from ...quantization import FORMAT, METHOD
from ...utils.allspark import (
    ALLSPARK_K_ALIGN,
    ALLSPARK_N_ALIGN,
    allspark_gemm,
    allspark_repack_awq,
    allspark_supported,
    prewarm_allspark_extension,
)
from ...utils.allspark_bias import narrow_bias_for_kernel
from ...utils.allspark_hip import (
    allspark_hip_available,
    allspark_hip_gemm,
    allspark_hip_repack_awq,
    prewarm_allspark_hip_extension,
    validate_allspark_hip_device,
)
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.packing_math import scale_to_storage_dtype
from ...utils.rocm import IS_ROCM
from ._compile_support import COMPILE_LEVEL
from ._fusion_layout import FusionKernelSpec
from ._runtime_cache import tensor_cache_key


log = setup_logger()


class AllSparkAwqLinear(AWQuantLinear):
    # AWQ sub-kernel of the shared AllSpark backend. ``BACKEND.ALLSPARK`` plus
    # the checkpoint method/format selects this class; no AWQ-specific backend
    # name is required.
    # 0 keeps the format registered but opts out of AUTO selection, like the
    # GPTQ module: the numbers come first, promotion to AUTO later.
    # Per-channel (-1 / K) plus the standard grouped 8-bit layouts.


    FUSION_LAYOUT = FusionKernelSpec('allspark', zero_name='zeros_packed', weight_name='qweight_packed', scale_name='scales_packed', fields=('_hip', '_repacked'))
    QUANT_TYPE = "allspark"
    # PACK_ARGS: inherited from AWQuantLinear. The only packer here is the AWQ
    # `pack()`; the `pack_impl` route calls pack_original, which this class lacks.

    # Measured on sm_80 (A100-class, torch 2.15.0.dev20260928+cu130): eager and an explicit
    # ``torch.cuda.graph`` capture both run with matching output. The packed
    # layout is derived in ``post_init``, so a capture does not cross the
    # ``packed_ready()`` data-pointer check; dynamo stops at EAGER on
    # ``tensor.is_inference()``.
    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.ALLSPARK,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMM: 0},
        bits=(8,),
        group_sizes=(-1, 32, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(ALLSPARK_K_ALIGN,),
        out_features_divisible_by=(ALLSPARK_N_ALIGN,),
        devices=(DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.LINUX,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16),
        compile_level=COMPILE_LEVEL.EAGER,
    )

    @classmethod
    def validate_device(cls, device):
        super().validate_device(device)
        if IS_ROCM:
            validate_allspark_hip_device(device)

    @classmethod
    def validate_once(cls):
        if IS_ROCM:
            if not allspark_hip_available():
                return False, NotImplementedError(
                    "AWQ AllSpark requires an RDNA4 device (gfx1200/gfx1201)"
                )
            return True, None
        if not allspark_supported():
            return False, NotImplementedError(
                "AWQ AllSpark requires an Ampere+ CUDA device (compute capability 80-120)"
            )
        return True, None

    def __init__(
        self,
        bits: int,
        group_size: int,
        sym: bool,
        desc_act: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = False,
        **kwargs,
    ):
        if bits != 8:
            raise ValueError(f"AWQ AllSpark supports bits=8 only, got {bits}")
        if group_size not in (-1, 32, 64, 128) and group_size != in_features:
            raise ValueError(
                f"AWQ AllSpark supports group_size in {{-1, 32, 64, 128}} (or K), got {group_size}"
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
            backend=kwargs.pop("backend", BACKEND.ALLSPARK),
            adapter=adapter,
            register_buffers=register_buffers,
            **kwargs,
        )
        if register_buffers:
            if self.scales is not None and self.scales.dtype != self.compute_dtype:
                self.scales = self.scales.to(dtype=self.compute_dtype)
            # Keep a checkpoint bias at its stored width: the kernel adds it to
            # the FP32 accumulator, so narrowing an FP32 -65536 to FP16 -inf
            # here would defeat the wide epilogue.
            if self.bias is not None and self.bias.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                self.bias = self.bias.to(dtype=torch.float32)
        self._repacked = False
        self._packed_key = None
        self._bias_key = None
        self._bias_value = None
        # Pick the kernel family once. The two extensions use different packed
        # layouts (WMMA fragments on ROCm, N32K16 on CUDA), and pairing a buffer
        # with the wrong kernel yields garbage rather than an error.
        self._hip = IS_ROCM
        if in_features % self.group_size:
            raise ValueError(
                f"AWQ AllSpark requires in_features ({in_features}) to be divisible by "
                f"group_size ({self.group_size})."
            )

    def _apply(self, fn, recurse=True):
        """Move an FP32 checkpoint bias without narrowing its stored values."""
        # The derived kernel bias belongs to the old device/dtype.
        self._bias_key = None
        self._bias_value = None
        bias = getattr(self, "bias", None)
        if bias is None or bias.dtype != torch.float32:
            return super()._apply(fn, recurse=recurse)

        def preserve_bias_width(tensor):
            if tensor is bias:
                return fn(tensor.view(torch.uint8)).view(torch.float32)
            return fn(tensor)

        return super()._apply(preserve_bias_width, recurse=recurse)

    def _kernel_bias(self):
        """Return the bias buffer the kernel should read.

        ``self.bias`` keeps the checkpoint width so an out-of-range value
        survives save/load and a dtype move. The kernel only needs FP32 when a
        value is not exactly representable; otherwise a buffer in the activation
        dtype keeps the HIP prefill branch on the half-precision ``addmm``
        instead of an FP32 matmul.

        In-place writes through the tensor advance its version and re-derive
        here. A ``.data`` write does not, so call :meth:`clear_weight_cache`
        after one, exactly like the packed weight layout.
        """
        bias = getattr(self, "bias", None)
        if bias is None:
            return None
        key = tensor_cache_key(bias)
        if self._bias_key != key:
            # A caller may replace the buffer with an ``nn.Parameter``. The
            # derived kernel copy is a cache, not model state: keep it a plain
            # tensor so it never lands in ``state_dict``.
            derived = narrow_bias_for_kernel(bias, self.compute_dtype)
            self._bias_value = (
                derived.detach() if isinstance(derived, torch.nn.Parameter) else derived
            )
            self._bias_key = key
        return self._bias_value

    @property
    def _kernel_group_size(self) -> int:
        # Preserve the user's spelling (-1 or K) for the single-group alias;
        # grouped sizes arrive as their explicit positive value.
        return self.requested_group_size

    def pack(self, linear: torch.nn.Module, scales: torch.Tensor,
             zeros: torch.Tensor, g_idx: torch.Tensor = None):
        """Quantise a dense weight into the AWQ 8-bit on-disk layout.

        Required because the inherited GPTQ packer packs along K; AWQ packs
        along N. Uses the shared ``pack_awq`` helper so a checkpoint written
        here is byte-compatible with the other AWQ backends.
        """
        from ...quantization.awq.utils.packing_utils import source_weight_out_in
        from ._awq_pack import pack_affine_awq

        del g_idx
        assert scales is not None and zeros is not None

        scale_dtype = self.scales.dtype if getattr(self, "scales", None) is not None else self.compute_dtype
        # Reject an unrepresentable storage cast before replacing module state.
        stored_scales = scale_to_storage_dtype(scales, scale_dtype)
        weight = source_weight_out_in(linear)
        # Use the stored scale grid (#5605) and keep the source weight's
        # historical promotion with the FP32 affine offset.
        qweight, qzeros = pack_affine_awq(
            weight, stored_scales, zeros, self.group_size, self.bits,
            context="AllSpark AWQ", weight_dtype=weight.dtype,
        )

        self.register_buffer("scales", stored_scales.t().contiguous().clone())
        if linear.bias is not None:
            # Keep the source width; an FP32 bias must stay FP32 through the
            # kernel's FP32 epilogue instead of narrowing to the activation
            # dtype first.
            self.register_buffer("bias", linear.bias.clone())
        else:
            self.bias = None

        self.register_buffer("qweight", qweight)
        self.register_buffer("qzeros", qzeros)
        # A re-pack replaces the checkpoint tensors, so any kernel layout built
        # from the previous ones is stale.
        self.clear_weight_cache()

    @torch.no_grad()
    def post_init(self):
        """Build (or refresh) the kernel-layout cache from the checkpoint tensors."""
        self._ensure_repacked()

    def _source_key(self):
        """Identity/version key of the checkpoint tensors this cache derives from."""
        return (
            tensor_cache_key(getattr(self, "qweight", None)),
            tensor_cache_key(getattr(self, "qzeros", None)),
            tensor_cache_key(getattr(self, "scales", None)),
        )

    def packed_ready(self) -> bool:
        """Report whether the derived kernel layout matches the current sources."""
        return bool(
            self._repacked
            and self._packed_key is not None
            and self._packed_key == self._source_key()
        )

    def clear_weight_cache(self) -> None:
        """Invalidate the derived kernel layout; the checkpoint stays authoritative.

        ``BaseQuantLinear`` calls this after ``load_state_dict`` and on
        device/dtype moves. The packed buffers are kept so a fused group's
        shared views stay alive; the next forward re-derives them from the
        checkpoint tensors that just moved or changed.
        """
        self._repacked = False
        self._packed_key = None
        # The kernel bias is derived from ``self.bias`` and is invalidated by
        # the same events as the packed layout.
        self._bias_key = None
        self._bias_value = None

    @torch.no_grad()
    def _ensure_repacked(self) -> None:
        key = self._source_key()
        if self._repacked and self._packed_key == key:
            return
        self._repack(key)

    @torch.no_grad()
    def _repack(self, key=None) -> None:
        self.validate_device(self.qweight.device)
        # Honor dtype moves performed after construction, before repacking.
        scales = self.scales.data.reshape(-1, self.out_features).contiguous()
        if self._hip:
            with torch.cuda.device(self.qweight.device):
                if not prewarm_allspark_hip_extension():
                    raise RuntimeError("AllSpark HIP extension failed to build")
                packed, packed_scales, packed_zeros = allspark_hip_repack_awq(
                    self.qweight.data,
                    self.qzeros.data,
                    scales,
                    self.out_features,
                    self.in_features,
                    self._kernel_group_size,
                )
        else:
            if not prewarm_allspark_extension():
                raise RuntimeError("AllSpark extension failed to build")
            packed, packed_scales, packed_zeros = allspark_repack_awq(
                self.qweight.data,
                self.qzeros.data,
                scales,
                self.out_features,
                self.in_features,
                self._kernel_group_size,
            )
        self.register_buffer("qweight_packed", packed, persistent=False)
        self.register_buffer("scales_packed", packed_scales, persistent=False)
        self.register_buffer("zeros_packed", packed_zeros, persistent=False)
        self._repacked = True
        self._packed_key = self._source_key() if key is None else key

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Versioned checkpoint tensors reveal in-place writes. Inference-mode
        # tensors need an explicit clear_weight_cache() after mutation.
        if not self.packed_ready():
            self._ensure_repacked()
        shape = x.shape[:-1] + (self.out_features,)
        x2d = x.reshape(-1, self.in_features).contiguous()
        bias = self._kernel_bias()
        if self._hip:
            out = allspark_hip_gemm(
                x2d,
                self.qweight_packed,
                self.scales_packed,
                self.out_features,
                b_qzeros=self.zeros_packed,
                group_size=self._kernel_group_size,
                bias=bias,
            )
        else:
            out = allspark_gemm(
                x2d,
                self.qweight_packed,
                self.scales_packed,
                self.out_features,
                b_qzeros=self.zeros_packed,
                bias=bias,
                group_size=self._kernel_group_size,
            )
        return out.reshape(shape).to(x.dtype)
