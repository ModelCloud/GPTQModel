# SPDX-FileCopyrightText: 2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AllSpark W8A16 linear (bits=8, group_size=-1/32/64/128, desc_act=False).

The module takes GPTQ-format ``qweight`` / ``scales`` and repacks them into
the kernel layout in ``post_init``.

Two device paths share this module and the ``allspark`` backend:

* CUDA (Ampere+) -> ``gptqmodel_ext/allspark`` (cp.async + mma.sync).
* ROCm RDNA4 (gfx1200/gfx1201) -> ``gptqmodel_ext/allspark_hip``
  (v_wmma 16x16x16, see ``gptqmodel/utils/allspark_hip.py``).

The packed weight layout is *not* interchangeable between them: the CUDA
kernel tiles N in 32-column blocks, the WMMA port pads N to 128. ``post_init``
picks the matching repack. The checkpoint-format ``qweight``/``scales`` stay
registered as the canonical, exportable state; ``qweight_packed`` and
``scales_packed`` are a non-persistent *derived* cache keyed on those tensors.
A checkpoint therefore never carries the wrong layout, and ``state_dict()``,
``get_state_dict_for_save()`` and ``load_state_dict()`` keep describing the
checkpoint the module was loaded from.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import GPTQQuantLinear
from ...quantization import FORMAT, METHOD
from ...utils.allspark import (
    ALLSPARK_K_ALIGN,
    ALLSPARK_N_ALIGN,
    allspark_gemm,
    allspark_repack_gptq_packed,
    allspark_supported,
    prewarm_allspark_extension,
)
from ...utils.allspark_bias import narrow_bias_for_kernel
from ...utils.allspark_hip import (
    allspark_hip_available,
    allspark_hip_gemm,
    allspark_hip_repack,
    prewarm_allspark_hip_extension,
    validate_allspark_hip_device,
)
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.rocm import IS_ROCM
from ._compile_support import COMPILE_LEVEL
from ._fusion_layout import FusionKernelSpec
from ._runtime_cache import tensor_cache_key


log = setup_logger()


class AllSparkLinear(GPTQQuantLinear):
    # GPTQ sub-kernel of the shared AllSpark backend. ``BACKEND.ALLSPARK`` plus
    # the checkpoint method/format selects this class; no GPTQ-specific backend
    # name is required.
    # 0 keeps the format registered but opts out of AUTO selection: AllSpark overlaps
    # Marlin on bits=8/group_size=-1 and should only run when asked for explicitly.
    # Per-channel (-1 / K) plus the standard grouped 8-bit layouts.
    # GPTQ loading/repacking is supported; the inherited generic packer expects
    # buffers this load-only module does not allocate.
    # The ROCm port has the same K contract (16) and pads N up to 128 inside its
    # repack, so the CUDA-side 16-column contract is sufficient for both paths.

    # Measured on sm_80 (A100-class, torch 2.15.0.dev20260928+cu130): the repacked layout is built in
    # ``post_init``, so the eager forward and an explicit ``torch.cuda.graph``
    # capture both run with matching output. Dynamo stops at EAGER on
    # ``tensor.is_inference()`` in the repack guard.
    FUSION_LAYOUT = FusionKernelSpec('allspark', gptq=True, zero_name=None, weight_name='qweight_packed', scale_name='scales_packed', fields=('_hip', '_repacked'))
    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.ALLSPARK,),
        methods=(METHOD.GPTQ,),
        formats={FORMAT.GPTQ: 0, FORMAT.GPTQ_V2: 0},
        bits=(8,),
        group_sizes=(-1, 32, 64, 128),
        desc_act=(False,),
        sym=(True,),
        in_features_divisible_by=(ALLSPARK_K_ALIGN,),
        out_features_divisible_by=(ALLSPARK_N_ALIGN,),
        devices=(DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.LINUX, PLATFORM.WIN32),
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
        """Reject devices outside the compiled kernel's architecture contract."""
        if IS_ROCM and not allspark_hip_available():
            return False, NotImplementedError(
                "AllSpark on ROCm requires an RDNA4 device (gfx1200/gfx1201)"
            )
        if not IS_ROCM and not allspark_supported():
            return False, NotImplementedError("AllSpark requires CUDA compute capability 80-120")
        return True, None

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
        register_buffers: bool = False,
        adapter=None,
        **kwargs,
    ):
        if bits != 8:
            raise ValueError(f"AllSpark supports bits=8 only, got {bits}")
        if group_size not in (-1, 32, 64, 128) and group_size != in_features:
            raise ValueError(
                f"AllSpark supports group_size in {{-1, 32, 64, 128}} (or K), got {group_size}"
            )
        if desc_act:
            raise ValueError("AllSpark does not support desc_act")

        self.compute_dtype = kwargs.get("dtype") or torch.float16

        super().__init__(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", None),
            adapter=adapter,
            register_buffers=False,
            **kwargs,
        )

        self.pack_factor = 32 // bits
        # Pick the kernel family once: the packed layouts are not interchangeable
        # and a wrong pairing produces garbage rather than an error.
        self._hip = IS_ROCM
        if in_features % self.group_size:
            raise ValueError(
                f"AllSpark requires in_features ({in_features}) to be divisible by "
                f"group_size ({self.group_size})."
            )
        self._num_groups = in_features // self.group_size
        # GPTQ layout: 4 codes per int32 along the input dimension.
        self.register_parameter(
            "qweight",
            nn.Parameter(
                torch.empty(in_features // self.pack_factor, out_features, dtype=torch.int32),
                requires_grad=False,
            ),
        )
        self.register_parameter(
            "scales",
            nn.Parameter(
                torch.empty(self._num_groups, out_features, dtype=self.compute_dtype),
                requires_grad=False,
            ),
        )
        if bias:
            # Keep the checkpoint width. The kernel adds the bias to its FP32
            # accumulator, so a value outside the activation dtype's finite
            # range (an FP32 -65536 is -inf as FP16) must not be narrowed here;
            # the loader preserves this buffer through an FP16/BF16 load.
            self.register_buffer(
                "bias", torch.zeros((out_features), dtype=torch.float32)
            )
        else:
            self.bias = None

        self._repacked = False
        self._packed_key = None
        self._bias_key = None
        self._bias_value = None

    def _apply(self, fn, recurse=True):
        """Move an FP32 checkpoint bias without narrowing its stored values."""
        # The derived kernel bias belongs to the old device/dtype.
        self._bias_key = None
        self._bias_value = None
        bias = self.bias
        if bias is None or bias.dtype != torch.float32:
            return super()._apply(fn, recurse=recurse)

        def preserve_bias_width(tensor):
            if tensor is bias:
                return fn(tensor.view(torch.uint8)).view(torch.float32)
            return fn(tensor)

        return super()._apply(preserve_bias_width, recurse=recurse)

    def _kernel_bias(self):
        """Return the bias buffer the kernel should read.

        ``self.bias`` stays FP32 so a checkpoint value outside the activation
        dtype's range survives save/load and a dtype move. The kernel only
        needs FP32 when a value is not exactly representable; otherwise a
        buffer in the activation dtype keeps the HIP prefill branch on the
        half-precision ``addmm`` instead of an FP32 matmul.

        In-place writes through the tensor advance its version and re-derive
        here. A ``.data`` write does not, so call :meth:`clear_weight_cache`
        after one, exactly like the packed weight layout.
        """
        bias = self.bias
        if bias is None:
            return None
        key = tensor_cache_key(bias)
        if self._bias_key != key:
            # A caller may replace the buffer with an ``nn.Parameter``. The
            # derived kernel copy is a cache, not model state: keep it a plain
            # tensor so it never lands in ``state_dict`` (#4790 pattern).
            derived = narrow_bias_for_kernel(bias, self.compute_dtype)
            self._bias_value = derived.detach() if isinstance(derived, nn.Parameter) else derived
            self._bias_key = key
        return self._bias_value

    @torch.no_grad()
    def post_init(self):
        """Build (or refresh) the kernel-layout cache from the checkpoint tensors."""
        self._ensure_repacked()

    def _source_key(self):
        """Identity/version key of the checkpoint tensors this cache derives from."""
        return (
            tensor_cache_key(getattr(self, "qweight", None)),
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
        qweight = self.qweight.data
        self.validate_device(qweight.device)
        k4, n = qweight.shape
        k = k4 * self.pack_factor
        scales = self.scales.data.reshape(self._num_groups, self.out_features).contiguous()
        if self._hip:
            # The RDNA4 WMMA repack takes an unpacked (K, N) byte plane.
            codes = (
                qweight.contiguous()
                .view(torch.uint8)
                .view(k4, n, self.pack_factor)
                .permute(0, 2, 1)
                .reshape(k, n)
            )
            with torch.cuda.device(qweight.device):
                if not prewarm_allspark_hip_extension():
                    raise RuntimeError("AllSpark HIP extension failed to build")
                packed, packed_scales, _ = allspark_hip_repack(
                    codes.contiguous(), scales, self.out_features, self.in_features,
                    group_size=self.requested_group_size,
                )
        else:
            if not prewarm_allspark_extension():
                raise RuntimeError("AllSpark extension failed to build")
            # Read the checkpoint's packed int32 words directly: no full (K, N)
            # byte plane is materialized for the CUDA repack.
            packed, packed_scales, _ = allspark_repack_gptq_packed(
                qweight, scales, self.out_features, self.in_features,
                group_size=self.requested_group_size,
            )
        self.register_buffer("qweight_packed", packed, persistent=False)
        self.register_buffer("scales_packed", packed_scales, persistent=False)
        self._repacked = True
        self._packed_key = self._source_key() if key is None else key

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Versioned checkpoint tensors reveal in-place writes. Inference-mode
        # tensors need an explicit clear_weight_cache() after mutation.
        if not self.packed_ready():
            self._ensure_repacked()
        shape = x.shape[:-1] + (self.out_features,)
        x2d = x.reshape(-1, self.in_features).contiguous()
        # The bias is added inside the kernel's FP32 epilogue, never to the
        # already narrowed output: FP16 65536 + (-32768) is 32768, while the
        # narrowed partial sum is inf.
        bias = self._kernel_bias()
        if self._hip:
            out = allspark_hip_gemm(
                x2d,
                self.qweight_packed,
                self.scales_packed,
                self.out_features,
                group_size=self.requested_group_size,
                bias=bias,
            )
        else:
            out = allspark_gemm(
                x2d, self.qweight_packed, self.scales_packed, self.out_features,
                bias=bias, group_size=self.requested_group_size,
            )
        return out.reshape(shape).to(x.dtype)
