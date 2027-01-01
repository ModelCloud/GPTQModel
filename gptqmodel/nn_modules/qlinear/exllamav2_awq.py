# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import AWQuantLinear
from ...quantization import FORMAT, METHOD
from ...quantization.awq.utils.packing_utils import unpack_reorder_pack
from ...utils.backend import BACKEND
from ...utils.exllamav2 import (
    EXLLAMAV2_AWQ_ROCM_UNSUPPORTED,
    ScratchSpace,
    exllamav2_awq_gemm_half_q_half,
    exllamav2_awq_make_q_matrix,
    exllamav2_awq_runtime_available,
    exllamav2_awq_runtime_error,
    exllamav2_free_q_matrix,
    next_multiple,
)
from ...utils.logger import setup_logger
from ...utils.rocm import IS_ROCM
from ._adapter_output import finish_awq_output
from ._compile_support import COMPILE_LEVEL
from ._fusion_layout import FusionKernelSpec
from ._numerics import fp32_bias_operand, fp32_epilogue_context
from ._runtime_cache import tensor_cache_key


log = setup_logger()


class AwqExllamaV2Linear(AWQuantLinear):
    # TODO: intel is reporting v2 has accuracy issues with group-size == 16 for this kernel
    # disable for now until we can validate this issue: ref https://github.com/ModelCloud/GPTQModel/issues/1515



    # ``ext_awq.cpp`` has a native quantized GEMM only for FP16 activations.
    # BF16/FP32 inputs take the extension's dense fallback, which rebuilds the
    # full FP16 weight and an FP32 copy on every forward (the same fallback
    # #4213 measured for the GPTQ sibling). AUTO must therefore rank ExLlamaV2
    # below kernels with a native path for those dtypes. Explicit backend
    # selection still reaches this kernel.
    FUSION_LAYOUT = FusionKernelSpec("exllamav2", private_fields=('q_handle', '_fusion_native_view'))
    AUTO_NON_FP16_PRIORITY = 1


    # for transformers/optimum tests compat
    QUANT_TYPE = "awq_exllamav2"
    POST_INIT_SCRATCH_SPACE = True

    @classmethod
    def auto_select_priority(cls, fmt, dtype=None):
        priority = super().auto_select_priority(fmt, dtype)
        if dtype is not None and dtype != torch.float16:
            # Never raise the declared rank; only demote the dense fallback.
            return min(priority, cls.AUTO_NON_FP16_PRIORITY)
        return priority

    # Measured on sm_80 (A100-class, torch 2.15.0.dev20260928+cu130): eager and an explicit
    # ``torch.cuda.graph`` capture both run with matching output; the q-handle
    # cache is filled before capture, so ``forward`` only dispatches. Dynamo
    # stops at EAGER on ``tensor.is_inference()``.
    TRAITS = frozenset({
        KERNEL_TRAIT.REQUIRES_FORMAT_V2,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.AWQ_EXLLAMA_V2,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMM: 80},
        bits=(4,),
        group_sizes=(-1, 32, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(32,),
        out_features_divisible_by=(32,),
        devices=(DEVICE.CUDA,),
        platforms=(PLATFORM.LINUX, PLATFORM.WIN32),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        compile_level=COMPILE_LEVEL.EAGER,
    )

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
            adapter: Adapter = None,
            **kwargs,
    ):
        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.AWQ_EXLLAMA_V2),
            adapter=adapter,
            **kwargs)
        self.q_handle = None
        self._awq_repacked = False
        self._q_handle_key = None
        self._native_shuffled = False

    @classmethod
    def validate_once(cls):
        # The native ExLlamaV2 AWQ extension is CUDA-only: hipcc cannot build it
        # and the kernel had accuracy regressions on ROCm. Fail fast with an
        # actionable error instead of attempting the JIT build.
        if IS_ROCM:
            return False, NotImplementedError(EXLLAMAV2_AWQ_ROCM_UNSUPPORTED)
        # Validate through the shared JIT loader so import-time checks match the
        # runtime build path used on first kernel access.
        if not exllamav2_awq_runtime_available():
            return False, ImportError(exllamav2_awq_runtime_error())
        return True, None

    def ext_make_q_matrix_awq(self, qweight, qzeros, scales, *, already_shuffled=False) -> int:
        runtime_scales = scales if scales.dtype == torch.float16 else scales.to(dtype=torch.float16)
        return exllamav2_awq_make_q_matrix(
            qweight,
            None,
            None,
            None,
            None,
            None,
            qzeros,
            runtime_scales,
            None,
            **({"already_shuffled": True} if already_shuffled else {}),
        )

    def post_init(self, scratch_space: ScratchSpace):
        # if self.padded_infeatures != self.in_features:
        #     self.qweight.resize_(self.padded_infeatures // self.pack_dtype_bits * self.bits, self.out_features)
        #     self.qzeros.resize_(
        #         math.ceil(self.padded_infeatures / self.group_size),
        #         self.out_features // self.pack_dtype_bits * self.bits
        #     )
        #     self.scales.resize_((math.ceil(self.padded_infeatures / self.group_size), self.out_features), )
        #     self.g_idx = torch.tensor([i // self.group_size for i in range(self.padded_infeatures)], dtype=torch.int32,
        #                               device=self.g_idx.device)

        if not exllamav2_awq_runtime_available():
            raise ModuleNotFoundError("ExLlamaV2 AWQ torch.ops kernels are not properly installed. Error: " + exllamav2_awq_runtime_error())

        self._release_q_handle()
        # awq only accepts float16
        self.scales = self.scales.to(dtype=torch.float16)

        assert self.qweight.device.type == "cuda"
        assert self.qweight.device.index is not None

        self._ensure_q_handle()

        super().post_init()

    def _native_handle_key(self):
        return (
            tensor_cache_key(self.qweight),
            tensor_cache_key(self.qzeros),
            tensor_cache_key(self.scales),
        )

    def _clone_fusion_handle(self):
        from ...utils.exllamav2 import exllamav2_clone_q_matrix

        handle, _ = exllamav2_clone_q_matrix(self, awq=True)
        return handle

    def _release_q_handle(self) -> None:
        if self.q_handle is not None:
            exllamav2_free_q_matrix(self.q_handle, awq=True)
            self.q_handle = None
        self._q_handle_key = None

    def clear_weight_cache(self) -> None:
        """Release native pointers derived from the current packed buffers."""

        self._release_q_handle()

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if getattr(self, "_awq_repacked", False) or getattr(self, "_native_shuffled", False):
            from ...utils.checkpoint_state import is_checkpoint_serialization

            if is_checkpoint_serialization():
                raise RuntimeError(
                    "ExLlamaV2 AWQ repacks and shuffles `qweight` into its native runtime "
                    "layout; the original checkpoint tensors cannot be reconstructed. Use "
                    "`model.save()` for a loadable checkpoint, or "
                    "reload the original checkpoint."
                )
        super()._save_to_state_dict(destination, prefix, keep_vars)
        metadata = getattr(destination, "_metadata", None)
        if metadata is not None:
            metadata.setdefault(prefix[:-1], {})["exllamav2_native_shuffled"] = self._native_shuffled

    def _load_from_state_dict(self, *args, **kwargs):
        state = args[0] if args else kwargs.get("state_dict", {})
        prefix = args[1] if len(args) > 1 else kwargs.get("prefix", "")
        local_metadata = args[2] if len(args) > 2 else kwargs.get("local_metadata", {})
        runtime_state = bool(local_metadata.get("exllamav2_native_shuffled", False))
        weight = state.get(prefix + "qweight")
        native_shape = (self.in_features // self.pack_factor, self.out_features)
        if self._awq_repacked and not runtime_state:
            if weight is not None and tuple(weight.shape) != native_shape and prefix + "qzeros" not in state:
                raise RuntimeError("ExLlamaV2 AWQ checkpoint qweight also requires qzeros")
            if weight is None and prefix + "qzeros" in state:
                raise RuntimeError("ExLlamaV2 AWQ checkpoint qzeros also requires qweight")
        if weight is not None:
            self._release_q_handle()
            if getattr(self, "_fusion_native_view", False):
                for name in ("qweight", "qzeros", "scales", "bias"):
                    tensor = getattr(self, name, None)
                    if tensor is not None:
                        self.register_buffer(name, tensor.clone(memory_format=torch.contiguous_format))
                self._fusion_native_view = False
            for name in ("qweight", "qzeros"):
                incoming = state.get(prefix + name)
                current = getattr(self, name)
                if incoming is not None and current.shape != incoming.shape:
                    self.register_buffer(name, torch.empty(incoming.shape, dtype=current.dtype, device=current.device))
        super()._load_from_state_dict(*args, **kwargs)
        if weight is not None:
            self._awq_repacked = tuple(weight.shape) == native_shape
            self._native_shuffled = self._awq_repacked

    def _ensure_q_handle(self) -> int:
        if getattr(self, "_fusion_native_view", False):
            if self.q_handle is None:
                raise RuntimeError("ExLlamaV2 AWQ fusion view lost its native descriptor")
            return self.q_handle
        if self.scales.dtype != torch.float16:
            self.scales = self.scales.to(dtype=torch.float16)
        native_shape = (self.in_features // self.pack_factor, self.out_features)
        if self._awq_repacked and tuple(self.qweight.shape) != native_shape:
            # A caller can replace the registered buffers with checkpoint
            # words after a native handle was built. Clearing the handle does
            # not reset the one-way flag, but the raw AWQ layout has a distinct
            # shape. Repack it before binding another native descriptor.
            self._release_q_handle()
            self._awq_repacked = False
            self._native_shuffled = False
        if not self._awq_repacked:
            # A state-dict load restores checkpoint words. Finalize them before
            # binding a new descriptor, just as post_init does on first load.
            self.qweight, self.qzeros = unpack_reorder_pack(self.qweight, self.qzeros, self.bits)
            self._awq_repacked = True
        key = self._native_handle_key()
        if self.q_handle is not None and self._q_handle_key != key:
            self._release_q_handle()
        if self.q_handle is None:
            already_shuffled = getattr(self, "_native_shuffled", False)
            self.q_handle = self.ext_make_q_matrix_awq(
                self.qweight, self.qzeros, self.scales,
                **({"already_shuffled": True} if already_shuffled else {}),
            )
            self._native_shuffled = True
            self._q_handle_key = key
        return self.q_handle

    def forward(self, x: torch.Tensor):
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)
        self._ensure_q_handle()
        # The availability probe resolves the JIT extension, so pay it once per
        # module. A failed probe is never memoised.
        if not getattr(self, "_runtime_ok", False):
            if not exllamav2_awq_runtime_available():
                raise ModuleNotFoundError(
                    "ExLlamaV2 AWQ torch.ops kernels are not properly installed. Error: "
                    + exllamav2_awq_runtime_error()
                )
            self._runtime_ok = True

        input_dtype = x.dtype
        out_shape = x.shape[:-1] + (self.out_features,)

        x = x.reshape(-1, x.shape[-1]).contiguous()
        # LoRA runs after the visible output cast and must receive the
        # caller's activation dtype, so adapter weights stay in that dtype.
        adapter_x = x
        # A biased projection needs the wide result from either the native
        # FP16 path or the BF16 reconstruction and matmul path.
        wide_bias = self.bias is not None
        out = torch.empty(
            (x.shape[0], self.out_features),
            dtype=torch.float32 if wide_bias else x.dtype,
            device=x.device,
        )
        handle, temporaries = self.q_handle, None
        if getattr(self, "_fusion_native_view", False):
            from ...utils.exllamav2 import exllamav2_clone_q_matrix

            handle, temporaries = exllamav2_clone_q_matrix(self, awq=True, compact=True)
        try:
            if wide_bias and x.dtype != torch.float16:
                with fp32_epilogue_context(x.device.type):
                    exllamav2_awq_gemm_half_q_half(x, handle, out, False)
            else:
                exllamav2_awq_gemm_half_q_half(x, handle, out, False)
        finally:
            if temporaries is not None:
                from ...utils.exllamav2 import exllamav2_free_q_matrix

                exllamav2_free_q_matrix(handle, awq=True)
                # Release compact operands before the bias, adapter and output cast.
                del temporaries

        if self.bias is not None:
            bias = fp32_bias_operand(self.bias, out.device)
            if (
                torch.promote_types(out.dtype, bias.dtype) != out.dtype
                or (torch.is_grad_enabled() and (
                    x.requires_grad or bias.requires_grad or out.requires_grad
                ))
            ):
                # A wider bias (FP64) or an autograd-tracked call keeps the
                # out-of-place promotion; otherwise fold the bias into the
                # call-local FP32 output without a second full-width plane.
                out = out + bias
            else:
                out.add_(bias)
        out = finish_awq_output(adapter_x, out, self.adapter, input_dtype)
        return out.view(out_shape)

    def temp_dq_size(self):
        """Bytes of retained dense-weight scratch: zero by design.

        The quantized kernel decodes inside its launch and the row-count
        fallback allocates a transient tensor per call, so no dense weight
        buffer is attached to the handle or the model.
        """
        return 0

    def temp_fwd_size(self, max_input_len, max_batch_size):
        """
        Returns the size of the temporary buffer required for the fwd kernel.
        """
        return self.out_features * max_input_len * max_batch_size * 4 + 128

    def scratch_space_fixed(self, max_input_len=2048, max_batch_size=8):
        """
        Returns the size of the fixed scratch space required for the kernel.
        """
        return self.temp_dq_size() + self.temp_fwd_size(max_input_len, max_batch_size)


__all__ = ["AwqExllamaV2Linear", "next_multiple"]
