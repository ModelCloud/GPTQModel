# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# Adapted from turboderp exllama: https://github.com/turboderp/exllamav2

import threading
from typing import List, Optional, Tuple

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import GPTQQuantLinear
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ...utils.exllamav2 import (
    EXLLAMAV2_GPTQ_ROCM_UNSUPPORTED,
    ScratchSpace,
    exllamav2_free_q_matrix,
    exllamav2_gemm_half_q_half,
    exllamav2_gptq_runtime_available,
    exllamav2_gptq_runtime_error,
    exllamav2_make_q_matrix,
)
from ...utils.host import to_cpu
from ...utils.logger import setup_logger
from ...utils.rocm import IS_ROCM
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._fusion_layout import FusionKernelSpec
from ._g_idx import validate_g_idx_bounds
from ._numerics import fp32_epilogue_context
from ._runtime_cache import tensor_cache_key


log = setup_logger()

# A post-load first forward can run from several free-threaded workers after
# `clear_weight_cache()`. Without serialization each worker built (and leaked)
# its own native q-matrix. Only the cold rebuild takes the lock; the fast path
# in `_ensure_q_handle` stays lock-free.
_Q_HANDLE_REBUILD_LOCK = threading.Lock()


def _torch_device(idx):
    if idx == -1:
        return "cpu"
    return f"cuda:{idx}"


def _q_fast_signature(tensor):
    """Cheap change detector for one tensor bound into a native q-matrix."""

    if tensor is None:
        return None
    # Inference tensors have no version counter; PyTorch raises instead of
    # returning one. Resolve that once here, where the snapshot is built, and
    # store ``None`` so the per-forward check never enters an exception
    # handler. Their storage identity is still covered by the other fields.
    version = None if tensor.is_inference() else tensor._version
    return (version, tensor.data_ptr(), tensor.dtype, tensor.shape)


def _q_live_tensors(layer):
    """Read the packed module tensors without ``nn.Module.__getattr__``.

    Registered buffers live in ``_buffers``; going through the module
    attribute path costs a dictionary-chain lookup for each tensor on every
    forward. Test doubles that are not modules keep the attribute fallback.
    """

    buffers = getattr(layer, "_buffers", None)
    if buffers is not None:
        qweight = buffers.get("qweight")
        qzeros = buffers.get("qzeros")
        scales = buffers.get("scales")
        g_idx = buffers.get("g_idx")
        if qweight is not None and qzeros is not None and scales is not None and g_idx is not None:
            return (qweight, qzeros, scales, g_idx)
    return (layer.qweight, layer.qzeros, layer.scales, layer.g_idx)


def _q_fast_matches(tensors, signatures, live):
    """Whether a cached native q-matrix still matches the packed tensors.

    The first four snapshot entries are the module's packed buffers; later
    entries are derived by ``make_q_matrix`` and only change with the handle.
    Object identity catches replacement, ``_version`` catches in-place
    writes, and the storage fields catch ``.data =`` swaps. Inference tensors
    carry a ``None`` version because PyTorch does not track one.
    """

    if len(tensors) < len(live):
        return False
    if (
        tensors[0] is not live[0]
        or tensors[1] is not live[1]
        or tensors[2] is not live[2]
        or tensors[3] is not live[3]
    ):
        return False
    for tensor, signature in zip(tensors, signatures):
        if tensor is None or signature is None:
            if tensor is not signature:
                return False
            continue
        version = signature[0]
        if version is not None and tensor._version != version:
            return False
        if (
            tensor.data_ptr() != signature[1]
            or tensor.dtype is not signature[2]
            or tensor.shape != signature[3]
        ):
            return False
    return True


class ExllamaV2Linear(GPTQQuantLinear):
    # TODO: intel is reporting v2 has accuracy issues with group-size == 16 for this kernel
    # disable for now until we can validate this issue: ref https://github.com/ModelCloud/GPTQModel/issues/1515



    # ``gemm_half_q_half`` has a native quantized GEMM only for FP16
    # activations. BF16/FP32 inputs take the extension's dense fallback, which
    # rebuilds the full FP16 weight and an FP32 copy on every forward
    # (~266 MiB and ~640 us for a 4096x11008 layer, see #4213). AUTO must
    # therefore rank ExLlamaV2 below kernels with a native path for those
    # dtypes. Explicit backend selection still reaches this kernel.
    FUSION_LAYOUT = FusionKernelSpec("exllamav2", shared_input_index="g_idx", private_fields=('q_handle', '_fusion_native_view'))
    AUTO_NON_FP16_PRIORITY = 1


    # Measured on sm_80 (A100-class, torch 2.15.0.dev20260928+cu130): eager and an explicit
    # ``torch.cuda.graph`` capture both run with matching output; the q-handle
    # is built in ``post_init``, so ``forward`` only dispatches. Dynamo stops at
    # EAGER on the q-handle cache's data-pointer comparison.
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
        backends=(BACKEND.GPTQ_EXLLAMA_V2,),
        methods=(METHOD.GPTQ,),
        formats={FORMAT.GPTQ: 80, FORMAT.GPTQ_V2: 80},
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

    @classmethod
    def auto_select_priority(cls, fmt, dtype=None):
        priority = super().auto_select_priority(fmt, dtype)
        if dtype is not None and dtype != torch.float16:
            # Never raise the declared rank; only demote the dense fallback.
            return min(priority, cls.AUTO_NON_FP16_PRIORITY)
        return priority

    # for transformers/optimum tests compat
    QUANT_TYPE = "exllamav2"
    POST_INIT_SCRATCH_SPACE = True

    """Linear layer implementation with per-group 4-bit quantization of the weights"""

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
        adapter: Adapter = None,
        register_buffers: bool = True,
        **kwargs, ):
        # backup original values
        # self.original_out_features = out_features
        # self.original_in_features = in_features
        #
        # # auto pad
        # group_size = group_size if group_size != -1 else in_features
        # out_features = out_features + (-out_features % 32)
        # in_features = in_features + (-in_features % group_size)
        # self.in_features_padding_size = in_features - self.original_in_features
        # self.in_features_padding_shape = (0, self.in_features_padding_size)

        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.GPTQ_EXLLAMA_V2),
            adapter=adapter,
            register_buffers=register_buffers,
            register_buffers_in_features=in_features,
            register_buffers_out_feature=out_features,
            **kwargs)

        self.q_handle = None
        self.q_tensors = None
        self._q_handle_key = None
        # (tensors, signatures) snapshot for the per-forward handle fast path.
        self._q_fast = None
        # Set here so the steady-state forward does not pay a failed
        # ``getattr`` lookup; fusion code promotes it when it installs a view.
        self._fusion_native_view = False
        self._native_shuffled = False

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        # The native ExLlamaV2 extension is CUDA-only: hipcc cannot build it and
        # the kernel had accuracy regressions on ROCm. Fail fast with an
        # actionable error instead of attempting the JIT build (~15 s of hipcc
        # errors) and surfacing a build failure.
        if IS_ROCM:
            return False, NotImplementedError(EXLLAMAV2_GPTQ_ROCM_UNSUPPORTED)
        if not exllamav2_gptq_runtime_available():
            return False, ImportError(exllamav2_gptq_runtime_error())
        return True, None

    def post_init(self, scratch_space: ScratchSpace):
        # resize due to padding after model weights have been loaded
        # if self.out_features != self.original_out_features or self.in_features != self.original_in_features:
        #     self.qweight.resize_(self.in_features // self.pack_dtype_bits * self.bits, self.out_features)
        #     self.qzeros.resize_(
        #         math.ceil(self.in_features / self.group_size),
        #         self.out_features // self.pack_dtype_bits * self.bits
        #     )
        #     self.scales.resize_(math.ceil(self.in_features / self.group_size), self.out_features)
        #     self.g_idx = torch.tensor([i // self.group_size for i in range(self.in_features)], dtype=torch.int32, device=self.g_idx.device)
        #     if self.bias is not None:
        #         self.bias.resize_(self.out_features)

        self._release_q_handle()
        # ext_make_q_matrix only accepts float16
        self.scales = self.scales.to(dtype=torch.float16)
        # ExLlamaV2's make_sequential() indexes a host histogram with g_idx
        # directly (no negative wrap), so reject out-of-range values before the
        # native handle is built at load time rather than corrupting the heap.
        g_idx = getattr(self, "g_idx", None)
        if g_idx is not None and g_idx.numel() > 0 and not bool((g_idx == 0).all().item()):
            validate_g_idx_bounds(
                g_idx,
                self.scales,
                layer_name=f"ExLlamaV2 `{self.name}`",
                allow_negative_wrap=False,
            )
        self.q_tensors = None
        self._ensure_q_handle()

        super().post_init()

    def _native_handle_key(self):
        return tuple(tensor_cache_key(tensor) for tensor in self.q_tensors.values())

    def _clone_fusion_handle(self):
        from ...utils.exllamav2 import exllamav2_clone_q_matrix

        handle, _ = exllamav2_clone_q_matrix(self)
        return handle

    def _release_q_handle(self) -> None:
        if self.q_handle is not None:
            exllamav2_free_q_matrix(self.q_handle)
            self.q_handle = None
        self._q_handle_key = None
        self._q_fast = None

    def clear_weight_cache(self) -> None:
        """Release native pointers derived from the current packed buffers."""

        # Pair with the rebuild lock so a forward cannot publish a handle
        # while another thread is releasing the packed tensor mapping.
        with _Q_HANDLE_REBUILD_LOCK:
            self._release_q_handle()
            self.q_tensors = None

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if getattr(self, "_native_shuffled", False):
            from ...utils.checkpoint_state import is_checkpoint_serialization

            if is_checkpoint_serialization():
                raise RuntimeError(
                    "ExLlamaV2 shuffles `qweight` in place into its native runtime layout; "
                    "the original checkpoint words cannot be reconstructed. Use "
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
        native_shuffled = bool(local_metadata.get("exllamav2_native_shuffled", False))
        if prefix + "qweight" in state:
            self._release_q_handle()
            if getattr(self, "_fusion_native_view", False):
                # A checkpoint must not be copied into a strided slice of the
                # group's finalized words. Detach every borrowed operand.
                for name in ("qweight", "qzeros", "scales", "bias"):
                    tensor = getattr(self, name, None)
                    if tensor is not None:
                        self.register_buffer(name, tensor.clone(memory_format=torch.contiguous_format))
                self._fusion_native_view = False
            self.q_tensors = None
        super()._load_from_state_dict(*args, **kwargs)
        if prefix + "qweight" in state:
            # Standard checkpoints contain raw words; a Torch state_dict from
            # this finalized module carries its layout in local metadata.
            self._native_shuffled = native_shuffled

    def _ensure_q_handle(self) -> int:
        if getattr(self, "_fusion_native_view", False):
            if self.q_handle is None:
                raise RuntimeError("ExLlamaV2 fusion view lost its native descriptor")
            return self.q_handle
        # Fast path: the native matrix only has to be rebuilt when a packed
        # tensor is replaced or written in place. Comparing the live tensors
        # against a stored identity + (version, data_ptr, dtype, shape)
        # snapshot is much cheaper than rebuilding the dict, merging it, and
        # hashing every tensor on every forward. In-place writes bump
        # ``_version``; ``.data =`` swaps change ``data_ptr``; a replacement
        # changes the object identity. Inference tensors have no version
        # counter, which is why the identity/pointer fields stay in the key.
        fast = getattr(self, "_q_fast", None)
        if fast is not None and self.q_handle is not None:
            tensors, signatures = fast
            if _q_fast_matches(tensors, signatures, _q_live_tensors(self)):
                return self.q_handle
        # A post-load first forward can run from several free-threaded workers.
        # Serialize only this cold rebuild; steady-state forwards stay
        # lock-free. Re-check under the lock so the workers that queued behind
        # the first builder reuse its handle instead of building and leaking
        # another native q-matrix.
        with _Q_HANDLE_REBUILD_LOCK:
            fast = getattr(self, "_q_fast", None)
            if fast is not None and self.q_handle is not None:
                tensors, signatures = fast
                if _q_fast_matches(tensors, signatures, _q_live_tensors(self)):
                    return self.q_handle
            if self.scales.dtype != torch.float16:
                self.scales = self.scales.to(dtype=torch.float16)
            tensors = {
                "qweight": self.qweight,
                "qzeros": self.qzeros,
                "scales": self.scales,
                "g_idx": self.g_idx,
            }
            if self.q_tensors is None:
                self.q_tensors = tensors
            else:
                self.q_tensors.update(tensors)
            key = self._native_handle_key()
            if (
                self.q_handle is not None
                and self._q_handle_key is not None
                and self._q_handle_key != key
            ):
                self._release_q_handle()
            if self.q_handle is None:
                already_shuffled = getattr(self, "_native_shuffled", False)
                if already_shuffled:
                    self.q_handle = self.ext_make_q_matrix(self.q_tensors, already_shuffled=True)
                else:
                    self.q_handle = self.ext_make_q_matrix(self.q_tensors)
                self._native_shuffled = True
                # Act-order matrix creation adds/fills q_perm and q_invperm in
                # ``q_tensors``. Key the completed dictionary so the next forward
                # does not mistake those newly inserted tensors for a replacement
                # and rebuild the native matrix every call.
                self._q_handle_key = self._native_handle_key()
            tensors = tuple(self.q_tensors.values())
            self._q_fast = (tensors, tuple(_q_fast_signature(tensor) for tensor in tensors))
            return self.q_handle

    def list_buffers(self) -> List:
        buf = super().list_buffers()
        if hasattr(self, "q_tensors") and self.q_tensors is not None:
            buf.append(self.q_tensors)
        return buf

    def forward(self, x: torch.Tensor, force_cuda=False):
        # TODO FIXME: parent should never call us if there is no data to process
        # check: https://github.com/ModelCloud/GPTQModel/issues/1361
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)

        x_dtype = x.dtype
        # TODO: need to run checks to make sure there is no performance regression padding with F.pad
        # if in_features is padded, we need to pad the input as well
        # if x.size(-1) != self.in_features:
        #     x = F.pad(x, self.in_features_padding_shape)


        handle, temporaries = self._ensure_q_handle(), None
        if getattr(self, "_fusion_native_view", False):
            from ...utils.exllamav2 import exllamav2_clone_q_matrix

            handle, temporaries = exllamav2_clone_q_matrix(self, compact=True)
        # Bias needs the wide reduction from either native FP16 GEMM or the
        # BF16/FP32 reconstruction and matmul path.
        wide_bias = self.bias is not None
        try:
            if wide_bias and x.dtype != torch.float16:
                with fp32_epilogue_context(x.device.type):
                    out = self.ext_gemm_half_q_half(
                        x, handle, self.out_features, force_cuda, out_dtype=torch.float32,
                    )
            else:
                out = self.ext_gemm_half_q_half(
                    x, handle, self.out_features, force_cuda,
                    out_dtype=torch.float32 if wide_bias else None,
                )
        finally:
            if temporaries is not None:
                from ...utils.exllamav2 import exllamav2_free_q_matrix

                exllamav2_free_q_matrix(handle)
                # Release compact operands before the bias, adapter and output cast.
                del temporaries

        if self.bias is not None:
            # Every biased launch above requests an FP32 ``out``, so
            # ``out.float()`` is that tensor and the epilogue reduces in
            # FP32. For an FP16/BF16/FP32 bias the elementwise kernel widens
            # each element in-register, which is the same rounding as the
            # previous ``bias.to(dtype=float32)`` copy but without allocating
            # and copying a full-width bias on every forward. Any other
            # stored bias dtype keeps the explicit FP32 cast so the
            # arithmetic dtype is unchanged.
            bias = self.bias
            if bias.device != out.device or bias.dtype not in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
            ):
                bias = bias.to(device=out.device, dtype=torch.float32)
            if torch.is_grad_enabled() and (
                x.requires_grad or bias.requires_grad or out.requires_grad
            ):
                # Keep the differentiable out-of-place add. The kernel's
                # output is call-local, so the inference path can fold the
                # bias into it instead of holding a second FP32 output.
                out = out.float() + bias
            else:
                out.add_(bias)

        return finish_adapter(x, out, self.adapter, output_dtype=x_dtype)

    def temp_dq_size(self):
        """Bytes of retained dense-weight scratch: zero by design.

        The kernel never keeps a reconstructed FP16 weight. The row-count
        fallback in the extension allocates a transient tensor per call, so no
        dense buffer is attached to the handle or the model.
        """
        return 0

    def temp_fwd_size(self, max_input_len, max_batch_size):
        return self.out_features * max_input_len * max_batch_size * 4 + 128

    def scratch_space_fixed(self, max_input_len=2048, max_batch_size=8):
        return self.temp_dq_size() + self.temp_fwd_size(max_input_len, max_batch_size)

    def ext_gemm_half_q_half(self, x, q_handle, q4_width, force_cuda, out_dtype=None):
        """Matrix multiplication, returns x @ q4"""
        output_shape = x.shape[:-1] + (q4_width,)
        x = x.reshape(-1, x.shape[-1]).contiguous()
        output = torch.empty(
            (x.shape[0], q4_width),
            dtype=x.dtype if out_dtype is None else out_dtype,
            device=x.device,
        )
        exllamav2_gemm_half_q_half(x, q_handle, output, force_cuda)
        return output.view(output_shape)

    def ext_make_q_matrix(self, w: dict, key: str = None, *, already_shuffled: bool = False):
        """
        Create Q matrix
        """
        # EXL2
        # won't work as the moment because the tensors are not the same.
        if "q_weight" in w:
            if not already_shuffled:
                w["q_scale_max"] /= 256
            w["q_perm"] = w["q_perm"].short()
            w["q_invperm"] = w["q_invperm"].short()
            return exllamav2_make_q_matrix(
                w["q_weight"],
                w["q_perm"],
                w["q_invperm"],
                w["q_scale"],
                w["q_scale_max"],
                w["q_groups"],
                None,
                None,
                None,
                already_shuffled=already_shuffled,
            )
        # GPTQ
        elif "qweight" in w:
            if w["scales"].dtype == torch.float:
                w["scales"] = w["scales"].half()

            # GPTQ with g_idx (act_order)
            if "g_idx" in w and not (w["g_idx"] == 0).all().item():
                if already_shuffled:
                    perm = torch.argsort(w["g_idx"], stable=True).to(device=w["qweight"].device, dtype=torch.short)
                    invperm = torch.argsort(perm, stable=True).to(dtype=torch.short)
                    w["q_perm"], w["q_invperm"] = perm, invperm
                else:
                    w["q_perm"] = torch.empty(
                        (w["qweight"].shape[0] * 8,),
                        dtype=torch.short,
                        device=w["qweight"].device,
                    )
                    w["q_invperm"] = torch.empty_like(w["q_perm"])
                # make_q4 segfaults if g_idx is not on cpu in the act-order case. In the non act-order case, None needs to be passed for g_idx.
                return exllamav2_make_q_matrix(
                    w["qweight"],
                    w["q_perm"],
                    w["q_invperm"],
                    None,
                    None,
                    None,
                    w["qzeros"],
                    w["scales"],
                    None if already_shuffled else to_cpu(w["g_idx"]),
                    **({"already_shuffled": True} if already_shuffled else {}),
                )
            # GPTQ without g_idx
            else:
                return exllamav2_make_q_matrix(
                    w["qweight"],
                    None,
                    None,
                    None,
                    None,
                    None,
                    w["qzeros"],
                    w["scales"],
                    None,
                    **({"already_shuffled": True} if already_shuffled else {}),
                )
        else:
            raise ValueError("q_weight not found in exllama v2 quantized weights")
