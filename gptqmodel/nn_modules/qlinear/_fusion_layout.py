# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Explicit native storage contracts for projection fusion.

These contracts describe output axes in finalized packed layouts. No backend is
selected or substituted here; an unknown exact kernel type remains ineligible.
"""

from __future__ import annotations

import copy
import math
from dataclasses import KW_ONLY, dataclass

import torch


@dataclass(frozen=True)
class FusionKernelSpec:
    layout: str
    _: KW_ONLY
    # Only ordinary packed matrices have a single packed dimension.
    packed_axis: int | None = None
    # The named operand maps input channels to groups or a shared permutation.
    shared_input_index: str | None = None
    compiled_projection_bits: frozenset[int] = frozenset()
    rebuild_from_buffers: bool = False
    projection_lora: bool = False
    equal_qkv_widths: bool = False
    transform_accepts_dtype: bool = True
    pack_dtype: torch.dtype = torch.int32
    fields: tuple[str, ...] = ()
    zero_name: str | None = "qzeros"
    private_fields: tuple[str, ...] = ()
    weight_name: str = "qweight"
    scale_name: str = "scales"

    def __post_init__(self):
        if self.layout in ("packed", "packed_fp8"):
            if type(self.packed_axis) is not int or self.packed_axis not in (0, 1):
                raise ValueError("Packed fusion requires an explicit packing axis")
        elif self.packed_axis is not None:
            raise ValueError("Only packed layouts support a packing axis")
        if self.projection_lora and not self.rebuild_from_buffers:
            raise ValueError("Projection LoRA requires an executor rebuilt from buffers")
        name = self.shared_input_index
        if name is not None and (not isinstance(name, str) or not name.isidentifier()
                                 or name in dict(self.axes)):
            raise ValueError("Expected a shared input index distinct from concatenated operands")
        bits = self.compiled_projection_bits
        if not isinstance(bits, frozenset) or any(type(width) is not int for width in bits):
            raise TypeError("compiled_projection_bits must be a frozenset of integer bit widths")
        if bits:
            from ._projection_op import COMPILED_PROJECTIONS

            if not bits.issubset(COMPILED_PROJECTIONS):
                raise ValueError("No compiled projection registered for the requested bit width")
            if self.packed_axis != 0 or name is None or self.zero_name is None or self.pack_dtype != torch.int32:
                raise ValueError("Compiled projections require input-axis INT32 packing, zeros and a shared input index")

    @property
    def private_mappings(self) -> tuple[str, ...]:
        """Names of private mappings present in this layout; not a fixed record."""
        mappings = []
        if self.layout == "exllamav2":
            mappings.append("q_tensors")
        return tuple(mappings)

    @property
    def cpu(self):
        return self.layout in ("cpu_aten", "cpu_avx512", "cpu_legacy")

    @property
    def extra_tensors(self):
        names = ("scales_and_zeros",) if self.layout in ("cpu_aten", "cpu_legacy") else ()
        if self.layout == "marlin":
            # Guard the empty native reordering buffers, which must stay empty.
            names = ("g_idx", "g_idx_sort_indices")
        if self.layout == "exllamav2":
            names = ("_fusion_q_perm", "_fusion_q_invperm")
        if self.layout == "int8":
            # Group codes, per-group affine metadata, and the shared
            # activation-order permutation all take part in the runtime layout.
            names = (
                "int8_weight_gnk",
                "int8_group_scale",
                "int8_group_offset",
            )
        if self.shared_input_index is not None:
            names = (*names, self.shared_input_index)
        return tuple(dict.fromkeys((*names, self.weight_name, self.scale_name,
                                    *((self.zero_name,) if self.zero_name is not None else ()))))

    @property
    def axes(self) -> tuple[tuple[str, int], ...]:
        """Variable-length operand/axis collection; absent zero points stay absent."""
        if self.layout == "int8":
            # Group-preserving INT8 codes are [group, out_features, group_width]
            # and the per-group affine metadata is [group, out_features]; only
            # the output axis concatenates. The activation-order permutation is
            # input-channel metadata shared by every fused source.
            axes = [("int8_weight_gnk", 1), ("int8_group_scale", 1), ("int8_group_offset", 1)]
        elif self.layout == "allspark":
            axes = [(self.weight_name, 0), (self.scale_name, 0)]
            if self.zero_name is not None:
                axes.append((self.zero_name, 0))
        elif self.cpu:
            axes = [("qweight", 0), ("qzeros", 1), ("scales", 1)]
        elif self.layout == "gemv":
            axes = [("qweight", 0), ("qzeros", 0), ("scales", 0)]
        elif self.layout == "interleaved":
            axes = [("qweight", 0), (self.zero_name, 1), ("scales", 1)]
        else:
            axes = [(self.weight_name, 1), (self.scale_name, 1)]
            if self.zero_name is not None:
                axes.insert(1, (self.zero_name, 1))
        axes.append(("bias", 0))
        return tuple(axes)

    def runtime_ready(self, module):
        """Report whether a source currently holds its finalized runtime layout."""
        if self.layout == "cpu_legacy":
            from ...looper.linear_mode import LinearMode

            return module.linear_mode == LinearMode.INFERENCE
        return bool(getattr(module, "_cpu_transformed", False))

    def input_dtype(self, module):
        if self.layout == "cpu_avx512":
            return torch.bfloat16
        return getattr(module, "_cpu_transform_dtype", None) or getattr(module, self.scale_name).dtype

    def prepare(self, modules, dtype=None):
        if self.layout == "int8":
            for module in modules:
                module._refresh_int8_runtime()
            return
        if self.layout == "allspark":
            # The checkpoint tensors stay authoritative, so a source whose
            # derived layout was invalidated by a load or a device/dtype move
            # re-derives it here before the group concatenates the operands.
            # Only a materialized CUDA/ROCm source may repack; anything else
            # stays ineligible through ``shape_error`` instead of raising
            # inside a forward.
            for module in modules:
                weight = getattr(module, "qweight", None)
                if isinstance(weight, torch.Tensor) and weight.device.type == "cuda":
                    module._ensure_repacked()
            return
        if self.layout == "exllamav2":
            for module in modules:
                metadata = getattr(module, "q_tensors", None) or {}
                module._fusion_q_perm = metadata.get("q_perm")
                module._fusion_q_invperm = metadata.get("q_invperm")
        if not self.cpu:
            return
        from ...nn_modules.qlinear._fused_train_state import capture_fused_train_state

        for module in modules:
            if self.layout == "cpu_legacy":
                from ...looper.linear_mode import LinearMode

                if module.linear_mode is None:
                    # Fusion transforms sources outside their own ``forward``,
                    # so the checkpoint layout must be captured here as well.
                    capture_fused_train_state(module)
                    module.transform_cpu(dtype or module.scales.dtype)
                module.linear_mode = LinearMode.INFERENCE
                self.rebind(module)
                continue
            if not getattr(module, "_cpu_transformed", False):
                target = dtype or module.scales.dtype
                capture_fused_train_state(module)
                if not self.transform_accepts_dtype:
                    module.transform_cpu()
                else:
                    module.transform_cpu(dtype=target)
            module.linear_mode = "inference"

    def shape_error(self, module):
        k, n = module.in_features, module.out_features
        groups = (k + module.group_size - 1) // module.group_size
        if self.cpu:
            if module.qweight.device.type != "cpu":
                return "CPU int4pack fusion requires operands materialized on CPU"
            prepared = (getattr(module.linear_mode, "value", None) == "inference"
                        if self.layout == "cpu_legacy" else getattr(module, "_cpu_transformed", False))
            if self.layout == "cpu_legacy" and not module.sym:
                return "legacy CPU int4pack fusion requires symmetric weights"
            if not prepared:
                return ""  # prepare() finalizes this source before binding its native views.
            if n % 32 or k % module.group_size or tuple(module.qweight.shape) != (n, k // 2):
                return "CPU fusion requires complete N=32 tiles in finalized int4pack storage"
            if tuple(module.scales.shape) != (groups, n) or tuple(module.qzeros.shape) != (groups, n):
                return "CPU fusion scale/zero shapes do not match finalized int4pack storage"
            if self.layout in ("cpu_aten", "cpu_legacy") and tuple(module.scales_and_zeros.shape) != (groups, n, 2):
                return "CPU fusion affine metadata shape differs from the native int4pack ABI"
        elif self.layout == "gemv":
            if tuple(module.qweight.shape) != (n, k // 8) or module.scales.shape[0] != n or module.qzeros.shape[0] != n:
                return "AWQ GEMV fusion requires output rows in its native packed layout"
        elif self.layout == "interleaved":
            if k % 64 or n % 4 or tuple(module.qweight.shape) != (n // 4, k):
                return "AWQ fast fusion requires complete interleaved N=4, K=64 tiles"
            if module.scales.shape[-1] != n or getattr(module, self.zero_name).shape != module.scales.shape:
                return "AWQ fast scale/zero metadata does not match the declared output width"
        elif self.layout == "exllamav2":
            if not module.q_handle or k % 32 or n % 32 or tuple(module.qweight.shape) != (k // 8, n):
                return "ExLlamaV2 fusion requires finalized native matrix descriptors and complete tiles"
            if module.desc_act:
                return "ExLlamaV2 fusion currently requires canonical input order"
            if tuple(module.qzeros.shape) != (groups, n // 8) or tuple(module.scales.shape) != (groups, n):
                return "ExLlamaV2 native group metadata shape differs"
        elif self.layout == "allspark":
            if n % 32:
                return "AllSpark fusion requires complete N=32 tiles"
            source_names = ("qweight", "scales") if self.zero_name is None else ("qweight", "qzeros", "scales")
            sources = [getattr(module, name, None) for name in source_names]
            weight = sources[0]
            if (not isinstance(weight, torch.Tensor) or weight.device.type != "cuda"
                    or any(not isinstance(source, torch.Tensor) or source.device != weight.device
                           for source in sources[1:])):
                return "AllSpark fusion requires materialized CUDA/ROCm checkpoint operands on one device"
            if not module.packed_ready():
                # ``prepare()`` rebuilds the derived layout from the checkpoint
                # tensors; a source that cannot be repacked stays ineligible.
                return ""
            if (tuple(module.qweight_packed.shape) != (n, k)
                    or module.scales_packed.numel() != n):
                return "AllSpark fusion requires finalized unpadded native N32 tiles"
            if self.zero_name is not None and module.zeros_packed.numel() != n:
                return "AllSpark native zero-point layout differs"
        elif self.layout == "int8":
            weight = getattr(module, "int8_weight_gnk", None)
            scale = getattr(module, "int8_group_scale", None)
            if not isinstance(weight, torch.Tensor) or weight.dim() != 3:
                return (
                    "CPU INT8 fusion requires the dense group-by-output-by-width layout; "
                    "a source with per-group widths stays unfused"
                )
            if (int(weight.shape[1]) != n
                    or not isinstance(scale, torch.Tensor)
                    or tuple(scale.shape) != (int(weight.shape[0]), n)):
                return "CPU INT8 fusion requires native group-by-output-by-width codes and per-group scales"
            zero = getattr(module, "int8_group_offset", None)
            if zero is not None and tuple(zero.shape) != tuple(scale.shape):
                return "CPU INT8 group offset metadata does not match the per-group scale layout"
        return ""

    def operand_error(self, module, first):
        """Validate packed shapes and shared input ordering against the first source."""
        if self.shared_input_index is not None:
            index = getattr(module, self.shared_input_index, None)
            reference = getattr(first, self.shared_input_index, None)
            if (not isinstance(index, torch.Tensor) or not isinstance(reference, torch.Tensor)
                    or index.is_meta or index.device != reference.device or index.dtype != reference.dtype
                    or (self.packed_axis is not None and index.numel() != module.in_features)
                    or not torch.equal(index, reference)):
                return "shared input indices differ"
        columns = module.out_features * module.bits // module.pack_dtype_bits
        rows = math.ceil(module.in_features / module.group_size)
        if self.packed_axis is None and self.layout != "marlin":
            reason = self.shape_error(module)
            if reason:
                return reason
            if self.layout == "int8":
                # Hybrid symmetric/asymmetric checkpoints cannot share one
                # concatenated offset operand.
                if (module.int8_group_offset is None) != (first.int8_group_offset is None):
                    return "CPU INT8 group offset presence differs"
            return ""
        if self.layout == "marlin":
            from ...models._const import DEVICE, normalize_device

            if getattr(module, "_marlin_scale_fallback", False):
                return "Marlin checkpoint scales require wide reconstruction"
            if (normalize_device(module.qweight.device) != DEVICE.CUDA
                    or getattr(module, "_marlin_tile_padding", True) is not None or module.out_features % 64
                    or module.g_idx.numel() or module.g_idx_sort_indices.numel()
                    or module.workspace.dtype != torch.int32 or module.workspace.device != module.qweight.device
                    or not module.workspace.is_contiguous()
                    or module.workspace.numel() < max(128, torch.cuda.get_device_properties(module.qweight.device).multi_processor_count)):
                return "Marlin fusion requires finalized aligned operands without activation reordering"
            if (tuple(module.qweight.shape) != (module.in_features // 16, module.out_features * 2)
                    or tuple(module.scales.shape) != (rows, module.out_features)
                    or (self.zero_name is not None and tuple(module.qzeros.shape) != (rows, columns))):
                return "Marlin packed operand shapes differ from the validated layout"
            if self.zero_name is None and module.qzeros.numel():
                return "symmetric GPTQ Marlin requires implicit zero points"
            return ""
        weight_shape = ((math.ceil(module.in_features * module.bits / module.pack_dtype_bits), module.out_features)
                        if self.packed_axis == 0 else (module.in_features, columns))
        if (tuple(module.qweight.shape) != weight_shape or tuple(module.qzeros.shape) != (rows, columns)
                or tuple(module.scales.shape) != (rows, module.out_features)):
            return "packed operand shapes require padding or a different layout"
        return ""

    def combined_shape_error(self, modules, dtype=None):
        first = modules[0]
        ok, error = type(first).validate(
            bits=first.bits, group_size=first.requested_group_size, sym=first.sym,
            desc_act=first.desc_act, pack_dtype=first.pack_dtype, dtype=dtype,
            device=getattr(first, self.weight_name).device, in_features=first.in_features,
            out_features=sum(module.out_features for module in modules),
        )
        return "" if ok else str(error)

    def combine(self, modules):
        first = modules[0]
        fused = copy.copy(first)
        fused._parameters = first._parameters.copy()
        fused._buffers = first._buffers.copy()
        fused._modules = first._modules.copy()
        fused._forward_hooks = first._forward_hooks.copy()
        fused._forward_pre_hooks = first._forward_pre_hooks.copy()
        fused.__dict__.pop("forward", None)
        fused.__dict__.pop("clear_weight_cache", None)
        # A compiled bound method copied from a source would decode that
        # source's width and operands rather than the combined native matrix.
        fused.__dict__.pop("dequantize_weight", None)
        if hasattr(first, "_weight_metadata"):
            fused._weight_metadata = type(first._weight_metadata)(fused)
        fused.out_features = sum(module.out_features for module in modules)
        if self.layout == "int8":
            # The fused executor owns concatenated runtime codes. Its copied
            # checkpoint buffers still describe only the first source leaf.
            fused._int8_fusion_view = True
        for name, axis in self.axes:
            tensor = getattr(first, name, None)
            if tensor is None:
                continue
            combined = torch.cat([getattr(module, name) for module in modules], dim=axis)
            if name in fused._parameters:
                combined = torch.nn.Parameter(combined, requires_grad=False)
            setattr(fused, name, combined)
        if self.layout == "exllamav2":
            fused.q_tensors = dict(getattr(first, "q_tensors", None) or {})
            fused.q_tensors.update({name: getattr(fused, name) for name in ("qweight", "qzeros", "scales")})
            fused.q_handle = fused._clone_fusion_handle()
            fused._fusion_native_view = False
            fused._q_handle_key = fused._native_handle_key()
        if self.layout in ("cpu_aten", "cpu_legacy", "cpu_avx512"):
            if self.layout != "cpu_avx512":
                fused.scales_and_zeros = torch.cat([module.scales_and_zeros for module in modules], dim=1)
            fused._fused_state_key = None
            # The fused layer owns concatenated tensors. Do not inherit the
            # first source's checkpoint snapshot and restore it during the
            # cache rebuild below.
            from ...nn_modules.qlinear._fused_train_state import discard_fused_train_state

            discard_fused_train_state(fused)
        if self.cpu:
            # g_idx/ret_idx are input-channel metadata and remain shared.
            fused.linear_mode = first.linear_mode
        if self.layout != "exllamav2":
            clear = getattr(fused, "clear_weight_cache", None)
            if clear is not None:
                clear()
            self.rebind(fused)
        return fused

    def release_operand_snapshots(self, modules):
        """Drop pre-fusion operand snapshots that alias the replaced storage.

        ``ExllamaV2Linear`` keeps ``_q_fast`` as the per-call change detector for
        the tensors it bound into its native descriptor. Rebinding a source to
        fused views and copying the first source into the fused executor leave
        those snapshots pointing at the standalone allocations, which would
        otherwise survive every fused inference step. Sources keep their
        descriptors and ``q_perm``/``q_invperm`` metadata for direct calls; only
        the operand snapshot is released, and the cold path rebuilds it.
        """
        if self.layout != "exllamav2":
            return
        for module in modules:
            if "_q_fast" in vars(module):
                module._q_fast = None

    def rebind(self, module):
        if self.layout == "packed_fp8":
            module.post_init()
            return
        if self.layout == "int8":
            module._bind_int8_runtime()
            return
        if self.layout == "allspark":
            # ``_share_operands``/``combine`` just installed the finalized
            # packed operands; declare the derived cache consistent with them so
            # the next forward does not repack from the checkpoint tensors.
            module._packed_key = module._source_key()
            module._repacked = True
            return
        if self.layout == "exllamav2":
            metadata = getattr(module, "q_tensors", None)
            if metadata is not None:
                module.q_tensors = {**metadata, **{name: getattr(module, name) for name in ("qweight", "qzeros", "scales")}}
            if module.q_handle is None:
                module._fusion_native_view = False
                module._ensure_q_handle()
            if module.qweight.is_contiguous():
                handle = module._clone_fusion_handle()
                module._release_q_handle()
                module.q_handle = handle
                module._fusion_native_view = False
            else:
                module._fusion_native_view = True
            module._q_handle_key = module._native_handle_key()
            return
        if self.layout != "cpu_legacy":
            return
        from ...nn_modules.qlinear.torch_fused import Int4PackedOp, pack_scales_and_zeros

        current = getattr(module, "scales_and_zeros", None)
        dtype = torch.promote_types(module.scales.dtype, module.qzeros.dtype)
        if current is not None:
            dtype = torch.promote_types(dtype, current.dtype)
        module.scales_and_zeros = pack_scales_and_zeros(module.scales.to(dtype), module.qzeros.to(dtype))
        module.torch_fused_op = Int4PackedOp(module.qweight, module.scales_and_zeros, module.group_size).eval()

    def release(self, module):
        if self.layout == "exllamav2":
            module._release_q_handle()
            module.q_tensors = None
        for name in self.extra_tensors:
            module.__dict__.pop(name, None)
