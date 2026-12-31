# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, Union

import torch
from torch import nn

from gptqmodel_torch.conv1d import Conv1D, is_conv1d
from gptqmodel_torch.model_nodes import inherit_module_node

from ..quantization.rotation.hadamard_utils import apply_online_hadamard
from ..utils.device_telemetry import emit_device_telemetry
from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from ..weight_loader import has_offloaded_params


log = setup_logger()


class StopForward(Exception):
    """Signal an intentional early stop of the forward pass."""
    pass

# Retained for import compatibility only. Call sites must raise a fresh
# `StopForward()`: a shared instance keeps the last raise's `__traceback__`,
# which pins every frame (and its tensors) from the worker down to the MoE
# block that raised it. See issue #4078.
STOP_FORWARD_EXCEPTION = StopForward("Forwarding stopped")

_HOOKED_LINEAR_RUNTIME_ATTRIBUTES = (
    "online_full_had",
    "online_partial_had",
    "had_dim",
    "K",
    "groups",
    "module_name",
    "forward_hook",
    "forward_hook_last",
    "full_name",
    "name",
    "_w4a_replay_disabled",
    "_w4a_norm_preapplied",
    "_w4a_stream_replay_mode",
    "_w4a_stream_replay_recipe",
    "_w4a_replay_model_dtype",
    "_w4a_stream_replay_pre_hook",
    "_w4a_rotation_preapplied",
    "_w4a_activation_global_scale",
    "_w4a_headroom_probe",
)

_REGISTERED_HOOK_ATTRIBUTES = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_pre_hooks_with_kwargs",
    "_forward_hooks_always_called",
)


@dataclass(frozen=True)
class PreparedHookedLinearInput:
    """The operand and output contract shared by dense and packed linears."""

    value: torch.Tensor
    replay_mode: str | None
    replay_output_dtype: torch.dtype | None


def copy_hooked_linear_runtime(
    source: nn.Module,
    target: nn.Module,
    *,
    copy_registered_hooks: bool,
) -> nn.Module:
    """Transfer the behavior-bearing state that ``nn.Linear`` does not own."""

    for name in _HOOKED_LINEAR_RUNTIME_ATTRIBUTES:
        if hasattr(source, name):
            setattr(target, name, getattr(source, name))
    factor = getattr(source, "had_K", None)
    if factor is not None:
        if "had_K" not in target._buffers and hasattr(target, "had_K"):
            del target.had_K
        target.register_buffer("had_K", factor, persistent=False)
    if copy_registered_hooks:
        for name in _REGISTERED_HOOK_ATTRIBUTES:
            value = getattr(source, name, None)
            if value is not None:
                # Keep the registry shared with the source module. PyTorch's
                # RemovableHandle retains a weak reference to this exact dict,
                # so copying it would let handles remove the source hook while
                # leaving replacement hooks active.
                setattr(target, name, value)
        target._w4a_replay_input_hook_active = getattr(
            source, "_w4a_replay_input_hook_active", False
        )
    else:
        # The caller replaces a dense module whose registered PyTorch hooks are
        # not being transferred, so an active hook-derived replay operand is no
        # longer valid on the replacement.
        target._w4a_replay_input_hook_active = False
    if not hasattr(target, "groups"):
        target.groups = 1
    return target


def prepare_hooked_linear_input(
    module: nn.Module,
    input: torch.Tensor,
) -> PreparedHookedLinearInput:
    """Apply the exact dense replay and rotation transforms used before GEMM."""

    replay_mode = (
        None
        if getattr(module, "_w4a_replay_disabled", False)
        else getattr(module, "_w4a_stream_replay_mode", None)
    )
    replay_recipe = getattr(module, "_w4a_stream_replay_recipe", None)
    replay_scale = getattr(module, "_w4a_activation_global_scale", None)
    headroom_probe = bool(getattr(module, "_w4a_headroom_probe", False))
    rotation_preapplied = bool(getattr(module, "_w4a_rotation_preapplied", False))
    if replay_mode is not None:
        from .qlinear.w4a_llama_replay import round_w4a_activation, round_w4a_replay_operand

    if (
        replay_mode is not None
        and not rotation_preapplied
        and not headroom_probe
        and not getattr(module, "_w4a_norm_preapplied", False)
        and not getattr(module, "_w4a_replay_input_hook_active", False)
    ):
        input = round_w4a_replay_operand(
            input,
            replay_mode,
            replay_recipe,
            replay_scale,
            rounder=round_w4a_activation,
        )
    if not rotation_preapplied:
        input = apply_online_hadamard(
            input,
            online_full_had=getattr(module, "online_full_had", False),
            online_partial_had=getattr(module, "online_partial_had", False),
            had_K=getattr(module, "had_K", None),
            K=getattr(module, "K", 1),
            had_dim=getattr(module, "had_dim", -1),
        )
    # A rotated down projection consumes a newly encoded hardware operand.
    # The incoming W4A carrier has already been rounded at the nonlinear
    # boundary, so replay the decode -> Hadamard -> encode sequence exactly.
    if (
        replay_mode is not None
        and not headroom_probe
        and not rotation_preapplied
        and (
            getattr(module, "online_full_had", False)
            or getattr(module, "online_partial_had", False)
        )
    ):
        input = round_w4a_replay_operand(
            input,
            replay_mode,
            replay_recipe,
            rounder=round_w4a_activation,
        )
    output_dtype = (
        getattr(module, "_w4a_replay_model_dtype", None)
        if replay_mode is not None
        else None
    )
    return PreparedHookedLinearInput(input, replay_mode, output_dtype)


def _restore_output_device(output: torch.Tensor, original_device: torch.device) -> torch.Tensor:
    if output.device == original_device:
        return output
    if original_device.type == "meta":
        # Meta tensors are placeholders with no backing storage; never move real
        # outputs back to meta during hook replay.
        return output
    # On an asymmetric ROCm peer topology a direct cross-device copy can
    # segfault inside hipMemcpyPeerAsync, so route it through the direction-aware
    # helper.
    return safe_move_to(output, original_device)


def _materialize_if_meta_weight(module: nn.Module, *, input_device: torch.device) -> None:
    weight = getattr(module, "weight", None)
    if weight is None:
        return
    if getattr(weight, "is_meta", False) or weight.device.type == "meta":
        if has_offloaded_params(module):
            from ..utils.offload import undo_offload_to_disk

            restore_device = input_device if input_device.type != "meta" else torch.device("cpu")
            undo_offload_to_disk(module, device=restore_device, include_buffers=False)


# Models using conv1d: gpt2
class HookedConv1D(Conv1D):
    def __init__(self, nf: int, nx: int) -> None:
        torch.nn.Module.__init__(self)
        self.nf = nf
        self.nx = nx
        self.forward_hook = None
        self.forward_hook_last = False

    @staticmethod
    def from_conv1d(m: Conv1D):
        assert is_conv1d(m)
        custom = HookedConv1D(m.nf, m.nx)
        custom.weight = m.weight
        custom.bias = m.bias
        return custom

    @torch.inference_mode()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        original_device = input.device
        _materialize_if_meta_weight(self, input_device=original_device)
        target_device = self.weight.data.device
        if original_device != target_device:
            input = safe_move_to(input, target_device)
        output = super().forward(input)

        if self.forward_hook:
            self.forward_hook(self, (input,), output)
            if self.forward_hook_last:
                raise StopForward("Forwarding stopped")

        return _restore_output_device(output, original_device)

class HookedConv1d(torch.nn.Conv1d):
    def __init__(
        self,
    ) -> None:
        # in_channels,
        # out_channels,
        # kernel_size,
        # stride,
        # padding,
        # dilation,
        # groups,
        # padding_mode,
        torch.nn.Module.__init__(self)
        # TODO: call super().__init__() is too slow, need to find a better way
        # super().__init__(
        #     in_channels,
        #     out_channels,
        #     kernel_size,
        #     stride,
        #     padding,
        #     dilation,
        #     groups,
        #     padding_mode,
        # )
        self.forward_hook = None
        self.forward_hook_last = False

    @staticmethod
    def from_conv1d(m: torch.nn.Conv1d):
        assert isinstance(m, torch.nn.Conv1d)

        custom = HookedConv1d()
        custom.in_channels = m.in_channels
        custom.out_channels = m.out_channels
        custom.kernel_size = m.kernel_size
        custom.stride = m.stride
        custom.padding = m.padding
        custom.dilation = m.dilation
        custom.transposed = m.transposed
        custom.output_padding = m.output_padding
        custom.groups = m.groups
        custom.padding_mode = m.padding_mode

        custom.weight = m.weight
        custom.bias = m.bias
        return custom

    @torch.inference_mode()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        original_device = input.device
        _materialize_if_meta_weight(self, input_device=original_device)
        target_device = self.weight.data.device
        if original_device != target_device:
            input = safe_move_to(input, target_device)
        output = super().forward(input)
        if self.forward_hook:
            self.forward_hook(self, (input,), output)
            if self.forward_hook_last:
                raise StopForward("Forwarding stopped")
        return _restore_output_device(output, original_device)

# Models using conv2d: ovis
class HookedConv2d(torch.nn.Conv2d):
    def __init__(
        self,
    ) -> None:
        # in_channels,
        # out_channels,
        # kernel_size,
        # stride,
        # padding,
        # dilation,
        # groups,
        # padding_mode,
        torch.nn.Module.__init__(self)
        # TODO: call super().__init__() is too slow, need to find a better way
        # super().__init__(
        #     in_channels,
        #     out_channels,
        #     kernel_size,
        #     stride,
        #     padding,
        #     dilation,
        #     groups,
        #     padding_mode,
        # )
        self.forward_hook = None
        self.forward_hook_last = False

    @staticmethod
    def from_conv2d(m: torch.nn.Conv2d):
        assert isinstance(m, torch.nn.Conv2d)

        custom = HookedConv2d()
        custom.in_channels = m.in_channels
        custom.out_channels = m.out_channels
        custom.kernel_size = m.kernel_size
        custom.stride = m.stride
        custom.padding = m.padding
        custom.dilation = m.dilation
        custom.transposed = m.transposed
        custom.output_padding = m.output_padding
        custom.groups = m.groups
        custom.padding_mode = m.padding_mode

        custom.weight = m.weight
        custom.bias = m.bias
        return custom

    @torch.inference_mode()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        original_device = input.device
        _materialize_if_meta_weight(self, input_device=original_device)
        target_device = self.weight.data.device
        if original_device != target_device:
            input = safe_move_to(input, target_device)
        output = super().forward(input)
        if self.forward_hook:
            self.forward_hook(self, (input,), output)
            if self.forward_hook_last:
                raise StopForward("Forwarding stopped")
        return _restore_output_device(output, original_device)

# Models using transformers.conv1d: gpt2
class HookedTransformerConv1D(Conv1D):
    def __init__(self, nf: int, nx: int) -> None:
        torch.nn.Module.__init__(self)
        self.nf = nf
        self.nx = nx
        self.forward_hook = None
        self.forward_hook_last = False

    @staticmethod
    def from_conv1d(conv1d: Conv1D):
        custom = HookedConv1D(conv1d.nf, conv1d.nx)
        custom.weight = conv1d.weight
        custom.bias = conv1d.bias
        return custom

    @torch.inference_mode()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        original_device = input.device
        _materialize_if_meta_weight(self, input_device=original_device)
        target_device = self.weight.data.device
        if original_device != target_device:
            input = safe_move_to(input, target_device)
        output = super().forward(input)
        if self.forward_hook:
            self.forward_hook(self, (input,), output)
            if self.forward_hook_last:
                raise StopForward("Forwarding stopped")
        return _restore_output_device(output, original_device)

class HookedLinear(torch.nn.Linear):
    def __init__(self, in_features: int, out_features: int) -> None:
        # avoid calling super().__init__() as it would allocate memory based on in/out features
        torch.nn.Module.__init__(self)
        self.in_features = in_features
        self.out_features = out_features

        self.online_full_had = False
        self.online_partial_had = False
        self.had_dim = -1
        self.had_K = None
        self.K = 1
        self.groups = 1
        self.forward_hook = None
        self.forward_hook_last = False
        self.module_name = None
        self._w4a_replay_disabled = False
        self._w4a_norm_preapplied = False
        self._w4a_stream_replay_mode = None
        self._w4a_stream_replay_recipe = None
        self._w4a_replay_model_dtype = torch.bfloat16
        self._w4a_stream_replay_pre_hook = False
        self._w4a_replay_input_hook_active = False
        self._w4a_rotation_preapplied = False
        self._w4a_activation_global_scale = None
        self._w4a_headroom_probe = False

    @staticmethod
    def from_linear(linear: torch.nn.Linear):
        custom_linear = HookedLinear(linear.in_features, linear.out_features)
        custom_linear.weight = linear.weight
        custom_linear.bias = linear.bias
        custom_linear._w4a_replay_model_dtype = getattr(
            linear, "_w4a_replay_model_dtype", linear.weight.dtype
        )
        return copy_hooked_linear_runtime(
            linear,
            inherit_module_node(linear, custom_linear),
            copy_registered_hooks=False,
        )

    @torch.inference_mode()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        original_device = input.device
        _materialize_if_meta_weight(self, input_device=original_device)
        target_device = self.weight.data.device
        module_name = getattr(self, "module_name", None) or getattr(self, "full_name", None) or getattr(self, "name", None) or "unknown"
        emit_device_telemetry(
            "hooked_linear_forward",
            module=module_name,
            weight_device=target_device,
            input_device=original_device,
        )
        if original_device != target_device:
            input = safe_move_to(input, target_device)
        prepared = prepare_hooked_linear_input(self, input)
        input = prepared.value
        if prepared.replay_mode is not None:
            # Replay carries a compute-precision operand, so the GEMM runs in
            # FP32 and returns the model dtype instead of relying on a
            # matching-dtype `super().forward`.  The projection stages bounded
            # FP32 weight tiles rather than casting the whole weight at once.
            from .qlinear.w4a_llama_replay import replay_dense_linear

            output = replay_dense_linear(
                input, self.weight, self.bias, prepared.replay_output_dtype
            )
        else:
            output = super().forward(input)
        if self.forward_hook:
            self.forward_hook(self, (input,), output)
            if self.forward_hook_last:
                raise StopForward("Forwarding stopped")
        return _restore_output_device(output, original_device)


def restore_linear_from_hooked(module: "HookedLinear") -> torch.nn.Linear:
    """Rebuild the plain float projection a cancelled run left wrapped.

    ``HookedLinear.forward`` always runs in inference mode, so a layer caught
    mid-finalization mixes inference-mode outputs with ordinary packed modules
    and a default grad-mode forward raises "Inference tensors cannot be saved
    for backward". Run-exit recovery returns such a layer to its original
    float modules, sharing the same parameter storage (issue #5089).
    """

    restored = torch.nn.Linear.__new__(torch.nn.Linear)
    torch.nn.Module.__init__(restored)
    restored.in_features = module.in_features
    restored.out_features = module.out_features
    restored.weight = module.weight
    restored.bias = module.bias
    return inherit_module_node(module, restored)


def unwrap_hooked_linears(module: torch.nn.Module) -> int:
    """Replace every plain ``HookedLinear`` under ``module`` with a linear.

    A hook-owning wrapper is skipped: packing-time kernels are never
    ``HookedLinear``, so a wrapper that still holds a capture closure or a
    registered PyTorch hook is left to its owner. Quantized kernels and
    offloaded shells are not ``HookedLinear`` and are untouched. Run-exit
    recovery uses this to return a cancelled run's float projections to
    ordinary modules (issue #5089).
    """

    replaced = 0
    for child_name, child in list(module.named_children()):
        if isinstance(child, HookedLinear):
            if getattr(child, "forward_hook", None) is not None:
                continue
            if getattr(child, "_w4a_replay_input_hook_active", False):
                continue
            weight = getattr(child, "weight", None)
            if weight is not None and weight.device.type == "meta":
                continue
            setattr(module, child_name, restore_linear_from_hooked(child))
            replaced += 1
            continue
        replaced += unwrap_hooked_linears(child)
    return replaced


def _replace_module(module, child, name, level: int = 0, debug: bool = False) -> bool:
    level_indent = "---" * level
    instance_type = type(child)
    if debug:
        log.info(f"{level_indent} Hook: {instance_type.__name__}: {name}")

    # Replace nn.Linear with HookedLinear, except PhimoeTopKRouter which returns a tuple in forward()
    # and packed-source linears. Those keep a kernel forward (JIT decode) for
    # calibration/Hessian collection and only materialize a dense bf16 weight
    # when a quantization processor asks for it; wrapping them in HookedLinear
    # would decode the checkpoint up front.
    if (
        isinstance(child, torch.nn.Linear)
        and child.__class__.__name__ != "PhimoeTopKRouter"
        and not getattr(child, "_packed_source_linear", False)
    ):
        setattr(module, name, HookedLinear.from_linear(child))
    elif isinstance(child, Conv1D):
        setattr(module, name, HookedTransformerConv1D.from_conv1d(child))
    elif isinstance(child, nn.Conv1d):
        setattr(module, name, HookedConv1d.from_conv1d(child))
    elif isinstance(child, nn.Conv2d):
        setattr(module, name, HookedConv2d.from_conv2d(child))
    else:
        if debug:
            log.error(f"{level_indent} Hook: execute_replace but layer skipped due to type not supported: {name}")
        return False

    return True


def replace_module_with_hooked_legacy(
    module,
    level: int = 0,
    quant_lm_head: bool = False,
    skip_module_paths: Optional[Set[str]] = None,
    _prefix: str = "",
):
    # if level == 0:
    #     log.info("Hooked Modules: Using legacy based config for targeting of modules")

    for name, child in module.named_children():
        if not quant_lm_head and hasattr(module, "get_output_embeddings") and child == module.get_output_embeddings():
            continue

        child_path = f"{_prefix}.{name}" if _prefix else name
        if skip_module_paths and child_path in skip_module_paths:
            continue

        if not _replace_module(module, child, name, level, quant_lm_head):
            replace_module_with_hooked_legacy(
                child,
                level=level + 1,
                quant_lm_head=quant_lm_head,
                skip_module_paths=skip_module_paths,
                _prefix=child_path,
            )

# deprecated features
def replace_module_with_hooked_tree(module, tree: Union[List,Dict] = [], level: int = 0, debug: bool = False):
    if level == 0:
        log.info("Hooked Modules: Using tree based config for accurate targeting of modules")

    tree = copy.copy(tree) # defensive copy

    # tuple represents targeted modules
    execute_replace = isinstance(tree, Tuple)
    # level indent
    level_indent = "---" * level

    for name, child in module.named_children():
        if debug:
            log.info(f"{level_indent} child name: {name}")
        if execute_replace:
            if name in tree:
                # do replace if name in tree and tree is a tuple
                _replace_module(module, child, name, level, debug)
            else:
                if debug:
                    log.warn(f"{level_indent} Hook: execute_replace but layer skipped due to not targeted: {name}")
        else:
            if isinstance(tree, Dict):
                if name in tree:
                    if isinstance(tree[name], Tuple) and name in tree[name]:
                        # do replace if name in tree and tree is a tuple
                        _replace_module(module, child, name, level, debug)
                    elif isinstance(tree[name], (Dict, Tuple, List)):
                        # follow tree node if name in tree and tree is a dict
                        if debug:
                            log.info(f"{level_indent} Hook: follow tree node: {name} -> nest into {name}")

                        replace_module_with_hooked_tree(child, tree=tree[name],
                                                        level=level+1, debug=debug)
                    else:
                        if debug:
                            log.warn(f"{level_indent} Hook: skipped unknown tree node dict: {name} vs tree: {tree}")

                elif "#" in tree and name.isdigit():
                    if debug:
                        log.info(f"{level_indent} Hook: follow tree node: {name} -> nest into {name}")
                    replace_module_with_hooked_tree(child, tree=tree["#"],
                                                    level=level+1, debug=debug)
                else:
                    if debug:
                        log.warn(f"{level_indent} Hook: skipped unknown tree node dict: {name} vs tree: {tree}")
            elif isinstance(tree, List):
                next_node = tree[0]
                if isinstance(next_node, Dict):
                    if name in next_node:
                        if debug:
                            log.info(f"{level_indent} Hook: follow tree node: {name} -> nest into {name}")
                        replace_module_with_hooked_tree(child, tree=next_node[name],
                                                        level=level + 1, debug=debug)
                    elif name.isdigit() and "#" in next_node:
                        if debug:
                            log.info(f"{level_indent} Hook: follow tree node: {name} -> nest into {name}")
                        replace_module_with_hooked_tree(child, tree=next_node["#"],
                                                        level=level + 1, debug=debug)
                    else:
                        if debug:
                            log.warn(
                            f"{level_indent} Hook: skipped unknown tree node dict: {name} vs next_node: {next_node}")
                elif name == next_node or (next_node == "#" and name.isdigit()):
                    if debug:
                        log.info(f"{level_indent} Hook: follow tree node: {name} -> nest into {name}")
                    replace_module_with_hooked_tree(child, tree=tree[1:],
                                                    level=level + 1, debug=debug)
                else:
                    if debug:
                        log.warn(f"{level_indent} Hook: skipped unknown tree node list: {name} vs next_node: {next_node}")

            # if len(tree) > 0:
            #     # list or dict
            #     node = next(tree_iter)
            #     log.info(f"{level_indent} next node: {node}")
            #
            #     # matched user designed tree node/path
            #     if name == node or (node == "#" and name.isdigit()):
            #         log.info(f"{level_indent} Hook: follow tree node: {node} -> nest into {name}")
            #         replace_module_with_hooked(child, tree=tree[1:] if isinstance(tree, List) else tree[name], level=level + 1, debug=debug)
            #     # # list: simple node
            #     # elif isinstance(node, List):
            #     #     if name in node:
            #     #         log.info(f"{level_indent} Hook: follow tree node list: {node} -> {name} -> nest into {name}")
            #     #         replace_module_with_hooked(child, tree=tree[1:], level=level + 1, debug=debug)
            #     #     elif name.isdigit() and "#" in node:
            #     #         log.info(f"{level_indent} Hook: follow tree node list: {node} -> # -> nest into {name}")
            #     #         replace_module_with_hooked(child, tree=tree[1:], level=level + 1, debug=debug)
            #     #     else:
            #     #         log.warn(f"{level_indent} Hook: stopped at unknown tree node list: {node} -> {name}")
            #     # # dict: nested node with final modules larget as value [list]
            #     # elif isinstance(node, Dict):
            #     #     if name in node:
            #     #         log.info(f"{level_indent} Hook: follow tree node dict: {node} -> {name} -> nest into {name}")
            #     #         replace_module_with_hooked(child, tree=node[name], level=level + 1, debug=debug)
            #     #     elif name.isdigit() and "#" in node:
            #     #         log.info(f"{level_indent} Hook: follow tree node dict: {node} -> # -> nest into {name}")
            #     #         replace_module_with_hooked(child, tree=node["#"], level=level + 1, debug=debug)
            #     #     else:
            #     #         log.warn(f"{level_indent} Hook: stopped at unknown tree node dict: {node} -> {name}")
            #     else:
            #         log.warn(f"{level_indent} Hook: skipped at unknown tree node: {name}")
            # else:
            #     log.warn(f"{level_indent} Hook: follow naively -> nest into {name}")
            #     replace_module_with_hooked(child, [], level=level + 1, debug=debug)
