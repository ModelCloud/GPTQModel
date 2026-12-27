# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.

from __future__ import annotations

from types import MethodType

import torch
from torch import nn


class _ExpertContainer(nn.Module):
    """Lightweight container for a single expert's projection layers.

    Each expert has its projections (e.g., gate, up, down)
    as direct attributes. When attached as numbered children of the experts
    module (e.g., module.add_module("0", container)), PyTorch naturally
    produces state_dict keys like: {prefix}0.gate.weight
    which matches the standard checkpoint format without any hooks.
    """

    pass


def _private_defusing_type(module: nn.Module) -> type:
    """Give direct callers the same class isolation as the integrated loader."""
    cls = type(module)
    if vars(cls).get("_gptqmodel_defusing_alias"):
        return cls

    private = type(cls.__name__, (cls,), {
        "__module__": cls.__module__,
        "__qualname__": cls.__qualname__,
        "_gptqmodel_defusing_alias": True,
        "__reduce_ex__": _reduce_isolated_module,
        "__setstate__": _set_isolated_state,
    })
    # The framework can install a new checkpointing wrapper on subclassing.
    # The original class already supplies the wrapper for this instance.
    if "forward" in vars(private):
        delattr(private, "forward")
    module.__class__ = private
    return private


def _reduce_isolated_module(module, protocol):
    cls = type(module)
    state = module.__getstate__().copy()
    forwards = {}
    for name in ("forward", "_old_forward"):
        method = state.get(name)
        if isinstance(method, MethodType) and method.__self__ is module:
            forwards[name] = state.pop(name).__func__
    compact = "_compact_expert_repr_installed" in vars(cls)
    omni = getattr(getattr(cls, "generate", None), "_defuser_qwen3_omni_text_runtime", False)
    return _new_isolated_module, (cls.__bases__[0], compact, omni), (state, forwards)


def _new_isolated_module(original, compact, omni):
    module = object.__new__(original)
    _private_defusing_type(module)
    if compact:
        _install_compact_expert_repr(module)
    if omni:
        from .model_patches import patch_qwen3_omni_text_runtime

        patch_qwen3_omni_text_runtime(module)
    return module


def _set_isolated_state(module, state_and_forwards):
    state, forwards = state_and_forwards
    type(module).__bases__[0].__setstate__(module, state)
    for name, forward in forwards.items():
        setattr(module, name, MethodType(forward, module))


def _install_compact_expert_repr(module: nn.Module) -> None:
    """Install compact __repr__ on the module's class.

    Collapses identical _ExpertContainer children into a range display,
    similar to nn.ModuleList::

        GptOssExperts(
          (0-63): 64 x _ExpertContainer(
            (gate): Linear(...)
            (up): Linear(...)
            (down): Linear(...)
          )
        )
    """
    cls = _private_defusing_type(module)
    if "_compact_expert_repr_installed" in cls.__dict__:
        return

    _original_repr = cls.__repr__

    def _compact_repr(self):
        from torch.nn.modules.module import _addindent

        # Separate expert containers from other children
        expert_items = []
        other_items = []
        for key, child in self._modules.items():
            if isinstance(child, _ExpertContainer):
                expert_items.append((key, child))
            else:
                other_items.append((key, child))

        if not expert_items:
            return _original_repr(self)

        lines = []
        extra_repr = self.extra_repr()
        if extra_repr:
            lines.extend(extra_repr.split("\n"))

        # Print non-expert children normally
        for key, child in other_items:
            mod_str = repr(child)
            mod_str = _addindent(mod_str, 2)
            lines.append(f"({key}): {mod_str}")

        # Collapse expert containers into a single range line
        first_key = expert_items[0][0]
        last_key = expert_items[-1][0]
        sample_repr = repr(expert_items[0][1])
        n = len(expert_items)
        sample_repr = _addindent(sample_repr, 2)
        if n > 1:
            lines.append(f"({first_key}-{last_key}): {n} x {sample_repr}")
        else:
            lines.append(f"({first_key}): {sample_repr}")

        main_str = self._get_name() + "("
        if lines:
            main_str += "\n  " + "\n  ".join(lines) + "\n"
        main_str += ")"
        return main_str

    cls.__repr__ = _compact_repr
    cls._compact_expert_repr_installed = True

    # Make the module subscriptable and iterable: module[0], module[1], len(module), for e in module
    if not hasattr(cls, "__getitem__") or "__getitem__" not in cls.__dict__:

        def _getitem(self, idx):
            return getattr(self, str(idx))

        def _len(self):
            return self.num_experts

        def _iter(self):
            for i in range(self.num_experts):
                yield getattr(self, str(i))

        cls.__getitem__ = _getitem
        cls.__len__ = _len
        cls.__iter__ = _iter


def _activation_fn(module: nn.Module):
    act_fn = getattr(module, "activation_fn", None)
    if act_fn is None:
        act_fn = getattr(module, "act_fn", None)
    if act_fn is None:
        raise AttributeError(f"{module.__class__.__name__} is missing `activation_fn`/`act_fn`.")
    return act_fn


def _make_linear(
    *,
    in_features: int,
    out_features: int,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> nn.Linear:
    linear = nn.Linear(
        in_features,
        out_features,
        bias=bias is not None,
        device=weight.device,
        dtype=weight.dtype,
    )
    with torch.no_grad():
        linear.weight.copy_(weight)
        if bias is not None:
            linear.bias.copy_(bias)
    return linear


def _split_gate_up_linear(gate_up_proj: nn.Linear) -> tuple[nn.Linear, nn.Linear]:
    split_size = gate_up_proj.out_features // 2
    bias = gate_up_proj.bias
    gate_bias = bias[:split_size].contiguous() if bias is not None else None
    up_bias = bias[split_size:].contiguous() if bias is not None else None
    gate = _make_linear(
        in_features=gate_up_proj.in_features,
        out_features=split_size,
        weight=gate_up_proj.weight[:split_size].contiguous(),
        bias=gate_bias,
    )
    up = _make_linear(
        in_features=gate_up_proj.in_features,
        out_features=split_size,
        weight=gate_up_proj.weight[split_size:].contiguous(),
        bias=up_bias,
    )
    return gate, up


def _down_projection(module: nn.Module) -> nn.Module:
    """Resolve the down projection for both released and canonical trees.

    The canonical ports register ``down`` while the released Transformers
    classes keep ``down_proj``; Defuser's split forward runs on both.
    """
    down = getattr(module, "down", None)
    return down if down is not None else module.down_proj


def _standard_split_gate_up_forward(self: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    gate = self.gate(hidden_states)
    up = self.up(hidden_states)
    return _down_projection(self)(up * _activation_fn(self)(gate))


def _phi4_audio_split_gate_up_forward(self: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    hidden_states = self.layer_norm(hidden_states)
    gate = self.gate(hidden_states)
    up = self.up(hidden_states)
    up = up * self.act_fn(gate)
    up = self.dropout(up)
    hidden_states = _down_projection(self)(up)
    return self.dropout(hidden_states)


def _zamba2_split_gate_up_forward(
    self: nn.Module,
    hidden_state: torch.Tensor,
    layer_idx: int | None = None,
) -> torch.Tensor:
    layer_idx = self.layer_dic[layer_idx]
    adapter_out = self.gate_up_proj_adapter_list[layer_idx](hidden_state)
    gate_adapter, up_adapter = torch.chunk(adapter_out, 2, dim=-1)
    gate_state = self.gate(hidden_state) + gate_adapter
    up_state = self.up(hidden_state) + up_adapter
    return _down_projection(self)(self.act_fn(gate_state) * up_state)


def patch_split_gate_up_mlp(module: nn.Module, variant: str = "standard") -> bool:
    if getattr(module, "_defuser_split_gate_up_runtime", False):
        return False

    gate_up_proj = getattr(module, "gate_up_proj", None)
    if not isinstance(gate_up_proj, nn.Linear):
        return False

    _private_defusing_type(module)
    gate, up = _split_gate_up_linear(gate_up_proj)
    if variant == "phi4_audio":
        gate, up = up, gate
    module.add_module("gate", gate)
    module.add_module("up", up)
    delattr(module, "gate_up_proj")

    if variant == "standard":
        module.forward = MethodType(_standard_split_gate_up_forward, module)
    elif variant == "phi4_audio":
        module.forward = MethodType(_phi4_audio_split_gate_up_forward, module)
    elif variant == "zamba2":
        module.forward = MethodType(_zamba2_split_gate_up_forward, module)
    else:
        raise ValueError(f"Unsupported split gate_up MLP variant: {variant}")

    module._defuser_split_gate_up_runtime = True
    return True


def _parallel_experts_forward(self: nn.Module, inputs: torch.Tensor, expert_size) -> torch.Tensor:
    input_list = inputs.split(expert_size, dim=0)
    output_list = []
    for expert_idx in range(self.num_experts):
        output_list.append(getattr(self, str(expert_idx)).linear(input_list[expert_idx]))
    return torch.cat(output_list, dim=0)


def patch_parallel_experts(module: nn.Module) -> bool:
    if getattr(module, "_defuser_parallel_experts_runtime", False):
        return False

    weight = getattr(module, "weight", None)
    if not isinstance(weight, nn.Parameter) or weight.dim() != 3:
        return False

    for expert_idx in range(module.num_experts):
        container = _ExpertContainer()
        linear = _make_linear(
            in_features=module.input_size,
            out_features=module.output_size,
            weight=weight[expert_idx].contiguous(),
        )
        container.add_module("linear", linear)
        module.add_module(str(expert_idx), container)

    delattr(module, "weight")
    module.forward = MethodType(_parallel_experts_forward, module)
    module._unfused_experts = True
    module._defuser_parallel_experts_runtime = True
    _install_compact_expert_repr(module)
    return True


def _longcat_flash_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    final_hidden_states = torch.zeros_like(hidden_states)
    if top_k_index.numel() == 0:
        return final_hidden_states

    expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.total_experts).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero(as_tuple=False)
    for expert_idx_tensor in expert_hit:
        expert_idx = int(expert_idx_tensor.item())
        selection_idx, token_idx = torch.where(expert_mask[expert_idx].squeeze(0))
        if token_idx.numel() == 0:
            continue

        expert = getattr(self, str(expert_idx))
        current_state = hidden_states[token_idx]
        if hasattr(expert, "identity"):
            current_hidden_states = expert.identity(current_state)
        else:
            gate = expert.gate(current_state)
            up = expert.up(current_state)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = expert.down(current_hidden_states)

        current_hidden_states = current_hidden_states * top_k_weights[token_idx, selection_idx, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(hidden_states.dtype))

    return final_hidden_states


def patch_longcat_flash_experts(module: nn.Module) -> bool:
    if getattr(module, "_defuser_longcat_runtime", False):
        return False

    # Newer Transformers routes identity experts in the parent MoE. Its
    # decorated expert bank contains learned experts only and is converted
    # by the generic pass that follows runtime patching.
    if not hasattr(module, "total_experts"):
        return False

    gate_up_proj = getattr(module, "gate_up_proj", None)
    down = getattr(module, "down", None)
    if gate_up_proj is None and down is None and hasattr(module, "0"):
        return False

    for expert_idx in range(module.total_experts):
        container = _ExpertContainer()
        if expert_idx < module.num_routed_experts and gate_up_proj is not None and down is not None:
            fused_gate_up = gate_up_proj[expert_idx]
            split_size = fused_gate_up.shape[0] // 2
            gate = _make_linear(
                in_features=module.hidden_size,
                out_features=split_size,
                weight=fused_gate_up[:split_size].contiguous(),
            )
            up = _make_linear(
                in_features=module.hidden_size,
                out_features=split_size,
                weight=fused_gate_up[split_size:].contiguous(),
            )
            down_linear = _make_linear(
                in_features=module.intermediate_size,
                out_features=module.hidden_size,
                weight=down[expert_idx].contiguous(),
            )
            container.add_module("gate", gate)
            container.add_module("up", up)
            container.add_module("down", down_linear)
        else:
            container.add_module("identity", nn.Identity())
        module.add_module(str(expert_idx), container)

    if hasattr(module, "gate_up_proj"):
        delattr(module, "gate_up_proj")
    if hasattr(module, "down"):
        delattr(module, "down")

    module.num_experts = module.total_experts
    module.forward = MethodType(_longcat_flash_forward, module)
    module._unfused_experts = True
    module._defuser_longcat_runtime = True
    _install_compact_expert_repr(module)
    return True


def _dbrx_experts_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    batch_size = hidden_states.shape[0]
    hidden_states = hidden_states.reshape(-1, self.ffn_hidden_size)
    next_states = torch.zeros_like(hidden_states, dtype=hidden_states.dtype, device=hidden_states.device)

    with torch.no_grad():
        expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().flatten()

    for expert_idx in expert_hit.tolist():
        idx, token_idx = torch.where(expert_mask[expert_idx])
        expert = getattr(self, str(expert_idx))
        current_state = hidden_states[token_idx]
        current_hidden_states = self.act_fn(expert.gate(current_state)) * expert.up(current_state)
        current_hidden_states = expert.down(current_hidden_states)
        current_hidden_states = current_hidden_states.view(-1, self.ffn_hidden_size) * top_k_weights[token_idx, idx, None]
        next_states.index_add_(0, token_idx, current_hidden_states)

    return next_states.view(batch_size, -1, self.ffn_hidden_size)


def patch_dbrx_experts(module: nn.Module) -> bool:
    if getattr(module, "_defuser_dbrx_runtime", False):
        return False

    mlp = getattr(module, "mlp", None)
    if mlp is None or not hasattr(mlp, "w1") or not hasattr(mlp, "v1") or not hasattr(mlp, "w2"):
        return False

    split_shape = (module.num_experts, module.ffn_hidden_size, module.hidden_size)
    w1 = mlp.w1.view(split_shape)
    v1 = mlp.v1.view(split_shape)
    w2 = mlp.w2.view(split_shape)

    for expert_idx in range(module.num_experts):
        container = _ExpertContainer()
        container.add_module(
            "gate",
            _make_linear(
                in_features=module.ffn_hidden_size,
                out_features=module.hidden_size,
                weight=w1[expert_idx].t().contiguous(),
            ),
        )
        container.add_module(
            "up",
            _make_linear(
                in_features=module.ffn_hidden_size,
                out_features=module.hidden_size,
                weight=v1[expert_idx].t().contiguous(),
            ),
        )
        container.add_module(
            "down",
            _make_linear(
                in_features=module.hidden_size,
                out_features=module.ffn_hidden_size,
                weight=w2[expert_idx].contiguous(),
            ),
        )
        module.add_module(str(expert_idx), container)

    module.act_fn = mlp.activation_fn
    delattr(module, "mlp")
    module.forward = MethodType(_dbrx_experts_forward, module)
    module._unfused_experts = True
    module._defuser_dbrx_runtime = True
    _install_compact_expert_repr(module)
    return True
