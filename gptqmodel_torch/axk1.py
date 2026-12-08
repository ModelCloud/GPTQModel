# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SK Telecom A.X-K1 latent attention decoder."""

from dataclasses import dataclass

import torch

from .checkpoint import CheckpointIndexView
from .deepseek import StandaloneDeepseekV3, _DeepseekLayer, _RoutedMLP
from .llama import _RMSNorm


@dataclass(frozen=True)
class _ZeroRouterOffset:
    """The published AXK1 checkpoint omits its neutral routing offset."""

    name: str
    shape: tuple
    dtype = torch.float32

    def load(self):
        return torch.zeros(self.shape, dtype=self.dtype)


class _AXK1MoE(_RoutedMLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        self.post_mlp_layernorm = _RMSNorm(config["hidden_size"], config.get("rms_norm_eps", 1e-6))

    def forward(self, hidden):
        return self.post_mlp_layernorm(super().forward(hidden))


class _AXK1Layer(_DeepseekLayer):
    routed_mlp_class = _AXK1MoE


class StandaloneAXK1(StandaloneDeepseekV3):
    family = "axk1"
    layer_class = _AXK1Layer

    def __init__(self, config):
        settings = {"n_routed_experts": 192, "first_k_dense_replace": 1, **config}
        schedule = settings.get("mlp_layer_types")
        if schedule is not None and (
            len(schedule) != settings["num_hidden_layers"] or any(kind not in ("sparse", "dense") for kind in schedule)
        ):
            raise ValueError("AXK1 mlp_layer_types must declare a dense or sparse MLP for every layer")
        super().__init__(settings)

    def normalize_checkpoint_index(self, index):
        refs = dict(index.refs)
        for i, layer in enumerate(self.model.layers):
            prefix = f"model.layers.{i}."
            released = prefix + "post_mlp_layernorm.weight"
            norm = refs.pop(released, None)
            if norm is not None and norm.shape != (self.config["hidden_size"],):
                raise ValueError(f"Invalid AXK1 checkpoint norm shape for {released}")
            # The published dense block carries an unused post-MLP norm.
            if isinstance(layer.mlp, _AXK1MoE):
                canonical = prefix + "mlp.post_mlp_layernorm.weight"
                if norm is not None:
                    if canonical in refs:
                        raise ValueError(f"Conflicting AXK1 norm aliases for {canonical}")
                    refs[canonical] = norm
                bias = prefix + "mlp.gate.e_score_correction_bias"
                refs.setdefault(bias, _ZeroRouterOffset(bias, (self.config["n_routed_experts"],)))
        return super().normalize_checkpoint_index(CheckpointIndexView(refs))
