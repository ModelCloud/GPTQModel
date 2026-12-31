# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import inspect

import torch

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class MptQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER

    lazy_checkpoint_aliases = (
        (r"\.self_attn\.fused_qkv\.", ".attn.Wqkv."),
        (r"\.self_attn\.out\.", ".attn.out_proj."),
        (r"\.mlp\.up\.", ".ffn.up_proj."),
        (r"\.mlp\.down\.", ".ffn.down_proj."),
    )

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    pre_lm_head_norm_module = "transformer.final_layernorm"

    module_tree = [
        "transformer",
        "blocks",
        "#",
        {
            # MPT normalizes before attention and before the FFN; the tree used
            # to omit both norms, so AWQ could not build a single group. The FFN
            # output projection follows the GELU.
            "norm_1": ("norm_1:!",),
            "self_attn": ("fused_qkv:0", "out:1"),
            "norm_2": ("norm_2:!",),
            "mlp": ("up:0:nosrc", "down:1"),
        }
    ]

    def awq_module_replay_inputs(self, module, x, module_kwargs):
        """Supply the residual stream ``MptMLP.forward`` requires.

        ``MptBlock`` passes the pre-norm hidden state into the MLP and adds it
        back after ``down``, so the forward signature is
        ``forward(hidden_states, residual)``. The per-linear activation capture
        never records that argument, so replaying the ``ffn`` block for the
        ``norm_2`` scaling group raised
        ``TypeError: MptMLP.forward() missing 1 required positional argument``
        and aborted the whole run (#4872).

        A zero residual is inert for the search: the term is added identically to
        the reference output and to every candidate scale's output, so it cancels
        out of the reconstruction loss the ratio grid minimizes.
        """

        x, module_kwargs = super().awq_module_replay_inputs(module, x, module_kwargs)
        try:
            parameters = inspect.signature(module.forward).parameters
        except (TypeError, ValueError):
            return x, module_kwargs
        if "residual" not in parameters:
            return x, module_kwargs
        kwargs = dict(module_kwargs)
        if not torch.is_tensor(kwargs.get("residual")):
            kwargs["residual"] = torch.zeros_like(x)
        return x, kwargs
