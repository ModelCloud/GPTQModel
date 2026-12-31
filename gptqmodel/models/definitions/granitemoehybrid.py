# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from types import MethodType

from gptqmodel import capabilities as caps

from ..base import AWQFoldDeclaration, BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from .granitemoe import (
    GRANITE_MOE_CHECKPOINT_ALIASES,
    granite_moe_key_for_load,
    granite_moe_key_for_save,
)


class GraniteMoeHybridQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    published_moe_router_name = "router"

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
        checkpoint_key_for_load=granite_moe_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(granite_moe_key_for_load)
    checkpoint_key_for_save = staticmethod(granite_moe_key_for_save)
    lazy_checkpoint_aliases = GRANITE_MOE_CHECKPOINT_ALIASES

    # Quantized Granite Mamba layers must use the eager path because the fast kernels
    # expect dense projections instead of GPTQ quantized linear modules.
    fusable = FusableConfig("granitemoehybrid").merge(LlamaFusableConfig(), profiles=("qkv",))

    pre_lm_head_norm_module = "model.norm"
    require_monkeypatch = True

    layer_modules_strict = False
    dynamic_expert_index = "num_local_experts"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            # The Mamba mixer owns checkpoint state the generic Llama tree does
            # not name: `dt_bias`, `A_log` and `D` are parameters of the
            # container itself, while `conv1d` and the gated output `norm` are
            # modules. None of them is a quantized projection, so they are
            # declared dense and stay in the checkpoint dtype.
            "mamba:!": (
                # `in_proj` feeds a split (gate, conv input, dt) that the
                # convolution and the SSM scan consume non-linearly. Dividing
                # its output channels for `out_proj` is not a homogenous linear
                # fold: on a tiny model it changed the logits by 1.6e-1. Mark
                # it a target only, so `out_proj` folds the gated output norm
                # instead, which is exact (1.6e-7).
                "in_proj:0:nosrc",
                "out_proj:1",
                "conv1d:!",
                "norm:!",
            ),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            # The post-attention norm feeds three consumers: the router, the
            # routed experts and `shared_experts`. The current replay boundary is
            # the MoE block, which does not contain `shared_experts`, so a fold
            # that scales gate/up and the router still changes the shared
            # branch (measured 1.5e-2 relative logit drift on a tiny model).
            # Disable the fold instead of emitting an unscoreable group; every
            # projection still quantizes plainly.
            "post_attn_layernorm": ("post_attn_layernorm:!:nosrc",),
            "mlp:moe:?": {
                # The top-k router owns a 2-D checkpoint weight on the MoE
                # block input. Declare it so the plan covers that weight; it
                # stays in the source dtype.
                "router:!": (),
                # Defuser expands each packed parallel projection into
                # `<projection>.<expert>.gate/up/down` modules.
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
            "shared_experts": ("input_linear:0", "output_linear:1"),
        },
    ]

    # Mamba layers: the gated output `norm` feeds `out_proj` but is declared after it, so the block walk cannot reach it.
    awq_folds = (AWQFoldDeclaration("mamba.norm", "mamba.out_proj"),)

    def monkey_patch(self):
        from gptqmodel.nn_modules.qlinear import BaseQuantLinear

        # Bound per mamba instance of this model: the (vendored) layer class
        # itself is never modified.
        mambas = [
            mamba for layer in self.model.model.layers
            if (mamba := getattr(layer, "mamba", None)) is not None
        ]
        if not mambas:
            return
        original_forward = type(mambas[0]).forward

        def granitemoehybrid_mamba_forward(
            layer_self,
            hidden_states,
            cache=None,
            attention_mask=None,
            seq_idx=None,
            **kwargs,
        ):
            if isinstance(layer_self.in_proj, BaseQuantLinear) or isinstance(layer_self.out_proj, BaseQuantLinear):
                if seq_idx is not None:
                    raise NotImplementedError(
                        "`seq_idx` support requires fast path support. Please install `mamba_ssm` and `causal_conv1d`"
                    )
                dtype = hidden_states.dtype
                if attention_mask is not None and attention_mask.shape[1] > 1 and attention_mask.shape[0] > 1:
                    hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
                return original_forward(
                    layer_self,
                    hidden_states,
                    cache=cache,
                    attention_mask=attention_mask,
                )

            return original_forward(
                layer_self,
                hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                seq_idx=seq_idx,
                **kwargs,
            )

        granitemoehybrid_mamba_forward._gptqmodel_granite_patch = True
        for mamba in mambas:
            bound = mamba.__dict__.get("forward")
            if getattr(getattr(bound, "__func__", None), "_gptqmodel_granite_patch", False):
                continue
            mamba.forward = MethodType(granitemoehybrid_mamba_forward, mamba)
