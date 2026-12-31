# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel definition for the GigaChat 4 hybrid sparse MLA/GDN MoE."""

from __future__ import annotations

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


def _checkpoint_key_for_load(name: str) -> str:
    key = canonicalize_checkpoint_key(name)
    key = key.replace("indexer.wq_b.", "indexer.q.")
    key = key.replace("indexer.wk.", "indexer.k.")
    key = key.replace("shared_head.head.", "shared_head.lm_head.")
    return key


class GigaChat4QModel(BaseQModel):
    """GPT-QModel definition for GigaChat 4 sparse MLA/GDN MoE."""
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.gigachat4.GigaChat4Config",
        model_class="gptqmodel.models.ports.gigachat4.GigaChat4ForCausalLM",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=_checkpoint_key_for_load,
    )
    fusable = None

    layer_modules_strict = False
    dynamic_expert_index = "n_routed_experts"
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()
    fp8_modules_from_checkpoint = True

    # Runtime-to-checkpoint aliases for the lazy checkpoint source. The direct
    # load path uses ``checkpoint_key_for_load`` below.
    lazy_checkpoint_aliases = (
        (r"\.indexer\.q\.", ".indexer.wq_b."),
        (r"\.indexer\.k\.", ".indexer.wk."),
        (r"^indexer\.q\.", "indexer.wq_b."),
        (r"^indexer\.k\.", "indexer.wk."),
        (r"\.shared_head\.lm_head\.", ".shared_head.head."),
        (r"^shared_head\.lm_head\.", "shared_head.head."),
    )

    @staticmethod
    def checkpoint_key_for_load(name: str) -> str:
        return _checkpoint_key_for_load(name)

    checkpoint_key_for_lazy_load = checkpoint_key_for_load

    @property
    def out_of_model_tensors(self):
        config = self.model.config
        count = config.num_nextn_predict_layers
        if not count:
            return None
        start = config.layers_hidden
        return {
            "prefixes": [
                f"model.layers.{index}" for index in range(start, start + count)
            ]
        }

    def awq_fold_declarations(self, layer):
        # Norms and their gates are input-dependent, MLA crosses normalization
        # and output-gating boundaries, and GDN carries convolution/recurrent
        # state. Keep plain AWQ scaling and quantize the supported linears.
        del layer
        return []

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": (
                "input_layernorm:!",
                "gate_up_projection:!",
                "gate_down_projection:!",
            ),
            "post_attn_layernorm": (
                "post_attn_layernorm:!",
                "gate_up_projection:!",
                "gate_down_projection:!",
            ),
            "post_self_attn_layernorm": (
                "post_self_attn_layernorm:!",
                "gate_up_projection:!",
                "gate_down_projection:!",
            ),
            "post_feedforward_layernorm": (
                "post_feedforward_layernorm:!",
                "gate_up_projection:!",
                "gate_down_projection:!",
            ),
            "self_attn": (
                "q_a_layernorm:!",
                "q_a_layernorm.gate_up_projection:!",
                "q_a_layernorm.gate_down_projection:!",
                "kv_a_layernorm:!",
                "kv_a_layernorm.gate_up_projection:!",
                "kv_a_layernorm.gate_down_projection:!",
                # Indexer projections, normalization and weights stay in source
                # precision for GPTQ/AWQ. FP8 selects indexer.q from checkpoint
                # headers through fp8_modules_from_checkpoint.
                "indexer.q:!",
                "indexer.k:!",
                "indexer.k_norm:!",
                "indexer.k_norm.gate_up_projection:!",
                "indexer.k_norm.gate_down_projection:!",
                "indexer.weights_proj:!",
                # Main MLA and linear-attention projections.
                "q:0",
                "q_a_proj:0",
                "q_b_proj:1",
                "kv_a_proj_with_mqa:0",
                "kv_b_proj:1",
                "gate:!",
                "in_proj_qkvz:0",
                "in_proj_ba:!",
                "conv1d:!",
                "A_log:!",
                "dt_bias:!",
                "norm:!",
                "out:2",
            ),
            "mlp:moe": {
                "": ("gate:0", "up:0", "down:1"),
                "router": ("router:!", "e_score_correction_bias:!"),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "shared_experts": ("gate:0", "up:0", "down:1"),
                "shared_expert_sigmoid:!": (),
            },
        },
    ]


__all__ = ["GigaChat4QModel", "_checkpoint_key_for_load"]
