# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from ..base import AWQFoldDeclaration, BaseQModel
from ..local import LocalModelLoader
from ..ports.phi3small.checkpoint import phi3small_key_for_load
from ..ports.runtime import create_causal_mask


class Phi3SmallQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.phi3small.Phi3SmallConfig",
        model_class="gptqmodel.models.ports.phi3small.Phi3SmallForCausalLM",
        tokenizer_class="gptqmodel.models.ports.phi3small.Phi3SmallTokenizer",
        checkpoint_key_for_load=phi3small_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(phi3small_key_for_load)
    pre_lm_head_norm_module = "model.final_layernorm"
    fusable = None  # Per-KV-group QKV and interleaved gate/up are not executor-qualified.

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("fused_qkv:0", "out:1"),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp": ("fused_gate_up:0", "down:1"),
        },
    ]
    awq_folds = (
        AWQFoldDeclaration("input_layernorm", "self_attn.fused_qkv"),
        AWQFoldDeclaration("post_attention_layernorm", "mlp.fused_gate_up"),
    )

    def _declared_layer_types(self):
        layer_types = tuple(
            "full_attention" if layer.self_attn.is_dense else "block_sparse_attention"
            for layer in self.model.model.layers
        )
        return layer_types if "full_attention" in layer_types else None

    def _build_layer_type_attention_mask(
        self, text_config, layer_type, hidden_states, raw_attention_mask, position_ids
    ):
        if layer_type == "block_sparse_attention":
            return raw_attention_mask
        # AWQ uses the explicit grid to keep documents separate when packing rows.
        return create_causal_mask(
            config=text_config,
            inputs_embeds=hidden_states,
            attention_mask=raw_attention_mask,
            cache=None,
            position_ids=position_ids,
            allow_is_causal_skip=False,
        )

    def awq_fold_declarations(self, layer):
        folds = super().awq_fold_declarations(layer)
        if layer.self_attn.is_dense:
            return folds
        # Packed token rows lose the original sparse block neighborhoods.
        # The fused projection is the norm's sole reader and emits all QKV rows.
        return [
            replace(fold, boundary="self_attn.fused_qkv")
            if fold.targets == ("self_attn.fused_qkv",)
            else fold
            for fold in folds
        ]
