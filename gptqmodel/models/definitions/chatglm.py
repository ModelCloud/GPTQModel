# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
from typing import List

import pcre
import torch

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import (
    CHATGLM_FUSED_GATE_UP,
    CHATGLM_FUSED_GATE_UP_ALIASES,
    chatglm_checkpoint_key_for_load,
    chatglm_checkpoint_key_for_save,
)

from ..base import BaseQModel
from ..local import LocalModelLoader


class ChatGLMQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    lazy_checkpoint_aliases = tuple(
        (pcre.escape(CHATGLM_FUSED_GATE_UP), source) for source in CHATGLM_FUSED_GATE_UP_ALIASES
    )
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.chatglm.configuration_chatglm.ChatGLMConfig",
        model_class="gptqmodel.models.ports.chatglm.modeling_chatglm.ChatGLMForConditionalGeneration",
        tokenizer_class="gptqmodel.models.ports.chatglm.tokenization_chatglm.ChatGLMTokenizer",
        checkpoint_key_for_load=chatglm_checkpoint_key_for_load,
    )

    pre_lm_head_norm_module = "transformer.encoder.final_layernorm"

    module_tree = [
        "transformer",
        "encoder",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("fused_qkv:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("fused_gate_up:0", "down:1"),
        },
    ]

    checkpoint_key_for_load = staticmethod(chatglm_checkpoint_key_for_load)
    checkpoint_key_for_save = staticmethod(chatglm_checkpoint_key_for_save)

    lm_head = "transformer.output_layer"

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        nodes = super().awq_get_modules_for_scaling(module, input_feat, module_kwargs)
        norms = (getattr(module, "input_layernorm", None), getattr(module, "post_attn_layernorm", None))
        if getattr(module, "apply_residual_connection_post_layernorm", False):
            # In post-layernorm residual mode both norm outputs are also the
            # residual stream, so a scale folded into either gain leaks past
            # its consumers into the block output. Keep only linear sources.
            return [node for node in nodes if all(node.get("prev_op") is not norm for norm in norms)]
        attn = module.self_attn
        for node in nodes:
            if node.get("prev_op") is norms[0] and node.get("module2inspect") is attn:
                # The packed attention block cannot be replayed on token-row
                # packed activations (GLM2/3 run sequence-first and every core
                # needs a sequence-aligned mask and rotary table), so score the
                # input-norm scale on the packed QKV projection it feeds.
                node.pop("module2inspect")
        return nodes

    def lm_head_pre_quantize_generate_hook(self, inputs: List[List[torch.Tensor]]) -> List[List[torch.Tensor]]:
        if not self.config.post_layer_norm:
            return inputs
        return super().lm_head_pre_quantize_generate_hook(inputs)
