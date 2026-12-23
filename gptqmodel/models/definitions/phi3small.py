# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import AWQFoldDeclaration, BaseQModel
from ..local import LocalModelLoader
from ..ports.phi3small.checkpoint import phi3small_key_for_load, phi3small_key_for_save


class Phi3SmallQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.phi3small.Phi3SmallConfig",
        model_class="gptqmodel.models.ports.phi3small.Phi3SmallForCausalLM",
        tokenizer_class="gptqmodel.models.ports.phi3small.Phi3SmallTokenizer",
        checkpoint_key_for_load=phi3small_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(phi3small_key_for_load)
    checkpoint_key_for_save = staticmethod(phi3small_key_for_save)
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
