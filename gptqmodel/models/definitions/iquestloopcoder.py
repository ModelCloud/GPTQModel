# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTQ definition for the IQuest two-pass looped Coder decoder."""

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..looped_capture import LoopedLayerCaptureMixin


def iquestloopcoder_checkpoint_key_for_load(name: str) -> str:
    prefix = "model.gate_projections."
    if name.startswith(prefix):
        layer, _, leaf = name[len(prefix):].partition(".")
        return f"model.layers.{layer}.self_attn.query_gate.{leaf}"
    return (
        name.replace("model.embed_tokens.", "model.token_embedding.")
        .replace(".self_attn.q_proj.", ".self_attn.q.")
        .replace(".self_attn.k_proj.", ".self_attn.k.")
        .replace(".self_attn.v_proj.", ".self_attn.v.")
        .replace(".self_attn.o_proj.", ".self_attn.out.")
        .replace(".mlp.gate_proj.", ".mlp.gate.")
        .replace(".mlp.up_proj.", ".mlp.up.")
        .replace(".mlp.down_proj.", ".mlp.down.")
    )


def _canonical_to_checkpoint(name: str) -> str:
    if name.startswith("model.token_embedding."):
        name = "model.embed_tokens." + name[len("model.token_embedding."):]
    replacements = (
        (".self_attn.q.", ".self_attn.q_proj."),
        (".self_attn.k.", ".self_attn.k_proj."),
        (".self_attn.v.", ".self_attn.v_proj."),
        (".self_attn.out.", ".self_attn.o_proj."),
        (".mlp.gate.", ".mlp.gate_proj."),
        (".mlp.up.", ".mlp.up_proj."),
        (".mlp.down.", ".mlp.down_proj."),
    )
    for canonical, released in replacements:
        name = name.replace(canonical, released)
    return name


def iquestloopcoder_checkpoint_key_for_save(name: str) -> str:
    prefix = "model.layers."
    gate_marker = ".self_attn.query_gate."
    if name.startswith(prefix) and gate_marker in name:
        layer = name[len(prefix):].split(".", 1)[0]
        leaf = name.rsplit(".", 1)[-1]
        return f"model.gate_projections.{layer}.{leaf}"
    return _canonical_to_checkpoint(name)


class IQuestLoopCoderQModel(LoopedLayerCaptureMixin, BaseQModel):
    """GPTQ definition for the two-pass, weight-shared IQuest Coder model."""

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.iquestloopcoder.IQuestLoopCoderConfig",
        model_class="gptqmodel.models.ports.iquestloopcoder.IQuestLoopCoderForCausalLM",
        checkpoint_key_for_load=iquestloopcoder_checkpoint_key_for_load,
    )
    require_trust_remote_code = False
    fusable = None
    looped_capture_device = "cpu"
    lazy_checkpoint_aliases = (
        (r"\.layers\.(\d+)\.self_attn\.query_gate\.", r".gate_projections.\1."),
    )

    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q:0:in=x",
                "k:0:in=x",
                "v:0:in=x",
                "out:1",
                "query_gate:!",
            ),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp": (
                "gate:0:in=x",
                "up:0:in=x",
                "down:1",
            ),
        },
    ]

    def awq_fold_declarations(self, layer):
        del layer
        return []

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        return iquestloopcoder_checkpoint_key_for_load(name)

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        return iquestloopcoder_checkpoint_key_for_save(name)

    def capture_looped_layer_invocation_inputs(self, module, args, kwargs):
        del args
        pass_index = kwargs.get("pass_index", 0)
        cache = kwargs.get("cache")
        if pass_index == 0 or cache is None:
            return {}
        layer_idx = module.self_attn.layer_idx
        replay = {
            "replay_global_key_value": cache.global_key_value(layer_idx),
        }
        local = cache.local_key_value(layer_idx, pass_index)
        if local is not None:
            replay["replay_local_key_value"] = local
        return replay


__all__ = ["IQuestLoopCoderQModel"]
