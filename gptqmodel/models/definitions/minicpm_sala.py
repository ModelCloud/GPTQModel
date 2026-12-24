# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..base import BaseQModel
from ..local import LocalModelLoader


def checkpoint_key_for_load(name: str) -> str:
    """Map released MiniCPM-SALA tensor names to the canonical runtime shell."""

    replacements = (
        ("model.embed_tokens.", "model.token_embedding."),
        ("model.norm.", "model.final_layernorm."),
        (".self_attn.o_gate.", ".self_attn.gate."),
        (".self_attn.z_proj.", ".self_attn.gate."),
        (".self_attn.q_proj.", ".self_attn.q."),
        (".self_attn.k_proj.", ".self_attn.k."),
        (".self_attn.v_proj.", ".self_attn.v."),
        (".self_attn.o_proj.", ".self_attn.out."),
        (".mlp.gate_proj.", ".mlp.gate."),
        (".mlp.up_proj.", ".mlp.up."),
        (".mlp.down_proj.", ".mlp.down."),
    )
    for source, target in replacements:
        if source in name:
            return name.replace(source, target, 1)
    return name


class MiniCPMSALAQModel(BaseQModel):
    """GPT-QModel definition for MiniCPM-SALA's sparse/linear hybrid decoder."""

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.minicpm_sala.configuration_minicpm_sala.MiniCPMSALAConfig",
        model_class="gptqmodel.models.ports.minicpm_sala.modeling_minicpm_sala.MiniCPMSALAForCausalLM",
        checkpoint_key_for_load=checkpoint_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key_for_load)

    fusable = None
    layer_modules_strict = False
    pre_lm_head_norm_module = "model.final_layernorm"
    rotary_embedding = "model.rotary_emb"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            # Full layers own q/k/v/out/gate; Lightning layers additionally own
            # q_norm/k_norm/o_norm. Missing paths are skipped per layer.
            "self_attn": (
                "q:0",
                "k:0",
                "v:0",
                "q_norm:!",
                "k_norm:!",
                "gate:0:nosrc",
                "o_norm:!",
                "out:1",
            ),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    def awq_fold_declarations(self, layer):
        # Gated attention, per-head/output RMS norms, and recurrent Lightning
        # state make every fold across these boundaries unqualified.
        return []

    @classmethod
    def resolve_hf_conversion_map_reversed(cls, target_model=None):
        if target_model is None:
            return super().resolve_hf_conversion_map_reversed()
        config = target_model.config
        mapping = {
            r"^model\.token_embedding\.weight$": "model.embed_tokens.weight",
            r"^model\.final_layernorm\.weight$": "model.norm.weight",
        }
        for layer_idx, mixer in enumerate(config.mixer_types):
            runtime_prefix = f"model.layers.{layer_idx}."
            checkpoint_prefix = f"model.layers.{layer_idx}."
            gate = "o_gate" if mixer == "minicpm4" else "z_proj"
            pairs = (
                ("self_attn.q", "self_attn.q_proj"),
                ("self_attn.k", "self_attn.k_proj"),
                ("self_attn.v", "self_attn.v_proj"),
                ("self_attn.out", "self_attn.o_proj"),
                ("self_attn.gate", f"self_attn.{gate}"),
                ("mlp.gate", "mlp.gate_proj"),
                ("mlp.up", "mlp.up_proj"),
                ("mlp.down", "mlp.down_proj"),
            )
            for runtime_name, checkpoint_name in pairs:
                suffixes = (".weight", ".bias") if runtime_name.startswith("self_attn.") else (".weight",)
                for suffix in suffixes:
                    runtime_key = runtime_prefix + runtime_name + suffix
                    checkpoint_key = checkpoint_prefix + checkpoint_name + suffix
                    pattern = "^" + runtime_key.replace(".", r"\.") + "$"
                    mapping[pattern] = checkpoint_key
        return mapping


__all__ = ["MiniCPMSALAQModel", "checkpoint_key_for_load"]
