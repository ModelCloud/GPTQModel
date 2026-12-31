# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..looped_capture import LoopedLayerCaptureMixin
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class Kolibri1_1QModel(LoopedLayerCaptureMixin, BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.kolibri1_1.Kolibri1_1Config",
        model_class="gptqmodel.models.ports.kolibri1_1.Kolibri1_1ForCausalLM",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    # Replaying each layer requires the producer's K/V tensors and that row's index pool.
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    layer_modules_strict = False
    dynamic_expert_index = "num_experts"
    defuser_generic_experts = True
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q_norm:!", "k_norm:!", "q:0", "k:0", "v:0", "out:1"),
            "post_self_attn_layernorm": ("post_self_attn_layernorm:!:postnorm",),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe:?": {
                "": ("gate:0", "up:0", "down:1"),
                "router": ("router:!",),
                "shared_experts": ("gate:0", "up:0", "down:1"),
                "experts": {"#": ("gate:0", "up:0", "down:1")},
            },
            "post_mlp_layernorm": ("post_mlp_layernorm:!:postnorm",),
        },
    ]
    CHECKPOINT_MAP = tuple(
        SimpleNamespace(
            source_patterns=[rf"^model\.layers\.(\d+)\.{native}$"],
            target_patterns=[rf"^model.layers.\1.{source}"],
            operations=[],
        )
        for native, source in [
            (r"post_self_attn_layernorm\.weight", "post_attn_norm.weight"),
            (r"post_mlp_layernorm\.weight", "post_ffn_norm.weight"),
            (r"mlp\.router\.e_score_correction_bias", "moe.router.expert_bias"),
        ]
    )

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        """Map the released checkpoint spellings onto the canonical runtime names.

        The runtime keeps ``q``/``k``/``v``/``out``, ``gate``/``up``/``down``,
        ``router`` and ``token_embedding``. The published checkpoint uses the
        ``*_proj`` projection names, ``mlp.gate`` for the router and
        ``post_attn_norm``/``post_ffn_norm`` for the two block norms, so the
        translation happens here instead of renaming runtime modules.
        """
        return (
            name.replace(".moe.router.expert_bias", ".mlp.router.e_score_correction_bias")
            .replace(".post_attn_norm.", ".post_self_attn_layernorm.")
            .replace(".post_ffn_norm.", ".post_mlp_layernorm.")
            # The router is published as ``mlp.gate``; dense FFN gates are
            # ``mlp.gate_proj`` and never match this dotted form.
            .replace(".mlp.gate.", ".mlp.router.")
            .replace("model.embed_tokens.", "model.token_embedding.")
            .replace(".self_attn.q_proj.", ".self_attn.q.")
            .replace(".self_attn.k_proj.", ".self_attn.k.")
            .replace(".self_attn.v_proj.", ".self_attn.v.")
            .replace(".self_attn.o_proj.", ".self_attn.out.")
            .replace(".gate_proj.", ".gate.")
            .replace(".up_proj.", ".up.")
            .replace(".down_proj.", ".down.")
        )

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        """Publish the canonical runtime names with the released checkpoint spellings."""
        return (
            name.replace(".self_attn.q.", ".self_attn.q_proj.")
            .replace(".self_attn.k.", ".self_attn.k_proj.")
            .replace(".self_attn.v.", ".self_attn.v_proj.")
            .replace(".self_attn.out.", ".self_attn.o_proj.")
            .replace("model.token_embedding.", "model.embed_tokens.")
            .replace(".gate.", ".gate_proj.")
            .replace(".up.", ".up_proj.")
            .replace(".down.", ".down_proj.")
            .replace(".post_self_attn_layernorm.", ".post_attn_norm.")
            .replace(".post_mlp_layernorm.", ".post_ffn_norm.")
            .replace(".mlp.router.e_score_correction_bias", ".moe.router.expert_bias")
            .replace(".mlp.router.", ".mlp.gate.")
        )

    def awq_fold_declarations(self, layer):
        # Indexed layers use rounded routing queries and may consume a different layer's K/V.
        # Keep all projections on plain quantization until scale folds are independently qualified.
        return []
