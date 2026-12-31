# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from collections.abc import Mapping

from gptqmodel import capabilities as caps

from ...quantization import METHOD
from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class _LlamaAliasLoader(LocalModelLoader):
    def __get__(self, instance, owner):
        # Other definitions inherit this module tree, not this alias allowlist.
        return self if owner is LlamaQModel else BaseQModel.loader


class LlamaQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.DENSE, caps.TRAIT.CAUSAL, caps.TRAIT.ROPE})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH
    SUPPORTS_BY_TYPE = {
        "llama": caps.SDPA_FLEX | caps.FLASH | caps.TRANSFORMS,
        "cohere2": caps.SDPA_FLEX | caps.CONDITIONAL_FLASH,
        "longllama": caps.EAGER,
        "helium": caps.SDPA_FLEX | caps.CONDITIONAL_FLASH,
    }

    loader = _LlamaAliasLoader(
        config_class="gptqmodel.models.ports.llama.dispatch.LlamaAliasConfig",
        model_class="gptqmodel.models.ports.llama.dispatch.LlamaAliasForCausalLM",
        # Original Yi (YiTokenizer) and StableLM Epoch (Arcade100k) tokenizers
        # were released only as checkpoint Python.
        remote_tokenizer_model_types=("yi", "stablelm_epoch"),
    )

    # Llama 3's BOS token is a massive-activation attention sink; left in the
    # GPTQ Hessian it dominates layer 0 `down` and wrecks the whole model
    # (issue #6498: Llama-3.2-1B wikitext2 PPL 53.9 -> 15.0 with it excluded).
    # Only Llama 3 checkpoints: TinyLlama (Llama 2 architecture, same
    # definition) gets slightly worse with it (9.02 -> 9.14). Not inherited:
    # each definition opts in only where it was measured. QQQ builds the same
    # Hessian without group-aware ordering, so the sink is worse there:
    # Llama-3.2-1B QQQ4 wikitext2 PPL 1105 kept vs 11.5 excluded.
    attention_sink_exclusion_methods = (METHOD.GPTQ, METHOD.QQQ)

    @staticmethod
    def attn_sink_exclusion_applies(config) -> bool:
        """Llama 3.x checkpoints, identified by their ``llama3`` RoPE scaling."""

        for name in ("rope_parameters", "rope_scaling"):
            rope = getattr(config, name, None)
            if isinstance(rope, Mapping) and rope.get("rope_type") == "llama3":
                return True
        return False

    @classmethod
    def _resolve_effective_module_tree(cls, model, quantize_config, detector=None):
        tree = super()._resolve_effective_module_tree(model, quantize_config, detector=detector)
        config = getattr(model, "config", None)
        extras = []
        if getattr(config, "model_type", None) == "longllama":
            extras.append("rotary_emb:!")
        if getattr(config, "model_type", None) == "cohere" and getattr(config, "use_qk_norm", False):
            extras.extend(("q_norm:!", "k_norm:!"))
        if getattr(config, "model_type", None) == "stablelm" and getattr(config, "qk_layernorm", False):
            for prefix, heads in (("q", config.num_attention_heads), ("k", config.num_key_value_heads)):
                extras.extend(f"{prefix}_norm.norms.{index}:!" for index in range(heads))
        if extras:
            tree[-1]["self_attn"] = tuple(dict.fromkeys((*tree[-1]["self_attn"], *extras)))
        return tree

    def awq_fold_declarations(self, layer):
        config = self.model.config
        if (config.model_type in {"longllama", "stablelm_epoch", "yi"}
                or (config.model_type == "cohere" and config.use_qk_norm)
                or (config.model_type == "stablelm" and config.qk_layernorm)):
            return []
        return super().awq_fold_declarations(layer)

    # Model-wide rotation fuses `input_layernorm` into q/k/v and
    # `post_attn_layernorm` into gate/up, then resets both norms to unit
    # gain. That is only exact for the plain Llama layout: an `x * w` RMSNorm
    # and a post-attention norm that is the MLP input. This class is also the
    # definition for other model types with different norm semantics (gemma,
    # cohere, stablelm, ...), so the opt-in names the verified model types
    # instead of claiming the class. Lookup is non-inheriting; see
    # `gptqmodel.models.base.rotation_supported` and
    # docs/rotation-model-support.md.
    supports_rotation = caps.transform_types(caps.FEATURE.ROTATION, SUPPORTS_BY_TYPE)

    # OSTQuant learns and fuses orthogonal/scaling transforms around the same
    # plain decoder layout: an `x * w` RMSNorm and a post-attention norm that
    # feeds the MLP. The declaration is per model type and is never inherited;
    # see `gptqmodel.models.base.ost_supported`.
    supports_ost = caps.transform_types(caps.FEATURE.OST, SUPPORTS_BY_TYPE)

    # OmniQuant's block-wise equivalent transformations rely on the same plain
    # decoder layout: separate norm -> q/k/v and norm -> gate/up edges plus a
    # v -> out edge. The declaration is per model type and never inherited.
    supports_omni = caps.transform_types(caps.FEATURE.OMNI, SUPPORTS_BY_TYPE)

    fusable = FusableConfig((
        "llama", "cohere", "cohere2", "gemma", "granite", "helium", "mistral",
        "olmo", "olmo2", "seed_oss", "smollm3", "stablelm",
    )).merge(LlamaFusableConfig())
    shared_input_verified_model_types = frozenset({"llama", "mistral", "gemma", "granite", "olmo2", "stablelm", "cohere", "cohere2"})


    pre_lm_head_norm_module = "model.norm"

    # awq scaling optimizations requires some modules within same subset to strictly match the shape of previous module
    # the out must match v or else scaling optimizations are skipped (GQA vs MHA)
    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "self_attn": ("q:0:q:in=x", "k:0:k:in=x", "v:0:v:in=x", "out:1:o"),
            "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
            "mlp": ("gate:0:gate:in=x", "up:0:up:in=x", "down:1:down"),
        }
    ]
