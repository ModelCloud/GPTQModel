# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium


from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


def _text_mlp_key(name: str, source: str, target: str) -> str:
    for prefix in ("language_model.model.layers.", "model.layers."):
        if name.startswith(prefix):
            layer, sep, tail = name[len(prefix):].partition(".")
            if sep and tail.startswith(f"{source}."):
                return f"{prefix}{layer}.{target}.{tail[len(source) + 1:]}"
    return name


class Llama4QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    # some bug in the attention_mask of transformers.modeling_llama4,
    # so batch quantization for Llama4 is temporarily not supported.
    fusable = FusableConfig("llama4").merge(LlamaFusableConfig(), profiles=("qkv",))

    support_batch_quantize = False
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
    )

    require_load_processor = True

    # The conditional-generation wrapper keeps the causal head on its inner
    # `Llama4ForCausalLM`, not at the top level.
    lm_head = "language_model.lm_head"

    pre_lm_head_norm_module = "language_model.model.norm"

    dynamic_expert_index = "num_local_experts"
    published_moe_router_name = "router"

    # MoE lifecycle hooks for gate/up/down pattern
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    @staticmethod
    def _decoder_config(config):
        """The text decoder config: ``Llama4Config`` nests it under ``text_config``."""

        return getattr(config, "text_config", config)

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        return _text_mlp_key(name, "feed_forward", "mlp")

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        return _text_mlp_key(name, "mlp", "feed_forward")

    @classmethod
    def _drop_dense_mlp(cls, tree):
        """Remove the dense ``mlp`` fallback from every tree variant."""

        for variant in cls._iter_module_tree_variants(tree):
            for item in variant:
                if not isinstance(item, dict):
                    continue
                branch = item.get("mlp:moe")
                if isinstance(branch, dict):
                    branch.pop("", None)

    @classmethod
    def _resolve_effective_module_tree(cls, model, quantize_config, detector=None):
        tree = super()._resolve_effective_module_tree(model, quantize_config, detector=detector)
        config = cls._decoder_config(getattr(model, "config", None))
        num_layers = getattr(config, "num_hidden_layers", None)
        moe_layers = getattr(config, "moe_layers", None)
        if num_layers and moe_layers is not None and set(range(num_layers)) <= set(moe_layers):
            # Llama-4 Scout (`interleave_moe_layer_step=1`) has no dense MLP in
            # any decoder layer, so the dense fallback #4245 declared for
            # Maverick's interleaved layers cannot resolve. Drop it instead of
            # relaxing `layer_modules_strict` for the whole family (#4689).
            cls._drop_dense_mlp(tree)
        return tree

    module_tree = [
        "language_model",
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "router": ("router:!",), # Llama4Router.forward() returns two values, skipping its quantization.
                "experts:0": {
                    "#": ("gate:0:in=x", "up:0:in=x", "down:1"),
                },
                "shared_expert:0": ("gate:0:in=x", "up:0:in=x", "down:1"),
                # Maverick interleaves dense and sparse layers
                # (`interleave_moe_layer_step=2`), so the dense fallback is a
                # real branch. Without this entry its gate/up/down projections
                # never resolve and stay in the source dtype.
                "": ("gate:0:in=x", "up:0:in=x", "down:1"),
            },
        }
    ]


class Llama4TextQModel(Llama4QModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    fusable = FusableConfig("llama4_text").merge(Llama4QModel.fusable)

    shared_input_verified_model_types = frozenset({"llama4_text"})

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    require_load_processor = False

    # `Llama4ForCausalLM` owns the head at the top level; the multimodal
    # wrapper above keeps it on `language_model`.
    lm_head = "lm_head"
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "router": ("router:!",),
                "experts:0": {
                    "#": ("gate:0:in=x", "up:0:in=x", "down:1"),
                },
                "shared_expert:0": ("gate:0:in=x", "up:0:in=x", "down:1"),
                "": ("gate:0:in=x", "up:0:in=x", "down:1"),
            },
        },
    ]


__all__ = ["Llama4QModel", "Llama4TextQModel"]
