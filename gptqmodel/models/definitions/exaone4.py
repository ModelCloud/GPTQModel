
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from .base_qwen3_vl import BaseQwen3VLGPTQ


class Exaone4QModel(BaseQModel):

    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.exaone4.Exaone4TextConfig",
        model_class="gptqmodel.models.ports.exaone4.Exaone4ForCausalLM",
    )

    fusable = FusableConfig("exaone4").merge(LlamaFusableConfig())

    # q/k/v share the post-norm hidden state and gate/up share the MLP input.
    # Verified against a real (tiny, CPU) forward in
    # tests/module_tree/test_shared_input_cpu_forward.py.
    shared_input_verified_model_types = frozenset({"exaone4"})

    pre_lm_head_norm_module = "model.norm"

    # Exaone4 uses GQA (Grouped Query Attention) architecture
    # out must match v shape for AWQ scaling optimizations
    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]

    module_tree = [
        "model",
        "layers",
        "#",
        {
            # Skip q_norm and k_norm (too small, RMSNorm layers)
            "self_attn": (
                "q:0:in=x",
                "q_norm:0:!",
                "k:0:in=x",
                "k_norm:0:!",
                "v:0:in=x",
                "out:1",
            ),
            # Skip post_attn_layernorm (RMSNorm, too small). Exaone4 adds
            # the normalized attention output to the residual, so the norm does
            # not feed the MLP directly and cannot be an AWQ scale source.
            "post_attn_layernorm": ("post_attn_layernorm:!:postnorm",),
            "mlp": ("gate:0:in=x", "up:0:in=x", "down:1"),
            # Skip post_feedforward_layernorm (RMSNorm, too small)
            "post_feedforward_layernorm": ("post_feedforward_layernorm:!",),
        }
    ]


class Exaone4_5QModel(BaseQwen3VLGPTQ):
    """Quantization layout for the EXAONE 4.5 vision-language model."""
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH


    awq_groups_from_tree_order = True

    fusable = FusableConfig("exaone4_5").merge(Exaone4QModel.fusable)


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    require_load_processor = True
    layer_modules_strict = False

    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"
    out_of_model_tensors = {"prefixes": ["mtp"]}

    # GQA makes out shape-incompatible with the Q/K/V AWQ scale group.
    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]

    # EXAONE 4.5 wraps the EXAONE 4 decoder in a multimodal model and keeps
    # the visual tower outside the language-layer quantization tree.
    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "self_attn": (
                "q:0:in=x",
                "k:0:in=x",
                "v:0:in=x",
                "out:1",
                "q_norm:!",
                "k_norm:!",
            ),
            # Exaone 4.5 adds the normalized attention output to the residual,
            # so this norm does not feed the MLP (same contract as Exaone4).
            "post_attn_layernorm": ("post_attn_layernorm:!:postnorm",),
            "mlp": ("gate:0:in=x", "up:0:in=x", "down:1"),
            "post_feedforward_layernorm": ("post_feedforward_layernorm:!",),
        },
    ]

    def load_processor(self):
        # BaseQModel already built the vendored processor; reuse that instance.
        return self.__dict__.get("processor") or type(self).loader.load_processor(
            self.model_local_path,
            config=self.model.config,
            tokenizer=getattr(self.tokenizer, "tokenizer", self.tokenizer),
        )


__all__ = ["Exaone4QModel", "Exaone4_5QModel"]
