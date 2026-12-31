# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium


from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class Qwen4ExpQModel(BaseQModel):
    """Qwen3.8-Flash-Next / Qwen4 experimental multimodal MoE."""
    TRAITS = frozenset({caps.TRAIT.MOE})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    fusable = FusableConfig("qwen4_exp").merge(LlamaFusableConfig(), profiles=("qkv",))


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    require_load_processor = True
    layer_modules_strict = False

    dynamic_expert_index = "num_experts"

    # The final mixer replaces the usual decoder RMSNorm.
    pre_lm_head_norm_module = "model.language_model.hyper_connection_mixer"
    rotary_embedding = "model.language_model.rotary_emb"

    # Transformers intentionally ignores the auxiliary MTP decoder on load.
    out_of_model_tensors = {"prefixes": ["mtp"]}

    # The outer config reuses the text model's PLE checkpoint mapping.
    checkpoint_map_type = "qwen4_exp_text"

    # Some checkpoints store the layer-local PLE tables at the model root:
    # `<p>layers.N.ple.ple_embedding.ngram_embedding.*` -> `<p>ngram_embedding.*`,
    # any other `<p>layers.N.ple.ple_embedding.*` -> `<p>ple_embedding.*`.
    lazy_checkpoint_aliases = (
        (
            r"^((?:.*?\.)?)layers\.\d+\.ple\."
            r"(?:ple_embedding\.(?=ngram_embedding(?:\.|$))|(?=ple_embedding\.))(.*)$",
            r"\1\2",
        ),
    )
    # Current Transformers sizes the n-gram heads by primes, so its table can
    # have more rows than an older fixed-size checkpoint; the rest are zeros.
    lazy_zero_pad_row_suffixes = (".ple.ple_embedding.ngram_embedding.weight",)

    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    # GQA makes out shape-incompatible with the Q/K/V AWQ scale group.
    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]

    # Only unmarked entries are quantized. PLE and the hyper-connection
    # transforms stay dense on purpose, so they carry `:!` instead of being
    # left undeclared (an undeclared Linear silently stays BF16).
    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            # PLE is optional per layer (`ple_layer_ids`) and injects hashed
            # n-gram features; its projections, depthwise conv and embedding
            # remain in the checkpoint dtype.
            "ple:!": (),
            # The hyper-connection mixers are gated low-rank transforms of the
            # residual stream, not quantization candidates.
            "attn_hyper_connection:!": (),
            "self_attn": (
                "indexer.index_qk_proj:!",
                "indexer.q_norm:!",
                "indexer.k_norm:!",
                "q:0",
                "q_norm:!",
                "k:0",
                "k_norm:!",
                "v:0",
                # The hyper-connection `attn_hyper_connection` mixes the
                # residual through a gated low-rank transform; `out`'s
                # output is not the MLP input, so it may not be a fold source.
                "out:1:nosrc",
            ),
            "linear_attn": (
                "conv1d:!",
                "in_proj_qkv:0",
                "in_proj_z:1",
                "in_proj_b:!:1",
                # `in_proj_a` gates the DeltaNet decay, not `out_proj`'s
                # input; the gated norm sits between them.
                "in_proj_a:!:1:nosrc",
                "norm:!",
                # `mlp_hyper_connection` mixes the residual with a gated
                # low-rank transform before the MLP, so this output is not the
                # shared-expert input.
                "out_proj:2:nosrc",
            ),
            "mlp_hyper_connection:!": (),
            "mlp:moe": {
                # Keep shared experts separate so placeholder expansion does not duplicate them.
                "shared_expert": ("gate:0", "up:0", "down:1"),
                "router": ("router:!",),
                "experts:0": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "shared_expert_gate": ("shared_expert_gate:!",),
            },
        },
    ]


class Qwen4ExpTextQModel(Qwen4ExpQModel):
    """Qwen4-Exp text-only checkpoints with the standalone decoder layout."""
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    fusable = FusableConfig("qwen4_exp_text").merge(Qwen4ExpQModel.fusable)


    # Text-only checkpoints use the causal-LM loader and have no processor.
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    require_load_processor = False

    # The text model stores its decoder directly under ``model`` rather than
    # under the multimodal wrapper's ``model.language_model``.
    pre_lm_head_norm_module = "model.hyper_connection_mixer"
    rotary_embedding = "model.rotary_emb"

    module_tree = [
        "model",
        "layers",
        "#",
        Qwen4ExpQModel.module_tree[-1],
    ]


__all__ = ["Qwen4ExpQModel", "Qwen4ExpTextQModel"]
