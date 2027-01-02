# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Released Qwen4 dense and sparse decoders, and the experimental 35B fixture."""

from __future__ import annotations

from typing import Any

from gptqmodel import capabilities as caps
from gptqmodel_torch.qwen4_metadata import (
    QWEN4_35B_EOS_TOKEN_ID,
    QWEN4_35B_FULL_ATTN_INTERVAL,
    QWEN4_35B_INDEXER_CONFIG,
    QWEN4_35B_LAYER_PATTERN,
    QWEN4_35B_MAX_POSITION_EMBEDDINGS,
    QWEN4_35B_PARTIAL_ROTARY_FACTOR,
    QWEN4_35B_TEXT_CONFIG,
    QWEN4_35B_VOCAB_SIZE,
    is_qwen4_35b_config,
)

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from .qwen4_exp import Qwen4ExpQModel


def qwen4_35b_text_config(**overrides: Any):
    """Build the original experimental Qwen4-35B-A3B fixture.

    No checkpoint is required. ``overrides`` is useful for tiny synthetic
    models that keep the leaked topology (layer pattern, PLE placement, QSA
    budget, expert routing) at a smaller width.
    """

    from gptqmodel_torch.dimensions import model_dimensions

    from ..ports.native.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    kwargs = model_dimensions(QWEN4_35B_TEXT_CONFIG)
    kwargs.update(QWEN4_35B_INDEXER_CONFIG)
    kwargs["rope_parameters"] = {
        "partial_rotary_factor": QWEN4_35B_PARTIAL_ROTARY_FACTOR,
        "rope_type": "default",
    }
    kwargs["vocab"] = QWEN4_35B_VOCAB_SIZE
    kwargs["max_position_embeddings"] = QWEN4_35B_MAX_POSITION_EMBEDDINGS
    kwargs["eos_token_id"] = QWEN4_35B_EOS_TOKEN_ID
    kwargs["bos_token_id"] = 1
    kwargs["pad_token_id"] = 0
    kwargs.update(model_dimensions(Qwen4ExpTextConfig.checkpoint_options(overrides)))
    interval = int(kwargs.pop("full_attention_interval", QWEN4_35B_FULL_ATTN_INTERVAL))
    if "layer_types" not in overrides:
        layers_hidden = int(kwargs["layers_hidden"])
        if interval < 1:
            raise ValueError(f"full_attention_interval must be positive, got {interval}")
        if layers_hidden % interval:
            raise ValueError(
                f"layers_hidden ({layers_hidden}) must be divisible by full_attention_interval ({interval})"
            )
        kwargs["full_attention_interval"] = interval
    return Qwen4ExpTextConfig(**kwargs)


def is_qwen4_text_only_config(config: Any) -> bool:
    """Select a causal LM only when the checkpoint explicitly declares text-only use."""
    model_type = str(getattr(config, "model_type", "") or "").lower()
    if getattr(config, "language_model_only", False):
        return True
    if model_type == "qwen4_exp" and is_qwen4_35b_config(config):
        return True

    architectures = getattr(config, "architectures", None) or ()
    if isinstance(architectures, str):
        architectures = (architectures,)
    names = {str(name) for name in architectures}
    if any(name.endswith("ForCausalLM") for name in names):
        return True
    if any("ConditionalGeneration" in name for name in names):
        return False

    return model_type in {
        "qwen4_text",
        "qwen4_moe_text",
        "qwen4_dense_text",
        "qwen4_exp_text",
    }


_COMPOSITE_LOADER = LocalModelLoader(
    config_class="gptqmodel.models.ports.native.auto.NativeConfig",
    model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
    processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
    tokenizer_class="gptqmodel.models.ports.qwen4.tokenization_qwen4.Qwen4Tokenizer",
)
_TEXT_LOADER = LocalModelLoader(
    config_class="gptqmodel.models.ports.native.auto.NativeConfig",
    model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    tokenizer_class="gptqmodel.models.ports.qwen4.tokenization_qwen4.Qwen4Tokenizer",
)

_HYPER_CONNECTION = (
    "block_inject_weight:!", "hc_norm:!", "input_mix_weight_down:!", "input_mix_weight_up:!",
)
_PLE = (
    "conv1d:!", "key_proj:!", "norm_conv:!", "norm_key:!", "norm_query:!",
    "ple_embedding:!", "ple_embedding.ngram_embedding:!", "value_proj:!",
)
_EXPERIMENTAL_BLOCKS = Qwen4ExpQModel.module_tree[-1]
_ATTN_BLOCKS = {
    "attn_hyper_connection:!": _HYPER_CONNECTION,
    "self_attn": _EXPERIMENTAL_BLOCKS["self_attn"],
    "linear_attn:!": _EXPERIMENTAL_BLOCKS["linear_attn"],
    "mlp_hyper_connection:!": _HYPER_CONNECTION,
}


class _PlainQwen4AWQ:
    def awq_fold_declarations(self, layer):
        # The output of attention enters a gated residual and the next mixer.
        # Leave source folding unqualified on the released checkpoints.
        return []


class Qwen4QModel(_PlainQwen4AWQ, BaseQModel):
    """Released dense Qwen4 with its vision tower."""
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH


    loader = _COMPOSITE_LOADER
    require_load_processor = True
    layer_modules_strict = False
    pre_lm_head_norm_module = "model.language_model.hyper_connection_mixer"
    rotary_embedding = "model.language_model.rotary_emb"
    out_of_model_tensors = {"prefixes": ["mtp"]}
    checkpoint_map_type = "qwen3_5_text"

    module_tree = [
        "model", "language_model", "layers", "#",
        {
            **_ATTN_BLOCKS,
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]


class Qwen4TextQModel(Qwen4QModel):
    """Released dense Qwen4 text decoder."""
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH


    loader = _TEXT_LOADER
    require_load_processor = False
    pre_lm_head_norm_module = "model.hyper_connection_mixer"
    rotary_embedding = "model.rotary_emb"
    module_tree = ["model", "layers", "#", Qwen4QModel.module_tree[-1]]


class Qwen4MoeQModel(_PlainQwen4AWQ, Qwen4ExpQModel):
    """Released Qwen4 MoE with its vision tower and layer-local PLE."""
    TRAITS = frozenset({caps.TRAIT.MOE})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH


    fusable = None
    loader = _COMPOSITE_LOADER
    defuser_generic_experts = True
    engram_modules = ("model.language_model.layers.*.ple.ple_embedding.ngram_embedding",)
    lazy_checkpoint_aliases = ()
    lazy_zero_pad_row_suffixes = ()
    module_tree = [
        "model", "language_model", "layers", "#",
        {
            "ple:!": _PLE,
            **_ATTN_BLOCKS,
            "mlp:moe": _EXPERIMENTAL_BLOCKS["mlp:moe"],
        },
    ]


class Qwen4MoeTextQModel(Qwen4MoeQModel):
    """Released Qwen4 MoE text decoder."""
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH


    fusable = FusableConfig("qwen4_moe_text").merge(LlamaFusableConfig(), profiles=("qkv",))
    engram_modules = ("model.layers.*.ple.ple_embedding.ngram_embedding",)
    loader = _TEXT_LOADER
    require_load_processor = False
    pre_lm_head_norm_module = "model.hyper_connection_mixer"
    rotary_embedding = "model.rotary_emb"
    module_tree = ["model", "layers", "#", Qwen4MoeQModel.module_tree[-1]]


# Descriptive aliases for callers that spell the model size out.
QWEN4_35B_A3B_TEXT_CONFIG = QWEN4_35B_TEXT_CONFIG
QWEN4_35B_A3B_INDEXER_CONFIG = QWEN4_35B_INDEXER_CONFIG
QWEN4_35B_A3B_LAYER_PATTERN = QWEN4_35B_LAYER_PATTERN
qwen4_35b_a3b_text_config = qwen4_35b_text_config
is_qwen4_35b_a3b_config = is_qwen4_35b_config


__all__ = [
    "QWEN4_35B_A3B_INDEXER_CONFIG",
    "QWEN4_35B_A3B_LAYER_PATTERN",
    "QWEN4_35B_A3B_TEXT_CONFIG",
    "QWEN4_35B_EOS_TOKEN_ID",
    "QWEN4_35B_FULL_ATTN_INTERVAL",
    "QWEN4_35B_INDEXER_CONFIG",
    "QWEN4_35B_LAYER_PATTERN",
    "QWEN4_35B_MAX_POSITION_EMBEDDINGS",
    "QWEN4_35B_TEXT_CONFIG",
    "QWEN4_35B_VOCAB_SIZE",
    "Qwen4MoeQModel",
    "Qwen4MoeTextQModel",
    "Qwen4QModel",
    "Qwen4TextQModel",
    "is_qwen4_35b_a3b_config",
    "is_qwen4_35b_config",
    "is_qwen4_text_only_config",
    "qwen4_35b_a3b_text_config",
    "qwen4_35b_text_config",
]
