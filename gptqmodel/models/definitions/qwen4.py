# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Released Qwen4 dense and sparse decoders, and the experimental 35B fixture."""

from __future__ import annotations

from typing import Any

from ..base import BaseQModel
from ..local import LocalModelLoader
from .qwen4_exp import Qwen4ExpQModel


# ``Qwen/Qwen4-35B-A3B-1118 config.json`` -> ``text_config``.
QWEN4_35B_TEXT_CONFIG: dict[str, Any] = {
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "output_gate_type": "sigmoid",
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "hc_count": 4,
    "hc_lowrank": 256,
    "ple_layer_ids": [2],
    "ple_embed_dim": 2048,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
}

# ``INDEXER_CONFIG`` in the leaked spec.
QWEN4_35B_INDEXER_CONFIG: dict[str, Any] = {
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_compress_ratio": 4,
    "indexer_budget": 2048,
}

# ``LAYER_PATTERN``: three Gated DeltaNet layers, then one QSA layer.
QWEN4_35B_LAYER_PATTERN: tuple[str, ...] = ("linear_attention",) * 3 + ("full_attention",)
QWEN4_35B_FULL_ATTENTION_INTERVAL = 4
QWEN4_35B_MAX_POSITION_EMBEDDINGS = 1_048_576
QWEN4_35B_VOCAB_SIZE = 248_320
QWEN4_35B_EOS_TOKEN_ID = 248_044
QWEN4_35B_PARTIAL_ROTARY_FACTOR = 0.25


def qwen4_35b_text_config(**overrides: Any):
    """Build the original experimental Qwen4-35B-A3B fixture.

    No checkpoint is required. ``overrides`` is useful for tiny synthetic
    models that keep the leaked topology (layer pattern, PLE placement, QSA
    budget, expert routing) at a smaller width.
    """

    from ..ports.native.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    kwargs = dict(QWEN4_35B_TEXT_CONFIG)
    kwargs.update(QWEN4_35B_INDEXER_CONFIG)
    kwargs["rope_parameters"] = {
        "partial_rotary_factor": QWEN4_35B_PARTIAL_ROTARY_FACTOR,
        "rope_type": "default",
    }
    kwargs["vocab_size"] = QWEN4_35B_VOCAB_SIZE
    kwargs["max_position_embeddings"] = QWEN4_35B_MAX_POSITION_EMBEDDINGS
    kwargs["eos_token_id"] = QWEN4_35B_EOS_TOKEN_ID
    kwargs["bos_token_id"] = 1
    kwargs["pad_token_id"] = 0
    kwargs.update(overrides)
    interval = int(kwargs.pop("full_attention_interval", QWEN4_35B_FULL_ATTENTION_INTERVAL))
    if "layer_types" not in overrides:
        num_hidden_layers = int(kwargs["num_hidden_layers"])
        if interval < 1:
            raise ValueError(f"full_attention_interval must be positive, got {interval}")
        if num_hidden_layers % interval:
            raise ValueError(
                f"num_hidden_layers ({num_hidden_layers}) must be divisible by full_attention_interval ({interval})"
            )
        kwargs["full_attention_interval"] = interval
    return Qwen4ExpTextConfig(**kwargs)


def _text_config_of(config: Any) -> Any:
    """Return the text sub-config of a composite checkpoint, or the config."""

    if isinstance(config, dict):
        return config.get("text_config") or config
    text_config = getattr(config, "text_config", None)
    return text_config if text_config is not None else config


def is_qwen4_35b_config(config: Any) -> bool:
    """Whether ``config`` has the leaked Qwen4-35B-A3B shape.

    Only structural fields are compared; callers can use this on a composite
    ``qwen4_exp`` config (its ``text_config``) or a standalone
    ``qwen4_exp_text`` config.
    """

    text = _text_config_of(config)
    checks = {
        **QWEN4_35B_TEXT_CONFIG,
        **QWEN4_35B_INDEXER_CONFIG,
        "max_position_embeddings": QWEN4_35B_MAX_POSITION_EMBEDDINGS,
        "vocab_size": QWEN4_35B_VOCAB_SIZE,
    }
    getter = text.get if isinstance(text, dict) else lambda key: getattr(text, key, None)
    return all(getter(key) == value for key, value in checks.items())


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
_ATTENTION_BLOCKS = {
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

    loader = _COMPOSITE_LOADER
    require_load_processor = True
    layer_modules_strict = False
    pre_lm_head_norm_module = "model.language_model.hyper_connection_mixer"
    rotary_embedding = "model.language_model.rotary_emb"
    out_of_model_tensors = {"prefixes": ["mtp"]}
    hf_conversion_model_type_alias = "qwen3_5_text"

    module_tree = [
        "model", "language_model", "layers", "#",
        {
            **_ATTENTION_BLOCKS,
            "mlp": ("gate_proj:0", "up_proj:0", "down_proj:1"),
        },
    ]


class Qwen4TextQModel(Qwen4QModel):
    """Released dense Qwen4 text decoder."""

    loader = _TEXT_LOADER
    require_load_processor = False
    pre_lm_head_norm_module = "model.hyper_connection_mixer"
    rotary_embedding = "model.rotary_emb"
    module_tree = ["model", "layers", "#", Qwen4QModel.module_tree[-1]]


class Qwen4MoeQModel(_PlainQwen4AWQ, Qwen4ExpQModel):
    """Released Qwen4 MoE with its vision tower and layer-local PLE."""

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
            **_ATTENTION_BLOCKS,
            "mlp:moe": _EXPERIMENTAL_BLOCKS["mlp:moe"],
        },
    ]


class Qwen4MoeTextQModel(Qwen4MoeQModel):
    """Released Qwen4 MoE text decoder."""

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
    "QWEN4_35B_FULL_ATTENTION_INTERVAL",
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
