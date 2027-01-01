# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Registry-wide coverage of checkpoint-owned decoder leaves.

The existing plan contracts compare a definition with itself: they prove that
every declared spec resolves, but a Linear/Conv/expert leaf that the tree never
mentions is invisible to them. Such a leaf silently stays in the source dtype
(issue #4174). This test builds each locally constructible ``MODEL_MAP`` entry
on the ``meta`` device, runs the same Defuser conversion as the loader, and
fails when a decoder leaf is neither declared by ``module_tree`` nor covered by
an explicit ``:!``/``:?`` exclusion (on the leaf or one of its ancestors).

Three-dimensional expert parameters are part of the leaf inventory. The
pre-existing runtime warning only inspects ``nn.Linear``/``nn.Conv1d``/
``nn.Conv2d``, which is exactly how Gemma-4 MoE's ``Gemma4TextExperts``
parameter stayed undeclared and unquantized without a warning.

Each config is read through the definition's own ``loader.load_config`` from a
minimal ``config.json`` (``model_type`` plus the released geometry fields a
default config lacks), so it goes through the same package-selected config
dispatch as ``GPTQModel.load``. A type that cannot be built fails the test;
nothing is turned into a skip (issue #6553).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import transformers
from torch import nn
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from gptqmodel.models._const import SUPPORTS_MODULE_TYPES
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.kimi_linear import (
    KimiLinearNativeQModel,
    is_kimi_k3_config,
)
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.local import LocalModelLoader
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.utils.model import get_layers_with_prefixes
from gptqmodel_torch.attention_keys import attn_checkpoint_key_candidates
from gptqmodel_torch.checkpoint_keys import (
    canonicalize_checkpoint_key,
    checkpoint_leaf_candidates,
    moe_router_checkpoint_candidates,
)


# Model types whose default config is dispatched by ``auto.py`` to a definition
# other than their ``MODEL_MAP`` entry (a plain ``kimi_linear`` config has no
# AttnRes fields, so it selects ``KimiLinearNativeQModel``; see ``_definition_for``).
_DEFAULT_CONFIG_DEFINITIONS = {"kimi_linear": KimiLinearNativeQModel}


# Released-checkpoint geometry that the config class's defaults leave unset or
# inconsistent. Each payload is merged into a minimal ``config.json`` and read by
# the definition's own loader, exactly like a checkpoint on disk. Values mirror
# the released configs; layer counts are kept small and include every layer kind.
_HYBRID_CONV_LAYERS = ["conv", "full_attention", "conv", "full_attention"]
_ROPE_DEFAULT = {"rope_type": "default", "rope_theta": 10000.0}
_TESTS = Path(__file__).resolve().parents[1]
CONFIG_PAYLOADS = {
    "xlnet": {"attn_type": "uni"},
    "reformer": {"is_decoder": True, "local_num_chunks_after": 0, "lsh_num_chunks_after": 0},
    "xlm": {"causal": True},
    **{family: {"architectures": [arch]} for family, arch in json.loads(
        (Path(__file__).parent / "fixtures" / "standalone_decoder_architectures.json").read_text()
    ).items()},
    **{family: {"is_decoder": True, "add_cross_attention": True} for family in (
        "megatron-bert", "roberta-prelayernorm", "xlm-roberta-xl", "rembert", "roc_bert", "xmod",
        "bert", "bert-generation", "camembert", "data2vec-text", "electra", "ernie", "roberta", "roformer", "xlm-roberta",
    )},
    "big_bird": {"is_decoder": True, "attention_type": "original_full", "add_cross_attention": True},
    # Per-layer-type RoPE (NoPE on full-attention layers), as in North-Micro.
    "cohere_compass": {
        "text_config": {
            "num_hidden_layers": 4,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "rope_parameters": {"full_attention": None, "sliding_attention": dict(_ROPE_DEFAULT)},
        }
    },
    "dbrx": {
        "n_layers": 2,
        "attn_config": {"rope_theta": 500000.0, "kv_n_heads": 8, "clip_qkv": 8.0},
        "ffn_config": {"moe_num_experts": 4, "moe_top_k": 2, "ffn_hidden_size": 1024},
    },
    "deepseek_ocr2": {
        "text_config": {
            "num_hidden_layers": 3,
            "first_k_dense_replace": 1,
            "num_experts_per_tok": 6,
            "mlp_layer_types": ["dense", "sparse", "sparse"],
        }
    },
    "step3p5": {
        "num_hidden_layers": 4,
        "layer_types": [
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        "sliding_window": 512,
        "moe_layers_enum": "1,2,3",
    },
    "step5": {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_nextn_predict_layers": 0,
        "num_attention_heads": 4,
        "num_attention_groups": 2,
        "head_dim": 8,
        "moe_num_experts": 3,
        "moe_top_k": 2,
        "moe_intermediate_size": 16,
        "share_expert_dim": 16,
        "max_position_embeddings": 128,
        "sliding_window": 4,
        "layer_types": [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
        "moe_layer_list": [2, 3],
        "moe_layers_enum": "2,3",
        "rope_theta": 10000.0,
        "partial_rotary_factors": 1.0,
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 2.0,
            "original_max_position_embeddings": 64,
            "low_freq_factor": 1.0,
            "high_freq_factor": 8.0,
        },
        "yarn_only_types": ["full_attention"],
        "swiglu_limits": 7.0,
        "swiglu_limits_shared": 7.0,
        "sparse_config": {
            "enabled": True,
            "proxy_dim": 16,
            "sparse_indexer_rope_dim": 8,
            "sparse_indexer_num_heads": 2,
            "sparse_indexer_num_k_heads": 1,
            "num_provider_groups": 2,
            "topk": 2,
            "region_block_size": 8,
            "apply_to_layer_types": ["full_attention"],
        },
    },
    "step5_vl": {
        "text_config": {
            "model_type": "step5",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_nextn_predict_layers": 0,
            "num_attention_heads": 4,
            "num_attention_groups": 2,
            "head_dim": 8,
            "moe_num_experts": 3,
            "moe_top_k": 2,
            "moe_intermediate_size": 16,
            "share_expert_dim": 16,
            "max_position_embeddings": 128,
            "sliding_window": 4,
            "layer_types": [
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
            "moe_layer_list": [2, 3],
            "moe_layers_enum": "2,3",
            "rope_theta": 10000.0,
            "partial_rotary_factors": 1.0,
            "swiglu_limits": 7.0,
            "swiglu_limits_shared": 7.0,
            "sparse_config": {
                "enabled": True,
                "proxy_dim": 16,
                "sparse_indexer_rope_dim": 8,
                "sparse_indexer_num_heads": 2,
                "sparse_indexer_num_k_heads": 1,
                "num_provider_groups": 2,
                "topk": 2,
                "region_block_size": 8,
                "apply_to_layer_types": ["full_attention"],
            },
        },
        "vision_config": {
            "width": 16,
            "layers": 1,
            "heads": 2,
            "num_channels": 3,
            "image_size": 16,
            "patch_size": 4,
            "mlp_ratio": 2.0,
            "use_cls_token": False,
            "use_ln_pre": True,
            "use_ln_post": False,
            "use_abs_posemb": True,
            "use_rope2d": True,
            "ls_init_value": 0.1,
        },
        "image_token_id": 60,
        "image_token_len": 4,
        "patch_token_len": 1,
        "projector_bias": False,
        "vision_select_layer": -1,
    },
    "diffusion_gemma": {
        "text_config": {"num_hidden_layers": 4, "num_experts": 8, "top_k_experts": 2, "moe_intermediate_size": 256}
    },
    "dots1": {
        "num_hidden_layers": 3,
        "first_k_dense_replace": 1,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
    },
    "hunyuan_v1_dense": {"num_hidden_layers": 2, "head_dim": 128},
    "hunyuan_v1_moe": {"num_hidden_layers": 2, "head_dim": 128, "num_experts": 8, "moe_topk": 2},
    "hunyuan_vl": {"text_config": {"num_hidden_layers": 2, "head_dim": 128}},
    # LFM2 defaults to all-attention layers; released checkpoints interleave
    # short-conv layers, whose leaves must be covered too.
    "lfm2": {"num_hidden_layers": 4, "layer_types": _HYBRID_CONV_LAYERS},
    "lfm2_moe": {"num_hidden_layers": 4, "num_dense_layers": 1, "layer_types": _HYBRID_CONV_LAYERS},
    "lfm2_vl": {"text_config": {"num_hidden_layers": 4, "layer_types": _HYBRID_CONV_LAYERS}},
    "qwen3_omni_moe": {
        "thinker_config": {"text_config": {"num_hidden_layers": 2}},
        "talker_config": {
            "spatial_merge_size": 2,
            "text_config": {"num_hidden_layers": 1, "shared_expert_intermediate_size": 768},
        },
    },
    # These ports validate the released layout, so a bare `model_type` config is
    # rejected. Use the checkpoint config their own port tests load.
    **{model_type: json.loads((_TESTS / "fixtures" / path / "config.json").read_text()) for model_type, path in (
        ("granite4_vision", "ports/granite4_vision"),
        ("sam", "ports/sam"),
        ("sam_hq", "ports/sam_hq"),
        ("sam2_video", "ports/sam2_video"),
        ("sam2_vision_model", "ports/sam2_vision_model"),
        ("step3p7", "cleanroom/step3p7"),
        ("seggpt", "ports/seggpt"),
        ("vitmatte", "ports/vitmatte"),
        ("vitpose", "ports/vitpose"),
        ("xclip", "ports/xclip"),
    )},
    "instructblipvideo": {"video_token_index": 19},
}


def _auto_config(model_type, tmp_path=None):
    """Read a minimal config.json through the definition's own config loader."""
    definition = _DEFAULT_CONFIG_DEFINITIONS.get(model_type) or MODEL_MAP.get(model_type)
    loader = getattr(definition, "loader", None)
    if not isinstance(loader, LocalModelLoader):
        return transformers.AutoConfig.for_model(model_type)
    payload = {"model_type": model_type, **CONFIG_PAYLOADS.get(model_type, {})}
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as directory:
            return _load_payload(loader, Path(directory), payload)
    return _load_payload(loader, tmp_path, payload)


def _load_payload(loader, directory, payload):
    (directory / "config.json").write_text(json.dumps(payload))
    return loader.load_config(str(directory))


# Models whose default config does not exercise every declared layout branch.
# The override stays local to the config object; it never changes the tree.
def _llama4_mixed_layers(config):
    text_config = getattr(config, "text_config", config)
    text_config.num_hidden_layers = 4
    text_config.interleave_moe_layer_step = 2
    text_config.moe_layers = [0, 2]


def _gemma4_moe(config):
    text_config = getattr(config, "text_config", config)
    text_config.num_hidden_layers = 4
    text_config.enable_moe_block = True
    text_config.num_experts = 8
    text_config.top_k_experts = 2
    text_config.moe_intermediate_size = 256


def _nemotron_h_latent(config):
    # `moe_latent_size` adds `fc1_latent_proj`/`fc2_latent_proj` to every MoE
    # mixer; the default config omits that layout branch.
    config.moe_latent_size = 64


def _qwen4_exp_text_config():
    from gptqmodel.models.ports.native.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    return Qwen4ExpTextConfig(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_experts=3,
        num_experts_per_tok=2,
        max_position_embeddings=32,
        layer_types=["linear_attention", "indexed_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=2,
        hc_count=2,
        hc_lowrank=4,
        # A non-empty PLE layer set exercises `ple.*`, which is optional.
        ple_layer_ids=[1],
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=4,
        indexer_budget=8,
        indexer_compress_ratio=2,
    )


def _qwen4_exp_text(config):
    # The auto config's derived `ple_embed_dim`/cache fields are stale after
    # shrinking the model, so return a fresh tiny config instead of mutating.
    return _qwen4_exp_text_config()


def _qwen4_exp(config):
    from gptqmodel.models.ports.native.qwen4_exp.configuration_qwen4_exp import (
        Qwen4ExpConfig,
        Qwen4ExpVisionConfig,
    )

    # The outer auto config has no default `text_config`/`vision_config`.
    return Qwen4ExpConfig(
        text_config=_qwen4_exp_text_config(),
        vision_config=Qwen4ExpVisionConfig(
            depth=1,
            hidden_size=16,
            num_heads=2,
            intermediate_size=16,
        ),
    )


CONFIG_OVERRIDES = {
    "gemma4": _gemma4_moe,
    "gemma4_text": _gemma4_moe,
    "llama4": _llama4_mixed_layers,
    "llama4_text": _llama4_mixed_layers,
    "nemotron_h": _nemotron_h_latent,
    "qwen4_exp": _qwen4_exp,
    "qwen4_exp_text": _qwen4_exp_text,
}

# Explicit, reviewed exemptions. Each entry must name the reason and the
# tracking location; never add a model merely to make the sweep green.
KNOWN_UNDECLARED = {
    "mllama": "cross-attention intentionally stays in the source dtype (issue #4174 known TODO)",
    "mllama_text_model": "cross-attention intentionally stays in the source dtype (issue #4174 known TODO)",
    "unlimited_ocr": "no decoder layers resolve; definition is owned outside issue #4174",
}

# Single leaves that stay in the source dtype without a module_tree tag. Unlike
# KNOWN_UNDECLARED, the rest of the model is still checked, and an entry that is
# no longer undeclared fails, so the list can only shrink.
_LFM2_SHORT_CONV = (
    "depthwise short-conv kernel stays in the source dtype; tagging it changes the "
    "pinned AWQ plan, so it waits for a post-7.14 definition change (issue #6553)"
)
KNOWN_UNDECLARED_LEAVES = {
    "lfm2": {"conv.conv": _LFM2_SHORT_CONV},
    "lfm2_moe": {"conv.conv": _LFM2_SHORT_CONV},
    "lfm2_vl": {"conv.conv": _LFM2_SHORT_CONV},
}

def _definition_for(model_type, config):
    definition = MODEL_MAP[model_type]
    if model_type == "kimi_linear" and not is_kimi_k3_config(config):
        return KimiLinearNativeQModel
    return definition


def _build_meta_model(model_type, tmp_path=None):
    config = _auto_config(model_type, tmp_path)
    override = CONFIG_OVERRIDES.get(model_type)
    if override is not None:
        replacement = override(config)
        if replacement is not None:
            config = replacement

    definition = _definition_for(model_type, config)
    with torch.device("meta"):
        model = definition.loader.build(config)

    _convert_model_with_defuser(definition, model, cleanup_original=False)
    layers, _ = get_layers_with_prefixes(model, definition.extract_layers_node())
    return definition, config, layers or []


def _is_expert_owner(path: str, module: nn.Module) -> bool:
    """Return whether ``module`` directly owns a routed/shared expert tensor."""

    if "expert" not in path.lower() and "expert" not in type(module).__name__.lower():
        return False
    return any(param.dim() >= 2 for param in module.parameters(recurse=False))


def _is_fused_expert_parameter(path: str, module: nn.Module) -> bool:
    """Catch a 3-D fused expert tensor even when the module name is generic."""

    if "expert" in path.lower() or "expert" in type(module).__name__.lower():
        return False
    expert_names = {
        "gate_up_proj", "down_proj", "up_proj", "gate_proj", "w1", "w2", "w3",
        "gate_up", "down", "up", "gate",
    }
    return any(
        param.dim() >= 3 and name.rsplit(".", 1)[-1] in expert_names
        for name, param in module.named_parameters(recurse=False)
    )


def _leaf_paths(layer: nn.Module):
    for name, module in layer.named_modules():
        if not name:
            continue
        if isinstance(module, tuple(SUPPORTS_MODULE_TYPES)):
            yield name
            continue
        if _is_expert_owner(name, module) or _is_fused_expert_parameter(name, module):
            yield name


def _declared(plan: ModulePlan, path: str) -> bool:
    """Return whether ``path`` is declared, including a tagged ancestor subtree."""

    candidates = {path, canonicalize_checkpoint_key(path)}
    for candidate in tuple(candidates):
        candidates.update(_attn_container_variants(candidate))
    for resolve in (attn_checkpoint_key_candidates, checkpoint_leaf_candidates,
                    moe_router_checkpoint_candidates):
        for candidate in tuple(candidates):
            candidates.update(resolve(candidate))
    for candidate in candidates:
        if plan.find(candidate) is not None:
            return True
        parts = candidate.split(".")
        for end in range(len(parts) - 1, 0, -1):
            spec = plan.find(".".join(parts[:end]))
            if spec is not None and any(flag in {"!", "?"} for flag in spec.flags):
                return True
    return False


def _attn_container_variants(path: str):
    """Return the same path under every documented attention container."""

    containers = ("attention", "attn", "self_attention", "self_attn")
    parts = path.split(".")
    for index, part in enumerate(parts):
        if part not in containers:
            continue
        return {
            ".".join((*parts[:index], alias, *parts[index + 1 :]))
            for alias in containers
            if alias != part
        }
    return set()


def _undeclared_leaves(definition, layers):
    plan = ModulePlan.from_tree(definition.module_tree)
    undeclared = {}
    for layer in layers:
        for path in _leaf_paths(layer):
            if not _declared(plan, path):
                undeclared[path] = undeclared.get(path, 0) + 1
    return undeclared


@pytest.mark.parametrize("model_type", sorted(set(MODEL_MAP) & set(CONFIG_MAPPING)))
def test_every_decoder_leaf_is_declared_or_explicitly_excluded(model_type, tmp_path):
    # A construction failure is a test failure: a blanket skip here hid 29
    # model types from this check (issue #6553).
    definition, _, layers = _build_meta_model(model_type, tmp_path)

    if not layers:
        reason = KNOWN_UNDECLARED.get(model_type)
        if reason is not None:
            pytest.xfail(f"{model_type}: {reason}")
        pytest.fail(
            f"{model_type}: {definition.__name__} declares "
            f"{definition.extract_layers_node()} but no decoder layers resolved"
        )

    undeclared = _undeclared_leaves(definition, layers)
    allowed = KNOWN_UNDECLARED_LEAVES.get(model_type, {})
    stale = sorted(set(allowed) - set(undeclared))
    assert not stale, f"{model_type}: remove KNOWN_UNDECLARED_LEAVES entries that are now declared: {stale}"
    undeclared = {path: count for path, count in undeclared.items() if path not in allowed}
    if not undeclared:
        return

    summary = ", ".join(
        f"{path} ({count} layer(s))" for path, count in sorted(undeclared.items())[:10]
    )
    reason = KNOWN_UNDECLARED.get(model_type)
    if reason is not None:
        pytest.xfail(f"{model_type}: {reason}: {summary}")
    pytest.fail(
        f"{model_type}: {len(undeclared)} decoder leaf(s) are neither declared "
        f"nor tagged :!/:? and stay in the source dtype: {summary}"
    )


@pytest.mark.parametrize("backbone", ["llama", "qwen2", "qwen3_5_text", "qwen3_5", "qwen3_5_moe", "gemma4_text", "gemma4"])
def test_jev_decoder_plan_owns_backbone_leaves(backbone):
    from gptqmodel.models.ports.jev import JevConfig

    composite = backbone in {"qwen3_5", "qwen3_5_moe", "gemma4"}
    routed = backbone in {"qwen3_5_moe", "gemma4_text", "gemma4"}
    text = {
        "num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 128,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
    }
    if backbone.startswith("qwen3"):
        text["layer_types"] = ["linear_attention", "full_attention"]
    if backbone.startswith("gemma"):
        text.update(layer_types=["sliding_attention", "full_attention"], hidden_size_per_layer_input=0,
                    num_kv_shared_layers=0, num_global_key_value_heads=2, enable_moe_block=True, top_k_experts=2)
    if routed:
        text.update(num_experts=4, moe_intermediate_size=16, num_experts_per_tok=2)
    config = JevConfig(text_config={"model_type": backbone, **({"text_config": text} if composite else text)})
    definition = MODEL_MAP["jev"]
    with torch.device("meta"):
        model = definition.loader.build(config)
    _convert_model_with_defuser(definition, model, cleanup_original=False)
    quantize_config = SimpleNamespace(method="gptq", dynamic=None)
    tree = definition._resolve_effective_module_tree(model, quantize_config)
    plan = ModulePlan.from_tree(tree)
    with definition._module_tree_context(tree):
        roots = definition.extract_layers_node()
        assert roots == ["model.language_model.layers" if composite else "model.layers"]
        planned = {name for block in definition.simple_layer_modules(config, quantize_config) for name in block}
    layers, _ = get_layers_with_prefixes(model, roots)
    assert len(layers) == 2
    assert definition.get_num_experts(config) == (4 if routed else 0)
    for layer in layers:
        leaves = set(_leaf_paths(layer))
        assert not {name for name in leaves if not _declared(plan, name)}
        if routed:
            prefix = "mlp.experts" if backbone == "qwen3_5_moe" else "experts"
            expected = {f"{prefix}.{i}.{proj}" for i in range(4) for proj in ("gate", "up", "down")}
            assert expected <= leaves & planned
