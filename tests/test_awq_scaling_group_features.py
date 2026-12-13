# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ fold neutrality for config features that change the fold graph.

``test_awq_scaling_groups.py`` builds every family from its default config.
Some families own a different module set, or read a different producer, only
when a config feature is enabled:

* Gemma 3n/4 KV sharing (``num_kv_shared_layers``/``kv_sharing_modes``) removes
  ``k_proj``/``v_proj`` from the consumer layers.
* Gemma 4 ``attention_k_eq_v`` removes ``v_proj`` from full-attention layers.
* Gemma 4 ``enable_moe_block`` adds a routed expert branch whose input norm is
  ``pre_feedforward_layernorm_2``, not the dense MLP's
  ``pre_feedforward_layernorm``.
* ``layer_types`` switches a decoder layer between attention, linear-attention,
  convolution, Mamba, and MLP block shapes.
* MoE switches (``num_experts``/``num_local_experts``, dense-prefix counts,
  ``mlp_layer_types``/``mlp_only_layers``/``decoder_sparse_step``) add or
  remove routed/shared expert branches.
* ``use_parallel_residual``/``parallel_attn``/``new_decoder_architecture``,
  ``do_layer_norm_before``, ``use_sandwich_norm``, and ``qk_layernorm``/
  ``use_qk_norm`` change the residual/norm order or add attention norms.
* ``add_cross_attention`` adds a cross-attention block (decoder-only models
  that support it).

Each case here builds the same tiny fixture as the base invariant with one
feature enabled, folds a random scale with ``apply_scale``, and requires the
full-model logits to stay unchanged. A failure means AWQ would write a
checkpoint with a scale that does not preserve the layer output.

Feature variants that cannot be built as a tiny CPU fixture are recorded in
``UNBUILDABLE_FEATURE_VARIANTS`` rather than dropped silently.
"""

import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels
from test_awq_scaling_groups import (
    MODEL_MAP,
    _features,
    _foldable_groups,
    _observed_features,
    _tiny_config,
    _tiny_model,
    _vocab_size,
    _worst_relative_change,
)
from torch import nn
from transformers import AutoModelForCausalLM

from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.quantization.awq.utils.module import get_op_name


_TOLERANCE = 1e-5

# A two-attention-type KV-sharing layout: layers 0/1 produce sliding/full K/V,
# layers 2/3 reuse them. The last layer is full attention, as both configs
# require. ``global_head_dim`` is shrunk so a full-attention layer's
# ``o_proj`` width matches ``hidden_size``; otherwise the width guard alone
# would hide the fold-graph defect.
_KV_SHARING = {
    "num_hidden_layers": 4,
    "num_kv_shared_layers": 2,
    "layer_types": [
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
    ],
    "global_head_dim": 8,
    "vocab_size_per_layer_input": 128,
    "hidden_size_per_layer_input": 32,
}

_GEMMA_MISC = {
    "global_head_dim": 8,
    "vocab_size_per_layer_input": 128,
    "hidden_size_per_layer_input": 32,
}

_GEMMA_LAYER_TYPES = dict(
    _GEMMA_MISC,
    layer_types=["sliding_attention", "full_attention"],
)


@pytest.fixture(autouse=True)
def _pin_eager_torch_ssm_kernels():
    """Run CPU forwards on the Torch SSM/DeltaNet reference (see the base module)."""

    with eager_torch_ssm_kernels():
        yield


_DECODER_CONFIG_ATTR = {
    # Composite (text + vision) checkpoints keep the decoder under a nested
    # config. ``agnes`` and ``internvl_chat`` use the same layout.
    "agnes": "text_config",
    "gemma3n": "text_config",
    "gemma4": "text_config",
    "gemma4_unified": "text_config",
    "internvl_chat": "llm_config",
}


def _decoder_config(config, family):
    attr = _DECODER_CONFIG_ATTR.get(family)
    return getattr(config, attr) if attr else config


def _shrink_gemma3n(config):
    """Make the composite Gemma 3n checkpoint small enough for a CPU invariant.

    Its default text stack has 35 layers and its vision tower is a 300M
    MobileNet. Both are shrunk here; the decoder layout and the KV-sharing
    split are what the fold invariant needs.
    """

    text = config.text_config
    for key, value in (
        ("num_hidden_layers", 2),
        ("hidden_size", 32),
        ("intermediate_size", [64, 64]),
        ("num_attention_heads", 4),
        ("num_key_value_heads", 2),
        ("head_dim", 8),
        ("vocab_size", 128),
        ("vocab_size_per_layer_input", 128),
        ("hidden_size_per_layer_input", 32),
        ("layer_types", ["sliding_attention", "sliding_attention"]),
        ("num_kv_shared_layers", 1),
        ("activation_sparsity_pattern", [0.0, 0.0]),
        ("laurel_rank", 8),
    ):
        setattr(text, key, value)

    vision = getattr(config, "vision_config", None)
    if vision is not None:
        vision.hidden_size = 16
        # The default ``mobilenetv5_300m_enc`` is ~294M parameters on its own.
        vision.architecture = "mobilenetv3_small_100"

    audio = getattr(config, "audio_config", None)
    if audio is not None:
        for key, value in (
            ("hidden_size", 16),
            ("conf_num_hidden_layers", 1),
            ("conf_num_attention_heads", 2),
            ("conf_attention_chunk_size", 2),
            ("conf_attention_context_left", 2),
            ("sscp_conv_channel_size", (16, 8)),
            ("input_feat_size", 8),
        ):
            setattr(audio, key, value)


def _feature_config(family, overrides):
    """Build ``family``'s tiny config with ``overrides`` applied to its decoder."""

    config = _tiny_config(family)
    if family == "deepseek_v2":
        from gptqmodel.models.ports.deepseek_v2.configuration_deepseek_v2 import DeepseekV2Config

        # The local config uses None for an absent shared expert.
        config = DeepseekV2Config.from_framework_config(config)
    if family == "gemma3n":
        _shrink_gemma3n(config)
    decoder = _decoder_config(config, family)
    try:
        decoder.allow_global_per_layer_attribute_access = True
    except Exception:  # noqa: BLE001 - older configs have no heterogeneity guard
        pass
    for key, value in overrides.items():
        setattr(decoder, key, value)
    if family.startswith("gemma4") and "layer_types" in overrides:
        # Gemma 4 derives per-layer full-attention head dimensions at config
        # construction time. Rebuild the map so a changed ``layer_types`` or
        # ``global_head_dim`` reaches the modules instead of leaving the
        # default 512-wide full-attention head.
        head_dim = overrides.get("global_head_dim", 8)
        decoder.per_layer_config = {
            index: {"head_dim": head_dim}
            for index, layer_type in enumerate(overrides["layer_types"])
            if layer_type == "full_attention"
        }
    if family in {"gemma3n", "gemma3n_text"} and "num_hidden_layers" in overrides:
        # Gemma 3n keeps several per-layer lists. Growing the decoder without
        # growing them indexes past the end of the list at construction time.
        for attr in ("intermediate_size", "activation_sparsity_pattern"):
            value = getattr(decoder, attr, None)
            if isinstance(value, int):
                setattr(decoder, attr, [value] * overrides["num_hidden_layers"])
            elif isinstance(value, (list, tuple)):
                expanded = list(value)[: overrides["num_hidden_layers"]]
                while len(expanded) < overrides["num_hidden_layers"]:
                    expanded.append(expanded[-1])
                setattr(decoder, attr, expanded)
    return config


def _tiny_model_from_config(family, config):
    """``_tiny_model`` with an explicit (feature-enabled) config."""

    qmodel_cls = MODEL_MAP[family]
    torch.manual_seed(0)
    if family in {
        "agnes",
        "exaone",
        "gpt_pangu",
        "grinmoe",
        "hymba",
        "instella",
        "internlm2",
        "internvl_chat",
        "k2_horizon",
    }:
        hf_model = qmodel_cls.loader.from_config(config).eval()
    else:
        hf_model = AutoModelForCausalLM.from_config(config, trust_remote_code=True).eval()
    try:
        from gptqmodel.models.loader import _convert_model_with_defuser

        _convert_model_with_defuser(qmodel_cls, hf_model, cleanup_original=False)
    except Exception:  # noqa: BLE001 - defuser is optional for dense families
        pass
    qmodel = qmodel_cls.__new__(qmodel_cls)
    nn.Module.__init__(qmodel)
    qmodel.__dict__["model"] = hf_model
    tree = qmodel_cls._resolve_effective_module_tree(hf_model, None)
    qmodel.__dict__["effective_module_tree"] = tree
    qmodel.__dict__["module_tree"] = tree
    layer_paths = qmodel_cls.extract_layers_node()
    if isinstance(layer_paths, str):
        layer_paths = [layer_paths]
    layers = hf_model.get_submodule(layer_paths[0])
    return hf_model, qmodel, list(layers), tree


def _assert_feature_is_neutral(family, overrides, *, expect_plain=False):
    if family == "gemma3n":
        pytest.importorskip("timm", reason="Gemma 3n's vision tower needs timm")
    hf_model, qmodel, layers, tree = _tiny_model(
        family, _feature_config(family, overrides), local=True,
    )
    plan = ModulePlan.from_tree(tree)
    ids = torch.randint(0, _vocab_size(hf_model.config), (1, 8))
    worst = 0.0
    saw_group = False
    for layer in layers:
        features = _observed_features(hf_model, layer, plan, ids)
        nodes = qmodel.awq_get_modules_for_scaling(layer, features, {})
        groups = _foldable_groups(layer, nodes)
        if not groups:
            continue
        saw_group = True
        worst = max(worst, _worst_relative_change(hf_model, ids, layer, groups))

    if expect_plain:
        assert not saw_group, f"{family}: expected plain quantization for this feature variant"
        return
    assert saw_group, f"{family}: no AWQ scaling groups were built for this feature variant"
    assert worst < _TOLERANCE, (
        f"{family}: feature-enabled AWQ scaling changed the layer output by {worst:.3e}"
    )


# (id, family, config overrides, expected plain quantization)
FEATURE_CASES = [
    # --- KV sharing / attention projections that do not exist ---
    ("gemma4_text", "kv-sharing", _KV_SHARING, False),
    ("gemma4", "kv-sharing", _KV_SHARING, False),
    ("gemma4_unified", "kv-sharing", _KV_SHARING, False),
    ("gemma4_unified_text", "kv-sharing", _KV_SHARING, False),
    ("gemma3n_text", "kv-sharing", {
        "num_hidden_layers": 2,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "num_kv_shared_layers": 1,
        "vocab_size_per_layer_input": 128,
        "hidden_size_per_layer_input": 32,
    }, False),
    ("gemma3n", "kv-sharing", {
        "num_hidden_layers": 2,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "num_kv_shared_layers": 1,
    }, False),
    ("gemma3n_text", "mixed-kv-sharing", {
        "num_hidden_layers": 4,
        "layer_types": [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
        "num_kv_shared_layers": 2,
        "vocab_size_per_layer_input": 128,
        "hidden_size_per_layer_input": 32,
    }, False),
    ("gemma3n", "mixed-kv-sharing", {
        "num_hidden_layers": 4,
        "layer_types": [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
        "num_kv_shared_layers": 2,
    }, False),
    ("gemma4_text", "attention-k-eq-v", dict(_GEMMA_LAYER_TYPES, attention_k_eq_v=True), False),
    ("gemma4", "attention-k-eq-v", dict(_GEMMA_LAYER_TYPES, attention_k_eq_v=True), False),
    ("gemma4_unified_text", "attention-k-eq-v", dict(_GEMMA_LAYER_TYPES, attention_k_eq_v=True), False),
    ("gemma4_unified", "attention-k-eq-v", dict(_GEMMA_LAYER_TYPES, attention_k_eq_v=True), False),
    # --- MoE block added beside the dense MLP ---
    ("gemma4_text", "moe-block", dict(
        _GEMMA_MISC,
        enable_moe_block=True,
        num_experts=4,
        moe_intermediate_size=8,
        top_k_experts=2,
    ), False),
    ("gemma4", "moe-block", dict(
        _GEMMA_LAYER_TYPES, num_kv_shared_layers=0,
        enable_moe_block=True,
        num_experts=4,
        moe_intermediate_size=8,
        top_k_experts=2,
    ), False),
    ("gemma4_text", "kv-sharing-and-moe", dict(
        _KV_SHARING,
        enable_moe_block=True,
        num_experts=4,
        moe_intermediate_size=8,
        top_k_experts=2,
    ), False),
    # --- layer_types / mixer shapes ---
    ("cohere2", "full-attention", {"layer_types": ["full_attention", "full_attention"]}, False),
    ("exaone4", "full-attention", {"layer_types": ["full_attention", "full_attention"]}, False),
    ("olmo3", "full-attention", {"layer_types": ["full_attention", "full_attention"]}, False),
    ("qwen2_moe", "sliding-attention", {
        "layer_types": ["sliding_attention", "sliding_attention"],
        "sliding_window": 4096,
    }, False),
    ("cohere2_moe", "dense-mlp", {
        "layer_types": ["full_attention", "full_attention"],
        "mlp_layer_types": ["dense", "sparse"],
    }, False),
    ("gpt_oss", "full-attention", {"layer_types": ["full_attention", "full_attention"]}, False),
    ("afmoe", "full-attention", {"layer_types": ["full_attention", "full_attention"]}, False),
    ("minimax", "linear-attention", {"layer_types": ["linear_attention", "full_attention"]}, False),
    ("lfm2_moe", "full-attention", {"layer_types": ["full_attention", "full_attention"]}, False),
    ("lfm2_moe", "all-conv", {"layer_types": ["conv", "conv"], "use_cache": False}, False),
    ("lfm3", "full-attention", {"layer_types": ["full_attention", "full_attention"]}, False),
    ("lfm3", "all-conv", {"layer_types": ["conv", "conv"], "use_cache": False}, False),
    ("lfm3", "no-sandwich-norm", {"use_sandwich_norm": False}, False),
    ("olmo_hybrid", "full-attention-first", {"layer_types": ["full_attention", "linear_attention"]}, False),
    ("olmo_hybrid", "linear-attention-first", {"layer_types": ["linear_attention", "full_attention"]}, False),
    ("agnes", "global-attention", {"layer_types": ["agnes_global_attention", "agnes_global_attention"]}, False),
    ("gpt_neo", "local-attention", {"attention_types": [[["global", "local"], 1]]}, False),
    # --- residual / norm order ---
    ("opt", "post-norm", {"do_layer_norm_before": False}, False),
    ("phi", "qk-layernorm", {"qk_layernorm": True}, False),
    ("cohere", "qk-norm", {"use_qk_norm": True}, True),
    ("stablelm", "parallel-residual", {"use_parallel_residual": True}, False),
    ("stablelm", "qk-layernorm", {"qk_layernorm": True}, True),
    ("gpt_neox", "sequential-residual", {"use_parallel_residual": False}, False),
    ("falcon", "sequential-attention", {"parallel_attn": False}, False),
    ("falcon", "new-decoder-architecture", {"new_decoder_architecture": True}, False),
    ("falcon", "single-parallel-norm", {"num_ln_in_parallel_attn": 0}, False),
    ("falcon_h1", "post-mamba-norm", {"mamba_norm_before_gate": False}, False),
    ("mpt", "qk-layernorm", {"qk_ln": True}, False),
    # GPT-2's module tree declares no cross-attention block, so the added
    # modules stay on plain quantization (GPT-2 is a plain-quantization family).
    ("gpt2", "cross-attention", {"add_cross_attention": True}, True),
    # --- MoE routing / expert counts ---
    ("deepseek_v2", "no-shared-expert", {"n_shared_experts": None}, False),
    ("deepseek_v2", "all-moe", {"first_k_dense_replace": 0}, False),
    ("deepseek_v2", "all-dense", {"first_k_dense_replace": 2}, False),
    ("qwen2_moe", "dense-second-layer", {"decoder_sparse_step": 2}, False),
    ("qwen2_moe", "all-dense", {"mlp_only_layers": [0, 1]}, False),
    ("qwen3_moe", "dense-second-layer", {"decoder_sparse_step": 2}, False),
    ("qwen3_moe", "all-dense", {"mlp_only_layers": [0, 1]}, False),
    ("qwen3_moe", "sparse-every-third-layer", {"decoder_sparse_step": 3}, False),
    ("flint", "all-dense", {"mlp_only_layers": [0, 1, 2]}, False),
    ("flint", "no-shared-expert", {"shared_expert_intermediate_size": 0}, False),
    ("flint", "all-sliding-attention", {
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention"],
        "sliding_window": 512,
    }, False),
    ("laguna", "all-sparse", {"mlp_layer_types": ["sparse", "sparse", "sparse"]}, False),
    ("laguna", "no-shared-expert", {"shared_expert_intermediate_size": 0}, False),
    ("laguna", "sliding-attention", {
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention"],
        "sliding_window": 512,
    }, False),
    ("cohere2_moe", "no-shared-expert", {"num_shared_experts": 0}, False),
    ("cohere2_moe", "mixed-mlp", {"mlp_layer_types": ["sparse", "dense"]}, False),
    ("afmoe", "no-shared-expert", {"num_shared_experts": 0}, False),
    ("afmoe", "all-sliding-attention", {"layer_types": ["sliding_attention", "sliding_attention"]}, False),
    ("gpt_oss", "all-sliding-attention", {"layer_types": ["sliding_attention", "sliding_attention"]}, False),
    ("nemotron_h", "no-shared-expert", {"n_shared_experts": 0}, False),
    ("solar_open", "no-shared-expert", {"n_shared_experts": 0}, False),
    ("k2_horizon", "moe", {"num_experts": 4}, False),
    ("k2_horizon", "mova", {"mova_num_experts": 4}, False),
    ("minimax_m2", "two-experts", {"num_local_experts": 2}, False),
    ("mixtral", "two-experts", {"num_local_experts": 2}, False),
    ("olmoe", "two-experts", {"num_experts": 2}, False),
]


@pytest.mark.parametrize(
    "family,feature,overrides,expect_plain",
    FEATURE_CASES,
    ids=[f"{family}-{feature}" for family, feature, _, _ in FEATURE_CASES],
)
def test_feature_enabled_scaling_groups_preserve_decoder_layer_output(
    family, feature, overrides, expect_plain
):
    _assert_feature_is_neutral(family, overrides, expect_plain=expect_plain)


# Variants that could not be instantiated as a tiny CPU fixture. They are
# listed here (and in the PR body) instead of being silently omitted.
UNBUILDABLE_FEATURE_VARIANTS = {
    "smollm3/layer_types=sliding+full": (
        "ValueError: missing per-layer head_dim (heterogeneous per-layer config "
        "rejects a global head_dim; the default all-full layout is already covered)"
    ),
    "nemotron_h/hybrid_override_pattern": (
        "AttributeError: property 'hybrid_override_pattern' has no setter; the "
        "default ME*- fixture already covers linear-attention, MoE, full-attention "
        "and dense-MLP blocks"
    ),
    "internvl_chat/layer_types=sliding+full": (
        "TypeError: 'NoneType' object cannot be interpreted as an integer in the "
        "vision-wrapper forward; the default Qwen3 full-attention layout is covered"
    ),
    "gpt_bigcode/add_cross_attention": (
        "NotImplementedError: Cross-attention not implemented for MQA"
    ),
    "minimax_m2/num_local_experts=1": (
        "RuntimeError: selected index k out of range (top_k=2 with one expert); "
        "the two-expert variant is covered"
    ),
    "gpt_oss/num_local_experts=1": (
        "RuntimeError: selected index k out of range (top_k=2 with one expert); "
        "the default four-expert layout is covered"
    ),
    "falcon/num_ln_in_parallel_attn=2": (
        "AttributeError: 'FalconDecoderLayer' object has no attribute "
        "'input_layernorm'; the definition's module tree declares the single-norm "
        "parallel layout, and the zero-norm variant is covered"
    ),
}


def test_unbuildable_feature_variants_are_documented():
    """Keep the unbuildable list explicit instead of letting cases disappear."""

    assert UNBUILDABLE_FEATURE_VARIANTS
    assert all(reason for reason in UNBUILDABLE_FEATURE_VARIANTS.values())


@pytest.mark.parametrize(
    "family,overrides",
    [
        ("gemma4_text", _KV_SHARING),
        ("gemma4", _KV_SHARING),
        ("gemma4_unified", _KV_SHARING),
        ("gemma4_unified_text", _KV_SHARING),
        ("gemma4_text", dict(_GEMMA_LAYER_TYPES, attention_k_eq_v=True)),
        ("gemma4", dict(_GEMMA_LAYER_TYPES, attention_k_eq_v=True)),
        ("gemma4_unified", dict(_GEMMA_LAYER_TYPES, attention_k_eq_v=True)),
    ],
)
def test_attention_without_v_proj_never_folds_o_proj(family, overrides):
    """A consumer with no `v_proj` must not inherit the input norm for `o_proj`.

    ``o_proj`` reads the attention output, not the norm. The regression this
    pins is `input_layernorm -> [q_proj, o_proj]` on a KV-shared consumer or an
    ``attention_k_eq_v`` full-attention layer.
    """

    _, qmodel, layers, tree = _tiny_model_from_config(
        family, _feature_config(family, overrides)
    )
    plan = ModulePlan.from_tree(tree)
    checked = 0
    for layer in layers:
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            continue
        if getattr(attention, "is_kv_shared_layer", False) or getattr(
            attention, "use_alternative_attention", False
        ):
            checked += 1
            nodes = qmodel.awq_get_modules_for_scaling(layer, _features(layer, plan), {})
            for node in nodes:
                names = [get_op_name(layer, module) for module in node.get("layers") or []]
                assert "self_attn.o_proj" not in names, (
                    f"{family}: `{get_op_name(layer, node['prev_op'])}` folded into "
                    f"{names} even though `o_proj` does not read it"
                )
    assert checked, f"{family}: no KV-shared / k-eq-v attention layer was exercised"


def test_gemma4_moe_experts_fold_on_their_own_norm():
    """The routed experts read `pre_feedforward_layernorm_2`, not the dense norm."""

    overrides = dict(
        _GEMMA_MISC,
        enable_moe_block=True,
        num_experts=4,
        moe_intermediate_size=8,
        top_k_experts=2,
    )
    _, qmodel, layers, tree = _tiny_model_from_config(
        "gemma4_text", _feature_config("gemma4_text", overrides)
    )
    plan = ModulePlan.from_tree(tree)
    checked = 0
    for layer in layers:
        nodes = qmodel.awq_get_modules_for_scaling(layer, _features(layer, plan), {})
        for node in nodes:
            names = [get_op_name(layer, module) for module in node.get("layers") or []]
            has_dense = any(name.startswith("mlp.") for name in names)
            has_routed = any(name.startswith("experts.") for name in names)
            assert not (has_dense and has_routed), (
                f"gemma4_text: dense MLP and routed experts share one group: {names}"
            )
            source_weight = getattr(node.get("prev_op"), "weight", None)
            if has_routed and isinstance(source_weight, torch.Tensor) and source_weight.ndim == 1:
                checked += 1
                assert get_op_name(layer, node["prev_op"]) == "pre_feedforward_layernorm_2", (
                    "gemma4_text: routed experts are anchored on "
                    f"`{get_op_name(layer, node['prev_op'])}`"
                )
    assert checked, "gemma4_text: no routed-expert group was built"
