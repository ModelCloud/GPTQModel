# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
"""Verify shared-input plans against real (tiny, CPU) model forwards.

Each case builds a down-scaled HF model from config, runs a forward pass with input hooks on
every quantizable module of every decoder layer, and asserts the plan derived from the model
definition matches the activations actually observed.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import transformers
from eager_ssm_kernels import eager_torch_ssm_kernels as _eager_torch_mamba_kernels

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.configuration import ModelingConfig
from gptqmodel.models.ports.interns1.configuration_interns1 import InternS1Config
from gptqmodel.models.ports.internvl_chat.configuration_internvl_chat import InternVLChatConfig
from gptqmodel.models.ports.native.auto import CONFIG_MAPPING
from gptqmodel.models.ports.spark2_5.configuration_spark import Spark2_5Config
from gptqmodel.models.ports.spark2_5.modeling_spark import Spark2_5ForCausalLM
from gptqmodel.models.shared_input import build_shared_input_plan, probe_shared_inputs
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key, canonicalize_moe_router
from gptqmodel_torch.defusing import convert_model


QC = SimpleNamespace(dynamic=None)
VOCAB = 64

_DENSE = {
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "vocab_size": VOCAB,
}


def _cfg(name, **overrides):
    kwargs = dict(_DENSE)
    kwargs.update(overrides)
    return getattr(transformers, name)(**kwargs)


def _vendored_cfg(module, name, **overrides):
    """Build the vendored config whose runtime the definition describes."""

    import importlib

    kwargs = dict(_DENSE)
    kwargs.update(overrides)
    return getattr(importlib.import_module(module), name)(**kwargs)


def _linear_attn_cfg(name):
    return getattr(transformers, name)(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=2,
        num_experts_per_tok=2,
        vocab_size=VOCAB,
    )


def _gptj_cfg():
    return transformers.GPTJConfig(
        vocab_size=VOCAB,
        n_positions=32,
        n_embd=32,
        n_layer=2,
        n_head=2,
        n_inner=48,
        rotary_dim=8,
    )


def _jamba_cfg():
    return transformers.JambaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        attn_layer_offset=1,
        attn_layer_period=2,
        expert_layer_offset=1,
        expert_layer_period=2,
        num_experts=2,
        num_experts_per_tok=2,
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_expand=2,
        max_position_embeddings=32,
    )


def _spark_cfg():
    # Use the pinned release config through the package-owned class, then shrink it.
    cfg = Spark2_5Config.from_pretrained(
        Path(__file__).resolve().parents[1] / "fixtures/ports/spark2_5/fixtures"
    )
    cfg.vocab_size = VOCAB
    cfg.hidden_size = 32
    cfg.intermediate_size = 48
    cfg.num_hidden_layers = 2
    cfg.num_attention_heads = 2
    cfg.num_key_value_heads = 1
    cfg.head_dim = 16
    cfg.max_position_embeddings = 32
    cfg.sliding_window = 4
    cfg.layer_types = ["full_attention", "sliding_attention"]
    cfg.pad_token_id = 0
    return cfg


# name -> (config factory, expected shared (leader, follower) pairs that must be verified in layer 0)
_DENSE_PAIRS = [
    ("self_attn.q", "self_attn.k"),
    ("self_attn.q", "self_attn.v"),
    ("mlp.gate", "mlp.up"),
]

CASES = {
    "llama": (
        lambda: _cfg("LlamaConfig"),
        _DENSE_PAIRS,
    ),
    "qwen2": (lambda: _cfg("Qwen2Config"), _DENSE_PAIRS),
    "spark2_5": (_spark_cfg, [("mlp.gate_proj", "mlp.up_proj")]),
    "qwen3": (lambda: _cfg("Qwen3Config"), _DENSE_PAIRS),
    "mistral": (lambda: _cfg("MistralConfig"), _DENSE_PAIRS),
    "gemma": (lambda: _cfg("GemmaConfig", head_dim=16), _DENSE_PAIRS),
    "granite": (lambda: _cfg("GraniteConfig"), _DENSE_PAIRS),
    "olmo2": (lambda: _cfg("Olmo2Config"), _DENSE_PAIRS),
    "stablelm": (lambda: _cfg("StableLmConfig"), _DENSE_PAIRS),
    "cohere": (lambda: _cfg("CohereConfig"), _DENSE_PAIRS),
    "cohere2": (lambda: _cfg("Cohere2Config", sliding_window=4), _DENSE_PAIRS),
    "gemma2": (lambda: _cfg("Gemma2Config", head_dim=16), _DENSE_PAIRS),
    "gemma3_text": (lambda: _cfg("Gemma3TextConfig", head_dim=16), _DENSE_PAIRS),
    "phi3": (
        lambda: _vendored_cfg(
            "gptqmodel.models.ports.native.phi3.configuration_phi3",
            "Phi3Config",
            pad_token_id=0,
            eos_token_id=1,
            bos_token_id=2,
        ),
        [],
    ),
    "qwen3_moe": (
        lambda: _cfg(
            "Qwen3MoeConfig", num_experts=2, num_experts_per_tok=2, moe_intermediate_size=16, decoder_sparse_step=1
        ),
        [("mlp.experts.0.gate", "mlp.experts.0.up"), ("mlp.experts.1.gate", "mlp.experts.1.up")],
    ),
    "qwen2_moe": (
        lambda: _cfg(
            "Qwen2MoeConfig",
            num_experts=2,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            decoder_sparse_step=1,
        ),
        [("mlp.shared_expert.gate", "mlp.shared_expert.up"), ("mlp.experts.1.gate", "mlp.experts.1.up")],
    ),
    "mixtral": (
        lambda: _cfg("MixtralConfig", num_local_experts=2, num_experts_per_tok=2),
        [("mlp.experts.0.gate_proj", "mlp.experts.0.up_proj")],
    ),
    "deepseek_v3": (
        lambda: _cfg(
            "DeepseekV3Config",
            n_routed_experts=2,
            num_experts_per_tok=2,
            n_shared_experts=1,
            moe_intermediate_size=16,
            first_k_dense_replace=1,
            q_lora_rank=16,
            kv_lora_rank=16,
            qk_rope_head_dim=8,
            qk_nope_head_dim=8,
            v_head_dim=16,
            n_group=1,
            topk_group=1,
        ),
        [
            ("self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa"),
            ("mlp.gate", "mlp.up"),
            ("mlp.experts.0.gate", "mlp.experts.0.up"),
            ("mlp.shared_experts.gate", "mlp.shared_experts.up"),
        ],
    ),
    "glm4_moe": (
        lambda: _cfg(
            "Glm4MoeConfig",
            n_routed_experts=2,
            num_experts_per_tok=2,
            n_shared_experts=1,
            moe_intermediate_size=16,
            first_k_dense_replace=1,
            head_dim=16,
            n_group=1,
            topk_group=1,
        ),
        [
            ("self_attn.q", "self_attn.v"),
            ("mlp.shared_experts.gate", "mlp.shared_experts.up"),
            ("mlp.experts.0.gate", "mlp.experts.0.up"),
        ],
    ),
    "qwen3_5_moe": (
        lambda: _linear_attn_cfg("Qwen3_5MoeTextConfig"),
        [
            ("mlp.shared_expert.gate", "mlp.shared_expert.up"),
            ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
            ("self_attn.q", "self_attn.v"),
        ],
    ),
    "qwen3_5_text": (
        lambda: _linear_attn_cfg("Qwen3_5TextConfig"),
        [
            ("mlp.gate", "mlp.up"),
            ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
            ("self_attn.q", "self_attn.v"),
        ],
    ),
    "qwen3_next": (
        lambda: _linear_attn_cfg("Qwen3NextConfig"),
        [("mlp.shared_expert.gate", "mlp.shared_expert.up"), ("self_attn.q", "self_attn.v")],
    ),
    "gpt_oss": (
        lambda: _cfg(
            "GptOssConfig",
            num_local_experts=2,
            num_experts_per_tok=2,
            head_dim=16,
            sliding_window=4,
            layer_types=["sliding_attention", "full_attention"],
        ),
        [("mlp.experts.0.gate_proj", "mlp.experts.0.up_proj")],
    ),
    "llama4_text": (
        lambda: transformers.Llama4TextConfig(
            hidden_size=32,
            intermediate_size=48,
            intermediate_size_mlp=48,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=2,
            vocab_size=VOCAB,
            num_local_experts=2,
            num_experts_per_tok=2,
            head_dim=16,
        ),
        [("feed_forward.experts.0.gate_proj", "feed_forward.experts.0.up_proj")],
    ),
    "glm": (
        lambda: _vendored_cfg(
            "gptqmodel.models.ports.native.glm.configuration_glm",
            "GlmConfig",
            pad_token_id=0,
            eos_token_id=1,
            bos_token_id=2,
        ),
        _DENSE_PAIRS,
    ),
    "exaone4": (lambda: _cfg("Exaone4Config"), _DENSE_PAIRS),
    "hunyuan_v1_dense": (lambda: _cfg("HunYuanDenseV1Config", head_dim=16), _DENSE_PAIRS),
    "apertus": (
        lambda: _cfg("ApertusConfig"),
        # Apertus' MLP has no gate projection.
        [("self_attn.q", "self_attn.k"), ("self_attn.q", "self_attn.v")],
    ),
    "gemma4_text": (lambda: _cfg("Gemma4TextConfig", head_dim=16), _DENSE_PAIRS),
    # Issue #4041 item 3: dense siblings that read one activation but carried
    # no `:in=` tag, so Hessian dedup was off.
    "opt": (
        lambda: _cfg("OPTConfig", ffn_dim=48),
        [
            ("self_attn.q", "self_attn.k"),
            ("self_attn.q", "self_attn.v"),
        ],
    ),
    "starcoder2": (
        lambda: _cfg("Starcoder2Config"),
        [
            ("self_attn.q", "self_attn.k"),
            ("self_attn.q", "self_attn.v"),
        ],
    ),
    "gptj": (
        _gptj_cfg,
        [
            ("attn.q", "attn.k"),
            ("attn.q", "attn.v"),
        ],
    ),
    "phi": (
        lambda: _cfg("PhiConfig"),
        [
            ("self_attn.q", "self_attn.k"),
            ("self_attn.q", "self_attn.v"),
        ],
    ),
    "jamba": (
        _jamba_cfg,
        [
            ("self_attn.q", "self_attn.k"),
            ("self_attn.q", "self_attn.v"),
            ("mlp.gate", "mlp.up"),
            ("mlp.experts.0.gate", "mlp.experts.0.up"),
            ("mlp.experts.1.gate", "mlp.experts.1.up"),
        ],
    ),
    "lfm2": (
        lambda: _cfg("Lfm2Config", layer_types=["conv", "full_attention"]),
        [
            ("self_attn.q_proj", "self_attn.k_proj"),
            ("self_attn.q_proj", "self_attn.v_proj"),
            ("mlp.w1", "mlp.w3"),
        ],
    ),
}


# EXL3-only families declare `:in=x` on their routed expert gate/up leaves.
# Their attention and shared-expert leaves stay untagged (out of scope here), so
# these cases verify the declared expert groups only instead of the whole layer.
def _dsv4_cfg():
    return transformers.DeepseekV4Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=2,
        moe_intermediate_size=16,
        n_routed_experts=2,
        num_experts_per_tok=2,
        n_shared_experts=1,
        first_k_dense_replace=1,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=16,
        n_group=1,
        topk_group=1,
        mlp_layer_types=["moe", "moe"],
    )


def _glm_moe_dsa_cfg():
    return transformers.GlmMoeDsaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=2,
        moe_intermediate_size=16,
        n_routed_experts=2,
        num_experts_per_tok=2,
        n_shared_experts=1,
        first_k_dense_replace=1,
        head_dim=16,
        n_group=1,
        topk_group=1,
    )


def _glm5_next_cfg():
    cfg = CONFIG_MAPPING["glm5_next"]()
    text = cfg.text_config
    text.vocab_size = VOCAB
    text.hidden_size = 32
    text.intermediate_size = 48
    text.moe_intermediate_size = 16
    # The loader appends the checkpoint-only MTP block after exactly 45 targets.
    text.num_hidden_layers = 45
    text.num_attention_heads = 2
    text.num_key_value_heads = 2
    text.n_shared_experts = 1
    text.n_routed_experts = 2
    text.num_experts_per_tok = 2
    text.kv_lora_rank = 16
    text.q_lora_rank = 16
    text.qk_rope_head_dim = 0
    text.v_head_dim = 16
    text.qk_nope_head_dim = 8
    text.n_group = 1
    text.topk_group = 1
    text.head_dim = 16
    text.max_position_embeddings = 64
    text.pad_token_id = 0
    text.bos_token_id = 1
    text.eos_token_id = 2
    text.index_n_heads = 2
    text.index_head_dim = 8
    text.index_topk = 16
    text.index_kpool = 16
    text.linear_num_heads = 2
    text.linear_head_dim = 8
    text.mlp_layer_types = ["dense", "dense", "dense"] + ["sparse"] * 42
    vision = cfg.vision_config
    vision.hidden_size = 32
    vision.intermediate_size = 48
    vision.num_hidden_layers = 1
    vision.num_attention_heads = 2
    vision.patch_size = 2
    for name in ("adapter_out_dim", "adapter_in_dim"):
        if hasattr(vision, name):
            setattr(vision, name, 32)
    return cfg


def _dots3_note_cfg():
    cfg = CONFIG_MAPPING["dots3_note"]()
    text = cfg.text_config
    text.vocab_size = VOCAB
    text.hidden_size = 32
    text.intermediate_size = 48
    text.moe_intermediate_size = 16
    text.shared_experts_intermediate_size = 16
    text.num_hidden_layers = 2
    text.num_attention_heads = 2
    text.num_key_value_heads = 2
    text.n_shared_experts = 1
    text.n_routed_experts = 2
    text.num_experts_per_tok = 2
    text.kv_lora_rank = 16
    text.q_lora_rank = 16
    text.qk_rope_head_dim = 8
    text.v_head_dim = 16
    text.qk_nope_head_dim = 16
    text.n_group = 1
    text.topk_group = 1
    text.head_dim = 32
    text.max_position_embeddings = 64
    text.pad_token_id = 0
    text.bos_token_id = 1
    text.eos_token_id = 2
    text.index_n_heads = 2
    text.index_head_dim = 8
    text.index_topk = 16
    text.mlp_layer_types = ["dense", "sparse"]
    text.layer_types = ["indexed_attention", "indexed_attention"]
    vision = cfg.vision_config
    vision.hidden_size = 32
    vision.intermediate_size = 48
    vision.num_hidden_layers = 1
    vision.num_attention_heads = 2
    vision.patch_size = 2
    vision.adapter_in_dim = 32
    vision.adapter_out_dim = 32
    audio = cfg.audio_config
    audio.hidden_size = 32
    audio.intermediate_size = 48
    audio.num_hidden_layers = 1
    audio.num_attention_heads = 2
    audio.adapter_input_size = 32
    audio.adapter_out_dim = 32
    return cfg


_EXPERT_PAIRS = [
    ("mlp.experts.0.gate", "mlp.experts.0.up"),
    ("mlp.experts.1.gate", "mlp.experts.1.up"),
]

# name -> (config factory, builder, expected expert pairs, first sparse layer)
def _dots3_note_text_cfg():
    return _dots3_note_cfg().text_config


_PARTIAL_CASES = {
    "deepseek_v4": (_dsv4_cfg, "hf", _EXPERT_PAIRS, 0),
    # The text backbone is what the composite case above loads; exercise it
    # directly so its `shared_input_verified_model_types` claim is backed by a
    # real forward.
    "dots3_note_text": (_dots3_note_text_cfg, "port", _EXPERT_PAIRS, 1),
    "glm_moe_dsa": (_glm_moe_dsa_cfg, "hf", _EXPERT_PAIRS, 1),
    "glm5_next": (_glm5_next_cfg, "port", _EXPERT_PAIRS, 3),
    "dots3_note": (_dots3_note_cfg, "port", _EXPERT_PAIRS, 1),
}


def _build(name):
    factory, expected_pairs = CASES[name]
    torch.manual_seed(0)
    cfg = factory()
    qmodel_cls = MODEL_MAP[cfg.model_type]
    if name == "spark2_5":
        model = Spark2_5ForCausalLM(cfg).eval()
    elif isinstance(cfg, ModelingConfig):
        # Vendored configs describe the canonical runtime (`mlp.down`); the
        # stock Transformers classes still use the released `down_proj`.
        model = qmodel_cls.loader.from_config(cfg).eval()
        _convert_model_with_defuser(qmodel_cls, model, cleanup_original=False)
    else:
        model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
        convert_model(model, cleanup_original=False)
    layers = model
    for part in qmodel_cls.extract_layers_node()[0].split("."):
        layers = getattr(layers, part)
    return cfg, qmodel_cls, model, layers, expected_pairs


def _build_partial(name):
    factory, kind, expected_pairs, layer_index = _PARTIAL_CASES[name]
    torch.manual_seed(0)
    cfg = factory()
    qmodel_cls = MODEL_MAP[cfg.model_type]
    if kind == "hf":
        model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
        convert_model(model, cleanup_original=False)
    else:
        model = qmodel_cls.loader.from_config(cfg).eval()
        _convert_model_with_defuser(qmodel_cls, model, cleanup_original=False)
    layers = model
    for part in qmodel_cls.extract_layers_node()[0].split("."):
        layers = getattr(layers, part)
    return cfg, qmodel_cls, model, layers, expected_pairs, layer_index


def _probe_layer(model, layer, plan):
    input_ids = torch.randint(0, VOCAB, (2, 6))

    class _CanonicalNames:
        def named_modules(self):
            return iter(_canonical_live(layer, plan).items())

    with _eager_torch_mamba_kernels():
        return probe_shared_inputs(_CanonicalNames(), plan, lambda: model(input_ids, use_cache=False))


def _canonical_live(layer, plan=None):
    """Map released module spellings onto the canonical plan vocabulary."""
    live = {}
    for name, module in layer.named_modules():
        router = canonicalize_moe_router(name)
        if router != name:
            live[router] = module
            continue
        canonical = canonicalize_checkpoint_key(name)
        if canonical != name and plan is not None and name not in plan.modules:
            live[canonical] = module
        else:
            live[name] = module
    return live


def _verified_model_types():
    """(model_type, definition class) pairs exercised by the real-forward cases above."""
    covered = {}
    for factory, _ in CASES.values():
        cfg = factory()
        covered[cfg.model_type] = MODEL_MAP[cfg.model_type]
    for factory, _, _, _ in _PARTIAL_CASES.values():
        cfg = factory()
        covered[cfg.model_type] = MODEL_MAP[cfg.model_type]
    return covered


@pytest.mark.parametrize("model_type", sorted(MODEL_MAP))
def test_only_real_forward_verified_definitions_dedup(model_type):
    """`:in=` tags only become active groups for model types covered by a real forward case.

    `module_tree` is inherited (e.g. every Llama clone), but `shared_input_verified_model_types`
    is not: an unverified definition must yield singletons only, so it never skips Hessian capture.
    """
    model_cls = MODEL_MAP[model_type]
    covered = _verified_model_types()
    cfg = SimpleNamespace(model_type=model_type)
    if model_type == "interns1":
        cfg = InternS1Config(text_config={"model_type": "qwen3"})
    elif model_type == "internvl_chat":
        cfg = InternVLChatConfig(llm_config={"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"})
    elif model_type == "jev":
        from gptqmodel.models.ports.jev import JevConfig

        cfg = JevConfig()
    if isinstance(model_cls.dynamic_expert_index, str):
        setattr(cfg, model_cls.dynamic_expert_index, 2)
    plan = model_cls.shared_input_plan(cfg, QC)
    verified = model_cls.shared_input_verified(cfg)

    if model_type in covered:
        assert covered[model_type] is model_cls
        assert verified, f"{model_type}: add it to {model_cls.__name__}.shared_input_verified_model_types"
    else:
        assert not verified, f"{model_type} is marked verified but has no real-forward case"
        assert plan.shared_groups == (), (model_type, plan.shared_groups)
        assert plan.dedup_count == 0


def test_verified_model_types_are_not_inherited():
    class Unverified(MODEL_MAP["llama"]):
        pass

    cfg = SimpleNamespace(model_type="llama")
    assert MODEL_MAP["llama"].shared_input_verified(cfg)
    assert MODEL_MAP["llama"].shared_input_plan(cfg, QC).shared_groups

    assert Unverified.module_tree is MODEL_MAP["llama"].module_tree
    assert not Unverified.shared_input_verified(cfg)
    plan = Unverified.shared_input_plan(cfg, QC)
    assert plan.shared_groups == ()
    assert set(plan.modules) == set(MODEL_MAP["llama"].shared_input_plan(cfg, QC).modules)

    # A model_type mapped onto a verified class is not verified unless listed itself.
    assert not MODEL_MAP["llama"].shared_input_verified(SimpleNamespace(model_type="stablelm_epoch"))
    assert MODEL_MAP["llama"].shared_input_plan(SimpleNamespace(model_type="stablelm_epoch"), QC).shared_groups == ()
    # No / unknown config -> conservative singletons.
    assert MODEL_MAP["llama"].shared_input_plan(None, QC).shared_groups == ()


@pytest.mark.parametrize("name", sorted(CASES))
def test_plan_matches_real_forward_inputs(name):
    cfg, qmodel_cls, model, layers, expected_pairs = _build(name)
    assert qmodel_cls.shared_input_verified(cfg)
    template_plan = qmodel_cls.shared_input_plan(cfg, QC)
    assert template_plan.groups
    assert template_plan.shared_groups

    for layer_index, layer in enumerate(layers):
        live = _canonical_live(layer, template_plan)
        plan = template_plan.filter_modules(live)
        report = _probe_layer(model, layer, plan)

        assert report.ok, f"{name} layer {layer_index}:\n{report.describe()}"
        assert report.fully_verified and not report.has_errors
        assert report.undeclared == (), f"{name} layer {layer_index}: {report.undeclared}"
        assert report.missing_modules == ()
        # Dedup is opt-in only: every multi-module group must come from an explicit `:in=` tag.
        for group in plan.shared_groups:
            assert group.explicit, (name, group)
        assert report.unverified == (), f"{name} layer {layer_index}: {report.unverified}"
        for module in plan.modules:
            assert report.call_counts[module] >= 1, (name, layer_index, module)

        # Every planned module is a real Linear layer in the tiny model.
        for module in plan.modules:
            assert isinstance(live[module], torch.nn.Linear), (name, module)

        if layer_index == 0:
            for leader, follower in expected_pairs:
                if leader in live and follower in live:
                    assert plan.shares_input(leader, follower), (name, leader, follower)
                    assert plan.group_for(leader).key in report.verified


@pytest.mark.parametrize("name", sorted(_PARTIAL_CASES))
def test_declared_expert_groups_match_real_forward(name):
    """Verify the routed-expert `:in=x` groups these EXL3-only families declare.

    Their attention and shared-expert leaves are not tagged in this change, so
    only the declared expert groups are probed; the full-layer contract test
    above stays reserved for definitions whose whole tree is tagged.
    """

    cfg, qmodel_cls, model, layers, expected_pairs, layer_index = _build_partial(name)
    assert qmodel_cls.shared_input_verified(cfg)
    template_plan = qmodel_cls.shared_input_plan(cfg, QC)
    assert {group.key for group in template_plan.shared_groups} == {
        "mlp.experts.0:in=x",
        "mlp.experts.1:in=x",
    }

    layer = layers[layer_index]
    live = dict(layer.named_modules())
    expert_plan = template_plan.filter_modules(
        [m for m in template_plan.modules if "mlp.experts." in m and m in live]
    )
    report = _probe_layer(model, layer, expert_plan)

    assert report.ok, f"{name} layer {layer_index}:\n{report.describe()}"
    assert report.undeclared == ()
    assert report.missing_modules == ()
    assert report.unverified == ()
    for leader, follower in expected_pairs:
        assert expert_plan.shares_input(leader, follower), (name, leader, follower)
        assert expert_plan.group_for(leader).key in report.verified


@pytest.mark.parametrize("name", ["llama", "qwen3_moe", "deepseek_v3"])
def test_plan_covers_every_quantizable_linear(name):
    cfg, qmodel_cls, model, layers, _ = _build(name)
    template_plan = qmodel_cls.shared_input_plan(cfg, QC)
    non_quantized = {"mlp.router", "self_attn.q_norm", "self_attn.k_norm"}
    for layer in layers:
        live = _canonical_live(layer, template_plan)
        plan = template_plan.filter_modules(live)
        linears = {n for n, m in live.items() if isinstance(m, torch.nn.Linear)} - non_quantized
        assert linears == set(plan.modules)


_ISSUE_4041_TAGGED_FAMILIES = ("gptj", "jamba", "lfm2", "opt", "phi", "starcoder2")


def _strip_in_tags(node):
    if isinstance(node, dict):
        return {
            ":".join(part for part in key.split(":") if not part.startswith("in=")): _strip_in_tags(value)
            for key, value in node.items()
        }
    if isinstance(node, (list, tuple)):
        items = [_strip_in_tags(item) for item in node]
        return tuple(items) if isinstance(node, tuple) else items
    if isinstance(node, str):
        return ":".join(part for part in node.split(":") if not part.startswith("in="))
    return node


@pytest.mark.parametrize("name", _ISSUE_4041_TAGGED_FAMILIES)
def test_in_tags_do_not_change_quantization_blocks(name):
    """The safety argument for item 3: tags only add Hessian dedup, never order.

    Packed tensors are a pure function of the emitted subset blocks, their
    order, and each module's captured input. This asserts the first two are
    byte-identical with and without the `:in=` metadata; the real-forward case
    above asserts the third is bitwise identical.
    """

    qmodel_cls = MODEL_MAP[_factory_model_type(name)]
    tagged = qmodel_cls.module_tree
    untagged = _strip_in_tags(tagged)
    assert tagged != untagged, f"{name}: no :in= tags found to strip"
    for include_capture_only in (False, True):
        assert qmodel_cls.build_layer_modules(
            tagged, include_capture_only=include_capture_only
        ) == qmodel_cls.build_layer_modules(untagged, include_capture_only=include_capture_only)


@pytest.mark.parametrize("name", _ISSUE_4041_TAGGED_FAMILIES)
def test_issue_4041_families_activate_same_subset_dedup(name):
    cfg, qmodel_cls, _, _, _ = _build(name)
    assert qmodel_cls.shared_input_verified(cfg)
    plan = qmodel_cls.shared_input_plan(cfg, QC)
    assert plan.dedup_count >= 1, (name, plan.groups)


def _factory_model_type(name):
    factory, _ = CASES[name]
    return factory().model_type


def test_probe_detects_wrong_tag_on_real_model():
    """Removing the MLA `:in=` split would wrongly group q_b_proj with kv_b_proj; the probe must catch it."""
    cfg, qmodel_cls, model, layers, _ = _build("deepseek_v3")
    bad_tree = [
        "model",
        "layers",
        "#",
        {
            "self_attn": (
                "q_a_proj:0:in=h",
                "kv_a_proj_with_mqa:0:in=h",
                "q_b_proj:1:in=latent",
                "kv_b_proj:1:in=latent",
                "o_proj:2",
            ),
        },
    ]
    layer_modules = [["self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa"], ["self_attn.q_b_proj", "self_attn.kv_b_proj"]]
    bad_plan = build_shared_input_plan(bad_tree, layer_modules)
    assert bad_plan.shares_input("self_attn.q_b_proj", "self_attn.kv_b_proj")

    report = _probe_layer(model, layers[0], bad_plan)
    assert not report.ok
    assert report.has_errors
    assert {(m.leader, m.module) for m in report.mismatches} == {("self_attn.q_b_proj", "self_attn.kv_b_proj")}
    assert "self_attn:in=h" in report.verified


def test_probe_flags_missing_opt_in_on_real_model():
    """An untagged q/k/v triple is safe (singletons) but the probe reports the missed dedup as `undeclared`."""
    cfg, qmodel_cls, model, layers, _ = _build("llama")
    tree = ["model", "layers", "#", {"self_attn": ("q_proj:0", "k_proj:0", "v_proj:0")}]
    plan = build_shared_input_plan(tree, [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]])
    assert plan.shared_groups == ()
    report = _probe_layer(model, layers[0], plan)
    assert report.mismatches == ()
    assert len(report.undeclared) == 3
    assert report.has_errors and not report.ok


def test_probe_reports_undeclared_sharing_on_real_model():
    """Splitting q_proj/k_proj into different tags is flagged because they receive identical inputs."""
    cfg, qmodel_cls, model, layers, _ = _build("llama")
    tree = ["model", "layers", "#", {"self_attn": ("q_proj:0:in=a", "k_proj:0:in=b", "v_proj:0:in=a")}]
    plan = build_shared_input_plan(tree, [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]])
    report = _probe_layer(model, layers[0], plan)
    assert report.verified == ("self_attn:in=a", "self_attn:in=b")
    assert set(report.undeclared) == {
        ("self_attn.q_proj", "self_attn.k_proj"),
        ("self_attn.v_proj", "self_attn.k_proj"),
    }
    assert not report.ok


def test_moe_unrouted_expert_is_reported_unverified():
    """With top-1 routing over 4 experts and few tokens, some experts never run and stay `unverified`."""
    torch.manual_seed(0)
    cfg = _cfg(
        "Qwen3MoeConfig", num_experts=4, num_experts_per_tok=1, moe_intermediate_size=16, decoder_sparse_step=1
    )
    qmodel_cls = MODEL_MAP[cfg.model_type]
    model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
    convert_model(model, cleanup_original=False)
    layer = model.model.layers[0]
    plan = qmodel_cls.shared_input_plan(cfg, QC).filter_modules(dict(layer.named_modules()))
    input_ids = torch.randint(0, VOCAB, (1, 1))
    report = probe_shared_inputs(layer, plan, lambda: model(input_ids, use_cache=False))
    # Nothing contradicted the plan, but idle experts were not exercised -> strict `ok` is False.
    assert not report.has_errors
    assert not report.fully_verified
    assert not report.ok
    routed = [m for m in plan.modules if m.startswith("mlp.experts.") and report.call_counts[m]]
    assert len(routed) == 3  # exactly one expert (gate/up/down) ran for the single token
    assert len(report.unverified) == 3 * 2  # 3 idle experts x (gate/up group, down group)
