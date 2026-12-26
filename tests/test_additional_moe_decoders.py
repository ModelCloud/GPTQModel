# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from native_parity_naming import align_state
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel.models.ports.aria_text import AriaTextConfig, AriaTextForCausalLM
from gptqmodel.models.ports.doge import DogeConfig, DogeForCausalLM
from gptqmodel.models.ports.exaone_moe import ExaoneMoeConfig, ExaoneMoeForCausalLM
from gptqmodel.models.ports.flex_olmo import FlexOlmoConfig, FlexOlmoForCausalLM
from gptqmodel.models.ports.granitemoeshared import GraniteMoeSharedConfig, GraniteMoeSharedForCausalLM
from gptqmodel.models.ports.hy_v4 import HYV4ForCausalLM
from gptqmodel.models.ports.jetmoe import JetMoeConfig, JetMoeForCausalLM
from gptqmodel.models.ports.mellum import MellumConfig, MellumForCausalLM
from gptqmodel.models.ports.zaya import ZayaForCausalLM


@pytest.mark.parametrize(("config_cls", "model_cls", "extra"), [
    (GraniteMoeSharedConfig, GraniteMoeSharedForCausalLM, {"num_local_experts": 3, "shared_intermediate_size": 20}),
    (GraniteMoeSharedConfig, GraniteMoeSharedForCausalLM, {"num_local_experts": 3, "shared_intermediate_size": 0}),
    (AriaTextConfig, AriaTextForCausalLM, {"moe_num_experts": 4, "moe_topk": 2}),
    (DogeConfig, DogeForCausalLM, {"is_moe": False}),
    (DogeConfig, DogeForCausalLM, {"is_moe": True, "num_experts": 64}),
    (JetMoeConfig, JetMoeForCausalLM, {"num_local_experts": 4, "kv_channels": 8}),
    (MellumConfig, MellumForCausalLM, {"num_local_experts": 4, "moe_intermediate_size": 16, "head_dim": 8,
                                     "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 2,
                                     "mlp_layer_types": ["dense", "sparse"]}),
    (ExaoneMoeConfig, ExaoneMoeForCausalLM, {"num_experts": 4, "moe_intermediate_size": 16,
                                            "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 2}),
    (FlexOlmoConfig, FlexOlmoForCausalLM, {"num_experts": 3}),
])
def test_routed_decoder_logits_keys_and_cache(config_cls, model_cls, extra):
    kwargs = dict(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, num_experts_per_tok=2, pad_token_id=0, eos_token_id=2, **extra)
    reference_config = AutoConfig.for_model(config_cls.model_type, **kwargs)
    reference = AutoModelForCausalLM.from_config(reference_config, attn_implementation="eager").eval()
    config = config_cls(**kwargs, attn_implementation="eager")
    assert config.rope_parameters == reference_config.rope_parameters
    model = model_cls(config).eval()
    reference_state = reference.state_dict()
    target_state = model.state_dict()
    aliases = (
        {"block_sparse_moe": "mlp"}
        if any(".block_sparse_moe." in key for key in reference_state)
        and any(".mlp." in key for key in target_state)
        else None
    )
    pairs, missing, unexpected = align_state(reference_state, target_state, aliases=aliases)
    assert not missing and not unexpected, f"{type(model).__name__}: missing={missing} unexpected={unexpected}"
    model.load_state_dict(
        {target: reference_state[source] for source, target in pairs.items()},
        strict=True,
    )
    ids = torch.tensor([[3, 11, 5, 29]])
    with torch.no_grad():
        expected = reference(ids).logits
        prefix = model(ids[:, :-1], use_cache=True)
        actual = model(ids[:, -1:], cache=prefix.cache).logits
        torch.testing.assert_close(model(ids).logits, expected, rtol=1e-5, atol=1e-6)
        expected_prefix = reference(ids[:, :-1], use_cache=True)
        expected_token = reference(ids[:, -1:], cache=expected_prefix.cache).logits
        torch.testing.assert_close(actual, expected_token, rtol=1e-5, atol=1e-6)


def test_shared_and_routed_decoder_plans():
    from gptqmodel.models.definitions.aria_text import AriaTextQModel
    from gptqmodel.models.definitions.exaone_moe import ExaoneMoeQModel
    from gptqmodel.models.definitions.flex_olmo import FlexOlmoQModel
    from gptqmodel.models.definitions.granitemoeshared import GraniteMoeSharedQModel
    from gptqmodel.models.definitions.mellum import MellumQModel
    from gptqmodel.models.loader import _convert_model_with_defuser

    for definition, config_cls, model_cls, extras in [
        (AriaTextQModel, AriaTextConfig, AriaTextForCausalLM, {"moe_num_experts": 4, "moe_topk": 2}),
        (MellumQModel, MellumConfig, MellumForCausalLM,
         {"num_local_experts": 4, "head_dim": 8, "moe_intermediate_size": 16, "mlp_layer_types": ["dense", "sparse"]}),
        (ExaoneMoeQModel, ExaoneMoeConfig, ExaoneMoeForCausalLM, {"num_experts": 4, "moe_intermediate_size": 16}),
        (FlexOlmoQModel, FlexOlmoConfig, FlexOlmoForCausalLM, {"num_experts": 3}),
        (GraniteMoeSharedQModel, GraniteMoeSharedConfig, GraniteMoeSharedForCausalLM,
         {"num_local_experts": 3, "shared_intermediate_size": 20}),
    ]:
        with torch.device("meta"):
            config = config_cls(hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                                num_experts_per_tok=2, **extras)
            model = model_cls(config)
        assert _convert_model_with_defuser(definition, model, cleanup_original=True)
        plan = definition(model=model, quantized=False, quantize_config=None).module_plan()
        for name, module in (item for layer in model.model.layers for item in layer.named_modules()):
            if list(module.parameters(recurse=False)):
                assert plan.find(name) is not None, name
                assert plan.find(name).quantize == (isinstance(module, torch.nn.Linear) and name != "mlp.router"), name


def test_aria_transposed_experts_retain_logits_after_defusion():
    from gptqmodel.models.definitions.aria_text import AriaTextQModel
    from gptqmodel.models.loader import _convert_model_with_defuser

    cfg = AriaTextConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                         num_attention_heads=4, moe_num_experts=3, attn_implementation="eager")
    model = AriaTextForCausalLM(cfg).eval()
    ids = torch.tensor([[4, 8, 23, 41]])
    with torch.no_grad():
        before = model(ids).logits
        assert _convert_model_with_defuser(AriaTextQModel, model, cleanup_original=True)
        after = model(ids).logits
    torch.testing.assert_close(after, before, rtol=1e-5, atol=1e-6)


def test_doge_learned_mask_and_product_key_values():
    options = {"vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 1,
               "num_attention_heads": 4, "num_key_value_heads": 2, "is_moe": True, "num_experts": 64,
               "num_experts_per_tok": 3, "keep_window_size": 3, "norm_topk_prob": True}
    ref = AutoModelForCausalLM.from_config(AutoConfig.for_model("doge", **options), attn_implementation="eager").eval()
    model = DogeForCausalLM(DogeConfig(**options, attn_implementation="eager")).eval()
    ids = torch.tensor([[8, 4, 9, 13, 7], [31, 12, 4, 18, 6]])
    with torch.no_grad():
        layer = ref.model.layers[0]
        layer.self_attn.A.copy_(torch.tensor([0.4, -0.8]))
        layer.input_residual.uniform_(0.6, 1.1)
        layer.post_attention_residual.uniform_(0.6, 1.1)
        reference_state = ref.state_dict()
        pairs, missing, unexpected = align_state(reference_state, model.state_dict())
        assert not missing and not unexpected
        model.load_state_dict(
            {target: reference_state[source] for source, target in pairs.items()},
            strict=True,
        )
        torch.testing.assert_close(model(ids).logits, ref(ids).logits, atol=1e-6, rtol=1e-5)


def test_jetmoe_routed_attention_and_mlp_banks_defuse():
    from gptqmodel.models.definitions.jetmoe import JetMoeQModel
    from gptqmodel.models.loader import _convert_model_with_defuser

    cfg = JetMoeConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                       num_key_value_heads=2, kv_channels=8, num_local_experts=3, attn_implementation="eager")
    model = JetMoeForCausalLM(cfg).eval()
    ids = torch.tensor([[4, 11, 20, 33]])
    with torch.no_grad():
        before = model(ids).logits
        _convert_model_with_defuser(JetMoeQModel, model, cleanup_original=True)
        torch.testing.assert_close(model(ids).logits, before, rtol=0, atol=0)
    plan = JetMoeQModel(model=model, quantized=False, quantize_config=None).module_plan()
    for name, module in model.model.layers[0].named_modules():
        if list(module.parameters(recurse=False)):
            assert plan.find(name) is not None, name
            assert plan.find(name).quantize == (isinstance(module, torch.nn.Linear) and "router" not in name), name


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_zaya_learned_temperature_recurrence_and_gating(dtype):
    from gptqmodel.models.ports.zaya import ZayaConfig, ZayaForCausalLM

    options = {"hidden_size": 32, "num_hidden_layers": 2, "vocab_size": 64, "head_dim": 8,
               "num_attention_heads": 4, "num_key_value_heads": 2, "moe_intermediate_size": 32,
               "num_experts": 4, "router_hidden_size": 16, "layer_types": ["hybrid", "hybrid_sliding"],
               "sliding_window": 2}
    reference = AutoModelForCausalLM.from_config(AutoConfig.for_model("zaya", **options), attn_implementation="eager").eval().to(dtype)
    model = ZayaForCausalLM(ZayaConfig(**options, attn_implementation="eager")).eval().to(dtype)
    ids = torch.tensor([[0, 3, 8, 9], [4, 11, 35, 8]])
    mask = ids.ne(0).long()
    with torch.no_grad():
        for name, param in reference.named_parameters():
            if name.endswith(("qk_norm.temp", "_scale", "_bias")):
                param.uniform_(0.15, 0.9)
        reference_state = reference.state_dict()
        pairs, missing, unexpected = align_state(reference_state, model.state_dict())
        assert not missing and not unexpected
        model.load_state_dict(
            {target: reference_state[source] for source, target in pairs.items()},
            strict=True,
        )
        tolerance = {"rtol": 1e-5, "atol": 1e-6} if dtype == torch.float32 else {"rtol": 0.003, "atol": 0.0005}
        expected = reference(ids, attention_mask=mask).logits
        torch.testing.assert_close(model(ids, attention_mask=mask).logits, expected, **tolerance)
        cache = model(ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True).cache
        torch.testing.assert_close(model(ids[:, -1:], attention_mask=mask, cache=cache).logits, expected[:, -1:],
                                   **tolerance)


@pytest.mark.parametrize("model_class", [GraniteMoeSharedForCausalLM, HYV4ForCausalLM, ZayaForCausalLM])
def test_shared_expert_implementation_supports_grouped_mm(model_class):
    config = model_class.config_class(num_hidden_layers=1, experts_implementation="grouped_mm")
    with torch.device("meta"):
        model = model_class(config)
    assert model.model.config._experts_implementation == "grouped_mm"
