# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Model construction resolves and validates the local attention backend."""

import pytest
import torch

from gptqmodel.models.ports.instella import InstellaConfig, InstellaForCausalLM
from gptqmodel.models.ports.native.gemma3.configuration_gemma3 import Gemma3Config
from gptqmodel.models.ports.native.gemma3.modeling_gemma3 import Gemma3ForConditionalGeneration
from gptqmodel.models.ports.pangu_alpha import GPTPanguConfig, GPTPanguForCausalLM


def _config(**kwargs):
    return InstellaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        **kwargs,
    )


def _pangu_config(**kwargs):
    return GPTPanguConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_layers=1,
        num_heads=2,
        max_position_embeddings=16,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("implementation", "match"),
    [
        ("flash_attention_2", "Flash Attention 2"),
        ("paged|flash_attention_2", "Flash Attention 2"),
        ("flex_attention", "flex_attention"),
    ],
)
def test_unsupported_attention_implementations_are_rejected(implementation, match):
    with pytest.raises(ValueError, match=match):
        InstellaForCausalLM(_config(attn_implementation=implementation))


@pytest.mark.parametrize("implementation", ["spda", "paged|spda", "paged|paged|eager"])
def test_unknown_attention_backend_is_rejected(implementation):
    with pytest.raises(ValueError, match="Unknown attention implementation"):
        InstellaForCausalLM(_config(attn_implementation=implementation))


@pytest.mark.parametrize("implementation", ["sdpa", "paged|sdpa"])
def test_unsupported_sdpa_is_rejected_at_construction(implementation):
    assert not GPTPanguForCausalLM._supports_sdpa
    with pytest.raises(ValueError, match="does not support scaled_dot_product_attention"):
        GPTPanguForCausalLM.build(_pangu_config(), attn_implementation=implementation)


def test_set_attn_implementation_rejects_unsupported_sdpa_without_mutating():
    model = GPTPanguForCausalLM(_pangu_config())
    assert model.config._attn_implementation == "eager"

    with pytest.raises(ValueError, match="does not support scaled_dot_product_attention"):
        model.set_attn_implementation("sdpa")

    assert model.config._attn_implementation == "eager"


@pytest.mark.parametrize("parent_implementation", [None, "sdpa"])
def test_constructor_preserves_explicit_submodel_attention_backend(parent_implementation):
    config = Gemma3Config(
        text_config={
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 4,
            "patch_size": 2,
        },
    )
    config._attn_implementation = {"": parent_implementation, "text_config": "eager"}

    model = Gemma3ForConditionalGeneration(config)

    assert model.config._attn_implementation == "sdpa"
    assert model.model.language_model.config._attn_implementation == "eager"


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
def test_paged_attention_matches_regular_attention_with_padding(implementation):
    regular = InstellaForCausalLM(_config(attn_implementation=implementation)).eval()
    paged = InstellaForCausalLM(_config(attn_implementation=f"paged|{implementation}")).eval()
    paged.load_state_dict(regular.state_dict())
    input_ids = torch.tensor([[0, 5, 6, 7], [8, 9, 10, 11]])
    attention_mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])

    with torch.inference_mode():
        expected = regular(input_ids, attention_mask=attention_mask, use_cache=False).logits
        actual = paged(input_ids, attention_mask=attention_mask, use_cache=False).logits

    torch.testing.assert_close(actual[attention_mask.bool()], expected[attention_mask.bool()])


def test_grouped_query_layout():
    from gptqmodel.models.ports.runtime.attention import pack_gqa
    from gptqmodel.models.ports.runtime.flex_attention import repeat_kv

    keys = torch.arange(8).reshape(1, 2, 1, 4)
    expanded = repeat_kv(keys, kv_groups=3)
    torch.testing.assert_close(expanded, keys.repeat_interleave(3, dim=1))
    torch.testing.assert_close(pack_gqa(expanded, kv_groups=3), keys.expand(1, 2, 3, 4))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@pytest.mark.parametrize("per_head", [False, True])
def test_gqa_decode_broadcast_mask_matches_repeated_heads(device, per_head):
    from gptqmodel.models.ports.runtime.attention import sdpa_attn_forward

    module = torch.nn.Module()
    module.kv_groups = 2
    q = torch.ones(2, 4, 1, 8, device=device)
    k = torch.ones(2, 2, 3, 8, device=device)
    v = torch.arange(k.numel(), device=device, dtype=k.dtype).reshape_as(k)
    mask = torch.tensor([[True, False, False]], device=device)
    if per_head:
        mask = torch.eye(3, device=device)[[0, 1, 2, 0]].unsqueeze(1)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), attn_mask=mask,
    )
    actual, _ = sdpa_attn_forward(module, q, k, v, mask)
    torch.testing.assert_close(actual, expected.transpose(1, 2))


def _count_cpu_sdpa_calls(fn) -> int:
    with torch.no_grad(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        fn()
    return sum(event.count for event in prof.key_averages() if event.key == "aten::scaled_dot_product_attention")


def _donut_model(*, attn_implementation=None):
    from tests.module_tree.test_donut_local_port import DonutConfig, DonutForConditionalGeneration, _options

    options = _options()
    if attn_implementation is None:
        options.pop("attn_implementation")
    else:
        options["attn_implementation"] = attn_implementation
    return DonutForConditionalGeneration(DonutConfig.from_dict(options)).eval()


def _donut_settings(model) -> tuple[dict[str, str | None], str | None, str | None, str | None, str | None]:
    return (
        model.get_attn_implementation(),
        model.config._attn_implementation,
        model.encoder.config._attn_implementation,
        model.config.decoder._attn_implementation,
        model.decoder.config._attn_implementation,
    )


def test_donut_composite_attn_round_trip_and_decoder_switch():
    torch.manual_seed(17)
    model = _donut_model()
    ref_default = _donut_model()
    ref_default.load_state_dict(model.state_dict(), strict=True)
    ref_eager = _donut_model(attn_implementation="eager")
    ref_eager.load_state_dict(model.state_dict(), strict=True)

    assert model.get_attn_implementation() == {"": "sdpa", "encoder": "eager", "decoder": "sdpa"}
    assert model.encoder.config._attn_implementation == "eager"
    assert model.decoder.config._attn_implementation == "sdpa"

    pixels = torch.randn(1, 3, 29, 37)
    ids = torch.tensor([[55, 13, 10]])

    def run_enc(target):
        return target.encoder(pixels).last_hidden_state

    def run_dec(target, enc_hidden):
        return target(encoder_outputs=(enc_hidden,), decoder_input_ids=ids, use_cache=False).logits

    assert _count_cpu_sdpa_calls(lambda: run_enc(model)) == 0
    with torch.no_grad():
        enc_hidden = run_enc(model)
    assert _count_cpu_sdpa_calls(lambda: run_dec(model, enc_hidden)) > 0

    model.set_attn_implementation({"encoder": "eager", "decoder": "sdpa"})
    assert model.get_attn_implementation() == {"": "sdpa", "encoder": "eager", "decoder": "sdpa"}
    assert model.decoder.config._attn_implementation == "sdpa"
    assert _count_cpu_sdpa_calls(lambda: run_enc(model)) == 0
    assert _count_cpu_sdpa_calls(lambda: run_dec(model, enc_hidden)) > 0

    model.set_attn_implementation({"decoder": "eager"})
    assert model.get_attn_implementation() == {"": "sdpa", "encoder": "eager", "decoder": "eager"}
    assert model.decoder.config._attn_implementation == "eager"
    assert _count_cpu_sdpa_calls(lambda: run_dec(model, enc_hidden)) == 0
    with torch.no_grad():
        torch.testing.assert_close(run_enc(model), run_enc(ref_eager))
        torch.testing.assert_close(run_dec(model, enc_hidden), run_dec(ref_eager, run_enc(ref_eager)))

    model.set_attn_implementation({"decoder": "sdpa"})
    assert model.get_attn_implementation() == {"": "sdpa", "encoder": "eager", "decoder": "sdpa"}
    assert model.decoder.config._attn_implementation == "sdpa"
    assert _count_cpu_sdpa_calls(lambda: run_dec(model, enc_hidden)) > 0
    with torch.no_grad():
        torch.testing.assert_close(run_enc(model), run_enc(ref_default))
        torch.testing.assert_close(run_dec(model, enc_hidden), run_dec(ref_default, run_enc(ref_default)))

    model.set_attn_implementation({"decoder": {"": "eager"}})
    assert model.decoder.config._attn_implementation == "eager"
    assert model.config.decoder._attn_implementation == "eager"
    assert model.get_attn_implementation()["decoder"] == "eager"

    settings_before_noop = _donut_settings(model)
    model.set_attn_implementation({})
    model.set_attn_implementation({"": {}})
    model.set_attn_implementation({"encoder": {}})
    model.set_attn_implementation({"decoder": {"": {}}})
    model.set_attn_implementation({"": {"": {}}})
    assert _donut_settings(model) == settings_before_noop

    model.set_attn_implementation("eager")
    assert model.get_attn_implementation() == {"": "eager", "encoder": "eager", "decoder": "eager"}
    assert model.decoder.config._attn_implementation == "eager"
    model.set_attn_implementation(None)
    assert model.get_attn_implementation() == {"": "sdpa", "encoder": "eager", "decoder": "sdpa"}
    assert model.decoder.config._attn_implementation == "sdpa"


@pytest.mark.parametrize(
    "bad_init",
    ["sdpa", {"encoder": "sdpa", "decoder": "sdpa"}],
)
def test_donut_rejects_explicit_encoder_sdpa_at_construction(bad_init):
    with pytest.raises(ValueError, match="does not support scaled_dot_product_attention"):
        _donut_model(attn_implementation=bad_init)


def test_donut_config_rejects_unknown_component_key_at_construction():
    from tests.module_tree.test_donut_local_port import DonutConfig, _options

    with pytest.raises(ValueError, match="unknown"):
        _donut_model(attn_implementation={"unknown": "eager"})

    options = _options()
    options["attn_implementation"] = {"": "sdpa", "encoder": "sdpa", "decoder": "sdpa"}
    cfg = DonutConfig.from_dict(options)
    with pytest.raises(ValueError, match="bad"):
        cfg._attn_implementation = {"encoder": "eager", "decoder": {"bad": "sdpa"}}
    with pytest.raises(ValueError, match="encoder"):
        cfg._attn_implementation = {"": {"encoder": "eager"}}
    assert cfg._attn_implementation == "sdpa"
    assert cfg.encoder._attn_implementation == "sdpa"
    assert cfg.decoder._attn_implementation == "sdpa"

    cfg._attn_implementation = {"": {}, "encoder": {"": {}}}
    assert cfg._attn_implementation == "sdpa"
    assert cfg.encoder._attn_implementation == "sdpa"
    cfg._attn_implementation = {"": {"": "eager"}, "encoder": {"": {"": "eager"}}}
    assert cfg._attn_implementation == "eager"
    assert cfg.encoder._attn_implementation == "eager"

    from types import SimpleNamespace

    from gptqmodel.models.ports.runtime.configuration import ConfigBase

    class _Holder(ConfigBase):
        model_type = "dummy_holder"
        sub_configs = {"enc": object}

        def __init__(self, enc, **kwargs):
            self.enc = enc
            super().__init__(**kwargs)

    ns_holder = _Holder(SimpleNamespace(_attn_implementation="sdpa"), attn_implementation="sdpa")
    ns_holder._attn_implementation = {"enc": {}}
    assert ns_holder.enc._attn_implementation == "sdpa"
    ns_holder._attn_implementation = {"enc": {"": "eager"}}
    assert ns_holder.enc._attn_implementation == "eager"
    with pytest.raises(ValueError):
        ns_holder._attn_implementation = {"": {1: "eager", "a": "sdpa"}}
    assert ns_holder._attn_implementation == "sdpa"

    bad_holder = _Holder(SimpleNamespace(_attn_implementation="sdpa"), attn_implementation="sdpa")
    bad_holder.enc = {}
    with pytest.raises(ValueError, match="enc"):
        bad_holder._attn_implementation = {"": "eager", "enc": {"": "eager"}}
    assert bad_holder._attn_implementation == "sdpa"
    with pytest.raises(ValueError, match="enc"):
        bad_holder._attn_implementation = {"": "eager", "enc": "eager"}
    assert bad_holder._attn_implementation == "sdpa"
    with pytest.raises(ValueError, match="enc"):
        bad_holder._attn_implementation = "eager"
    assert bad_holder._attn_implementation == "sdpa"

    class _LeafCfg(ConfigBase):
        model_type = "dummy_leaf"

    class _MidCfg(ConfigBase):
        model_type = "dummy_mid"
        sub_configs = {"bad": object}

        def __init__(self, bad, **kwargs):
            self.bad = bad
            super().__init__(**kwargs)

    class _RootCfg(ConfigBase):
        model_type = "dummy_root"
        sub_configs = {"ok": _LeafCfg, "mid": _MidCfg}

        def __init__(self, ok, mid, **kwargs):
            self.ok = ok
            self.mid = mid
            super().__init__(**kwargs)

    mid_cfg = _MidCfg(SimpleNamespace(_attn_implementation="sdpa"), attn_implementation="sdpa")
    root_cfg = _RootCfg(_LeafCfg(attn_implementation="sdpa"), mid_cfg, attn_implementation="sdpa")
    mid_cfg.bad = {}
    for req in ("eager", {"ok": "eager", "mid": "eager"}):
        with pytest.raises(ValueError, match="bad"):
            root_cfg._attn_implementation = req
        assert (
            root_cfg._attn_implementation,
            root_cfg.ok._attn_implementation,
            root_cfg.mid._attn_implementation,
        ) == ("sdpa", "sdpa", "sdpa")

    cyc: dict = {}
    cyc[""] = cyc
    with pytest.raises(ValueError, match="[Cc]yclic"):
        ns_holder._attn_implementation = cyc
    with pytest.raises(ValueError, match="[Cc]yclic"):
        ns_holder._attn_implementation = {"": cyc}


@pytest.mark.parametrize(
    "bad_request",
    ["sdpa", {"encoder": "sdpa"}, {"encoder": "sdpa", "decoder": "eager"}],
)
def test_donut_rejects_explicit_encoder_sdpa_on_switch_without_mutating(bad_request):
    torch.manual_seed(23)
    model = _donut_model()
    pixels = torch.randn(1, 3, 29, 37)
    ids = torch.tensor([[55, 13, 10]])
    before = _donut_settings(model)
    with torch.no_grad():
        expected_out = model(pixel_values=pixels, decoder_input_ids=ids, use_cache=False)

    with pytest.raises(ValueError, match=r"does not support scaled_dot_product_attention.*encoder"):
        model.set_attn_implementation(bad_request)

    assert _donut_settings(model) == before
    assert _count_cpu_sdpa_calls(lambda: model.encoder(pixels)) == 0
    assert _count_cpu_sdpa_calls(
        lambda: model(encoder_outputs=(expected_out.encoder_last_hidden_state,), decoder_input_ids=ids, use_cache=False)
    ) > 0
    with torch.no_grad():
        after_out = model(pixel_values=pixels, decoder_input_ids=ids, use_cache=False)
    torch.testing.assert_close(after_out.encoder_last_hidden_state, expected_out.encoder_last_hidden_state, atol=0, rtol=0)
    torch.testing.assert_close(after_out.logits, expected_out.logits, atol=0, rtol=0)


def test_composite_shared_config_conflict_and_nested_layer_setter():
    from gptqmodel.models.ports.runtime.configuration import ConfigBase
    from gptqmodel.models.ports.runtime.model_base import ModelBase
    from gptqmodel.models.ports.sam.configuration import SamConfig
    from gptqmodel.models.ports.sam.modeling import SamModel
    from tests.module_tree.test_sam_port import _TINY as _SAM_TINY

    class _DummyCfg(ConfigBase):
        model_type = "dummy_attn"

    class _EagerOnly(ModelBase):
        _supports_sdpa = False

    class _SdpaCapable(ModelBase):
        _supports_sdpa = True

    shared = _DummyCfg(attn_implementation="eager")
    sibling_cfg = _DummyCfg(attn_implementation="sdpa")
    sam_cfg = SamConfig(**_SAM_TINY)

    class _Composite(ModelBase):
        _supports_sdpa = True

        def __init__(self):
            super().__init__(_DummyCfg(attn_implementation="sdpa"))
            self.sub_a = _EagerOnly(shared)
            self.sub_b = _SdpaCapable(shared)
            self.sibling = _SdpaCapable(sibling_cfg)
            self.sam = SamModel(sam_cfg)

    composite = _Composite()
    before = (
        composite.config._attn_implementation,
        shared._attn_implementation,
        sibling_cfg._attn_implementation,
        sam_cfg._attn_implementation,
    )

    with pytest.raises(ValueError, match=r"sub_a.*sub_b|sub_b.*sub_a"):
        composite.set_attn_implementation({"sub_a": "eager", "sub_b": "sdpa"})
    with pytest.raises(ValueError, match=r"does not support scaled_dot_product_attention.*sub_a"):
        composite.set_attn_implementation({"sub_b": "sdpa"})
    with pytest.raises(ValueError, match="missing"):
        composite.set_attn_implementation({"missing": "eager"})
    with pytest.raises(ValueError, match="unsupported"):
        composite.set_attn_implementation({"": {"bad": "eager"}})
    cyc: dict = {}
    cyc[""] = cyc
    for bad_value in (123, {"sub_b": 123}, {"": {"": {"bad": "eager"}}}, {"": {1: "eager", "a": "sdpa"}}, {"": cyc}):
        with pytest.raises(ValueError):
            composite.set_attn_implementation(bad_value)
    with pytest.raises(ValueError, match=r"does not support Flash Attention 2.*sam"):
        composite.set_attn_implementation({"sam": "flash_attention_2"})

    assert (
        composite.config._attn_implementation,
        shared._attn_implementation,
        sibling_cfg._attn_implementation,
        sam_cfg._attn_implementation,
    ) == before
    assert all(layer.self_attn.attn_implementation == "sdpa" for layer in composite.sam.encoder.layers)

    composite.set_attn_implementation({"": {"": {"": "eager"}}})
    assert composite.config._attn_implementation == "eager"
    assert shared._attn_implementation == "eager"

    composite.set_attn_implementation({"sam": "eager", "sub_a": "eager", "sub_b": "eager"})
    assert composite.sam.config._attn_implementation == "eager"
    assert all(layer.self_attn.attn_implementation == "eager" for layer in composite.sam.encoder.layers)
    assert all(
        layer.self_attn.attn_implementation == "eager"
        for layer in composite.sam.mask_decoder.transformer.layers
    )
    assert composite.sam.mask_decoder.transformer.final_attn_token_to_image.attn_implementation == "eager"
    assert sibling_cfg._attn_implementation == "sdpa"

    gemma_cfg = Gemma3Config(
        text_config={
            "vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8,
        },
        vision_config={
            "hidden_size": 16, "intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 2, "image_size": 4, "patch_size": 2,
        },
    )
    gemma = Gemma3ForConditionalGeneration(gemma_cfg)
    assert gemma.model.config is gemma.config
    with pytest.raises(ValueError, match="model"):
        gemma.set_attn_implementation({"": "eager", "model": "sdpa"})
    with pytest.raises(ValueError, match=r"text_config.*model\.language_model|model\.language_model.*text_config"):
        gemma.set_attn_implementation({"text_config": "eager", "model.language_model": "sdpa"})
    assert gemma.config._attn_implementation == "sdpa"
    assert gemma.config.text_config._attn_implementation == "sdpa"
    assert gemma.config.vision_config._attn_implementation == "sdpa"
    gemma.set_attn_implementation({"text_config": "eager"})
    assert gemma.config.text_config._attn_implementation == "eager"
    assert gemma.config.vision_config._attn_implementation == "sdpa"
    gemma.set_attn_implementation({"model.language_model": "sdpa"})
    assert gemma.config.text_config._attn_implementation == "sdpa"
    assert gemma.config.vision_config._attn_implementation == "sdpa"
    with pytest.raises(ValueError, match=r"model\.text_config.*text_config|text_config.*model\.text_config"):
        gemma.set_attn_implementation({"model": "eager", "text_config": "sdpa"})
    gemma.set_attn_implementation({"model": "eager"})
    assert gemma.config._attn_implementation == "eager"
    assert gemma.config.text_config._attn_implementation == "eager"
    assert gemma.config.vision_config._attn_implementation == "eager"


def test_sam_and_sam2_reject_paged_backends_without_mutating():
    from gptqmodel.models.ports.runtime.configuration import ConfigBase
    from gptqmodel.models.ports.runtime.model_base import ModelBase
    from gptqmodel.models.ports.sam.configuration import SamConfig
    from gptqmodel.models.ports.sam.modeling import SamModel
    from gptqmodel.models.ports.sam2.configuration import Sam2Config
    from gptqmodel.models.ports.sam2.modeling import Sam2Model
    from tests.module_tree.test_sam2_port import _TINY as _SAM2_TINY
    from tests.module_tree.test_sam_port import _TINY as _SAM_TINY

    class _DummyCfg(ConfigBase):
        model_type = "dummy_sam_wrap"

    class _SdpaSibling(ModelBase):
        _supports_sdpa = True

    class _Wrap(ModelBase):
        _supports_sdpa = True

        def __init__(self):
            super().__init__(_DummyCfg(attn_implementation="sdpa"))
            self.sam = SamModel(SamConfig(**_SAM_TINY))
            self.sam2 = Sam2Model(Sam2Config(**_SAM2_TINY))
            self.sibling = _SdpaSibling(_DummyCfg(attn_implementation="sdpa"))

    wrap = _Wrap()
    for bad in ("paged|sdpa", "paged|eager"):
        with pytest.raises(ValueError, match="does not support"):
            wrap.sam.set_attn_implementation(bad)
        assert wrap.sam.config._attn_implementation == "sdpa"
        assert all(layer.self_attn.attn_implementation == "sdpa" for layer in wrap.sam.encoder.layers)

        with pytest.raises(ValueError, match="does not support"):
            wrap.sam2.set_attn_implementation(bad)
        assert wrap.sam2.config._attn_implementation == "sdpa"
        assert all(block.self_attn.attn_implementation == "sdpa" for block in wrap.sam2.embeddings.blocks)
        assert all(layer.self_attn.attn_implementation == "sdpa" for layer in wrap.sam2.encoder.layers)
        assert all(
            layer.self_attn.attn_implementation == "sdpa"
            for layer in wrap.sam2.mask_decoder.transformer.layers
        )

        with pytest.raises(ValueError, match=r"does not support.*sam2"):
            wrap.set_attn_implementation({"sam2": bad, "sibling": "eager"})
        assert wrap.sam2.config._attn_implementation == "sdpa"
        assert wrap.sibling.config._attn_implementation == "sdpa"

    wrap.set_attn_implementation({"sam2": "eager"})
    assert wrap.sam2.config._attn_implementation == "eager"
    assert all(block.self_attn.attn_implementation == "eager" for block in wrap.sam2.embeddings.blocks)
    assert all(layer.self_attn.attn_implementation == "eager" for layer in wrap.sam2.encoder.layers)
    assert all(
        layer.self_attn.attn_implementation == "eager"
        for layer in wrap.sam2.mask_decoder.transformer.layers
    )
    assert wrap.sibling.config._attn_implementation == "sdpa"


def test_hrm_text_prefix_lm_rejects_flash_attn_without_mutating():
    from gptqmodel.models.ports.native.hrm_text.configuration_hrm_text import HrmTextConfig
    from gptqmodel.models.ports.native.hrm_text.modeling_hrm_text import HrmTextModel

    config = HrmTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        head_dim=8,
        num_hidden_layers=2,
        H_cycles=2,
        L_cycles=2,
        L_bp_cycles=[0, 2],
        prefix_lm=True,
        attn_implementation="sdpa",
    )
    model = HrmTextModel(config)
    for bad in ("flash_attention_2", "paged|flash_attention_2"):
        with pytest.raises(ValueError, match="prefix_lm"):
            model.set_attn_implementation(bad)
        assert model.config._attn_implementation == "sdpa"

    non_prefix = HrmTextModel(
        HrmTextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            head_dim=8,
            num_hidden_layers=2,
            H_cycles=2,
            L_cycles=2,
            L_bp_cycles=[0, 2],
            prefix_lm=False,
            attn_implementation="sdpa",
        )
    )
    non_prefix.set_attn_implementation("flash_attention_2")
    assert non_prefix.config._attn_implementation == "flash_attention_2"


def test_nested_shared_parent_derived_subconfig_and_musicgen_local_setter():
    from gptqmodel.models.ports.musicgen.composite import MusicgenForConditionalGeneration
    from gptqmodel.models.ports.runtime.configuration import ConfigBase
    from gptqmodel.models.ports.runtime.model_base import ModelBase
    from tests.test_musicgen_text_attention import _tiny_composite_config

    class _SubCfg(ConfigBase):
        model_type = "dummy_sub"

    class _ParentCfg(ConfigBase):
        model_type = "dummy_parent"
        sub_configs = {"decoder": _SubCfg}

        def __init__(self, **kwargs):
            self.decoder = kwargs.pop("decoder", None) or _SubCfg(attn_implementation="sdpa")
            super().__init__(**kwargs)

    class _Leaf(ModelBase):
        _supports_sdpa = True

    class _Mid(ModelBase):
        _supports_sdpa = True

        def __init__(self, cfg):
            super().__init__(cfg)
            self.decoder = _Leaf(_SubCfg(attn_implementation=cfg.decoder._attn_implementation))

    class _Outer(ModelBase):
        _supports_sdpa = True
        base_model_prefix = ""

        def __init__(self, cfg):
            super().__init__(cfg)
            self.mid = _Mid(cfg)
            self.mg = MusicgenForConditionalGeneration(_tiny_composite_config("sdpa"))

    outer = _Outer(_ParentCfg(attn_implementation="sdpa"))
    assert outer.mid.config is outer.config
    assert outer.mid.decoder.config is not outer.config.decoder

    outer.set_attn_implementation({"mid.decoder": "eager", "mg": "eager"})
    assert outer.mid.decoder.config._attn_implementation == "eager"
    assert outer.config.decoder._attn_implementation == "eager"
    assert outer.get_attn_implementation()["decoder"] == "eager"
    assert outer.mg.config._attn_implementation == "eager"
    assert outer.mg.decoder.config._attn_implementation == "eager"
    assert outer.mg.text_encoder.attn_implementation == "eager"
    assert all(layer.self_attn.attn_implementation == "eager" for layer in outer.mg.text_encoder.layers)

    outer.set_attn_implementation({"mg": {"": "sdpa"}})
    assert outer.mg.config._attn_implementation == "sdpa"
    assert outer.mg.text_encoder.attn_implementation == "sdpa"
    assert outer.mg.decoder.config._attn_implementation == "eager"

    with pytest.raises(ValueError, match=r"mg\.decoder"):
        outer.set_attn_implementation({"mg": "sdpa", "mg.decoder": "eager"})
    assert outer.mg.config._attn_implementation == "sdpa"
    assert outer.mg.text_encoder.attn_implementation == "sdpa"
    assert outer.mg.decoder.config._attn_implementation == "eager"

    outer.set_attn_implementation({"decoder": "sdpa"})
    assert outer.mid.decoder.config._attn_implementation == "sdpa"
    assert outer.config.decoder._attn_implementation == "sdpa"
    assert outer.get_attn_implementation()["decoder"] == "sdpa"

    class _EagerLeaf(ModelBase):
        _supports_sdpa = False

    class _EagerMid(ModelBase):
        _supports_sdpa = True

        def __init__(self, cfg):
            super().__init__(cfg)
            self.decoder = _EagerLeaf(_SubCfg(attn_implementation="eager"))

    class _EagerOuter(ModelBase):
        _supports_sdpa = True
        base_model_prefix = ""

        def __init__(self, cfg):
            super().__init__(cfg)
            self.mid = _EagerMid(cfg)

    eager_outer = _EagerOuter(_ParentCfg(attn_implementation="sdpa"))
    eager_outer._sync_derived_subconfig_attn()
    assert eager_outer.get_attn_implementation()["decoder"] == "eager"
    with pytest.raises(ValueError, match=r"does not support scaled_dot_product_attention.*decoder"):
        eager_outer.set_attn_implementation({"decoder": "sdpa"})
    assert eager_outer.mid.decoder.config._attn_implementation == "eager"
    assert eager_outer.config.decoder._attn_implementation == "eager"
