# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import importlib
import json
from pathlib import Path

import pytest
import torch
from huggingface_hub.errors import StrictDataclassClassValidationError, StrictDataclassFieldValidationError

from gptqmodel import ConfigBase
from gptqmodel.models.ports.moss_transcribe_diarize import MossTranscribeDiarizeAudioConfig
from gptqmodel.models.ports.native.bart.configuration_bart import BartConfig
from gptqmodel.models.ports.native.gpt2.configuration_gpt2 import GPT2Config
from gptqmodel.models.ports.native.lfm3.configuration_lfm3 import Lfm3Config
from gptqmodel.models.ports.native.llava.configuration_llava import LlavaConfig
from gptqmodel.models.ports.native.qwen2.configuration_qwen2 import Qwen2Config
from gptqmodel.models.ports.native.voxtral.configuration_voxtral import VoxtralConfig


def test_model_geometry_precedes_family_normalization_and_round_trips(tmp_path):
    widths = {"hidden_size": 64, "intermediate_size": 128, "head_dim": 16}
    legacy = {"vocab_size": 96, "num_hidden_layers": 4}
    modern = {"vocab": 96, "layers_hidden": 4}
    original = Lfm3Config(**legacy, **widths)
    config = Lfm3Config(**modern, **widths)
    assert config.to_dict() == original.to_dict()
    assert modern.items() <= vars(config).items()
    assert legacy.keys().isdisjoint(vars(config))
    assert config.layer_types == ["conv", "conv", "full_attention", "conv"]
    config.save(tmp_path)
    checkpoint = json.loads((tmp_path / "config.json").read_text())
    assert legacy.items() <= checkpoint.items() and widths.items() <= checkpoint.items()
    assert modern.keys().isdisjoint(checkpoint)
    assert Lfm3Config.load(tmp_path).to_dict() == original.to_dict()

    # An old minimal checkpoint derives its schedule after applying a canonical loader override.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "lfm3", **legacy, **widths}))
    overridden = Lfm3Config.load(tmp_path, layers_hidden=2)
    assert overridden.layers_hidden == len(overridden.layer_types) == 2


def test_family_aliases_mutation_and_constructor_conflicts():
    config = GPT2Config(layers_hidden=2)
    assert config.n_layer == config.layers_hidden == config.num_hidden_layers == 2
    config.num_hidden_layers = 3
    assert config.layers_hidden == config.n_layer == config.to_dict()["n_layer"] == 3
    for duplicate in ("num_hidden_layers", "n_layer"):
        with pytest.raises(ValueError, match="Conflicting"):
            GPT2Config(layers_hidden=2, **{duplicate: 3})
    with pytest.raises(StrictDataclassFieldValidationError):
        config.layers_hidden = "bad"


def test_nested_checkpoint_and_per_layer_names(tmp_path):
    composite = LlavaConfig(text_config={"model_type": "llama", "layers_hidden": 2, "vocab": 96})
    supplied = ConfigBase(model_type="llama", num_hidden_layers=3, vocab_size=128)
    assert LlavaConfig(text_config=supplied).text_config.layers_hidden == 3
    composite.save(tmp_path)
    wire = json.loads((tmp_path / "config.json").read_text())["text_config"]
    assert wire["num_hidden_layers"] == 2 and wire["vocab_size"] == 96
    assert "layers_hidden" not in wire and "vocab" not in wire
    assert LlavaConfig.load(tmp_path).text_config.layers_hidden == 2
    assert LlavaConfig.load(tmp_path, text_config={"layers_hidden": 3}).text_config.layers_hidden == 3
    assert VoxtralConfig(text_config={"layers_hidden": 2, "vocab": 96}).text_config.layers_hidden == 2

    for field in ("vocab", "vocab_size"):
        config = Qwen2Config(layers_hidden=2, vocab=32)
        config.per_layer_config = {1: {field: 64}}
        with pytest.raises(RuntimeError, match="per-layer"):
            _ = config.vocab
        assert [part.vocab for part in config.per_layer_config] == [32, 64]
        assert config.to_dict()["per_layer_config"] == {"1": {"vocab_size": 64}}


def test_flat_encoder_decoder_config_projects_its_own_layer_count():
    config = BartConfig(encoder_layers=3, decoder_layers=2)
    assert config.layers_hidden == config.get_text_config(encoder=True).layers_hidden == 3
    assert config.get_text_config(decoder=True).layers_hidden == 2
    assert config.to_dict()["encoder_layers"] == 3 and config.to_dict()["decoder_layers"] == 2
    extended = MossTranscribeDiarizeAudioConfig(layers_hidden=2)
    assert extended.to_dict()["encoder_layers"] == 2
    assert "layers_hidden" not in extended.to_dict()


@pytest.mark.parametrize("omni_port", [False, True])
def test_direct_native_constructor_normalizes_generic_config(omni_port):
    import inspect

    import torch

    if omni_port:
        from gptqmodel.models.ports.lfm3_omni.configuration_lfm3 import Lfm3Config as LocalConfig
        from gptqmodel.models.ports.lfm3_omni.modeling_lfm3 import Lfm3Model
    else:
        from gptqmodel.models.ports.native.lfm3.configuration_lfm3 import Lfm3Config as LocalConfig
        from gptqmodel.models.ports.native.lfm3.modeling_lfm3 import Lfm3Model

    supplied = ConfigBase(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2, head_dim=16,
        num_attention_heads=4, num_key_value_heads=2, layer_types=["conv", "full_attention"],
        pad_token_id=0, bos_token_id=1, eos_token_id=2, attn_implementation="eager",
    )
    original = supplied.to_dict()
    owned = LocalConfig.from_dict(original, attn_implementation="eager")
    reference = Lfm3Model(owned).eval()
    model = Lfm3Model(config=supplied).eval()
    assert reference.config is owned and type(model.config) is LocalConfig
    assert model.config.layers_hidden == len(model.layers) == 2 and model.config.vocab == 96
    assert model.config._attn_implementation == "eager"
    assert supplied.to_dict() == original
    assert next(iter(inspect.signature(Lfm3Model).parameters)) == "config"
    model.load_state_dict(reference.state_dict(), strict=True)
    ids = torch.tensor([[1, 4, 6]])
    with torch.no_grad():
        torch.testing.assert_close(model(ids).last_hidden_state, reference(ids).last_hidden_state, atol=0, rtol=0)


@pytest.mark.parametrize(
    "family",
    ["lfm3", "nemotron_h", "afmoe", "ernie4_5_vl_moe_text"],
)
def test_direct_native_construction_from_external_metadata(family):
    pytest.importorskip("transformers")
    prefix = "gptqmodel.models.ports.native."
    if family == "lfm3":
        from transformers import Lfm3Config as FrameworkConfig

        supplied = FrameworkConfig(
            vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2, head_dim=16,
            num_attention_heads=4, num_key_value_heads=2, layer_types=["conv", "full_attention"],
            pad_token_id=0, bos_token_id=1, eos_token_id=2, attn_implementation="eager",
        )
        config_module, config_name = "lfm3.configuration_lfm3", "Lfm3Config"
        model_module, model_name = "lfm3.modeling_lfm3", "Lfm3ForCausalLM"
    elif family == "nemotron_h":
        from transformers import NemotronHConfig as FrameworkConfig

        supplied = FrameworkConfig(
            vocab_size=96, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, intermediate_size=64, mamba_d_state=8, mamba_d_conv=2,
            mamba_expand=2, mamba_n_groups=1, mamba_d_head=8, mamba_n_heads=4,
            layers_block_type=["mamba", "attention"], max_position_embeddings=64,
            pad_token_id=0, bos_token_id=1, eos_token_id=2, attn_implementation="eager",
        )
        config_module, config_name = "nemotron_h.configuration_nemotron_h", "NemotronHConfig"
        model_module, model_name = "nemotron_h.modeling_nemotron_h", "NemotronHForCausalLM"
    elif family == "afmoe":
        from transformers import AfmoeConfig as FrameworkConfig

        supplied = FrameworkConfig(
            vocab_size=96, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, intermediate_size=64, moe_intermediate_size=16,
            num_experts=4, num_experts_per_tok=2, pad_token_id=0, bos_token_id=1,
            eos_token_id=2, attn_implementation="eager",
        )
        config_module, config_name = "afmoe.configuration_afmoe", "AfmoeConfig"
        model_module, model_name = "afmoe.modeling_afmoe", "AfmoeForCausalLM"
    else:
        from transformers import Ernie4_5_VLMoeTextConfig as FrameworkConfig

        supplied = FrameworkConfig(
            vocab_size=96, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, intermediate_size=64, moe_intermediate_size=[32, 16],
            moe_num_experts=4, moe_k=2, pad_token_id=0, bos_token_id=1, eos_token_id=2,
            attn_implementation="eager",
        )
        config_module, config_name = (
            "ernie4_5_vl_moe.configuration_ernie4_5_vl_moe", "Ernie4_5_VLMoeTextConfig",
        )
        model_module, model_name = (
            "ernie4_5_vl_moe.modeling_ernie4_5_vl_moe", "Ernie4_5_VLMoeTextModel",
        )

    local_config_class = getattr(importlib.import_module(prefix + config_module), config_name)
    model_class = getattr(importlib.import_module(prefix + model_module), model_name)
    original = supplied.to_dict()
    config = local_config_class.from_dict(supplied.to_dict(), attn_implementation="eager")
    model = model_class(config)

    assert model.config is config
    assert type(model.config) is local_config_class
    assert supplied.to_dict() == original
    assert model.config.vocab == 96
    assert model.config.layers_hidden == 2
    assert model.config._attn_implementation == "eager"


def test_direct_native_constructor_leaves_unrelated_config_untouched():
    from gptqmodel.models.ports.native.lfm3.modeling_lfm3 import Lfm3Model

    class Foreign:
        calls = 0

        def to_dict(self):
            type(self).calls += 1
            return {
                "vocab_size": 96, "hidden_size": 64, "intermediate_size": 128,
                "num_hidden_layers": 2, "head_dim": 16, "num_attention_heads": 4,
                "num_key_value_heads": 2, "layer_types": ["conv", "full_attention"],
                "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
            }

    source = Foreign()
    assert Lfm3Model._normalize_constructor_config(source) is source
    assert Foreign.calls == 0
    with pytest.raises(AttributeError):
        Lfm3Model(source)
    assert Foreign.calls == 0


def test_direct_native_constructor_preserves_nested_package_config_implementations():
    from gptqmodel.models.ports.native.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig
    from gptqmodel.models.ports.native.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForConditionalGeneration

    fixture = Path(__file__).parent / "fixtures" / "ports" / "native_parity" / "qwen3_5_moe.json"
    payload = json.loads(fixture.read_text())["config"]
    attn_implementation = {"": "sdpa", "text_config": "eager", "vision_config": "sdpa"}
    experts_implementation = {"": "grouped_mm", "text_config": "eager"}
    class NestedConfig(ConfigBase):
        sub_configs = {"text_config": ConfigBase, "vision_config": ConfigBase}

    supplied = NestedConfig(
        **{
            **payload,
            "text_config": ConfigBase.from_dict(payload["text_config"]),
            "vision_config": ConfigBase.from_dict(payload["vision_config"]),
        },
    )
    supplied._attn_implementation = attn_implementation
    supplied._experts_implementation = experts_implementation
    original = supplied.to_dict()

    model = Qwen3_5MoeForConditionalGeneration(supplied).eval()
    assert type(model.config) is Qwen3_5MoeConfig
    assert model.get_attn_implementation() == attn_implementation
    assert model.model.language_model.config._experts_implementation == "eager"
    assert model.config._experts_implementation == "grouped_mm"
    assert supplied.to_dict() == original
    assert supplied.text_config._attn_implementation == "eager"
    assert supplied.text_config._experts_implementation == "eager"

    owned = Qwen3_5MoeConfig.from_dict(
        payload, attn_implementation=attn_implementation, experts_implementation=experts_implementation,
    )
    reference = Qwen3_5MoeForConditionalGeneration(owned).eval()
    model.load_state_dict(reference.state_dict(), strict=True)
    ids = torch.tensor([[12, 14, 19, 21]])
    with torch.inference_mode():
        torch.testing.assert_close(model(ids, use_cache=False).logits, reference(ids, use_cache=False).logits, atol=0, rtol=0)


def test_query_and_kv_counts_survive_save_and_alias_mutation(tmp_path):
    from gptqmodel.models.ports.native.qwen2.modeling_qwen2 import Qwen2Attn

    for kv in (1, 2, 8):
        config = Qwen2Config(hidden_size=64, attn_heads=8, kv_heads=kv)
        assert vars(config)["attn_heads"] == 8 and vars(config)["kv_heads"] == kv
        assert not {"num_attention_heads", "num_key_value_heads"} & vars(config).keys()
        config.save(tmp_path)
        wire = json.loads((tmp_path / "config.json").read_text())
        assert wire["num_attention_heads"] == 8 and wire["num_key_value_heads"] == kv
        assert {"attn_heads", "kv_heads"}.isdisjoint(wire)
        loaded = Qwen2Config.load(tmp_path)
        assert loaded.kv_heads == kv
        attn = Qwen2Attn(loaded, layer_idx=0)
        assert attn.kv_groups == 8 // kv
        assert attn.k.out_features == attn.v.out_features == kv * attn.head_dim

    alias = GPT2Config(attn_heads=4)
    alias.n_head = 8
    assert alias.attn_heads == alias.num_attention_heads == 8
    with pytest.raises(StrictDataclassFieldValidationError):
        alias.num_attention_heads = "invalid"


def test_shared_and_independent_model_counts():
    from gptqmodel.models.ports.native.falcon.configuration_falcon import FalconConfig
    from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
    from gptqmodel.models.ports.native.whisper.configuration_whisper import WhisperConfig

    whisper = WhisperConfig(attn_heads=4, decoder_attention_heads=8)
    assert whisper.kv_heads == whisper.encoder_attention_heads == 4
    assert whisper.to_dict()["decoder_attention_heads"] == 8
    with pytest.raises(ValueError, match="Conflicting"):
        WhisperConfig(attn_heads=4, num_key_value_heads=2)

    falcon = FalconConfig(attn_heads=8, configured_kv_heads=4, multi_query=True)
    assert falcon.configured_kv_heads == 4 and falcon.kv_heads == 1
    assert falcon.to_dict()["num_kv_heads"] == 4 and falcon.to_dict()["num_key_value_heads"] == 1

    moe = Qwen3MoeConfig(experts=8, experts_per_token=2, labels=3)
    assert moe.to_dict()["num_local_experts"] == 8 and moe.to_dict()["num_experts_per_tok"] == 2
    assert len(moe.id2label) == moe.labels == 3
    with pytest.raises(ValueError, match="Conflicting"):
        Qwen3MoeConfig(local_experts=4, experts=8)


def test_nested_count_override_resolves_legacy_model_type_first():
    from gptqmodel.models.ports.native.exaone4_5.configuration_exaone4_5 import Exaone4_5_Config
    from gptqmodel.models.ports.native.kimi_k25.configuration_kimi_k25 import Kimi_K25Config

    for cls, released, current in (
        (Exaone4_5_Config, "exaone4_5_text", "exaone4"),
        (Kimi_K25Config, "kimi_k2", "deepseek_v3"),
    ):
        text = {"model_type": released, "attn_heads": 8, "kv_heads": 4}
        config = cls(text_config=text)
        assert text["model_type"] == released
        assert config.text_config.model_type == current
        assert config.text_config.kv_heads == 4
        assert config.to_dict()["text_config"]["num_attention_heads"] == 8


@pytest.mark.parametrize("field", ["layers_hidden", "num_hidden_layers"])
def test_nested_geometry_override_precedes_qwen_schedule_construction(tmp_path, field):
    from gptqmodel.models.ports.native.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from gptqmodel.models.ports.native.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    fixture = Path(__file__).parent / "fixtures" / "ports" / "native_parity" / "qwen3_5.json"
    payload = json.loads(fixture.read_text())["config"]
    text = payload["text_config"]
    text["num_hidden_layers"] = 4
    text.pop("layer_types", None)
    (tmp_path / "config.json").write_text(json.dumps(payload))

    original = Qwen3_5Config.load(tmp_path)
    assert len(original.text_config.layer_types) == 4

    overridden = Qwen3_5Config.load(tmp_path, text_config={field: 2})
    expected = Qwen3_5Config.from_dict({**payload, "text_config": {**text, "num_hidden_layers": 2}})
    assert overridden.text_config.to_dict() == expected.text_config.to_dict()
    model = Qwen3_5ForConditionalGeneration(overridden)
    assert len(model.model.language_model.layers) == 2


def test_nested_geometry_override_keeps_explicit_checkpoint_schedule():
    from gptqmodel.models.ports.native.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

    saved = {"text_config": {"num_hidden_layers": 4, "layer_types": ["linear_attention"] * 4}}
    with pytest.raises(StrictDataclassClassValidationError, match="num_hidden_layers"):
        Qwen3_5Config.from_dict(saved, text_config={"layers_hidden": 2})
    schedule = ["linear_attention", "full_attention"]
    config = Qwen3_5Config.from_dict(saved, text_config={"layers_hidden": 2, "layer_types": schedule})
    assert config.text_config.layer_types == schedule
    assert saved["text_config"]["layer_types"] == ["linear_attention"] * 4


@pytest.mark.parametrize(
    ("family", "architecture"),
    [
        ("minicpmv4_6", "MiniCPMV4_6ForConditionalGeneration"),
        ("llava", "LlavaForConditionalGeneration"),
        ("lfm2_vl", "Lfm2VlForConditionalGeneration"),
        ("idefics2", "Idefics2ForConditionalGeneration"),
    ],
)
def test_inherited_image_generation_constructor_normalizes_nested_config(family, architecture):
    fixture = Path(__file__).parent / "fixtures" / "ports" / "native_parity" / f"{family}.json"
    spec = json.loads(fixture.read_text())
    model_module = importlib.import_module(f"gptqmodel.models.ports.native.{family}.modeling_{family}")
    model_class = getattr(model_module, architecture)
    supplied = ConfigBase.from_dict(spec["config"])
    original = supplied.to_dict()
    native_config = model_class.config_class.from_dict(spec["config"])
    reference = model_class(native_config).eval()
    actual = model_class(config=supplied).eval()
    assert supplied.to_dict() == original
    assert reference.config is native_config
    assert type(actual.config) is type(native_config)
    assert type(actual.config.text_config) is type(native_config.text_config)
    actual.load_state_dict(reference.state_dict(), strict=True)
    ids = torch.tensor([[12, 14, 19, 21]])
    with torch.inference_mode():
        torch.testing.assert_close(
            actual(ids, use_cache=False).logits, reference(ids, use_cache=False).logits, atol=0, rtol=0,
        )


def test_attn_heads_aliases_are_ingress_only():
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    fields = {"attention_heads": 4, "num_attention_heads": 4, "attn_heads": 4}
    config = Qwen2Config(**fields)
    assert config.attn_heads == 4
    assert vars(config).keys() & fields.keys() == {"attn_heads"}
    assert config.to_dict().keys() & fields.keys() == {"num_attention_heads"}
    assert model_dimensions(fields) == {"attn_heads": 4}
    assert checkpoint_dimensions({"attn_heads": 4}) == {"num_attention_heads": 4}
    for alias in ("attention_heads", "num_attention_heads"):
        conflicting = {**fields, alias: 8}
        with pytest.raises(ValueError, match="Conflicting"):
            Qwen2Config(**conflicting)
        with pytest.raises(ValueError, match="Conflicting"):
            model_dimensions(conflicting)
