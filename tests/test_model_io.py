# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint selection and serialization belong to the public load/save pair."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel import DtypeConfig, GPTQModel, ModelConfig, PlacementConfig, Processor, Tokenizer
from gptqmodel.models import auto
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.ports.runtime import GenerationConfig


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("auth", [None, "fixture-credential"])
def test_load_classifies_once_and_uses_the_selected_definition(tmp_path, monkeypatch, packed, auth):
    config = SimpleNamespace(model_type="llama")
    calls = []
    result = SimpleNamespace(log_budget=lambda: None)

    def read(path, **kwargs):
        assert kwargs.get("token") == auth
        calls.append(path)
        return config

    def dispatch(**kwargs):
        selection = kwargs[auto.INTERNAL_CHECKPOINT_SELECTION_KWARG]
        assert selection.hub_kwargs.get("token") == auth
        assert "token" not in selection.persisted_kwargs
        assert kwargs["device"] == "cpu"
        assert kwargs["dtype"] == torch.float32
        return result

    definition = SimpleNamespace(**{"_load_quantized" if packed else "_load_source": dispatch})
    monkeypatch.setattr(auto, "load_model_config", read)
    monkeypatch.setattr(auto, "native_floatx_source_format", lambda *args, **kwargs: None)
    monkeypatch.setattr(auto, "_is_supported_quantization_config", lambda cfg: packed)
    monkeypatch.setattr(auto, "select_model_definition", lambda name, cfg: definition)
    assert GPTQModel.load(src=tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), auth=auth) is result
    assert calls == [str(tmp_path)]


@pytest.mark.parametrize("loader", [GPTQModel, ModelConfig, Tokenizer, Processor, GenerationConfig])
@pytest.mark.parametrize("auth", [True, False])
def test_boolean_auth_fails_before_checkpoint_resolution(loader, auth, tmp_path):
    with pytest.raises(TypeError, match="auth must be a credential string"):
        loader.load(src=tmp_path, auth=auth)


def test_wrapper_exposes_only_its_own_checkpoint_interface():
    wrapper = object.__new__(BaseQModel)
    torch.nn.Module.__init__(wrapper)
    names = ("from_pretrained", "from_quantized", "from_config", "save_pretrained",
             "save_quantized", "save_quantized_embeddings")
    wrapper.model = SimpleNamespace(**dict.fromkeys(names, object()), custom_attribute=42)
    assert wrapper.custom_attribute == 42
    assert callable(wrapper.save)
    for name in names:
        assert not hasattr(GPTQModel, name)
        assert not hasattr(wrapper, name)


def test_quantization_config_round_trip(tmp_path):
    from gptqmodel import GPTQConfig, QuantizeConfig

    config = GPTQConfig(bits=4, group_size=64)
    config.save(dst=tmp_path)
    restored = QuantizeConfig.load(src=tmp_path)
    assert (restored.bits, restored.group_size) == (4, 64)


def test_native_assets_round_trip(tmp_path):
    from gptqmodel import ConfigBase, TokenizerBase
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from tests.tiny_remote_models import build_wordlevel_tokenizer

    metadata = {"AutoConfig": "custom_config.DemoConfig"}
    LlamaConfig(auto_map=metadata.copy(), vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=2).save(dst=tmp_path)
    tokenizer = build_wordlevel_tokenizer()
    tokenizer.save(dst=tmp_path)

    assert not list(tmp_path.rglob("*.py"))
    config = ModelConfig.load(src=tmp_path, auth="fixture-credential")
    assert isinstance(config, ConfigBase)
    assert "fixture-credential" not in config.to_json_string()
    assert config.hidden_size == 16
    assert config.auto_map == metadata
    restored = Tokenizer.load(src=tmp_path, auth="fixture-credential")
    assert isinstance(restored, TokenizerBase)
    assert isinstance(restored, type(tokenizer))
    assert restored.encode("hello world") == tokenizer.encode("hello world")
    assert restored.get_vocab() == tokenizer.get_vocab()


def test_definition_tokenizer_auth(tmp_path):
    from gptqmodel.models.ports.native.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig
    from gptqmodel.utils.loading import load_tokenizer
    from tests.tiny_remote_models import build_wordlevel_tokenizer

    tokenizer = build_wordlevel_tokenizer()
    tokenizer.save(dst=tmp_path)
    config = Qwen2AudioConfig()
    config.save(dst=tmp_path)
    local = load_tokenizer(tmp_path, model_config=config, token="fixture-credential")
    assert local.get_vocab() == tokenizer.get_vocab()


@pytest.mark.parametrize("filename", ["generation_config.json", "config.json"])
def test_generation_settings_follow_checkpoint_subfolder(tmp_path, filename, monkeypatch):
    from gptqmodel.models.ports.clover_moe.modeling_clover_moe import CloverMoeModelLM
    from gptqmodel.models.ports.native.diffusion_gemma.generation_diffusion_gemma import DiffusionGemmaGenerationMixin
    from gptqmodel.models.ports.runtime import generation_config
    from gptqmodel.models.ports.runtime.generation_mixin import GenerationMixin

    folder = tmp_path / "snapshot"
    folder.mkdir()
    (folder / filename).write_text('{"eos_token_id": 37}', encoding="utf-8")
    options = {"subfolder": folder.name, "local_files_only": True, "auth": "fixture-credential"}
    cached_file = generation_config.cached_file
    requests = []

    def resolve(src, name, **kwargs):
        requests.append((name, kwargs["token"]))
        return cached_file(src, name, **kwargs)

    monkeypatch.setattr(generation_config, "cached_file", resolve)
    for port in (GenerationMixin, CloverMoeModelLM, DiffusionGemmaGenerationMixin):
        model = SimpleNamespace(
            can_generate=lambda: True,
            generation_config=GenerationConfig(eos_token_id=23),
            generation_config_class=getattr(port, "generation_config_class", GenerationConfig),
        )
        requests.clear()
        port.configure_generation(model, None, str(tmp_path), download_kwargs=options)
        uses_default = port is DiffusionGemmaGenerationMixin and filename == "config.json"
        expected = [("generation_config.json", options["auth"])]
        if filename == "config.json" and not uses_default:
            expected.append((filename, options["auth"]))
        assert requests == expected
        assert options["auth"] not in model.generation_config.to_json_string()
        assert model.generation_config.eos_token_id == (23 if uses_default else 37)


def test_model_base_detects_inherited_generation_capabilities():
    from gptqmodel import ModelBase
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM, LlamaModel

    class Decoder(LlamaForCausalLM):
        pass

    assert issubclass(LlamaModel, ModelBase)
    assert issubclass(Decoder, ModelBase)
    assert not LlamaModel.can_generate()
    assert Decoder.can_generate()
