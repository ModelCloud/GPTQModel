# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify save dispatch and round trips for each checkpoint layout."""

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

from gptqmodel import (
    CalibrationConfig,
    DtypeConfig,
    GPTQModel,
    PlacementConfig,
    QuantizeEmbed,
    SaveConfig,
    ShardConfig,
)
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.writer import _embedding_module_names_for_save
from gptqmodel.nn_modules.qlinear.torch import TorchQuantEmbeddings
from gptqmodel.quantization import QuantizeConfig
from tests.tiny_remote_models import build_wordlevel_tokenizer


def _calibration_texts(count: int = 8):
    return [
        " ".join(["the quick brown fox"] * (1 + index % 3))
        for index in range(count)
    ]


def _saved_tensor_keys(directory: str | Path) -> set[str]:
    keys = set()
    for path in sorted(Path(directory).glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys.update(handle.keys())
    return keys


def _saved_tensors(directory: str | Path) -> dict[str, torch.Tensor]:
    tensors = {}
    for path in sorted(Path(directory).glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                tensors[key] = handle.get_tensor(key)
    return tensors


def test_embedding_module_names_follow_checkpoint_key_mapping():
    """Saved embedding metadata uses the same keys as the serialized tensors."""
    model = torch.nn.Module()
    language_model = torch.nn.Module()
    embedding = TorchQuantEmbeddings.__new__(TorchQuantEmbeddings)
    torch.nn.Module.__init__(embedding)
    language_model.embed_tokens = embedding
    model.language_model = language_model

    def checkpoint_key(name: str) -> str:
        if name.startswith("language_model.embed_tokens."):
            return name.replace("language_model.embed_tokens.", "model.embed_tokens.", 1)
        return name

    # A hook may redirect the dense leaf independently of the packed payload.
    def packed_key(name: str) -> str:
        return checkpoint_key(name) if name.endswith(".qweight") else name

    assert _embedding_module_names_for_save(model, packed_key) == [
        "model.embed_tokens"
    ]


@pytest.fixture
def tiny_dense(tmp_path: Path) -> Path:
    destination = tmp_path / "dense"
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(destination)
    build_wordlevel_tokenizer().save(destination)
    return destination


def _stub(*, quantized: bool, replacement_only: bool = False) -> BaseQModel:
    model = object.__new__(BaseQModel)
    torch.nn.Module.__init__(model)
    model._warn_fused_unit_dynamic_overrides = lambda: None
    model.quantized = quantized
    model._model_free_weight_only_replacements_only = replacement_only
    return model


def test_save_dense_delegates_to_native_writer(tmp_path):
    """A dense wrapper has no quantized writer; the HF model owns the save."""

    model = _stub(quantized=False)
    calls = {}

    class _NativeModel:
        def save(self, save_dir, **kwargs):
            calls["save_dir"] = save_dir
            calls["kwargs"] = kwargs
            return "native-result"

    model.model = _NativeModel()
    model._save_quantized = lambda **_kwargs: pytest.fail(
        "a dense model must not be routed to save_quantized"
    )

    result = model.save(dst=str(tmp_path / "dense"), config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="1MB")))

    assert result == "native-result"
    assert calls == {
        "save_dir": str(tmp_path / "dense"),
        "kwargs": {"config": SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="1MB"))},
    }


def test_save_replacement_uses_module_replacement_writer(tmp_path):
    """A weight-only replacement must keep its packed endpoint payload."""

    model = _stub(quantized=True, replacement_only=True)
    captured = {}
    model._save_module_replacements = lambda **kwargs: captured.update(kwargs) or "replacement-result"
    model._save_quantized = lambda **_kwargs: pytest.fail(
        "a module-replacement checkpoint must not be routed to save_quantized"
    )

    model.save(
        dst=str(tmp_path / "replacement"), config=SaveConfig(quantizer="test-quantizer:1.0")
    )

    assert captured["dst"] == str(tmp_path / "replacement")
    assert captured["quantizer"] == "test-quantizer:1.0"


def test_save_ordinary_quantized_redirects_to_save_quantized(tmp_path):
    """The existing quantized redirect is unchanged."""

    model = _stub(quantized=True)
    captured = {}
    model._save_quantized = lambda **kwargs: captured.update(kwargs) or "quantized-result"
    model._save_module_replacements = lambda **_kwargs: pytest.fail(
        "an ordinary quantized model must not use the module-replacement writer"
    )

    model.save(dst=str(tmp_path / "quantized"), config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="2MB")))

    assert captured["dst"] == str(tmp_path / "quantized")
    assert captured["shard"] == ShardConfig(layout="flat", max_shard_size="2MB")


def test_dense_save_matches_native_writer(
    tiny_dense: Path, tmp_path: Path
):
    """The wrapper writes the same dense layout as the wrapped model."""

    wrapper = GPTQModel.load(str(tiny_dense), placement=PlacementConfig(device="cpu", plan="cpu"))
    assert wrapper.quantized is False

    native_dir = tmp_path / "native"
    wrapper.model.save(str(native_dir))
    native_keys = _saved_tensor_keys(native_dir)
    native_state = LlamaForCausalLM.from_pretrained(str(native_dir)).state_dict()

    ids = torch.tensor([[4, 5, 6, 7]])
    with torch.inference_mode():
        expected = wrapper.model(input_ids=ids).logits

    output = tmp_path / "saved"
    wrapper.save(dst=output, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="8KB"), meta={"run": "dense"}))
    shards = list(output.glob("*.safetensors"))
    assert len(shards) > 1
    for shard in shards:
        with safe_open(shard, framework="pt") as handle:
            assert handle.metadata() == {"format": "pt", "run": "dense"}

    assert _saved_tensor_keys(output) == native_keys
    reloaded = LlamaForCausalLM.from_pretrained(str(output))
    for key, tensor in native_state.items():
        torch.testing.assert_close(reloaded.state_dict()[key], tensor, rtol=0, atol=0)
    with torch.inference_mode():
        torch.testing.assert_close(reloaded(input_ids=ids).logits, expected, rtol=0, atol=0)


def test_requantized_input_embedding_keeps_packed_layout_through_save(
    tiny_dense: Path, tmp_path: Path
):
    """A requantized embedding must not fall back to the dense tensor."""

    quantized_dir = tmp_path / "quantized"
    quantizer = GPTQModel.load(
        str(tiny_dense), quantization=QuantizeConfig(bits=4, group_size=32), placement=PlacementConfig(device="cpu")
    )
    quantizer.quantize(CalibrationConfig(dataset=_calibration_texts(), batch_size=2))
    quantizer.save(str(quantized_dir))
    initial_config = json.loads((quantized_dir / "quantize_config.json").read_text(encoding="utf-8"))
    assert initial_config["meta"]["embedding_modules"] == []
    del quantizer

    model = GPTQModel.load(str(quantized_dir), placement=PlacementConfig(device="cpu"))
    dynamic = dict(model.quantize_config.dynamic or {})
    dynamic[model.get_input_embeddings_name()] = {
        "bits": 4,
        "group_size": 32,
        "sym": True,
        "desc_act": False,
    }
    model.quantize_config.dynamic = dynamic
    model.quantize_config.pack_impl = "original"
    model.requantize(
        CalibrationConfig(dataset=_calibration_texts(), batch_size=2),
        embed=QuantizeEmbed.INPUT,
    )
    assert isinstance(model.get_input_embeddings(), TorchQuantEmbeddings)
    assert model._model_free_weight_only_replacements_only is True

    source_tensors = _saved_tensors(quantized_dir)
    non_embedding_tensors = {
        key: value
        for key, value in source_tensors.items()
        if not key.startswith("model.token_embedding.")
    }
    ids = torch.tensor([[4, 5, 6, 7]])
    with torch.inference_mode():
        expected = model.model(input_ids=ids).logits

    output = tmp_path / "replacement"
    model.save(str(output))

    saved_quantize_config = json.loads(
        (output / "quantize_config.json").read_text(encoding="utf-8")
    )
    saved_model_config = json.loads(
        (output / "config.json").read_text(encoding="utf-8")
    )
    expected_embedding_modules = ["model.token_embedding"]
    assert (
        saved_quantize_config["meta"]["embedding_modules"]
        == expected_embedding_modules
    )
    assert (
        saved_model_config["quantization_config"]["meta"]["embedding_modules"]
        == expected_embedding_modules
    )

    keys = _saved_tensor_keys(output)
    for suffix in ("g_idx", "qweight", "qzeros", "scales"):
        assert f"model.token_embedding.{suffix}" in keys
    assert "model.token_embedding.weight" not in keys

    saved_tensors = _saved_tensors(output)
    for key, tensor in non_embedding_tensors.items():
        assert key in saved_tensors
        torch.testing.assert_close(saved_tensors[key], tensor, rtol=0, atol=0)

    reloaded = GPTQModel.load(str(output), placement=PlacementConfig(device="cpu"))
    assert isinstance(reloaded.get_input_embeddings(), TorchQuantEmbeddings)
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded.model(input_ids=ids).logits,
            expected,
            rtol=0,
            atol=2e-3,
        )


    # A published source can use a different key from the runtime module.
    # Replacing only the output head must retain the untouched input table's key.
    published_prefix = "model.embed_tokens"
    published_tensors = {
        key.replace("model.token_embedding.", f"{published_prefix}.", 1): value
        for key, value in saved_tensors.items()
    }
    save_file(published_tensors, str(output / "model.safetensors"), metadata={"format": "pt"})
    reloaded = GPTQModel.load(str(output), placement=PlacementConfig(device="cpu"))
    assert isinstance(reloaded.get_input_embeddings(), TorchQuantEmbeddings)
    reloaded.requantize(
        CalibrationConfig(dataset=_calibration_texts(), batch_size=2),
        embed=QuantizeEmbed.OUTPUT,
    )

    head_replacement = tmp_path / "head-replacement"
    reloaded.save(str(head_replacement))
    head_config = json.loads((head_replacement / "quantize_config.json").read_text(encoding="utf-8"))
    assert head_config["meta"]["embedding_modules"] == [published_prefix]
    updated_tensors = _saved_tensors(head_replacement)
    for suffix in ("g_idx", "qweight", "qzeros", "scales"):
        key = f"{published_prefix}.{suffix}"
        torch.testing.assert_close(updated_tensors[key], published_tensors[key], rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["per_layer", "per_layer_with_single_global"])
def test_dense_shard_layout_round_trip(tiny_dense, tmp_path, layout):
    wrapper = GPTQModel.load(tiny_dense, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    output = tmp_path / "export"
    expected = LlamaForCausalLM.from_pretrained(tiny_dense).state_dict()
    wrapper.save(output, config=SaveConfig(shard=ShardConfig(layout=layout, max_shard_size="8KB")))
    assert (output / "model.layers.0").is_dir()
    assert (output / "global.safetensors").exists() == (layout == "per_layer_with_single_global")
    restored = LlamaForCausalLM.from_pretrained(output)
    torch.testing.assert_close(restored.state_dict(), expected)
    wrapper.save(output, config=SaveConfig(shard=ShardConfig(layout="single")))
    assert list(output.rglob("*.safetensors")) == [output / "model.safetensors"]
    assert not (output / "model.safetensors.index.json").exists()


@pytest.mark.parametrize("options", [{"quantizer": "example"}, {"eora_dst": "unused"}, {"meta": {}}, {"shard": ShardConfig()}])
def test_dense_save_rejects_flat_options(tmp_path, options):
    wrapper = _stub(quantized=False)
    wrapper.model = type("Dense", (), {"save": lambda *args, **kwargs: None})()
    with pytest.raises(TypeError):
        wrapper.save(tmp_path, **options)


@pytest.mark.parametrize("options", [SaveConfig(quantizer="example:1"), SaveConfig(eora_dst="adapters")])
def test_dense_save_rejects_quantized_options_before_writing(tmp_path, options):
    wrapper = _stub(quantized=False)
    dst = tmp_path / "dense"
    with pytest.raises(ValueError, match="quantized checkpoint"):
        wrapper.save(dst, config=options)
    assert not dst.exists()


def test_eora_destination_requires_generated_weights(tmp_path):
    wrapper = _stub(quantized=True)
    with pytest.raises(ValueError, match="generated EoRA"):
        wrapper.save(tmp_path / "model", config=SaveConfig(eora_dst=tmp_path / "adapter"))
    assert not list(tmp_path.iterdir())


def test_load_requires_typed_adapter_before_checkpoint_access(tmp_path):
    with pytest.raises(TypeError, match="RemoteAdapter"):
        GPTQModel.load(tmp_path, adapter={"name": "lora", "rank": 4})


@pytest.mark.parametrize("invalid", [{"shard": {}}, {"meta": []}, {"quantizer": False}, {"eora_dst": 1}])
def test_save_config_field_types(invalid):
    with pytest.raises(TypeError):
        SaveConfig(**invalid)
