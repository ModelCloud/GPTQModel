# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for checkpoint-owned ``generation_config.do_sample``.

GPT-QModel used to force ``do_sample=True`` on every loaded model, so
``generate()`` sampled by default and quantized exports wrote
``"do_sample": true`` even when the source checkpoint declared greedy decoding.
These tests are CPU-only and never download a model.
"""

import json

import pytest
import torch

from gptqmodel.models.ports.runtime import GenerationConfig, GenerationMode
from gptqmodel.models.writer import _save_generation_config, _save_model_configs_without_weights
from gptqmodel.utils import loading


def _write_generation_config(directory, payload):
    path = directory / "generation_config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _tiny_causal_lm():
    """Build a tiny GPT-2 on CPU so ``generate()`` needs no download."""
    from gptqmodel.models.ports.native.gpt2.configuration_gpt2 import GPT2Config
    from gptqmodel.models.ports.native.gpt2.modeling_gpt2 import GPT2LMHeadModel

    config = GPT2Config(
        vocab_size=32,
        n_positions=16,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=0,
        eos_token_id=1,
    )
    return GPT2LMHeadModel(config).eval()


class _ConfigOnlyModel:
    class _Config:
        def save(self, save_dir):
            from pathlib import Path

            (Path(save_dir) / "config.json").write_text(
                json.dumps({"architectures": ["ConfigOnlyModel"]}),
                encoding="utf-8",
            )

    config = _Config()
    dtype = torch.float32

    def __init__(self, generation_config):
        self.generation_config = generation_config

    @staticmethod
    def can_generate():
        return True


def test_absent_do_sample_stays_unset_and_generates_greedily(tmp_path, monkeypatch):
    _write_generation_config(
        tmp_path,
        {"max_new_tokens": 3, "pad_token_id": 0, "eos_token_id": 1},
    )

    cfg = loading._load_sanitized_generation_config(str(tmp_path))

    assert cfg is not None
    assert cfg.do_sample is not True
    assert cfg.get_generation_mode() is GenerationMode.GREEDY_SEARCH

    model = _tiny_causal_lm()
    model.generation_config = cfg

    def _fail_if_sampled(*_args, **_kwargs):
        raise AssertionError("generate() sampled even though do_sample was absent")

    monkeypatch.setattr(torch, "multinomial", _fail_if_sampled)
    model.generate(torch.tensor([[2, 3, 4]]), max_new_tokens=3)


def test_explicit_do_sample_true_is_preserved(tmp_path):
    _write_generation_config(
        tmp_path,
        {"do_sample": True, "temperature": 0.7, "top_p": 0.9},
    )

    cfg = loading._load_sanitized_generation_config(str(tmp_path))

    assert cfg.do_sample is True
    assert cfg.get_generation_mode() is GenerationMode.SAMPLE

    loading.autofix_generation_config(cfg)
    assert cfg.do_sample is True


def test_explicit_do_sample_false_is_preserved_without_sampling_fields(tmp_path):
    _write_generation_config(
        tmp_path,
        {"do_sample": False, "max_new_tokens": 3},
    )

    cfg = loading._load_sanitized_generation_config(str(tmp_path))

    assert cfg.do_sample is False


def test_explicit_greedy_with_sampling_fields_is_repaired(tmp_path):
    """The old dead block's intent: only repair a self-contradicting config."""
    _write_generation_config(
        tmp_path,
        {"do_sample": False, "temperature": 0.5},
    )

    cfg = loading._load_sanitized_generation_config(str(tmp_path))

    assert cfg.do_sample is True


def test_checkpoint_write_does_not_add_do_sample(tmp_path):
    model = _ConfigOnlyModel(GenerationConfig(max_new_tokens=5))

    _save_model_configs_without_weights(model, str(tmp_path))

    path = tmp_path / "generation_config.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload.get("do_sample") is not True
    assert "do_sample" not in payload

    # The writer's post-save sanitizer must not add it either.
    assert loading.sanitize_generation_config_file(str(path)) is False
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "do_sample" not in payload


def test_checkpoint_write_preserves_absent_do_sample_with_sampling_fields(tmp_path):
    """An absent ``do_sample`` must not be rewritten just to satisfy HF."""
    model = _ConfigOnlyModel(GenerationConfig(max_new_tokens=5, temperature=0.7))

    _save_model_configs_without_weights(model, str(tmp_path))

    payload = json.loads((tmp_path / "generation_config.json").read_text(encoding="utf-8"))
    assert "do_sample" not in payload
    assert payload["temperature"] == 0.7


def test_loaded_absent_do_sample_roundtrips_without_do_sample(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_generation_config(
        source,
        {
            "_from_model_config": True,
            "max_new_tokens": 7,
            "pad_token_id": 0,
            "eos_token_id": 1,
        },
    )

    cfg = loading._load_sanitized_generation_config(str(source))
    assert cfg.do_sample is not True

    output = tmp_path / "output"
    cfg.save(output)
    payload = json.loads((output / "generation_config.json").read_text(encoding="utf-8"))
    assert "do_sample" not in payload


def test_saved_explicit_greedy_with_sampling_fields_is_repaired(tmp_path):
    path = _write_generation_config(
        tmp_path,
        {"do_sample": False, "temperature": 0.5},
    )

    assert loading.sanitize_generation_config_file(str(path)) is True

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["do_sample"] is True


class _StrictOnlyGenerationConfig:
    """Strict serializer with no ``to_json_file`` fallback."""

    def __init__(self):
        self.error = ValueError(
            "Fix these issues to save the configuration. "
            "`do_sample=False` is incompatible with `temperature=0.7`."
        )

    def save(self, save_dir):
        raise self.error


def test_missing_fallback_serializer_propagates_strict_serialization_error(tmp_path):
    """A bare ``raise`` outside the handler surfaced ``RuntimeError`` instead."""
    config = _StrictOnlyGenerationConfig()
    assert not callable(getattr(config, "to_json_file", None))

    with pytest.raises(ValueError, match="Fix these issues to save the configuration.") as caught:
        _save_generation_config(config, str(tmp_path))

    assert caught.value is config.error


def test_framework_generation_config_serializes_through_save_pretrained(tmp_path):
    pytest.importorskip("transformers")
    from transformers import GenerationConfig as FrameworkGenerationConfig

    policy = FrameworkGenerationConfig(
        max_new_tokens=7,
        do_sample=True,
        temperature=0.5,
        eos_token_id=[1, 2],
    )
    assert not callable(getattr(policy, "save", None))

    _save_generation_config(policy, str(tmp_path))

    payload = json.loads((tmp_path / "generation_config.json").read_text(encoding="utf-8"))
    expected = json.loads(GenerationConfig(
        max_new_tokens=7,
        do_sample=True,
        temperature=0.5,
        eos_token_id=[1, 2],
    ).to_json_string())
    assert payload == expected


def test_framework_generation_config_strict_fallback_keeps_declared_policy(tmp_path):
    pytest.importorskip("transformers")
    from transformers import GenerationConfig as FrameworkGenerationConfig

    policy = FrameworkGenerationConfig(do_sample=False, temperature=0.5, max_new_tokens=4)
    _save_generation_config(policy, str(tmp_path))

    payload = json.loads((tmp_path / "generation_config.json").read_text(encoding="utf-8"))
    assert payload["do_sample"] is False
    assert payload["temperature"] == 0.5


@pytest.mark.parametrize("framework", [False, True], ids=["owned", "transformers"])
def test_dense_checkpoint_save_rejects_invalid_generation_config(tmp_path, framework):
    config_cls = GenerationConfig
    if framework:
        config_cls = pytest.importorskip("transformers").GenerationConfig

    model = _tiny_causal_lm()
    policy = config_cls(do_sample=False, temperature=0.5, max_new_tokens=4)
    policy.max_new_tokens = 0
    model.generation_config = policy

    output = tmp_path / "saved"
    with pytest.raises(ValueError, match="max_new_tokens.*must be greater than 0"):
        model.save(output)

    assert not (output / "generation_config.json").exists()
    assert not (output / "model.safetensors").exists()


def test_dense_checkpoint_validates_json_only_generation_config(tmp_path):
    class JsonOnlyConfig(GenerationConfig):
        save = None

    model = _tiny_causal_lm()
    policy = JsonOnlyConfig(max_new_tokens=4)
    model.generation_config = policy
    output = tmp_path / "saved"

    policy.max_new_tokens = 0
    with pytest.raises(ValueError, match="max_new_tokens.*must be greater than 0"):
        model.save(output)
    assert not (output / "generation_config.json").exists()
    assert not (output / "model.safetensors").exists()

    policy.max_new_tokens = 7
    model.save(output)
    payload = json.loads((output / "generation_config.json").read_text(encoding="utf-8"))
    assert payload["max_new_tokens"] == 7


def test_json_fallback_without_validator_preserves_strict_error(tmp_path):
    class UnvalidatedConfig(_StrictOnlyGenerationConfig):
        def to_json_file(self, *args, **kwargs):
            pytest.fail("Cannot distinguish warnings from hard errors without validation")

    policy = UnvalidatedConfig()
    with pytest.raises(ValueError) as caught:
        _save_generation_config(policy, str(tmp_path))
    assert caught.value is policy.error
