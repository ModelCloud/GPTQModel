# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for `dynamic` exclusions split across checkpoint metadata.

`QuantizeConfig.from_pretrained` reads the first metadata file that exists,
with `quantize_config.json` winning over `config.json`.  A checkpoint that
declares a `-:` exclusion only in `config.json` therefore lost it on load and
demanded packed weights for a layer that was intentionally stored dense.  The
published ``Qwen1.5-1.8B-Chat-GPTQ-4bits-dynamic-cfg-with-lm_head-symFalse``
checkpoint reproduces this: only `config.json` carries
``-:model\\.layers\\.2\\..*``.

The loader now unions the `-:` rules from both files (exclusions are
additive) and warns about the drift.  These tests build local fixtures; they
never download the Hub checkpoint.
"""

import json
import shutil

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import GPTQConfig, QuantizeConfig


EXCLUSION = r"-:model\.layers\.1\..*"
EXCLUDED_MODULE = "model.layers.1.mlp.down_proj"
POSITIVE_RULE = r".*\.0\..*k_proj.*"
POSITIVE_MODULE = "model.layers.0.self_attn.k_proj"

_VOCAB = 128
_HIDDEN = 64
_INTERMEDIATE = 128
_LAYERS = 2
_GROUP_SIZE = 32


def _quantization_payload(dynamic):
    return {
        "bits": 4,
        "group_size": _GROUP_SIZE,
        "sym": True,
        "desc_act": False,
        "lm_head": False,
        "dynamic": dynamic,
        "quant_method": "gptq",
        "checkpoint_format": "gptq",
        "pack_dtype": "int32",
    }


def _write_metadata(checkpoint, *, config_dynamic, sidecar_dynamic):
    """Write two metadata files whose `dynamic` maps can disagree."""

    checkpoint.mkdir(parents=True, exist_ok=True)
    transformers_config = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "quantization_config": _quantization_payload(config_dynamic),
    }
    (checkpoint / "config.json").write_text(json.dumps(transformers_config, indent=2), encoding="utf-8")
    (checkpoint / "quantize_config.json").write_text(
        json.dumps(_quantization_payload(sidecar_dynamic), indent=2),
        encoding="utf-8",
    )


def _read_dynamic(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if path.name == "config.json":
        payload = payload["quantization_config"]
    return payload


def _write_dynamic(path, dynamic):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if path.name == "config.json":
        payload["quantization_config"]["dynamic"] = dynamic
    else:
        payload["dynamic"] = dynamic
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_config_json_exclusion_is_honored_when_sidecar_omits_it(tmp_path, capsys):
    """The reported defect: `config.json` declares the exclusion, the sidecar does not."""

    _write_metadata(
        tmp_path,
        config_dynamic={EXCLUSION: {}, POSITIVE_RULE: {"bits": 8}},
        sidecar_dynamic={POSITIVE_RULE: {"bits": 8}},
    )

    config = QuantizeConfig.from_pretrained(str(tmp_path))

    assert config.dynamic_get(EXCLUDED_MODULE) is False
    # Positive overrides still come from the authoritative sidecar.
    assert config.dynamic_get(POSITIVE_MODULE, "bits") == 8
    output = capsys.readouterr().out
    assert "`dynamic` exclusions disagree" in output
    assert "only in `quantize_config.json`: none" in output


def test_sidecar_exclusion_is_honored_when_config_json_omits_it(tmp_path):
    """Reverse direction: the sidecar keeps an exclusion `config.json` lost."""

    _write_metadata(
        tmp_path,
        config_dynamic={POSITIVE_RULE: {"bits": 8}},
        sidecar_dynamic={EXCLUSION: {}, POSITIVE_RULE: {"bits": 8}},
    )

    config = QuantizeConfig.from_pretrained(str(tmp_path))

    assert config.dynamic_get(EXCLUDED_MODULE) is False
    assert config.dynamic_get(POSITIVE_MODULE, "bits") == 8


def test_matching_exclusions_are_not_duplicated_or_reported(tmp_path, capsys):
    """When both files agree the exclusion appears once and no drift is reported."""

    _write_metadata(
        tmp_path,
        config_dynamic={EXCLUSION: {}, POSITIVE_RULE: {"bits": 8}},
        sidecar_dynamic={EXCLUSION: {}, POSITIVE_RULE: {"bits": 8}},
    )

    config = QuantizeConfig.from_pretrained(str(tmp_path))

    assert config.dynamic_get(EXCLUDED_MODULE) is False
    assert list(config.dynamic).count(EXCLUSION) == 1
    assert "`dynamic` exclusions disagree" not in capsys.readouterr().out


@pytest.fixture(scope="module")
def quantized_checkpoint(tmp_path_factory):
    """Quantize one tiny 2-layer Qwen2 on CPU with layer 1 excluded."""

    root = tmp_path_factory.mktemp("dynamic-exclusion-checkpoint")
    source = root / "source"
    checkpoint = root / "checkpoint"

    torch.manual_seed(0)
    model_config = Qwen2Config(
        vocab_size=_VOCAB,
        hidden_size=_HIDDEN,
        intermediate_size=_INTERMEDIATE,
        num_hidden_layers=_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    Qwen2ForCausalLM(model_config).to(torch.float16).save_pretrained(source)

    generator = torch.Generator().manual_seed(1)
    calibration = [
        {"input_ids": torch.randint(0, _VOCAB, (1, 32), generator=generator)}
        for _ in range(4)
    ]
    model = GPTQModel.load(
        str(source),
        GPTQConfig(bits=4, group_size=_GROUP_SIZE, dynamic={EXCLUSION: {}}, offload_to_disk=False),
        backend=BACKEND.TORCH,
        device="cpu",
        dtype=torch.float16,
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    model.save(str(checkpoint))
    del model
    return checkpoint


def _copy_checkpoint(quantized_checkpoint, destination):
    shutil.copytree(quantized_checkpoint, destination)
    return destination


def _drop_exclusion_from_sidecar(checkpoint):
    dynamic = _read_dynamic(checkpoint / "quantize_config.json")["dynamic"]
    _write_dynamic(
        checkpoint / "quantize_config.json",
        {pattern: value for pattern, value in dynamic.items() if not pattern.startswith("-:")},
    )


def _assert_excluded_layer_stayed_dense(model):
    layer_1_quantized = [
        name
        for name, module in model.model.named_modules()
        if name.startswith("model.layers.1.") and isinstance(module, BaseQuantLinear)
    ]
    assert layer_1_quantized == []
    layer_0_quantized = [
        name
        for name, module in model.model.named_modules()
        if name.startswith("model.layers.0.") and isinstance(module, BaseQuantLinear)
    ]
    assert layer_0_quantized


def test_local_checkpoint_loads_when_only_config_json_declares_exclusion(
    quantized_checkpoint, tmp_path, capsys
):
    """End-to-end: the checkpoint shape of the published Qwen1.5 regression."""

    checkpoint = _copy_checkpoint(quantized_checkpoint, tmp_path / "checkpoint")
    assert EXCLUSION in _read_dynamic(checkpoint / "config.json")["dynamic"]
    _drop_exclusion_from_sidecar(checkpoint)
    assert EXCLUSION not in _read_dynamic(checkpoint / "quantize_config.json")["dynamic"]

    model = GPTQModel.load(
        str(checkpoint), backend=BACKEND.TORCH, device="cpu", dtype=torch.float16
    )

    _assert_excluded_layer_stayed_dense(model)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    with torch.inference_mode():
        logits = model.model(input_ids=input_ids).logits
    assert torch.isfinite(logits).all()
    output = capsys.readouterr().out
    assert "`dynamic` exclusions disagree" in output
    assert "only in `quantize_config.json`: none" in output


def test_local_checkpoint_loads_when_only_sidecar_declares_exclusion(
    quantized_checkpoint, tmp_path
):
    """Reverse end-to-end direction: the sidecar is still authoritative."""

    checkpoint = _copy_checkpoint(quantized_checkpoint, tmp_path / "checkpoint")
    config_dynamic = _read_dynamic(checkpoint / "config.json")["dynamic"]
    _write_dynamic(
        checkpoint / "config.json",
        {pattern: value for pattern, value in config_dynamic.items() if not pattern.startswith("-:")},
    )
    assert EXCLUSION in _read_dynamic(checkpoint / "quantize_config.json")["dynamic"]

    model = GPTQModel.load(
        str(checkpoint), backend=BACKEND.TORCH, device="cpu", dtype=torch.float16
    )

    _assert_excluded_layer_stayed_dense(model)
