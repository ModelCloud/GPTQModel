# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for `dynamic` exclusions split across checkpoint metadata.

`QuantizeConfig.load` reads the first metadata file that exists,
with `quantize_config.json` winning over `config.json`.  A checkpoint that
declares a `-:` exclusion only in `config.json` therefore lost it on load and
demanded packed weights for a layer that was intentionally stored dense.  The
published ``Qwen1.5-1.8B-Chat-GPTQ-4bits-dynamic-cfg-with-lm_head-symFalse``
checkpoint reproduced this: only `config.json` carried
``-:model\\.layers\\.2\\..*``.  That sidecar has since been repaired on the
artifact itself, so the published copy now agrees and takes the
``test_local_checkpoint_loads_when_both_metadata_files_agree`` path; the drift
tests below stay the guard for any other checkpoint that still disagrees.

The loader now unions the `-:` rules from both files (exclusions are
additive) and warns about the drift.  These tests build local fixtures; they
never download the Hub checkpoint.
"""

import json
import shutil

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import GPTQConfig, QuantizeConfig
from tests.tiny_tokenizer import write_tiny_tokenizer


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

    config = QuantizeConfig.load(str(tmp_path))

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

    config = QuantizeConfig.load(str(tmp_path))

    assert config.dynamic_get(EXCLUDED_MODULE) is False
    assert config.dynamic_get(POSITIVE_MODULE, "bits") == 8


def test_matching_exclusions_are_not_duplicated_or_reported(tmp_path, capsys):
    """When both files agree the exclusion appears once and no drift is reported."""

    _write_metadata(
        tmp_path,
        config_dynamic={EXCLUSION: {}, POSITIVE_RULE: {"bits": 8}},
        sidecar_dynamic={EXCLUSION: {}, POSITIVE_RULE: {"bits": 8}},
    )

    config = QuantizeConfig.load(str(tmp_path))

    assert config.dynamic_get(EXCLUDED_MODULE) is False
    assert list(config.dynamic).count(EXCLUSION) == 1
    assert "`dynamic` exclusions disagree" not in capsys.readouterr().out


_AWQ_MODULE = "model.layers.1.mlp.down_proj"
_AWQ_DERIVED = r"-:(?:^|.*\.)model\.layers\.1\.mlp\.down_proj(?:\..*)?$"


def _awq_payload(dynamic, modules_to_not_convert):
    payload = _quantization_payload(dynamic)
    payload["quant_method"] = "awq"
    payload["modules_to_not_convert"] = list(modules_to_not_convert)
    return payload


def _write_awq_metadata(checkpoint, *, config_mtnc, sidecar_mtnc, dynamic=None):
    """Write an AutoAWQ-style pair whose `modules_to_not_convert` can disagree."""

    dynamic = {EXCLUSION: {}} if dynamic is None else dynamic
    checkpoint.mkdir(parents=True, exist_ok=True)
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "quantization_config": _awq_payload(dynamic, config_mtnc),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (checkpoint / "quantize_config.json").write_text(
        json.dumps(_awq_payload(dynamic, sidecar_mtnc), indent=2),
        encoding="utf-8",
    )


def test_awq_derived_exclusions_are_not_reported_as_drift(tmp_path, capsys):
    """A fresh AWQ save writes identical files; its derived rules must not warn.

    `AWQConfig.__post_init__` folds `modules_to_not_convert` into derived `-:`
    rules on the parsed sidecar.  Comparing those against the raw
    `config.json` payload made every such checkpoint look drifted (#6298).
    """

    _write_awq_metadata(tmp_path, config_mtnc=[_AWQ_MODULE], sidecar_mtnc=[_AWQ_MODULE])

    config = QuantizeConfig.load(str(tmp_path))

    assert config.dynamic_get(_AWQ_MODULE) is False
    assert _AWQ_DERIVED in config.dynamic
    assert "`dynamic` exclusions disagree" not in capsys.readouterr().out


def test_awq_missing_modules_to_not_convert_in_config_json_is_drift(tmp_path, capsys):
    """Genuine drift is still reported: `config.json` lost the compatibility list."""

    _write_awq_metadata(tmp_path, config_mtnc=[], sidecar_mtnc=[_AWQ_MODULE])

    config = QuantizeConfig.load(str(tmp_path))

    assert config.dynamic_get(_AWQ_MODULE) is False
    output = capsys.readouterr().out
    assert "`dynamic` exclusions disagree" in output
    assert "only in `config.json`: none" in output


def test_awq_config_json_modules_to_not_convert_is_honored(tmp_path, capsys):
    """`config.json`'s own compatibility list is honored by the union."""

    _write_awq_metadata(tmp_path, config_mtnc=[_AWQ_MODULE], sidecar_mtnc=[], dynamic={})

    config = QuantizeConfig.load(str(tmp_path))

    assert config.dynamic_get(_AWQ_MODULE) is False
    assert "`dynamic` exclusions disagree" in capsys.readouterr().out


def _write_ignore_metadata(checkpoint, *, config_ignore, sidecar_ignore):
    """Optimum / llm-compressor spell the same exclusion `ignore`."""

    def payload(ignore):
        data = _quantization_payload({})
        data["ignore"] = list(ignore)
        return data

    checkpoint.mkdir(parents=True, exist_ok=True)
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "quantization_config": payload(config_ignore),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (checkpoint / "quantize_config.json").write_text(
        json.dumps(payload(sidecar_ignore), indent=2), encoding="utf-8"
    )


def test_ignore_key_is_translated_on_both_sides(tmp_path, capsys):
    """`ignore` is an exclusion source too; it must not read as drift either."""

    _write_ignore_metadata(
        tmp_path, config_ignore=[_AWQ_MODULE], sidecar_ignore=[_AWQ_MODULE]
    )

    config = QuantizeConfig.load(str(tmp_path))

    assert config.dynamic_get(_AWQ_MODULE) is False
    assert _AWQ_DERIVED in config.dynamic
    assert "`dynamic` exclusions disagree" not in capsys.readouterr().out


def test_ignore_only_in_config_json_is_honored_and_reported(tmp_path, capsys):
    """Genuine `ignore` drift is still unioned and still warned about."""

    _write_ignore_metadata(tmp_path, config_ignore=[_AWQ_MODULE], sidecar_ignore=[])

    config = QuantizeConfig.load(str(tmp_path))

    assert config.dynamic_get(_AWQ_MODULE) is False
    assert "`dynamic` exclusions disagree" in capsys.readouterr().out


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
    write_tiny_tokenizer(source, vocab_size=_VOCAB)

    generator = torch.Generator().manual_seed(1)
    calibration = [
        {"input_ids": torch.randint(0, _VOCAB, (1, 32), generator=generator)}
        for _ in range(4)
    ]
    model = GPTQModel.load(
        str(source),
        quantization=GPTQConfig(bits=4, group_size=_GROUP_SIZE, dynamic={EXCLUSION: {}}, offload=OffloadConfig(enabled=False)),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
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
        str(checkpoint), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16)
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
        str(checkpoint), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16)
    )

    _assert_excluded_layer_stayed_dense(model)


def test_local_checkpoint_loads_when_both_metadata_files_agree(
    quantized_checkpoint, tmp_path, capsys
):
    """End-to-end: the published checkpoint's repaired shape.

    Both metadata files declare the exclusion, so the reconcile step has
    nothing to union and must not report drift.  The exclusion still has to be
    honored: this is the state the published Qwen1.5 checkpoint is in now, and
    it is the only shape a re-save can produce.
    """

    checkpoint = _copy_checkpoint(quantized_checkpoint, tmp_path / "checkpoint")
    assert EXCLUSION in _read_dynamic(checkpoint / "config.json")["dynamic"]
    assert EXCLUSION in _read_dynamic(checkpoint / "quantize_config.json")["dynamic"]

    model = GPTQModel.load(
        str(checkpoint), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16)
    )

    _assert_excluded_layer_stayed_dense(model)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    with torch.inference_mode():
        logits = model.model(input_ids=input_ids).logits
    assert torch.isfinite(logits).all()
    assert "`dynamic` exclusions disagree" not in capsys.readouterr().out


def test_native_gptq_dynamic_released_exclusion_preserves_dense_owner_after_resave(tmp_path):
    from safetensors.torch import save_file
    from test_checkpoint_interop_4053 import _build_gptq_v1_checkpoint, _load, _logits, _tiny_llama

    source = tmp_path / "released"
    config, model = _tiny_llama()
    released_name = "model.layers.0.mlp.down_proj"
    expected_dense = model.get_submodule(released_name).weight.detach().clone()
    packed = _build_gptq_v1_checkpoint(str(source), tiny_model=(config, model))
    checkpoint = {
        name: tensor for name, tensor in packed.items()
        if not name.startswith(f"{released_name}.")
    }
    checkpoint[f"{released_name}.weight"] = expected_dense
    save_file(checkpoint, source / "model.safetensors", metadata={"format": "pt"})
    metadata = source / "quantize_config.json"
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    payload["dynamic"] = {f"-:{released_name}": {}}
    metadata.write_text(json.dumps(payload), encoding="utf-8")

    wrapped = _load(str(source))
    down = wrapped.model.model.layers[0].mlp.down
    assert type(down) is torch.nn.Linear
    torch.testing.assert_close(down.weight, expected_dense, rtol=0, atol=0)
    logits = _logits(wrapped.model)
    assert logits.isfinite().all()

    published = tmp_path / "published"
    wrapped.save(str(published))
    reloaded = _load(str(published))
    assert type(reloaded.model.model.layers[0].mlp.down) is torch.nn.Linear
    torch.testing.assert_close(_logits(reloaded.model), logits, rtol=0, atol=0)


def test_native_gptq_dynamic_first_match_includes_released_names(tmp_path):
    from test_checkpoint_interop_4053 import _build_gptq_v1_checkpoint, _load

    source = tmp_path / "released"
    packed = _build_gptq_v1_checkpoint(str(source))
    metadata = source / "quantize_config.json"
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    payload["bits"] = 8
    payload["dynamic"] = {
        "+:.*_proj$": {"bits": 4},
        "+:model.layers.0.self_attn.q$": {"bits": 8},
    }
    metadata.write_text(json.dumps(payload), encoding="utf-8")

    wrapped = _load(str(source))
    query = wrapped.model.model.layers[0].self_attn.q
    assert query.bits == 4
    torch.testing.assert_close(
        query.qweight, packed["model.layers.0.self_attn.q_proj.qweight"], rtol=0, atol=0,
    )


@pytest.mark.parametrize("alternate_filename", [False, True])
def test_quantize_applies_dynamic_rules_with_released_names(quantized_checkpoint, tmp_path, alternate_filename):
    source = quantized_checkpoint.parent / "source"
    if alternate_filename:
        source = _copy_checkpoint(source, tmp_path / "source")
        (source / "model.safetensors").rename(source / "pytorch_model.safetensors")

    dynamic = {
        r"-:.*k_proj$": {},
        r"+:^model\.layers\.1\.mlp\.up$": {"bits": 4},
        r".*up_proj$": {"bits": 8},
        r"+:^model\.layers\.0\.mlp\.up$": {"bits": 4},
    }
    config = GPTQConfig(bits=4, group_size=_GROUP_SIZE, dynamic=dynamic, offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(
        str(source), quantization=config, placement=PlacementConfig(device="cpu"),
    )
    dataset = [{"input_ids": torch.arange(32)[None]}] * 4
    model.quantize(CalibrationConfig(dataset=dataset, batch_size=1, min_length=1), backend=BACKEND.TORCH)

    def assert_module_policy(wrapped):
        first, second = wrapped.model.model.layers
        assert isinstance(first.self_attn.k, torch.nn.Linear)
        assert first.mlp.up.bits == 8
        assert second.mlp.up.bits == 4

    assert_module_policy(model)
    assert config.dynamic == dynamic

    saved = tmp_path / "quantized"
    model.save(str(saved))
    assert_module_policy(GPTQModel.load(str(saved), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH))
