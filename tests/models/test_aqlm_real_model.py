# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Tiny-model AQLM quantize, save, reload and official-layout coverage."""

import json
import shutil

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, SaveConfig
from gptqmodel.models.ports.native.qwen2.configuration_qwen2 import Qwen2Config
from gptqmodel.models.ports.native.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from gptqmodel.nn_modules.qlinear.aqlm_torch import AQLMLinear
from gptqmodel.quantization.config import FORMAT, METHOD, AQLMConfig
from gptqmodel.utils.model_dequant import dequantize_model
from tests.tiny_tokenizer import write_tiny_tokenizer


_PACKED_BUFFERS = ("codebooks", "codes", "scales", "bias")


def _packed_modules(model):
    return [(name, module) for name, module in model.model.named_modules() if isinstance(module, AQLMLinear)]


def _packed_state(model):
    return {
        name: {
            key: tensor.detach().cpu().clone() for key, tensor in module.state_dict().items() if key in _PACKED_BUFFERS
        }
        for name, module in _packed_modules(model)
    }


def _assert_packed_state_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for name in expected:
        assert actual[name].keys() == expected[name].keys()
        for key in expected[name]:
            left = actual[name][key]
            right = expected[name][key]
            assert left.dtype == right.dtype
            assert torch.equal(
                left.contiguous().view(torch.uint8),
                right.contiguous().view(torch.uint8),
            ), f"{name}.{key}"


def _make_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    torch.manual_seed(1234)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=40,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=2,
        eos_token_id=2,
        pad_token_id=0,
    )
    dense = Qwen2ForCausalLM(config)
    dense.save(source)
    write_tiny_tokenizer(source, vocab_size=config.vocab_size)
    return source, config


@pytest.mark.parametrize(
    ("num_codebooks", "nbits", "code_dtype"),
    [
        (1, 8, torch.int8),
        (2, 8, torch.int8),
        (1, 16, torch.int16),
        (2, 12, torch.int16),
    ],
)
def test_tiny_qwen_aqlm_quantize_save_reload_and_official_layout(tmp_path, num_codebooks, nbits, code_dtype):
    source, model_config = _make_source(tmp_path)
    qcfg = AQLMConfig(
        num_codebooks=num_codebooks,
        nbits_per_codebook=nbits,
        in_group_size=8,
        beam_size=1,
        steps_per_epoch=0,
        epochs=0,
        kmeans_iters=2,
        kmeans_sample_limit=256,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(
        str(source),
        quantization=qcfg,
        dtypes=DtypeConfig(compute=torch.float16),
    )
    ids = torch.randint(
        3,
        model_config.vocab_size,
        (4, 16),
        generator=torch.Generator().manual_seed(7),
    )
    model.quantize(
        CalibrationConfig(
            dataset=[{"input_ids": row} for row in ids],
            min_length=1,
        )
    )

    assert model.quantize_config.method is METHOD.AQLM
    assert model.quantize_config.format is FORMAT.AQLM
    packed_modules = _packed_modules(model)
    assert len(packed_modules) == 7
    for name, module in packed_modules:
        state_keys = set(module.state_dict())
        assert "weight" not in state_keys, name
        assert {"codebooks", "codes", "scales"} <= state_keys
        assert module.codebooks.dtype is torch.float16
        assert module.scales.dtype is torch.float16
        assert module.codes.dtype is code_dtype
        assert tuple(module.codebooks.shape) == (
            num_codebooks,
            1 << nbits,
            1,
            module.in_group_size,
        )
        assert tuple(module.codes.shape) == (
            module.out_features,
            module.in_features // module.in_group_size,
            num_codebooks,
        )
        assert tuple(module.scales.shape) == (module.out_features, 1, 1, 1)

    before = _packed_state(model)
    inputs = torch.randint(
        3,
        model_config.vocab_size,
        (1, 5),
        generator=torch.Generator().manual_seed(11),
    )
    with torch.inference_mode():
        expected_logits = model.model(input_ids=inputs, use_cache=False).logits
        model.model(input_ids=inputs, use_cache=False)
    after_forward = _packed_state(model)
    _assert_packed_state_equal(after_forward, before)
    for name, module in _packed_modules(model):
        assert "weight" not in module.state_dict()

    saved = tmp_path / "aqlm"
    model.save(str(saved))
    descriptor = json.loads((saved / "config.json").read_text())["quantization_config"]
    assert descriptor["quant_method"] == "aqlm"
    assert descriptor["method"] == "aqlm"
    assert descriptor["format"] == "aqlm"
    assert descriptor["num_codebooks"] == num_codebooks
    assert descriptor["nbits_per_codebook"] == nbits
    assert descriptor["in_group_size"] == 8

    weights = load_file(str(saved / "model.safetensors"))
    for name, _ in packed_modules:
        assert f"{name}.weight" not in weights
        assert f"{name}.codes" in weights
    assert weights[f"{packed_modules[0][0]}.codes"].dtype is code_dtype

    restored = GPTQModel.load(
        str(saved),
        dtypes=DtypeConfig(compute=torch.float16),
        placement=PlacementConfig(device="cpu"),
    )
    assert isinstance(restored.quantize_config, AQLMConfig)
    assert restored.quantize_config.method is METHOD.AQLM
    assert restored.quantize_config.format is FORMAT.AQLM
    _assert_packed_state_equal(_packed_state(restored), before)
    with torch.inference_mode():
        actual_logits = restored.model(input_ids=inputs, use_cache=False).logits
    torch.testing.assert_close(actual_logits, expected_logits, rtol=0, atol=0)

    # Official HF AQLM checkpoints store only the AQLM layout fields in
    # config.json. Loading that reduced metadata must produce the same state.
    official = tmp_path / "official"
    shutil.copytree(saved, official)
    (official / "quantize_config.json").unlink()
    config_payload = json.loads((official / "config.json").read_text())
    config_payload["quantization_config"] = {
        "quant_method": "aqlm",
        "in_group_size": 8,
        "out_group_size": 1,
        "num_codebooks": num_codebooks,
        "nbits_per_codebook": nbits,
        "linear_weights_not_to_quantize": ["lm_head.weight"],
    }
    (official / "config.json").write_text(json.dumps(config_payload, indent=2))
    official_model = GPTQModel.load(
        str(official),
        dtypes=DtypeConfig(compute=torch.float16),
        placement=PlacementConfig(device="cpu"),
    )
    assert isinstance(official_model.quantize_config, AQLMConfig)
    assert official_model.quantize_config.method is METHOD.AQLM
    assert official_model.quantize_config.bits == model.quantize_config.bits
    _assert_packed_state_equal(_packed_state(official_model), before)
    with torch.inference_mode():
        official_logits = official_model.model(input_ids=inputs, use_cache=False).logits
    torch.testing.assert_close(official_logits, expected_logits, rtol=0, atol=0)

    # The runtime's FP16 activations must not round an FP32 checkpoint bias.
    projection, _ = next((name, module) for name, module in packed_modules if module.bias is not None)
    checkpoint = official / "model.safetensors"
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    official_weights = load_file(str(checkpoint))
    stored_bias = torch.full_like(official_weights[f"{projection}.bias"], 1 + 2**-12, dtype=torch.float32)
    official_weights[f"{projection}.bias"] = stored_bias
    official_weights[f"{projection}.codebooks"].zero_()
    official_weights[f"{projection}.codebooks"][0, :, 0, 0] = -1
    official_weights[f"{projection}.scales"].fill_(1)
    save_file(official_weights, str(checkpoint), metadata=metadata)
    mixed = GPTQModel.load(str(official), dtypes=DtypeConfig(compute=torch.float16), placement=PlacementConfig(device="cpu"))
    reloaded_layer = mixed.model.get_submodule(projection)
    torch.testing.assert_close(reloaded_layer.bias, stored_bias, rtol=0, atol=0)
    with torch.inference_mode():
        inputs_with_cancellation = torch.zeros((1, reloaded_layer.in_features), dtype=torch.float16)
        inputs_with_cancellation[0, 0] = 1
        expected = torch.full((1, reloaded_layer.out_features), 2**-12, dtype=torch.float16)
        torch.testing.assert_close(reloaded_layer(inputs_with_cancellation), expected, rtol=0, atol=0)

    resaved = tmp_path / "resaved"
    mixed.save(str(resaved))
    resaved_bias = load_file(str(resaved / "model.safetensors"))[f"{projection}.bias"]
    torch.testing.assert_close(resaved_bias, stored_bias, rtol=0, atol=0)

    # A missing required payload buffer must fail instead of leaving a
    # zero-initialized projection.
    broken = tmp_path / "broken"
    shutil.copytree(saved, broken)
    checkpoint = broken / "model.safetensors"
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    state = load_file(str(checkpoint))
    projection = packed_modules[0][0]
    del state[f"{projection}.codes"]
    save_file(state, str(checkpoint), metadata=metadata)
    with pytest.raises(ValueError, match=r"Missing required quantized weights.*self_attn\.q\.codes"):
        GPTQModel.load(
            str(broken),
            dtypes=DtypeConfig(compute=torch.float16),
            placement=PlacementConfig(device="cpu"),
        )

    del official_weights[f"{projection}.bias"]
    save_file(official_weights, str(official / "model.safetensors"), metadata=metadata)
    with pytest.raises(ValueError, match="Missing required quantized weights.*bias"):
        GPTQModel.load(str(official), dtypes=DtypeConfig(compute=torch.float16), placement=PlacementConfig(device="cpu"))

    with pytest.raises(NotImplementedError, match="aqlm"):
        dequantize_model(str(saved), str(tmp_path / "dense"))


def test_tiny_qwen_aqlm_paired12_layout_quantize_save_reload(tmp_path):
    source, model_config = _make_source(tmp_path)
    qcfg = AQLMConfig(
        num_codebooks=2,
        nbits_per_codebook=12,
        in_group_size=8,
        layout_version="paired12-v1",
        beam_size=1,
        steps_per_epoch=0,
        epochs=0,
        kmeans_iters=2,
        kmeans_sample_limit=256,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(
        str(source),
        quantization=qcfg,
        dtypes=DtypeConfig(compute=torch.float16),
    )
    ids = torch.randint(
        3,
        model_config.vocab_size,
        (4, 16),
        generator=torch.Generator().manual_seed(7),
    )
    model.quantize(
        CalibrationConfig(
            dataset=[{"input_ids": row} for row in ids],
            min_length=1,
        )
    )

    assert model.quantize_config.layout_version == "paired12-v1"
    packed_modules = _packed_modules(model)
    assert len(packed_modules) == 7
    expected_code_bytes = 0
    for name, module in packed_modules:
        state_keys = set(module.state_dict())
        assert "weight" not in state_keys, name
        assert {"codebooks", "codes", "scales"} <= state_keys
        assert module.codebooks.dtype is torch.float16
        assert module.scales.dtype is torch.float16
        assert module.codes.dtype is torch.uint8
        assert module.layout_version == "paired12-v1"
        assert tuple(module.codebooks.shape) == (
            2,
            1 << 12,
            1,
            8,
        )
        assert tuple(module.codes.shape) == (
            module.out_features,
            module.in_features // module.in_group_size,
            3,
        )
        expected_code_bytes += module.out_features * (module.in_features // 8) * 3
        assert module.codes.nbytes == module.out_features * (module.in_features // 8) * 3
        assert tuple(module.scales.shape) == (module.out_features, 1, 1, 1)

    before = _packed_state(model)
    inputs = torch.randint(
        3,
        model_config.vocab_size,
        (1, 5),
        generator=torch.Generator().manual_seed(11),
    )
    with torch.inference_mode():
        expected_logits = model.model(input_ids=inputs, use_cache=False).logits
    _assert_packed_state_equal(_packed_state(model), before)

    saved = tmp_path / "aqlm-paired12"
    model.quantize_config.layout_version = "signed"
    with pytest.raises(ValueError, match="layout_version"):
        model.save(str(saved))
    assert not saved.exists()
    model.quantize_config.layout_version = "paired12-v1"
    model.save(str(saved), config=SaveConfig(meta={"layout_version": "signed"}))
    descriptor = json.loads((saved / "config.json").read_text())["quantization_config"]
    assert descriptor["quant_method"] == "aqlm"
    assert descriptor["layout_version"] == "paired12-v1"
    assert descriptor["num_codebooks"] == 2
    assert descriptor["nbits_per_codebook"] == 12

    checkpoint = saved / "model.safetensors"
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    assert metadata["quant_method"] == metadata["checkpoint_format"] == "aqlm"
    assert metadata["layout_version"] == "paired12-v1"
    assert metadata["aqlm_num_codebooks"] == "2"
    assert metadata["aqlm_nbits_per_codebook"] == "12"
    assert metadata["aqlm_in_group_size"] == "8"
    weights = load_file(str(checkpoint))
    saved_code_bytes = 0
    for name, _ in packed_modules:
        assert f"{name}.weight" not in weights
        assert f"{name}.codes" in weights
        assert weights[f"{name}.codes"].dtype is torch.uint8
        saved_code_bytes += weights[f"{name}.codes"].nbytes
    assert saved_code_bytes == expected_code_bytes

    restored = GPTQModel.load(
        str(saved),
        dtypes=DtypeConfig(compute=torch.float16),
        placement=PlacementConfig(device="cpu"),
    )
    assert isinstance(restored.quantize_config, AQLMConfig)
    assert restored.quantize_config.layout_version == "paired12-v1"
    _assert_packed_state_equal(_packed_state(restored), before)
    with torch.inference_mode():
        actual_logits = restored.model(input_ids=inputs, use_cache=False).logits
    torch.testing.assert_close(actual_logits, expected_logits, rtol=0, atol=0)

    resaved = tmp_path / "aqlm-paired12-resaved"
    restored.quantize_config.layout_version = "signed"
    with pytest.raises(ValueError, match="layout_version"):
        restored.save(str(resaved))
    assert not resaved.exists()
    restored.quantize_config.layout_version = "paired12-v1"
    restored.save(str(resaved))
    reloaded = GPTQModel.load(str(resaved), dtypes=DtypeConfig(compute=torch.float16), placement=PlacementConfig(device="cpu"))
    _assert_packed_state_equal(_packed_state(reloaded), before)
    with torch.inference_mode():
        reloaded_logits = reloaded.model(input_ids=inputs, use_cache=False).logits
    torch.testing.assert_close(reloaded_logits, expected_logits, rtol=0, atol=0)

    codes_key = f"{packed_modules[0][0]}.codes"
    weights[codes_key] = weights[codes_key].to(torch.int16)
    save_file(weights, str(checkpoint), metadata=metadata)
    with pytest.raises(ValueError, match=r"\.codes.*torch.int16.*torch.uint8"):
        GPTQModel.load(str(saved), dtypes=DtypeConfig(compute=torch.float16), placement=PlacementConfig(device="cpu"))
