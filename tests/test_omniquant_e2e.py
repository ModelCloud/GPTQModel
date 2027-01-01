# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end OmniQuant quantization, packing, save, and reload checks."""

from __future__ import annotations

import json

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import FORMAT, METHOD, OmniQuantConfig
from gptqmodel.utils.model import find_modules
from tests.tiny_tokenizer import write_tiny_tokenizer


_TEXTS = [
    "tiny omniquant calibration sample one with enough tokens to survive filtering",
    "tiny omniquant calibration sample two exercising clipping and transforms",
    "another synthetic calibration example intentionally verbose for filtering",
    "a fourth sample gives the block optimizer more than one calibration batch",
]


def _build_tiny_fixture(model_dir, model_type, *, layers=1):
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        PreTrainedTokenizerFast,
        Qwen2Config,
        Qwen2ForCausalLM,
    )

    write_tiny_tokenizer(model_dir, vocab_size=128, texts=_TEXTS)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir)

    config_cls, model_cls = {
        "llama": (LlamaConfig, LlamaForCausalLM),
        "qwen2": (Qwen2Config, Qwen2ForCausalLM),
    }[model_type]
    config = config_cls(
        num_hidden_layers=layers,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        max_position_embeddings=128,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = model_cls(config)
    model.save_pretrained(model_dir)
    return tokenizer


@pytest.mark.parametrize("model_type", ["llama", "qwen2"])
def test_omniquant_cpu_quantize_save_reload(tmp_path, model_type):
    model_dir = tmp_path / "native"
    model_dir.mkdir()
    tokenizer = _build_tiny_fixture(model_dir, model_type)

    calibration = []
    for text in _TEXTS:
        encoded = tokenizer(text, return_tensors="pt")
        calibration.append(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
        )

    config = OmniQuantConfig(
        bits=4,
        group_size=32,
        lwc=True,
        let=True,
        epochs=1,
        lwc_lr=0.01,
        let_lr=0.01,
        alpha=0.5,
        weight_decay=0.0,
        placement=PlacementConfig(device="cpu"),
        true_sequential=True,
    )
    model = GPTQModel.load(str(model_dir), quantization=config, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )

    assert model.quantized is True
    assert model.quantize_config.method is METHOD.OMNIQUANT
    assert model.quantize_config.format is FORMAT.GPTQ
    packed = find_modules(model.model, layers=[BaseQuantLinear])
    assert len(packed) == 7, packed
    dense = find_modules(model.model, layers=[torch.nn.Linear])
    decoder_dense = {
        name: module
        for name, module in dense.items()
        if name != "lm_head" and not name.endswith(".lm_head")
    }
    assert not decoder_dense, f"OmniQuant left dense linear projections: {sorted(decoder_dense)}"

    encoded = tokenizer("tiny omniquant calibration sample", return_tensors="pt")
    with torch.inference_mode():
        live_logits = model.model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
        ).logits
    assert torch.isfinite(live_logits).all()

    save_dir = tmp_path / "quantized"
    model.save(str(save_dir))
    with open(save_dir / "config.json", encoding="utf-8") as handle:
        saved = json.load(handle)
    quantization = saved["quantization_config"]
    assert quantization["method"] == "omniquant"
    assert quantization["quant_method"] == "gptq"
    assert quantization["format"] == "gptq"
    assert quantization["meta"]["lwc"] is True
    assert quantization["meta"]["let"] is True
    assert quantization["meta"]["epochs"] == 1

    reloaded = GPTQModel.load(str(save_dir), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    assert reloaded.quantize_config.method is METHOD.OMNIQUANT
    assert reloaded.quantize_config.format is FORMAT.GPTQ
    with torch.inference_mode():
        reloaded_logits = reloaded.model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
        ).logits
    torch.testing.assert_close(reloaded_logits, live_logits, rtol=1e-4, atol=1e-4)

    # The packed module retains no dense weight parameter or scratch copy.
    for name, module in reloaded.model.named_modules():
        if not isinstance(module, BaseQuantLinear):
            continue
        assert "weight" not in module._parameters, f"{name} retains a dense weight parameter"
        assert "weight" not in module._buffers, f"{name} retains a dense weight buffer"
        for key in ("q_scales", "q_zeros", "q_g_idx", "pack_wq"):
            assert not hasattr(module, key), f"{name} retains `{key}`"


def test_omniquant_multilayer_stream_and_replay(tmp_path):
    model_dir = tmp_path / "native"
    model_dir.mkdir()
    tokenizer = _build_tiny_fixture(model_dir, "llama", layers=2)

    calibration = []
    for text in _TEXTS:
        encoded = tokenizer(text, return_tensors="pt")
        calibration.append(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
        )

    config = OmniQuantConfig(
        bits=4,
        group_size=32,
        epochs=1,
        placement=PlacementConfig(device="cpu"),
        true_sequential=True,
    )
    model = GPTQModel.load(str(model_dir), quantization=config, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )

    packed = find_modules(model.model, layers=[BaseQuantLinear])
    assert len(packed) == 14, packed
    encoded = tokenizer("tiny omniquant calibration sample", return_tensors="pt")
    with torch.inference_mode():
        logits = model.model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
        ).logits
    assert torch.isfinite(logits).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA/ROCm device")
@pytest.mark.parametrize("model_type", ["llama", "qwen2"])
def test_omniquant_accelerator_quantize_forward_and_reload(tmp_path, model_type):
    model_dir = tmp_path / "native"
    model_dir.mkdir()
    tokenizer = _build_tiny_fixture(model_dir, model_type)

    calibration = []
    for text in _TEXTS:
        encoded = tokenizer(text, return_tensors="pt")
        calibration.append(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
        )

    config = OmniQuantConfig(
        bits=4,
        group_size=32,
        lwc=True,
        let=True,
        epochs=1,
        placement=PlacementConfig(device="cuda"),
        true_sequential=True,
    )
    model = GPTQModel.load(
        str(model_dir), quantization=config, backend=BACKEND.TORCH
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )

    # Quantization stages blocks on the accelerator; packed modules are then
    # published back to the host. Move the packed model back for a device run.
    model.model.to("cuda")
    device = next(model.model.parameters()).device
    assert device.type == "cuda"
    encoded = tokenizer("tiny omniquant calibration sample", return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        live_logits = model.model(**encoded).logits
    assert torch.isfinite(live_logits).all()

    save_dir = tmp_path / "quantized"
    model.save(str(save_dir))
    model.model.to("cpu")
    cpu_encoded = {key: value.cpu() for key, value in encoded.items()}
    with torch.inference_mode():
        live_cpu_logits = model.model(**cpu_encoded).logits
    reloaded = GPTQModel.load(
        str(save_dir), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH
    )
    with torch.inference_mode():
        reloaded_logits = reloaded.model(
            input_ids=cpu_encoded["input_ids"],
            attention_mask=cpu_encoded["attention_mask"],
        ).logits
    torch.testing.assert_close(
        reloaded_logits.float(), live_cpu_logits.float(), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize(
    ("requested_format", "projection_bits", "saved_format"),
    [
        (FORMAT.GPTQ, 4, FORMAT.GPTQ),
        (FORMAT.GPTQ_V2, 4, FORMAT.GPTQ_V2),
        (FORMAT.GPTQ, 6, FORMAT.GPTQ_P),
        (FORMAT.GPTQ, 8, FORMAT.GPTQ),
    ],
)
def test_omniquant_checkpoint_preserves_layout_and_half_step_codes(
    tmp_path, requested_format, projection_bits, saved_format
):
    model_dir = tmp_path / "native"
    model_dir.mkdir()
    tokenizer = _build_tiny_fixture(model_dir, "llama")
    encoded = tokenizer(_TEXTS[0], return_tensors="pt")
    projection = "model.layers.0.self_attn.q"
    config = OmniQuantConfig(
        bits=4,
        group_size=32,
        format=requested_format,
        dynamic={projection: {"bits": projection_bits}},
        lwc=False,
        epochs=0,
        placement=PlacementConfig(device="cpu"),
    )
    dtype = torch.float16 if projection_bits == 8 else torch.bfloat16
    model = GPTQModel.load(str(model_dir), quantization=config, dtypes=DtypeConfig(compute=dtype), backend=BACKEND.TORCH)
    weight = model.model.get_submodule(projection).weight
    # The first group has step 1 and zero point 1. The two half-step
    # weights distinguish rounding before and after adding the zero point.
    with torch.no_grad():
        weight[0, :32].zero_()
        weight[0, :5] = weight.new_tensor([-1, (1 << projection_bits) - 2, 0.5, 1.5, 2])
        # Both endpoint zero points must survive the checkpoint conversion.
        weight[1, :32].fill_(1)
        weight[2, :32].fill_(-1)
        if dtype == torch.float16:
            weight[3, :32].zero_()
            weight[3, :2] = weight.new_tensor([-65504, 544])
    model.quantize(
        CalibrationConfig(dataset=[dict(encoded)], batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )

    assert model.quantize_config.format is saved_format
    save_dir = tmp_path / "quantized"
    model.save(str(save_dir))
    saved = json.loads((save_dir / "config.json").read_text(encoding="utf-8"))
    assert saved["quantization_config"]["format"] == saved_format.value

    reloaded = GPTQModel.load(str(save_dir), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=dtype), backend=BACKEND.TORCH)
    packed = reloaded.model.get_submodule(projection)
    assert packed.bits == projection_bits
    assert packed.scales[0, 0].item() == 1
    zeros = packed.unpack_zero_points()
    assert zeros[0, :3].tolist() == [1, 0, (1 << projection_bits) - 1]
    expected = torch.tensor([-1, (1 << projection_bits) - 2, 0, 2, 2], dtype=torch.float32)
    decoded = packed.dequantize_weight(dtype=torch.float32)
    torch.testing.assert_close(decoded[:5, 0], expected)
    if dtype == torch.float16:
        assert zeros[0, 3].item() == 253
        assert torch.isfinite(decoded[:32, 3].half()).all()
        torch.testing.assert_close(decoded[0, 3], -252 * packed.scales[0, 3].float())
