# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end AffineQuant model lifecycle: quantize, save, reload, forward."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.looper.affinequant_processor import AffineQuantProcessor
from gptqmodel.nn_modules.qlinear.affinequant import AffineQuantLinear
from gptqmodel.quantization.affinequant_codec import payload_bytes, stored_bpw
from gptqmodel.quantization.config import AffineQuantConfig


pytestmark = [pytest.mark.cpu]


def _tiny_model_dir(tmp_path, *, num_hidden_layers=1):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.tiny_remote_models import build_wordlevel_tokenizer

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    config = Qwen2Config(
        num_hidden_layers=num_hidden_layers,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        max_position_embeddings=16,
    )
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).save_pretrained(source_dir)
    build_wordlevel_tokenizer().save(source_dir)
    return source_dir


def _calibration():
    return [
        {
            "input_ids": torch.tensor([[1, 3, 5, 7]]),
            "attention_mask": torch.ones((1, 4), dtype=torch.int64),
        }
        for _ in range(4)
    ]


@pytest.mark.parametrize("sym", [False, True])
def test_affinequant_checkpoint_keeps_lwc_bounds(tmp_path, sym):
    source_dir = _tiny_model_dir(tmp_path)
    saved_scales = []
    for lwc in (False, True):
        qcfg = AffineQuantConfig(
            group_size=8, sym=sym, epochs=0, lwc=lwc, use_shift=False, device="cpu"
        )
        model = GPTQModel.load(str(source_dir), quant=qcfg, dtype=torch.float32)
        model.quantize(CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1))
        output_dir = tmp_path / str(lwc)
        model.save(str(output_dir))
        with safe_open(output_dir / "model.safetensors", framework="pt") as checkpoint:
            saved_scales.append(checkpoint.get_tensor("model.layers.0.self_attn.q.aq_scales").float())

    # At zero optimizer steps the transform is shared, and both LWC logits
    # equal 4. The only difference is sigmoid(4), before FP16 scale rounding.
    unclipped, clipped = saved_scales
    assert torch.all(clipped < unclipped)
    torch.testing.assert_close(clipped, unclipped * torch.sigmoid(torch.tensor(4.0)), rtol=1e-3, atol=0)


def test_affinequant_failed_quantization_releases_packed_replay(tmp_path, monkeypatch):
    source_dir = _tiny_model_dir(tmp_path)
    qcfg = AffineQuantConfig(group_size=8, epochs=0, device="cpu")
    model = GPTQModel.load(str(source_dir), quant=qcfg, dtype=torch.float32)
    process = AffineQuantProcessor.process
    captured = []

    def fail_after_process(self, module, *args, **kwargs):
        live = module.module
        assert isinstance(live._aq_replay, AffineQuantLinear)
        captured.append((live, live.weight.detach().clone()))
        process(self, module, *args, **kwargs)
        raise RuntimeError("injected failure after AffineQuant process")

    monkeypatch.setattr(AffineQuantProcessor, "process", fail_after_process)
    with pytest.raises(RuntimeError, match="injected failure"):
        model.quantize(CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1))
    assert captured
    for live, original_weight in captured:
        assert not hasattr(live, "_aq_replay")
        torch.testing.assert_close(live.weight, original_weight, rtol=0, atol=0)


@pytest.mark.parametrize("use_matrix", [True, False])
@pytest.mark.parametrize("sym", [False, True])
@pytest.mark.parametrize(
    "quant_device,dtype",
    [
        ("cpu", torch.float32),
        pytest.param(
            "cuda:0",
            torch.bfloat16,
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required"),
        ),
    ],
)
def test_affinequant_tiny_model_quantize_save_reload(tmp_path, sym, use_matrix, quant_device, dtype):
    source_dir = _tiny_model_dir(tmp_path, num_hidden_layers=2)
    qcfg = AffineQuantConfig(
        bits=4,
        group_size=8,
        sym=sym,
        epochs=1,
        micro_batch=2,
        use_matrix=use_matrix,
        use_shift=True,
        lwc=True,
        layout_version="affinequant-v2",
        offload_to_disk=False,
        device=quant_device,
    )
    model = GPTQModel.load(str(source_dir), quant=qcfg, dtype=dtype)
    model.quantize(
        CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1),
        backend=BACKEND.AFFINEQUANT_TORCH,
    )

    input_ids = torch.tensor([[1, 3, 5, 7]])
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()
    assert torch.isfinite(before).all()

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir), meta={"description": "AffineQuant fixture"})

    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "affinequant"
    assert quantization["format"] == "affinequant"
    assert quantization["quant_method"] == "affinequant"
    assert quantization["bits"] == 4
    assert quantization["group_size"] == 8
    assert quantization["sym"] is sym
    assert quantization["layout_version"] == "affinequant-v2"
    assert quantization["use_matrix"] is use_matrix

    reloaded = GPTQModel.load(str(output_dir), dtype=dtype, device="cpu")
    modules = {
        name: module for name, module in reloaded.model.named_modules() if isinstance(module, AffineQuantLinear)
    }
    assert modules
    assert {module.bits for module in modules.values()} == {4}
    assert {module.group_size for module in modules.values()} == {8}
    assert {module.sym for module in modules.values()} == {sym}
    assert {module.layout_version for module in modules.values()} == {"affinequant-v2"}
    assert {module.use_matrix for module in modules.values()} == {use_matrix}
    attention_module = modules["model.layers.0.self_attn.out"]
    attention_inverse = attention_module.aq_inverse
    if use_matrix:
        assert attention_inverse.shape == (attention_module.in_features, attention_module.in_features)
        assert torch.count_nonzero(attention_inverse[:8, 8:]) == 0
        assert torch.count_nonzero(attention_inverse[8:, :8]) == 0
        assert torch.count_nonzero(attention_inverse[:8, :8].triu(diagonal=1)) > 0
    else:
        assert attention_inverse.shape == (attention_module.in_features,)
        assert torch.isfinite(attention_inverse).all()

    checkpoint_path = output_dir / "model.safetensors"
    resave_dir = tmp_path / "resaved"
    reloaded.save(str(resave_dir))
    header_fields = {
        "format": "pt",
        "quant_method": "affinequant",
        "checkpoint_format": "affinequant",
        "layout_version": "affinequant-v2",
        "affinequant_bits": "4",
        "affinequant_group_size": "8",
        "affinequant_sym": str(sym).lower(),
        "affinequant_use_matrix": str(use_matrix).lower(),
    }
    with safe_open(checkpoint_path, framework="pt") as checkpoint:
        with safe_open(resave_dir / "model.safetensors", framework="pt") as resaved:
            for key, value in header_fields.items():
                assert checkpoint.metadata().get(key) == value
                assert resaved.metadata().get(key) == value
            assert checkpoint.metadata()["description"] == "AffineQuant fixture"
            for name, module in modules.items():
                suffixes = (
                    "aq_codes",
                    "aq_scales",
                    "aq_inverse",
                    "aq_shift",
                )
                if not sym:
                    suffixes += ("aq_zeros",)
                bias_name = "bias" if module.bias is not None else "aq_bias"
                suffixes += (bias_name,)
                payload_bytes_sum = 0
                for suffix in suffixes:
                    key = f"{name}.{suffix}"
                    stored = checkpoint.get_tensor(key)
                    assert torch.equal(getattr(module, suffix), stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                    payload_bytes_sum += stored.numel() * stored.element_size()
                stored_bias = getattr(module, bias_name)
                assert stored_bias.dtype == torch.float32
                assert "weight" not in module.state_dict()
                expected = payload_bytes(
                    module.out_features,
                    module.in_features,
                    module.group_size,
                    module.bits,
                    module.sym,
                )
                inverse_elements = (
                    module.in_features * module.in_features if use_matrix else module.in_features
                )
                expected += inverse_elements * 2 + module.in_features * 2
                expected += module.out_features * 4
                assert payload_bytes_sum == expected
                assert stored_bpw(
                    module.out_features,
                    module.in_features,
                    module.group_size,
                    module.bits,
                    module.sym,
                    include_inverse=True,
                    include_shift=True,
                    include_bias=True,
                    inverse_layout="matrix" if use_matrix else "diagonal",
                ) == pytest.approx(8 * expected / (module.in_features * module.out_features))

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    resaved_model = GPTQModel.load(str(resave_dir), dtype=dtype, device="cpu")
    with torch.inference_mode():
        torch.testing.assert_close(resaved_model.model(input_ids).logits, before, rtol=0, atol=0)


def test_affinequant_legacy_v1_square_load_and_resave(tmp_path):
    source_dir = _tiny_model_dir(tmp_path)
    qcfg = AffineQuantConfig(
        bits=4,
        group_size=8,
        sym=True,
        epochs=0,
        use_matrix=False,
        use_shift=True,
        lwc=False,
        layout_version="affinequant-v1",
        device="cpu",
    )
    model = GPTQModel.load(str(source_dir), quant=qcfg, dtype=torch.float32)
    model.quantize(CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1))
    input_ids = torch.tensor([[1, 3, 5, 7]])
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()

    output_dir = tmp_path / "legacy-v1"
    model.save(str(output_dir))
    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["layout_version"] == "affinequant-v1"
    assert quantization["use_matrix"] is False

    with safe_open(output_dir / "model.safetensors", framework="pt") as checkpoint:
        inverse = checkpoint.get_tensor("model.layers.0.self_attn.q.aq_inverse")
        assert inverse.shape[0] == inverse.shape[1]
        assert checkpoint.metadata()["affinequant_use_matrix"] == "false"

    reloaded = GPTQModel.load(str(output_dir), dtype=torch.float32, device="cpu")
    with torch.inference_mode():
        torch.testing.assert_close(reloaded.model(input_ids).logits, before, rtol=0, atol=0)
    resave_dir = tmp_path / "legacy-v1-resaved"
    reloaded.save(str(resave_dir))
    with safe_open(resave_dir / "model.safetensors", framework="pt") as resaved:
        assert torch.equal(
            resaved.get_tensor("model.layers.0.self_attn.q.aq_inverse"),
            inverse,
        )
    resaved_model = GPTQModel.load(str(resave_dir), dtype=torch.float32, device="cpu")
    with torch.inference_mode():
        torch.testing.assert_close(resaved_model.model(input_ids).logits, before, rtol=0, atol=0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("layout_version", "affinequant-v1"),
        ("use_matrix", True),
    ],
)
def test_affinequant_inconsistent_metadata_is_rejected(tmp_path, field, value):
    source_dir = _tiny_model_dir(tmp_path)
    qcfg = AffineQuantConfig(
        bits=4,
        group_size=8,
        sym=True,
        epochs=0,
        use_matrix=False,
        use_shift=True,
        lwc=False,
        layout_version="affinequant-v2",
        device="cpu",
    )
    model = GPTQModel.load(str(source_dir), quant=qcfg, dtype=torch.float32)
    model.quantize(CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1))
    rejected_dir = tmp_path / "rejected"
    rejected_dir.mkdir()
    saved_field = getattr(model.quantize_config, field)
    setattr(model.quantize_config, field, value)
    with pytest.raises(ValueError, match=rf"Cannot change {field} while saving an AffineQuant checkpoint"):
        model.save(str(rejected_dir))
    assert list(rejected_dir.iterdir()) == []
    setattr(model.quantize_config, field, saved_field)

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir))

    reloaded = GPTQModel.load(str(output_dir), dtype=torch.float32, device="cpu")
    setattr(reloaded.quantize_config, field, value)
    with pytest.raises(ValueError, match=rf"Cannot change {field} while saving an AffineQuant checkpoint"):
        reloaded.save(str(rejected_dir))
    assert list(rejected_dir.iterdir()) == []

    model_config_path = output_dir / "config.json"
    model_payload = json.loads(model_config_path.read_text())
    model_payload["quantization_config"][field] = value
    model_config_path.write_text(json.dumps(model_payload))
    quant_config_path = output_dir / "quantize_config.json"
    quant_payload = json.loads(quant_config_path.read_text())
    quant_payload[field] = value
    quant_config_path.write_text(json.dumps(quant_payload))
    with pytest.raises((ValueError, RuntimeError)):
        GPTQModel.load(str(output_dir), dtype=torch.float32, device="cpu")
