# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""Empty GPTQ runs cannot be saved or rotated a second time."""

import pytest
import torch

from gptqmodel import (
    BACKEND,
    CalibrationConfig,
    DtypeConfig,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
    QuantizeConfig,
    QuantizeEmbed,
)
from gptqmodel.looper.gptq_processor import GPTQProcessor
from gptqmodel.models import base
from gptqmodel.quantization.config import NormConfig, RTNConfig
from tests.test_dynamic_native_capture_5762 import _tiny_checkpoint


pytestmark = pytest.mark.cpu


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source"
    path.mkdir()
    _tiny_checkpoint(path)
    generator = torch.Generator().manual_seed(1)
    dataset = [{"input_ids": torch.randint(4, 128, (32,), generator=generator).tolist()} for _ in range(4)]
    return path, dataset


def _load(source, dynamic=None, rotation=None, config=QuantizeConfig):
    return GPTQModel.load(
        str(source[0]), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16),
        quantization=config(
            bits=8, group_size=32, device="cpu", offload=OffloadConfig(enabled=False),
            dynamic=dynamic, rotation=rotation,
        ),
    )


def _quantize(model, source):
    model.quantize(CalibrationConfig(dataset=source[1], batch_size=1, min_length=1), backend=BACKEND.TORCH)


def test_all_excluded_run_refuses_save(source, tmp_path):
    model = _load(source, {r"-:.*": {}})
    _quantize(model, source)
    assert not any(name.endswith(".qweight") for name in model.model.state_dict())
    output = tmp_path / "output"
    output.mkdir()
    (output / "config.json").write_text('{"previous": true}')
    with pytest.raises(ValueError, match="Save aborted"):
        model.save(str(output))
    assert {path.name for path in output.iterdir()} == {"config.json"}
    assert (output / "config.json").read_text() == '{"previous": true}'


@pytest.mark.parametrize("entry,mode", [("quantize", QuantizeEmbed.BOTH), ("requantize", QuantizeEmbed.OUTPUT)])
def test_unrotated_empty_run_can_quantize_endpoints(source, tmp_path, entry, mode):
    model = _load(source, {r"-:model\.layers\..*": {}})
    _quantize(model, source)
    with pytest.raises(ValueError, match="Save aborted"):
        model.save(str(tmp_path / "empty"))
    with pytest.raises(EnvironmentError, match="already quantized"):
        _quantize(model, source)

    calibration = CalibrationConfig(dataset=source[1], batch_size=1, min_length=1)
    getattr(model, entry)(calibration, embed_quant_mode=mode, backend=BACKEND.TORCH)
    assert any(name.endswith(".qweight") for name in model.model.state_dict())
    output = tmp_path / "output"
    model.save(str(output))
    reloaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16))
    tokens = torch.tensor([source[1][0]["input_ids"]])
    torch.testing.assert_close(reloaded.model(tokens).logits, model.model(tokens).logits, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("config", [QuantizeConfig, RTNConfig])
def test_rotated_empty_run_retry_refuses_before_mutation(source, monkeypatch, config):
    rotated = []
    original_rotate = base.rotate_model

    def record_rotation(*args, **kwargs):
        result = original_rotate(*args, **kwargs)
        rotated.append(True)
        return result

    monkeypatch.setattr(base, "rotate_model", record_rotation)
    model = _load(source, {r"-:.*": {}}, "hadamard", config)
    original_weight = model.model.get_input_embeddings().weight.detach().clone()
    _quantize(model, source)
    assert len(rotated) == 1
    assert not torch.equal(original_weight, model.model.get_input_embeddings().weight)
    weights = {name: tensor.clone() for name, tensor in model.model.state_dict().items()}
    tokens = torch.tensor([source[1][0]["input_ids"]])
    before = model.model(tokens).logits.detach()
    model.quantize_config.dynamic = None
    with pytest.raises(EnvironmentError, match="rotated the weights"):
        _quantize(model, source)
    calibration = CalibrationConfig(dataset=source[1], batch_size=1, min_length=1)
    with pytest.raises(EnvironmentError, match="rotated the weights"):
        model.quantize(calibration, embed=QuantizeEmbed.OUTPUT, backend=BACKEND.TORCH)
    with pytest.raises(EnvironmentError, match="rotated the weights"):
        model.requantize(calibration, embed=QuantizeEmbed.OUTPUT, backend=BACKEND.TORCH)
    with pytest.raises(EnvironmentError, match="rotated the weights"):
        model.requantize(calibration, norm=NormConfig(teacher=str(source[0])), backend=BACKEND.TORCH)
    assert len(rotated) == 1
    for name, tensor in model.model.state_dict().items():
        torch.testing.assert_close(tensor, weights[name], rtol=0, atol=0)
    torch.testing.assert_close(model.model(tokens).logits, before, rtol=0, atol=0)


def test_retry_after_failed_rotated_run_is_refused(source, monkeypatch):
    model = _load(source, rotation="hadamard")

    def fail(*args, **kwargs):
        raise RuntimeError("injected")

    with monkeypatch.context() as patch:
        # Fail after packing: packed modules alone do not make the run complete.
        patch.setattr(GPTQProcessor, "finalize", fail)
        with pytest.raises(RuntimeError, match="injected"):
            _quantize(model, source)
    assert not model.quantized
    weight = model.model.get_input_embeddings().weight.detach().clone()
    with pytest.raises(EnvironmentError, match="rotated the weights"):
        _quantize(model, source)
    assert torch.equal(model.model.get_input_embeddings().weight, weight)


def test_partial_exclusion_preserves_packed_checkpoint(source, tmp_path):
    model = _load(source, {r"-:.*mlp.*": {}})
    _quantize(model, source)
    packed = {name: tensor.clone() for name, tensor in model.model.state_dict().items() if name.endswith(".qweight")}
    assert packed and all("self_attn" in name for name in packed)
    output = tmp_path / "output"
    model.save(str(output))
    reloaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16))
    for name, tensor in packed.items():
        torch.testing.assert_close(reloaded.model.state_dict()[name], tensor, rtol=0, atol=0)
    tokens = torch.tensor([source[1][0]["input_ids"]])
    torch.testing.assert_close(reloaded.model(tokens).logits, model.model(tokens).logits, rtol=1e-5, atol=1e-6)


def test_completed_rotation_skips_second_fusion(source, monkeypatch):
    model = _load(source, rotation="hadamard")
    _quantize(model, source)
    weight = model.model.get_input_embeddings().weight.detach().clone()

    def unexpected_fusion(*args, **kwargs):
        pytest.fail("endpoint quantization must not fuse and rotate the model again")

    monkeypatch.setattr(base, "fuse_layer_norms", unexpected_fusion)
    calibration = CalibrationConfig(dataset=source[1], batch_size=1, min_length=1)
    model.quantize(calibration, embed=QuantizeEmbed.OUTPUT, backend=BACKEND.TORCH)
    assert torch.equal(model.model.get_input_embeddings().weight, weight)
    assert "lm_head.qweight" in model.model.state_dict()


def test_rotation_failure_after_finalize_blocks_endpoint_retry(source, monkeypatch):
    model = _load(source, rotation="hadamard")

    def fail(*args, **kwargs):
        raise RuntimeError("online setup failed")

    with monkeypatch.context() as patch:
        patch.setattr(base, "_setup_rotation_online_had", fail)
        with pytest.raises(RuntimeError, match="online setup failed"):
            _quantize(model, source)
    assert model.quantized
    calibration = CalibrationConfig(dataset=source[1], batch_size=1, min_length=1)
    with pytest.raises(EnvironmentError, match="rotated the weights"):
        model.requantize(calibration, embed=QuantizeEmbed.OUTPUT, backend=BACKEND.TORCH)
