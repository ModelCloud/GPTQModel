# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end ReCast model lifecycle: quantize, save, reload, forward."""

from __future__ import annotations

import copy
import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, SaveConfig
from gptqmodel.nn_modules.qlinear.recast import ReCastLinear
from gptqmodel.quantization.config import ReCastConfig


pytestmark = [pytest.mark.cpu]


def _tiny_model_dir(tmp_path, *, layers=1):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.tiny_remote_models import build_wordlevel_tokenizer

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    config = Qwen2Config(
        num_hidden_layers=layers,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).save_pretrained(source_dir)
    build_wordlevel_tokenizer().save(source_dir)
    return source_dir


def _calibration():
    return [
        {
            "input_ids": torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15]]),
            "attention_mask": torch.ones((1, 8), dtype=torch.int64),
        }
        for _ in range(4)
    ]


@pytest.mark.parametrize(
    "sym,ternary,mode,suffixes",
    [
        (True, False, "signed", ("recast_codes", "recast_scales")),
        (False, False, "asymmetric", ("recast_codes", "recast_scales", "recast_zeros")),
        (True, True, "ternary", ("recast_codes", "recast_scales")),
    ],
)
def test_recast_tiny_model_quantize_save_reload(
    tmp_path, sym, ternary, mode, suffixes
):
    source_dir = _tiny_model_dir(tmp_path)
    qcfg = ReCastConfig(
        bits=2,
        group_size=8,
        sym=sym,
        ternary=ternary,
        quantizer="rtn",
        steps=0,
        prefix_width=0,
        micro_batch=1,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    model.quantize(
        CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1),
        backend=BACKEND.RECAST_TORCH,
    )

    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]])
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()

    output_dir = tmp_path / "quantized"
    model.save(
        str(output_dir),
        config=SaveConfig(meta={"layout_version": "caller-value", "description": "ReCast fixture"}),
    )

    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "recast"
    assert quantization["format"] == "recast"
    assert quantization["quant_method"] == "recast"
    assert quantization["bits"] == 2
    assert quantization["group_size"] == 8
    assert quantization["sym"] is sym
    assert quantization["ternary"] is ternary
    assert quantization["layout_version"] == "recast-uniform-v1"
    assert quantization["recast_mode"] == mode

    sidecar = json.loads((output_dir / "quantize_config.json").read_text())
    assert sidecar["method"] == "recast"
    assert sidecar["format"] == "recast"
    assert sidecar["recast_mode"] == mode

    reloaded = GPTQModel.load(
        str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu")
    )
    modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, ReCastLinear)
    }
    assert modules
    assert {module.recast_mode for module in modules.values()} == {mode}

    checkpoint_path = output_dir / "model.safetensors"
    resave_dir = tmp_path / "resaved"
    reloaded.save(str(resave_dir))
    header_fields = {
        "format": "pt",
        "quant_method": "recast",
        "checkpoint_format": "recast",
        "layout_version": "recast-uniform-v1",
        "recast_bits": "2",
        "recast_group_size": "8",
        "recast_mode": mode,
    }
    with safe_open(checkpoint_path, framework="pt") as checkpoint:
        with safe_open(resave_dir / "model.safetensors", framework="pt") as resaved:
            for key, value in header_fields.items():
                assert checkpoint.metadata().get(key) == value
                assert resaved.metadata().get(key) == value
            assert checkpoint.metadata()["description"] == "ReCast fixture"
            for name, module in modules.items():
                payload_bytes = 0
                for suffix in suffixes:
                    key = f"{name}.{suffix}"
                    stored = checkpoint.get_tensor(key)
                    assert torch.equal(getattr(module, suffix), stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                    payload_bytes += stored.numel() * stored.element_size()
                if module.bias is not None:
                    key = f"{name}.bias"
                    stored = checkpoint.get_tensor(key)
                    assert stored.dtype == torch.float32
                    assert torch.equal(module.bias, stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                assert "weight" not in module.state_dict()
                groups = module.recast_scales.shape[1]
                code_bytes = module.recast_codes.shape[1]
                expected = module.out_features * (
                    code_bytes + 2 * groups * (2 if mode == "asymmetric" else 1)
                )
                assert payload_bytes == expected
                bpw = 8 * payload_bytes / (module.in_features * module.out_features)
                assert bpw == pytest.approx(8 * expected / (module.in_features * module.out_features))

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    resaved_model = GPTQModel.load(str(resave_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"))
    with torch.inference_mode():
        torch.testing.assert_close(
            resaved_model.model(input_ids).logits, before, rtol=0, atol=0
        )


def test_recast_gptq_with_prefix_rescale(tmp_path):
    source_dir = _tiny_model_dir(tmp_path, layers=2)
    qcfg = ReCastConfig(
        bits=2,
        group_size=8,
        sym=True,
        ternary=False,
        quantizer="gptq",
        steps=2,
        prefix_width=1,
        micro_batch=1,
        learning_rate=1e-3,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    model.quantize(
        CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1),
        backend=BACKEND.RECAST_TORCH,
    )
    modules = [
        module
        for module in model.model.modules()
        if isinstance(module, ReCastLinear)
    ]
    assert len(modules) >= 4
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]])
    with torch.inference_mode():
        logits = model.model(input_ids).logits
    assert torch.isfinite(logits).all()


def test_recast_block_shaping_uses_prefix_and_config_clips(tmp_path, monkeypatch):
    from gptqmodel.looper.recast_processor import ReCastProcessor
    from gptqmodel.quantization.recast import ReCastBlockOptimizer

    dropped = []
    original_drop = ReCastProcessor._drop_shaped_layer

    def record_drop(self, layer_index):
        dropped.append(layer_index)
        return original_drop(self, layer_index)

    monkeypatch.setattr(ReCastProcessor, "_drop_shaped_layer", record_drop)

    runs = []
    original_run = ReCastBlockOptimizer.run

    def record_run(self, loss_fn, *, project=None):
        runs.append((self.steps, len(self.parameters)))
        return original_run(self, loss_fn, project=project)

    monkeypatch.setattr(ReCastBlockOptimizer, "run", record_run)

    grid_ratios = []
    from gptqmodel.looper import recast_processor as recast_processor_module

    original_init = recast_processor_module.initialize_recast_grid

    def record_init(*args, **kwargs):
        if kwargs.get("clip_ratios") is not None:
            grid_ratios.append(tuple(kwargs["clip_ratios"]))
        return original_init(*args, **kwargs)

    monkeypatch.setattr(
        recast_processor_module, "initialize_recast_grid", record_init
    )

    source_dir = _tiny_model_dir(tmp_path, layers=2)
    qcfg = ReCastConfig(
        bits=2,
        group_size=8,
        sym=True,
        ternary=False,
        quantizer="rtn",
        steps=2,
        prefix_width=1,
        micro_batch=1,
        learning_rate=1e-3,
        clip_min=0.4,
        clip_max=0.9,
        clip_step=0.1,
        true_sequential=False,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    model.quantize(
        CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1),
        backend=BACKEND.RECAST_TORCH,
    )
    assert dropped == []
    assert len(runs) == 2
    assert [steps for steps, _ in runs] == [2, 2]
    assert runs[1][1] > runs[0][1]
    assert grid_ratios
    expected_ratios = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    assert all(
        ratio == pytest.approx(expected_ratios) for ratio in grid_ratios
    )


@pytest.mark.parametrize("predictions,expected", [((1e19, 1e19), 1e38), ((2e19, 0.0), 2e38)])
def test_recast_block_shaping_accumulates_large_token_losses(tmp_path, monkeypatch, predictions, expected):
    from gptqmodel.looper import recast_processor

    token_loss = recast_processor.recast_token_loss
    optimizer_step = recast_processor.ReCastBlockOptimizer.step
    shaped_losses = []

    batches = iter(predictions)

    def large_token_loss(produced, target, **kwargs):
        # Either the weighted sum or an individual batch can exceed FP32 before averaging.
        return token_loss(produced.float() * 0 + next(batches), torch.ones_like(target), **kwargs)

    def record_step(self, *args, **kwargs):
        loss = optimizer_step(self, *args, **kwargs)
        shaped_losses.append(loss)
        return loss

    monkeypatch.setattr(recast_processor, "recast_token_loss", large_token_loss)
    monkeypatch.setattr(recast_processor.ReCastBlockOptimizer, "step", record_step)
    source_dir = _tiny_model_dir(tmp_path)
    qcfg = ReCastConfig(
        bits=2,
        group_size=8,
        quantizer="rtn",
        steps=1,
        prefix_width=0,
        micro_batch=2,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    model.quantize(
        CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1),
        backend=BACKEND.RECAST_TORCH,
    )
    assert shaped_losses == pytest.approx([expected], rel=1e-6)
    assert any(isinstance(module, ReCastLinear) for module in model.model.modules())


def test_recast_prefix_rescaling_updates_packed_prefix_scales(tmp_path):
    def quantize_prefix(width, directory):
        directory.mkdir()
        source_dir = _tiny_model_dir(directory, layers=2)
        qcfg = ReCastConfig(
            bits=2,
            group_size=8,
            sym=True,
            ternary=False,
            quantizer="rtn",
            steps=2,
            prefix_width=width,
            micro_batch=1,
            learning_rate=1e-2,
            offload=OffloadConfig(enabled=False),
            placement=PlacementConfig(device="cpu"),
        )
        model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
        model.quantize(
            CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1),
            backend=BACKEND.RECAST_TORCH,
        )
        return {
            name: module.recast_scales.clone()
            for name, module in model.model.named_modules()
            if isinstance(module, ReCastLinear)
            and name.startswith("model.layers.0.")
        }

    without_prefix = quantize_prefix(0, tmp_path / "without")
    with_prefix = quantize_prefix(1, tmp_path / "with")
    assert set(without_prefix) == set(with_prefix)
    assert any(
        not torch.equal(without_prefix[name], with_prefix[name])
        for name in without_prefix
    )


@pytest.mark.parametrize("steps", [0, 2])
def test_recast_dynamic_bits_quantize_and_reload(tmp_path, steps):
    source_dir = _tiny_model_dir(tmp_path)
    override = "model.layers.0.self_attn.out"
    qcfg = ReCastConfig(
        bits=2,
        group_size=8,
        dynamic={r"^model\.layers\.0\.self_attn\.out$": {"bits": 3}},
        quantizer="rtn",
        steps=steps,
        prefix_width=0,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    model.quantize(CalibrationConfig(dataset=_calibration(), min_length=1))
    output_dir = tmp_path / "quantized"
    model.save(str(output_dir))
    reloaded = GPTQModel.load(str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"))

    input_ids = torch.tensor([[1, 3, 5, 7]])
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded.model(input_ids).logits, model.model(input_ids).logits, rtol=0, atol=0
        )
    for wrapper in (model, reloaded):
        linears = {name: child for name, child in wrapper.model.named_modules() if isinstance(child, ReCastLinear)}
        assert linears[override].bits == 3
        assert linears[override].recast_codes.shape[-1] == 12
        assert {child.bits for name, child in linears.items() if name != override} == {2}


def test_recast_refreshes_intermediate_prefix_input(tmp_path, monkeypatch):
    from gptqmodel.looper.recast_processor import ReCastProcessor

    original_shape = ReCastProcessor._shape_layer
    observed = []

    def inspect_refresh(self, layer_index):
        if layer_index != 2:
            return original_shape(self, layer_index)
        anchor = self._recast_noisy_input_by_layer[0][0][0]
        stale = self._recast_noisy_input_by_layer[1][0][0].clone()
        state = self._recast_layer_state[0]
        original_shape(self, layer_index)
        layer = copy.deepcopy(self._recast_model.model.get_submodule("model.layers.0"))
        kwargs = self._replay_kwargs(
            block=layer,
            captured=state["kwargs"][0],
            position_ids=state["position_ids"][0],
            attention_mask=state["attention_masks"][0],
            device=anchor.device,
        )
        with torch.inference_mode():
            expected = layer(anchor, **kwargs)
        refreshed = self._recast_noisy_input_by_layer[1][0][0]
        observed.append((stale, refreshed, expected))

    monkeypatch.setattr(ReCastProcessor, "_shape_layer", inspect_refresh)
    source_dir = _tiny_model_dir(tmp_path, layers=3)
    qcfg = ReCastConfig(
        bits=2,
        group_size=8,
        quantizer="rtn",
        steps=2,
        prefix_width=2,
        learning_rate=1e-2,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))
    model.quantize(CalibrationConfig(dataset=_calibration(), min_length=1))

    [(stale, refreshed, expected)] = observed
    assert not torch.allclose(stale, expected)
    torch.testing.assert_close(refreshed, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_recast_accelerator_quantize_and_forward(tmp_path):
    source_dir = _tiny_model_dir(tmp_path, layers=2)
    qcfg = ReCastConfig(
        bits=2,
        group_size=8,
        sym=True,
        ternary=False,
        quantizer="gptq",
        steps=2,
        prefix_width=1,
        micro_batch=1,
        learning_rate=1e-3,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cuda"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    model.quantize(
        CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1),
        backend=BACKEND.RECAST_TORCH,
    )
    modules = [
        module
        for module in model.model.modules()
        if isinstance(module, ReCastLinear)
    ]
    assert modules
    device = next(model.model.parameters()).device
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]], device=device)
    with torch.inference_mode():
        logits = model.model(input_ids).logits
    assert torch.isfinite(logits).all()
