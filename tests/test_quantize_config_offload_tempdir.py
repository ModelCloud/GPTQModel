# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import threading
from types import SimpleNamespace

import torch

import gptqmodel.quantization.config as quant_config_module
from gptqmodel import OffloadConfig
from gptqmodel.looper.exllamav3_processor import EXL3Processor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models.shared_input import build_shared_input_plan
from gptqmodel.quantization import EXL3Config, QuantizeConfig
from gptqmodel.utils.load_policy import PlacementConfig


def test_quantize_config_offload_path_defaults_to_tempdir(monkeypatch):
    class FakeTemporaryDirectory:
        def __init__(self, *, prefix):
            assert prefix == "gptqmodel_"
            self.name = "/tmp/gptqmodel_quant_cfg"

        def cleanup(self):
            return None

    monkeypatch.setattr(quant_config_module, "_SharedTemporaryDirectory", FakeTemporaryDirectory)

    cfg = QuantizeConfig(offload=OffloadConfig(enabled=True))

    assert cfg.offload.path == "/tmp/gptqmodel_quant_cfg"
    assert isinstance(cfg._offload_temp_dir, FakeTemporaryDirectory)


def test_exl3_config_offload_path_defaults_to_tempdir(monkeypatch):
    class FakeTemporaryDirectory:
        def __init__(self, *, prefix):
            assert prefix == "gptqmodel_"
            self.name = "/tmp/gptqmodel_exl3_cfg"

        def cleanup(self):
            return None

    monkeypatch.setattr(quant_config_module, "_SharedTemporaryDirectory", FakeTemporaryDirectory)

    cfg = EXL3Config(offload=OffloadConfig(enabled=True))

    assert cfg.offload.path == "/tmp/gptqmodel_exl3_cfg"
    assert isinstance(cfg._offload_temp_dir, FakeTemporaryDirectory)


def test_exl3_projection_capture_does_not_allocate_an_offload_tempdir(
    monkeypatch,
    tmp_path,
):
    def unexpected_tempdir():
        raise AssertionError("projection Hessian capture allocated a tempdir")

    monkeypatch.setattr(
        quant_config_module,
        "_create_temp_offload_dir",
        unexpected_tempdir,
    )
    qcfg = EXL3Config(
        bits=2.0,
        offload=OffloadConfig(enabled=True, path=str(tmp_path / 'shared-offload')),
        placement=PlacementConfig(device="cpu"),
    )
    processor = EXL3Processor.__new__(EXL3Processor)
    processor.qcfg = qcfg
    processor.tasks = {}
    processor.total_calibration_tokens = 8

    module = NamedModule(
        torch.nn.Linear(128, 16, bias=False),
        name="gate_proj",
        full_name="model.layers.0.mlp.experts.0.gate_proj",
        layer_index=0,
    )
    processor.preprocess(module)

    capture = processor.tasks[module.name]["capture"]
    assert capture.qcfg.offload.enabled is False
    assert capture.qcfg.offload.path is None
    assert processor.tasks[module.name]["qcfg"].offload.path == str(
        tmp_path / "shared-offload"
    )


def test_exl3_gate_up_uses_the_placement_device_and_generic_dedup(tmp_path):
    qcfg = EXL3Config(
        bits=2.0,
        offload=OffloadConfig(enabled=True, path=str(tmp_path / 'shared-offload')),
        placement=PlacementConfig(device="cpu"),
        moe_vram_strategy_devices=["cpu"],
    )
    processor = EXL3Processor.__new__(EXL3Processor)
    processor.qcfg = qcfg
    processor.tasks = {}
    processor.total_calibration_tokens = 8
    processor.lock = threading.RLock()

    for projection in ("gate_proj", "up_proj"):
        module = NamedModule(
            torch.nn.Linear(128, 8, bias=False),
            name=f"mlp.experts.7.{projection}",
            full_name=f"model.layers.0.mlp.experts.7.{projection}",
            layer_index=0,
        )
        module.moe_enabled = True
        module.state["preferred_quant_device"] = torch.device("cpu")
        processor.preprocess(module)

    gate = processor.tasks["mlp.experts.7.gate_proj"]["capture"]
    up = processor.tasks["mlp.experts.7.up_proj"]["capture"]
    assert gate._hessian_state is not up._hessian_state
    assert "hessian_capture" not in processor.tasks["mlp.experts.7.gate_proj"]

    processor._init_shared_input_capture()
    plan = build_shared_input_plan(
        [
            "model",
            "layers",
            "#",
            {"mlp": {"experts": {"#": ("gate_proj:0:in=x", "up_proj:0:in=x")}}},
        ],
        [["mlp.experts.7.gate_proj", "mlp.experts.7.up_proj"]],
    )
    model = SimpleNamespace(
        shared_input_plan=lambda **kwargs: plan,
        model=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=1)),
        quantize_config=qcfg,
    )
    names = ["mlp.experts.7.gate_proj", "mlp.experts.7.up_proj"]
    leaders = processor.begin_shared_input_capture(model, names)
    assert leaders == {"mlp.experts.7.up_proj": "mlp.experts.7.gate_proj"}
    assert gate.hessian_accumulator_device == torch.device("cpu")
    assert up.hessian_accumulator_device == torch.device("cpu")
    processor.end_shared_input_capture(names)

    assert gate._hessian_state is up._hessian_state
    assert gate._hessian_capture_enabled is True
    assert up._hessian_capture_enabled is False
