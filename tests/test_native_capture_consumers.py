# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""Native activation storage follows each module's correction task and device."""

import threading

import pytest
import torch
from torch import nn

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig
from gptqmodel.looper.gptq_processor import GPTQProcessor
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY, NativeProcessor
from gptqmodel.quantization.config import FOEMConfig, G2PTQConfig, GPTAQConfig, GPTQConfig
from gptqmodel.quantization.foem import FOEM
from gptqmodel.quantization.gptaq import GPTAQ
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.torch import DEVICE_1
from tests.test_dynamic_native_capture_5762 import _tiny_checkpoint
from tests.test_native_sibling_input_sharing import _named


MASK = torch.tensor([[True, True, False], [False, False, False], [True, False, True]])
NAMES = ("gate", "up", "down")


def _rule(name, **settings):
    return {rf"+:.*\.{name}$": settings}


def _capture(config, *, routed=()):
    processor = NativeProcessor(tokenizer=None, qcfg=config, calibration=CalibrationConfig(batch_size=3))
    modules = {name: _named(nn.Linear(8, 8, bias=False), name) for name in NAMES}
    processor._mask_tls = threading.local()
    processor._mask_tls.value = MASK
    processor._set_current_batch_index(0)
    activation = torch.arange(72, dtype=torch.float32).reshape(3, 3, 8)
    for name, module in modules.items():
        if name in routed:
            module.state["is_routed_expert"] = True
        processor.preprocess(module)
        processor.pre_process_fwd_hook(name)(module.module, (activation,), None)
    for module in modules.values():
        processor.process(module)
    return {
        name: [entry[1] if isinstance(entry, tuple) else entry for entry in module.state[NATIVE_INPUTS_STATE_KEY]]
        for name, module in modules.items()
    }


def test_exclusions_and_routed_experts_do_not_store_inputs():
    entries = _capture(
        GPTQConfig(gptaq=GPTAQConfig(device="cpu"), dynamic={r"-:.*\.gate$": {}}), routed=("up",),
    )

    assert {name: len(rows) for name, rows in entries.items()} == {"gate": 0, "up": 0, "down": 2}


def test_gptaq_device_outranks_foem_device():
    entries = _capture(GPTQConfig(
        foem=FOEMConfig(alpha=0.25, device="cpu"),
        dynamic=_rule("up", gptaq={"device": "meta"}),
    ))

    assert {name: {row.device.type for row in rows} for name, rows in entries.items()} == {
        "gate": {"cpu"}, "up": {"meta"}, "down": {"cpu"},
    }


@pytest.mark.parametrize("settings", [
    {},
    {"gptaq": GPTAQConfig(device="cpu")},
    {"foem": FOEMConfig(alpha=0.25, device="cpu")},
    {"dynamic": _rule("up", gptaq=True)},
    {"gptaq": GPTAQConfig(), "dynamic": _rule("up", gptaq=False)},
    {"gptaq": GPTAQConfig(), "dynamic": _rule("up", gptaq={"alpha": 0.0})},
    {"foem": FOEMConfig(alpha=0.25), "dynamic": _rule("up", foem={"alpha": 0.0})},
    {"gptaq": GPTAQConfig(alpha=0.0), "foem": FOEMConfig(alpha=0.25)},
    {"gptaq": GPTAQConfig(), "dynamic": {r"-:.*\.up$": {}}},
    {"foem": FOEMConfig(alpha=0.25), "dynamic": _rule("up", foem={"beta": 0.2})},
    {"foem": FOEMConfig(alpha=0.25), "dynamic": _rule("up", gptaq={"alpha": 0.0})},
    {"g2ptq": G2PTQConfig()},
    {"g2ptq": G2PTQConfig(), "dynamic": _rule("up", g2ptq=False, foem={"alpha": 0.25})},
])
def test_capture_agrees_with_selected_task(settings):
    config = GPTQConfig(bits=4, group_size=8, offload=OffloadConfig(enabled=False), **settings)
    entries = _capture(config)
    module = _named(nn.Linear(8, 8, bias=False), "up")
    module.state[NATIVE_INPUTS_STATE_KEY] = entries["up"]
    processor = GPTQProcessor(tokenizer=None, qcfg=config, calibration=CalibrationConfig())
    processor.preprocess(module)
    task = processor.tasks.get("up")
    reads_native = (
        isinstance(task, GPTAQ) and task._use_native_delta
        or isinstance(task, FOEM) and task.gptaq
    )
    assert bool(entries["up"]) == reads_native
    if task is not None:
        task.free()


def test_reused_short_name_drops_previous_layers_device():
    config = GPTQConfig(foem=FOEMConfig(alpha=0.25, device="meta"), dynamic=_rule("up", gptaq={"device": "cpu"}))
    processor = NativeProcessor(tokenizer=None, qcfg=config, calibration=CalibrationConfig())
    module = _named(nn.Linear(8, 8, bias=False), "up")
    processor.preprocess(module)
    # The next layer's rule names no device and there is no global GPTAQ device to inherit.
    config.dynamic = _rule("up", gptaq=True)
    processor.preprocess(module)
    processor.pre_process_fwd_hook("up")(module.module, (torch.ones(1, 3, 8),), None)
    processor.process(module)

    assert module.state[NATIVE_INPUTS_STATE_KEY][0][1].device.type == "meta"


def test_selected_invalid_device_is_reported():
    with pytest.raises(RuntimeError) as exc:
        _capture(GPTQConfig(dynamic=_rule("up", foem={"alpha": 0.25, "device": "not-a-device"})))
    assert "not-a-device" in str(exc.value)


@pytest.mark.parametrize("option", ["gptaq", "foem"])
def test_selective_capture_preserves_packed_outputs(tmp_path, monkeypatch, option):
    source = tmp_path / "source"
    source.mkdir()
    _tiny_checkpoint(source)
    generator = torch.Generator().manual_seed(3)
    calibration = [{"input_ids": torch.randint(4, 128, (32,), generator=generator).tolist()} for _ in range(4)]
    original_preprocess = NativeProcessor.preprocess
    original_process = NativeProcessor.process
    stored = {}

    def record(self, module, *args, **kwargs):
        original_process(self, module, *args, **kwargs)
        stored[module.full_name] = len(module.state[NATIVE_INPUTS_STATE_KEY])

    def capture_all(self, module):
        original_preprocess(self, module)
        self.native_inp_caches[module.name] = []

    def quantize():
        config = GPTQConfig(
            bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False),
            dynamic={r"+:model\.layers\.0\.self_attn\.q$": {option: {"alpha": 0.25, "device": "cpu"}}},
        )
        model = GPTQModel.load(str(source), quantization=config, dtypes=DtypeConfig(compute=torch.float16), backend=BACKEND.TORCH)
        model.quantize(CalibrationConfig(dataset=calibration, batch_size=2), backend=BACKEND.TORCH)
        return {name: tensor.clone() for name, tensor in model.model.state_dict().items()}

    monkeypatch.setattr(NativeProcessor, "process", record)
    selective = quantize()
    assert stored["model.layers.0.self_attn.q"] == 2
    assert len(stored) == 7
    assert all(count == 0 for name, count in stored.items() if name != "model.layers.0.self_attn.q")
    monkeypatch.setattr(NativeProcessor, "preprocess", capture_all)
    reference = quantize()
    assert any(name.endswith(".qweight") for name in selective)
    assert selective.keys() == reference.keys()
    for name, tensor in selective.items():
        torch.testing.assert_close(tensor, reference[name], rtol=0, atol=0)


@pytest.mark.parametrize("option, cls", [("gptaq", GPTAQConfig), ("foem", FOEMConfig)])
@pytest.mark.parametrize("as_object", [False, True])
@pytest.mark.parametrize("device", [None, "auto", torch.device("cpu")])
def test_dynamic_staging_survives_config_roundtrip(tmp_path, option, cls, as_object, device):
    from gptqmodel.quantization.config import QuantizeConfig

    settings = {"alpha": 0.25}
    if device is not None:
        settings["device"] = device
    override = cls(**settings) if as_object else settings
    config = GPTQConfig(
        **{option: cls(alpha=0.25, device="meta")},
        dynamic=_rule("up", **{option: override}),
    )
    expected_up = "meta" if device is None or (as_object and device == "auto") else (
        DEVICE_1.type if device == "auto" else "cpu"
    )

    def check(candidate):
        entries = _capture(candidate)
        assert {name: {row.device.type for row in rows} for name, rows in entries.items()} == {
            "gate": {"meta"}, "up": {expected_up}, "down": {"meta"},
        }
        assert all(len(rows) == 2 for rows in entries.values())
        for gate, up, down in zip(entries["gate"], entries["up"], entries["down"], strict=True):
            assert gate is down
            assert (gate is up) == (expected_up == "meta")
        if expected_up == "cpu":
            source = torch.arange(72, dtype=torch.float32).reshape(3, 3, 8)
            torch.testing.assert_close(entries["up"][0], source[0, :2], rtol=0, atol=0)

    check(config)
    config.save(tmp_path)
    restored = QuantizeConfig.load(tmp_path)
    check(restored)
    check(config)
    serialized = restored.to_dict()["dynamic"][next(iter(config.dynamic))][option]
    if device is None or (as_object and device == "auto"):
        assert "device" not in serialized
    else:
        assert serialized["device"] == str(device)


def test_disabled_gptaq_uses_selected_foem_staging_after_roundtrip(tmp_path):
    from gptqmodel.quantization.config import QuantizeConfig

    config = GPTQConfig(
        gptaq=GPTAQConfig(device="cpu"), foem=FOEMConfig(alpha=0.25, device="meta"),
        dynamic=_rule("up", gptaq=False),
    )
    config.save(tmp_path)
    for candidate in (config, QuantizeConfig.load(tmp_path)):
        entries = _capture(candidate)
        assert {name: {row.device.type for row in rows} for name, rows in entries.items()} == {
            "gate": {"cpu"}, "up": {"meta"}, "down": {"cpu"},
        }
        for gate, down in zip(entries["gate"], entries["down"], strict=True):
            assert gate.data_ptr() == down.data_ptr()
