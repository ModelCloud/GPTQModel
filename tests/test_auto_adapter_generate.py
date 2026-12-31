# GPU=-1
from types import SimpleNamespace

import pytest

from gptqmodel import CalibrationConfig
from gptqmodel.adapter.adapter import Lora
from gptqmodel.models import auto


class _FakeNativeModel:
    def __init__(self):
        self.generate_calls = []

    def _eora_generate(self, **kwargs):
        self.generate_calls.append(kwargs)


def _run_adapter_generate(tmp_path, monkeypatch, *, device, auth=None):
    load_calls = []
    find_modules_calls = []

    quantized_model = SimpleNamespace(quantize_config="qcfg", model="quantized-model")
    native_model = _FakeNativeModel()

    def fake_load(cls, src, *args, **kwargs):
        load_calls.append((src, kwargs.copy()))
        if src == "quantized":
            return quantized_model
        if src == "native":
            return native_model
        raise AssertionError(f"unexpected load target: {src}")

    monkeypatch.setattr(auto.GPTQModel, "load", classmethod(fake_load))
    monkeypatch.setattr(
        auto,
        "find_modules",
        lambda module, layers: find_modules_calls.append((module, layers)) or {"module": object()},
    )
    monkeypatch.setattr(auto, "torch_empty_cache", lambda: None)

    adapter = Lora(path=str(tmp_path / "adapter"), rank=8)
    kwargs = {
        "adapter": adapter,
        "auth": auth,
        "packed": "quantized",
        "calibration": CalibrationConfig(dataset=["sample"]),
    }
    if device is not None:
        kwargs["placement"] = auto.PlacementConfig(device=device)

    auto.GPTQModel.adapter.generate("native", **kwargs)

    return load_calls, find_modules_calls, native_model.generate_calls


def test_adapter_generate_defaults_to_loader_device_selection(tmp_path, monkeypatch):
    load_calls, find_modules_calls, generate_calls = _run_adapter_generate(
        tmp_path,
        monkeypatch,
        device=None,
    )

    assert [kwargs["placement"] for _, kwargs in load_calls] == [None, None]
    assert find_modules_calls == [("quantized-model", [auto.TorchLinear])]
    assert generate_calls[0]["quantized_modules"].keys() == {"module"}


def test_adapter_generate_forwards_explicit_device(tmp_path, monkeypatch):
    load_calls, _, _ = _run_adapter_generate(
        tmp_path,
        monkeypatch,
        device="cuda:2",
        auth="test-credential",
    )

    assert [src for src, _ in load_calls] == ["quantized", "native"]
    assert [kwargs["auth"] for _, kwargs in load_calls] == ["test-credential"] * 2
    assert "quantization" not in load_calls[0][1]
    assert load_calls[1][1]["quantization"] == "qcfg"
    assert [kwargs["placement"] for _, kwargs in load_calls] == [auto.PlacementConfig(device="cuda:2")] * 2


@pytest.mark.parametrize(("auth", "error"), [(True, TypeError), (False, TypeError), (" ", ValueError)])
def test_adapter_generate_validates_auth_before_loading(tmp_path, monkeypatch, auth, error):
    def unexpected_load(*args, **kwargs):
        pytest.fail("Invalid credentials must fail before loading either checkpoint")

    monkeypatch.setattr(auto.GPTQModel, "load", unexpected_load)
    with pytest.raises(error, match="auth"):
        auto.GPTQModel.adapter.generate(
            tmp_path / "reference",
            packed=tmp_path / "packed",
            adapter=Lora(path=str(tmp_path / "adapter"), rank=8),
            calibration=CalibrationConfig(dataset=["sample"]),
            auth=auth,
        )
