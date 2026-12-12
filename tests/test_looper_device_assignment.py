import threading
from types import SimpleNamespace

import torch

from gptqmodel.looper import execution_state as execution_state_module
from gptqmodel.looper import weight_only_looper as weight_only_looper_module
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.weight_only_looper import WeightOnlyLooper
from gptqmodel.models._const import CPU


def _bare_looper() -> WeightOnlyLooper:
    looper = object.__new__(WeightOnlyLooper)
    looper.processor = SimpleNamespace(qcfg=None)
    looper.gptq_model = SimpleNamespace(
        model=torch.nn.Linear(1, 1),
        quant_region_timer=None,
    )
    looper._quant_devices = [CPU]
    looper._dense_quant_devices = [CPU]
    looper._moe_quant_devices = [CPU]
    looper._module_device_map = {}
    looper._quant_device_rr = 0
    looper._quant_device_lock = threading.Lock()
    looper._quant_device_event_prefix = "weight_only_"
    return looper


def test_prepare_reuses_preassigned_device_and_keeps_telemetry(monkeypatch):
    """The subset scheduler resolves the device; prepare must not take the lock twice."""

    events = []
    monkeypatch.setattr(weight_only_looper_module, "device_telemetry_enabled", lambda: True)
    monkeypatch.setattr(
        weight_only_looper_module,
        "emit_device_telemetry",
        lambda event, **fields: events.append(event),
    )
    monkeypatch.setattr(
        execution_state_module,
        "emit_device_telemetry",
        lambda event, **fields: events.append(event),
    )
    monkeypatch.setattr(
        weight_only_looper_module,
        "move_module_to_device",
        lambda module, device, **kwargs: module,
    )

    looper = _bare_looper()
    named = NamedModule(
        torch.nn.Linear(2, 2, bias=False),
        name="proj",
        full_name="layers.0.proj",
        layer_index=0,
    )
    target = looper._assign_quant_device_for_module(named, CPU)
    looper._prepare_named_module_for_quantization(named, target, device_assigned=True)

    assert events == [
        "weight_only_quant_device_assign",
        "weight_only_quant_device_cache_hit",
        "weight_only_quant_prepare",
    ]
    assert named.state["quant_device"] == CPU


def test_move_to_cpu_reuses_known_device(monkeypatch):
    """Finalization already read the placement; the CPU move must not walk it again."""

    reads = []
    monkeypatch.setattr(
        weight_only_looper_module,
        "get_device",
        lambda module: reads.append(module) or CPU,
    )
    monkeypatch.setattr(
        weight_only_looper_module,
        "emit_device_telemetry",
        lambda *args, **kwargs: None,
    )

    looper = _bare_looper()
    named = NamedModule(
        torch.nn.Linear(2, 2, bias=False),
        name="proj",
        full_name="layers.0.proj",
        layer_index=0,
    )
    looper._move_named_module_to_cpu(named, previous_device=CPU)

    assert reads == []
    assert named.target_device == CPU
