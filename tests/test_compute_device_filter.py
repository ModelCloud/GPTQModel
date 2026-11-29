# GPU=-1
import types
from types import SimpleNamespace

import torch

from gptqmodel.looper.forward_executor import ForwardExecutor
from gptqmodel.looper.module_looper import ModuleLooper


class _DummyModel:
    def __init__(self, compute_device_filter, *, write_shared_kv_cache=False):
        self.support_batch_quantize = False
        self.write_shared_kv_cache = write_shared_kv_cache
        self.quantize_config = types.SimpleNamespace(
            device=torch.device("cpu"),
            dense_vram_strategy="exclusive",
            dense_vram_strategy_devices=None,
            moe_vram_strategy="exclusive",
            moe_vram_strategy_devices=None,
            compute_device_filter=compute_device_filter,
            calibration_data_device="balanced",
            auto_forward_data_parallel=True,
            moe_routing_bypass=lambda: False,
        )
        self.layer_callback = None


def test_compute_device_filter_applies_to_quant_devices(monkeypatch):
    devices = [torch.device("cpu"), torch.device("meta")]
    captured = {}

    def fake_select_forward_devices(_base_device):
        return devices

    def compute_device_filter(candidates):
        captured["candidates"] = list(candidates)
        return [candidates[0]]

    monkeypatch.setattr(
        "gptqmodel.looper.module_looper.select_forward_devices",
        fake_select_forward_devices,
    )

    looper = ModuleLooper(model=_DummyModel(compute_device_filter), processors=[])

    assert captured["candidates"] == devices
    assert looper._quant_devices == [devices[0]]


def test_compute_device_filter_applies_to_forward_devices(monkeypatch):
    devices = [torch.device("cpu"), torch.device("meta")]

    def compute_device_filter(candidates):
        return [candidates[0]]

    looper = ModuleLooper(model=_DummyModel(compute_device_filter), processors=[])

    class DummyProcessor:
        num_batches = 2

        def _set_current_batch_index(self, _index):
            return None

    def fake_clone_module_for_devices(
        _module, target_devices, progress_callback=None, root_module=None
    ):
        # ``release_module_replicas`` walks ``replica.modules()``, so a replica
        # must be a real module even when the forward itself is stubbed.
        return {device: torch.nn.Module() for device in target_devices}

    def fake_forward_batch_worker(*args, **kwargs):
        batch_idx = args[2]
        return batch_idx, None, None

    called_devices = []

    class DummyFuture:
        def __init__(self, result):
            self._result = result

        def result(self):
            return self._result

    def fake_submit(device, fn, *args, **kwargs):
        called_devices.append(device)
        return DummyFuture(fn(*args, **kwargs))

    monkeypatch.setattr(
        "gptqmodel.looper.module_looper.clone_module_for_devices",
        fake_clone_module_for_devices,
    )
    monkeypatch.setattr(
        "gptqmodel.looper.module_looper.forward_batch_worker",
        fake_forward_batch_worker,
    )
    monkeypatch.setattr(
        "gptqmodel.looper.module_looper.DEVICE_THREAD_POOL.submit",
        fake_submit,
    )
    monkeypatch.setattr(
        "gptqmodel.looper.module_looper.DEVICE_THREAD_POOL.submit_serial",
        fake_submit,
    )

    module = torch.nn.Linear(1, 1)
    processor = DummyProcessor()

    outputs = looper._run_forward_batches_parallel(
        module=module,
        processor=processor,
        layer_inputs=[[torch.zeros(1, 1)], [torch.zeros(1, 1)]],
        layer_input_kwargs=[{}, {}],
        position_ids=[],
        attention_masks=[torch.zeros(1, 1), torch.zeros(1, 1)],
        cur_layer_device=torch.device("cpu"),
        is_lm_head_module=False,
        shared_kv_cache_dict={},
        layer_index=0,
        need_outputs=False,
        reuse_kv=False,
        devices=devices,
    )

    assert outputs == []
    assert called_devices
    assert torch.device("meta") not in called_devices


class _ForwardStubLooper:
    def __init__(self, compute_device_filter):
        self.gptq_model = SimpleNamespace(
            quantize_config=SimpleNamespace(
                compute_device_filter=compute_device_filter,
                auto_forward_data_parallel=True,
                calibration_data_device=None,
            ),
            write_shared_kv_cache=False,
        )
        self.moe_routing_override = None
        self.moe_routing_bypass = False
        self.support_batch_quantize = False


def test_serial_fallback_stages_on_sole_surviving_filtered_device():
    base_device = torch.device("cuda:0")
    surviving_device = torch.device("cuda:1")
    candidates = [base_device, surviving_device]

    def compute_device_filter(devices):
        return [device for device in devices if device.index == 1]

    executor = ForwardExecutor(_ForwardStubLooper(compute_device_filter))
    captured = {}

    def fake_run_single(**kwargs):
        captured.update(kwargs)
        return []

    executor.run_single = fake_run_single

    executor.run(
        module=torch.nn.Linear(1, 1),
        processor=SimpleNamespace(num_batches=1),
        layer_inputs=[[torch.zeros(1, 1)]],
        layer_input_kwargs=[{}],
        position_ids=[],
        attention_masks=[None],
        cur_layer_device=base_device,
        is_lm_head_module=False,
        shared_kv_cache_dict={},
        layer_index=0,
        need_outputs=False,
        reuse_kv=False,
        select_forward_devices_fn=lambda _base: list(candidates),
    )

    assert captured["cur_layer_device"] == surviving_device


def test_parallel_forward_writes_shared_kv_cache_when_model_requests_it(monkeypatch):
    devices = [torch.device("cpu"), torch.device("meta")]
    looper = ModuleLooper(
        model=_DummyModel(lambda candidates: [candidates[0]], write_shared_kv_cache=True),
        processors=[],
    )

    class DummyProcessor:
        num_batches = 1

        def _set_current_batch_index(self, _index):
            return None

    def fake_clone_module_for_devices(
        _module, target_devices, progress_callback=None, root_module=None
    ):
        return {device: torch.nn.Module() for device in target_devices}

    kv_payload = ("kv",)

    def fake_forward_batch_worker(*args, **kwargs):
        del args
        assert kwargs["reuse_kv"] is False
        assert kwargs["write_shared_kv_cache"] is True
        return 0, None, kv_payload

    class DummyFuture:
        def __init__(self, result):
            self._result = result

        def result(self):
            return self._result

    def fake_submit(device, fn, *args, **kwargs):
        return DummyFuture(fn(*args, **kwargs))

    monkeypatch.setattr(
        "gptqmodel.looper.module_looper.clone_module_for_devices",
        fake_clone_module_for_devices,
    )
    monkeypatch.setattr(
        "gptqmodel.looper.module_looper.forward_batch_worker",
        fake_forward_batch_worker,
    )
    monkeypatch.setattr(
        "gptqmodel.looper.module_looper.DEVICE_THREAD_POOL.submit",
        fake_submit,
    )
    monkeypatch.setattr(
        "gptqmodel.looper.module_looper.DEVICE_THREAD_POOL.submit_serial",
        fake_submit,
    )

    shared_kv_cache_dict = {}
    outputs = looper._run_forward_batches_parallel(
        module=torch.nn.Linear(1, 1),
        processor=DummyProcessor(),
        layer_inputs=[[torch.zeros(1, 1)]],
        layer_input_kwargs=[{}],
        position_ids=[],
        attention_masks=[torch.zeros(1, 1)],
        cur_layer_device=torch.device("cpu"),
        is_lm_head_module=False,
        shared_kv_cache_dict=shared_kv_cache_dict,
        layer_index=0,
        need_outputs=False,
        reuse_kv=False,
        devices=devices,
    )

    assert outputs == []
    assert shared_kv_cache_dict[(0, 0)] == kv_payload
