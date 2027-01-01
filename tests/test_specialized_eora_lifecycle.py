# SPDX-License-Identifier: Apache-2.0
import threading
import weakref
from types import MethodType, SimpleNamespace

import pytest
import torch

from gptqmodel.adapter.adapter import Lora
from gptqmodel.looper.eora_processor import EoraProcessor
from gptqmodel.looper.macaq_processor import MacaqProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.paro_processor import ParoProcessor
from gptqmodel.looper.qqq_processor import QQQProcessor
from gptqmodel.nn_modules.hooked_linear import HookedLinear, StopForward
from gptqmodel.quantization.config import CalibrationConfig, MacaqConfig


def test_macaq_packed_replay_collects_eora_statistics(tmp_path):
    """MACaQ's replay replacement must still run the looper's inline hook.

    ``HookedLinear.forward`` is the only caller of the inline ``forward_hook``
    that EoRA registers. MACaQ swaps that forward for its packed replay, so a
    replay that skips the hook leaves the EoRA stage after it with no
    statistics and ``quantize()`` dies after layer 0 (#6176).
    """

    dense = torch.nn.Linear(8, 8, bias=False)
    linear = HookedLinear.from_linear(dense)
    replay = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        replay.weight.copy_(torch.eye(8))
    linear._macaq_replay = replay
    linear.forward = MethodType(MacaqProcessor._packed_replay_forward, linear)

    qcfg = MacaqConfig(adapter=Lora(rank=2, path=str(tmp_path / "eora")))
    processor = EoraProcessor(
        tokenizer=None, qcfg=qcfg, calibration=CalibrationConfig()
    )
    processor.num_batches = 1
    module = NamedModule(
        linear, name="q_proj", full_name="layer.0.self_attn.q_proj", layer_index=0
    )
    processor.preprocess(module)
    linear.forward_hook = processor.pre_process_fwd_hook("q_proj")

    x = torch.randn(2, 8)
    out = linear(x)

    assert out.shape == (2, 8)
    stats = processor._finalize_eigen_scaling_matrix("q_proj")
    assert stats.shape == (8, 8)
    assert torch.isfinite(stats).all()

    # The replay must preserve the early-stop handshake too.
    linear.forward_hook_last = True
    with pytest.raises(StopForward):
        linear(x)


@pytest.mark.parametrize("method", ["qqq", "paro"])
def test_eora_handoff_preserves_independent_reconstruction(method):
    cls = QQQProcessor if method == "qqq" else ParoProcessor
    processor = object.__new__(cls)
    processor.lock = threading.Lock()
    processor.calculate_w_wq_diff = True
    module = SimpleNamespace(
        weight=torch.nn.Parameter(torch.ones(4, 4)),
        name="proj",
        layer_index=0,
        state={},
    )
    reconstructed = torch.full((4, 4), 0.75)
    if method == "qqq":
        processor.tasks = {
            "proj": SimpleNamespace(
                quantize=lambda: (
                    reconstructed,
                    torch.ones(4),
                    torch.zeros(4),
                    torch.arange(4),
                    0.0,
                    0.0,
                    0.0,
                    torch.ones(4),
                    1,
                ),
                free=lambda: None,
            )
        }
        processor.qcfg = SimpleNamespace(dynamic=None)
        (
            processor.durations,
            processor.avg_losses,
            processor.module_names,
            processor.log,
        ) = [], [], [], []
        for name in (
            "draw_progress",
            "module_feature_summary",
            "module_dtype_size_summary",
            "log_new_row",
        ):
            setattr(processor, name, lambda *args: None)
        processor.formatted_fwd_time = lambda: "0"
        processor.process(module)
    else:
        result = SimpleNamespace(
            pseudo_weight=reconstructed,
            pack_weight=reconstructed,
            q_scales=torch.ones(4),
            q_zeros=torch.zeros(4),
            pairs=torch.zeros(4, dtype=torch.int16),
            theta=torch.zeros(4),
            channel_scales=torch.ones(4),
        )
        processor._apply_optimization_result(
            module, result, module.weight.detach().clone()
        )
    assert torch.equal(module.state["w_wq_diff"], torch.full((4, 4), 0.25))
    module.weight.data.fill_(9)
    assert torch.equal(module.state["wq"], torch.full((4, 4), 0.75))
    assert module.state["wq"].device.type == "cpu"


def test_qqq_packs_uncorrected_weight_after_eora():
    processor = object.__new__(QQQProcessor)
    processor.lock = threading.Lock()
    processor.calculate_w_wq_diff = True
    base = torch.full((4, 4), 0.75)
    module = SimpleNamespace(
        weight=torch.nn.Parameter(torch.ones(4, 4)),
        name="proj",
        full_name="proj",
        state={
            "wq": base,
            "q_zeros": None,
            "q_scales": None,
            "q_g_idx": None,
            "q_scales_extra": None,
        },
    )
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(4, 4, bias=False)

    def stop_before_packing(*_args, **_kwargs):
        raise RuntimeError("packing boundary")

    processor._quant_linear_kernel = stop_before_packing
    with pytest.raises(RuntimeError, match="packing boundary"):
        processor.submodule_finalize(module, SimpleNamespace(model=model))
    assert torch.equal(module.weight, base)
    assert "wq" not in module.state



MIB = 1024 * 1024


class _QQQProcessorProbe:
    """Track fresh storage bytes created by the QQQ processor call."""

    def __init__(self, ignore=()):
        self._refs = {}
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }
        self.peak = 0

    def __enter__(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        outer = self

        class _Mode(TorchDispatchMode):
            def _clean(self):
                for ptr in [
                    ptr for ptr, (ref, _) in outer._refs.items() if ref() is None
                ]:
                    del outer._refs[ptr]

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                if isinstance(result, torch.Tensor):
                    items = [result]
                elif isinstance(result, (tuple, list)):
                    items = [item for item in result if isinstance(item, torch.Tensor)]
                else:
                    items = []
                self._clean()
                for tensor in items:
                    if tensor.numel() == 0:
                        continue
                    storage = tensor.untyped_storage()
                    ptr = storage.data_ptr()
                    if ptr in outer._refs or ptr in outer._ignore:
                        continue
                    outer._refs[ptr] = (weakref.ref(storage), storage.nbytes())
                outer.peak = max(
                    outer.peak, sum(size for _, size in outer._refs.values())
                )
                return result

        self._mode = _Mode()
        self._mode.__enter__()
        return self

    def __exit__(self, *exc):
        self._mode.__exit__(*exc)


def _qqq_processor_fixture(device, dtype, rows=2048, cols=2048):
    torch.manual_seed(23)
    linear = torch.nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
    weight = torch.randn(rows, cols, dtype=dtype, device=device) * 0.5
    linear.weight.data.copy_(weight)
    wq = torch.randn(rows, cols, dtype=dtype, device=device) * 0.5
    named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
    result = (
        wq,
        torch.ones((rows,), dtype=torch.float32, device=device),
        torch.zeros((rows,), dtype=torch.int32, device=device),
        torch.arange(cols, dtype=torch.int32, device=device),
        0.0,
        0.0,
        0.0,
        torch.ones((rows,), dtype=torch.float32, device=device),
        1,
    )

    class _Task:
        def quantize(self):
            return result

        def free(self):
            pass

    processor = object.__new__(QQQProcessor)
    processor.calculate_w_wq_diff = True
    processor.tasks = {"proj": _Task()}
    processor.lock = threading.RLock()
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    return processor, named, weight, wq


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_qqq_processor_diff_matches_reference(device, dtype):
    processor, named, weight, wq = _qqq_processor_fixture(
        device, dtype, rows=37, cols=29
    )
    expected_replay = wq.clone()
    QQQProcessor.process(processor, named)
    if dtype == torch.float16:
        expected = weight - wq
    else:
        expected = weight.to(dtype=torch.float32) - wq.to(dtype=torch.float32)
    assert torch.equal(named.state["w_wq_diff"], expected)
    assert torch.equal(named.weight.data, expected_replay)
    assert named.state["wq"].device.type == "cpu"
    assert torch.equal(named.state["wq"], expected_replay.cpu())
    named.weight.data.fill_(0)
    assert torch.equal(named.state["wq"], expected_replay.cpu())


@pytest.mark.parametrize("rows,cols", [(0, 7), (1, 1), (3, 5), (17, 129)])
def test_qqq_processor_diff_boundary_shapes(rows, cols):
    processor, named, weight, wq = _qqq_processor_fixture(
        "cpu", torch.bfloat16, rows=rows, cols=cols
    )
    QQQProcessor.process(processor, named)
    expected = weight.to(dtype=torch.float32) - wq.to(dtype=torch.float32)
    assert torch.equal(named.state["w_wq_diff"], expected)


def test_qqq_processor_fp16_diff_stays_fp16():
    processor, named, weight, wq = _qqq_processor_fixture(
        "cpu", torch.float16, rows=7, cols=11
    )
    QQQProcessor.process(processor, named)
    assert named.state["w_wq_diff"].dtype == torch.float16
    assert torch.equal(named.state["w_wq_diff"], weight - wq)


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_qqq_processor_diff_stays_bounded(device):
    processor, named, _, wq = _qqq_processor_fixture(
        device, torch.bfloat16, rows=2048, cols=2048
    )
    probe = _QQQProcessorProbe([named.weight.data, wq])
    with probe:
        QQQProcessor.process(processor, named)
    # Base: two full FP32 casts beside the FP32 result (48 MiB).  The bounded
    # path holds only the result plane and one small chunk.
    assert probe.peak <= 32 * MIB, (
        f"QQQ processor held {probe.peak / MIB:.1f} MiB; expected bounded diff"
    )
