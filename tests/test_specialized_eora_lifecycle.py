# SPDX-License-Identifier: Apache-2.0
import threading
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
