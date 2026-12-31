# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.models._const import DEVICE
from gptqmodel.models.quantization_run_plan import (
    ProcessorStep,
    QuantizationRunPlan,
    processor_class,
)
from gptqmodel.nn_modules.qlinear._checkpoint_layout import owq_tensor_rules
from gptqmodel.nn_modules.qlinear.owq import OWQLinear
from gptqmodel.quantization.config import FORMAT, METHOD, OWQConfig, QuantizeConfig
from gptqmodel.quantization.owq import OWQ, fit_owq_row_grid
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear


def test_config_defaults_validation_and_dynamic():
    config = OWQConfig()
    assert config.method is METHOD.OWQ
    assert config.format is FORMAT.OWQ
    assert config.bits == 3
    assert config.group_size == -1
    assert config.desc_act is False
    assert config.sym is False
    assert config.weak_columns == 4
    assert config.target_bpw is None
    assert config.damp_percent == pytest.approx(0.01)
    assert config.damp_auto_increment == 0.0
    assert config.layout_version == "owq-v1"

    target = OWQConfig(bits=3, target_bpw=4.0)
    assert target.weak_columns is None and target.target_bpw == pytest.approx(4.0)
    assert QuantizeConfig.from_quant_config(target.to_dict()).to_dict() == target.to_dict()

    for bad in (1, 2, 5, True, "3"):
        with pytest.raises(ValueError):
            OWQConfig(bits=bad, weak_columns=2)
    for kwargs in (
        {"weak_columns": 2, "sym": True},
        {"weak_columns": 2, "desc_act": True},
        {"weak_columns": 2, "group_size": 128},
        {"weak_columns": -1},
        {"weak_columns": 2, "target_bpw": 4.0},
        {"target_bpw": 3.0},
        {"target_bpw": 16.5},
        {"weak_columns": 2, "selection_steps": 0},
        {"weak_columns": 2, "search_steps": 0},
        {"weak_columns": 2, "layout_version": "owq-v0"},
    ):
        with pytest.raises((ValueError, TypeError)):
            OWQConfig(**kwargs)

    dynamic = OWQConfig(
        weak_columns=2,
        dynamic={r"+:.*q_proj$": {"weak_columns": 1}, r"+:.*o_proj$": {"target_bpw": 4.0}},
    )
    assert dynamic.dynamic[r"+:.*q_proj$"]["weak_columns"] == 1
    assert dynamic.dynamic[r"+:.*o_proj$"]["target_bpw"] == pytest.approx(4.0)
    with pytest.raises(ValueError):
        OWQConfig(weak_columns=2, dynamic={r":.*": {"group_size": 64}})

    resolved = OWQConfig(
        weak_columns=2,
        dynamic={r"+:.*q_proj$": {"target_bpw": 4.0}},
    ).resolve_module_config("model.q_proj")
    assert resolved.get("weak_columns") is None
    assert resolved.get("target_bpw") == pytest.approx(4.0)


def test_kernel_processor_and_checkpoint_registration():
    kernel = select_quant_linear(
        bits=3,
        group_size=-1,
        desc_act=False,
        sym=False,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.OWQ,
        quant_method=METHOD.OWQ,
        pack=True,
    )
    assert kernel is OWQLinear
    assert OWQLinear.CONSTRAINTS.methods == (METHOD.OWQ,)
    assert OWQLinear.CONSTRAINTS.bits == (3, 4)
    assert OWQLinear.CONSTRAINTS.backends == (BACKEND.OWQ_TORCH,)
    assert processor_class(ProcessorStep.OWQ).__name__ == "OWQProcessor"
    plan = QuantizationRunPlan.build(
        OWQConfig(weak_columns=2),
        format_code=FORMAT.OWQ,
        pack_backend=BACKEND.OWQ_TORCH,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.OWQ
    assert plan.format is FORMAT.OWQ
    assert plan.processors == (ProcessorStep.OWQ,)
    assert plan.checkpoint_supported is True

    rules = owq_tensor_rules(
        {
            "in_features": 32,
            "out_features": 5,
            "bits": 3,
            "bias": True,
            "options": {"weak_columns": 2, "layout_version": "owq-v1"},
        }
    )
    assert rules["owq_qweight"].accepts((5, 3), torch.int32)
    assert rules["owq_scales"].accepts((5,), torch.bfloat16)
    assert rules["owq_weak_indices"].accepts((2,), torch.int32)
    assert not rules["owq_scales"].accepts((5,), torch.float64)


def test_grid_all_zero_row_is_canonical_and_scales_stored():
    weights = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [1000.0, -1000.0, 1.0, -2.0]],
        dtype=torch.float32,
    )
    scales, zeros, codes, decoded = fit_owq_row_grid(
        weights, 3, 6, torch.float16
    )
    assert scales.dtype == torch.float16
    assert scales[0].item() == 1.0
    assert zeros[0].item() == 0
    assert torch.equal(codes[0], torch.zeros(4, dtype=torch.uint8))
    assert torch.equal(decoded[0], torch.zeros(4, dtype=torch.float64))
    assert bool(torch.isfinite(scales).all())
    assert bool((scales > 0).all())
    assert torch.equal(decoded, (codes.double() - zeros.double().unsqueeze(1)) * scales.double().unsqueeze(1))


def test_solver_weak_selection_ties_edges_and_replay():
    torch.manual_seed(3)
    linear = torch.nn.Linear(32, 6, bias=True)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(6, 32))
        linear.bias.copy_(torch.randn(6))

    config = OWQConfig(weak_columns=2, bits=3, selection_steps=8, search_steps=12)
    task = OWQ(linear, config)
    x = torch.randn(8, 32)
    task.add_batch(x.reshape(2, 4, 32), None)
    task.add_batch(x.reshape(2, 4, 32), None)
    result, _, loss = task.quantize()
    assert result.weak_indices.dtype == torch.int32
    assert result.weak_indices.numel() == 2
    assert result.weak_indices.tolist() == sorted(result.weak_indices.tolist())
    assert result.scales.dtype == linear.weight.dtype
    assert result.weak_weight.dtype == linear.weight.dtype
    assert result.quantized_weight.shape == linear.weight.shape
    assert torch.isfinite(result.quantized_weight).all()
    assert loss >= 0
    for index in result.weak_indices.tolist():
        assert torch.equal(
            result.codes[:, index],
            result.zeros.to(torch.uint8),
        )

    # Tied selection scores resolve by original column index, on CPU and CUDA.
    tied = torch.nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        tied.weight.copy_(torch.tensor([[1.0, 1.0, 1.0, 1.0]]))
    tied_task = OWQ(tied, OWQConfig(weak_columns=2, bits=3, selection_steps=2, search_steps=2))
    tied_task.add_batch(torch.ones(2, 4), None)
    tied_result, _, _ = tied_task.quantize()
    assert tied_result.weak_indices.tolist() == [0, 1]

    # k=0 and k=in_features are defined boundary cases.
    zero_task = OWQ(tied, OWQConfig(weak_columns=0, bits=3, selection_steps=2, search_steps=2))
    zero_task.add_batch(torch.ones(2, 4), None)
    zero_result, _, _ = zero_task.quantize()
    assert zero_result.weak_indices.numel() == 0
    assert zero_result.weak_weight.shape == (1, 0)
    all_task = OWQ(tied, OWQConfig(weak_columns=4, bits=3, selection_steps=2, search_steps=2))
    all_task.add_batch(torch.ones(2, 4), None)
    all_result, _, _ = all_task.quantize()
    assert all_result.weak_indices.tolist() == [0, 1, 2, 3]
    assert torch.equal(all_result.quantized_weight, tied.weight.data)

    # A zero-sample module falls back to RTN while retaining the requested
    # high-precision columns via a deterministic weight-energy proxy.
    fallback = torch.nn.Linear(8, 3, bias=False)
    fallback_task = OWQ(fallback, OWQConfig(weak_columns=2, bits=3, selection_steps=2, search_steps=2))
    fb_result, _, _ = fallback_task.quantize()
    assert fb_result.weak_columns == 2
    assert fb_result.weak_indices.tolist() == sorted(fb_result.weak_indices.tolist())
    assert fb_result.weak_weight.shape == (3, 2)
    assert fb_result.scales.dtype == fallback.weight.dtype
    for index in fb_result.weak_indices.tolist():
        assert torch.equal(
            fb_result.quantized_weight[:, index],
            fallback.weight.data[:, index],
        )


def test_target_bpw_rounds_to_a_weak_column_budget():
    linear = torch.nn.Linear(64, 2, bias=False)
    task = OWQ(linear, OWQConfig(target_bpw=4.0, bits=3, selection_steps=2, search_steps=2))
    # storage=float32 -> 32 bits; k = round((4 - 3) * 64 / 29) = 2.
    task.add_batch(torch.randn(2, 64), None)
    result, _, _ = task.quantize()
    assert result.weak_columns == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
@pytest.mark.parametrize("bits", [3, 4])
def test_solver_and_weak_selection_on_accelerator(bits):
    torch.manual_seed(17)
    linear = torch.nn.Linear(64, 5, bias=True).to("cuda")
    config = OWQConfig(
        bits=bits,
        weak_columns=2,
        selection_steps=4,
        search_steps=6,
    )
    task = OWQ(linear, config)
    x = torch.randn(6, 64, device="cuda")
    task.add_batch(x.reshape(2, 3, 64), None)
    result, _, loss = task.quantize()
    assert result.codes.device.type == "cuda"
    assert result.scales.dtype == linear.weight.dtype
    assert result.weak_indices.tolist() == sorted(result.weak_indices.tolist())
    assert bool(torch.isfinite(result.quantized_weight).all())
    assert loss >= 0

    tied = torch.nn.Linear(4, 1, bias=False).to("cuda")
    with torch.no_grad():
        tied.weight.fill_(1.0)
    tied_task = OWQ(
        tied,
        OWQConfig(
            bits=bits,
            weak_columns=2,
            selection_steps=2,
            search_steps=2,
        ),
    )
    tied_task.add_batch(torch.ones(2, 4, device="cuda"), None)
    tied_result, _, _ = tied_task.quantize()
    assert tied_result.weak_indices.tolist() == [0, 1]


def test_feedback_compensates_weak_tail_with_correct_sign_and_magnitude():
    linear = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[0.11, 0.73]], dtype=torch.float32))
    calibration = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float32)

    config = OWQConfig(
        weak_columns=1,
        bits=3,
        selection_steps=4,
        search_steps=6,
    )
    task = OWQ(linear, config)
    task.add_batch(calibration.reshape(2, 1, 2), None)
    hessian = task.finalize_hessian().clone()

    result, _, _ = task.quantize()
    weak = int(result.weak_indices[0])
    ordinary = 1 - weak
    permutation = torch.tensor([ordinary, weak], dtype=torch.int64)
    permuted_hessian = hessian.index_select(0, permutation).index_select(1, permutation)
    inverse, _ = task.hessian_inverse(permuted_hessian.clone())
    inverse = inverse.to(torch.float64)

    decoded_ordinary = (
        result.codes[0, ordinary].to(torch.float64) - result.zeros[0].to(torch.float64)
    ) * result.scales[0].to(torch.float64)
    error = (
        linear.weight[0, ordinary].to(torch.float64) - decoded_ordinary
    ) / inverse[0, 0]
    expected_weak = (
        linear.weight[0, weak].to(torch.float64) - error * inverse[0, 1]
    )
    torch.testing.assert_close(
        result.weak_weight[0, 0].to(torch.float64),
        expected_weak,
        rtol=0,
        atol=1e-7,
    )
    assert result.codes[0, weak].item() == result.zeros[0].item()
    assert torch.equal(
        result.quantized_weight[0, weak], result.weak_weight[0, 0]
    )
    assert torch.isclose(
        result.quantized_weight[0, ordinary],
        decoded_ordinary.to(linear.weight.dtype),
        rtol=0,
        atol=0,
    )


def test_feedback_actually_updates_weak_columns_with_multiple_ordinary_columns():
    torch.manual_seed(0)
    linear = torch.nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(1, 3))
    calibration = torch.randn(8, 3)

    task = OWQ(
        linear,
        OWQConfig(
            weak_columns=1,
            bits=3,
            selection_steps=2,
            search_steps=2,
        ),
    )
    task.add_batch(calibration.reshape(2, 4, 3), None)
    result, _, _ = task.quantize()
    weak = int(result.weak_indices[0])
    original_weak = linear.weight[0, weak].to(torch.float64)
    compensated_weak = result.weak_weight[0, 0].to(torch.float64)
    # A zeroed feedback loop would leave the weak column untouched.  With two
    # ordinary columns whose row grid cannot represent both exactly, the
    # compensated weak tail must differ from the source value.
    assert abs(compensated_weak.item() - original_weak.item()) > 1e-6
    assert torch.equal(
        result.quantized_weight[0, weak], result.weak_weight[0, 0]
    )
    assert result.codes[0, weak].item() == result.zeros[0].item()


def test_dead_calibration_column_is_neutralized_before_grid_fit():
    linear = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[8.0, 0.4]], dtype=torch.float32))
    config = OWQConfig(
        weak_columns=1,
        bits=3,
        selection_steps=4,
        search_steps=6,
    )
    task = OWQ(linear, config)
    # Column 0 has zero Hessian energy, so it stays ordinary and is neutralized.
    task.add_batch(torch.tensor([[[0.0, 1.0]], [[0.0, -2.0]]]), None)
    result, _, _ = task.quantize()
    assert result.weak_indices.tolist() == [1]
    assert result.quantized_weight[0, 0].item() == 0.0
    assert result.codes[0, 0].item() == result.zeros[0].item()


@pytest.mark.parametrize("samples", ["none", "ordinary", "zero", "factor_failure"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="accelerator unavailable",
))])
def test_solver_preserves_finite_replay_and_falls_back_when_hessian_is_unusable(samples, device, monkeypatch):
    linear = torch.nn.Linear(2, 1, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[65504.0, 32752.0]], dtype=torch.float16))
    task = OWQ(
        linear,
        OWQConfig(weak_columns=0, search_steps=1, damp_percent=1e-20, offload=OffloadConfig(enabled=False)),
    )
    if samples != "none":
        inputs = {
            "ordinary": torch.eye(2),
            "zero": torch.zeros(2, 2),
            "factor_failure": torch.eye(2),
        }[samples]
        task.add_batch(inputs.to(device), None)
    if samples == "factor_failure":
        monkeypatch.setattr(task, "hessian_inverse", lambda hessian: (None, 1.0))

    result, _, loss = task.quantize()

    assert result.stats["fallback"] is (samples != "ordinary")
    assert result.quantized_weight.isfinite().all()
    assert result.quantized_weight[0, 0] > 60000
    assert result.quantized_weight[0, 1] > 25000
    assert loss < 2e7
    module = OWQLinear(bits=3, in_features=2, out_features=1, dtype=torch.float16)
    module.pack(linear, owq_result=result)
    torch.testing.assert_close(
        module.to(device)(torch.eye(2, dtype=torch.float16, device=device)).flatten(),
        result.quantized_weight.flatten(),
        rtol=0,
        atol=0,
    )


def test_dynamic_bits_validate_inherited_owq_target():
    with pytest.raises(ValueError, match="target_bpw"):
        OWQConfig(
            bits=3,
            target_bpw=3.5,
            dynamic={r"+:.*q$": {"bits": 4}},
            offload=OffloadConfig(enabled=False),
        )
    config = OWQConfig(
        bits=3,
        target_bpw=3.5,
        dynamic={r"+:.*q$": {"bits": 4, "weak_columns": 1}},
        offload=OffloadConfig(enabled=False),
    )
    assert config.resolve_module_config("layer.q").get("weak_columns") == 1


@pytest.mark.parametrize("magnitude", [1e-28, 1e20])
def test_rtn_weak_selection_keeps_energy_order_at_fp32_extremes(magnitude):
    linear = torch.nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[magnitude, 3 * magnitude, 2 * magnitude]]))
    task = OWQ(
        linear,
        OWQConfig(weak_columns=1, search_steps=2, offload=OffloadConfig(enabled=False)),
    )

    result, _, _ = task.quantize()

    assert result.stats["fallback"]
    assert result.weak_indices.tolist() == [1]
    assert torch.equal(result.weak_weight[:, 0], linear.weight[:, 1])


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_rtn_weak_selection_preserves_mixed_energy_and_exact_ties(device):
    linear = torch.nn.Linear(4, 1, bias=False, device=device)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1.0, 1e25, 2.0, 2.0]], device=device))
    task = OWQ(linear, OWQConfig(weak_columns=2, search_steps=2, offload=OffloadConfig(enabled=False)))

    result, _, _ = task.quantize()

    assert result.weak_indices.tolist() == [1, 2]


def test_dead_outlier_does_not_set_live_column_grid():
    linear = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1000.0, 1.0]]))
    task = OWQ(linear, OWQConfig(weak_columns=0, offload=OffloadConfig(enabled=False)))
    task.add_batch(torch.tensor([[0.0, 1.0], [0.0, -2.0]]), None)

    result, _, _ = task.quantize()

    torch.testing.assert_close(result.quantized_weight, torch.tensor([[0.0, 1.0]]))
