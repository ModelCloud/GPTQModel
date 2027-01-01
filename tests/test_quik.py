# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.models._const import DEVICE
from gptqmodel.models.quantization_run_plan import (
    ProcessorStep,
    QuantizationRunPlan,
    processor_class,
)
from gptqmodel.nn_modules.qlinear._checkpoint_layout import quik_tensor_rules
from gptqmodel.nn_modules.qlinear.quik import QUIKLinear
from gptqmodel.quantization.config import FORMAT, METHOD, QuantizeConfig, QuikConfig
from gptqmodel.quantization.quik import (
    QUIK,
    quik_compensate_column,
    quik_permutation,
    resolve_kept_columns,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear


def test_config_defaults_validation_and_dynamic():
    config = QuikConfig()
    assert config.method is METHOD.QUIK
    assert config.format is FORMAT.QUIK
    assert config.bits == 4
    assert config.activation_bits == 16
    assert config.group_size == -1
    assert config.desc_act is False
    assert config.sym is False
    assert config.kept_columns is None
    assert config.keep_ratio == pytest.approx(0.0625)
    assert config.damp_percent == pytest.approx(0.01)
    assert config.damp_auto_increment == 0.0
    assert config.layout_version == "quik-v1"

    explicit = QuikConfig(bits=8, activation_bits=4, kept_columns=16)
    assert explicit.bits == 8
    assert explicit.activation_bits == 4
    assert explicit.kept_columns == 16
    assert QuantizeConfig.from_quant_config(explicit.to_dict()).to_dict() == explicit.to_dict()

    for bad in (2, 3, 5, True, "4"):
        with pytest.raises(ValueError):
            QuikConfig(bits=bad)
    for kwargs in (
        {"activation_bits": 8},
        {"sym": True},
        {"desc_act": True},
        {"group_size": 128},
        {"kept_columns": -1},
        {"kept_columns": True},
        {"keep_ratio": -0.1},
        {"keep_ratio": 1.1},
        {"layout_version": "quik-v0"},
        {"activation": {"mode": "w4a16"}},
    ):
        with pytest.raises((ValueError, TypeError)):
            QuikConfig(**kwargs)

    dynamic = QuikConfig(
        bits=4,
        kept_columns=2,
        dynamic={
            r"+:.*q_proj$": {"bits": 8, "kept_columns": 4},
            r"+:.*down_proj$": {"keep_ratio": 0.0},
        },
    )
    assert dynamic.dynamic[r"+:.*q_proj$"]["bits"] == 8
    with pytest.raises(ValueError):
        QuikConfig(dynamic={r"+:.*q_proj$": {"bits": 3}})

    resolved = QuikConfig(
        bits=4,
        kept_columns=2,
        dynamic={r"+:.*q_proj$": {"bits": 8, "kept_columns": 4}},
    ).resolve_module_config("model.layers.0.self_attn.q_proj")
    assert resolved.get("bits") == 8
    assert resolved.get("kept_columns") == 4


def test_kernel_processor_and_checkpoint_registration():
    kernel = select_quant_linear(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=False,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.QUIK,
        quant_method=METHOD.QUIK,
        pack=True,
    )
    assert kernel is QUIKLinear
    assert QUIKLinear.CONSTRAINTS.methods == (METHOD.QUIK,)
    assert QUIKLinear.CONSTRAINTS.bits == (4, 8)
    assert QUIKLinear.CONSTRAINTS.backends == (BACKEND.QUIK_TORCH,)
    assert processor_class(ProcessorStep.QUIK).__name__ == "QuikProcessor"
    plan = QuantizationRunPlan.build(
        QuikConfig(kept_columns=2),
        format_code=FORMAT.QUIK,
        pack_backend=BACKEND.QUIK_TORCH,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.QUIK
    assert plan.format is FORMAT.QUIK
    assert plan.processors == (ProcessorStep.QUIK,)
    assert plan.checkpoint_supported is True

    rules = quik_tensor_rules(
        {
            "in_features": 32,
            "out_features": 5,
            "bits": 4,
            "bias": True,
            "options": {"kept_columns": 2, "activation_bits": 16},
        }
    )
    assert rules["quik_qweight"].accepts((5, 4), torch.int32)
    assert rules["quik_scales"].accepts((5,), torch.bfloat16)
    assert rules["quik_kept_weight"].accepts((5, 2), torch.bfloat16)
    assert not rules["quik_kept_weight"].accepts((5, 1), torch.bfloat16)
    assert not rules["quik_qweight"].accepts((5, 3), torch.int32)
    assert rules["quik_rows_sum"].accepts((5,), torch.float16)
    assert rules["quik_perm"].accepts((32,), torch.int32)
    assert rules["quik_inv_perm"].accepts((32,), torch.int32)
    assert not rules["quik_scales"].accepts((5,), torch.float64)


def test_permutation_stable_ascending_and_ties():
    # Stable ascending order; the largest F entries (including ties) go to P.
    act = torch.tensor([5.0, 1.0, 5.0, 3.0, 5.0, 2.0], dtype=torch.float32)
    perm = quik_permutation(act, kept_columns=2)
    # ascending: 1 (1), 5 (2), 3 (3), 0 (5), 2 (5), 4 (5)
    assert perm.tolist() == [1, 5, 3, 0, 2, 4]
    assert perm[:4].tolist() == [1, 5, 3, 0]
    assert perm[4:].tolist() == [2, 4]
    assert quik_permutation(act, kept_columns=0).tolist() == [0, 1, 2, 3, 4, 5]
    assert quik_permutation(act, kept_columns=6).tolist() == [0, 1, 2, 3, 4, 5]

    ties = torch.ones(6, dtype=torch.float32)
    perm_ties = quik_permutation(ties, kept_columns=2)
    assert perm_ties.tolist() == [0, 1, 2, 3, 4, 5]
    assert perm_ties[4:].tolist() == [4, 5]


def test_resolve_kept_columns_and_ratio():
    assert resolve_kept_columns(QuikConfig(kept_columns=3), 16) == 3
    assert resolve_kept_columns(QuikConfig(keep_ratio=0.0625), 4096) == 256
    assert resolve_kept_columns(QuikConfig(keep_ratio=0.0), 128) == 0
    assert resolve_kept_columns(QuikConfig(keep_ratio=1.0), 7) == 7
    with pytest.raises(ValueError):
        resolve_kept_columns(QuikConfig(kept_columns=17), 16)


def test_compensation_matches_direct_continuous_solution():
    # H = G = X^T X for X = [[1, 2], [1, 3]]; lambda = 0.075 at damp 1%.
    x = torch.tensor([[1.0, 2.0], [1.0, 3.0]], dtype=torch.float64)
    h = x.t() @ x
    assert torch.equal(h, torch.tensor([[2.0, 5.0], [5.0, 13.0]], dtype=torch.float64))
    lam = 0.075
    factor = torch.linalg.cholesky(torch.linalg.inv(h + lam * torch.eye(2, dtype=torch.float64)), upper=True)
    working = torch.tensor([[1.0, 7.0]], dtype=torch.float64)
    original = working.clone()
    quik_compensate_column(working, factor, column=0, decoded=torch.tensor([1.25], dtype=torch.float64))
    expected_error = -1.25 / 13.075
    assert abs(working[0, 0].item() - 1.25) < 1e-12
    assert abs((working[0, 1] - original[0, 1]).item() - expected_error) < 1e-12
    # Compare with the continuous P solve E_P = -E_I H_IP (H_PP + lambda)^-1.
    e_i = torch.tensor([0.25], dtype=torch.float64)
    continuous = -(e_i @ h[:1, 1:]) / (h[1:, 1:] + lam)
    assert abs(working[0, 1].item() - (original[0, 1] + continuous).item()) < 1e-12


def _independent_solver(weight, hessian, perm, kept, bits, storage_dtype, damp_percent=0.01):
    rows, cols = weight.shape
    h = 1 << (bits - 1)
    perm_long = perm.to(torch.long)
    w = weight.to(torch.float64)[:, perm_long]
    hp = hessian.to(torch.float64)[perm_long][:, perm_long]
    low = cols - kept
    diag = torch.diagonal(hp)
    dead = diag == 0
    hp = hp.clone()
    w = w.clone()
    if dead.any():
        hp[dead, dead] = 1.0
        w[:, dead] = 0.0
    lam = damp_percent * hp.diagonal().mean()
    inv = torch.linalg.inv(hp + lam * torch.eye(cols, dtype=torch.float64))
    factor = torch.linalg.cholesky(inv, upper=True)

    low_weight = w[:, :low]
    max_abs = low_weight.abs().amax(dim=1) if low > 0 else torch.zeros(rows, dtype=torch.float64)
    scales = max_abs / (h - 1)
    scales = torch.where(max_abs == 0, torch.full_like(scales, 1.0 / (h - 1)), scales)
    stored_scales = scales.to(storage_dtype)
    working = w.clone()
    codes = torch.empty((rows, low), dtype=torch.int8)
    for column in range(low):
        values = working[:, column]
        code = torch.clamp(
            torch.round(values / stored_scales.to(torch.float64)), -h, h - 1
        ).to(torch.int8)
        decoded = code.to(torch.float64) * stored_scales.to(torch.float64)
        codes[:, column] = code
        if column + 1 < cols:
            error = (values - decoded) / factor[column, column]
            working[:, column + 1 :] -= error.unsqueeze(1) * factor[
                column, column + 1 :
            ].unsqueeze(0)
        working[:, column] = decoded
    kept_weight = working[:, low:].to(storage_dtype)
    rows_sum = (
        (codes.to(torch.float32) * stored_scales.to(torch.float32).unsqueeze(1))
        .sum(dim=1)
        .to(storage_dtype)
    )
    quantized = torch.empty((rows, cols), dtype=torch.float64)
    quantized[:, perm_long] = working
    return codes, stored_scales, kept_weight, rows_sum, quantized


def test_solver_matches_independent_oracle_with_dead_column():
    torch.manual_seed(7)
    linear = torch.nn.Linear(8, 4, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(4, 8, dtype=torch.float32))
    config = QuikConfig(bits=4, kept_columns=2, damp_percent=0.01)
    task = QUIK(linear, config)
    x = torch.randn(16, 8, dtype=torch.float32)
    # Make column 2 dead so the dead-column branch is exercised.
    x[:, 2] = 0
    task.add_batch(x, None)
    result, _, _ = task.quantize()

    # H was released by quantize; rebuild the expected Hessian directly.
    hessian = (2.0 / x.shape[0]) * (x.double().t() @ x.double())
    perm = result.perm
    oracle_codes, oracle_scales, oracle_kept, oracle_sum, oracle_weight = _independent_solver(
        linear.weight.detach(),
        hessian,
        perm,
        2,
        4,
        torch.float32,
        damp_percent=0.01,
    )
    assert torch.equal(result.codes, oracle_codes)
    torch.testing.assert_close(result.scales, oracle_scales, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(result.kept_weight, oracle_kept, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(result.rows_sum, oracle_sum, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        result.quantized_weight,
        oracle_weight.to(torch.float32),
        rtol=2e-4,
        atol=2e-4,
    )
    # The dead weight column was zeroed before the solve.
    assert torch.equal(result.quantized_weight[:, 2], torch.zeros(4, dtype=torch.float32))


def test_solver_boundaries_f0_fk_zero_row_and_fallback():
    linear = torch.nn.Linear(6, 2, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.arange(12, dtype=torch.float32).reshape(2, 6) / 10)
    x = torch.randn(8, 6)

    # F = 0: all columns low-bit; F = K: pure float bypass.
    for kept in (0, 6):
        task = QUIK(linear, QuikConfig(bits=4, kept_columns=kept))
        task.add_batch(x, None)
        result, _, _ = task.quantize()
        assert result.kept_columns == kept
        assert result.kept_weight.shape == (2, kept)
        assert result.codes.shape == (2, 6 - kept)
        if kept == 6:
            assert torch.equal(result.quantized_weight, linear.weight.detach())
            assert torch.equal(result.kept_weight, linear.weight.detach())

    # Zero-sample fallback keeps the requested columns by weight energy proxy.
    fallback = torch.nn.Linear(8, 3, bias=False)
    with torch.no_grad():
        fallback.weight.zero_()
    task = QUIK(fallback, QuikConfig(bits=4, kept_columns=2))
    result, _, _ = task.quantize()
    assert result.kept_columns == 2
    assert result.codes.shape == (3, 6)
    assert torch.equal(result.quantized_weight, fallback.weight.detach())
    # All-zero rows use scale 1/(h-1), never zero or NaN.
    assert torch.equal(
        result.scales,
        torch.full((3,), 1.0 / 7.0, dtype=torch.float32),
    )
    assert torch.isfinite(result.rows_sum).all()


def test_solver_rejects_unrepresentable_storage_scale():
    linear = torch.nn.Linear(4, 2, bias=False, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.copy_(
            torch.tensor(
                [[1e-7, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
                dtype=torch.float16,
            )
        )
    # The source dtype cannot represent 1e-7 in FP16, so the zero-scaled row
    # already demonstrates an unrepresentable input.
    task = QUIK(linear, QuikConfig(bits=4, kept_columns=0))
    with pytest.raises(ValueError):
        task.quantize()


def test_activation_scales_are_not_captured_on_meta_weight_device():
    # Lazy-loaded modules expose a meta weight while calibration activations
    # arrive on CPU or CUDA.  The capture must not inherit the meta device.
    linear = torch.nn.Linear(8, 4, bias=False, device="meta")
    task = QUIK(linear, QuikConfig(bits=4, kept_columns=2))
    x = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]],
        dtype=torch.float32,
    )
    task.add_batch(x, None)
    captured, _ = task._quik_activation_partials[torch.device("cpu")]
    assert captured.device.type == "cpu"
    assert torch.equal(captured, x.abs().amax(dim=0))

    # Once the weight is materialized, the captured scales drive the
    # permutation instead of falling back to a weight-magnitude proxy.
    linear.weight = torch.nn.Parameter(torch.randn(4, 8, dtype=torch.float32))
    linear.target_device = torch.device("cpu")
    result, _, _ = task.quantize()
    assert result.perm[-2:].tolist() == [6, 7]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two accelerator devices")
@pytest.mark.parametrize("target", ["cpu", "cuda:0"])
def test_quik_merges_activation_maxima_from_worker_streams(target):
    linear = torch.nn.Linear(8, 4, bias=False)
    linear.target_device = torch.device(target)
    config = QuikConfig(kept_columns=2, offload=OffloadConfig(enabled=False))
    task = QUIK(linear, config)
    batches = [
        torch.tensor([[1., 2., 3., 30., 3., 2., 1., 0.]]),
        torch.tensor([[1., 2., 3., 1., 3., 25., 1., 0.]]),
        torch.tensor([[1., 4., 3., 1., 3., 2., 1., 0.]]),
        torch.tensor([[1., 2., 3., 1., 3., 2., 7., 0.]]),
    ]

    def capture(index, batch):
        device = torch.device("cuda", index % 2)
        with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device)):
            task.add_batch(batch.to(device), None)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(capture, range(len(batches)), batches))

    result, _, _ = task.quantize()
    assert not result.stats["fallback"]
    assert result.perm.tolist() == [7, 0, 2, 4, 1, 6, 5, 3]
