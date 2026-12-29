# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SignRound config, clean-room solver math, packing and processor routing."""


import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    METHOD_SUPPORTED_BITS,
    QUANT_METHOD_FORMAT_MAPPING,
    MSEConfig,
    QuantizeConfig,
    SignRoundConfig,
    resolve_quant_format,
)
from gptqmodel.quantization.signround import (
    SignRound,
    SignRoundResult,
    signround_parameter_step,
    signround_qdq,
    signround_train,
)


def _make_layer(weight):
    layer = nn.Linear(
        weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype, device=weight.device
    )
    layer.weight.data.copy_(weight)
    return layer.eval()


def test_signround_config_surface():
    cfg = SignRoundConfig()
    assert cfg.method is METHOD.SIGNROUND
    assert cfg.format is FORMAT.GPTQ
    assert cfg.export_quant_method() is METHOD.GPTQ
    assert cfg.bits == 4
    assert cfg.group_size == 128
    assert cfg.sym is False
    assert cfg.iters == 200
    assert cfg.batch_size == 8
    assert cfg.learning_rate == pytest.approx(0.005)
    assert cfg.seed == 42
    assert cfg.use_best_mse is True
    assert cfg.calibration_rows == 2048

    assert METHOD.SIGNROUND in METHOD_SUPPORTED_BITS
    assert set(QUANT_METHOD_FORMAT_MAPPING[METHOD.SIGNROUND]) >= {FORMAT.GPTQ, FORMAT.GPTQ_V2}
    assert resolve_quant_format(FORMAT.GPTQ, METHOD.SIGNROUND) is FORMAT.GPTQ
    assert isinstance(QuantizeConfig(method="signround"), SignRoundConfig)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"desc_act": True},
        {"static_groups": True},
        {"damp_percent": 0.05},
        {"mse": MSEConfig(norm=2.0)},
        {"activation": "w4afp8"},
    ],
)
def test_signround_config_rejects_unapplied_options(kwargs):
    with pytest.raises(ValueError):
        SignRoundConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"iters": 0},
        {"batch_size": 0},
        {"learning_rate": 0.0},
        {"learning_rate": float("nan")},
        {"calibration_rows": 0},
        {"seed": -1},
        {"seed": 2**64},
        {"dynamic": {"proj": {"seed": 2**64}}},
    ],
)
def test_signround_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        SignRoundConfig(**kwargs)


def test_signround_max_seed_trains():
    cfg = SignRoundConfig(seed=2**64 - 1)
    result = signround_train(torch.ones(1, 2), torch.eye(2), seed=cfg.seed, batch_size=1, iters=1)
    assert result.steps == 1


def test_qdq_rounding_order_and_zero_point():
    # Group contains -1 and 14, so M=15 gives scale exactly 1 and zero point 1.
    weight = torch.tensor([[-1.0, 0.49, 0.5, 1.5, 2.5, 14.0]])
    v = torch.zeros_like(weight)
    max_delta = torch.zeros((1, 1))
    min_delta = torch.zeros((1, 1))
    dequant, scale, zero, codes = signround_qdq(
        weight, v, max_delta, min_delta, bits=4, group_size=6
    )
    assert torch.equal(scale, torch.tensor([[1.0]]))
    assert torch.equal(zero, torch.tensor([[1.0]]))
    # The reference adds the zero point after rounding; 0.5 rounds to 0.
    assert codes[0, 1].item() == 1
    assert codes[0, 2].item() == 1
    assert codes[0, 3].item() == 3  # 1.5 rounds to 2, then +1
    assert codes[0, 4].item() == 3  # 2.5 rounds to 2 (round-to-even), then +1
    expected = scale[:, 0:1] * (codes.to(weight.dtype) - zero[:, 0:1])
    torch.testing.assert_close(dequant, expected)


def test_qdq_zero_and_one_sided_groups():
    weight = torch.tensor([[0.0, 0.0, 1.0, 2.0, -1.0, -2.0]])
    v = torch.zeros_like(weight)
    zeros = torch.zeros((1, 3))
    dequant, scale, zero, codes = signround_qdq(
        weight, v, zeros, zeros, bits=4, group_size=2
    )
    m = 15
    # All-zero group -> (-1, 1), scale 2/15, zero point round(7.5) = 8.
    fp16_scale = torch.tensor(2.0 / m, dtype=torch.float16).float().item()
    assert scale[0, 0].item() == pytest.approx(fp16_scale)
    assert zero[0, 0].item() == 8
    # All-positive group -> lower bound 0, zero point 0.
    assert scale[0, 1].item() == pytest.approx(fp16_scale)
    assert zero[0, 1].item() == 0
    # All-negative group -> upper bound 0, zero point M.
    assert scale[0, 2].item() == pytest.approx(fp16_scale)
    assert zero[0, 2].item() == m
    assert codes.min().item() == 0
    assert codes.max().item() == m


def test_qdq_tail_group_padding_is_neutral():
    torch.manual_seed(0)
    weight = torch.rand(4, 5) + 1.0
    v = torch.zeros_like(weight)
    zeros = torch.zeros((4, 2))
    dequant, scale, zero, codes = signround_qdq(
        weight, v, zeros, zeros, bits=4, group_size=4
    )
    assert dequant.shape == weight.shape
    assert codes.shape == weight.shape
    # The tail group has only one value; zero padding must not alter its range.
    tail = weight[:, 4]
    torch.testing.assert_close(scale[:, 1], tail / 15.0, rtol=1e-3, atol=1e-4)
    assert torch.equal(zero[:, 1], torch.zeros_like(tail))


def test_qdq_ste_gradients_and_saturation():
    weight = torch.tensor([[-1.0, 0.49, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0, 14.0]])
    v = torch.zeros_like(weight, requires_grad=True)
    max_delta = torch.zeros((1, 1), requires_grad=True)
    min_delta = torch.zeros((1, 1), requires_grad=True)
    dequant, _, _, _ = signround_qdq(
        weight, v, max_delta, min_delta, bits=4, group_size=weight.shape[1]
    )
    # Objective (Wq - W)^2; at 0.49 the code is 1, Wq = 0, dWq/dV = scale = 1.
    loss = ((dequant - weight) ** 2).sum()
    loss.backward()
    expected_v = 2.0 * (dequant - weight).detach() * 1.0
    torch.testing.assert_close(v.grad, expected_v, rtol=1e-6, atol=1e-6)
    # Weight value 0.49 lies inside the clamp, so its gradient is nonzero.
    assert v.grad[0, 1].item() != 0.0


def test_signround_updates_clipping_from_zero():
    weight = torch.tensor([[-1.0, 0.49, 14.0]])
    result = signround_train(
        weight, torch.eye(3), group_size=3, iters=1, batch_size=3,
        learning_rate=0.005, use_best_mse=False,
    )

    expected = torch.full((1, 1), -0.005)
    torch.testing.assert_close(result.max_scale, expected, atol=0, rtol=0)
    torch.testing.assert_close(result.min_scale, expected, atol=0, rtol=0)


def test_qdq_saturates_overflowing_rounded_values():
    weight = torch.tensor([[-1.0, 3e38, 0.125]])
    dequant, scale, zero, codes = signround_qdq(
        weight, torch.zeros_like(weight), torch.full((1, 1), -1.0), torch.zeros((1, 1)),
        bits=4, group_size=3,
    )

    torch.testing.assert_close(codes, torch.tensor([[0, 15, 15]], dtype=torch.int32))
    torch.testing.assert_close(dequant, scale * (codes - zero), atol=0, rtol=0)


def test_signround_parameter_step_uses_sign_only():
    param = torch.tensor([0.0, 0.25, -0.25])
    grad = torch.tensor([0.0, 5.0, -0.1])
    step = torch.tensor(0.005)
    signround_parameter_step(param, grad, step)
    torch.testing.assert_close(
        param, torch.tensor([0.0, 0.245, -0.245]), rtol=0, atol=1e-7
    )
    # Zero gradient must not move the parameter.
    signround_parameter_step(param, torch.zeros_like(param), step)
    torch.testing.assert_close(param, torch.tensor([0.0, 0.245, -0.245]), rtol=0, atol=1e-7)


def test_signround_train_improves_over_rtn_and_records_best_before_update():
    torch.manual_seed(7)
    weight = torch.randn(8, 16)
    activations = torch.randn(64, 16)
    result = signround_train(
        weight,
        activations,
        bits=4,
        group_size=8,
        iters=30,
        batch_size=8,
        learning_rate=0.005,
        seed=42,
    )
    assert isinstance(result, SignRoundResult)
    assert result.quantized_weight.shape == weight.shape
    assert result.scales.shape == (8, 2)
    assert result.zeros.shape == (8, 2)
    assert torch.isfinite(result.quantized_weight).all()
    assert torch.isfinite(result.scales).all()
    assert result.scales.min() > 0

    rtn = signround_qdq(
        weight,
        torch.zeros_like(weight),
        torch.zeros((8, 2)),
        torch.zeros((8, 2)),
        bits=4,
        group_size=8,
    )
    mse_after = (activations.double() @ (result.quantized_weight.double() - weight.double()).T).square().mean()
    mse_rtn = (activations.double() @ (rtn[0].double() - weight.double()).T).square().mean()
    assert result.best_loss == pytest.approx(mse_after.item(), rel=1e-6)
    assert mse_after < mse_rtn
    assert result.best_step >= 0


def test_signround_best_snapshot_scores_final_update():
    torch.manual_seed(19)
    weight = torch.randn(64, 128)
    activations = torch.randn(8, 128)
    kwargs = {"bits": 4, "group_size": 128, "iters": 1, "batch_size": 8, "learning_rate": 0.005, "seed": 42}
    selected = signround_train(weight, activations, use_best_mse=True, **kwargs)
    final = signround_train(weight, activations, use_best_mse=False, **kwargs)
    initial = signround_qdq(
        weight,
        torch.zeros_like(weight),
        torch.zeros((64, 1)),
        torch.zeros((64, 1)),
        bits=4,
        group_size=128,
    )[0]
    initial_loss = float(
        (activations.double() @ (initial.double() - weight.double()).T).square().mean().item()
    )
    assert final.best_loss < initial_loss
    assert selected.best_step == 1
    assert selected.steps == 1
    assert selected.best_loss == pytest.approx(final.best_loss, rel=1e-6)
    torch.testing.assert_close(selected.quantized_weight, final.quantized_weight, rtol=0, atol=0)
    assert torch.equal(selected.codes, final.codes)


def test_signround_best_snapshot_keeps_improving_final_update_over_earlier_candidates():
    torch.manual_seed(7)
    weight = torch.randn(16, 16)
    activations = torch.randn(24, 16)
    kwargs = {"bits": 4, "group_size": 8, "iters": 2, "batch_size": 8, "learning_rate": 0.005, "seed": 7}
    selected = signround_train(weight, activations, use_best_mse=True, **kwargs)
    final = signround_train(weight, activations, use_best_mse=False, **kwargs)
    assert selected.best_step == 2
    assert selected.steps == 2
    assert selected.best_loss == pytest.approx(final.best_loss, rel=1e-6)
    assert torch.equal(selected.codes, final.codes)


def test_signround_best_snapshot_rejects_regressing_final_update():
    weight = torch.tensor([[-1.0, 0.49, 14.0]])
    activations = torch.eye(3)
    kwargs = {"bits": 4, "group_size": 3, "iters": 1, "batch_size": 3, "learning_rate": 0.005, "seed": 42}
    selected = signround_train(weight, activations, use_best_mse=True, **kwargs)
    final = signround_train(weight, activations, use_best_mse=False, **kwargs)
    initial = signround_qdq(
        weight,
        torch.zeros_like(weight),
        torch.zeros((1, 1)),
        torch.zeros((1, 1)),
        bits=4,
        group_size=3,
    )[0]
    initial_loss = float((activations @ (initial - weight).T).square().mean().item())
    assert final.best_loss > initial_loss
    assert selected.best_step == 0
    assert selected.best_loss == pytest.approx(initial_loss, rel=1e-6)
    torch.testing.assert_close(selected.quantized_weight, initial, rtol=0, atol=0)


def test_signround_best_snapshot_full_reservoir_guard_applies_to_final_update():
    torch.manual_seed(6)
    weight = torch.randn(16, 16)
    activations = torch.randn(24, 16)
    kwargs = {"bits": 4, "group_size": 8, "iters": 1, "batch_size": 8, "learning_rate": 0.005, "seed": 6}
    selected = signround_train(weight, activations, use_best_mse=True, **kwargs)
    final = signround_train(weight, activations, use_best_mse=False, **kwargs)
    generator = torch.Generator().manual_seed(6)
    score_rows = activations[torch.randperm(24, generator=generator)[:8]]
    initial = signround_qdq(
        weight,
        torch.zeros_like(weight),
        torch.zeros((16, 2)),
        torch.zeros((16, 2)),
        bits=4,
        group_size=8,
    )[0]
    initial_full = float((activations @ (initial - weight).T).square().mean().item())
    initial_fixed = float((score_rows @ (initial - weight).T).square().mean().item())
    final_fixed = float((score_rows @ (final.quantized_weight - weight).T).square().mean().item())
    assert final_fixed < initial_fixed
    assert final.best_loss > initial_full
    assert selected.best_step == 0
    assert selected.best_loss == pytest.approx(initial_full, rel=1e-6)
    torch.testing.assert_close(selected.quantized_weight, initial, rtol=0, atol=0)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")),
])
def test_signround_rejected_final_update_preserves_earlier_best_snapshot(device):
    generator = torch.Generator().manual_seed(24)
    weight = torch.randn(16, 16, generator=generator).to(device)
    activations = torch.randn(24, 16, generator=generator).to(device)
    kwargs = {"bits": 4, "group_size": 8, "batch_size": 8, "learning_rate": 0.005, "seed": 24}
    initial = signround_qdq(
        weight, torch.zeros_like(weight), weight.new_zeros((16, 2)), weight.new_zeros((16, 2)),
        bits=4, group_size=8,
    )[0]
    earlier = signround_train(weight, activations, iters=1, use_best_mse=False, **kwargs)
    final = signround_train(weight, activations, iters=2, use_best_mse=False, **kwargs)
    selected = signround_train(weight, activations, iters=2, use_best_mse=True, **kwargs)

    generator.manual_seed(24)
    indices = torch.randperm(len(activations), generator=generator)[:8]
    rows = activations.cpu().double()

    def loss(candidate, score_rows):
        error = candidate.cpu().double() - weight.cpu().double()
        return (score_rows @ error.T).square().mean().item()

    assert loss(final.quantized_weight, rows[indices]) < loss(earlier.quantized_weight, rows[indices])
    assert loss(earlier.quantized_weight, rows[indices]) < loss(initial, rows[indices])
    assert loss(earlier.quantized_weight, rows) < loss(initial, rows) < loss(final.quantized_weight, rows)
    assert selected.steps == 2
    assert selected.best_step == 1
    assert selected.best_loss == pytest.approx(loss(earlier.quantized_weight, rows), rel=1e-6)
    torch.testing.assert_close(selected.quantized_weight, earlier.quantized_weight, rtol=0, atol=0)
    assert torch.equal(selected.codes, earlier.codes)


def test_signround_packs_as_gptq_v2_and_decodes():
    weight = torch.randn(32, 32)
    result = signround_train(
        weight,
        torch.randn(64, 32),
        bits=4,
        group_size=32,
        iters=4,
        batch_size=4,
        seed=3,
    )
    layer = _make_layer(result.quantized_weight)
    packed = TorchLinear(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=False,
        in_features=32,
        out_features=32,
        bias=False,
    )
    with torch.no_grad():
        layer.weight.data.copy_(result.quantized_weight)
    packed.pack_original(layer, result.scales, result.zeros, result.g_idx)
    packed.post_init()
    decoded = packed.dequantize_weight(dtype=torch.float32).T
    torch.testing.assert_close(decoded, result.quantized_weight, rtol=1e-5, atol=1e-5)


def test_signround_packed_word_bytes_match_spec():
    codes = torch.tensor([0, 1, 2, 3, 4, 5, 6, 15], dtype=torch.float32).view(1, 8).expand(8, 8)
    scale = 0.5
    zero = 1.0
    weight = scale * (codes - zero)
    layer = _make_layer(weight)
    packed = TorchLinear(
        bits=4,
        group_size=8,
        desc_act=False,
        sym=False,
        in_features=8,
        out_features=8,
        bias=False,
    )
    g_idx = torch.zeros(8, dtype=torch.int32)
    with torch.no_grad():
        packed.pack_original(
            layer,
            torch.full((8, 1), scale, dtype=torch.float32),
            torch.full((8, 1), zero, dtype=torch.float32),
            g_idx,
        )
    assert int(packed.qweight[0, 0].item()) & 0xFFFFFFFF == 0xF6543210
    assert int(packed.qzeros[0, 0].item()) & 0xFFFFFFFF == 0x11111111
    assert packed.scales.dtype is torch.float16
    assert int(packed.scales.view(torch.int16)[0, 0].item()) & 0xFFFF == 0x3800


def test_signround_processor_dispatch():
    from gptqmodel.looper.gptq_processor import GPTQProcessor
    from gptqmodel.models.quantization_run_plan import ProcessorStep, QuantizationRunPlan

    plan = QuantizationRunPlan.build(
        SignRoundConfig(bits=4, group_size=128),
        format_code=FORMAT.GPTQ,
        pack_backend=None,
        loop_backend=None,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.SIGNROUND
    assert plan.export_method is METHOD.GPTQ
    assert plan.processors == (ProcessorStep.GPTQ,)
    assert GPTQProcessor is not None


def test_signround_embedding_uses_gptq_fallback():
    cfg = SignRoundConfig(bits=4, group_size=32)
    named = nn.Embedding(10, 4)
    task = SignRound(named, cfg)
    assert task is not None


@pytest.mark.parametrize("kwargs", [{"sym": True}, {"dynamic": {"proj": {"sym": True}}}])
def test_signround_rejects_symmetric_checkpoint_metadata(kwargs):
    with pytest.raises(ValueError, match="sym"):
        SignRoundConfig(**kwargs)


@pytest.mark.parametrize("bits", [5, 6, 7])
def test_signround_uses_planar_format_for_wide_codes(bits):
    assert SignRoundConfig(bits=bits).format is FORMAT.GPTQ_P
    assert SignRoundConfig(dynamic={"proj": {"bits": bits}}).format is FORMAT.GPTQ_P


def test_signround_reservoir_is_independent_of_capture_batch_boundaries():
    inputs = torch.arange(48, dtype=torch.float32).reshape(24, 2)
    weight = torch.tensor([[0.5, -1.0]])
    config = SignRoundConfig(calibration_rows=4)
    whole = SignRound(_make_layer(weight), config)
    split = SignRound(_make_layer(weight), config)
    whole.add_batch(inputs, None)
    for batch in inputs.split(3):
        split.add_batch(batch, None)

    assert whole._signround_rows.shape == (4, 2)
    assert torch.unique(whole._signround_rows, dim=0).shape[0] == 4
    torch.testing.assert_close(whole._signround_rows, split._signround_rows, rtol=0, atol=0)


def test_signround_cpu_autocast_does_not_change_selection():
    rng = torch.Generator().manual_seed(11)
    weight = torch.randn(8, 32, generator=rng)
    inputs = torch.randn(19, 32, generator=rng)
    kwargs = {"group_size": 32, "iters": 6, "batch_size": 4}
    expected = signround_train(weight, inputs, **kwargs)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = signround_train(weight, inputs, **kwargs)
    assert torch.equal(actual.codes, expected.codes)
    assert actual.best_loss == expected.best_loss


def test_signround_uses_the_real_input_width_for_tp_padded_linears():
    weight = torch.tensor([[-1.0, 0.3, 0.2, 1.0, 0.9]])
    inputs = torch.eye(5).repeat((2, 1))
    config = SignRoundConfig(group_size=-1, iters=3)
    plain_layer = _make_layer(weight)
    padded_layer = _make_layer(weight)
    padded_layer._tp_pad_info = {"pad_cols": 3}
    plain = SignRound(plain_layer, config)
    padded = SignRound(padded_layer, config)
    plain.add_batch(inputs, None)
    padded.add_batch(inputs, None)
    for actual, expected in zip(padded.quantize()[:4], plain.quantize()[:4]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_signround_tiny_scales_remain_storable():
    weight = torch.tensor([[-2e-7, -1e-7, 0, 1e-7]])
    result = signround_train(weight, torch.eye(4), bits=8, group_size=4, iters=2)
    assert result.scales.item() == 2.0 ** -24
    assert result.scales.to(torch.float16).item() == result.scales.item()
    assert result.zeros.item() == 3
    torch.testing.assert_close(result.quantized_weight, weight, rtol=0, atol=2.0 ** -25)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_signround_oom_retries_training_on_cpu(monkeypatch):
    import gptqmodel.quantization.signround as signround_module

    weight = torch.tensor([[-1.0, 0.3, 0.2, 1.0]])
    inputs = torch.eye(4).repeat((2, 1))
    config = SignRoundConfig(group_size=-1, iters=3)
    expected_task = SignRound(_make_layer(weight), config)
    expected_task.add_batch(inputs, None)
    expected = expected_task.quantize()[:4]
    device = torch.device("cuda")
    task = SignRound(_make_layer(weight.to(device)), config)
    task.add_batch(inputs.to(device), None)

    devices = []
    activation_devices = []

    def train_with_oom(weight, activations, **kwargs):
        devices.append(weight.device.type)
        activation_devices.append(activations.device.type)
        # Calibration rows stay CPU-resident and stream to the solve device.
        assert activations.device.type == "cpu"
        if weight.is_cuda:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return signround_train(weight, activations, **kwargs)

    monkeypatch.setattr(signround_module, "signround_train", train_with_oom)
    actual = task.quantize()[:4]
    assert devices == ["cuda", "cpu"]
    assert activation_devices == ["cpu", "cpu"]
    assert actual[0].is_cuda
    for observed, reference in zip(actual, expected):
        torch.testing.assert_close(observed.cpu(), reference, rtol=0, atol=0)



def test_signround_replay_remains_finite_when_fp16_scale_rounds_up():
    weight = torch.tensor([[65504.0, 64000.0]], dtype=torch.float16)
    task = SignRound(_make_layer(weight), SignRoundConfig(group_size=-1, iters=1))
    task.add_batch(torch.eye(2, dtype=weight.dtype), None)
    replay, scale, zero, *_ = task.quantize()
    assert replay.dtype == weight.dtype
    assert torch.isfinite(replay).all()
    assert (scale > 0).all()
    assert torch.isfinite(scale).all()
    assert (zero == 0).all()
