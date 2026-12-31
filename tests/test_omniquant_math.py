# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Independent FP64 oracle tests for the OmniQuant math and block trainer."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from gptqmodel.quantization.omniquant import (
    OmniQuantBlockTrainer,
    expand_kv_scale,
    fake_quant_weight,
    fold_let_scales,
    initialize_let_scales,
    stabilize_let_scale,
)


def _fp64_oracle(weight, bits, group_size, low=None, up=None):
    """Direct loop oracle that does not call any helper from the module."""

    w = weight.double()
    out_features, in_features = w.shape
    maxq = float((1 << bits) - 1)
    group_size = in_features if group_size == -1 or group_size > in_features else group_size
    groups = (in_features + group_size - 1) // group_size
    low = torch.ones((out_features, groups), dtype=torch.float64) if low is None else low.double()
    up = torch.ones((out_features, groups), dtype=torch.float64) if up is None else up.double()
    decoded = torch.zeros_like(w)
    scales = torch.zeros((out_features, groups), dtype=torch.float64)
    zeros = torch.zeros((out_features, groups), dtype=torch.float64)
    for row in range(out_features):
        for group in range(groups):
            start = group * group_size
            end = min(start + group_size, in_features)
            segment = w[row, start:end]
            lo_raw = low[row, group] * segment.min()
            hi_raw = up[row, group] * segment.max()
            lo = torch.minimum(lo_raw, torch.zeros_like(lo_raw))
            hi = torch.maximum(hi_raw, torch.zeros_like(hi_raw))
            scale = torch.clamp((hi - lo) / maxq, min=1e-5, max=1e4)
            zero = torch.round(torch.clamp(-lo / scale, min=-1e4, max=1e4))
            zero = torch.clamp(zero, min=0.0, max=maxq)
            code = torch.clamp(torch.round(segment / scale) + zero, min=0.0, max=maxq)
            decoded[row, start:end] = scale * (code - zero)
            scales[row, group] = scale
            zeros[row, group] = zero
    return decoded, scales, zeros


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8])
def test_fake_quant_matches_fp64_oracle_across_bits(bits):
    torch.manual_seed(11 + bits)
    weight = (torch.randn(5, 13, dtype=torch.float64) * 1.7).to(torch.float64)
    weight[0, :4] = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    weight[1, :4] = torch.tensor([-4.0, -3.0, -2.0, -1.0], dtype=torch.float64)
    weight[2, :4] = torch.tensor([-2.0, 1.5, 0.0, 3.0], dtype=torch.float64)
    result = fake_quant_weight(
        weight, bits=bits, group_size=4, low_factor=0.7, up_factor=0.8, learn=False
    )
    low = torch.full((5, 4), 0.7, dtype=torch.float64)
    up = torch.full((5, 4), 0.8, dtype=torch.float64)
    expected, scales, zeros = _fp64_oracle(weight, bits, 4, low, up)
    torch.testing.assert_close(result.quantized, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(result.scales, scales, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(result.zeros, zeros, rtol=1e-12, atol=1e-12)


def test_crossing_zero_matches_paper_eq2():
    weight = torch.tensor([[-1.5, -0.5, 0.5, 1.5]], dtype=torch.float64)

    result = fake_quant_weight(weight, bits=4, group_size=4, low_factor=0.8, up_factor=0.9)

    # Paper Eq. 2: l=beta*min, u=gamma*max, h=(u-l)/M, z=-round(l/h).
    lo = 0.8 * weight.min()
    hi = 0.9 * weight.max()
    maxq = 15.0
    h = (hi - lo) / maxq
    z = torch.round(-lo / h)
    assert result.scales.item() == pytest.approx(h.item(), abs=1e-12)
    assert result.zeros.item() == pytest.approx(z.item(), abs=1e-12)


def test_one_sided_groups_keep_zero_point_in_code_domain():
    positive = torch.tensor([[0.5, 1.0, 2.0, 4.0]], dtype=torch.float64)

    pos_result = fake_quant_weight(positive, bits=4, group_size=4, low_factor=0.6, up_factor=0.7)
    assert 0 <= pos_result.zeros.item() <= 15
    assert torch.equal(pos_result.zeros, pos_result.zeros.round())
    # Scheme A expands the lower bound to zero for an all-positive group.
    assert pos_result.scales.item() == pytest.approx(
        torch.clamp(0.7 * positive.max() / 15.0, min=1e-5, max=1e4).item(),
        abs=1e-12,
    )

    negative = -positive
    neg_result = fake_quant_weight(negative, bits=4, group_size=4, low_factor=0.6, up_factor=0.7)
    assert 0 <= neg_result.zeros.item() <= 15
    assert neg_result.scales.item() == pytest.approx(
        torch.clamp(-0.6 * negative.min() / 15.0, min=1e-5, max=1e4).item(),
        abs=1e-12,
    )


def test_partial_tail_group_encodes_only_valid_columns():
    weight = torch.tensor([[1.0, 2.0, 3.0, -4.0, -5.0]], dtype=torch.float64)

    result = fake_quant_weight(weight, bits=3, group_size=3, low_factor=0.5, up_factor=0.5)

    assert result.scales.shape == (1, 2)
    assert result.zeros.shape == (1, 2)
    # Tail group sees only -4/-5, not a synthetic zero.
    expected_tail_scale = torch.clamp(
        torch.tensor(2.5 / 7.0, dtype=torch.float64), min=1e-5, max=1e4
    )
    assert result.scales[0, 1].item() == pytest.approx(
        expected_tail_scale.item(), abs=1e-12
    )
    assert torch.isfinite(result.quantized).all()
    assert torch.isfinite(result.scales).all()


def test_half_step_saturation_and_constant_group():
    # Scheme A includes zero, so the interval is [-0.5, 3.5].
    weight = torch.tensor([[0.0, 1.5, 3.0, 3.5, -0.5]], dtype=torch.float64)

    result = fake_quant_weight(weight, bits=2, group_size=5, low_factor=1.0, up_factor=1.0)

    assert result.scales.item() == pytest.approx(4.0 / 3.0, abs=1e-12)
    assert result.zeros.item() == pytest.approx(0.0, abs=1e-12)
    decoded = result.quantized[0]
    torch.testing.assert_close(
        decoded,
        torch.tensor([0.0, 4.0 / 3.0, 8.0 / 3.0, 4.0, 0.0], dtype=torch.float64),
        rtol=0,
        atol=1e-12,
    )

    constant = torch.zeros((2, 4), dtype=torch.float64)

    result = fake_quant_weight(constant, bits=4, group_size=4)
    torch.testing.assert_close(result.quantized, constant)
    assert bool((result.scales == 1e-5).all())
    assert bool((result.zeros == 0).all())


@pytest.mark.parametrize(
    "weight",
    [
        torch.tensor([[float("nan"), 1.0]]),
        torch.tensor([[float("inf"), 1.0]]),
        torch.tensor([[float("-inf"), 1.0]]),
    ],
)
def test_nonfinite_inputs_are_rejected(weight):
    with pytest.raises(ValueError):
        fake_quant_weight(weight, bits=4, group_size=2)


def test_initialize_let_scales_and_stabilization():
    act = torch.tensor([4.0, 1e-9, 9.0, 16.0])
    wgt = torch.tensor([1.0, 4.0, 0.25, 9.0])

    scale = initialize_let_scales(act, wgt, alpha=0.5)

    expected = torch.tensor([2.0, 0.0015811388300841898, 6.0, 4.0 / 3.0])
    torch.testing.assert_close(scale, expected, rtol=1e-6, atol=1e-6)

    stabilized = stabilize_let_scale(
        torch.tensor([0.0, 0.001, -0.001, 1.0, -2.0, 0.01, -0.01])
    )
    torch.testing.assert_close(
        stabilized,
        torch.tensor([0.01, 0.01, -0.01, 1.0, -2.0, 0.01, -0.01]),
        rtol=0,
        atol=0,
    )


def test_expand_kv_scale_repeats_grouped_heads():
    scale = torch.tensor([1.0, 2.0, 3.0, 4.0])  # 2 kv heads, head_dim=2

    expanded = expand_kv_scale(scale, num_kv_heads=2, num_heads=4)

    torch.testing.assert_close(
        expanded,
        torch.tensor([1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]),
        rtol=0,
        atol=0,
    )


class _ToyBlock(nn.Module):
    def __init__(self, hidden=8, mlp=12, kv_heads=2, heads=2):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = nn.Module()
        self.self_attn.q = nn.Linear(hidden, heads * 4, bias=True)
        self.self_attn.k = nn.Linear(hidden, kv_heads * 4, bias=True)
        self.self_attn.v = nn.Linear(hidden, kv_heads * 4, bias=True)
        self.self_attn.out = nn.Linear(kv_heads * 4, hidden, bias=False)
        self.post_attn_layernorm = nn.LayerNorm(hidden)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden, mlp, bias=False)
        self.mlp.up = nn.Linear(hidden, mlp, bias=False)
        self.mlp.down = nn.Linear(mlp, hidden, bias=False)

    def forward(self, x):
        normed = self.input_layernorm(x)
        v = self.self_attn.v(normed)
        h = x + self.self_attn.out(v)
        normed2 = self.post_attn_layernorm(h)
        gate = self.mlp.gate(normed2)
        up = self.mlp.up(normed2)
        return h + self.mlp.down(torch.nn.functional.silu(gate) * up)


def _toy_block_and_specs():
    torch.manual_seed(5)
    block = _ToyBlock(kv_heads=2, heads=2)
    targets = {
        "self_attn.q": {"bits": 4, "group_size": 8},
        "self_attn.k": {"bits": 4, "group_size": 8},
        "self_attn.v": {"bits": 4, "group_size": 8},
        "self_attn.out": {"bits": 4, "group_size": 8},
        "mlp.gate": {"bits": 4, "group_size": 8},
        "mlp.up": {"bits": 4, "group_size": 8},
        "mlp.down": {"bits": 4, "group_size": 8},
    }
    norm_groups = {
        "input_layernorm": ("self_attn.q", "self_attn.k", "self_attn.v"),
        "post_attn_layernorm": ("mlp.gate", "mlp.up"),
    }
    return block, targets, norm_groups


def test_let_fold_preserves_block_function():
    block, targets, norm_groups = _toy_block_and_specs()
    # Equal head counts keep the toy attention matrix identity and v->out 1:1.
    scales = {
        "input_layernorm": torch.tensor([0.5, 2.0, 1.5, 0.75, 1.25, 0.9, 1.1, 2.2]),
        "post_attn_layernorm": torch.tensor([1.2, 0.8, 1.4, 0.6, 1.0, 1.5, 0.7, 1.3]),
        "self_attn.v": torch.tensor([0.7, 1.3, 0.9, 1.1, 0.6, 1.4, 0.8, 1.2]),
    }
    x = torch.randn(2, 5, 8)
    with torch.no_grad():
        original = block(x)
    fold_let_scales(
        block,
        norm_groups=norm_groups,
        v_out=("self_attn.v", "self_attn.out"),
        let_scales=scales,
    )
    with torch.no_grad():
        folded = block(x)
    torch.testing.assert_close(folded, original, rtol=1e-5, atol=1e-5)


def test_trainer_updates_deterministically_and_folds():
    block, targets, norm_groups = _toy_block_and_specs()
    activation_peaks = {
        "self_attn.q": torch.ones(8),
        "mlp.up": torch.ones(8),
        "self_attn.out": torch.ones(8),
    }
    weight_peaks = {
        path: block.get_submodule(path).weight.abs().amax(dim=0)
        for path in activation_peaks
    }
    inputs = [[torch.randn(1, 3, 8)], [torch.randn(1, 3, 8)]]
    outputs = [[block(item[0])] for item in inputs]

    def run_once():
        trainer = OmniQuantBlockTrainer(
            block,
            targets=targets,
            norm_groups=norm_groups,
            v_out=("self_attn.v", "self_attn.out"),
            lwc=True,
            let=True,
            alpha=0.5,
            group_size=8,
            activation_peaks=activation_peaks,
            weight_peaks=weight_peaks,
        )
        loss = trainer.train(
            inputs=inputs,
            outputs=outputs,
            epochs=2,
            lwc_lr=1e-2,
            let_lr=1e-2,
            weight_decay=0.0,
        )
        return trainer, loss

    trainer_a, loss_a = run_once()
    trainer_b, loss_b = run_once()
    assert math.isfinite(loss_a) and loss_a >= 0.0
    assert loss_a == loss_b
    assert trainer_a.lwc_factors.keys() == trainer_b.lwc_factors.keys()
    for path in trainer_a.lwc_factors:
        for left, right in zip(trainer_a.lwc_factors[path], trainer_b.lwc_factors[path]):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    for path in trainer_a.let_scales:
        torch.testing.assert_close(
            trainer_a.let_scales[path], trainer_b.let_scales[path], rtol=0, atol=0
        )
    for path, (low, up) in trainer_a.lwc_factors.items():
        assert 0 < low.min().item() < 1 and 0 < up.min().item() < 1
        assert torch.isfinite(low).all() and torch.isfinite(up).all()


@pytest.mark.parametrize(
    ("target_shape", "mask_shape"),
    [
        ((3, 8), (3,)),
        ((2, 3, 8), (2, 3)),
    ],
)
def test_batch_loss_applies_token_mask_for_leading_dims(target_shape, mask_shape):
    produced = torch.zeros(target_shape)
    target = produced.clone()
    keep = torch.ones(mask_shape, dtype=torch.bool)
    keep[..., -1] = False
    target[..., -1, :] = 100.0

    valid = OmniQuantBlockTrainer._valid_token_mask([keep], 0, target)
    assert valid is not None and torch.equal(valid, keep)
    loss = OmniQuantBlockTrainer._batch_loss(produced, target, valid)

    assert loss.item() == pytest.approx(0.0, abs=1e-7)


@pytest.mark.parametrize(
    ("target_shape", "mask_shape"),
    [
        ((3, 8), (3,)),
        ((2, 3, 8), (2, 3)),
    ],
)
def test_batch_loss_rejects_fully_masked_batch(target_shape, mask_shape):
    produced = torch.zeros(target_shape)
    target = produced.clone()
    keep = torch.zeros(mask_shape, dtype=torch.bool)

    valid = OmniQuantBlockTrainer._valid_token_mask([keep], 0, target)
    assert valid is not None and torch.equal(valid, keep)
    with pytest.raises(RuntimeError, match="OmniQuant loss has no valid tokens"):
        OmniQuantBlockTrainer._batch_loss(produced, target, valid)


@pytest.mark.parametrize(
    ("input_shape", "mask_shape"),
    [
        ((3, 8), (3,)),
        ((1, 3, 8), (1, 3)),
    ],
)
def test_trainer_ignores_masked_target_rows(input_shape, mask_shape):
    torch.manual_seed(5)
    block, targets, norm_groups = _toy_block_and_specs()
    inputs = torch.randn(input_shape)
    with torch.no_grad():
        clean = block(inputs)
    mask = torch.zeros(mask_shape, dtype=torch.bool)
    mask[..., :-1] = True
    perturbed = clean.clone()
    perturbed[..., -1, :] = 100.0

    def run(target):
        trainer = OmniQuantBlockTrainer(
            block,
            targets=targets,
            norm_groups=norm_groups,
            v_out=("self_attn.v", "self_attn.out"),
            lwc=True,
            let=False,
            alpha=0.5,
            group_size=8,
        )
        loss = trainer.train(
            inputs=[[inputs]],
            outputs=[[target]],
            attention_masks=[mask],
            epochs=1,
            lwc_lr=1e-2,
            let_lr=1e-2,
            weight_decay=0.0,
        )
        return trainer, loss

    clean_trainer, clean_loss = run(clean)
    masked_trainer, masked_loss = run(perturbed)

    assert masked_loss == pytest.approx(clean_loss, rel=1e-7, abs=1e-9)
    assert clean_trainer.lwc_factors.keys() == masked_trainer.lwc_factors.keys()
    for path in clean_trainer.lwc_factors:
        for left, right in zip(
            clean_trainer.lwc_factors[path], masked_trainer.lwc_factors[path]
        ):
            torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_ste_matches_forward_quantization_and_passes_gradients():
    weight = torch.tensor(
        [[0.1, 0.2, 0.3, 0.4], [-0.4, -0.2, 0.1, 0.3]], dtype=torch.float32
    )
    plain = fake_quant_weight(
        weight, bits=4, group_size=2, low_factor=0.9, up_factor=0.8, learn=False
    )
    trainable = weight.clone().requires_grad_(True)
    learned = fake_quant_weight(
        trainable, bits=4, group_size=2, low_factor=0.9, up_factor=0.8, learn=True
    )
    torch.testing.assert_close(learned.quantized, plain.quantized, rtol=0, atol=0)
    learned.quantized.sum().backward()
    assert trainable.grad is not None
    assert torch.isfinite(trainable.grad).all()
    assert bool((trainable.grad.abs() > 0).any())



def test_omniquant_fp16_bounds_reconstruction_before_and_after_scale_storage():
    weight = torch.tensor([[-65504.0, 544.0, 0.0, 2.0]], dtype=torch.float16)
    scale = (65504.0 + 544.0) / 255
    assert 253 * scale > 65520
    assert 252 * scale < 65504

    result = fake_quant_weight(weight, bits=8, group_size=-1, replay_dtype=torch.float16)

    torch.testing.assert_close(result.scales, torch.tensor([[scale]]))
    assert result.zeros.item() == 253
    assert torch.isfinite(result.quantized.half()).all()
    torch.testing.assert_close(
        result.quantized, torch.tensor([[-252 * scale, 2 * scale, 0.0, 0.0]])
    )
    stored_scale = result.scales.half()
    assert torch.isinf(253 * stored_scale).all()
    assert torch.isfinite(252 * stored_scale).all()


@pytest.mark.parametrize("source", [float("inf"), 1024.0])
@pytest.mark.parametrize("path", ["input_layernorm", "self_attn.v"])
def test_let_fold_rejects_nonfinite_storage(path, source):
    block, _, norm_groups = _toy_block_and_specs()
    block.half()
    module = block.get_submodule(path)
    name = "weight" if path == "input_layernorm" else "bias"
    original = nn.Parameter(torch.full((8,), source, dtype=torch.float16))
    setattr(module, name, original)
    with pytest.raises(ValueError, match="non-finite"):
        fold_let_scales(
            block,
            norm_groups=norm_groups,
            v_out=("self_attn.v", "self_attn.out"),
            let_scales={path: torch.full((8,), 0.01)},
            include_linear_weights=False,
        )
    assert getattr(module, name) is original


@pytest.mark.parametrize(
    "failure",
    ["norm_weight", "norm_bias", "linear_weight", "v_weight", "v_bias", "out_weight"],
)
def test_let_fold_late_failure_leaves_block_unchanged(failure):
    block, _, norm_groups = _toy_block_and_specs()
    block.half()
    scales = {
        "input_layernorm": torch.full((8,), 2.0),
        "post_attn_layernorm": torch.full((8,), 2.0),
        "self_attn.v": torch.full((8,), 2.0),
    }
    if failure == "norm_weight":
        scales["post_attn_layernorm"].fill_(0.5)
        block.post_attn_layernorm.weight.data.fill_(40000.0)
    elif failure == "norm_bias":
        scales["post_attn_layernorm"].fill_(0.5)
        block.post_attn_layernorm.bias.data.fill_(40000.0)
    elif failure == "linear_weight":
        block.self_attn.k.weight.data.fill_(40000.0)
    elif failure == "v_weight":
        scales["self_attn.v"].fill_(0.5)
        block.self_attn.v.weight.data.fill_(20000.0)
    elif failure == "v_bias":
        scales["self_attn.v"].fill_(0.5)
        block.self_attn.v.bias.data.fill_(40000.0)
    else:
        block.self_attn.out.weight.data.fill_(40000.0)

    before = {
        name: (param, param.detach().clone())
        for name, param in block.named_parameters()
    }
    with pytest.raises(ValueError, match="non-finite"):
        fold_let_scales(
            block,
            norm_groups=norm_groups,
            v_out=("self_attn.v", "self_attn.out"),
            let_scales=scales,
        )
    after = dict(block.named_parameters())
    assert after.keys() == before.keys()
    for name, (original, value) in before.items():
        assert after[name] is original, name
        assert torch.equal(after[name].detach(), value), name


def test_let_fold_retry_after_failure_matches_pristine():
    failing, _, norm_groups = _toy_block_and_specs()
    pristine, _, _ = _toy_block_and_specs()
    for block in (failing, pristine):
        block.half()
        block.post_attn_layernorm.weight.data.fill_(40000.0)

    failing_scales = {
        "input_layernorm": torch.full((8,), 2.0),
        "post_attn_layernorm": torch.full((8,), 0.5),
        "self_attn.v": torch.full((8,), 2.0),
    }
    with pytest.raises(ValueError, match="non-finite"):
        fold_let_scales(
            failing,
            norm_groups=norm_groups,
            v_out=("self_attn.v", "self_attn.out"),
            let_scales=failing_scales,
        )
    for (name_a, param_a), (name_b, param_b) in zip(
        failing.named_parameters(), pristine.named_parameters()
    ):
        assert name_a == name_b
        assert torch.equal(param_a.detach(), param_b.detach()), name_a

    valid_scales = {
        **failing_scales,
        "post_attn_layernorm": torch.full((8,), 1.0),
    }
    for block in (failing, pristine):
        fold_let_scales(
            block,
            norm_groups=norm_groups,
            v_out=("self_attn.v", "self_attn.out"),
            let_scales=valid_scales,
        )
    for (name_a, param_a), (name_b, param_b) in zip(
        failing.named_parameters(), pristine.named_parameters()
    ):
        assert name_a == name_b
        assert torch.equal(param_a.detach(), param_b.detach()), name_a


def test_refine_layer_before_replay_keeps_fold_metadata_on_failure():
    import threading
    from types import SimpleNamespace

    from gptqmodel.looper.omniquant_processor import OmniQuantProcessor

    processor = object.__new__(OmniQuantProcessor)
    processor.qcfg = SimpleNamespace(lpcd=None)
    processor._omni_lock = threading.Lock()
    processor._omni_fold_meta = {}

    block, _, norm_groups = _toy_block_and_specs()
    block.half()
    block.post_attn_layernorm.weight.data.fill_(40000.0)
    failing_scales = {
        "input_layernorm": torch.full((8,), 2.0),
        "post_attn_layernorm": torch.full((8,), 0.5),
    }
    meta = {
        "norm_groups": norm_groups,
        "v_out": ("self_attn.v", "self_attn.out"),
        "let_scales": failing_scales,
        "v_scale_expansion": None,
    }
    processor._omni_fold_meta[id(block)] = meta

    with pytest.raises(ValueError, match="non-finite"):
        processor.refine_layer_before_replay(block, {}, None)
    assert processor._omni_fold_meta.get(id(block)) is meta
    assert torch.equal(
        block.input_layernorm.weight.detach(), torch.ones(8, dtype=torch.float16)
    )
    assert torch.equal(
        block.post_attn_layernorm.weight.detach(),
        torch.full((8,), 40000.0, dtype=torch.float16),
    )

    meta["let_scales"] = {
        **failing_scales,
        "post_attn_layernorm": torch.full((8,), 1.0),
    }
    processor.refine_layer_before_replay(block, {}, None)
    assert id(block) not in processor._omni_fold_meta
    assert torch.equal(
        block.input_layernorm.weight.detach(),
        torch.full((8,), 0.5, dtype=torch.float16),
    )
    assert torch.equal(
        block.post_attn_layernorm.weight.detach(),
        torch.full((8,), 40000.0, dtype=torch.float16),
    )
