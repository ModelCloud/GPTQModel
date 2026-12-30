# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Independent tests for the clean-room FlatQuant solver."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from gptqmodel.quantization import flatquant_codec as codec
from gptqmodel.quantization.flatquant import (
    FlatQuantBlockTrainer,
    FlatQuantError,
    FlatQuantTargetSpec,
    KroneckerTransform,
    cayley_orthogonal,
    factor_dims,
    fake_quant_activation,
    fake_quant_weight,
    kron_right,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _round_even(value: float) -> float:
    return float(round(float(value)))


def test_factor_dims():
    assert factor_dims(16) == (4, 4)
    assert factor_dims(24) == (4, 6)
    assert factor_dims(576) == (24, 24)
    assert factor_dims(4096) == (64, 64)
    assert factor_dims(17) == (1, 17)
    for n in (2, 3, 10, 36, 64, 96, 128, 576):
        r, s = factor_dims(n)
        assert r * s == n
        assert 1 <= r <= s
        best = min(a + n // a for a in range(1, int(n**0.5) + 1) if n % a == 0)
        assert r + s == best
    for bad in (0, -4, True, 2.5):
        with pytest.raises((FlatQuantError, ValueError, TypeError)):
            factor_dims(bad)


@pytest.mark.parametrize("shape", [(5, 6), (2, 3, 6)])
def test_kron_right_matches_explicit_kronecker(shape):
    r, s = 2, 3
    generator = torch.Generator().manual_seed(11)
    left = torch.randn(r, r, generator=generator)
    right = torch.randn(s, s, generator=generator)
    x = torch.randn(shape, generator=generator)
    expected = x.reshape(-1, r * s) @ torch.kron(left, right)
    actual = kron_right(x, left, right)
    assert actual.shape == x.shape
    torch.testing.assert_close(actual.reshape(-1, r * s), expected, rtol=1e-5, atol=1e-5)


def test_kron_right_validation():
    with pytest.raises(FlatQuantError):
        kron_right(torch.ones(2, 6), torch.ones(2, 2), torch.ones(4, 4))
    with pytest.raises(FlatQuantError):
        kron_right(torch.ones(2, 5), torch.ones(2, 2), torch.ones(3, 3))
    with pytest.raises(FlatQuantError):
        kron_right(torch.ones(2, 6), torch.ones(2, 3), torch.ones(3, 3))


def test_cayley_orthogonal_and_identity():
    zero = torch.zeros(4, 4)
    assert torch.equal(cayley_orthogonal(zero), torch.eye(4))
    generator = torch.Generator().manual_seed(5)
    raw = torch.randn(4, 4, generator=generator)
    skew = raw - raw.T
    q = cayley_orthogonal(skew)
    torch.testing.assert_close(q @ q.T, torch.eye(4), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q.T @ q, torch.eye(4), rtol=1e-5, atol=1e-5)
    with pytest.raises(FlatQuantError):
        cayley_orthogonal(torch.ones(4, 4))
    with pytest.raises(FlatQuantError):
        cayley_orthogonal(torch.full((4, 4), float("nan")))


@pytest.mark.parametrize("init", ["identity", "random"])
def test_kronecker_transform_roundtrip_and_fold(init):
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(9, 6, generator=generator)
    weight = torch.randn(4, 6, generator=generator)
    diag = torch.tensor([0.5, 1.0, 1.5, 2.0, 0.75, 1.25])
    transform = KroneckerTransform(2, 3, init=init, diag_init=diag, seed=3)
    restored = transform.inverse_transform(transform.transform(x))
    torch.testing.assert_close(restored, x, rtol=1e-5, atol=1e-5)

    folded = transform.fold_weight(weight)
    torch.testing.assert_close(
        transform.transform(x) @ folded.T,
        x @ weight.T,
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        transform.left_matrix() @ transform.inverse_left_matrix(),
        torch.eye(2),
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        transform.right_matrix() @ transform.inverse_right_matrix(),
        torch.eye(3),
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(transform.diag_scale(), diag, rtol=1e-6, atol=1e-6)
    diag_info = transform.diagnostics()
    assert diag_info["finite"] is True
    assert diag_info["min_sigma"] > 0.0
    assert math.isfinite(diag_info["condition"])
    assert diag_info["condition"] < 1e8


def test_kronecker_transform_explicit_kronecker():
    generator = torch.Generator().manual_seed(13)
    transform = KroneckerTransform(2, 3, init="random", seed=9)
    left = transform.left_matrix()
    right = transform.right_matrix()
    x = torch.randn(4, 6, generator=generator)
    expected = (x * transform.diag_scale()) @ torch.kron(left, right)
    torch.testing.assert_close(transform.transform(x), expected, rtol=1e-5, atol=1e-5)

    weight = torch.randn(5, 6, generator=generator)
    kron = torch.kron(left, right)
    inverse_t = torch.linalg.inv(kron.double()).float().T
    expected_fold = (weight / transform.diag_scale()) @ inverse_t
    torch.testing.assert_close(transform.fold_weight(weight), expected_fold, rtol=1e-4, atol=1e-4)


def test_kronecker_transform_validation_and_errors():
    with pytest.raises(FlatQuantError):
        KroneckerTransform(0, 3)
    with pytest.raises(FlatQuantError):
        KroneckerTransform(2, 3, init="unknown")
    with pytest.raises((FlatQuantError, ValueError)):
        KroneckerTransform(2, 3, diag_init=torch.tensor([1.0, -1.0, 1.0, 1.0, 1.0, 1.0]))
    with pytest.raises((FlatQuantError, ValueError)):
        KroneckerTransform(2, 3, diag_init=torch.ones(5))


def test_fake_quant_weight_clipping_and_grid():
    weight = torch.tensor([[-4.0, -0.5, 1.0, 4.0]], dtype=torch.float32, requires_grad=True)
    unclipped = fake_quant_weight(weight, bits=2, group_size=-1)
    torch.testing.assert_close(unclipped, torch.tensor([[-4.0, 0.0, 0.0, 4.0]]))

    low_logit = torch.zeros(1, 1, requires_grad=True)
    up_logit = torch.zeros(1, 1, requires_grad=True)
    clipped = fake_quant_weight(weight, bits=2, group_size=-1, low_logit=low_logit, up_logit=up_logit)
    torch.testing.assert_close(clipped, torch.tensor([[-2.0, 0.0, 0.0, 2.0]]))
    clipped.sum().backward()
    assert weight.grad is not None and torch.isfinite(weight.grad).all()
    assert low_logit.grad is not None and torch.isfinite(low_logit.grad).all()
    assert up_logit.grad is not None and torch.isfinite(up_logit.grad).all()
    assert torch.count_nonzero(low_logit.grad) + torch.count_nonzero(up_logit.grad) > 0


def test_fake_quant_weight_grouped_and_validation():
    weight = torch.tensor([[-1.5, 0.5, 1.5, -0.5, 0.0, 0.25]], dtype=torch.float32)
    quantized = fake_quant_weight(weight, bits=3, group_size=2)
    expected = []
    for start in (0, 2, 4):
        part = weight[0, start : start + 2]
        peak = float(part.abs().max())
        scale = max(peak, 1e-5) / 3.0
        codes = [min(3, max(-4, _round_even(float(v) / scale))) for v in part]
        expected.extend([scale * c for c in codes])
    torch.testing.assert_close(quantized[0], torch.tensor(expected), rtol=1e-5, atol=1e-5)
    for kwargs in (
        {"bits": 1, "group_size": 2},
        {"bits": 5, "group_size": 2},
        {"bits": 4, "group_size": 0},
        {"bits": 4, "group_size": -2},
    ):
        with pytest.raises((FlatQuantError, ValueError)):
            fake_quant_weight(weight, **kwargs)
    with pytest.raises((FlatQuantError, ValueError)):
        fake_quant_weight(torch.tensor([[float("inf"), 1.0]]), bits=4, group_size=2)
    with pytest.raises((FlatQuantError, ValueError)):
        fake_quant_weight(torch.ones(4), bits=4, group_size=2)
    with pytest.raises((FlatQuantError, ValueError)):
        fake_quant_weight(weight, bits=4, group_size=2, low_logit=torch.zeros(2))


def test_fake_quant_activation_clipping_and_zero_row():
    x = torch.tensor([[-4.0, -0.5, 0.5, 4.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    plain = fake_quant_activation(x, a_bits=4)
    scale = 4.0 / 7.0
    expected_row0 = torch.tensor(
        [
            scale * min(7, max(-8, _round_even(-4.0 / scale))),
            scale * min(7, max(-8, _round_even(-0.5 / scale))),
            scale * min(7, max(-8, _round_even(0.5 / scale))),
            scale * min(7, max(-8, _round_even(4.0 / scale))),
        ]
    )
    torch.testing.assert_close(plain[0], expected_row0, rtol=1e-5, atol=1e-5)
    assert torch.equal(plain[1], torch.zeros(4))

    low_logit = torch.zeros(1, requires_grad=True)
    up_logit = torch.zeros(1, requires_grad=True)
    clipped = fake_quant_activation(x, a_bits=4, low_logit=low_logit, up_logit=up_logit)
    scale_clipped = 2.0 / 7.0
    expected_clipped = torch.tensor(
        [
            scale_clipped * -8,
            scale_clipped * _round_even(-0.5 / scale_clipped),
            scale_clipped * _round_even(0.5 / scale_clipped),
            scale_clipped * 7,
        ]
    )
    torch.testing.assert_close(clipped[0], expected_clipped, rtol=1e-5, atol=1e-5)
    clipped.sum().backward()
    assert low_logit.grad is not None and torch.isfinite(low_logit.grad).all()
    assert up_logit.grad is not None and torch.isfinite(up_logit.grad).all()

    assert torch.equal(fake_quant_activation(x, a_bits=16), x)
    for bad in (1, 5, 32, True):
        with pytest.raises((FlatQuantError, ValueError)):
            fake_quant_activation(x, a_bits=bad)
    with pytest.raises((FlatQuantError, ValueError)):
        fake_quant_activation(torch.tensor([[float("nan")]]), a_bits=4)


def test_trainer_shared_transform_and_clip_independence():
    torch.manual_seed(0)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(8, 8, bias=False)
            self.k = nn.Linear(8, 8, bias=False)
            self.o = nn.Linear(8, 8, bias=False)
            self.gate = nn.Linear(8, 8, bias=False)
            self.up = nn.Linear(8, 8, bias=False)
            self.down = nn.Linear(8, 8, bias=False)

        def forward(self, x):
            return self.down(torch.nn.functional.silu(self.gate(self.o(self.q(x)))) * self.up(self.o(self.k(x))))

    block = Block()
    specs = [
        FlatQuantTargetSpec("q", bits=4, a_bits=4, group_size=-1, transform_group="attn"),
        FlatQuantTargetSpec("k", bits=4, a_bits=4, group_size=-1, transform_group="attn"),
        FlatQuantTargetSpec("o", bits=4, a_bits=4, group_size=-1),
        FlatQuantTargetSpec("gate", bits=4, a_bits=4, group_size=-1, transform_group="mlp"),
        FlatQuantTargetSpec("up", bits=4, a_bits=4, group_size=-1, transform_group="mlp"),
        FlatQuantTargetSpec("down", bits=4, a_bits=4, group_size=-1),
    ]
    trainer = FlatQuantBlockTrainer(block, specs, seed=0)
    generator = torch.Generator().manual_seed(2)
    inputs = [torch.randn(4, 8, generator=generator) for _ in range(3)]
    targets = [block(x).detach() for x in inputs]
    results = trainer.train(
        inputs=[[x] for x in inputs],
        targets=targets,
        epochs=3,
        lr=1e-2,
        clip_lr=1e-2,
        micro_batch=2,
    )
    assert set(results) == {spec.name for spec in specs}
    assert torch.equal(results["q"].left, results["k"].left)
    assert torch.equal(results["q"].right, results["k"].right)
    assert torch.equal(results["q"].diag, results["k"].diag)
    assert torch.equal(results["gate"].left, results["up"].left)
    assert not torch.equal(results["q"].left, results["gate"].left)
    assert results["q"].codes.dtype == torch.uint8
    assert results["q"].scales.dtype == torch.float16
    assert results["q"].act_clip.shape == (2,)
    assert torch.isfinite(results["q"].transformed_weight).all()
    for name, result in results.items():
        decoded = codec.decode_weight(
            result.codes,
            result.scales,
            in_features=8,
            group_size=-1,
            bits=4,
        )
        assert decoded.shape == (8, 8)
        assert torch.isfinite(decoded).all()
        assert result.stats["loss"] >= 0.0


def test_trainer_rejects_bad_specs_and_inputs():
    block = nn.Sequential(nn.Linear(8, 8, bias=False))
    with pytest.raises((FlatQuantError, ValueError)):
        FlatQuantBlockTrainer(
            block,
            [FlatQuantTargetSpec("missing", bits=4, a_bits=4, group_size=-1)],
        )
    with pytest.raises((FlatQuantError, ValueError, AttributeError)):
        FlatQuantBlockTrainer(
            block,
            [FlatQuantTargetSpec("0", bits=5, a_bits=4, group_size=-1)],
        )

    class Two(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(8, 8)
            self.b = nn.Linear(8, 8)

        def forward(self, x):
            return self.a(x) + self.b(x)

    block2 = Two()
    trainer = FlatQuantBlockTrainer(
        block2,
        [
            FlatQuantTargetSpec("a", bits=4, a_bits=4, group_size=-1),
            FlatQuantTargetSpec("b", bits=4, a_bits=4, group_size=-1),
        ],
    )
    with pytest.raises((FlatQuantError, ValueError)):
        trainer.train(inputs=[], targets=[], epochs=0)
    with pytest.raises((FlatQuantError, ValueError)):
        trainer.train(inputs=[[torch.ones(2, 8)]], targets=[], epochs=0)
    with pytest.raises((FlatQuantError, ValueError)):
        trainer.train(inputs=[[torch.ones(2, 8)]], targets=[torch.ones(2, 8)], epochs=-1)


def test_trainer_generalizes_over_rtn():
    """A single projection's learned transform reduces held-out output error."""

    generator = torch.Generator().manual_seed(17)
    weight = torch.randn(32, 32, generator=generator, dtype=torch.float64)
    train_x = torch.randn(96, 32, generator=generator, dtype=torch.float64)
    hold_x = torch.randn(96, 32, generator=generator, dtype=torch.float64)
    for x in (train_x, hold_x):
        x[:, 0] *= 8.0
        x[:, 1] = x[:, 2]
        x[:, 31] = 0.0

    class One(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(32, 32, bias=False)

        def forward(self, x):
            return self.proj(x)

    block = One()
    with torch.no_grad():
        block.proj.weight.copy_(weight.float())

    rtn_w = fake_quant_weight(block.proj.weight, bits=4, group_size=-1).double()
    rtn_hold = fake_quant_activation(hold_x, a_bits=4).double()
    dense_hold = hold_x @ weight.T
    rtn_error = float(((rtn_hold @ rtn_w.T - dense_hold) ** 2).sum())

    trainer = FlatQuantBlockTrainer(
        block,
        [FlatQuantTargetSpec("proj", bits=4, a_bits=4, group_size=-1)],
        seed=0,
        clip_init_logit=4.0,
    )
    targets = [block(x.float()).detach() for x in train_x]
    results = trainer.train(
        inputs=[[x.float()] for x in train_x],
        targets=targets,
        epochs=12,
        lr=1e-2,
        clip_lr=1e-2,
        micro_batch=8,
    )
    result = results["proj"]
    decoded = codec.decode_weight(result.codes, result.scales, in_features=32, group_size=-1, bits=4).double()
    x_scaled = hold_x * result.diag.double()
    transformed_x = kron_right(x_scaled, result.left.double(), result.right.double())
    factor = result.act_clip.double().clamp(1e-6, 1.0 - 1e-6)
    logits = torch.log(factor / (1.0 - factor)).reshape(2, 1)
    act = fake_quant_activation(
        transformed_x,
        a_bits=4,
        low_logit=logits[0],
        up_logit=logits[1],
    )
    trained_error = float(((act @ decoded.T - dense_hold) ** 2).sum())
    assert trained_error < rtn_error, (trained_error, rtn_error)


@pytest.mark.parametrize("device", DEVICES)
def test_weight_clipping_agrees_with_packed_student_on_one_sided_rows(device):
    block = nn.Sequential(nn.Linear(2, 3, bias=False)).to(device)
    weight = torch.tensor([[-3.0, -2.0], [2.0, 3.0], [-3.0, 4.0]], device=device)
    with torch.no_grad():
        block[0].weight.copy_(weight)
    trainer = FlatQuantBlockTrainer(
        block,
        [FlatQuantTargetSpec("0", bits=2, a_bits=16, group_size=-1)],
        transform_init="identity",
        clip_init_logit=0.0,
    )
    with torch.no_grad():
        trainer.working_block[0].w_low[0] = math.log(1 / 3)
        trainer.working_block[0].w_up[1] = math.log(1 / 3)
        x = torch.eye(2, device=device)
        result = trainer.train(inputs=[[x]], targets=[block(x)], epochs=0)["0"]
        student = trainer.working_block(x)
    # Clip toward zero. The independent rows use exactly representable
    # 2-bit grid steps (0.75, 0.75, 2.0) after clipping.
    expected = torch.tensor([[-0.75, -0.75], [0.75, 0.75], [-2.0, 2.0]], device=device)
    decoded = codec.decode_weight(result.codes, result.scales, in_features=2, group_size=-1, bits=2)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
    torch.testing.assert_close(student, expected.T, rtol=0, atol=0)


def test_flatquant_rejects_factor_that_becomes_singular_in_storage():
    block = nn.Sequential(nn.Linear(4, 1, bias=False))
    with torch.no_grad():
        block[0].weight.fill_(0.125)
    trainer = FlatQuantBlockTrainer(
        block,
        [FlatQuantTargetSpec("0", bits=4, a_bits=16, group_size=-1)],
        transform_init="identity",
        lwc=False,
    )
    transform = trainer.working_block[0].transform
    with torch.no_grad():
        transform.raw_u_left[0, 1] = math.tan(math.pi / 8)
        transform.raw_v_left.copy_(transform.raw_u_left)
        transform.log_sigma_left[1] = math.log(1e-5)
        left = transform.left_matrix()
        assert torch.linalg.det(left) > 0
        assert torch.linalg.det(left.half().float()) == 0
        x = torch.eye(4)
        target = block(x)
    with pytest.raises(FlatQuantError, match="left factor.*singular.*FP16"):
        trainer.train(inputs=[[x]], targets=[target], epochs=0)


def test_flatquant_folds_against_stored_channel_scaling():
    block = nn.Sequential(nn.Linear(2, 1, bias=False))
    with torch.no_grad():
        block[0].weight.copy_(torch.tensor([[6e-5, -6e-5]]))
    trainer = FlatQuantBlockTrainer(
        block,
        [FlatQuantTargetSpec("0", bits=8, a_bits=16, group_size=-1)],
        transform_init="identity",
        lwc=False,
    )
    with torch.no_grad():
        trainer.working_block[0].transform.log_diag.fill_(math.log(2e-7))
        x = torch.eye(2)
        result = trainer.train(inputs=[[x]], targets=[block(x)], epochs=0)["0"]
        decoded = codec.decode_weight(result.codes, result.scales, in_features=2, group_size=-1, bits=8)
        native_weight = decoded.double() * result.diag.half().double()
    torch.testing.assert_close(native_weight, block[0].weight.double(), rtol=5e-4, atol=0)
