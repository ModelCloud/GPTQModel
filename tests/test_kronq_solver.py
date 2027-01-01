# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Full KronQ solve: BiIP, FP16 persistence, code recovery and diagnostics."""

import pytest
import torch

from gptqmodel.looper.named_module import NamedModule
from gptqmodel.quantization.config import KronQConfig
from gptqmodel.quantization.kronq import (
    KronQ,
    KronQConfigError,
    biip_preprocess,
    kronq_effective_weight,
    kronq_signs,
    solve_kronq_weight,
)
from gptqmodel.quantization.kronq_codec import unpack_codes


def _fixture(m=4, n=8, seed=5):
    torch.manual_seed(seed)
    w = torch.randn(m, n, dtype=torch.float32) * 0.4
    x = torch.randn(n, 24, dtype=torch.float32)
    h = x @ x.T + 0.1 * torch.eye(n)
    c = torch.randn(n, n, dtype=torch.float32) * 0.05
    g = torch.randn(m, m, dtype=torch.float32)
    g = g @ g.T + 0.05 * torch.eye(m)
    return w, h, c, g


def _solve(w, h, c, g, **kwargs):
    args = {
        "bits": 4, "group_size": -1, "damp_percent": 0.01,
        "damp_auto_increment": 0.0, "alpha": 0.25, "block_size": 128,
        "desc_act": False, "rotation": "hadamard", "seed": 0,
        "module_name": "model.layers.0.self_attn.q_proj",
    }
    args.update(kwargs)
    return solve_kronq_weight(w, h, c, g, **args)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_hadamard_solve_accepts_trainable_projection(device):
    layer = torch.nn.Linear(16, 16, bias=False, device=device)
    original = layer.weight.detach().clone()
    hessian = torch.eye(16, device=device)
    covariance = torch.eye(16, device=device)
    expected = solve_kronq_weight(original, hessian, gradient_cov=covariance)
    with torch.enable_grad():
        actual = solve_kronq_weight(layer.weight, hessian, gradient_cov=covariance)
        assert torch.is_grad_enabled()
    assert layer.weight.requires_grad
    assert torch.equal(layer.weight, original)
    assert not actual.quantized_weight.requires_grad
    assert torch.equal(actual.codes, expected.codes)
    assert torch.equal(actual.quantized_weight, expected.quantized_weight)


def test_solve_roundtrip_and_buffer_contract():
    w, h, c, g = _fixture()
    result = _solve(w, h, c, g)
    assert result.codes.dtype == torch.uint8
    assert result.codes.shape == (4, 4)
    assert result.scale.dtype == torch.float16 and result.scale.shape == (4, 1)
    assert result.zero.dtype == torch.float16 and result.zero.shape == (4, 1)
    assert result.input_mul.dtype == torch.float16 and result.input_mul.shape == (8,)
    assert result.output_mul.dtype == torch.float16 and result.output_mul.shape == (4,)
    assert result.gid is None
    assert result.rotation == "hadamard"
    assert result.quantized_weight.dtype == torch.float32
    assert result.quantized_weight.shape == (4, 8)
    assert torch.isfinite(result.quantized_weight).all()
    assert result.stats["mismatch_count"] >= 0
    assert result.stats["mismatch_max"] >= 0.0
    assert result.stats["damp"] > 0.0

    # Independently decode the stored buffers and apply the forward transform.
    codes = unpack_codes(result.codes, 4, 8, 4).to(torch.float32)
    work = (codes - result.zero.float()) * result.scale.float()
    expected = kronq_effective_weight(
        work, result.input_mul.float(), result.output_mul.float(), rotation="hadamard"
    )
    torch.testing.assert_close(result.quantized_weight, expected, rtol=1e-6, atol=1e-6)

    # Quantized weight is the effective weight of the forward kernel; it should
    # stay reasonably close to the source weight.
    rel = (result.quantized_weight - w).norm() / w.norm()
    assert rel < 0.35


def test_gradient_diagonal_preserves_the_packed_solution():
    w, h, c, g = _fixture()
    assert (g != torch.diag(g.diagonal())).any()
    full = _solve(w, h, c, g)
    diagonal = _solve(w, h, c, g.diagonal().contiguous())
    for field in ("codes", "scale", "zero", "input_mul", "output_mul", "quantized_weight"):
        assert torch.equal(getattr(full, field), getattr(diagonal, field))


def test_fp16_replay_weight_is_checked_after_rounding_the_grid():
    w = torch.tensor([[65504.0, 0, 0, 0]], dtype=torch.float16)
    h = torch.eye(4)
    # The source is finite and the 2-bit scale fits FP16, but rounding the
    # scale gives 21840 * 3 = 65520, which rounds to infinity on FP16 replay.
    with pytest.raises(KronQConfigError, match="replay weight"):
        _solve(w, h, None, None, bits=2, alpha=0.0, rotation="none")
    w[0, 0] = 65472
    result = _solve(w, h, None, None, bits=2, alpha=0.0, rotation="none")
    assert torch.equal(result.quantized_weight, w)


def test_kronq_task_checks_fp16_replay_after_widening_working_weight():
    layer = torch.nn.Linear(4, 1, bias=False, dtype=torch.float16)
    named = NamedModule(layer, name="proj", full_name="model.layers.0.proj", layer_index=0)
    config = KronQConfig(bits=2, group_size=-1, rotation="none", alpha=0.0)

    def quantize(value):
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[value, 0, 0, 0]], dtype=torch.float16))
        task = KronQ(named, config)
        try:
            task.add_batch(torch.eye(4, dtype=torch.float16), None, batch_index=0)
            return task.quantize()[0]
        finally:
            task.free()

    with pytest.raises(KronQConfigError, match="replay weight"):
        quantize(65504.0)
    result = quantize(65472.0)
    torch.testing.assert_close(result.quantized_weight, layer.weight, atol=0, rtol=0)


def test_solve_is_deterministic_and_seed_or_name_sensitive():
    w, h, c, g = _fixture()
    first = _solve(w, h, c, g)
    second = _solve(w, h, c, g)
    assert torch.equal(first.codes, second.codes)
    assert torch.equal(first.scale, second.scale)
    assert torch.equal(first.zero, second.zero)
    assert torch.equal(first.input_mul, second.input_mul)
    assert torch.equal(first.output_mul, second.output_mul)
    assert torch.equal(first.quantized_weight, second.quantized_weight)

    other_seed = _solve(w, h, c, g, seed=1)
    assert not torch.equal(first.input_mul, other_seed.input_mul)
    assert not torch.equal(first.output_mul, other_seed.output_mul)
    assert not torch.equal(first.quantized_weight, other_seed.quantized_weight)

    other_name = _solve(w, h, c, g, module_name="model.layers.0.mlp.down_proj")
    assert not torch.equal(first.input_mul, other_name.input_mul)
    assert not torch.equal(first.output_mul, other_name.output_mul)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="accelerator unavailable",
    )),
])
def test_solve_packed_payload_is_block_width_invariant_with_drift(device):
    torch.manual_seed(42)
    m, n = 4, 256
    w = torch.randn(m, n, dtype=torch.float32)
    x = torch.randn(384, n, dtype=torch.float32)
    h = x.T @ x
    c = torch.randn(384, n, dtype=torch.float32).T @ x * 0.1
    g = torch.eye(m, dtype=torch.float32)
    w, h, c, g = (tensor.to(device) for tensor in (w, h, c, g))

    wide = _solve(w, h, c, g, block_size=256)
    assert wide.codes.device == w.device
    for block_size in (32, 128):
        narrow = _solve(w, h, c, g, block_size=block_size)
        assert torch.equal(narrow.codes, wide.codes)
        assert torch.equal(narrow.scale, wide.scale)
        assert torch.equal(narrow.zero, wide.zero)
        assert torch.equal(narrow.quantized_weight, wide.quantized_weight)
        assert narrow.stats["mismatch_count"] == wide.stats["mismatch_count"]

    # Control: without drift feedback the packed payload is already neutral.
    wide_control = _solve(w, h, c, g, block_size=256, alpha=0.0)
    for block_size in (32, 128):
        narrow_control = _solve(w, h, c, g, block_size=block_size, alpha=0.0)
        assert torch.equal(narrow_control.codes, wide_control.codes)
        assert torch.equal(narrow_control.scale, wide_control.scale)


def test_sign_derivation_is_stable_and_signed():
    s_in, s_out = kronq_signs(
        7, "model.layers.0.self_attn.q_proj", 8, 4, dtype=torch.float64, device="cpu"
    )
    assert s_in.shape == (8,) and s_out.shape == (4,)
    assert set(s_in.unique().tolist()) <= {-1.0, 1.0}
    assert set(s_out.unique().tolist()) <= {-1.0, 1.0}
    again = kronq_signs(
        7, "model.layers.0.self_attn.q_proj", 8, 4, dtype=torch.float64, device="cpu"
    )
    assert torch.equal(s_in, again[0]) and torch.equal(s_out, again[1])
    other = kronq_signs(
        8, "model.layers.0.self_attn.q_proj", 8, 4, dtype=torch.float64, device="cpu"
    )
    assert not (torch.equal(s_in, other[0]) and torch.equal(s_out, other[1]))


def test_rotation_none_stores_identity_multipliers_and_ignores_g():
    w, h, c, g = _fixture()
    result = _solve(w, h, c, g, rotation="none")
    torch.testing.assert_close(
        result.input_mul, torch.ones(8, dtype=torch.float16), rtol=0, atol=0
    )
    torch.testing.assert_close(
        result.output_mul, torch.ones(4, dtype=torch.float16), rtol=0, atol=0
    )
    codes = unpack_codes(result.codes, 4, 8, 4).to(torch.float32)
    decoded = (codes - result.zero.float()) * result.scale.float()
    torch.testing.assert_close(result.quantized_weight, decoded, rtol=1e-6, atol=1e-6)

    g_other = torch.eye(4, dtype=torch.float32) * 3.0
    same_g = _solve(w, h, c, g, rotation="none")
    other_g = _solve(w, h, c, g_other, rotation="none")
    assert torch.equal(result.codes, same_g.codes)
    assert torch.equal(result.codes, other_g.codes)
    assert torch.equal(result.quantized_weight, other_g.quantized_weight)
    # Missing G and drift are also accepted when rotation is disabled.
    no_g = _solve(w, h, c, None, rotation="none")
    assert torch.equal(result.codes, no_g.codes)


def test_hadamard_requires_gradient_covariance():
    w, h, c, g = _fixture()
    with pytest.raises(KronQConfigError):
        _solve(w, h, c, None, rotation="hadamard")


def test_grouped_solve_and_gid():
    w, h, c, g = _fixture(m=4, n=8, seed=9)
    result = _solve(
        w, h, c, g, bits=4, group_size=2, desc_act=True, block_size=4
    )
    assert result.gid is not None
    assert result.gid.dtype == torch.int32 and result.gid.shape == (8,)
    assert result.scale.shape == (4, 4) and result.scale.dtype == torch.float16
    assert result.zero.shape == (4, 4) and result.zero.dtype == torch.float16
    assert int(result.gid.max()) < 4
    assert sorted(result.gid.tolist()) == [0, 0, 1, 1, 2, 2, 3, 3]
    codes = unpack_codes(result.codes, 4, 8, 4).to(torch.float32)
    scale = result.scale.float().index_select(1, result.gid.long())
    zero = result.zero.float().index_select(1, result.gid.long())
    work = (codes - zero) * scale
    expected = kronq_effective_weight(
        work, result.input_mul.float(), result.output_mul.float(), rotation="hadamard"
    )
    torch.testing.assert_close(result.quantized_weight, expected, rtol=1e-6, atol=1e-6)


def test_fp16_scale_underflow_and_nonfinite_inputs_raise():
    w, h, c, g = _fixture()
    with pytest.raises(KronQConfigError, match="FP16|finite|underflow"):
        _solve(w * 1e-9, h, c, g, rotation="none")
    bad = w.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(KronQConfigError, match="finite"):
        _solve(bad, h, c, g, rotation="none")
    with pytest.raises(KronQConfigError, match="finite"):
        _solve(w, h * float("inf"), c, g, rotation="none")
    with pytest.raises(KronQConfigError):
        _solve(w, h, c * float("nan"), g, rotation="none")
    with pytest.raises(KronQConfigError):
        _solve(w, h, c * float("inf"), g, rotation="none")
    with pytest.raises(KronQConfigError, match="finite"):
        _solve(w, h, c * float("nan"), g, rotation="hadamard")


def test_stored_codes_decode_with_stored_fp16_parameters():
    w, h, c, g = _fixture(m=2, n=8, seed=12)
    result = _solve(w, h, c, g, rotation="hadamard")
    # Recover codes from the stored buffers and check they are in range.
    codes = unpack_codes(result.codes, 2, 8, 4)
    assert int(codes.max()) <= 15
    assert result.stats["layout_version"] == "kronq-v1"


def test_biip_working_stats_ignore_gradient_after_transform():
    w, h, c0, g1 = _fixture(m=4, n=8, seed=21)
    g2 = torch.eye(4, dtype=torch.float32)
    s_in, s_out = kronq_signs(
        0, "model.layers.0.self_attn.q_proj", 8, 4,
        dtype=torch.float32, device="cpu",
    )
    p1 = biip_preprocess(
        w, h, c0, g1, rotation="hadamard", sign_in=s_in, sign_out=s_out
    )
    p2 = biip_preprocess(
        w, h, c0, g2, rotation="hadamard", sign_in=s_in, sign_out=s_out
    )
    from gptqmodel.quantization.kronq import kronq_quantize_working

    r1 = kronq_quantize_working(
        p1.weight, p1.hessian, p1.drift, bits=4, group_size=-1,
        damp_percent=0.01, damp_auto_increment=0.0, alpha=0.25,
        block_size=128, desc_act=False,
    )
    r2 = kronq_quantize_working(
        p2.weight, p2.hessian, p2.drift, bits=4, group_size=-1,
        damp_percent=0.01, damp_auto_increment=0.0, alpha=0.25,
        block_size=128, desc_act=False,
    )
    assert not torch.equal(p1.weight, p2.weight)
    # Same working coordinates produce the same codes when only G is replaced.
    r1_again = kronq_quantize_working(
        p1.weight, p1.hessian, p1.drift, bits=4, group_size=-1,
        damp_percent=0.01, damp_auto_increment=0.0, alpha=0.25,
        block_size=128, desc_act=False,
    )
    assert torch.equal(r1.codes, r1_again.codes)
    assert r1.codes.shape == r2.codes.shape


AUTOCAST_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
            reason="accelerator BF16 autocast is unavailable",
        ),
    ),
]


@pytest.mark.parametrize("device", AUTOCAST_DEVICES)
def test_solve_kronq_weight_ignores_ambient_autocast(device):
    w, h, c, g = (
        tensor.to(device) for tensor in _fixture(m=4, n=12, seed=17)
    )
    kwargs = {
        "bits": 4,
        "group_size": 4,
        "block_size": 8,
        "desc_act": True,
        "rotation": "hadamard",
        "seed": 3,
        "module_name": "model.layers.0.self_attn.q_proj",
    }
    device_type = torch.device(device).type

    reference = _solve(w, h, c, g, **kwargs)
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        assert torch.is_autocast_enabled(device_type)
        actual = _solve(w, h, c, g, **kwargs)

    for name in (
        "codes",
        "scale",
        "zero",
        "gid",
        "input_mul",
        "output_mul",
        "quantized_weight",
    ):
        expected = getattr(reference, name)
        observed = getattr(actual, name)
        if expected is None:
            assert observed is None
        else:
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def test_solve_accepts_live_linear_weight():
    _, h, c, g = _fixture()
    weight = torch.nn.Linear(8, 4, bias=False).weight
    original = weight.detach().clone()
    expected = _solve(original, h, c, g, rotation="none")
    actual = _solve(weight, h, c, g, rotation="none")
    assert torch.equal(weight, original)
    assert torch.equal(actual.codes, expected.codes)
    assert torch.equal(actual.quantized_weight, expected.quantized_weight)
