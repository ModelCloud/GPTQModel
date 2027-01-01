# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn

from gptqmodel import GPTQConfig, IterativeGPTQConfig, OffloadConfig
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT, GPTQ
from gptqmodel.quantization import iterative_gptq as iq
from gptqmodel.quantization.iterative_gptq import (
    IterativeGPTQ,
    _export_grid,
    _fit_scales,
    _reencode,
    _refine_rows,
)
from gptqmodel.utils.load_policy import PlacementConfig


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("method", ["pack_block", "pack_original"])
def test_mirror_keeps_every_code_and_both_endpoints(bits, method):
    midpoint = 1 << (bits - 1)
    codes = (torch.arange(256) % (2 * midpoint) - midpoint).reshape(1, 2, 128).expand(32, -1, -1)
    signed = torch.tensor([[-0.125, 0.25], [0.125, -0.25]]).repeat(16, 1)
    expected = (signed.double().unsqueeze(2) * codes).flatten(1)
    weight, scales, zeros = _export_grid(codes, signed, midpoint)
    assert torch.equal(weight, expected)
    assert torch.equal(zeros, torch.where(signed < 0, midpoint - 1, midpoint))
    layer = nn.Linear(256, 32, bias=False)
    layer.weight.data.copy_(weight)
    packed = TorchLinear(
        bits=bits, group_size=128, desc_act=False, sym=False, in_features=256, out_features=32,
        bias=False, register_buffers=False, format=FORMAT.GPTQ_V2, name="proj",
    )
    idx = torch.arange(256, dtype=torch.int32) // 128
    kwargs = {"workers": 1} if method == "pack_block" else {}
    getattr(packed, method)(layer, scales, zeros, idx, **kwargs)
    packed.post_init()
    assert torch.equal(packed.unpack_zero_points().T, zeros)
    assert torch.equal(packed.dequantize_weight(dtype=torch.float32).T, expected)


def test_correlated_fit_matches_projected_least_squares():
    rng = torch.Generator().manual_seed(27)
    x = torch.randn(513, 256, dtype=torch.double, generator=rng)
    x[:, 128:] += x[:, :128] * 0.8
    codes = torch.ones(2, 2, 128, dtype=torch.int8)
    # A negative least-squares coefficient, a silent group, and a nonzero cross term.
    codes[1, 1] = 0
    weight = torch.randn(2, 256, dtype=torch.double, generator=rng)
    weight[0, :128] -= 1
    gram = x.T @ x / len(x)
    previous = torch.full((2, 2), 0.25)
    actual = _fit_scales(codes, previous, gram, weight @ gram, 4)
    design = x.view(len(x), 2, 128).sum(2)
    expected = torch.linalg.lstsq(design, x @ weight[0]).solution
    assert actual[0, 0] < 0 and actual[1, 1] == previous[1, 1]
    assert torch.equal(actual[0], expected.half().float())


def test_singular_and_box_constrained_fits():
    codes = torch.ones(2, 2, 128)
    gram = torch.ones(256, 256, dtype=torch.double)
    weights = torch.tensor([[1.0], [1e6]], dtype=torch.double).expand(2, 256)
    actual = _fit_scales(codes, torch.ones(2, 2), gram, weights @ gram, 8)
    assert actual[0].sum() == 2
    assert actual[1].tolist() == [8188, 8188]


@pytest.mark.parametrize("groups,rows", [(8, 19), (9, 19), (10, 19), (17, 1001)])
def test_eager_fit_scales_row_chunks_match_direct_system(groups, rows):
    size = 128
    d = groups * size
    generator = torch.Generator().manual_seed(41 + groups)
    gram = torch.randn(d, d, generator=generator, dtype=torch.double)
    gram = (gram + gram.T) / 2 + d * 0.1 * torch.eye(d, dtype=torch.double)
    codes = torch.randint(-8, 8, (rows, groups, size), generator=generator, dtype=torch.int8)
    codes[3, groups - 1] = 0  # Dead group at the chunk boundary.
    previous = torch.ones(rows, groups, dtype=torch.double)
    weight_gram = torch.randn(rows, d, generator=generator, dtype=torch.double)
    basis = codes.double()
    # Direct pairwise blocks are the independent FP64 oracle. CPU BLAS may
    # round the last bit differently when the width is one block versus the
    # full row, so keep the normalized matrix tolerance for this reference.
    expected_system = torch.empty(rows, groups, groups, dtype=torch.double)
    for i in range(groups):
        for j in range(i, groups):
            block = gram[i * size:(i + 1) * size, j * size:(j + 1) * size]
            values = ((basis[:, i] @ block) * basis[:, j]).sum(-1)
            expected_system[:, i, j] = values
            expected_system[:, j, i] = values
    # The legacy full-row projection is the exact bitwise reference for the
    # row-chunked production path.
    exact_system = torch.empty_like(expected_system)
    for i in range(groups):
        block = gram[i * size:(i + 1) * size]
        projected = (basis[:, i] @ block[:, i * size:]).view(rows, groups - i, size)
        values = projected.mul_(basis[:, i:]).sum(-1)
        exact_system[:, i, i:] = values
        exact_system[:, i:, i] = values
    expected_rhs = (basis * weight_gram.view_as(basis)).sum(-1)
    dead = exact_system.diagonal(dim1=1, dim2=2) == 0
    exact_system.masked_fill_(dead.unsqueeze(1) | dead.unsqueeze(2), 0)
    exact_system.diagonal(dim1=1, dim2=2).masked_fill_(dead, 1)
    expected_system.masked_fill_(dead.unsqueeze(1) | dead.unsqueeze(2), 0)
    expected_system.diagonal(dim1=1, dim2=2).masked_fill_(dead, 1)
    expected_rhs = torch.where(dead, previous, expected_rhs)

    fit, system, rhs, dead_groups = _fit_scales(
        codes, previous, gram, weight_gram, 8, return_system=True
    )
    scale = expected_system.abs().max()
    assert (system - exact_system).abs().max() <= 1e-6 * scale
    assert (system - expected_system).abs().max() <= 1e-6 * scale
    assert torch.equal(rhs, expected_rhs)
    assert torch.equal(dead_groups, dead.any(1))
    assert fit.shape == (rows, groups) and torch.isfinite(fit).all()


@pytest.mark.parametrize("rows", [0, 1, 1023, 1024, 1025, 2048])
def test_row_loss_chunks_match_direct_reference(rows):
    cols = 2048
    generator = torch.Generator().manual_seed(7 + rows)
    gram = torch.randn(cols, cols, generator=generator, dtype=torch.double)
    gram = (gram + gram.T) / 2 + cols * 0.1 * torch.eye(cols, dtype=torch.double) if rows else torch.eye(cols, dtype=torch.double) * 2
    weight = torch.randn(rows, cols, generator=generator, dtype=torch.float32)
    codes = torch.randint(-8, 8, (rows, cols // 128, 128), generator=generator, dtype=torch.int8)
    scales = torch.rand(rows, cols // 128, generator=generator, dtype=torch.float32) + 0.25
    error = (codes * scales.unsqueeze(-1)).flatten(1).double()
    error.sub_(weight)
    expected = (error @ gram).mul_(error).sum(1)
    actual = iq._row_loss(weight, gram, codes, scales)
    assert actual.shape == (rows,)
    if rows:
        scale = expected.abs().max().item()
        assert (actual - expected).abs().max() <= 1e-6 * max(scale, 1.0)


@pytest.mark.parametrize("bits", [3, 4])
def test_reencode_reflected_grid_group_order_and_ties(bits):
    z = 1 << (bits - 1)
    cfg = GPTQConfig(bits=bits, group_size=128, iterative=True)
    s = torch.tensor([[-0.5, 0.125], [0.25, -0.25]])
    w = torch.linspace(-3, 3, 256).repeat(2, 1)
    midpoint = torch.tensor(0.25)
    w[:, :3] = torch.stack([midpoint.nextafter(torch.tensor(0.)), midpoint, midpoint.nextafter(torch.tensor(1.))])
    h = torch.diag(torch.tensor([1., 2.]).repeat_interleave(128))
    factors = {}
    for source in [w, -w]:
        actual = _reencode(source, h, s, cfg, 256, factors)
        expected = (source.view(2, 2, 128).double() / s.unsqueeze(-1)).round().clamp(-z, z - 1)
        assert torch.equal(actual, expected)
    assert len(factors) == 1


@pytest.mark.parametrize("one_ulp_lower", [False, True])
def test_rounded_tie_rejected_and_negative_step_accepted(monkeypatch, one_ulp_lower):
    score = iq._row_loss
    calls = 0

    def observed(*args):
        nonlocal calls
        loss = score(*args)
        calls += 1
        if one_ulp_lower and calls == 2:
            loss[1] = torch.nextafter(loss[1], torch.zeros_like(loss[1]))
        return loss

    monkeypatch.setattr(iq, "_row_loss", observed)
    cfg = GPTQConfig(bits=3, group_size=128, iterative=IterativeGPTQConfig(1))
    initial = torch.ones(2, 128)
    initial[0, 0] = -4
    weight = initial * torch.tensor([[-0.5], [1.0001]])
    stats = {"tried": [], "accepted": []}
    out, steps, zeros, _ = _refine_rows(
        weight, torch.eye(128) * 2, torch.eye(128, dtype=torch.double),
        initial, torch.ones(2, 1), cfg, 128, {}, stats,
    )
    assert stats == {"tried": [2], "accepted": [1]}
    assert calls == 2
    assert torch.equal(out[0], weight[0]) and torch.equal(out[1], initial[1])
    assert steps[:, 0].tolist() == [0.5, 1.0]
    assert zeros[:, 0].tolist() == [3, 4]


def _solve(layer, x, bits, option):
    cfg = GPTQConfig(bits=bits, group_size=128, iterative=option, offload=OffloadConfig(enabled=False))
    task = (IterativeGPTQ if option else GPTQ)(layer, cfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(x, layer(x))
    result = task.quantize()
    assert task.take_replay_pack().replay is result[0]
    return result, getattr(task, "iterative_gptq_diagnostics", None)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mode", ["mirror", "symmetric"])
def test_refinement_retries_only_uncommitted_rows(monkeypatch, device, mode):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    gen = torch.Generator().manual_seed(17)
    x = torch.randn(384, 256, generator=gen)
    x[:, 128:] += x[:, :128] * 0.25
    x = x.to(device)
    layer = nn.Linear(256, 320, bias=False, device=device)
    layer.weight.data.copy_(torch.randn(320, 256, generator=gen) / 16)
    source = layer.weight.detach().clone()
    option = IterativeGPTQConfig(max_rounds=3, mode=mode)
    refine = iq._refine_rows
    batches = []
    failure = None

    def observed(w, *args):
        batches.append(len(w))
        result = refine(w, *args)
        if failure and len(batches) == 2:
            # The solver already mutated its row diagnostics. Nothing from
            # this batch should be committed twice.
            raise failure("injected failure after refinement")
        return result

    monkeypatch.setattr(iq, "_refine_rows", observed)
    # Expose a synthetic device budget on CPU as well, without mocking Torch.
    monkeypatch.setattr(iq, "_cuda_workspace_bytes", lambda device: 1 << 30)
    reference, expected_stats = _solve(layer, x, 3, option)
    assert batches == [320]
    assert expected_stats["tried"][0] == 320 and expected_stats["tried"][1] > 0
    batches.clear()
    budget = 128 * (64 * 256 + 32 * 2**2)
    monkeypatch.setattr(iq, "_cuda_workspace_bytes", lambda device: budget)
    failure = torch.OutOfMemoryError
    actual, stats = _solve(layer, x, 3, option)
    assert batches == [128, 128, 64, 64, 64]
    for key in ("tried", "accepted"):
        assert stats[key] == expected_stats[key]
    for got, expected in zip(actual[:4], reference[:4]):
        assert torch.equal(got, expected)
    error = actual[0].double() - source.double()
    assert actual[5] == pytest.approx((x.double() @ error.T).square().sum().item() / len(x), rel=1e-6)
    assert torch.equal(layer.weight, source)

    batches.clear()
    failure = RuntimeError
    with pytest.raises(RuntimeError, match="injected failure"):
        _solve(layer, x, 3, option)
    assert batches == [128, 128]
    batches.clear()
    failure = torch.OutOfMemoryError
    monkeypatch.setattr(iq, "_cuda_workspace_bytes", lambda device: 0)
    with pytest.raises(torch.OutOfMemoryError, match="injected failure"):
        _solve(layer, x, 3, option)
    assert batches == [1, 1]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("bits", [3, 4])
def test_projection_mse_and_natural_termination(bits, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(320, 256, generator=gen)
    x[:, 0] = 0
    x[:, 128:] += 0.25 * x[:, :128]
    x = x.to(device)
    layer = nn.Linear(256, 32, bias=False, device=device)
    layer.weight.data.copy_(torch.randn(32, 256, generator=gen) / 16)
    original = layer.weight.detach().clone()
    prev = None
    for cap in (0, 1, 2, None):
        result, stats = _solve(layer, x, bits, IterativeGPTQConfig(cap) if cap != 0 else None)
        q, s, z, idx, _, loss, _, _ = result
        centered = (q.view(32, -1, 128) / s.unsqueeze(-1)).round()
        decoded = (centered.double() * s.half().double().unsqueeze(-1)).flatten(1)
        direct = (x.double() @ (decoded - original).T).square().mean(0)
        assert (s > 0).all() and torch.equal(idx, torch.arange(256, device=device) // 128)
        if cap == 0:
            first_codes = centered
        else:
            if cap == 1:
                logical = torch.where((z == (1 << (bits - 1))).unsqueeze(-1), centered, -centered)
                assert torch.equal(logical, first_codes)
            assert torch.all(direct <= prev + 1e-10)
            assert loss == pytest.approx(direct.sum().item(), rel=1e-6)
            assert stats["tried"][0] == 32
            assert stats["tried"][1:] == stats["accepted"][:-1]
            if cap is None:
                assert stats["accepted"][-1] == 0
            else:
                assert len(stats["tried"]) == cap and stats["accepted"][0] > 0
        assert torch.equal(layer.weight, original)
        prev = direct


@pytest.mark.parametrize("bits", [3, 4])
def test_symmetric_export_exact_refit_and_rollback(bits):
    mid = 1 << (bits - 1)
    initial = torch.zeros(3, 128)
    initial[:, 0] = torch.tensor([1, -mid, -mid])
    initial[:, 1] = 1
    target = -0.25 * initial
    # This component is orthogonal to the original codes, but dominates
    # the error when +mid is clipped. Only the third row should roll back.
    target[2, :2] += torch.tensor([300, 300 * mid])
    gram = torch.eye(128, dtype=torch.double)
    results = {}
    for mode in ("mirror", "symmetric"):
        cfg = GPTQConfig(bits=bits, iterative=IterativeGPTQConfig(1, mode=mode))
        stats = {"tried": [], "accepted": []}
        q, s, z, loss = _refine_rows(
            target, 2 * gram.float(), gram, initial, torch.ones(3, 1), cfg, 128, {}, stats,
        )
        assert stats["accepted"] == [3]  # Identical signed search.
        error = (q.double() - target).square().sum(1)
        assert torch.all(error <= (initial.double() - target).square().sum(1))
        assert loss == error.sum()
        assert torch.all(s > 0)
        assert torch.all(z == (mid if mode == "symmetric" else mid - 1))
        results[mode] = q, s, error
    mirror, _, reference = results["mirror"]
    fixed, steps, losses = results["symmetric"]
    assert torch.equal(fixed[0], mirror[0])
    assert steps[1] > 0.25
    assert reference[1] < losses[1] < 0.25 ** 2
    assert torch.equal(fixed[2], initial[2])
    assert reference[2] < losses[2]


def test_unchanged_reencoding_stops_before_second_fit(monkeypatch):
    initial = torch.ones(2, 128)
    gram = torch.eye(128, dtype=torch.double)
    stats = {"tried": [], "accepted": []}
    fits = []
    solve = iq._fit_scales

    def observed(codes, *args):
        fits.append(len(codes))
        return solve(codes, *args)

    monkeypatch.setattr(iq, "_fit_scales", observed)
    monkeypatch.setattr(iq, "_reencode", lambda *args: torch.ones(2, 1, 128, dtype=torch.int8))
    output, _, _, loss = _refine_rows(
        initial / 2, 2 * gram.float(), gram, initial, torch.ones(2, 1),
        GPTQConfig(bits=4, iterative=IterativeGPTQConfig()), 128, {}, stats,
    )
    assert fits == [2]
    assert stats == {"tried": [2, 2], "accepted": [2, 0]}
    assert torch.equal(output, initial / 2) and loss == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_working_hessian_restores_fp32_bits_and_is_private(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    bits = torch.tensor([0, -2147483648, 1, -2147483647, 0x7f7fffff, 0x00800000], dtype=torch.int32, device=device)
    hessian = bits.view(torch.float32).reshape(2, 3)
    gram = hessian.double() * 0.5
    restored = iq._working_hessian(None, gram)
    assert torch.equal(restored.view(torch.int32), hessian.view(torch.int32))
    restored.zero_()
    assert torch.equal(gram, hessian.double() * 0.5)


@pytest.mark.parametrize("op", ["iterative_residuals_op", "iterative_group_dot_op"])
def test_required_cuda_kernel_reports_build_failure(monkeypatch, op):
    from gptqmodel.quantization import gptq_cuda

    extension = gptq_cuda._ITERATIVE
    monkeypatch.setattr(extension, "_op_cache", {})
    monkeypatch.setattr(extension, "_namespace_cache", None)
    monkeypatch.setattr(extension, "load", lambda: False)
    monkeypatch.setattr(extension, "last_error_message", lambda: "CUDA compiler unavailable")
    with pytest.raises(RuntimeError, match="CUDA compiler unavailable"):
        getattr(gptq_cuda, op)()


def test_feed_augmented_rows_keep_refinement_and_fixed_grid():
    from gptqmodel.looper.feed_runtime import FeedRuntime
    from gptqmodel.quantization.config import Fallback, FeedConfig

    torch.manual_seed(94)
    layer = nn.Linear(128, 32, bias=False)
    x = torch.randn(64, 128)
    outputs = []
    for threshold in (1, 512):
        config = GPTQConfig(
            bits=4, iterative=IterativeGPTQConfig(2), feed=FeedConfig(tau=128),
            fallback=Fallback(threshold=threshold), offload=OffloadConfig(enabled=False),
        )
        task = IterativeGPTQ(layer, config)
        task.quantizer.configure(perchannel=True)
        task.add_batch(x[:32], None)
        task.add_batch(x[32:], None)
        FeedRuntime._mark_augmented(task, 32, 32)
        outputs.append(task.quantize()[:4])
        assert task.iterative_gptq_diagnostics["tried"] == [32, 32]
    assert all(torch.equal(a, b) for a, b in zip(*outputs, strict=True))


@pytest.mark.parametrize("device", [None, "cpu"])
@torch.no_grad()
def test_iterative_projection_ports(tmp_path, device):
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module
    from gptqmodel.models.ports.deepseek_v41_flash import gptq as deepseek
    from gptqmodel.models.ports.ernie5_5 import gptq as ernie

    torch.manual_seed(94)
    module = ernie.PackedFP8Linear(256, 128, round_input=False)
    module.weight.copy_(torch.randn(128, 256))
    module.scale.fill_(1)
    layer = nn.Linear(256, 128, bias=False, dtype=torch.bfloat16)
    layer.weight.copy_(module.decoded_weight())
    x = torch.randn(512, 256, dtype=torch.bfloat16)
    path = "layers.0.self_attn.wq_a"
    key = path + ".weight"
    shard = str(tmp_path / "weights.safetensors")
    save_file({key: layer.weight}, shard)
    model = SimpleNamespace(source_weight_map={key: 0}, source_shards=[shard], source_key_map={})
    for port, args in ((ernie, (path, module)), (deepseek, (model, path, layer))):
        states = []
        for option in (None, IterativeGPTQConfig(2)):
            cfg = GPTQConfig(bits=4, iterative=option, placement=PlacementConfig(device=device), offload=OffloadConfig(enabled=False))
            resolved = clone_gptq_config_for_module(cfg, path)
            result, spec, reports = port._quantize_projection(*args, [x], resolved)
            assert spec["sym"] == (option is None)
            assert resolved.sym
            if option:
                assert reports[0]["iterative_gptq_diagnostics"]["accepted"][0] > 0
            states.append(result.state_dict())
        assert any(not torch.equal(value, states[1][name]) for name, value in states[0].items())
