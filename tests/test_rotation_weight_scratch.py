# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded FP64 staging for dense rotation weights."""

import warnings

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.quantization.rotation import hadamard_utils as had
from gptqmodel.quantization.rotation import rotation as rot
from tests.accelerator_gates import requires_nvidia_cuda


def _cpu_peak_extra_mb(fn, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with profile(
            activities=[ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=True,
            with_stack=True,
        ) as prof:
            out = fn()
        path = tmp_path / "memory.json"
        prof.export_memory_timeline(str(path), device="cpu")
        _, sizes = prof.mem_tl._coalesce_timeline("cpu")
    totals = [sum(row) for row in sizes]
    return out, (max(totals) - totals[0]) / 2**20


def _cuda_peak_extra_mb(fn):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return out, (peak - baseline) / 2**20


def _oracle_rotate(weight, Q, *, left):
    work = weight.to(device=Q.device, dtype=torch.float64)
    result = torch.matmul(Q.T, work) if left else torch.matmul(work, Q)
    return result.to(device="cpu", dtype=weight.dtype)


def _walsh_matrix(width):
    matrix = torch.tensor([[1.0]], dtype=torch.float64)
    while matrix.shape[0] < width:
        top = torch.cat((matrix, matrix), dim=1)
        bottom = torch.cat((matrix, -matrix), dim=1)
        matrix = torch.cat((top, bottom), dim=0)
    return matrix / width**0.5


def _legacy_fold(weight, *, online_full_had, online_partial_had, had_K, K, had_dim=-1):
    work_dtype = (
        torch.float32
        if weight.dtype in (torch.float16, torch.bfloat16)
        else weight.dtype
    )
    work = weight.to(work_dtype)

    def apply_transpose(x):
        factor = had_K.T if K != 1 else None
        return had.matmul_hadU_cuda(x, factor, K, portable=x.dtype == torch.float64)

    if online_full_had:
        folded = apply_transpose(work.T.contiguous()).T
    else:
        chunks = work.reshape(-1, had_dim, work.shape[1])
        folded = (
            apply_transpose(chunks.permute(0, 2, 1).contiguous())
            .permute(0, 2, 1)
            .reshape(work.shape)
        )
    return folded.to(weight.dtype)


class _Embedding(torch.nn.Module):
    def __init__(self, rows, width, dtype):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(rows, width, dtype=torch.float64).to(dtype), requires_grad=False
        )


class _Attention(torch.nn.Module):
    def __init__(self, hidden, dtype):
        super().__init__()
        self.q_proj = torch.nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.k_proj = torch.nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.v_proj = torch.nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.o_proj = torch.nn.Linear(hidden, hidden, bias=True, dtype=dtype)


class _Mlp(torch.nn.Module):
    def __init__(self, hidden, intermediate, dtype):
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden, intermediate, bias=False, dtype=dtype)
        self.up_proj = torch.nn.Linear(hidden, intermediate, bias=False, dtype=dtype)
        self.down_proj = torch.nn.Linear(intermediate, hidden, bias=True, dtype=dtype)


class _Layer(torch.nn.Module):
    def __init__(self, hidden, intermediate, dtype):
        super().__init__()
        self.self_attn = _Attention(hidden, dtype)
        self.mlp = _Mlp(hidden, intermediate, dtype)


class _Model(torch.nn.Module):
    def __init__(self, vocab, hidden, dtype):
        super().__init__()
        self.emb = _Embedding(vocab, hidden, dtype)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False, dtype=dtype)

    def get_input_embeddings(self):
        return self.emb


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not requires_nvidia_cuda(), reason="requires NVIDIA CUDA"
    )),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("left", [False, True])
def test_rotate_weight_tiles_matches_fp64_oracle(device, dtype, left, monkeypatch):
    monkeypatch.setattr(rot, "_ROTATION_WEIGHT_TILE_BYTES", 1024, raising=False)
    torch.manual_seed(61)
    width = 8
    Q = torch.randn(width, width, dtype=torch.float64, device=device)
    weight = (
        torch.randn(8, 13, dtype=torch.float64)
        if left
        else torch.randn(13, 8, dtype=torch.float64)
    ).to(dtype)
    snapshot = weight.clone()

    actual = rot._rotate_weight_tiles(weight, Q, device, left=left)
    expected = _oracle_rotate(weight, Q, left=left)

    assert torch.equal(weight, snapshot)
    assert actual.device.type == "cpu"
    assert actual.dtype == dtype
    assert actual.shape == weight.shape
    if dtype in (torch.float16, torch.bfloat16):
        assert torch.equal(actual, expected)
    elif dtype == torch.float32:
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-9)
    assert torch.equal(actual, rot._rotate_weight_tiles(weight, Q, device, left=left))


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not requires_nvidia_cuda(), reason="requires NVIDIA CUDA"
    )),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rotation_helpers_preserve_values_and_dtype(device, dtype, monkeypatch):
    monkeypatch.setattr(rot, "_ROTATION_WEIGHT_TILE_BYTES", 2048, raising=False)
    torch.manual_seed(67)
    hidden, intermediate, vocab = 16, 32, 24
    Q = torch.randn(hidden, hidden, dtype=torch.float64, device=device)
    model = _Model(vocab, hidden, dtype)
    layer = _Layer(hidden, intermediate, dtype)
    plan = rot._default_rotation_plan()
    embeddings = model.emb.weight.detach().clone()
    head = model.lm_head.weight.detach().clone()
    qkv = [
        layer.self_attn.q_proj.weight.detach().clone(),
        layer.self_attn.k_proj.weight.detach().clone(),
        layer.self_attn.v_proj.weight.detach().clone(),
    ]
    out_weight = layer.self_attn.o_proj.weight.detach().clone()
    out_bias = layer.self_attn.o_proj.bias.detach().clone()
    mlp_in = [
        layer.mlp.gate_proj.weight.detach().clone(),
        layer.mlp.up_proj.weight.detach().clone(),
    ]

    rot.rotate_embeddings(model, Q, device, embedding_name="emb")
    rot.rotate_head(model, Q, device, "lm_head")
    rot.rotate_attn_inputs(layer, Q, device, plan=plan, attn_parent="self_attn")
    rot.rotate_attn_output(layer, Q, device, plan=plan, attn_parent="self_attn")
    rot.rotate_mlp_input(layer, Q, device, plan=plan, mlp_parent="mlp")

    def check(actual, source, *, left):
        expected = _oracle_rotate(source, Q, left=left)
        assert actual.dtype == dtype and actual.device.type == "cpu"
        if dtype in (torch.float16, torch.bfloat16):
            assert torch.equal(actual, expected)
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    check(model.emb.weight.data, embeddings, left=False)
    check(model.lm_head.weight.data, head, left=False)
    for module, source in zip(
        (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj), qkv
    ):
        check(module.weight.data, source, left=False)
    check(layer.self_attn.o_proj.weight.data, out_weight, left=True)
    expected_bias = torch.matmul(Q.T, out_bias.to(device, torch.float64)).to(
        device="cpu", dtype=dtype
    )
    torch.testing.assert_close(
        layer.self_attn.o_proj.bias.data, expected_bias, rtol=1e-6, atol=1e-6
    )
    for module, source in zip((layer.mlp.gate_proj, layer.mlp.up_proj), mlp_in):
        check(module.weight.data, source, left=False)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rotate_mlp_output_tiles_weight_and_bias(monkeypatch, dtype):
    monkeypatch.setattr(rot, "_ROTATION_WEIGHT_TILE_BYTES", 2048, raising=False)
    calls = []
    monkeypatch.setattr(
        rot,
        "apply_exact_had_to_linear",
        lambda module, **kwargs: calls.append((module, kwargs)),
    )
    torch.manual_seed(71)
    hidden, intermediate = 16, 32
    Q = torch.randn(hidden, hidden, dtype=torch.float64)
    layer = _Layer(hidden, intermediate, dtype)
    down = layer.mlp.down_proj
    source_weight = down.weight.detach().clone()
    source_bias = down.bias.detach().clone()

    rot.rotate_mlp_output(layer, Q, "cpu", plan=rot._default_rotation_plan(), mlp_parent="mlp")

    assert len(calls) == 1 and calls[0][0] is down
    assert calls[0][1] == {"had_dim": -1, "output": False}
    expected_weight = _oracle_rotate(source_weight, Q, left=True)
    expected_bias = torch.matmul(Q.T, source_bias.double()).to(dtype)
    if dtype in (torch.float16, torch.bfloat16):
        assert torch.equal(down.weight.data, expected_weight)
        assert torch.equal(down.bias.data, expected_bias)
    else:
        torch.testing.assert_close(down.weight.data, expected_weight, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(down.bias.data, expected_bias, rtol=1e-6, atol=1e-6)
    assert down.online_full_had and not down.online_partial_had
    assert down.had_dim == -1
    assert down.K == 1 and down.had_K is None


def test_rotate_embeddings_cpu_peak_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(rot, "_ROTATION_WEIGHT_TILE_BYTES", 8 * 1024 * 1024, raising=False)
    torch.manual_seed(73)
    model = _Model(2048, 1024, torch.float16)
    Q = torch.randn(1024, 1024, dtype=torch.float64)
    _, peak = _cpu_peak_extra_mb(
        lambda: rot.rotate_embeddings(model, Q, "cpu", embedding_name="emb"),
        tmp_path,
    )
    assert peak <= 28.0, f"rotation CPU peak {peak:.1f} MiB exceeds bound"


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
def test_rotate_embeddings_cuda_peak_is_bounded():
    torch.manual_seed(79)
    model = _Model(16384, 4096, torch.float16)
    Q = torch.randn(4096, 4096, dtype=torch.float64, device="cuda")
    _, peak = _cuda_peak_extra_mb(
        lambda: rot.rotate_embeddings(model, Q, "cuda", embedding_name="emb")
    )
    assert peak <= 64.0, f"rotation CUDA peak {peak:.1f} MiB exceeds bound"


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not requires_nvidia_cuda(), reason="requires NVIDIA CUDA"
    )),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("partial", [False, True])
def test_fold_online_hadamard_tiles_match_full_formulation_bitwise(
    device, dtype, partial, monkeypatch
):
    monkeypatch.setattr(had, "_FOLD_TILE_BYTES", 2048, raising=False)
    torch.manual_seed(83)
    in_features, out_features = 192, 37
    weight = torch.randn(in_features, out_features, dtype=torch.float64).to(dtype)
    if device == "cuda":
        weight = weight.to(device)
    if partial:
        had_dim = 16
        had_K, K = had.get_hadK(had_dim)
        if had_K is not None:
            had_K = had_K.to(device)
        actual = had.fold_online_hadamard_weight(
            weight,
            online_full_had=False,
            online_partial_had=True,
            had_K=had_K,
            K=K,
            had_dim=had_dim,
        )
        expected = _legacy_fold(
            weight,
            online_full_had=False,
            online_partial_had=True,
            had_K=had_K,
            K=K,
            had_dim=had_dim,
        )
    else:
        had_K, K = had.get_hadK(in_features)
        if had_K is not None:
            had_K = had_K.to(device)
        actual = had.fold_online_hadamard_weight(
            weight,
            online_full_had=True,
            online_partial_had=False,
            had_K=had_K,
            K=K,
        )
        expected = _legacy_fold(
            weight,
            online_full_had=True,
            online_partial_had=False,
            had_K=had_K,
            K=K,
        )
    if dtype in (torch.float16, torch.bfloat16, torch.float64):
        assert torch.equal(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert actual.dtype == dtype and actual.device == weight.device


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not requires_nvidia_cuda(), reason="requires NVIDIA CUDA"
    )),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("partial", [False, True])
def test_fold_online_hadamard_matches_dense_walsh_oracle(device, dtype, partial, monkeypatch):
    monkeypatch.setattr(had, "_FOLD_TILE_BYTES", 2048, raising=False)
    torch.manual_seed(89)
    in_features, out_features = 64, 24
    weight = torch.randn(in_features, out_features, dtype=torch.float64).to(dtype)
    if device == "cuda":
        weight = weight.to(device)
    if partial:
        had_dim = 16
        had_K, K = had.get_hadK(had_dim)
        if had_K is not None:
            had_K = had_K.to(device)
        actual = had.fold_online_hadamard_weight(
            weight, online_full_had=False, online_partial_had=True,
            had_K=had_K, K=K, had_dim=had_dim,
        )
        oracle_h = _walsh_matrix(had_dim).to(device=device, dtype=torch.float64)
        blocks = weight.to(torch.float64).reshape(-1, had_dim, out_features)
        expected = torch.matmul(oracle_h, blocks).reshape(in_features, out_features).to(dtype)
    else:
        had_K, K = had.get_hadK(in_features)
        if had_K is not None:
            had_K = had_K.to(device)
        actual = had.fold_online_hadamard_weight(
            weight, online_full_had=True, online_partial_had=False,
            had_K=had_K, K=K,
        )
        oracle_h = _walsh_matrix(in_features).to(device=device, dtype=torch.float64)
        expected = torch.matmul(oracle_h, weight.to(torch.float64)).to(dtype)
    if dtype in (torch.float16, torch.bfloat16):
        assert torch.equal(actual, expected)
    elif dtype == torch.float32:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-9)


def test_fold_online_hadamard_cpu_peak_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(had, "_FOLD_TILE_BYTES", 2 * 1024 * 1024, raising=False)
    torch.manual_seed(97)
    weight = torch.randn(4096, 2048, dtype=torch.float64).to(torch.float16)
    had_K, K = had.get_hadK(4096)
    _, peak = _cpu_peak_extra_mb(
        lambda: had.fold_online_hadamard_weight(
            weight, online_full_had=True, online_partial_had=False,
            had_K=had_K, K=K,
        ),
        tmp_path,
    )
    assert peak <= 32.0, f"fold CPU peak {peak:.1f} MiB exceeds bound"


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
def test_fold_online_hadamard_cuda_peak_is_bounded():
    torch.manual_seed(101)
    weight = torch.randn(11008, 4096, dtype=torch.float64).to(torch.float16).to("cuda")
    had_K, K = had.get_hadK(11008)
    had_K = had_K.to("cuda")
    _, peak = _cuda_peak_extra_mb(
        lambda: had.fold_online_hadamard_weight(
            weight, online_full_had=True, online_partial_had=False,
            had_K=had_K, K=K,
        )
    )
    assert peak <= 180.0, f"fold CUDA peak {peak:.1f} MiB exceeds bound"
