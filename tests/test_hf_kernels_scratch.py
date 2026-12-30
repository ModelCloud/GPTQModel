# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Scratch bounds and bitwise parity for the vendored hf_kernels Torch paths."""

import weakref

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.hf_kernels.mamba_ssm as local_mamba_ssm
from gptqmodel.hf_kernels import causal_conv1d
from gptqmodel.hf_kernels.mamba_ssm.ops.selective_scan_interface import selective_scan_ref
from gptqmodel.hf_kernels.mamba_ssm.ops.triton.ssd_combined import rmsnorm_fn


MIB = 1024 * 1024
_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
]


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensor storages produced by Torch ops."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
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
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self.peak = max(self.peak, self.live_bytes())
        return result


def _peak_live(fn, inputs):
    probe = _LiveBytesProbe(ignore=inputs)
    with torch.no_grad(), probe:
        result = fn()
    return probe.peak, result


def _conv_seq_idx_reference(x, weight, bias, seq_idx):
    batch, dim, seqlen = x.shape
    _, width = weight.shape
    x_windows = F.pad(x, (width - 1, 0)).unfold(dimension=-1, size=width, step=1)
    pad_value = float("nan") if seq_idx.dtype.is_floating_point else torch.iinfo(seq_idx.dtype).min
    seq_windows = F.pad(seq_idx, (width - 1, 0), value=pad_value).unfold(
        dimension=-1, size=width, step=1
    )
    mask = seq_windows.eq(seq_idx.unsqueeze(-1)).unsqueeze(1).to(dtype=x_windows.dtype)
    out = (x_windows * mask * weight.view(1, dim, 1, width)).sum(dim=-1)
    if bias is not None:
        out = out + bias.view(1, dim, 1)
    return out[:, :, :seqlen]


def _complex_from_pairs(tensor):
    pairs = tensor.float().reshape(*tensor.shape[:-1], tensor.shape[-1] // 2, 2)
    return torch.view_as_complex(pairs.contiguous())


def _selective_scan_reference(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    dtype_in = u.dtype
    u_work = u.float()
    delta_work = delta.float()
    if delta_bias is not None:
        delta_work = delta_work + delta_bias[..., None].float()
    if delta_softplus:
        delta_work = F.softplus(delta_work)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    is_variable_B = B.dim() >= 3
    is_variable_C = C.dim() >= 3
    if A.is_complex():
        if is_variable_B:
            B = _complex_from_pairs(B)
        if is_variable_C:
            C = _complex_from_pairs(C)
    else:
        B = B.float()
        C = C.float()
    state = A.new_zeros((batch, dim, dstate))
    deltaA = torch.exp(torch.einsum("bdl,dn->bdln", delta_work, A))
    if not is_variable_B:
        deltaB_u = torch.einsum("bdl,dn,bdl->bdln", delta_work, B, u_work)
    elif B.dim() == 3:
        deltaB_u = torch.einsum("bdl,bnl,bdl->bdln", delta_work, B, u_work)
    else:
        B = B.repeat_interleave(dim // B.shape[1], dim=1)
        deltaB_u = torch.einsum("bdl,bdnl,bdl->bdln", delta_work, B, u_work)
    if is_variable_C and C.dim() == 4:
        C = C.repeat_interleave(dim // C.shape[1], dim=1)
    outputs = []
    for i in range(u.shape[2]):
        state = deltaA[:, :, i] * state + deltaB_u[:, :, i]
        if not is_variable_C:
            y = torch.einsum("bdn,dn->bd", state, C)
        elif C.dim() == 3:
            y = torch.einsum("bdn,bn->bd", state, C[:, :, i])
        else:
            y = torch.einsum("bdn,bdn->bd", state, C[:, :, :, i])
        if y.is_complex():
            y = y.real * 2
        outputs.append(y)
    out = torch.stack(outputs, dim=2)
    if D is not None:
        out = out + u_work * D.view(-1, 1)
    if z is not None:
        out = out * F.silu(z)
    return out.to(dtype=dtype_in)


@pytest.mark.parametrize("device", _DEVICES)
def test_causal_conv1d_seq_idx_chunk_scratch_and_bitwise_reference(device):
    torch.manual_seed(0)
    batch, dim, length, width = 1, 2048, 1024, 4
    x = torch.randn(batch, dim, length, device=device)
    weight = torch.randn(dim, width, device=device)
    bias = torch.randn(dim, device=device)
    seq_idx = torch.randint(0, 4, (batch, length), dtype=torch.int32, device=device)

    peak, out = _peak_live(
        lambda: causal_conv1d.causal_conv1d_fn(x, weight, bias, seq_idx=seq_idx),
        [x, weight, bias, seq_idx],
    )
    assert peak <= 55 * MIB, f"seq_idx scratch {peak / MIB:.1f} MiB exceeds 55 MiB"
    expected = _conv_seq_idx_reference(x, weight, bias, seq_idx)
    assert torch.equal(out, expected)


@pytest.mark.parametrize("device", _DEVICES)
def test_selective_scan_chunk_scratch_and_bitwise_reference(device):
    torch.manual_seed(1)
    batch, dim, length, dstate = 1, 2048, 600, 8
    u = torch.randn(batch, dim, length, device=device)
    delta = torch.randn(batch, dim, length, device=device) * 0.05
    A = torch.randn(dim, dstate, device=device) * 0.05
    B = torch.randn(batch, dstate, length, device=device) * 0.05
    C = torch.randn(batch, dstate, length, device=device) * 0.05

    peak, out = _peak_live(
        lambda: selective_scan_ref(u, delta, A, B, C),
        [u, delta, A, B, C],
    )
    assert peak <= 80 * MIB, f"selective_scan scratch {peak / MIB:.1f} MiB exceeds 80 MiB"
    expected = _selective_scan_reference(u, delta, A, B, C)
    assert torch.equal(out, expected)


@pytest.mark.parametrize("device", _DEVICES)
def test_selective_scan_inputs_unchanged_and_parity_with_bias_d_z(device):
    torch.manual_seed(2)
    batch, dim, length, dstate = 1, 64, 40, 4
    u = torch.randn(batch, dim, length, device=device)
    delta = torch.randn(batch, dim, length, device=device) * 0.05
    A = torch.randn(dim, dstate, device=device) * 0.05
    B = torch.randn(batch, dstate, length, device=device) * 0.05
    C = torch.randn(batch, dstate, length, device=device) * 0.05
    D = torch.randn(dim, device=device)
    z = torch.randn(batch, dim, length, device=device)
    bias = torch.randn(dim, device=device) * 0.05

    snapshots = [tensor.clone() for tensor in (u, delta, A, B, C, D, z, bias)]
    out = selective_scan_ref(
        u, delta, A, B, C, D=D, z=z, delta_bias=bias, delta_softplus=True
    )
    expected = _selective_scan_reference(
        u, delta, A, B, C, D=D, z=z, delta_bias=bias, delta_softplus=True
    )
    assert torch.equal(out, expected)
    for tensor, before in zip((u, delta, A, B, C, D, z, bias), snapshots):
        assert torch.equal(tensor, before)


@pytest.mark.parametrize("device", _DEVICES)
def test_selective_scan_complex_parity_with_variable_groups(device):
    torch.manual_seed(21)
    batch, dim, length, dstate = 1, 16, 24, 4
    u = torch.randn(batch, dim, length, device=device)
    delta = torch.randn(batch, dim, length, device=device) * 0.05
    A = torch.complex(
        torch.randn(dim, dstate, device=device) * 0.05,
        torch.randn(dim, dstate, device=device) * 0.05,
    )
    B = torch.randn(batch, dstate, 2 * length, device=device) * 0.05
    C = torch.randn(batch, dstate, 2 * length, device=device) * 0.05

    out, last_state = selective_scan_ref(
        u, delta, A, B, C, return_last_state=True
    )
    expected = _selective_scan_reference(u, delta, A, B, C)
    assert torch.equal(out, expected)
    expected_last = A.new_zeros((batch, dim, dstate))
    delta_work = delta.float()
    deltaA = torch.exp(torch.einsum("bdl,dn->bdln", delta_work, A))
    deltaB_u = torch.einsum(
        "bdl,bnl,bdl->bdln", delta_work, _complex_from_pairs(B), u.float()
    )
    for idx in range(length):
        expected_last = deltaA[:, :, idx] * expected_last + deltaB_u[:, :, idx]
    assert torch.equal(last_state, expected_last)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("use_indices", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_selective_state_update_scratch_and_bitwise_reference(device, use_indices, dtype):
    torch.manual_seed(3)
    batch, nheads, headdim, dstate, ngroups = 16, 8, 32, 8, 2
    state = torch.randn(batch, nheads, headdim, dstate, device=device)
    x = torch.randn(batch, nheads, headdim, device=device, dtype=dtype)
    dt = torch.randn(batch, nheads, headdim, device=device, dtype=dtype) * 0.05

    A = torch.randn(nheads, headdim, dstate, device=device) * 0.05

    B = torch.randn(batch, ngroups, dstate, device=device, dtype=dtype) * 0.05

    C = torch.randn(batch, ngroups, dstate, device=device, dtype=dtype) * 0.05

    D = torch.randn(nheads, headdim, device=device, dtype=dtype)

    z = torch.randn(batch, nheads, headdim, device=device, dtype=dtype)

    dt_bias = torch.randn(nheads, headdim, device=device, dtype=dtype) * 0.05

    indices = torch.arange(batch, dtype=torch.int32, device=device).flip(0) if use_indices else None

    def call(state_in):
        return local_mamba_ssm.selective_state_update(
            state_in, x, dt, A, B, C, D=D, z=z, dt_bias=dt_bias, dt_softplus=True,
            state_batch_indices=indices,
        )

    state_actual = state.clone()
    peak, out = _peak_live(
        lambda: call(state_actual),
        [state_actual, x, dt, A, B, C, D, z, dt_bias],
    )
    limit = (0.7 if use_indices else 0.6) * MIB
    assert peak <= limit, f"state_update scratch {peak / MIB:.3f} MiB exceeds {limit / MIB:.1f} MiB"

    state_expected = state.clone()
    selected = state_expected.index_select(0, indices.long()) if indices is not None else state_expected
    dt_work = F.softplus(dt + dt_bias)
    dA = torch.exp(dt_work.unsqueeze(-1) * A.unsqueeze(0))
    B_rep = B.repeat_interleave(nheads // ngroups, dim=1)
    C_rep = C.repeat_interleave(nheads // ngroups, dim=1)
    dB = dt_work.float().unsqueeze(-1) * B_rep.float().unsqueeze(-2)
    updated = selected * dA + dB * x.float().unsqueeze(-1)
    if indices is not None:
        state_expected.index_copy_(0, indices.long(), updated)
    else:
        state_expected.copy_(updated)
    expected_out = torch.einsum("bhdn,bhn->bhd", updated, C_rep.float())
    expected_out = expected_out + x.float() * D.float()
    expected_out = (expected_out * F.silu(z)).to(x.dtype)

    assert torch.equal(out, expected_out)
    assert torch.equal(state_actual, state_expected)


@pytest.mark.parametrize("device", _DEVICES)
def test_mamba_chunk_scan_scratch_and_bitwise_reference(device):
    torch.manual_seed(4)
    batch, length, nheads, headdim, ngroups, dstate = 1, 128, 16, 16, 2, 8
    x = torch.randn(batch, length, nheads, headdim, device=device)
    dt = torch.randn(batch, length, nheads, device=device) * 0.05
    A = torch.randn(nheads, headdim, dstate, device=device) * 0.05
    B = torch.randn(batch, length, ngroups, dstate, device=device) * 0.05

    C = torch.randn(batch, length, ngroups, dstate, device=device) * 0.05

    D = torch.randn(nheads, headdim, device=device)

    z = torch.randn(batch, length, nheads, headdim, device=device)

    peak, out = _peak_live(
        lambda: local_mamba_ssm.mamba_chunk_scan_combined(
            x, dt, A, B, C, 64, D=D, z=z, dt_softplus=True
        ),
        [x, dt, A, B, C, D, z],
    )
    assert peak <= 0.22 * MIB, f"chunk_scan scratch {peak / MIB:.3f} MiB exceeds 0.22 MiB"

    dt_work = F.softplus(dt).float()
    state = torch.zeros(batch, nheads, headdim, dstate, device=device)
    outputs = []
    for idx in range(length):
        B_t = B[:, idx].repeat_interleave(nheads // ngroups, dim=1).unsqueeze(2)
        C_t = C[:, idx].repeat_interleave(nheads // ngroups, dim=1)
        x_t = x[:, idx].float()
        dt_t = dt_work[:, idx]
        dt_factor = dt_t.unsqueeze(-1).unsqueeze(-1)
        dA = torch.exp(dt_factor * A.unsqueeze(0))
        state = state * dA + (dt_factor * B_t * x_t.unsqueeze(-1))
        out_t = (state.to(C_t.dtype) * C_t.unsqueeze(2)).sum(dim=-1)
        out_t = out_t + x_t * D.unsqueeze(0)
        out_t = out_t * F.silu(z[:, idx].to(dtype=out_t.dtype))
        outputs.append(out_t.to(dtype=x.dtype))
    expected = torch.stack(outputs, dim=1)
    assert torch.equal(out, expected)


@pytest.mark.parametrize("device", _DEVICES)
def test_rmsnorm_scratch_bound_and_bitwise_reference(device):
    torch.manual_seed(5)
    x = torch.randn(2, 512, 1024, device=device)
    z = torch.randn(2, 512, 1024, device=device)
    weight = torch.randn(1024, device=device)
    bias = torch.randn(1024, device=device)
    x_before, z_before = x.clone(), z.clone()

    peak, out = _peak_live(
        lambda: rmsnorm_fn(x, weight, bias, z=z, eps=1e-5),
        [x, z, weight, bias],
    )
    assert peak <= 10 * MIB, f"rmsnorm scratch {peak / MIB:.1f} MiB exceeds 10 MiB"
    expected = (
        x.float()
        * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-5)
        * weight.float()
        + bias.float()
    ) * F.silu(z.float())
    assert torch.equal(out, expected.to(dtype=x.dtype))
    assert torch.equal(x, x_before)
    assert torch.equal(z, z_before)


@pytest.mark.parametrize("device", _DEVICES)
def test_causal_conv1d_update_scratch_and_bitwise_reference(device):
    torch.manual_seed(6)
    batch, dim, state_len = 16, 1024, 8
    conv_state = torch.randn(batch, dim, state_len, device=device)
    x = torch.randn(batch, dim, 1, device=device)
    weight = torch.randn(dim, 4, device=device)
    bias = torch.randn(dim, device=device)
    cache_seqlens = torch.randint(0, state_len, (batch,), dtype=torch.int32, device=device)
    indices = torch.arange(batch, dtype=torch.int32, device=device).flip(0)

    state_actual = conv_state.clone()
    peak, out = _peak_live(
        lambda: causal_conv1d.causal_conv1d_update(
            x, state_actual, weight, bias,
            cache_seqlens=cache_seqlens,
            conv_state_indices=indices,
        ),
        [state_actual, x, weight, bias, cache_seqlens, indices],
    )
    assert peak <= 1.25 * MIB, f"conv_update scratch {peak / MIB:.2f} MiB exceeds 1.25 MiB"

    state_expected = conv_state.clone()
    selected = state_expected.index_select(0, indices.long())
    width = weight.shape[-1]
    width_idx = torch.arange(-(width - 1), 0, dtype=torch.long, device=device).unsqueeze(0)
    width_idx = torch.remainder(width_idx + cache_seqlens.long().unsqueeze(1), state_len)
    width_idx = width_idx.unsqueeze(1).expand(-1, dim, -1)
    prefix = selected.gather(2, width_idx)
    x_new = torch.cat([prefix, x], dim=-1)
    updated = selected.clone()
    copy_idx = torch.remainder(cache_seqlens.long().unsqueeze(1), state_len)
    copy_idx = copy_idx.unsqueeze(1).expand(-1, dim, -1)
    updated.scatter_(2, copy_idx, x)
    state_expected.index_copy_(0, indices.long(), updated)
    expected = F.conv1d(x_new, weight.unsqueeze(1), bias, padding=0, groups=dim)[:, :, -1:]

    assert torch.equal(out, expected)
    assert torch.equal(state_actual, state_expected)
