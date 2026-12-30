# Adapted from HF kernel https://huggingface.co/kernels-community/mamba-ssm/tree/main
# Copyright (c) 2024, Tri Dao, Albert Gu.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
from einops import rearrange, repeat

from gptqmodel.hf_kernels.causal_conv1d import causal_conv1d_fn


_SCAN_CHUNK_ELEMENTS = 4 * 1024 * 1024


def _complex_chunk(t, start, end):
    part = rearrange(
        t[..., 2 * start : 2 * end].float().contiguous(),
        "... (l two) -> ... l two",
        two=2,
    )
    return torch.view_as_complex(part)


def selective_scan_ref(
    u,
    delta,
    A,
    B,
    C,
    D=None,
    z=None,
    delta_bias=None,
    delta_softplus=False,
    return_last_state=False,
):
    dtype_in = u.dtype
    batch, dim, seqlen = u.shape
    dstate = A.shape[1]
    is_variable_B = B.dim() >= 3
    is_variable_C = C.dim() >= 3
    is_complex = A.is_complex()
    delta_bias_work = None if delta_bias is None else delta_bias.float()

    if not is_variable_B and not is_complex:
        B = B.float()
    if not is_variable_C and not is_complex:
        C = C.float()

    state = A.new_zeros((batch, dim, dstate))
    outputs = []

    last_state = None

    # Bound the [batch, dim, seqlen, dstate] intermediates by scanning
    # bounded time chunks instead of materializing them for the full sequence.
    per_step = max(1, batch * dim * dstate)
    chunk_len = max(1, min(seqlen, _SCAN_CHUNK_ELEMENTS // per_step))
    for start in range(0, seqlen, chunk_len):
        end = min(seqlen, start + chunk_len)
        delta_chunk = delta[:, :, start:end].float().contiguous()
        if delta_bias_work is not None:
            delta_chunk = delta_chunk + delta_bias_work[..., None]
        if delta_softplus:
            delta_chunk = F.softplus(delta_chunk)
        u_chunk = u[:, :, start:end].float().contiguous()

        deltaA_chunk = torch.exp(torch.einsum("bdc,dn->bdcn", delta_chunk, A))

        b_chunk = None
        if not is_variable_B:
            deltaB_u_chunk = torch.einsum("bdc,dn,bdc->bdcn", delta_chunk, B, u_chunk)
        elif B.dim() == 3:
            if is_complex:
                b_chunk = _complex_chunk(B, start, end)
            else:
                b_chunk = B[:, :, start:end].float().contiguous()
            deltaB_u_chunk = torch.einsum("bdc,bnc,bdc->bdcn", delta_chunk, b_chunk, u_chunk)
        else:
            if is_complex:
                b_chunk = _complex_chunk(B, start, end)
            else:
                b_chunk = B[:, :, :, start:end].float().contiguous()
            b_chunk = repeat(
                b_chunk, "b g n c -> b (g h) n c", h=dim // B.shape[1]
            )
            deltaB_u_chunk = torch.einsum("bdc,bdnc,bdc->bdcn", delta_chunk, b_chunk, u_chunk)

        if is_variable_C:
            if C.dim() == 3:
                if is_complex:
                    c_chunk = _complex_chunk(C, start, end)
                else:
                    c_chunk = C[:, :, start:end].float().contiguous()
            else:
                if is_complex:
                    c_chunk = _complex_chunk(C, start, end)
                else:
                    c_chunk = C[:, :, :, start:end].float().contiguous()
                c_chunk = repeat(
                    c_chunk, "b g n c -> b (g h) n c", h=dim // C.shape[1]
                )
        else:
            c_chunk = C

        for offset in range(end - start):
            i = start + offset
            if is_complex:
                state = deltaA_chunk[:, :, offset] * state + deltaB_u_chunk[:, :, offset]
            else:
                state.mul_(deltaA_chunk[:, :, offset]).add_(deltaB_u_chunk[:, :, offset])
            if not is_variable_C:
                y = torch.einsum("bdn,dn->bd", state, c_chunk)
            elif C.dim() == 3:
                y = torch.einsum("bdn,bn->bd", state, c_chunk[:, :, offset])
            else:
                y = torch.einsum("bdn,bdn->bd", state, c_chunk[:, :, :, offset])

            if i == seqlen - 1:
                last_state = state
            if y.is_complex():
                y = y.real * 2
            outputs.append(y)
        del delta_chunk, u_chunk, deltaA_chunk, deltaB_u_chunk, b_chunk, c_chunk
    out = torch.stack(outputs, dim=2)
    out = out if D is None else out + u.float() * rearrange(D, "d -> d 1")
    if z is not None:
        out = out * F.silu(z)
    out = out.to(dtype=dtype_in)
    return out if not return_last_state else (out, last_state)


def selective_scan_fn(
    u,
    delta,
    A,
    B,
    C,
    D=None,
    z=None,
    delta_bias=None,
    delta_softplus=False,
    return_last_state=False,
):
    return selective_scan_ref(
        u,
        delta,
        A,
        B,
        C,
        D=D,
        z=z,
        delta_bias=delta_bias,
        delta_softplus=delta_softplus,
        return_last_state=return_last_state,
    )


def mamba_inner_ref(
    xz,
    conv1d_weight,
    conv1d_bias,
    x_proj_weight,
    delta_proj_weight,
    out_proj_weight,
    out_proj_bias,
    A,
    B=None,
    C=None,
    D=None,
    delta_bias=None,
    B_proj_bias=None,
    C_proj_bias=None,
    delta_softplus=True,
    **_kwargs,
):
    l = xz.shape[-1]
    delta_rank = delta_proj_weight.shape[1]
    d_state = A.shape[-1] * (1 if not A.is_complex() else 2)

    x, z = xz.chunk(2, dim=1)
    x = causal_conv1d_fn(x, rearrange(conv1d_weight, "d 1 w -> d w"), conv1d_bias, activation="silu")
    x_dbl = F.linear(rearrange(x, "b d l -> (b l) d"), x_proj_weight)
    delta = delta_proj_weight @ x_dbl[:, :delta_rank].t()
    delta = rearrange(delta, "d (b l) -> b d l", l=l)

    if B is None:
        B = x_dbl[:, delta_rank : delta_rank + d_state]
        if B_proj_bias is not None:
            B = B + B_proj_bias.to(dtype=B.dtype)
        if not A.is_complex():
            B = rearrange(B, "(b l) dstate -> b dstate l", l=l).contiguous()
        else:
            B = rearrange(B, "(b l) (dstate two) -> b dstate (l two)", l=l, two=2).contiguous()

    if C is None:
        C = x_dbl[:, -d_state:]
        if C_proj_bias is not None:
            C = C + C_proj_bias.to(dtype=C.dtype)
        if not A.is_complex():
            C = rearrange(C, "(b l) dstate -> b dstate l", l=l).contiguous()
        else:
            C = rearrange(C, "(b l) (dstate two) -> b dstate (l two)", l=l, two=2).contiguous()

    y = selective_scan_fn(x, delta, A, B, C, D, z=z, delta_bias=delta_bias, delta_softplus=delta_softplus)
    return F.linear(rearrange(y, "b d l -> b l d"), out_proj_weight, out_proj_bias)


def mamba_inner_fn(
    xz,
    conv1d_weight,
    conv1d_bias,
    x_proj_weight,
    delta_proj_weight,
    out_proj_weight,
    out_proj_bias,
    A,
    B=None,
    C=None,
    D=None,
    delta_bias=None,
    B_proj_bias=None,
    C_proj_bias=None,
    delta_softplus=True,
    **kwargs,
):
    return mamba_inner_ref(
        xz,
        conv1d_weight,
        conv1d_bias,
        x_proj_weight,
        delta_proj_weight,
        out_proj_weight,
        out_proj_bias,
        A,
        B=B,
        C=C,
        D=D,
        delta_bias=delta_bias,
        B_proj_bias=B_proj_bias,
        C_proj_bias=C_proj_bias,
        delta_softplus=delta_softplus,
        **kwargs,
    )
