# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Core operators for the ERNIE 5.5 Flash architecture."""


import torch
from torch import nn
from torch.nn import functional as F

from ..forward_dtype_lock import ForwardDtypeLockMixin
from ..mx import decode_e2m1_rows


_FP8_BLOCK = 128
_MXFP4_BLOCK = 32


def fp8_roundtrip(x):
    width = x.shape[-1]
    blocks = (width + _FP8_BLOCK - 1) // _FP8_BLOCK
    padded_width = blocks * _FP8_BLOCK
    values = x.float()
    if padded_width != width:
        values = F.pad(values, (0, padded_width - width))
    values = values.unflatten(-1, (blocks, _FP8_BLOCK))
    scale = (values.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0).log2().ceil().exp2()
    quantized = (values / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    return quantized.flatten(-2)[..., :width].to(x.dtype)


def _scale_values(scale):
    if scale.dtype == torch.uint8:
        scale = scale.view(torch.float8_e8m0fnu)
    if scale.dtype == torch.float8_e8m0fnu:
        return scale.float()
    return scale.float()


def _validate_scale_codes(scale):
    if scale.dtype == torch.uint8:
        if bool((scale == 255).any()):
            raise ValueError("MXFP4 scales cannot use the E8M0 NaN code")
    elif scale.dtype == torch.float8_e8m0fnu:
        raw = scale.view(torch.uint8)
        if bool((raw == 255).any()):
            raise ValueError("MXFP4 scales cannot use the E8M0 NaN code")


def _decode_fp8_rows(weight, scale, start, count):
    stop = start + count
    values = weight[start:stop].float()
    scales = _scale_values(scale)
    for row_block in range(start // _FP8_BLOCK, (stop - 1) // _FP8_BLOCK + 1):
        lo = max(start, row_block * _FP8_BLOCK)
        hi = min(stop, (row_block + 1) * _FP8_BLOCK)
        for col_block in range(scale.shape[1]):
            col_start = col_block * _FP8_BLOCK
            col_stop = min(col_start + _FP8_BLOCK, values.shape[1])
            if col_start >= values.shape[1]:
                break
            values[lo - start : hi - start, col_start:col_stop] *= scales[row_block, col_block]
    return values


def _decode_mxfp4_rows(weight, scale, start, count, dtype):
    _validate_scale_codes(scale)
    return decode_e2m1_rows(weight[start:start + count], scale[start:start + count], dtype, block_size=_MXFP4_BLOCK)


class ErnieRMSNorm(nn.Module):
    def __init__(self, width, eps, dtype, weight_dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(width, dtype=weight_dtype or dtype))

    def forward(self, x):
        values = x.float()
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


class ErniePackedLinear(ForwardDtypeLockMixin, nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        *,
        fp4=False,
        groups=1,
        rounded_input=True,
    ):
        super().__init__()
        if groups < 1 or out_features % groups:
            raise ValueError("Packed linear output width must divide across groups")
        if fp4 and (in_features % _MXFP4_BLOCK or groups != 1):
            raise ValueError("MXFP4 projections require one group and 32-element alignment")
        self.in_features = in_features
        self.out_features = out_features
        self.groups = groups
        self.rank = out_features // groups
        self.fp4 = fp4
        self.rounded_input = rounded_input
        if fp4:
            self.register_buffer("weight", torch.empty(out_features, in_features // 2, dtype=torch.int8))
            self.register_buffer("scale", torch.empty(out_features, in_features // _MXFP4_BLOCK, dtype=torch.float8_e8m0fnu))
        else:
            self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn))
            self.register_buffer(
                "scale",
                torch.empty(
                    (out_features + _FP8_BLOCK - 1) // _FP8_BLOCK,
                    (in_features + _FP8_BLOCK - 1) // _FP8_BLOCK,
                    dtype=torch.float8_e8m0fnu,
                ),
            )

    def decode_weight(self, dtype=None):
        target = torch.float32 if dtype is None else dtype
        if self.fp4:
            _validate_scale_codes(self.scale)
            return decode_e2m1_rows(self.weight, self.scale, target, block_size=_MXFP4_BLOCK)
        values = _decode_fp8_rows(self.weight, self.scale, 0, self.out_features)
        return values.to(target)

    def decode_rows(self, start, count, dtype=None):
        target = torch.float32 if dtype is None else dtype
        if self.fp4:
            _validate_scale_codes(self.scale)
            return decode_e2m1_rows(
                self.weight[start:start + count],
                self.scale[start:start + count],
                target,
                block_size=_MXFP4_BLOCK,
            )
        return _decode_fp8_rows(self.weight, self.scale, start, count).to(target)

    def _project_fp8(self, x, start, count):
        if self.rounded_input:
            x = fp8_roundtrip(x)
        outputs = []
        for row_block in range(start // _FP8_BLOCK, (start + count - 1) // _FP8_BLOCK + 1):
            lo = max(start, row_block * _FP8_BLOCK)
            hi = min(start + count, (row_block + 1) * _FP8_BLOCK)
            weight = _decode_fp8_rows(self.weight, self.scale, lo, hi - lo).to(x.dtype)
            outputs.append(F.linear(x, weight))
        if len(outputs) == 1:
            return outputs[0]
        return torch.cat(outputs, dim=-1)

    def _project_fp4(self, x):
        outputs = []
        step = max(1, min(64, self.out_features))
        for start in range(0, self.out_features, step):
            count = min(step, self.out_features - start)
            weight = _decode_mxfp4_rows(self.weight, self.scale, start, count, x.dtype)
            outputs.append(F.linear(x, weight))
        if len(outputs) == 1:
            return outputs[0]
        return torch.cat(outputs, dim=-1)

    def forward(self, x):
        if self.fp4:
            return self._project_fp4(x)
        if self.groups == 1:
            return self._project_fp8(x, 0, self.out_features)
        if x.shape[-2] != self.groups or x.shape[-1] != self.in_features:
            raise ValueError("Grouped projection input must have shape (..., groups, group_width)")
        outputs = [
            self._project_fp8(x[..., group, :], group * self.rank, self.rank)
            for group in range(self.groups)
        ]
        return torch.cat(outputs, dim=-1)


class ErnieHyperConnection(nn.Module):
    def __init__(self, streams, hidden_size, rms_eps, hc_eps, sinkhorn_iters):
        super().__init__()
        self.streams = streams
        self.rms_eps = rms_eps
        self.eps = hc_eps
        self.sinkhorn_iters = sinkhorn_iters
        mixes = streams * (streams + 2)
        self.fn = nn.Parameter(torch.empty(mixes, streams * hidden_size, dtype=torch.float32))
        self.base = nn.Parameter(torch.empty(mixes, dtype=torch.float32))
        self.scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

    def mix(self, residual):
        flat = residual.flatten(-2).float()
        inv_rms = 1.0 / (flat.square().mean(dim=-1, keepdim=True).sqrt() + self.rms_eps)
        mixes = F.linear(flat, self.fn) * inv_rms
        pre, post, residual_mix = mixes.split((self.streams, self.streams, self.streams * self.streams), dim=-1)
        pre_base, post_base, mix_base = self.base.split(
            (self.streams, self.streams, self.streams * self.streams),
        )
        pre = torch.sigmoid(pre * self.scale[0] + pre_base) + self.eps
        post = 2.0 * torch.sigmoid(post * self.scale[1] + post_base)
        comb = residual_mix * self.scale[2] + mix_base
        comb = comb.unflatten(-1, (self.streams, self.streams))
        comb = comb.softmax(dim=-1) + self.eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + self.eps)
        for _ in range(self.sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + self.eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + self.eps)
        return pre, post, comb

    @staticmethod
    def combine(residual, pre):
        return (residual.float() * pre.unsqueeze(-1)).sum(dim=-2).to(residual.dtype)

    @staticmethod
    def expand(branch, residual, post, comb):
        mixed = torch.einsum("...ij,...ih->...jh", comb, residual.float())
        result = post.unsqueeze(-1) * branch.float().unsqueeze(-2) + mixed
        return result.to(branch.dtype)

    def pre_norm(self, residual, norm):
        pre, post, comb = self.mix(residual)
        return norm(self.combine(residual, pre)), post, comb

    def post(self, branch, residual, post, comb):
        return self.expand(branch, residual, post, comb)


class ErnieMHCCollapse(nn.Module):
    def __init__(self, streams, hidden_size, rms_eps, hc_eps):
        super().__init__()
        self.rms_eps = rms_eps
        self.hc_eps = hc_eps
        self.fn = nn.Parameter(torch.empty(streams, streams * hidden_size, dtype=torch.float32))
        self.base = nn.Parameter(torch.empty(streams, dtype=torch.float32))
        self.scale = nn.Parameter(torch.empty(1, dtype=torch.float32))

    def forward(self, hidden):
        flat = hidden.flatten(-2).float()
        inv_rms = 1.0 / (flat.square().mean(dim=-1, keepdim=True).sqrt() + self.rms_eps)
        mixes = F.linear(flat, self.fn) * inv_rms
        pre = torch.sigmoid(mixes * self.scale + self.base) + self.hc_eps
        return (hidden.float() * pre.unsqueeze(-1)).sum(dim=-2).to(hidden.dtype)


def situ(gate, up, beta, linear_beta):
    values = gate.float()
    linear = up.float()
    result = (
        beta * torch.tanh(values / beta)
        * torch.sigmoid(values)
        * linear_beta * torch.tanh(linear / linear_beta)
    )
    return result.to(gate.dtype)


class ErnieDenseMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, beta, linear_beta):
        super().__init__()
        self.gate = ErniePackedLinear(hidden_size, intermediate_size)
        self.up = ErniePackedLinear(hidden_size, intermediate_size)
        self.down = ErniePackedLinear(intermediate_size, hidden_size)
        self.beta = beta
        self.linear_beta = linear_beta

    def forward(self, x):
        gate = self.gate(x)
        up = self.up(x)
        return self.down(situ(gate, up, self.beta, self.linear_beta))


class ErnieExpert(nn.Module):
    def __init__(self, hidden_size, intermediate_size, beta, linear_beta):
        super().__init__()
        self.gate = ErniePackedLinear(hidden_size, intermediate_size, fp4=True, rounded_input=False)
        self.up = ErniePackedLinear(hidden_size, intermediate_size, fp4=True, rounded_input=False)
        self.down = ErniePackedLinear(intermediate_size, hidden_size, fp4=True, rounded_input=False)
        self.beta = beta
        self.linear_beta = linear_beta

    def forward(self, x):
        gate = self.gate(x)
        up = self.up(x)
        return self.down(situ(gate, up, self.beta, self.linear_beta))


class ErnieRouter(nn.Module):
    def __init__(self, hidden_size, experts, experts_per_token, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(experts, hidden_size, dtype=dtype))
        self.weight_1 = nn.Parameter(torch.empty(experts, hidden_size, dtype=dtype))
        self.e_score_correction_bias = nn.Parameter(torch.zeros(experts, dtype=torch.float32))
        self.routed_scaling_factor = nn.Parameter(torch.ones(experts, dtype=torch.float32), requires_grad=False)
        self.top_k = experts_per_token

    def forward(self, x):
        values = x.float()
        scores = torch.sigmoid(F.linear(values, self.weight.float())) + torch.sigmoid(
            F.linear(values, self.weight_1.float())
        )
        selection = scores + self.e_score_correction_bias
        indices = torch.sort(selection, dim=-1, descending=True, stable=True).indices[..., :self.top_k]
        weights = scores.gather(-1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.routed_scaling_factor[indices]
        return indices, weights


class ErnieLatentMoE(nn.Module):
    _route_owner = None

    def __init__(self, config, dtype):
        super().__init__()

        self.router = ErnieRouter(config.hidden_size, config.experts, config.experts_per_token, dtype)
        self.fc1_latent_proj = ErniePackedLinear(config.hidden_size, config.moe_latent_size)
        self.latent_norm = ErnieRMSNorm(config.moe_latent_size, config.rms_norm_eps, dtype)
        self.fc2_latent_proj = ErniePackedLinear(config.moe_latent_size, config.hidden_size)
        self.experts = nn.ModuleList(
            ErnieExpert(
                config.moe_latent_size,
                config.moe_intermediate_size,
                config.activation_situ_beta,
                config.activation_situ_linear_beta,
            )
            for _ in range(config.experts)
        )
        self.shared_experts = ErnieDenseMLP(
            config.hidden_size,
            config.moe_intermediate_size,
            config.activation_situ_beta,
            config.activation_situ_linear_beta,
        )

    def forward(self, hidden):
        shape = hidden.shape
        x = hidden.reshape(-1, shape[-1])
        latent = self.fc1_latent_proj(x)
        indices, weights = self.router(x)
        result = torch.zeros_like(latent, dtype=torch.float32)
        for expert in sorted(indices.unique().tolist()):
            rows, slots = torch.where(indices == expert)
            values = self.experts[expert](latent[rows])
            weighted = values.float() * weights[rows, slots].unsqueeze(-1)
            result.index_add_(0, rows, weighted)
        routed = self.fc2_latent_proj(self.latent_norm(result.to(x.dtype)))
        shared = self.shared_experts(x)
        return (routed + shared).reshape(shape)


def multimax(logits, ranges, ts):
    values = logits.float()
    r0, r1, r2, r3 = ranges.float()
    t0, t1, t2, t3 = ts.float()
    dtype = logits.dtype

    def rounded(value):
        return value.to(dtype).float()

    lower = rounded(F.relu(r0 - values))
    upper = rounded(F.relu(values - r1))
    lower_sq = rounded(F.relu(r2 - values))
    upper_sq = rounded(F.relu(values - r3))
    out = rounded(values)
    out = rounded(out + rounded(t0 * lower))
    out = rounded(out + rounded(t1 * upper))
    out = rounded(out + rounded(t2 * rounded(lower_sq * lower_sq)))
    out = rounded(out + rounded(t3 * rounded(upper_sq * upper_sq)))
    return out.to(dtype)


class ErnieOutputHead(nn.Module):
    def __init__(self, hidden_size, vocab_size, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size, dtype=dtype))
        self.register_buffer("multimax_ranges", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("multimax_ts", torch.zeros(4, dtype=torch.float32))

    def raw_logits(self, hidden):
        flat = hidden.reshape(-1, hidden.shape[-1]).float()
        rows = self.weight.shape[0]
        step = 8192
        chunks = [
            F.linear(flat, self.weight[start : min(start + step, rows)].float())
            for start in range(0, rows, step)
        ]
        logits = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)
        return logits.reshape(*hidden.shape[:-1], rows)

    def forward(self, hidden):
        return multimax(self.raw_logits(hidden), self.multimax_ranges, self.multimax_ts)
