# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dense VITS latent transforms, stochastic durations and waveform decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


def _same_convolution(in_channels, out_channels, kernel, *, dilation=1, groups=1):
    return nn.Conv1d(in_channels, out_channels, kernel, dilation=dilation, groups=groups,
                     padding=(kernel - 1) * dilation // 2)


class VitsWaveNet(nn.Module):
    def __init__(self, config, depth):
        super().__init__()
        width = config.hidden_size
        self.dropout = nn.Dropout(config.wavenet_dropout)
        self.in_layers = nn.ModuleList(
            weight_norm(_same_convolution(width, 2 * width, config.wavenet_kernel_size,
                                         dilation=config.wavenet_dilation_rate ** layer))
            for layer in range(depth)
        )
        self.res_skip_layers = nn.ModuleList(
            weight_norm(nn.Conv1d(width, width if layer == depth - 1 else 2 * width, 1))
            for layer in range(depth)
        )

    def forward(self, state, mask):
        accumulated = torch.zeros_like(state)
        for kernel, project in zip(self.in_layers, self.res_skip_layers, strict=True):
            signal, gate = kernel(state).chunk(2, dim=1)
            values = project(self.dropout(signal.tanh() * gate.sigmoid()))
            if values.size(1) != state.size(1):
                residual, values = values.chunk(2, dim=1)
                state = (state + residual) * mask
            accumulated = accumulated + values
        return accumulated * mask


class VitsPosteriorEncoder(nn.Module):
    """Retain the published training parameters in dense checkpoint exports."""

    def __init__(self, config):
        super().__init__()
        self.conv_pre = nn.Conv1d(config.spectrogram_bins, config.hidden_size, 1)
        self.wavenet = VitsWaveNet(config, config.posterior_encoder_num_wavenet_layers)
        self.conv_proj = nn.Conv1d(config.hidden_size, 2 * config.flow_size, 1)


class VitsCoupling(nn.Module):
    def __init__(self, config):
        super().__init__()
        half = config.flow_size // 2
        self.conv_pre = nn.Conv1d(half, config.hidden_size, 1)
        self.wavenet = VitsWaveNet(config, config.prior_encoder_num_wavenet_layers)
        self.conv_post = nn.Conv1d(config.hidden_size, half, 1)

    def forward(self, state, mask):
        anchor, delta = state.chunk(2, dim=1)
        mean = self.conv_post(self.wavenet(self.conv_pre(anchor) * mask, mask)) * mask
        return torch.cat((anchor, (delta - mean) * mask), dim=1)


class VitsLatentFlow(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.flows = nn.ModuleList(VitsCoupling(config) for _ in range(config.prior_encoder_num_flows))

    def forward(self, state, mask):
        for layer in reversed(self.flows):
            state = layer(state.flip((1,)), mask)
        return state


class VitsVocoderResidual(nn.Module):
    def __init__(self, width, kernel, dilations, slope):
        super().__init__()
        self.slope = slope
        self.convs1 = nn.ModuleList(_same_convolution(width, width, kernel, dilation=d) for d in dilations)
        self.convs2 = nn.ModuleList(_same_convolution(width, width, kernel) for _ in dilations)

    def forward(self, state):
        for dilated, regular in zip(self.convs1, self.convs2, strict=True):
            branch = F.leaky_relu(state, self.slope)
            branch = F.leaky_relu(dilated(branch), self.slope)
            state = state + regular(branch)
        return state


class VitsVocoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.upsample_initial_channel
        self.conv_pre = _same_convolution(config.flow_size, width, 7)
        self.upsampler = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        self.branches = len(config.resblock_kernel_sizes)
        self.slope = config.leaky_relu_slope
        for stride, kernel in zip(config.upsample_rates, config.upsample_kernel_sizes, strict=True):
            self.upsampler.append(nn.ConvTranspose1d(width, width // 2, kernel, stride=stride,
                                                      padding=(kernel - stride) // 2))
            width //= 2
            self.resblocks.extend(
                VitsVocoderResidual(width, k, d, self.slope)
                for k, d in zip(config.resblock_kernel_sizes, config.resblock_dilation_sizes, strict=True)
            )
        self.conv_post = nn.Conv1d(width, 1, 7, padding=3, bias=False)

    def forward(self, state):
        state = self.conv_pre(state)
        for index, upsample in enumerate(self.upsampler):
            state = upsample(F.leaky_relu(state, self.slope))
            start = index * self.branches
            state = sum(block(state) for block in self.resblocks[start:start + self.branches]) / self.branches
        return self.conv_post(F.leaky_relu(state)).tanh()


class VitsDurationResidual(nn.Module):
    def __init__(self, config, dropout=0):
        super().__init__()
        width = config.hidden_size
        kernel = config.duration_predictor_kernel_size
        depth = config.depth_separable_num_layers
        self.convs_dilated = nn.ModuleList(
            _same_convolution(width, width, kernel, groups=width, dilation=kernel ** i)
            for i in range(depth)
        )
        self.convs_pointwise = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in range(depth))
        self.norms_1 = nn.ModuleList(nn.LayerNorm(width) for _ in range(depth))
        self.norms_2 = nn.ModuleList(nn.LayerNorm(width) for _ in range(depth))
        self.dropout = nn.Dropout(dropout)

    def forward(self, state, mask):
        for depthwise, mix, norm_in, norm_out in zip(
            self.convs_dilated, self.convs_pointwise, self.norms_1, self.norms_2, strict=True,
        ):
            values = F.gelu(norm_in(depthwise(state * mask).transpose(1, 2))).transpose(1, 2)
            values = F.gelu(norm_out(mix(values).transpose(1, 2))).transpose(1, 2)
            state = state + self.dropout(values)
        return state * mask


def invert_duration_spline(values, widths, heights, interior_slopes, bound):
    """Invert the monotone rational-quadratic bins, with linear unit-slope tails."""
    promotes = values.dtype in (torch.float16, torch.bfloat16)
    if promotes:
        values, widths, heights, interior_slopes = (x.float() for x in (values, widths, heights, interior_slopes))
    floor = 0.001
    bins = widths.size(-1)

    def knots(weights):
        shares = floor + (1 - floor * bins) * weights.softmax(dim=-1)
        return F.pad((2 * bound) * shares.cumsum(dim=-1)[..., :-1] - bound, (1, 0), value=-bound)

    x_knots, y_knots = knots(widths), knots(heights)
    active = values.abs() <= bound
    occupied = (values.unsqueeze(-1) >= y_knots).sum(-1).sub(1).clamp(0, bins - 1).unsqueeze(-1)
    slopes = F.pad(F.softplus(interior_slopes) + floor, (1, 1), value=1)

    def select(rows, offset=0):
        return rows.gather(-1, occupied + offset).squeeze(-1)

    x0, y0 = select(x_knots), select(y_knots)
    dx = select(F.pad(x_knots, (0, 1), value=bound), 1) - x0
    dy = select(F.pad(y_knots, (0, 1), value=bound), 1) - y0
    left, right = select(slopes), select(slopes, 1)
    secant = dy / dx
    distance = values.clamp(-bound, bound) - y0
    mixed = distance * (left + right - 2 * secant)
    a = dy * (secant - left) + mixed
    b = dy * left - mixed
    c = -distance * secant
    root = (2 * c) / (-b - (b.square() - (4 * a) * c).clamp_min(0).sqrt())
    return torch.where(active, x0 + root * dx, values)


class VitsDurationCoupling(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.width = config.hidden_size
        self.bins = config.duration_predictor_flow_bins
        self.bound = config.duration_predictor_tail_bound
        self.conv_pre = nn.Conv1d(1, self.width, 1)
        self.conv_dds = VitsDurationResidual(config)
        self.conv_proj = nn.Conv1d(self.width, 3 * self.bins - 1, 1)

    def forward(self, state, mask, context):
        anchor, transformed = state.chunk(2, dim=1)
        features = self.conv_dds(self.conv_pre(anchor) + context, mask)
        params = (self.conv_proj(features) * mask).transpose(1, 2)
        widths, heights, slopes = params.split((self.bins, self.bins, self.bins - 1), dim=-1)
        scale = math.sqrt(self.width)
        restored = invert_duration_spline(transformed[:, 0], widths / scale, heights / scale, slopes, self.bound)
        return torch.cat((anchor, restored.unsqueeze(1).to(anchor)), dim=1) * mask


class VitsDurationAffine(nn.Module):
    def __init__(self):
        super().__init__()
        self.translate = nn.Parameter(torch.zeros(2, 1))
        self.log_scale = nn.Parameter(torch.zeros(2, 1))

    def forward(self, values, mask):
        return (values - self.translate) * (-self.log_scale).exp() * mask


class VitsDuration(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.conv_pre = nn.Conv1d(width, width, 1)
        self.conv_dds = VitsDurationResidual(config, config.duration_predictor_dropout)
        self.conv_proj = nn.Conv1d(width, width, 1)
        self.flows = self._flow_list(config)
        self.post_conv_pre = nn.Conv1d(1, width, 1)
        self.post_conv_dds = VitsDurationResidual(config, config.duration_predictor_dropout)
        self.post_conv_proj = nn.Conv1d(width, width, 1)
        self.post_flows = self._flow_list(config)

    @staticmethod
    def _flow_list(config):
        return nn.ModuleList([VitsDurationAffine(), *(
            VitsDurationCoupling(config) for _ in range(config.duration_predictor_num_flows)
        )])

    def forward(self, states, mask, noise_scale):
        context = self.conv_proj(self.conv_dds(self.conv_pre(states.detach()), mask)) * mask
        latent = torch.randn(states.size(0), 2, states.size(-1), device="cpu", dtype=torch.float32).to(states) * noise_scale
        # The first spline coupling supplies the discarded channel of the inverse.
        for flow in reversed(self.flows[2:]):
            latent = flow(latent.flip((1,)), mask, context)
        return self.flows[0](latent.flip((1,)), mask)[:, :1]
