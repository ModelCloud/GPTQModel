"""Waveform synthesis from speech codec tokens using conditional flow and BigVGAN."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE

from ...runtime import initialization as init
from ..gemma3.modeling_gemma3 import apply_rotary_pos_emb
from ..lfm2.modeling_lfm2 import Lfm2RotaryEmbedding
from .base import Qwen2_5OmniModelBase
from .configuration_qwen2_5_omni import Qwen2_5OmniBigVGANConfig, Qwen2_5OmniDiTConfig, Qwen2_5OmniToken2WavConfig


def lowpass_filter(size, ratio, device=None):
    width = 0.6 / ratio
    attenuation = 2.285 * (size // 2 - 1) * math.pi * 4 * width + 7.95
    if attenuation > 50:
        beta = 0.1102 * (attenuation - 8.7)
    elif attenuation >= 21:
        beta = 0.5842 * (attenuation - 21) ** 0.4 + 0.07886 * (attenuation - 21)
    else:
        beta = 0.0
    window = torch.kaiser_window(size, periodic=False, beta=beta, device=device)
    time = torch.arange(size, device=device) - (size - 1) / 2
    filt = torch.sinc(time / ratio) * window / ratio
    return (filt / filt.sum()).reshape(1, 1, -1)


class SnakeBeta(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(width))
        self.beta = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        a = self.alpha.exp()[None, :, None]
        b = self.beta.exp()[None, :, None]
        return x + (1 / (b + 1e-9)) * (x * a).sin().square()


class Resample(nn.Module):
    def __init__(self, up, ratio=2, size=12):
        super().__init__()
        self.up = up
        self.ratio = ratio
        self.size = size
        self.register_buffer("filter", lowpass_filter(size, ratio), persistent=False)

    def forward(self, x):
        f = self.filter.expand(x.size(1), 1, -1)
        if self.up:
            pad = self.size // self.ratio - 1
            left = pad * self.ratio + (self.size - self.ratio) // 2
            right = pad * self.ratio + (self.size - self.ratio + 1) // 2
            x = F.conv_transpose1d(F.pad(x, (pad, pad), mode="replicate"), f, stride=self.ratio, groups=x.size(1))
            return self.ratio * x[..., left:-right]
        x = F.pad(x, ((self.size - 1) // 2, self.size // 2), mode="replicate")
        return F.conv1d(x, f, stride=self.ratio, groups=x.size(1))


class AntiAliasedActivation(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.act = SnakeBeta(width)
        self.upsample = Resample(True)
        self.downsample = Resample(False)

    def forward(self, x):
        return self.downsample(self.act(self.upsample(x)))


class AMPBlock(nn.Module):
    def __init__(self, width, kernel, dilations):
        super().__init__()
        self.convs1 = nn.ModuleList(
            nn.Conv1d(width, width, kernel, dilation=d, padding=d * (kernel - 1) // 2) for d in dilations
        )
        self.convs2 = nn.ModuleList(nn.Conv1d(width, width, kernel, padding=(kernel - 1) // 2) for _ in dilations)
        self.activations = nn.ModuleList(AntiAliasedActivation(width) for _ in range(2 * len(dilations)))

    def forward(self, x):
        for i, (a, b) in enumerate(zip(self.convs1, self.convs2)):
            y = a(self.activations[2 * i](x))
            x = x + b(self.activations[2 * i + 1](y))
        return x


class Qwen2_5OmniToken2WavBigVGANModel(Qwen2_5OmniModelBase):
    config_class = Qwen2_5OmniBigVGANConfig

    def __init__(self, config):
        super().__init__(config)
        c = config
        self.num_residual_blocks = len(c.resblock_kernel_sizes)
        self.num_upsample_layers = len(c.upsample_rates)
        width = c.upsample_initial_channel
        self.conv_pre = nn.Conv1d(c.mel_dim, width, 7, padding=3)
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        for stride, kernel in zip(c.upsample_rates, c.upsample_kernel_sizes):
            self.ups.append(
                nn.ModuleList(
                    [nn.ConvTranspose1d(width, width // 2, kernel, stride=stride, padding=(kernel - stride) // 2)]
                )
            )
            width //= 2
            self.resblocks.extend(
                AMPBlock(width, k, d) for k, d in zip(c.resblock_kernel_sizes, c.resblock_dilation_sizes)
            )
        self.activation_post = AntiAliasedActivation(width)
        self.conv_post = nn.Conv1d(width, 1, 7, padding=3, bias=False)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Resample):
            init.copy_(module.filter, lowpass_filter(module.size, module.ratio, module.filter.device))
        if isinstance(module, SnakeBeta):
            init.zeros_(module.alpha)
            init.zeros_(module.beta)

    def normalize_spectrogram(self, spectrogram, max_value, min_db):
        return ((2 * max_value) * (spectrogram - min_db) / (-min_db) - max_value).clamp(-max_value, max_value)

    def amplitude_to_db(self, amplitude, min_db_level):
        return 20 * torch.log10(amplitude.clamp_min(10 ** (min_db_level / 20)))

    def process_mel_spectrogram(self, mel_spectrogram):
        return self.normalize_spectrogram(self.amplitude_to_db(mel_spectrogram.exp(), -115) - 20, 1, -115)

    def forward(self, mel_spectrogram, **kwargs):
        x = self.conv_pre(self.process_mel_spectrogram(mel_spectrogram))
        for i, upsample in enumerate(self.ups):
            x = upsample[0](x)
            group = self.resblocks[i * self.num_residual_blocks : (i + 1) * self.num_residual_blocks]
            x = sum(block(x) for block in group) / len(group)
        return self.conv_post(self.activation_post(x)).clamp(-1, 1).squeeze()


class TimeDelayNetBlock(nn.Module):
    def __init__(self, inputs, outputs, kernel, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(inputs, outputs, kernel, dilation=dilation, padding="same", padding_mode="reflect")
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(self.conv(x))


class Res2NetBlock(nn.Module):
    def __init__(self, width, kernel, dilation, scale):
        super().__init__()
        self.scale = scale
        self.blocks = nn.ModuleList(
            TimeDelayNetBlock(width // scale, width // scale, kernel, dilation) for _ in range(scale - 1)
        )

    def forward(self, x):
        chunks = x.chunk(self.scale, dim=1)
        values = [chunks[0]]
        for i, (block, chunk) in enumerate(zip(self.blocks, chunks[1:])):
            values.append(block(chunk if i == 0 else chunk + values[-1]))
        return torch.cat(values, dim=1)


def pointwise(inputs, outputs):
    return nn.Conv1d(inputs, outputs, 1, padding="same", padding_mode="reflect")


class SqueezeExcitationBlock(nn.Module):
    def __init__(self, width, se_width):
        super().__init__()
        self.conv1 = pointwise(width, se_width)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = pointwise(se_width, width)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return x * self.sigmoid(self.conv2(self.relu(self.conv1(x.mean(-1, keepdim=True)))))


class SqueezeExcitationRes2NetBlock(nn.Module):
    def __init__(self, inputs, outputs, kernel, dilation, scale, se_width):
        super().__init__()
        self.tdnn1 = TimeDelayNetBlock(inputs, outputs, 1)
        self.res2net_block = Res2NetBlock(outputs, kernel, dilation, scale)
        self.tdnn2 = TimeDelayNetBlock(outputs, outputs, 1)
        self.se_block = SqueezeExcitationBlock(outputs, se_width)
        self.shortcut = pointwise(inputs, outputs) if inputs != outputs else None

    def forward(self, x):
        y = self.se_block(self.tdnn2(self.res2net_block(self.tdnn1(x))))
        return y + (x if self.shortcut is None else self.shortcut(x))


class AttentiveStatisticsPooling(nn.Module):
    def __init__(self, width, attn):
        super().__init__()
        self.tdnn = TimeDelayNetBlock(3 * width, attn, 1)
        self.tanh = nn.Tanh()
        self.conv = pointwise(attn, width)

    def forward(self, x):
        def stats(weight):
            mean = (x * weight).sum(-1, keepdim=True)
            std = ((x - mean).square() * weight).sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
            return mean, std

        mean, std = stats(torch.ones_like(x[:, :1]) / x.shape[-1])
        context = torch.cat((x, mean.expand_as(x), std.expand_as(x)), dim=1)
        weights = self.conv(self.tanh(self.tdnn(context))).softmax(-1)
        return torch.cat(stats(weights), dim=1)


class SpeakerEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        widths = c.enc_channels
        self.blocks = nn.ModuleList(
            [TimeDelayNetBlock(c.mel_dim, widths[0], c.enc_kernel_sizes[0], c.enc_dilations[0])]
        )
        for i in range(1, len(widths) - 1):
            self.blocks.append(
                SqueezeExcitationRes2NetBlock(
                    widths[i - 1],
                    widths[i],
                    c.enc_kernel_sizes[i],
                    c.enc_dilations[i],
                    c.enc_res2net_scale,
                    c.enc_se_channels,
                )
            )
        self.mfa = TimeDelayNetBlock(widths[-1], widths[-1], c.enc_kernel_sizes[-1], c.enc_dilations[-1])
        self.asp = AttentiveStatisticsPooling(widths[-1], c.enc_attention_channels)
        self.fc = pointwise(2 * widths[-1], c.enc_dim)

    def forward(self, hidden_states):
        x = hidden_states.transpose(1, 2)
        states = []
        for block in self.blocks:
            x = block(x)
            states.append(x)
        return self.fc(self.asp(self.mfa(torch.cat(states[1:], dim=1)))).squeeze(-1)


class DiTInputEmbedding(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj = nn.Linear(c.mel_dim + c.enc_dim + c.enc_emb_dim + c.emb_dim, c.hidden_size)
        self.spk_encoder = SpeakerEncoder(c)

    def forward(
        self,
        hidden_states,
        speaker_embedding,
        condition_vector,
        code_embed,
        drop_audio_cond=False,
        code_embed_uncond=None,
        apply_cfg=True,
    ):
        x = hidden_states
        s = speaker_embedding
        c = condition_vector
        if drop_audio_cond and not apply_cfg:
            s, c = torch.zeros_like(s), torch.zeros_like(c)
        if apply_cfg:
            x = torch.cat((x, x))
            s = torch.cat((s, torch.zeros_like(s)))
            c = torch.cat((c, torch.zeros_like(c)))
            code_embed = torch.cat((code_embed, code_embed_uncond))
        encoded = self.spk_encoder(c)[:, None].expand(-1, x.size(1), -1)
        return self.proj(torch.cat((x, encoded, code_embed, s), dim=-1))


class DiTCodecEmbedding(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.codec_embed = nn.Embedding(c.embeds + 1, c.emb_dim)
        self.repeats = c.repeats

    def forward(self, code, drop_code=False):
        return self.codec_embed(torch.zeros_like(code) if drop_code else code).repeat_interleave(self.repeats, dim=1)


class SinusPositionEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, scale=1000):
        half = self.dim // 2
        freq = torch.exp(torch.arange(half, device=x.device) * (-math.log(10000) / (half - 1)))
        angles = scale * x[:, None] * freq[None]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class DiTTimestepEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.time_embed = SinusPositionEmbedding(256)
        self.time_mlp = nn.ModuleList([nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width)])

    def forward(self, timestep):
        x = self.time_embed(timestep).to(self.time_mlp[0].weight.dtype)
        for layer in self.time_mlp:
            x = layer(x)
        return x


class AdaptiveNorm(nn.Module):
    def __init__(self, width, final=False):
        super().__init__()
        self.final = final
        self.silu = nn.SiLU()
        self.linear = nn.Linear(width, width * (2 if final else 6))
        self.norm = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)

    def forward(self, x, emb):
        if self.final:
            scale, shift = self.linear(self.silu(emb)).chunk(2, dim=-1)
            return self.norm(x) * (1 + scale[:, None]) + shift[:, None]
        shift, scale, gate, ff_shift, ff_scale, ff_gate = self.linear(self.silu(emb)).chunk(6, dim=-1)
        return self.norm(x) * (1 + scale[:, None]) + shift[:, None], gate, ff_shift, ff_scale, ff_gate


class DiTAttn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn_heads = c.attn_heads
        width = c.head_dim * self.attn_heads
        self.q = nn.Linear(c.hidden_size, width)
        self.k = nn.Linear(c.hidden_size, width)
        self.v = nn.Linear(c.hidden_size, width)
        self.out = nn.ModuleList([nn.Linear(width, c.hidden_size), nn.Dropout(c.dropout)])

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None):
        x = hidden_states

        def heads(proj):
            return proj(x).reshape(*x.shape[:2], self.attn_heads, -1).transpose(1, 2)

        q, k, v = heads(self.q), heads(self.k), heads(self.v)
        if position_embeddings is not None:

            def reorder(first):
                return torch.cat((first[..., ::2], first[..., 1::2]), dim=-1)

            qr, kr = apply_rotary_pos_emb(reorder(q[:, :1]), reorder(k[:, :1]), *position_embeddings)
            q = torch.cat((qr, q[:, 1:]), dim=1)
            k = torch.cat((kr, k[:, 1:]), dim=1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        return self.out[1](self.out[0](y.transpose(1, 2).reshape(x.size(0), x.size(1), -1)))


class DiTMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        middle = c.hidden_size * c.ff_mult
        self.ff = nn.ModuleList(
            [
                nn.Linear(c.hidden_size, middle),
                nn.GELU(approximate="tanh"),
                nn.Dropout(c.dropout),
                nn.Linear(middle, c.hidden_size),
            ]
        )

    def forward(self, x):
        for layer in self.ff:
            x = layer(x)
        return x


class DiTDecoderLayer(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.look_ahead_block = int(i in c.look_ahead_layers)
        self.look_backward_block = int(i in c.look_backward_layers)
        self.attn_norm = AdaptiveNorm(c.hidden_size)
        self.self_attn = DiTAttn(c)
        self.ff_norm = nn.LayerNorm(c.hidden_size, eps=1e-6, elementwise_affine=False)
        self.mlp = DiTMLP(c)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        from gptqmodel_torch.attention_keys import canonicalize_attn_key

        for external_name, canonical_name in (("attn.", "self_attn."), ("ff.", "mlp.")):
            external = prefix + external_name
            canonical = prefix + canonical_name
            for key in [name for name in state_dict if name.startswith(external)]:
                renamed = canonical + key[len(external):]
                if external_name == "attn.":
                    renamed = canonicalize_attn_key(renamed)
                state_dict[renamed] = state_dict.pop(key)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, hidden_states, timestep, position_embeddings=None, block_diff=None):
        norm, gate, shift, scale, ff_gate = self.attn_norm(hidden_states, timestep)
        mask = (block_diff >= -self.look_backward_block) & (block_diff <= self.look_ahead_block)
        x = hidden_states + gate[:, None] * self.self_attn(norm, position_embeddings, mask)
        return x + ff_gate[:, None] * self.mlp(self.ff_norm(x) * (1 + scale[:, None]) + shift[:, None])


class Qwen2_5OmniToken2WavDiTModel(Qwen2_5OmniModelBase):
    config_class = Qwen2_5OmniDiTConfig
    attn_features = Qwen2_5OmniModelBase.attn_features | {FEATURE.ATTN_SDPA}

    def __init__(self, config):
        super().__init__(config)
        self.mel_dim = config.mel_dim
        self.repeats = config.repeats
        self.time_embed = DiTTimestepEmbedding(config.hidden_size)
        self.text_embed = DiTCodecEmbedding(config)
        self.input_embed = DiTInputEmbedding(config)
        self.rotary_emb = Lfm2RotaryEmbedding(config)
        self.transformer_blocks = nn.ModuleList(DiTDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm_out = AdaptiveNorm(config.hidden_size, True)
        self.proj_out = nn.Linear(config.hidden_size, config.mel_dim)
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, Lfm2RotaryEmbedding):
            freq, _ = module.frequencies(None, module.inv_freq.device)
            init.copy_(module.inv_freq, freq)
            init.copy_(module.original_inv_freq, freq)
        else:
            super()._init_weights(module)

    def forward(
        self,
        hidden_states,
        condition_vector,
        speaker_embedding,
        quantized_code,
        time_step,
        drop_audio_conditioning=False,
        drop_code=False,
        apply_cfg=True,
        **kwargs,
    ):
        codec = self.text_embed(quantized_code, drop_code and not apply_cfg)
        uncond = self.text_embed(quantized_code, True) if apply_cfg else None
        x = self.input_embed(
            hidden_states, speaker_embedding, condition_vector, codec, drop_audio_conditioning, uncond, apply_cfg
        )
        times = time_step.reshape(-1)
        if times.numel() == 1:
            times = times.expand(x.size(0))
        elif apply_cfg:
            times = times.repeat(2)
        t = self.time_embed(times)
        length = x.size(1)
        indices = torch.arange(length, device=x.device)
        positions = self.rotary_emb(x, indices[None].expand(x.size(0), -1))
        block = indices // self.config.block_size
        diff = (block[None, :] - block[:, None]).expand(x.size(0), self.config.attn_heads, -1, -1)
        for layer in self.transformer_blocks:
            x = layer(x, t, positions, diff)
        return self.proj_out(self.norm_out(x, t))

    @torch.no_grad()
    def sample(
        self,
        conditioning_vector,
        reference_mel_spectrogram,
        quantized_code,
        num_steps=10,
        guidance_scale=0.5,
        sway_coefficient=-1.0,
    ):
        """Integrate the guided mel velocity with the fourth-order Runge–Kutta 3/8 rule."""
        batch, code_length = quantized_code.shape
        frames = code_length * self.repeats
        if frames > self.config.max_position_embeddings:
            raise ValueError(
                f"Requested mel length ({frames}) exceeds dit_config.max_position_embeddings ({self.config.max_position_embeddings})."
            )
        speaker = conditioning_vector[:, None, :].expand(-1, frames, -1)
        state = torch.randn(
            batch, frames, self.mel_dim, device=conditioning_vector.device, dtype=conditioning_vector.dtype
        )
        times = torch.linspace(0, 1, num_steps, device=state.device, dtype=state.dtype)
        if sway_coefficient is not None:
            times = times + sway_coefficient * (torch.cos(times * (torch.pi / 2)) - 1 + times)

        def velocity(time, mel):
            guided = guidance_scale >= 1e-5
            prediction = self(
                hidden_states=mel,
                quantized_code=quantized_code,
                speaker_embedding=speaker,
                condition_vector=reference_mel_spectrogram,
                time_step=time,
                apply_cfg=guided,
            )
            if guided:
                conditional, unconditional = prediction.chunk(2, dim=0)
                return conditional + (conditional - unconditional) * guidance_scale
            return prediction

        for start, end in zip(times[:-1], times[1:]):
            step = end - start
            first = velocity(start, state)
            second = velocity(start + step * (1 / 3), state + step * first * (1 / 3))
            third = velocity(start + step * (2 / 3), state + step * (second - first * (1 / 3)))
            fourth = velocity(end, state + step * (first - second + third))
            state = state + step * (first + 3 * (second + third) + fourth) / 8
        return state.transpose(1, 2)


class Qwen2_5OmniToken2WavModel(Qwen2_5OmniModelBase):
    config_class = Qwen2_5OmniToken2WavConfig

    def __init__(self, config):
        super().__init__(config)
        self.code2wav_dit_model = Qwen2_5OmniToken2WavDiTModel(config.dit_config)
        self.code2wav_bigvgan_model = Qwen2_5OmniToken2WavBigVGANModel(config.bigvgan_config)
        self.post_init()

    @torch.no_grad()
    def forward(
        self, code, conditioning, reference_mel, num_steps=10, guidance_scale=0.5, sway_coefficient=-1.0, **kwargs
    ):
        mel = self.code2wav_dit_model.sample(
            conditioning, reference_mel, code, num_steps, guidance_scale, sway_coefficient
        )
        return self.code2wav_bigvgan_model(mel)


__all__ = ["Qwen2_5OmniToken2WavDiTModel", "Qwen2_5OmniToken2WavBigVGANModel", "Qwen2_5OmniToken2WavModel"]
