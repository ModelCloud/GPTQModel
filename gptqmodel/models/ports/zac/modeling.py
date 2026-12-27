# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Synthesize mono speech from ZAC-1 semantic and residual acoustic codes."""

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Module):
    def __init__(self, width, inner):
        super().__init__()
        self.dwconv = nn.Module()
        self.dwconv.conv = nn.Conv1d(width, width, 7, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, inner)
        self.pwconv2 = nn.Linear(inner, width)

    def forward(self, x):
        h = self.dwconv.conv(F.pad(x, (6, 0))).transpose(1, 2)
        return x + self.pwconv2(F.gelu(self.pwconv1(self.norm(h)))).transpose(1, 2)


class Codebook(nn.Module):
    def __init__(self, cfg, width):
        super().__init__()
        self.codebook = nn.Embedding(cfg["codebook_size"], cfg["codebook_dim"])
        self.out_proj = nn.Conv1d(cfg["codebook_dim"], width, 1)

    def forward(self, ids):
        return self.out_proj(self.codebook(ids).transpose(1, 2))


class CodeDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["semantic_hidden_size"]
        self.semantic_quantizer = Codebook(cfg, width)
        self.semantic_head = nn.Module()
        self.semantic_head.layers = nn.Sequential(*(
            ConvBlock(width, cfg["semantic_head_intermediate_size"]) for _ in range(cfg["semantic_head_num_layers"])
        ))
        self.semantic_head.out_proj = nn.Conv1d(width, cfg["latent_size"], 1)
        self.acoustic_quantizer = nn.Module()
        self.acoustic_quantizer.quantizers = nn.ModuleList(
            Codebook(cfg, cfg["latent_size"]) for _ in range(cfg["num_codebooks"] - 1)
        )

    def forward(self, codes):
        books = self.acoustic_quantizer.quantizers
        if codes.ndim != 3 or codes.size(1) != len(books) + 1 or not codes.size(2):
            raise ValueError("Expected nonempty [batch, codebooks, frames] ZAC codes")
        semantic = self.semantic_quantizer(codes[:, 0])
        prediction = self.semantic_head.out_proj(self.semantic_head.layers(semantic))
        return prediction + sum(book(codes[:, i]) for i, book in enumerate(books, 1))


class LocalAttention(nn.Module):
    def __init__(self, width, cfg, window):
        super().__init__()
        self.dim = cfg["head_dim"]
        self.window = window
        self.lookahead = cfg.get("lookahead", 0)
        self.theta = cfg["rope_parameters"]["rope_theta"]
        for name in ("q", "k", "v", "out"):
            setattr(self, name, nn.Linear(width, width, bias=cfg["attention_bias"]))

    def forward(self, x):
        length = x.size(1)
        steps = torch.arange(length, device=x.device)
        freq = 1.0 / self.theta ** (torch.arange(0, self.dim, 2, device=x.device).float() / self.dim)
        angle = torch.outer(steps.float(), freq).repeat(1, 2)

        def heads(h):
            return h.unflatten(-1, (-1, self.dim)).transpose(1, 2)

        def rotate(h):
            a, b = h.chunk(2, -1)
            return h * angle.cos().to(h) + torch.cat((-b, a), -1) * angle.sin().to(h)

        q, k, v = rotate(heads(self.q(x))), rotate(heads(self.k(x))), heads(self.v(x))
        if length <= self.window and not self.lookahead:
            context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.out(context.transpose(1, 2).reshape_as(x))
        chunks = []
        for start in range(0, length, self.window):
            end = min(length, start + self.window)
            left = max(0, start - self.window + 1)
            right = min(length, end + self.lookahead)
            distance = steps[start:end, None] - steps[left:right]
            mask = (distance >= -self.lookahead) & (distance < self.window)
            chunks.append(F.scaled_dot_product_attention(q[:, :, start:end], k[:, :, left:right], v[:, :, left:right], mask))
        return self.out(torch.cat(chunks, dim=2).transpose(1, 2).reshape_as(x))


class Block(nn.Module):
    def __init__(self, width, cfg, window):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(width, eps=cfg["norm_eps"])
        self.post_attention_layernorm = nn.LayerNorm(width, eps=cfg["norm_eps"])
        self.self_attn = LocalAttention(width, cfg, window)
        self.mlp = nn.Module()
        inner = width * cfg["mlp_ratio"]
        self.mlp.up = nn.Linear(width, inner, bias=False)
        self.mlp.down = nn.Linear(inner, width, bias=False)
        self.attn_scale = nn.Parameter(torch.full((width,), cfg["layer_scale_initial_scale"]))
        self.mlp_scale = nn.Parameter(self.attn_scale.detach().clone())

    def forward(self, x):
        x = x + self.attn_scale * self.self_attn(self.input_layernorm(x))
        return x + self.mlp_scale * self.mlp.down(F.gelu(self.mlp.up(self.post_attention_layernorm(x))))


class Stage(nn.Module):
    def __init__(self, cfg, index, input_width):
        super().__init__()
        width = cfg["hidden_sizes"][index]
        self.input_proj = nn.Linear(input_width, width, bias=False)
        self.layers = nn.Sequential(*(
            Block(width, cfg, cfg["sliding_windows"][index]) for _ in range(cfg["depths"][index])
        ))
        self.ratio = 1
        if index < len(cfg["upsampling_ratios"]):
            self.output_proj = nn.Linear(width, width, bias=False)
            self.ratio = cfg["upsampling_ratios"][index]

    def forward(self, x):
        x = self.layers(self.input_proj(x))
        if self.ratio == 1:
            return x
        return self.output_proj(x).reshape(x.size(0), x.size(1) * self.ratio, -1)


class Spectrum(nn.Module):
    def __init__(self, width, n, hop):
        super().__init__()
        self.linear = nn.Linear(width, n + 2)
        self.n = n
        self.hop = hop

    def forward(self, x):
        magnitude, angle = self.linear(x).float().chunk(2, -1)
        window = torch.hann_window(self.n, device=x.device)
        frames = torch.fft.irfft(torch.polar(magnitude.exp().clamp_max(100), angle)) * window
        length = (frames.size(1) - 1) * self.hop + self.n

        def overlap(values):
            wave = F.fold(values.transpose(1, 2), (1, length), (1, self.n), stride=(1, self.hop))
            return wave.flatten(1)[:, self.n // 2:self.n // 2 + frames.size(1) * self.hop]

        return overlap(frames) / overlap(window.square().expand_as(frames)).clamp_min(1e-9)


class Synthesis(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["hidden_sizes"][-1]
        self.layers = nn.Sequential(*(
            ConvBlock(width, cfg["head_intermediate_size"]) for _ in range(cfg["head_num_layers"])
        ))
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.branches = nn.ModuleList(Spectrum(width, n, cfg["istft_hop_length"]) for n in cfg["istft_n_ffts"])
        self.mixer = nn.Conv1d(len(self.branches), 1, 127, padding=63, bias=False)

    def forward(self, x):
        h = self.norm(self.layers(x).transpose(1, 2))
        return self.mixer(torch.stack([branch(h) for branch in self.branches], 1).to(x)).squeeze(1)


def resample(wave, source, target, width=16):
    """Windowed sinc interpolation using a polyphase filter bank."""
    factor = math.gcd(source, target)
    src, dst = source // factor, target // factor
    cutoff = min(src, dst) * 0.99
    radius = math.ceil(width * src / cutoff)
    taps = torch.arange(-radius, radius + src, device=wave.device, dtype=torch.float64) / src
    offsets = torch.arange(dst, device=wave.device, dtype=torch.float32) / dst
    phase = ((taps - offsets[:, None]) * cutoff).clamp(-width, width)
    kernel = torch.sinc(phase) * (phase * math.pi / (2 * width)).cos().square() * (cutoff / src)
    padded = F.pad(wave.float(), (radius, radius + src))
    result = F.conv1d(padded[:, None], kernel.float()[:, None], stride=src)
    return result.transpose(1, 2).flatten(1)[:, :math.ceil(wave.size(1) * dst / src)]


class ZacComponent(nn.Module):
    @staticmethod
    def checkpoint_key(name):
        if name.startswith(("decoder.stages.", "encoder.acoustic_encoder.stages.")):
            for old, new in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "out"),
                             ("fc1", "up"), ("fc2", "down"), ("self_attn_layer_scale.scale", "attn_scale"),
                             ("mlp_layer_scale.scale", "mlp_scale")):
                name = name.replace("." + old, "." + new)
        if name.startswith("encoder.semantic_model."):
            return name.replace(".linear_", ".").replace(".intermediate_dense.", ".up.").replace(".output_dense.", ".down.")
        return name

    @classmethod
    def load(cls, model_id_or_path):
        from gptqmodel.weight_loader import safe_open

        path = Path(model_id_or_path)
        with torch.device("meta"):
            model = cls(json.loads((path / "config.json").read_text()))
        expected = model.state_dict()
        with safe_open(str(path / "model.safetensors"), device="cpu") as archive:
            weights = {cls.checkpoint_key(k): archive.get_tensor(k).float() for k in archive.keys()
                       if cls.checkpoint_key(k) in expected}
        model.load_state_dict(weights, strict=True, assign=True)
        return model.eval()


class ZacDecoder(ZacComponent):
    def __init__(self, cfg):
        super().__init__()
        self.quantizer = CodeDecoder(cfg)
        c = cfg["decoder_config"]
        self.decoder = nn.Module()
        widths = [c["latent_size"]] + [w // r for w, r in zip(c["hidden_sizes"], c["upsampling_ratios"])]
        self.decoder.stages = nn.Sequential(*(Stage(c, i, width) for i, width in enumerate(widths)))
        self.decoder.head = Synthesis(c)
        self.sample_rate = cfg["sampling_rate"]
        self.source_rate = cfg["frame_rate"] * math.prod(c["upsampling_ratios"]) * c["istft_hop_length"]

    def forward(self, codes):
        latents = self.quantizer(codes)
        features = self.decoder.stages(latents.transpose(1, 2))
        return resample(self.decoder.head(features.transpose(1, 2)), self.source_rate, self.sample_rate)
