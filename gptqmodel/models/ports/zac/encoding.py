# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Analysis of mono 44.1 kHz speech for the standard ZAC-1 codec."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .modeling import Block, CodeDecoder, ConvBlock, ZacComponent, resample


def speech_features(wave):
    """Compute paired 80-bin Kaldi filterbank frames with utterance normalization."""
    signal = resample(wave, 44100, 16000, width=6) * 32768
    frames = signal.unfold(-1, 400, 160)
    frames = frames - frames.mean(-1, keepdim=True)
    frames = frames - 0.97 * F.pad(frames, (1, 0), mode="replicate")[..., :-1]
    window = torch.hann_window(400, periodic=False, device=wave.device).pow(0.85)
    power = torch.fft.rfft(frames * window, n=512).abs().square()
    bins = torch.arange(256, device=wave.device) * (16000 / 512)
    mel = 1127 * (1 + bins / 700).log()
    low = 1127 * math.log(1 + 20 / 700)
    step = (1127 * math.log(1 + 8000 / 700) - low) / 81
    index = torch.arange(80, device=wave.device)[:, None]
    left, center, right = [low + (index + i) * step for i in range(3)]
    filters = torch.minimum((mel - left) / (center - left), (right - mel) / (right - center)).clamp_min(0)
    fb = (power @ F.pad(filters, (0, 1)).T).clamp_min(torch.finfo(torch.float32).eps).log()
    normalized = (fb - fb.mean(1, keepdim=True)) / (fb.std(1, keepdim=True) + 1e-7)
    return normalized[:, :fb.size(1) // 2 * 2].reshape(wave.size(0), -1, 160)


class CausalConv(nn.Module):
    def __init__(self, start, end, kernel, stride=1, dilation=1):
        super().__init__()
        self.pad = dilation * (kernel - 1) + 1 - stride
        self.conv = nn.Conv1d(start, end, kernel, stride=stride, dilation=dilation)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


class Snake(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, width, 1))

    def forward(self, x):
        return x + (self.alpha * x).sin().square() / (self.alpha + 1e-9)


class Residual(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.snake1 = Snake(width)
        self.conv1 = CausalConv(width, width, 7, dilation=dilation)
        self.snake2 = Snake(width)
        self.conv2 = nn.Conv1d(width, width, 1)

    def forward(self, x):
        return x + self.conv2(self.snake2(self.conv1(self.snake1(x))))


class Downsample(nn.Module):
    def __init__(self, width, stride):
        super().__init__()
        self.res_unit1 = Residual(width, 1)
        self.res_unit2 = Residual(width, 3)
        self.res_unit3 = Residual(width, 9)
        self.snake1 = Snake(width)
        self.conv1 = CausalConv(width, 2 * width, 2 * stride, stride=stride)

    def forward(self, x):
        return self.conv1(self.snake1(self.res_unit3(self.res_unit2(self.res_unit1(x)))))


class AnalysisStage(nn.Module):
    def __init__(self, cfg, i, start):
        super().__init__()
        self.patch = cfg["patch_sizes"][i]
        width = cfg["hidden_sizes"][i]
        end = cfg["latent_size"] if i == len(cfg["depths"]) - 1 else cfg["hidden_sizes"][i + 1] // cfg["patch_sizes"][i + 1]
        self.input_proj = nn.Linear(start * self.patch, width, bias=False)
        self.layers = nn.Sequential(*(Block(width, cfg, cfg["sliding_windows"][i]) for _ in range(cfg["depths"][i])))
        self.output_proj = nn.Linear(width, end, bias=False)

    def forward(self, x):
        grouped = x.reshape(x.size(0), x.size(1) // self.patch, -1)
        return self.output_proj(self.layers(self.input_proj(grouped)))


class AcousticEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["subsampling_conv_channels"]
        self.subsampler = nn.Module()
        self.subsampler.conv_in = CausalConv(1, width, 7)
        blocks = []
        for stride in cfg["downsampling_ratios"]:
            blocks.append(Downsample(width, stride))
            width *= 2
        self.subsampler.blocks = nn.Sequential(*blocks)
        stages = []
        for i in range(len(cfg["depths"])):
            stage = AnalysisStage(cfg, i, width)
            stages.append(stage)
            width = stage.output_proj.out_features
        self.stages = nn.Sequential(*stages)

    def forward(self, audio):
        x = self.subsampler.blocks(self.subsampler.conv_in(audio[:, None]))
        return self.stages(x.transpose(1, 2)).transpose(1, 2)


class RelativeAttn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["hidden_size"]
        self.attn_heads = cfg["num_attention_heads"]
        self.left = cfg["left_max_position_embeddings"]
        self.right = cfg["right_max_position_embeddings"]
        self.distance_embedding = nn.Embedding(1 + self.left + self.right, width // self.attn_heads)
        for key in ("q", "k", "v", "out"):
            setattr(self, key, nn.Linear(width, width))

    def forward(self, x):
        def heads(values):
            return values.unflatten(-1, (self.attn_heads, -1)).transpose(1, 2)

        q, k, v = heads(self.q(x)), heads(self.k(x)), heads(self.v(x))
        steps = torch.arange(x.size(1), device=x.device)
        distance = (steps - steps[:, None]).clamp(-self.left, self.right) + self.left
        scores = q @ k.transpose(-1, -2)
        relative = q @ self.distance_embedding.weight.T
        scores = scores + relative.gather(-1, distance.expand_as(scores))
        context = (scores / math.sqrt(q.size(-1))).softmax(-1) @ v
        return self.out(context.transpose(1, 2).reshape_as(x))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.up = nn.Linear(cfg["hidden_size"], cfg["intermediate_size"])
        self.down = nn.Linear(cfg["intermediate_size"], cfg["hidden_size"])

    def forward(self, x):
        return self.down(F.silu(self.up(x)))


class ConformerConv(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["hidden_size"]
        self.layer_norm = nn.LayerNorm(width, eps=cfg["layer_norm_eps"])
        self.pointwise_conv1 = nn.Conv1d(width, 2 * width, 1, bias=False)
        self.depthwise_conv = nn.Conv1d(width, width, cfg["conv_depthwise_kernel_size"], groups=width, bias=False)
        self.depthwise_layer_norm = nn.LayerNorm(width, eps=cfg["layer_norm_eps"])
        self.pointwise_conv2 = nn.Conv1d(width, width, 1, bias=False)

    def forward(self, x):
        h = F.glu(self.pointwise_conv1(self.layer_norm(x).transpose(1, 2)), dim=1)
        h = self.depthwise_conv(F.pad(h, (self.depthwise_conv.kernel_size[0] - 1, 0)))
        h = F.silu(self.depthwise_layer_norm(h.transpose(1, 2)))
        return self.pointwise_conv2(h.transpose(1, 2)).transpose(1, 2)


class SemanticLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        for name in ("ffn1_layer_norm", "self_attn_layer_norm", "ffn2_layer_norm", "final_layer_norm"):
            setattr(self, name, nn.LayerNorm(cfg["hidden_size"], eps=cfg["layer_norm_eps"]))
        self.ffn1 = FeedForward(cfg)
        self.self_attn = RelativeAttn(cfg)
        self.conv_module = ConformerConv(cfg)
        self.ffn2 = FeedForward(cfg)

    def forward(self, x):
        x = x + 0.5 * self.ffn1(self.ffn1_layer_norm(x))
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        x = x + self.conv_module(x)
        return self.final_layer_norm(x + 0.5 * self.ffn2(self.ffn2_layer_norm(x)))


class SemanticEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["feature_projection_input_dim"]
        self.feature_projection = nn.Module()
        self.feature_projection.layer_norm = nn.LayerNorm(width, eps=cfg["layer_norm_eps"])
        self.feature_projection.projection = nn.Linear(width, cfg["hidden_size"])
        self.encoder = nn.Module()
        self.encoder.layers = nn.Sequential(*(SemanticLayer(cfg) for _ in range(cfg["num_hidden_layers"])))

    def forward(self, features):
        proj = self.feature_projection
        return self.encoder.layers(proj.projection(proj.layer_norm(features))).transpose(1, 2)


class ResidualQuantizer(CodeDecoder):
    def __init__(self, cfg):
        super().__init__(cfg)
        for book in [self.semantic_quantizer, *self.acoustic_quantizer.quantizers]:
            book.in_proj = nn.Conv1d(book.out_proj.out_channels, cfg["codebook_dim"], 1)

    @staticmethod
    def nearest(book, x):
        queries = F.normalize(book.in_proj(x).transpose(1, 2).float(), dim=-1)
        vectors = F.normalize(book.codebook.weight.float(), dim=-1)
        return (queries @ vectors.T).argmax(-1)

    def forward(self, acoustic, semantic):
        first = self.nearest(self.semantic_quantizer, semantic)
        predicted = self.semantic_head.layers(self.semantic_quantizer(first))
        residual = acoustic - self.semantic_head.out_proj(predicted)
        ids = [first]
        for book in self.acoustic_quantizer.quantizers:
            index = self.nearest(book, residual)
            ids.append(index)
            residual = residual - book(index)
        return torch.stack(ids, dim=1)


class ZacEncoder(ZacComponent):
    def __init__(self, cfg):
        super().__init__()
        c = cfg["encoder_config"]
        self.encoder = nn.Module()
        self.encoder.acoustic_encoder = AcousticEncoder(c)
        self.encoder.semantic_model = SemanticEncoder(c["semantic_model_config"])
        width = c["semantic_hidden_size"]
        self.encoder.semantic_adapter = nn.Module()
        self.encoder.semantic_adapter.in_proj = nn.Conv1d(c["semantic_model_config"]["hidden_size"], width, 1)
        self.encoder.semantic_adapter.layers = nn.Sequential(*(
            ConvBlock(width, c["semantic_adapter_intermediate_size"]) for _ in range(c["semantic_adapter_num_layers"])
        ))
        self.quantizer = ResidualQuantizer(cfg)

    @staticmethod
    def align_semantic(features, frames):
        # Average overlapping intervals two output frames wide. The first
        # and last intervals are clipped to the available teacher features.
        count = features.size(-1)
        ratio = count / frames
        starts = torch.arange(count, device=features.device, dtype=torch.float32)
        centers = (torch.arange(frames, device=features.device)[:, None] + 0.5) * ratio
        overlap = torch.minimum(starts + 1, centers + ratio) - torch.maximum(starts, centers - ratio)
        weights = overlap.clamp_min(0)
        weights = weights / weights.sum(-1, keepdim=True)
        return features @ weights.T.to(features)

    def encode_window(self, audio, features):
        acoustic = self.encoder.acoustic_encoder(audio)
        semantic = self.encoder.semantic_model(features)
        adapter = self.encoder.semantic_adapter
        aligned = self.align_semantic(semantic, acoustic.size(-1))
        return self.quantizer(acoustic, adapter.layers(adapter.in_proj(aligned)))

    @torch.no_grad()
    def forward(self, wave):
        """Encode a batch of equal-length 44.1 kHz mono clips into aligned codes."""
        rate = 44100
        hop = rate // 15
        if wave.ndim != 2 or not wave.size(0) or not wave.is_floating_point() or not rate // 2 <= wave.size(1) <= 600 * rate:
            raise ValueError("Expected [batch, samples] floating-point mono audio lasting 0.5 to 600 seconds")
        samples = wave.size(1)
        window = 20 * rate
        stride = window // 2
        parts = []
        for start in range(0, max(1, samples - stride), stride):
            clip = wave[:, start:start + window].float()
            padded = F.pad(clip, (0, window - clip.size(1)))
            audio = resample(padded, rate, 44160)
            audio[:, math.ceil(clip.size(1) * 44160 / rate):] = 0
            codes = self.encode_window(audio, speech_features(padded))
            # The first half of each subsequent window supplies left context.
            parts.append(codes[:, :, stride // hop:] if start else codes)
        return torch.cat(parts, dim=-1)[:, :, :math.ceil(samples / hop)]
