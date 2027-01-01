# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE

from ..beit.modeling import BeitEmbeddings, BeitEncoder, BeitLayer
from ..depth_anything.modeling import (
    DepthAnythingOutput,
    DepthNeck,
    DinoV2Attn,
    DinoV2ModelBase,
    RelativeDepthHead,
)
from ..runtime import can_return_tuple
from ..runtime import initialization as init
from .checkpoint import normalize_checkpoint_state
from .configuration import ZoeDepthConfig


class ZoeAttn(DinoV2Attn):
    def __init__(self, config, *, qkv_bias):
        super().__init__(config, qkv_bias=qkv_bias)
        self.k.register_parameter("bias", None)
        self.side = config.image_size // config.patch_size
        self.relative_position_bias = nn.Parameter(torch.empty((2 * self.side - 1) ** 2 + 3, self.attn_heads))

    def forward(self, hidden_states, grid):
        height, width = grid
        span = 2 * width - 1
        offsets = torch.arange(height * width, device=hidden_states.device)
        linear = (offsets // width) * span + offsets % width
        table = self.relative_position_bias
        square = table[:-3].T.reshape(1, self.attn_heads, 2 * self.side - 1, 2 * self.side - 1)
        resized = F.interpolate(square, size=(2 * height - 1, span), mode="bilinear", align_corners=False).flatten(2)
        bias = F.pad(resized[:, :, linear[:, None] - linear[None, :] + resized.shape[-1] // 2], (1, 0, 1, 0))
        bias[:, :, 0, 1:] = table[-3, :, None]
        bias[:, :, 1:, 0] = table[-2, :, None]
        bias[:, :, 0, 0] = table[-1]
        return super().forward(hidden_states, bias)


class ZoeLayer(BeitLayer):
    attn_class = ZoeAttn

    def forward(self, hidden_states, grid=None, **kwargs):
        return super().forward(hidden_states, grid)


class ZoeEncoder(BeitEncoder):
    layer_class = ZoeLayer


class ZoeBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedder = BeitEmbeddings(config)
        self.encoder = ZoeEncoder(config)
        self.stages = frozenset(config.out_indices)

    def forward(self, pixels, grid, trace):
        state = self.embedder(pixels)
        states = [state] if trace else None
        features = []
        for index, layer in enumerate(self.encoder.layers, 1):
            state = layer(state, grid=grid)
            if trace:
                states.append(state)
            if index in self.stages:
                features.append(state)
        return features, tuple(states) if trace else None


class ZoeNeck(DepthNeck):
    def __init__(self, config):
        super().__init__(config)
        size = config.reassemble_hidden_size
        self.readouts = nn.ModuleList(nn.Linear(2 * size, size) for _ in self.laterals)

    def forward(self, features, grid):
        pyramid = []
        for tokens, readout, assemble, lateral in zip(
            features, self.readouts, self.reassembly, self.laterals, strict=True
        ):
            combined = torch.cat((tokens, tokens[:, :1].expand_as(tokens)), dim=-1)
            pyramid.append(lateral(assemble(F.gelu(readout(combined)), grid)))
        return self.fuse(pyramid), pyramid[-1]


def resize(state, target):
    return F.interpolate(state, size=target.shape[-2:], mode="bilinear", align_corners=True)


class BinProjection(nn.Module):
    def __init__(self, inputs, hidden, outputs):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, hidden, 1)
        self.conv2 = nn.Conv2d(hidden, outputs, 1)

    def forward(self, state):
        return self.conv2(F.relu(self.conv1(state)))


class BinDistribution(nn.Module):
    def __init__(self, config, bins):
        super().__init__()
        width = config.bin_embedding_dim + config.num_relative_features + 1
        self.mlp = nn.Sequential(
            nn.Conv2d(width, width // 2, 1), nn.GELU(), nn.Conv2d(width // 2, 4, 1), nn.Softplus()
        )
        self.low = config.min_temp
        self.span = config.max_temp - self.low
        self.trials = bins - 1

    def forward(self, state):
        # The NYU head uses the entropy approximation to log(n choose k).
        pair, temperature = (self.mlp(state).float() + 1e-4).chunk(2, 1)
        probability = (pair[:, :1] / pair.sum(1, True)).clamp(1e-4, 1 - 1e-4)
        scale = self.low + self.span * (temperature[:, :1] / temperature.sum(1, True))
        k = torch.arange(self.trials + 1, device=state.device, dtype=torch.float32)[None, :, None, None]
        remaining = self.trials - k
        n = k.new_tensor(self.trials)
        coefficient = n * (n + 1e-7).log() - k * (k + 1e-7).log() - remaining * (remaining + 1e-7).log()
        logits = coefficient + k * probability.log() + remaining * (1 - probability).log()
        return (logits / scale).softmax(1)


class MetricHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, dim = config.fusion_hidden_size, config.bin_embedding_dim
        bins = config.bin_configurations[0]["n_bins"]
        self.conv2 = nn.Conv2d(width, width, 1)
        self.seed_bin_regressor = BinProjection(width, 256, bins)
        self.seed_projector = BinProjection(width, 128, dim)
        self.projectors = nn.ModuleList(BinProjection(width, 128, dim) for _ in config.num_attractors)
        self.attractors = nn.ModuleList(BinProjection(dim, dim, count) for count in config.num_attractors)
        self.conditional_log_binomial = BinDistribution(config, bins)

    def forward(self, features, coarse, relative):
        initial = self.conv2(coarse)
        centers = F.softplus(self.seed_bin_regressor(initial))
        embedding = self.seed_projector(initial)
        for level, project, attract in zip(features, self.projectors, self.attractors, strict=True):
            current = project(level)
            points = F.softplus(attract(current + resize(embedding, current)))
            centers = resize(centers, current)
            # Single-domain softplus attractors use strength 300 in the NYU release.
            shift = torch.zeros_like(centers)
            for point in points.split(1, dim=1):
                delta = point - centers
                shift = shift + delta / (1 + 300 * delta.square())
            centers = centers + shift / points.shape[1]
            embedding = current
        probabilities = self.conditional_log_binomial(torch.cat((relative, resize(embedding, relative)), dim=1))
        return (resize(centers, relative) * probabilities).sum(1)


class ZoeDepthForDepthEstimation(DinoV2ModelBase):
    config_class = ZoeDepthConfig
    base_model_prefix = "backbone"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = DinoV2ModelBase.attn_features | {FEATURE.ATTN_SDPA}
    no_split_modules = ["ZoeLayer"]
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.backbone = ZoeBackbone(config.backbone_config)
        self.neck = ZoeNeck(config)
        self.relative_head = RelativeDepthHead(config)
        self.metric_head = MetricHead(config)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, BeitEmbeddings):
            init.trunc_normal_(module.class_embedding, std=self.config.initializer_range)
        elif isinstance(module, ZoeAttn):
            init.zeros_(module.relative_position_bias)

    def get_input_embeddings(self):
        return None

    @can_return_tuple
    def forward(self, pixel_values, labels=None, output_hidden_states=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("ZoeDepth supports inference only")
        if pixel_values.ndim != 4 or any(d < 32 or d % 32 for d in pixel_values.shape[-2:]):
            raise ValueError("ZoeDepth requires image dimensions divisible by 32")
        grid = tuple(d // 16 for d in pixel_values.shape[-2:])
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        features, states = self.backbone(pixel_values, grid, trace)
        levels, coarse = self.neck(features, grid)
        head = self.relative_head
        up = resize(head.conv1(levels[-1]), pixel_values)
        pixels = F.relu(head.conv2(up))
        relative = torch.cat((pixels, F.relu(head.conv3(pixels))), dim=1)
        depth = self.metric_head(levels, coarse, relative)
        return DepthAnythingOutput(predicted_depth=depth, hidden_states=states)
