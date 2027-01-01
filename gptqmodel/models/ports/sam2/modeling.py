# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.attention import eager_attn

from ..hiera.modeling import HieraMLP
from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple
from ..sam.modeling import MaskDecoder, MaskHead, Prompts, validate_prompts
from .configuration import Sam2Config, Sam2VisionConfig


def pool(x):
    return F.max_pool2d(x.movedim(-1, 1), 2).movedim(1, -1)


class WindowAttn(nn.Module):
    def __init__(self, source, width):
        super().__init__()
        self.fused_qkv = nn.Linear(source, 3 * width)
        self.out = nn.Linear(width, width)
        self.attn_implementation = "sdpa"
        self.downsample = width != source

    def forward(self, x):
        b, h, w, _ = x.shape
        q, k, v = self.fused_qkv(x).chunk(3, -1)
        if self.downsample:
            q = pool(q)

        def split(t):
            return t.reshape(b, -1, t.shape[-1] // 96, 96).transpose(1, 2)

        query, key, value = split(q), split(k), split(v)
        if self.attn_implementation == "eager":
            context, _ = eager_attn(self, query, key, value, None, query.shape[-1] ** -0.5)
        else:
            context = F.scaled_dot_product_attention(query, key, value).transpose(1, 2)
        return self.out(context.reshape_as(q))


class Block(nn.Module):
    def __init__(self, source, width, window):
        super().__init__()
        self.window = window
        self.input_layernorm = nn.LayerNorm(source, eps=1e-6)
        self.residual_projection = nn.Linear(source, width) if source != width else None
        self.self_attn = WindowAttn(source, width)
        self.post_attn_layernorm = nn.LayerNorm(width, eps=1e-6)
        self.mlp = HieraMLP(width, 4 * width)

    def forward(self, states, **kwargs):
        x = self.input_layernorm(states)
        b, h, w, d = x.shape
        if self.residual_projection is not None:
            states = pool(self.residual_projection(x))
        a = self.window
        if a:
            x = F.pad(x, (0, 0, 0, -w % a, 0, -h % a))
            rows, cols = x.shape[1] // a, x.shape[2] // a
            x = x.reshape(b, rows, a, cols, a, d).transpose(2, 3).reshape(-1, a, a, d)
        if self.residual_projection is not None:
            a //= 2
        x = self.self_attn(x)
        if a:
            x = x.reshape(b, rows, cols, a, a, -1).transpose(2, 3).reshape(b, rows * a, cols * a, -1)
            x = x[:, : states.shape[1], : states.shape[2]]
        states = states + x
        return states + self.mlp(self.post_attn_layernorm(states))


class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 96, 7, 4, 3)
        self.position_embeddings = nn.Parameter(torch.zeros(1, 96, 7, 7))
        self.position_embeddings_window = nn.Parameter(torch.zeros(1, 96, 8, 8))
        self.blocks = nn.ModuleList(
            [
                Block(96, 96, 8),
                Block(96, 192, 8),
                Block(192, 192, 4),
                Block(192, 384, 4),
                *(Block(384, 384, a) for a in (14, 0, 14, 0, 14, 0)),
            ]
        )

    def forward(self, pixels):
        x = self.projection(pixels)
        h, w = x.shape[-2:]
        pos = F.interpolate(self.position_embeddings, (h, w), mode="bicubic", align_corners=False)
        x = (x + (pos + self.position_embeddings_window.repeat(1, 1, h // 8, w // 8))).movedim(1, -1)
        levels = []
        for i, layer in enumerate(self.blocks):
            x = layer(x)
            if i in (0, 2, 9):
                levels.append(x.movedim(-1, 1))
        return levels


class ImagePrompts(Prompts):
    point_labels = 4

    def __init__(self):
        super().__init__()
        self.point_embed = nn.Embedding(4, 256)
        self.shared_embedding = nn.Module()
        self.shared_embedding.register_buffer("positional_embedding", torch.randn(2, 128))

    def point_weight(self, i):
        return self.point_embed.weight[i : i + 1]


@dataclass
class Masks(ModelOutput):
    iou_scores: torch.Tensor | None = None
    pred_masks: torch.Tensor | None = None
    object_score_logits: torch.Tensor | None = None
    image_embeddings: tuple | None = None


class ImageDecoder(MaskDecoder):
    def __init__(self, config):
        super().__init__()
        self.dynamic = config.get("dynamic_multimask_via_stability", True)
        self.delta = config.get("dynamic_multimask_stability_delta", 0.05)
        self.threshold = config.get("dynamic_multimask_stability_thresh", 0.98)
        self.obj_score_token = nn.Embedding(1, 256)
        self.pred_obj_score_head = MaskHead(1)
        self.conv_s0 = nn.Conv2d(256, 32, 1)
        self.conv_s1 = nn.Conv2d(256, 64, 1)

    def forward(self, features, pos, sparse, multi, skip):
        return self.decode(features, pos, sparse, multi, skip)

    def tokens(self):
        return torch.cat([self.obj_score_token.weight, super().tokens()])

    def predict(self, t, x, b, n, h, w, multi):
        scores, masks = self.proposals(t[:, 1:], x, b, n, h, w)
        if multi:
            scores, masks = scores[:, :, 1:], masks[:, :, 1:]
        elif self.dynamic and not self.training:
            primary = masks[:, :, :1]
            inner = (primary > self.delta).sum((-2, -1))
            outer = (primary > -self.delta).sum((-2, -1))
            unstable = inner < outer * self.threshold
            best = scores[:, :, 1:].argmax(-1, keepdim=True) + 1
            index = best * unstable
            scores = scores.gather(2, index)
            masks = masks.gather(2, index[..., None, None].expand_as(primary))
        else:
            scores, masks = scores[:, :, :1], masks[:, :, :1]
        return Masks(
            iou_scores=scores.sigmoid(),
            pred_masks=masks,
            object_score_logits=self.pred_obj_score_head(t[:, 0]).reshape(b, n, 1),
        )


class _HieraTiny(TypedModelBase):
    attn_features = SDPA
    main_input_name = "pixel_values"
    input_modalities = ("image",)

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = Pyramid()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([Block(384, 768, 14), Block(768, 768, 7)])
        self.neck = nn.Module()
        self.neck.convs = nn.ModuleList(nn.Conv2d(d, 256, 1) for d in (768, 384, 192, 96))

    def _configure_attn(self, implementation: str | None = None):
        implementation = self.config.resolved_attn if implementation is None else implementation
        for block in (*self.embeddings.blocks, *self.encoder.layers):
            block.self_attn.attn_implementation = implementation

    def _check_and_adjust_attn_implementation(
        self, attn_implementation, is_init_check: bool = False, allow_all_kernels: bool = False
    ) -> str:
        resolved = super()._check_and_adjust_attn_implementation(
            attn_implementation, is_init_check=is_init_check, allow_all_kernels=allow_all_kernels
        )
        if resolved not in ("eager", "sdpa"):
            raise ValueError(
                f"{self.__class__.__name__} does not support attention implementation {resolved!r}."
            )
        return resolved

    def _apply_local_attn_implementation(self, implementation: str) -> None:
        self._configure_attn(implementation)

    def get_input_embeddings(self):
        return self.embeddings.projection

    def _features(self, pixel_values):
        a, b, c = self.embeddings(pixel_values)
        x = c.movedim(1, -1)
        for layer in self.encoder.layers:
            x = layer(x)
        neck = self.neck.convs
        low = neck[1](c) + F.interpolate(neck[0](x.movedim(-1, 1)), scale_factor=2, mode="nearest")
        return x, (neck[3](a), neck[2](b), low)


@dataclass
class VisionFeatures(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    fpn_hidden_states: tuple[torch.Tensor, ...] | None = None
    fpn_position_encoding: tuple[torch.Tensor, ...] | None = None


def _position_grid(level):
    batch, channels, height, width = level.shape
    frequencies = 10000 ** (torch.arange(channels // 4, device=level.device, dtype=torch.float32) / (channels // 4))

    def encode(length):
        phase = torch.arange(1, length + 1, device=level.device, dtype=torch.float32) / (length + 1e-6)
        phase = phase[:, None] * (2 * torch.pi) / frequencies
        return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1).T

    rows = encode(height)[:, :, None].expand(-1, -1, width)
    cols = encode(width)[:, None, :].expand(-1, height, -1)
    return torch.cat((rows, cols)).to(level.dtype).expand(batch, -1, -1, -1)


class Sam2VisionModel(_HieraTiny):
    config_class = Sam2VisionConfig

    def __init__(self, config):
        super().__init__(config)
        self._configure_attn()
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, **kwargs):
        if pixel_values.ndim != 4 or pixel_values.size(1) != 3 or any(
            d < 32 or d % 32 for d in pixel_values.shape[-2:]
        ):
            raise ValueError("Expected RGB images with height and width divisible by 32")
        states, levels = self._features(pixel_values)
        return VisionFeatures(states, levels, tuple(_position_grid(level) for level in levels))


class Sam2Model(_HieraTiny):
    config_class = Sam2Config
    _keys_to_ignore_on_load_unexpected = [
        r"^(memory_|no_object_pointer|no_memory_positional_encoding|temporal_positional_encoding|object_pointer_proj|occlusion_spatial_embedding|mask_downsample)"
    ]

    def __init__(self, config):
        super().__init__(config)
        self.size = config.image_size
        self.no_memory_embedding = nn.Parameter(torch.zeros(1, 1, 256))
        self.shared_image_embedding = nn.Module()
        self.shared_image_embedding.register_buffer("positional_embedding", torch.randn(2, 128))
        self.prompt_encoder = ImagePrompts()
        self.mask_decoder = ImageDecoder(config.mask_decoder_config)
        self._configure_attn()
        self.post_init()

    def _configure_attn(self, implementation: str | None = None):
        implementation = self.config.resolved_attn if implementation is None else implementation
        self.mask_decoder.set_attn_implementation(implementation)
        super()._configure_attn(implementation)

    def get_image_embeddings(self, pixel_values):
        if pixel_values.shape[1:] != (3, self.size, self.size):
            raise ValueError("Expected square RGB input at the configured resolution")
        _, (high, middle, low) = self._features(pixel_values)
        return (
            self.mask_decoder.conv_s0(high),
            self.mask_decoder.conv_s1(middle),
            low + self.no_memory_embedding.reshape(1, 256, 1, 1),
        )

    def _encode(self, xy, *, grid=False):
        embedding = self.shared_image_embedding if grid else self.prompt_encoder.shared_embedding
        matrix = embedding.positional_embedding
        # Normalize before casting so BF16 pixel coordinates retain the half-pixel offset.
        normalized = (xy / self.size * 2 - 1).to(matrix.dtype)
        angle = (normalized @ matrix) * (2 * torch.pi)
        return torch.cat([angle.sin(), angle.cos()], -1)

    @can_return_tuple
    def forward(
        self,
        pixel_values=None,
        input_points=None,
        input_labels=None,
        input_boxes=None,
        input_masks=None,
        image_embeddings=None,
        multimask_output=True,
        **kwargs,
    ):
        if (image_embeddings is None) == (pixel_values is None):
            raise ValueError("Supply pixels or image embeddings")
        levels = self.get_image_embeddings(pixel_values) if image_embeddings is None else image_embeddings
        if len(levels) != 3 or any(
            level.shape != (levels[0].shape[0], channels, self.size // stride, self.size // stride)
            for level, channels, stride in zip(levels, (32, 64, 256), (4, 8, 16))
        ):
            raise ValueError("Expected three matching SAM 2 feature levels")
        axis = torch.arange(8, self.size, 16, device=levels[-1].device)
        pos = self._encode(torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1), grid=True).reshape(1, -1, 256)
        input_masks = validate_prompts(
            levels[-1].shape[0], self.size, levels[-1].dtype, input_points, input_labels, input_boxes, input_masks
        )
        # Encode box corners as labelled clicks so every SAM 2 prompt ends with a padding token.
        if input_boxes is not None:
            corners = input_boxes.unflatten(-1, (2, 2))
            labels = torch.arange(2, 4, device=corners.device).expand(corners.shape[:-1])
            if input_points is not None:
                if input_labels is None:
                    input_labels = torch.ones_like(input_points[..., 0])
                corners = torch.cat((corners, input_points), 2)
                labels = torch.cat((labels, input_labels), 2)
            input_points, input_labels = corners, labels
        if input_points is None:
            input_points = levels[-1].new_zeros(levels[-1].shape[0], 1, 1, 2)
            input_labels = input_points[..., 0] - 1
        sparse, dense = self.prompt_encoder(self._encode, input_points, input_labels, None, input_masks)
        out = self.mask_decoder(levels[-1] + dense, pos, sparse, multimask_output, levels[:2])
        out["image_embeddings"] = levels
        return out
