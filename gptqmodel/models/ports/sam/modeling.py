# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.attention import eager_attn

from ..model_entry import TypedModelBase
from ..runtime import BaseModelOutput, ModelOutput, can_return_tuple, capture_outputs
from ..vitmatte.modeling import MatteLayer
from .configuration import SamConfig, SamHQConfig, SamHQVisionConfig, SamVisionConfig


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class Prompts(nn.Module):
    point_labels = 2

    def __init__(self):
        super().__init__()
        self.point_embed = nn.ModuleList(nn.Embedding(1, 256) for _ in range(4))
        self.not_a_point_embed = nn.Embedding(1, 256)
        self.no_mask_embed = nn.Embedding(1, 256)
        self.mask_embed = nn.Module()
        m = self.mask_embed
        m.conv1 = nn.Conv2d(1, 4, 2, 2)
        m.conv2 = nn.Conv2d(4, 16, 2, 2)
        m.conv3 = nn.Conv2d(16, 256, 1)
        m.layer_norm1 = ChannelNorm(4, eps=1e-6)
        m.layer_norm2 = ChannelNorm(16, eps=1e-6)

    def point_weight(self, i):
        return self.point_embed[i].weight

    def forward(self, encode, points, labels, boxes, masks):
        sparse = []
        if points is not None:
            if labels is None:
                labels = torch.ones_like(points[..., 0])
            if boxes is None:
                points = F.pad(points, (0, 0, 0, 1))
                labels = F.pad(labels, (0, 1), value=-1)
            x = encode(points + 0.5)
            for i in range(self.point_labels):
                x = x + (labels == i).unsqueeze(-1) * self.point_weight(i)
            x = torch.where((labels == -1).unsqueeze(-1), self.not_a_point_embed.weight, x)
            sparse.append(x.masked_fill((labels == -10).unsqueeze(-1), 0))
        if boxes is not None:
            corners = encode(boxes.unflatten(-1, (2, 2)) + 0.5)
            sparse.append(corners + torch.cat([self.point_weight(i) for i in (2, 3)]))
        dense = self.no_mask_embed.weight.reshape(1, 256, 1, 1)
        if masks is not None:
            m = self.mask_embed
            x = F.gelu(m.layer_norm1(m.conv1(masks)))
            dense = m.conv3(F.gelu(m.layer_norm2(m.conv2(x))))
        return torch.cat(sparse, 2) if sparse else None, dense


class MaskAttn(nn.Module):
    def __init__(self, width=128, *, attn_implementation="sdpa"):
        super().__init__()
        self.attn_implementation = attn_implementation
        self.q = nn.Linear(256, width)
        self.k = nn.Linear(256, width)
        self.v = nn.Linear(256, width)
        self.out = nn.Linear(width, 256)

    def set_attn_implementation(self, implementation):
        if implementation not in ("eager", "sdpa"):
            raise ValueError(f"SAM mask attention does not support {implementation!r}")
        self.attn_implementation = implementation

    def forward(self, q, k, v):
        def split(x):
            return x.unflatten(-1, (8, -1)).transpose(1, 2)

        a, b, c = split(self.q(q)), split(self.k(k)), split(self.v(v))
        if self.attn_implementation == "eager":
            attended, _ = eager_attn(self, a, b, c, None, a.shape[-1] ** -0.5, 0.0)
            return self.out(attended.flatten(2))
        result = F.scaled_dot_product_attention(a, b, c)
        return self.out(result.transpose(1, 2).flatten(2))


class TwoWayLayer(nn.Module):
    def __init__(self, attn_implementation="sdpa"):
        super().__init__()
        self.self_attn = MaskAttn(256, attn_implementation=attn_implementation)
        self.cross_attn_token_to_image = MaskAttn(attn_implementation=attn_implementation)
        self.cross_attn_image_to_token = MaskAttn(attn_implementation=attn_implementation)
        self.layer_norm1 = nn.LayerNorm(256, eps=1e-6)
        self.layer_norm2 = nn.LayerNorm(256, eps=1e-6)
        self.layer_norm3 = nn.LayerNorm(256, eps=1e-6)
        self.layer_norm4 = nn.LayerNorm(256, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.up = nn.Linear(256, 2048)
        self.mlp.down = nn.Linear(2048, 256)

    def set_attn_implementation(self, implementation):
        for module in (self.self_attn, self.cross_attn_token_to_image, self.cross_attn_image_to_token):
            module.set_attn_implementation(implementation)

    def forward(self, t, x, seed, pos, first):
        t = self.layer_norm1(self.self_attn(t, t, t) if first else t + self.self_attn(t + seed, t + seed, t))
        t = self.layer_norm2(t + self.cross_attn_token_to_image(t + seed, x + pos, x))
        t = self.layer_norm3(t + self.mlp.down(F.relu(self.mlp.up(t))))
        return t, self.layer_norm4(x + self.cross_attn_image_to_token(x + pos, t + seed, t))


class MaskHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj_in = nn.Linear(256, 256)
        self.layers = nn.ModuleList([nn.Linear(256, 256)])
        self.proj_out = nn.Linear(256, width)

    def forward(self, x):
        return self.proj_out(F.relu(self.layers[0](F.relu(self.proj_in(x)))))


class MaskDecoder(nn.Module):
    def __init__(self, attn_implementation="sdpa"):
        super().__init__()
        self.iou_token = nn.Embedding(1, 256)
        self.mask_tokens = nn.Embedding(4, 256)
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList(TwoWayLayer(attn_implementation) for _ in range(2))
        self.transformer.final_attn_token_to_image = MaskAttn(attn_implementation=attn_implementation)
        self.transformer.layer_norm_final_attn = nn.LayerNorm(256, eps=1e-6)
        self.upscale_conv1 = nn.ConvTranspose2d(256, 64, 2, 2)
        self.upscale_layer_norm = ChannelNorm(64, eps=1e-6)
        self.upscale_conv2 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.iou_prediction_head = MaskHead(4)
        self.output_hypernetworks_mlps = nn.ModuleList(MaskHead(32) for _ in range(4))

    def set_attn_implementation(self, implementation):
        for layer in self.transformer.layers:
            layer.set_attn_implementation(implementation)
        self.transformer.final_attn_token_to_image.set_attn_implementation(implementation)

    def forward(self, features, pos, sparse, multi):
        return self.decode(features, pos, sparse, multi, skip=None)

    def decode(self, features, pos, sparse, multi, skip, *, upscale_source=None, **options):
        b, c, h, w = features.shape
        n = 1 if sparse is None else sparse.shape[1]
        seed = self.tokens().expand(b, n, -1, -1)
        if sparse is not None:
            seed = torch.cat([seed, sparse], 2)
        t = seed = seed.flatten(0, 1)
        x = features.flatten(2).transpose(1, 2).repeat_interleave(n, 0)
        tr = self.transformer
        for i, layer in enumerate(tr.layers):
            t, x = layer(t, x, seed, pos, i == 0)
        t = tr.layer_norm_final_attn(t + tr.final_attn_token_to_image(t + seed, x + pos, x))
        x = x.transpose(1, 2).reshape(-1, c, h, w)
        if upscale_source is not None:
            x = upscale_source.repeat_interleave(n, 0)
        x = self.upscale_conv1(x)
        if skip is not None:
            x = x + skip[1].repeat_interleave(n, 0)
        x = F.gelu(self.upscale_layer_norm(x))
        x = self.upscale_conv2(x)
        if skip is not None:
            x = x + skip[0].repeat_interleave(n, 0)
        x = F.gelu(x)
        return self.predict(t, x, b, n, h, w, multi, **options)

    def tokens(self):
        return torch.cat([self.iou_token.weight, self.mask_tokens.weight])

    def proposals(self, t, x, b, n, h, w):
        weights = torch.stack([head(t[:, i + 1]) for i, head in enumerate(self.output_hypernetworks_mlps)], 1)
        masks = (weights @ x.flatten(2)).reshape(b, n, 4, 4 * h, 4 * w)
        scores = self.iou_prediction_head(t[:, 0]).reshape(b, n, 4)
        return scores, masks

    def predict(self, t, x, b, n, h, w, multi):
        scores, masks = self.proposals(t, x, b, n, h, w)
        keep = slice(1, None) if multi else slice(1)
        return SamOutput(iou_scores=scores[:, :, keep], pred_masks=masks[:, :, keep])


@dataclass
class SamOutput(ModelOutput):
    iou_scores: torch.Tensor | None = None
    pred_masks: torch.Tensor | None = None


class _SamImageBase(TypedModelBase):
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = SDPA

    def __init__(self, config, v):
        super().__init__(config)
        d = v["hidden_size"]
        self.size = v["image_size"]
        s = self.size // 16
        self.embeddings = nn.Module()
        self.embeddings.projection = nn.Conv2d(3, d, 16, 16)
        self.embeddings.position_embeddings = nn.Parameter(torch.zeros(1, s, s, d))
        spec = dict(
            v,
            residual_block_indices=[],
            window_block_indices=[i for i in range(v["num_hidden_layers"]) if i not in v["global_attn_indexes"]],
            resolved_attn=config.resolved_attn,
            _fp32_softmax=True,
        )
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(MatteLayer(d, spec, i) for i in range(v["num_hidden_layers"]))
        self.neck = nn.Module()
        self.neck.conv1 = nn.Conv2d(d, 256, 1, bias=False)
        self.neck.conv2 = nn.Conv2d(256, 256, 3, padding=1, bias=False)
        self.neck.layer_norm1 = ChannelNorm(256, eps=1e-6)
        self.neck.layer_norm2 = ChannelNorm(256, eps=1e-6)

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
        for layer in self.encoder.layers:
            layer.set_attn_implementation(implementation)

    def get_input_embeddings(self):
        return self.embeddings.projection

    def get_image_embeddings(self, pixel_values):
        return self._encode_image(pixel_values)[0]

    def _encode_image(self, pixel_values, capture=()):
        if pixel_values.shape[1:] != (3, self.size, self.size):
            raise ValueError("Expected square RGB input at the configured resolution")
        x = self.embeddings.projection(pixel_values).movedim(1, -1) + self.embeddings.position_embeddings
        intermediate = []
        for i, layer in enumerate(self.encoder.layers):
            x = layer(x)
            if i in capture:
                intermediate.append(x)
        x = self.neck.layer_norm1(self.neck.conv1(x.movedim(-1, 1)))
        return self.neck.layer_norm2(self.neck.conv2(x)), intermediate


class SamVisionModel(_SamImageBase):
    config_class = SamVisionConfig
    _can_record_outputs = {"hidden_states": MatteLayer}

    def __init__(self, config):
        super().__init__(config, config.to_dict())
        self.post_init()

    @can_return_tuple
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, **kwargs):
        return BaseModelOutput(last_hidden_state=self.get_image_embeddings(pixel_values))


@dataclass
class SamHQVisionOutput(BaseModelOutput):
    intermediate_embeddings: list[torch.Tensor] | None = None


class SamHQVisionModel(SamVisionModel):
    config_class = SamHQVisionConfig

    @can_return_tuple
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, **kwargs):
        image, grids = self._encode_image(pixel_values, self.config.global_attn_indexes)
        return SamHQVisionOutput(last_hidden_state=image, intermediate_embeddings=grids)


class SamModel(_SamImageBase):
    config_class = SamConfig

    def __init__(self, config):
        super().__init__(config, config.vision_config)
        self.shared_image_embedding = nn.Module()
        self.shared_image_embedding.register_buffer("positional_embedding", torch.randn(2, 128))
        self.prompt_encoder = Prompts()
        self.mask_decoder = self._make_decoder(config)
        self.post_init()

    def _make_decoder(self, config):
        return MaskDecoder(config.resolved_attn)

    def _apply_local_attn_implementation(self, implementation: str) -> None:
        super()._apply_local_attn_implementation(implementation)
        self.mask_decoder.set_attn_implementation(implementation)

    def _embed_coords(self, coords):
        matrix = self.shared_image_embedding.positional_embedding
        coords = (2 * coords - 1).to(matrix.dtype)
        angle = (coords @ matrix) * (2 * torch.pi)
        return torch.cat([angle.sin(), angle.cos()], -1)

    def _encode(self, xy):
        return self._embed_coords(xy / self.size)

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
        if (pixel_values is None) == (image_embeddings is None):
            raise ValueError("Provide either pixel_values or image_embeddings")
        if image_embeddings is None:
            image_embeddings = self.get_image_embeddings(pixel_values)
        return self._segment(image_embeddings, input_points, input_labels, input_boxes, input_masks, multimask_output)

    def _segment(self, image_embeddings, input_points, input_labels, input_boxes, input_masks, multi, **options):
        matrix = self.shared_image_embedding.positional_embedding
        side = self.size // 16
        grid = torch.ones((side, side), device=matrix.device, dtype=matrix.dtype)
        y = (grid.cumsum(dim=0) - 0.5) / side
        x = (grid.cumsum(dim=1) - 0.5) / side
        pos = self._embed_coords(torch.stack([x, y], dim=-1)).reshape(1, -1, 256)
        b = image_embeddings.shape[0]
        if image_embeddings.shape != (b, 256, self.size // 16, self.size // 16):
            raise ValueError("Expected SAM image embeddings on the stride-16 grid")
        input_masks = validate_prompts(
            b, self.size, image_embeddings.dtype, input_points, input_labels, input_boxes, input_masks
        )
        sparse, dense = self.prompt_encoder(self._encode, input_points, input_labels, input_boxes, input_masks)
        return self.mask_decoder(image_embeddings + dense, pos, sparse, multi, **options)


def validate_prompts(b, size, dtype, input_points, input_labels, input_boxes, input_masks):
    if input_points is not None and (
        input_points.ndim != 4 or input_points.shape[0] != b or input_points.shape[-1] != 2
    ):
        raise ValueError("Expected points shaped [images, prompts, clicks, 2]")
    if input_labels is not None and (input_points is None or input_labels.shape != input_points.shape[:-1]):
        raise ValueError("Supply one label per point")
    if input_boxes is not None:
        if input_boxes.ndim != 3 or input_boxes.shape[0] != b or input_boxes.shape[-1] != 4:
            raise ValueError("Expected boxes shaped [images, prompts, 4]")
        if input_points is not None and input_points.shape[1] != input_boxes.shape[1]:
            raise ValueError("Point sets and boxes must have matching prompt counts")
    if input_masks is not None:
        if input_masks.shape != (b, 1, size // 4, size // 4):
            raise ValueError("Supply one stride-4 mask per image")
        input_masks = input_masks.to(dtype)
    return input_masks


class HQMaskDecoder(MaskDecoder):
    def __init__(self, config):
        super().__init__(config.resolved_attn)
        self.hq_token = nn.Embedding(1, 256)
        self.hq_mask_mlp = MaskHead(32)
        self.compress_vit_conv1 = nn.ConvTranspose2d(config.vision_config["hidden_size"], 256, 2, 2)
        self.compress_vit_norm = ChannelNorm(256, eps=1e-6)
        self.compress_vit_conv2 = nn.ConvTranspose2d(256, 32, 2, 2)
        self.encoder_conv1 = nn.ConvTranspose2d(256, 64, 2, 2)
        self.encoder_norm = ChannelNorm(64, eps=1e-6)
        self.encoder_conv2 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.mask_conv1 = nn.Conv2d(32, 64, 3, padding=1)
        self.mask_norm = ChannelNorm(64, eps=1e-6)
        self.mask_conv2 = nn.Conv2d(64, 32, 3, padding=1)

    def tokens(self):
        return torch.cat([super().tokens(), self.hq_token.weight])

    def forward(self, features, pos, sparse, multi, *, early, image, hq_token_only):
        fine = self.compress_vit_conv1(early.movedim(-1, 1))
        fine = self.compress_vit_conv2(F.gelu(self.compress_vit_norm(fine)))
        coarse = self.encoder_conv2(F.gelu(self.encoder_norm(self.encoder_conv1(image))))
        # The HQ checkpoint upsamples the transposed prompt-conditioned grid
        # before the two-way attention updates.
        return self.decode(
            features, pos, sparse, multi, None, upscale_source=features.transpose(-2, -1),
            detail=fine + coarse, hq_token_only=hq_token_only,
        )

    def predict(self, t, x, b, n, h, w, multi, *, detail, hq_token_only):
        out = super().predict(t, x, b, n, h, w, multi)
        refined = self.mask_conv2(F.gelu(self.mask_norm(self.mask_conv1(x)))) + detail.repeat_interleave(n, 0)
        weights = self.hq_mask_mlp(t[:, 5:6])
        residual = (weights @ refined.flatten(2)).reshape(b, n, 1, h * 4, w * 4)
        scores, order = out.iou_scores.sort(dim=-1, descending=True)
        masks = out.pred_masks.gather(2, order[..., None, None].expand_as(out.pred_masks))
        return SamOutput(iou_scores=scores, pred_masks=residual if hq_token_only else masks + residual)


class SamHQModel(SamModel):
    config_class = SamHQConfig

    def _make_decoder(self, config):
        return HQMaskDecoder(config)

    def get_image_embeddings(self, pixel_values):
        return self._encode_image(pixel_values, self.config.vision_config["global_attn_indexes"])

    @can_return_tuple
    def forward(
        self, pixel_values=None, input_points=None, input_labels=None, input_boxes=None, input_masks=None,
        image_embeddings=None, multimask_output=True, hq_token_only=False, intermediate_embeddings=None, **kwargs,
    ):
        if pixel_values is not None:
            if image_embeddings is not None or intermediate_embeddings is not None:
                raise ValueError("Supply pixels or cached HQ features")
            image_embeddings, intermediate_embeddings = self.get_image_embeddings(pixel_values)
        if image_embeddings is None or not intermediate_embeddings:
            raise ValueError("SAM HQ needs both image and intermediate embeddings")
        side = self.size // 16
        shape = (image_embeddings.shape[0], side, side, self.config.vision_config["hidden_size"])
        if intermediate_embeddings[0].shape != shape:
            raise ValueError(f"Expected a first global feature grid shaped {shape}")
        return self._segment(
            image_embeddings, input_points, input_labels, input_boxes, input_masks, multimask_output,
            early=intermediate_embeddings[0], image=image_embeddings, hq_token_only=hq_token_only,
        )
