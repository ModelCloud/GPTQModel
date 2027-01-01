# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE, SDPA

from ..detr.modeling import DetrStack, spatial_positions
from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple
from ..swin.modeling import SwinEncoder
from .checkpoint import normalize_checkpoint_state
from .configuration import MaskFormerConfig


@dataclass
class MaskFormerOutput(ModelOutput):
    class_queries_logits: torch.Tensor | None = None
    masks_queries_logits: torch.Tensor | None = None
    encoder_last_hidden_state: torch.Tensor | None = None
    pixel_decoder_last_hidden_state: torch.Tensor | None = None
    transformer_decoder_last_hidden_state: torch.Tensor | None = None


def _conv(source, width, kernel):
    return nn.Sequential(nn.Conv2d(source, width, kernel, padding=kernel // 2, bias=False), nn.GroupNorm(32, width))


class Lateral(nn.Module):
    def __init__(self, source, width):
        super().__init__()
        self.proj = _conv(source, width, 1)
        self.block = _conv(width, width, 3)

    def forward(self, x, skip, *, mode="nearest"):
        return F.relu(self.block(self.proj(skip) + F.interpolate(x, size=skip.shape[-2:], mode=mode)))


class FeaturePyramid(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.stem = _conv(channels[-1], width, 3)
        self.layers = nn.ModuleList(Lateral(c, width) for c in channels[-2::-1])

    def forward(self, features):
        x = F.relu(self.stem(features[-1]))
        for layer, skip in zip(self.layers, features[-2::-1], strict=True):
            x = layer(x, skip)
        return x


class SwinMaskBackbone(TypedModelBase):
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = SDPA
    encoder_class = SwinEncoder
    with_classifier = True
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config, width, *, with_head=True):
        super().__init__(config)
        c = config.backbone_config
        self.encoder = self.encoder_class(c)
        channels = [c.embed_dim << i for i in range(4)]
        self.hidden_states_norms = nn.ModuleList(nn.LayerNorm(w) for w in channels)
        self.queries_embedder = nn.Embedding(config.num_queries, width)
        if not with_head:
            return
        if self.with_classifier:
            self.class_predictor = nn.Linear(width, config.num_labels + 1)
        self.mask_embedder = nn.Sequential(
            *[nn.Sequential(nn.Linear(width, width), nn.ReLU()) for _ in range(2)],
            nn.Sequential(nn.Linear(width, config.mask_feature_size)),
        )
        if not self.with_classifier:
            return
        # Preserve the released training buffer through quantized checkpoint round trips.
        self.criterion = nn.Module()
        self.criterion.register_buffer("empty_weight", torch.ones(config.num_labels + 1))

    def get_input_embeddings(self):
        return self.encoder.patch_embedding.proj

    def encode_pixels(self, pixel_values):
        x, h, w = self.encoder.patch_embedding(pixel_values.to(self.get_input_embeddings().weight.dtype))
        features = []
        for stage, norm in zip(self.encoder.stages, self.hidden_states_norms, strict=True):
            x, _ = stage.encode(x, h, w, always_partition=True)
            features.append(norm(x).transpose(1, 2).reshape(x.shape[0], -1, h, w))
            if stage.downsample is not None:
                x, h, w = stage.downsample(x, h, w)
        return features


class MaskFormerSwinEncoder(SwinEncoder):
    attn_features = SwinEncoder.attn_features - {FEATURE.ATTN_SDPA}

    def _stage_kwargs(self, config, index):
        return {"divide_scaling": True, "model_dtype_softmax": True}


class MaskFormerModel(SwinMaskBackbone):
    with_head = False
    config_class = MaskFormerConfig
    encoder_class = MaskFormerSwinEncoder
    attn_features = SwinMaskBackbone.attn_features - {FEATURE.ATTN_SDPA}

    def __init__(self, config):
        super().__init__(config, config.decoder_config.hidden_size, with_head=self.with_head)
        channels = [config.backbone_config.embed_dim << i for i in range(4)]
        # The release retains the classification backbone norm alongside the four FPN norms.
        self.final_layernorm = nn.LayerNorm(channels[-1])
        self.fpn = FeaturePyramid(channels, config.fpn_feature_size)
        self.mask_projection = nn.Conv2d(config.fpn_feature_size, config.mask_feature_size, 3, padding=1)
        width = config.decoder_config.hidden_size
        self.input_projection = nn.Conv2d(channels[-1], width, 1)
        self.decoder = DetrStack(config.decoder_config, decoder=True)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, pixel_mask=None, **kwargs):
        features = self.encode_pixels(pixel_values)
        x = features[-1]
        h, w = x.shape[-2:]
        pixels = self.mask_projection(self.fpn(features))
        memory = self.input_projection(features[-1]).flatten(2).transpose(1, 2)
        valid = torch.ones((x.shape[0], h, w), device=x.device, dtype=torch.bool)
        positions = spatial_positions(valid, memory.shape[-1]).to(memory.dtype)
        queries = self.queries_embedder.weight.expand(x.shape[0], -1, -1)
        state = self.decoder(torch.zeros_like(queries), position_embeddings=queries, memory=memory, spatial=positions)
        return MaskFormerOutput(
            encoder_last_hidden_state=x,
            pixel_decoder_last_hidden_state=pixels,
            transformer_decoder_last_hidden_state=state,
        )


class MaskFormerForInstanceSegmentation(MaskFormerModel):
    with_head = True

    @can_return_tuple
    def forward(self, pixel_values, pixel_mask=None, **kwargs):
        output = super().forward(pixel_values, pixel_mask, return_dict=True)
        state = output.transformer_decoder_last_hidden_state
        pixels = output.pixel_decoder_last_hidden_state
        masks = torch.einsum("bqc,bchw->bqhw", self.mask_embedder(state), pixels)
        return MaskFormerOutput(self.class_predictor(state), masks, **output)
