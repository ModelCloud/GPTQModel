# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Document patch fusion and spatial attention for the UDOP T5 backbone."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..runtime import BaseModelOutput, can_return_tuple, capture_outputs
from ..runtime import initialization as init
from ..t5.modeling import T5Decoder, T5Encoder, T5ForConditionalGeneration, T5Model, T5RelativeAttnBias
from .configuration import UdopConfig, UdopStackConfig


@dataclass
class UdopEncoderOutput(BaseModelOutput):
    attention_mask: torch.Tensor | None = None


class UdopLayoutBias(nn.Module):
    def __init__(self, heads):
        super().__init__()
        geometry = SimpleNamespace(
            attn_heads=heads, relative_attention_num_buckets=32,
            relative_attention_max_distance=100, is_causal=False,
        )
        self.horizontal = T5RelativeAttnBias(geometry)
        self.vertical = T5RelativeAttnBias(geometry)

    def forward(self, bbox):
        centers = (bbox[..., :2] + bbox[..., 2:]) * 0.5
        distances = ((centers[:, :, None] - centers[:, None, :]).float() * 100).long()
        horizontal = self.horizontal.embed_distances(distances[..., 0])
        vertical = self.vertical.embed_distances(distances[..., 1])
        return horizontal.permute(0, 3, 1, 2), vertical.permute(0, 3, 1, 2)


class UdopEncoder(T5Encoder):
    encoder_inputs = EncoderInputTraits("input_ids", ("attention_mask", "bbox", "inputs_embeds", "pixel_values", "visual_bbox", "image_embeddings"))

    config_class = UdopStackConfig

    def __init__(self, config):
        super().__init__(config)
        self.patch_embedding = nn.Conv2d(config.channels, config.hidden_size, config.patch_size, config.patch_size)
        self.x_position_embedding = nn.Embedding(config.max_2d_position_embeddings, config.hidden_size)
        self.y_position_embedding = nn.Embedding(config.max_2d_position_embeddings, config.hidden_size)
        self.layout_bias = UdopLayoutBias(config.attn_heads)
        self.patches_per_side = config.image_size // config.patch_size
        self.post_init()

    def _sequence_bias(self):
        return self.layers[0].self_attn.relative_attn_bias

    def _init_weights(self, module):
        if isinstance(module, nn.Conv2d):
            init.trunc_normal_(module.weight, std=self.config.initializer_factor)
            init.zeros_(module.bias)
        else:
            super()._init_weights(module)

    def _visual_boxes(self, device):
        edges = torch.arange(self.patches_per_side + 1, dtype=torch.float32, device=device) / self.patches_per_side
        y0, x0 = torch.meshgrid(edges[:-1], edges[:-1], indexing="ij")
        y1, x1 = torch.meshgrid(edges[1:], edges[1:], indexing="ij")
        return torch.stack((x0, y0, x1, y1), dim=-1).reshape(-1, 4)

    def _fuse_patches(self, hidden, bbox, patches, visual_bbox, attention_mask):
        side = self.patches_per_side
        centers = (bbox[..., :2] + bbox[..., 2:]) / 2 * side
        columns, rows = centers.floor().long().clamp(0, side - 1).unbind(-1)
        patch_indices = rows * side + columns
        patch_count = side ** 2
        batch_indices = torch.arange(patches.shape[0], device=patches.device)[:, None]
        mean = bbox.to(torch.float32 if bbox.device.type == "mps" else torch.float64).mean(-1)
        special = (mean == 0) | (mean == 1)
        hidden = hidden + patches[batch_indices, patch_indices].masked_fill(special[..., None], 0)

        # Append unassigned patches in raster order, retaining a fixed-length padded suffix.
        available = torch.ones(patches.shape[:2], dtype=torch.bool, device=patches.device)
        available.scatter_(1, patch_indices, False)
        raster = torch.arange(patch_count, device=patches.device)
        ordered = torch.where(available, raster, raster + patch_count).argsort(dim=1)
        visible = available.gather(1, ordered)
        patches = patches[batch_indices, ordered].masked_fill(~visible[..., None], 0)
        if visual_bbox is None:
            visual_bbox = self._visual_boxes(patches.device).expand(patches.shape[0], -1, -1)
        visual_bbox = visual_bbox[batch_indices, ordered].masked_fill(~visible[..., None], 0)
        if attention_mask is not None:
            attention_mask = torch.cat((attention_mask, visible.to(attention_mask)), dim=1)
        return torch.cat((hidden, patches), dim=1), torch.cat((bbox.to(mean.dtype), visual_bbox), dim=1), attention_mask

    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, bbox=None, inputs_embeds=None,
                pixel_values=None, visual_bbox=None, image_embeddings=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply one UDOP encoder input representation")
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden.numel() == 0:
            raise ValueError("UDOP requires a nonempty document sequence")
        if bbox is None or bbox.shape != (*hidden.shape[:2], 4):
            raise ValueError("UDOP requires four box coordinates for each input token")
        bbox = bbox.to(device=hidden.device)
        if pixel_values is not None:
            if pixel_values.shape[-2:] != (self.config.image_size, self.config.image_size):
                raise ValueError(f"UDOP requires {self.config.image_size} × {self.config.image_size} pixels")
            image_embeddings = self.patch_embedding(pixel_values.to(self.patch_embedding.weight)).flatten(2).transpose(1, 2)
        if image_embeddings is not None:
            hidden, bbox, attention_mask = self._fuse_patches(
                hidden, bbox, image_embeddings, visual_bbox, attention_mask,
            )
        elif not bbox.is_floating_point() or bbox.dtype == torch.bfloat16:
            # BF16 rounds the final table index 1023 up to 1024 at the page edge.
            bbox = bbox.float()
        last_position = self.config.max_2d_position_embeddings - 1
        left, top, right, bottom = (bbox.clamp(0, 1) * last_position).long().unbind(-1)
        hidden = (
            hidden + (self.x_position_embedding(left) + self.y_position_embedding(top)
                      + self.x_position_embedding(right) + self.y_position_embedding(bottom))
        )
        if attention_mask is None:
            attention_mask = torch.ones(hidden.shape[:2], device=hidden.device, dtype=torch.bool)
        mask = self._prepare_attn_mask(hidden, attention_mask)
        sequence_bias = self._sequence_bias()
        indices = torch.arange(hidden.shape[1], device=sequence_bias.weight.device)
        horizontal, vertical = self.layout_bias(bbox)
        bias = vertical + (horizontal + sequence_bias(indices, indices, consecutive=True).to(horizontal))
        hidden = self.dropout(hidden)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=mask, relative_bias=bias, **kwargs)
        return UdopEncoderOutput(last_hidden_state=self.dropout(self.norm(hidden)), attention_mask=attention_mask)


class UdopDecoder(T5Decoder):
    def __init__(self, config):
        super().__init__(config)
        # Published decoder tables are checkpoint state. Decoder attention uses its causal sequence table.
        self.layout_bias = UdopLayoutBias(config.attn_heads)
        self.post_init()


class UdopFeatureEncoder(UdopEncoder):
    def __init__(self, config):
        super().__init__(config)
        self.layout_bias.sequence = T5RelativeAttnBias(config)
        self.post_init()

    def _sequence_bias(self):
        return self.layout_bias.sequence


class UdopDocumentMixin:
    config_class = UdopConfig
    input_modalities = ("text", "image")
    _encoder_class = UdopEncoder
    _decoder_class = UdopDecoder

    def _document(self, input_ids, attention_mask, bbox, pixel_values, visual_bbox, image_embeddings,
                  encoder_outputs, inputs_embeds, **kwargs):
        if encoder_outputs is None:
            encoder_outputs = self.encoder(
                input_ids=input_ids, attention_mask=attention_mask, bbox=bbox, pixel_values=pixel_values,
                visual_bbox=visual_bbox, image_embeddings=image_embeddings, inputs_embeds=inputs_embeds, **kwargs,
            )
        if isinstance(encoder_outputs, UdopEncoderOutput):
            attention_mask = encoder_outputs.attention_mask
        return encoder_outputs, attention_mask


class UdopModel(UdopDocumentMixin, T5Model):
    _encoder_class = UdopFeatureEncoder

    def __init__(self, config):
        super().__init__(config)
        # Standalone checkpoints preserve separate decoder patch and layout parameters.
        self.decoder.patch_embedding = nn.Conv2d(config.channels, config.hidden_size, config.patch_size, config.patch_size)
        self.decoder.layout_bias.sequence = T5RelativeAttnBias(config.encoder)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, bbox=None, pixel_values=None, visual_bbox=None,
                image_embeddings=None, decoder_input_ids=None, decoder_attention_mask=None, encoder_outputs=None,
                cache=None, inputs_embeds=None, decoder_inputs_embeds=None, use_cache=None, **kwargs):
        encoder_outputs, attention_mask = self._document(
            input_ids, attention_mask, bbox, pixel_values, visual_bbox, image_embeddings,
            encoder_outputs, inputs_embeds, **kwargs,
        )
        return super().forward(
            encoder_outputs=encoder_outputs, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask, decoder_inputs_embeds=decoder_inputs_embeds,
            cache=cache, use_cache=use_cache, **kwargs,
        )


class UdopForConditionalGeneration(UdopDocumentMixin, T5ForConditionalGeneration):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, bbox=None, pixel_values=None, visual_bbox=None,
                image_embeddings=None, decoder_input_ids=None, decoder_attention_mask=None, encoder_outputs=None,
                cache=None, inputs_embeds=None, decoder_inputs_embeds=None, labels=None,
                use_cache=None, logits_to_keep=0, **kwargs):
        encoder_outputs, attention_mask = self._document(
            input_ids, attention_mask, bbox, pixel_values, visual_bbox, image_embeddings,
            encoder_outputs, inputs_embeds, **kwargs,
        )
        return super().forward(
            encoder_outputs=encoder_outputs, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask, decoder_inputs_embeds=decoder_inputs_embeds,
            labels=labels, cache=cache, use_cache=use_cache, logits_to_keep=logits_to_keep, **kwargs,
        )

    def _prepare_text_encoder_decoder_kwargs_for_generation(
        self, inputs_tensor, model_kwargs, model_input_name, generation_config,
    ):
        model_kwargs = super()._prepare_text_encoder_decoder_kwargs_for_generation(
            inputs_tensor, model_kwargs, model_input_name, generation_config,
        )
        for name in ("pixel_values", "bbox", "visual_bbox", "image_embeddings"):
            model_kwargs.pop(name, None)
        return model_kwargs
