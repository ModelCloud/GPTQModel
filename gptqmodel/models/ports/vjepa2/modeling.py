# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""V-JEPA 2 video features with a dense target predictor."""

from copy import copy
from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.attention import eager_attn
from gptqmodel_torch.execution_traits import Objective

from ..model_entry import TypedModelBase
from ..native.clip.modeling_clip import CLIPMLP
from ..runtime import ModelOutput, SequenceClassifierOutput, can_return_tuple
from ..vit.modeling import ViTAttn, ViTEncoder, ViTLayer
from .checkpoint import normalize_checkpoint_state
from .configuration import VJEPA2Config


@dataclass
class VJEPA2PredictorOutput(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    target_hidden_state: torch.Tensor | None = None


@dataclass
class VJEPA2Output(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    masked_hidden_state: torch.Tensor | None = None
    predictor_output: VJEPA2PredictorOutput | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


def _positions(indices, side, head_dim, dtype):
    # Each axis owns an even number of lanes. Any remainder passes through unchanged.
    # Form frequencies in the activation dtype. Rounding after sin/cos changes reduced-precision attention.
    bands = head_dim // 6
    frequency = 1 / (10000 ** (torch.arange(bands, device=indices.device, dtype=dtype) / bands))
    grid = torch.stack((indices // (side * side), indices // side % side, indices % side), dim=-1)
    phase = (grid.unsqueeze(-1) * frequency).repeat(1, 1, 1, 2).flatten(2).unsqueeze(1)
    return phase.cos(), phase.sin()


def _rotate(states, position_embeddings):
    cosine, sine = position_embeddings
    width = cosine.size(-1)
    active = states[..., :width]
    pairs = torch.stack((-active[..., 1::2], active[..., ::2]), dim=-1).flatten(-2)
    return torch.cat((active * cosine + pairs * sine, states[..., width:]), dim=-1)


def _select(tokens, indices):
    return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))


class VJEPA2Attn(ViTAttn):
    def forward(self, hidden_states, position_embeddings, attention_mask=None):
        shape = (*hidden_states.shape[:2], self.attn_heads, self.head_dim)
        query = self.q(hidden_states).reshape(shape).transpose(1, 2)
        key = self.k(hidden_states).reshape(shape).transpose(1, 2)
        value = self.v(hidden_states).reshape(shape).transpose(1, 2)
        attend = self.config.attention_plan.kernel or eager_attn
        attended, weights = attend(
            self, _rotate(query, position_embeddings), _rotate(key, position_embeddings), value,
            attention_mask, scaling=self.scale, dropout=self.dropout if self.training else 0.0,
        )
        return self.out(attended.reshape_as(hidden_states)), weights


class VJEPA2Layer(ViTLayer):
    attn_class = VJEPA2Attn

    def forward(self, hidden_states, position_embeddings, attention_mask=None, output_attentions=False, use_cache=False):
        update, weights = self.self_attn(self.input_layernorm(hidden_states), position_embeddings, attention_mask)
        residual = hidden_states + update
        states = residual + self.mlp(self.post_attn_layernorm(residual))
        return (states, weights) if output_attentions else states


class VJEPA2Encoder(ViTEncoder):
    layer_class = VJEPA2Layer

    def forward(self, states, indices, side, output_hidden_states=False, output_attentions=False):
        positions = _positions(indices, side, self.config.hidden_size // self.config.attn_heads, states.dtype)
        trace = (states,) if output_hidden_states else None
        attentions = () if output_attentions else None
        for layer in self.layers:
            states = layer(states, position_embeddings=positions, output_attentions=output_attentions)
            if output_attentions:
                states, weights = states
                attentions += (weights,)
            if output_hidden_states:
                trace += (states,)
        return states, trace, attentions


class VJEPA2Predictor(VJEPA2Encoder):
    def __init__(self, config):
        super().__init__(config.predictor_config())
        width = config.pred_hidden_size
        self.input_projection = nn.Linear(config.hidden_size, width)
        self.mask_embedding = nn.Parameter(torch.zeros(config.pred_num_mask_tokens, 1, 1, width))
        self.final_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.prediction = nn.Linear(width, config.hidden_size)

    def forward(self, visible, context, target, side):
        # The single-mask prediction path uses the second learned mask vector.
        masks = self.mask_embedding[1].expand(visible.size(0), target.size(1), -1)
        tokens = torch.cat((self.input_projection(visible), masks), dim=1)
        indices, order = torch.cat((context, target), dim=1).sort(dim=1)
        encoded, _, _ = super().forward(_select(tokens, order), indices, side)
        restored = _select(encoded, order.argsort(dim=1))[:, context.size(1):]
        return self.prediction(self.final_layernorm(restored))


class VJEPA2Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        shape = (config.tubelet_size, config.patch_size, config.patch_size)
        self.patch_embedding = nn.Conv3d(config.channels, config.hidden_size, shape, stride=shape)

    def forward(self, pixels):
        video = pixels.transpose(1, 2).to(self.patch_embedding.weight.dtype)
        return self.patch_embedding(video).flatten(2).transpose(1, 2)


class VJEPA2Model(TypedModelBase):
    config_class = VJEPA2Config
    main_input_name = "pixel_values_videos"
    base_model_prefix = "vjepa2"
    input_modalities = ("video",)
    attn_features = SDPA
    no_split_modules = ["VJEPA2Layer"]
    _owns_checkpoint_key_normalization = True
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.embedder = VJEPA2Embeddings(config)
        self.encoder = VJEPA2Encoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.predictor = VJEPA2Predictor(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embedder.patch_embedding

    @can_return_tuple
    def forward(
        self, pixel_values_videos, context_mask=None, target_mask=None, skip_predictor=False,
        output_hidden_states=False, output_attentions=False, **kwargs,
    ):
        config = self.config
        pixels = pixel_values_videos
        if pixels.ndim != 5 or pixels.shape[2:] != (config.channels, config.image_size, config.image_size):
            raise ValueError("V-JEPA 2 requires batched clips with the configured channel count and resolution")
        if not pixels.size(1) or pixels.size(1) % config.tubelet_size:
            raise ValueError("V-JEPA 2 requires nonempty clips with complete tubelets")
        for mask in (context_mask, target_mask):
            if mask is None:
                continue
            if not isinstance(mask, (list, tuple)) or len(mask) != 1:
                raise ValueError("V-JEPA 2 supports one context mask and one target mask per batch")
            if mask[0].ndim != 2 or mask[0].size(0) != pixels.size(0) or not mask[0].size(1):
                raise ValueError("V-JEPA 2 expects a nonempty row of tubelet indices for each clip")
        tokens = self.embedder(pixels)
        side = config.image_size // config.patch_size
        indices = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
        states, trace, attentions = self.encoder(tokens, indices, side, output_hidden_states, output_attentions)
        features = self.final_layernorm(states)
        full = indices.expand(tokens.size(0), -1)
        context = context_mask[0] if context_mask is not None else full
        visible = _select(features, context) if context_mask is not None else features
        prediction = None
        if not skip_predictor:
            target = target_mask[0] if target_mask is not None else full
            predicted = self.predictor(visible, context, target, side)
            prediction = VJEPA2PredictorOutput(last_hidden_state=predicted, target_hidden_state=_select(features, target))
        return VJEPA2Output(
            last_hidden_state=features, masked_hidden_state=visible, predictor_output=prediction,
            hidden_states=trace, attentions=attentions,
        )


class VJEPA2CrossAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_heads = config.attn_heads
        self.q = nn.Linear(config.hidden_size, config.hidden_size)
        self.k = nn.Linear(config.hidden_size, config.hidden_size)
        self.v = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, query, features):
        def split(tensor):
            return tensor.unflatten(-1, (self.attn_heads, -1)).transpose(1, 2)

        scores = torch.nn.functional.scaled_dot_product_attention(
            split(self.q(query)), split(self.k(features)), split(self.v(features)),
        )
        return scores.transpose(1, 2).flatten(2)


class VJEPA2Pooler(nn.Module):
    def __init__(self, config):
        super().__init__()
        # The pooler always expands by four, independently of the encoder MLP.
        config = copy(config)
        config.intermediate_size = 4 * config.hidden_size
        self.layers = nn.ModuleList(ViTLayer(config) for _ in range(config.pooler_layers_hidden))
        self.query_tokens = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.cross_attn = VJEPA2CrossAttn(config)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = CLIPMLP(config)

    def forward(self, features):
        for layer in self.layers:
            features = layer(features)
        query = self.query_tokens.expand(features.size(0), -1, -1)
        pooled = query + self.cross_attn(query, self.input_layernorm(features))
        return (pooled + self.mlp(self.post_attn_layernorm(pooled)))[:, 0]


class VJEPA2ForVideoClassification(VJEPA2Model):
    objective = Objective.VIDEO_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config)
        self.pooler = VJEPA2Pooler(config)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values_videos, labels=None, output_hidden_states=False, output_attentions=False, **kwargs):
        if labels is not None:
            raise NotImplementedError("V-JEPA 2 supports classifier inference only")
        features = super().forward(
            pixel_values_videos, skip_predictor=True, output_hidden_states=output_hidden_states,
            output_attentions=output_attentions, return_dict=True,
        )
        return SequenceClassifierOutput(
            logits=self.classifier(self.pooler(features.last_hidden_state)),
            hidden_states=features.hidden_states, attentions=features.attentions,
        )
