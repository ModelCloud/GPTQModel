# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from copy import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import Objective

from ..model_entry import TypedModelBase
from ..native.clip.modeling_clip import CLIPMLP, CLIPVisionEmbeddings
from ..native.roberta.modeling_roberta import RobertaLayer, RobertaModel, RobertaPooler
from ..runtime import ModelOutput
from .checkpoint import checkpoint_key
from .configuration import BridgeTowerConfig


class VisionAttn(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fused_qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        q, k, v = self.fused_qkv(x).unflatten(-1, (3, -1, 64)).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.out(y.transpose(1, 2).reshape_as(x))


class VisionBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(c.hidden_size)
        self.post_attn_layernorm = nn.LayerNorm(c.hidden_size)
        self.self_attn = VisionAttn(c.hidden_size)
        self.mlp = CLIPMLP(c)

    def forward(self, hidden_states, **kwargs):
        x = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
        return x + self.mlp(self.post_attn_layernorm(x))


class Vision(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embeddings = CLIPVisionEmbeddings(c)
        self.input_layernorm = nn.LayerNorm(c.hidden_size)
        self.layers = nn.ModuleList(VisionBlock(c) for _ in range(c.layers_hidden))
        self.final_layernorm = nn.LayerNorm(c.hidden_size)

    def forward(self, pixel_values, depth=1):
        x = self.input_layernorm(self.embeddings(pixel_values))
        outputs = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i >= len(self.layers) - depth:
                outputs.append(self.final_layernorm(x))
        return outputs


@dataclass
class RetrievalOutput(ModelOutput):
    logits: torch.Tensor | None = None


class BridgeTowerEncoder(TypedModelBase):
    config_class = BridgeTowerConfig
    attn_features = SDPA

    @classmethod
    def _normalize_checkpoint_state_dict(cls, state_dict):
        normalized = {}
        for key, tensor in state_dict.items():
            if key.startswith(cls.unused_head) or key.endswith(".position_ids"):
                continue
            owner = checkpoint_key(key)
            if owner in normalized:
                raise ValueError(f"Duplicate BridgeTower parameter {owner!r}")
            normalized[owner] = tensor
        return normalized

    def __init__(self, config):
        super().__init__(config)
        d = config.hidden_size
        self.vision_model = Vision(config.vision_config)
        self.text_model = RobertaModel(config.text_config)
        self.token_type_embeddings = nn.Embedding(2, d)
        c = copy(config.text_config)
        c.add_cross_attention = True
        depth = config.layers_hidden
        for kind, width in (("image", config.vision_config.hidden_size), ("text", d)):
            prefix = f"cross_modal_{kind}_"
            setattr(self, prefix + "transform", nn.Linear(width, d))
            setattr(self, prefix + "layernorm", nn.LayerNorm(d))
            setattr(self, prefix + "layers", nn.ModuleList(RobertaLayer(c, i) for i in range(depth)))
            setattr(self, prefix + "link_tower", nn.ModuleList(nn.LayerNorm(d) for _ in range(depth - 1)))
            setattr(self, prefix + "pooler", RobertaPooler(c))

    def get_input_embeddings(self):
        return self.text_model.embeddings.token_embedding

    def encode(self, pixel_values, input_ids, attention_mask=None, pixel_mask=None):
        depth = len(self.cross_modal_image_layers)
        visual = self.vision_model(pixel_values, depth)
        text = self.text_model.embeddings(input_ids)
        mask = None
        if attention_mask is not None:
            mask = (1 - attention_mask[:, None, None, :].to(text.dtype)) * torch.finfo(text.dtype).min
        lang = image = None
        start = len(self.text_model.encoder.layer) - depth
        for i, layer in enumerate(self.text_model.encoder.layer):
            text = layer(text, attention_mask=mask)
            if i < start:
                continue
            j = i - start
            a = self.cross_modal_text_transform(text) + self.token_type_embeddings.weight[0]
            b = self.cross_modal_image_transform(visual[j]) + self.token_type_embeddings.weight[1]
            if j:
                a = self.cross_modal_text_link_tower[j - 1](a + lang)
                b = self.cross_modal_image_link_tower[j - 1](b + image)
            else:
                a = self.cross_modal_text_layernorm(a)
                b = self.cross_modal_image_layernorm(b)
            lang = self.cross_modal_text_layers[j](a, mask, b)
            image = self.cross_modal_image_layers[j](b, None, a, mask)
        return lang, image

    def pool(self, lang, image):
        return torch.cat([self.cross_modal_text_pooler(lang), self.cross_modal_image_pooler(image)], -1)


@dataclass
class BridgeTowerFeatures(ModelOutput):
    text_features: torch.Tensor | None = None
    image_features: torch.Tensor | None = None
    pooler_output: torch.Tensor | None = None


class BridgeTowerModel(BridgeTowerEncoder):
    unused_head = ("mlm_score.", "itm_score.")

    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    def forward(self, pixel_values, input_ids, attention_mask=None, pixel_mask=None):
        lang, image = self.encode(pixel_values, input_ids, attention_mask, pixel_mask)
        return BridgeTowerFeatures(text_features=lang, image_features=image, pooler_output=self.pool(lang, image))


class BridgeTowerForImageAndTextRetrieval(BridgeTowerEncoder):
    unused_head = "mlm_score."

    def __init__(self, config):
        super().__init__(config)
        self.itm_score = nn.Linear(config.hidden_size * 2, 2)
        self.post_init()

    def forward(self, pixel_values, input_ids, attention_mask=None, pixel_mask=None):
        lang, image = self.encode(pixel_values, input_ids, attention_mask, pixel_mask)
        return RetrievalOutput(logits=self.itm_score(self.pool(lang, image)))


@dataclass
class MaskedTokenOutput(ModelOutput):
    logits: torch.Tensor | None = None


class MaskedTokenHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.transform = nn.ModuleDict({
            "dense": nn.Linear(d, d),
            "LayerNorm": nn.LayerNorm(d, eps=config.layer_norm_eps),
        })
        self.decoder = nn.Linear(d, config.text_config.vocab, bias=False)
        self.bias = nn.Parameter(torch.zeros(config.text_config.vocab))

    def forward(self, text):
        projected = F.gelu(self.transform.dense(text))
        return self.decoder(self.transform.LayerNorm(projected)) + self.bias


class BridgeTowerForMaskedLM(BridgeTowerEncoder):
    objective = Objective.MASKED_LM
    unused_head = "itm_score."

    def __init__(self, config):
        super().__init__(config)
        self.mlm_score = MaskedTokenHead(config)
        self.post_init()

    def forward(self, pixel_values, input_ids, attention_mask=None, pixel_mask=None):
        lang, _ = self.encode(pixel_values, input_ids, attention_mask, pixel_mask)
        return MaskedTokenOutput(logits=self.mlm_score(lang))
