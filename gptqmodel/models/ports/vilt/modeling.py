# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from torch.nn import functional as F

from ..depth_anything.modeling import DinoV2Embeddings
from ..model_entry import TypedModelBase
from ..runtime import ImageClassifierOutput
from ..runtime import initialization as init
from ..vit.modeling import ManualViTEncoder, ViTBackbone
from .checkpoint import normalize_checkpoint_state
from .configuration import ViltConfig


class Text(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.token_embedding = nn.Embedding(config.vocab, d)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, d)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, d)
        self.norm = nn.LayerNorm(d, eps=1e-12)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.register_buffer("position_ids", torch.arange(config.max_position_embeddings)[None])

    def forward(self, ids, types):
        positions = self.position_embeddings(self.position_ids[:, :ids.size(1)])
        return self.dropout(self.norm(self.token_embedding(ids) + self.token_type_embeddings(types) + positions))


class JointEmbedding(DinoV2Embeddings):
    def __init__(self, config):
        super().__init__(config)
        self.text_embeddings = Text(config)
        self.token_type_embeddings = nn.Embedding(config.modality_type_vocab_size, config.hidden_size)

    def forward(self, ids, pixels, types, count):
        words = self.text_embeddings(ids, types)
        patches = self.patch_embedding(pixels)
        grid = self.position_embedding[:, 1:].transpose(1, 2).reshape(1, -1, self.position_grid, self.position_grid)
        position = F.interpolate(grid, patches.shape[-2:], mode="bilinear", align_corners=True)
        patches = (patches + position).flatten(2).transpose(1, 2)
        cls = (self.class_embedding + self.position_embedding[:, :1]).expand(ids.size(0), -1, -1)
        image = self.dropout(torch.cat((cls, patches), dim=1))
        text_type = self.token_type_embeddings.weight[0]
        image_type = self.token_type_embeddings.weight[1:count + 1].repeat(ids.size(0) // count, 1)[:, None]
        return torch.cat((words + text_type, image + image_type), dim=1)


class Backbone(ViTBackbone):
    embedder_class = JointEmbedding
    encoder_class = ManualViTEncoder

    def __init__(self, config):
        super().__init__(config)
        self.pooler = nn.ModuleDict({"dense": nn.Linear(config.hidden_size, config.hidden_size)})


class ViltTask(TypedModelBase):
    image_count = 1
    config_class = ViltConfig
    base_model_prefix = "vilt"
    _supports_sdpa = False
    _supports_flash_attn = False
    _supports_flex_attn = False
    _supports_attention_backend = False
    main_input_name = "pixel_values"
    input_modalities = ("image", "text")
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.vilt = Backbone(config)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, JointEmbedding):
            init.trunc_normal_(module.class_embedding, std=self.config.initializer_range)
            init.trunc_normal_(module.position_embedding, std=self.config.initializer_range)
        elif isinstance(module, Text):
            init.copy_(module.position_ids, torch.arange(module.position_ids.size(1))[None])

    def get_input_embeddings(self):
        return self.vilt.embedder.text_embeddings.token_embedding

    def forward(self, input_ids, pixel_values, attention_mask=None, token_type_ids=None, pixel_mask=None, **kwargs):
        if input_ids.size(1) > self.config.max_position_embeddings:
            raise ValueError("ViLT text exceeds the configured token limit")
        if pixel_values.size(0) != input_ids.size(0):
            raise ValueError("ViLT requires one image per text")
        if pixel_mask is not None and not pixel_mask.all():
            raise ValueError("ViLT requires unpadded images")
        types = torch.zeros_like(input_ids) if token_type_ids is None else token_type_ids
        count = self.image_count
        batch = input_ids.size(0)
        if count > 1:
            if pixel_values.ndim != 5 or pixel_values.size(1) != count:
                raise ValueError("ViLT NLVR2 requires two images per statement")
            pixel_values = pixel_values.flatten(0, 1)
            input_ids = input_ids.repeat_interleave(count, dim=0)
            types = types.repeat_interleave(count, dim=0)
            if attention_mask is not None:
                attention_mask = attention_mask.repeat_interleave(count, dim=0)
        hidden = self.vilt.embedder(input_ids, pixel_values, types, count)
        mask = None
        if attention_mask is not None:
            valid = F.pad(attention_mask, (0, hidden.size(1) - input_ids.size(1)), value=1)
            mask = (1 - valid.to(hidden))[:, None, None, :] * torch.finfo(hidden.dtype).min
        encoded = self.vilt.encoder(hidden, attention_mask=mask).last_hidden_state
        pooled = self.vilt.pooler.dense(self.vilt.final_layernorm(encoded[:, 0])).tanh()
        return ImageClassifierOutput(logits=self._score(pooled.reshape(batch, -1)))


class ViltForImageAndTextRetrieval(ViltTask):
    def __init__(self, config):
        super().__init__(config)
        self.rank_output = nn.Linear(config.hidden_size, 1)
        self.post_init()

    def _score(self, pooled):
        return self.rank_output(pooled)


class ViltForQuestionAnswering(ViltTask):
    def __init__(self, config):
        super().__init__(config)
        d = config.hidden_size
        self.classifier = nn.Sequential(nn.Linear(d * self.image_count, 2*d), nn.LayerNorm(2*d), nn.GELU(), nn.Linear(2*d, config.num_labels))
        self.post_init()

    def _score(self, pooled):
        return self.classifier(pooled)


class ViltForImagesAndTextClassification(ViltForQuestionAnswering):
    image_count = 2

    def __init__(self, config):
        if config.num_images != 2 or config.modality_type_vocab_size != 3:
            raise ValueError("ViLT NLVR2 requires two images and three modality embeddings")
        super().__init__(config)
