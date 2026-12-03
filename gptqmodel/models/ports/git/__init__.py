# SPDX-License-Identifier: Apache-2.0
"""Microsoft GIT conditions a post-normalized causal text decoder on CLIP image features."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.utils import can_return_tuple
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..native.clip.configuration_clip import CLIPVisionConfig
from ..native.clip.modeling_clip import CLIPVisionModel
from ..native.roberta.configuration_roberta import RobertaConfig
from ..native.roberta.modeling_roberta import RobertaLayer, RobertaPreTrainedModel


class GitVisionConfig(CLIPVisionConfig):
    model_type = "git_vision_model"
    patch_size: int = 16


class GitConfig(RobertaConfig):
    model_type = "git"
    sub_configs = {"vision_config": GitVisionConfig}
    vision_config: dict | GitVisionConfig | None = None
    vocab_size: int = 30522
    num_hidden_layers: int = 6
    max_position_embeddings: int = 1024
    pad_token_id: int = 0
    bos_token_id: int = 101
    eos_token_id: int = 102
    num_image_with_embedding: int | None = None
    tie_word_embeddings: bool = False
    is_decoder: bool = True

    def __post_init__(self, **kwargs):
        if not isinstance(self.vision_config, GitVisionConfig):
            self.vision_config = GitVisionConfig(**(self.vision_config or {}))
        super().__post_init__(**kwargs)


class _TextEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, embeddings, position_ids):
        return self.dropout(self.LayerNorm(embeddings + self.position_embeddings(position_ids)))


class GitModel(RobertaPreTrainedModel):
    config_class = GitConfig
    base_model_prefix = "git"
    _no_split_modules = ["RobertaLayer", "CLIPEncoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = _TextEmbeddings(config)
        self.image_encoder = nn.Module()
        self.image_encoder.vision_model = CLIPVisionModel(config.vision_config)
        self.visual_projection = nn.Module()
        self.visual_projection.visual_projection = nn.Sequential(
            nn.Linear(config.vision_config.hidden_size, config.hidden_size), nn.LayerNorm(config.hidden_size)
        )
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(RobertaLayer(config, i) for i in range(config.num_hidden_layers))
        if config.num_image_with_embedding:
            self.img_temporal_embedding = nn.ParameterList(
                nn.Parameter(torch.zeros(1, 1, config.vision_config.hidden_size))
                for _ in range(config.num_image_with_embedding)
            )
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    def _visual_tokens(self, pixels, interpolate):
        if pixels.ndim == 4:
            vision = self.image_encoder.vision_model(pixels, interpolate_pos_encoding=interpolate).last_hidden_state
            vision = self.image_encoder.vision_model.post_layernorm(vision)
        elif pixels.ndim == 5:
            frames = []
            for index, frame in enumerate(pixels.unbind(1)):
                features = self.image_encoder.vision_model(frame, interpolate_pos_encoding=interpolate).last_hidden_state
                frames.append(self.image_encoder.vision_model.post_layernorm(features) + self.img_temporal_embedding[index])
            vision = torch.cat(frames, 1)
        else:
            raise ValueError("GIT expects a BCHW image or a BTCHW video")
        return self.visual_projection.visual_projection(vision)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, position_ids=None, pixel_values=None,
                cache=None, use_cache=None, interpolate_pos_encoding=False, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        past = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)[None, :] + past
        hidden = self.embeddings(inputs_embeds, position_ids)
        image_length = 0
        if pixel_values is not None:
            visual = self._visual_tokens(pixel_values, interpolate_pos_encoding)
            visual = visual.repeat_interleave(hidden.size(0) // visual.size(0), 0)
            image_length = visual.size(1)
            hidden = torch.cat((visual, hidden), 1)
        if attention_mask is not None and attention_mask.ndim == 2:
            missing = past + hidden.size(1) - attention_mask.size(1)
            if missing > 0:
                attention_mask = F.pad(attention_mask, (missing, 0), value=1)

        def image_prefix(batch, head, query, key):
            return (query < image_length + past) & (key < image_length + past)

        mask = create_causal_mask(self.config, hidden, attention_mask, cache,
                                  or_mask_function=image_prefix if image_length else None)
        for layer in self.encoder.layer:
            hidden = layer(hidden, attention_mask=mask, cache=cache, **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=hidden, cache=cache)


class GitForCausalLM(RobertaPreTrainedModel, GenerationMixin):
    config_class = GitConfig
    base_model_prefix = "git"
    _tied_weights_keys = {"output.weight": "git.embeddings.word_embeddings.weight"}
    _no_split_modules = GitModel._no_split_modules

    def __init__(self, config):
        super().__init__(config)
        self.git = GitModel(config)
        self.output = nn.Linear(config.hidden_size, config.vocab_size)
        self.post_init()

    def get_output_embeddings(self):
        return self.output

    def set_output_embeddings(self, value):
        self.output = value

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, pixel_values=None, cache=None, position_ids=None,
                labels=None, logits_to_keep=0, **kwargs):
        outputs = self.git(input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                           pixel_values=pixel_values, cache=cache, position_ids=position_ids, **kwargs)
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.output(outputs.last_hidden_state[:, indices])
        loss = None if labels is None else self.loss_function(
            logits=logits[:, -labels.size(1):], labels=labels, vocab_size=self.config.vocab_size, **kwargs
        )
        return CausalLMOutputWithPast(logits=logits, loss=loss, cache=outputs.cache,
                                      attentions=outputs.attentions, hidden_states=outputs.hidden_states)
