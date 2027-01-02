# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 speculative decoding from the parent model's read-only KV states."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..configuration import ModelingConfig
from ..model_entry import TypedModelBase
from ..native.gemma4.configuration_gemma4 import Gemma4TextConfig
from ..native.gemma4.modeling_gemma4 import Gemma4TextModel
from ..native.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
from ..native.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedTextModel
from ..runtime import CausalLMOutputWithPast, GenerationMixin, SubConfigSpec


class Gemma4AssistantConfig(ModelingConfig):
    model_type = "gemma4_assistant"
    sub_configs_defaults = {"text_config": SubConfigSpec(Gemma4TextConfig, init_kwargs={
        "num_hidden_layers": 4, "num_kv_shared_layers": 4, "hidden_size": 256, "intermediate_size": 2048,
        "num_attention_heads": 4, "num_key_value_heads": 1, "hidden_size_per_layer_input": 0,
        "layer_types": ["sliding_attention"] * 3 + ["full_attention"], "use_double_wide_mlp": False,
    })}
    text_config: Gemma4TextConfig | dict | None = None
    tie_word_embeddings: bool = True
    backbone_hidden_size: int = 1536
    num_centroids: int = 2048
    centroid_intermediate_top_k: int = 32
    use_ordered_embeddings: bool = False

    def get_text_config(self, decoder=False, encoder=False):
        return self.text_config


class Gemma4UnifiedAssistantConfig(Gemma4AssistantConfig):
    model_type = "gemma4_unified_assistant"
    sub_configs_defaults = {"text_config": SubConfigSpec(Gemma4UnifiedTextConfig, init_kwargs={
        "num_hidden_layers": 4, "num_kv_shared_layers": 4, "hidden_size": 1024, "intermediate_size": 8192,
        "num_attention_heads": 16, "num_key_value_heads": 8,
        "layer_types": ["sliding_attention"] * 3 + ["full_attention"], "use_double_wide_mlp": False,
    })}
    text_config: Gemma4UnifiedTextConfig | dict | None = None


@dataclass
class Gemma4AssistantOutput(CausalLMOutputWithPast):
    last_hidden_state: torch.Tensor | None = None


class OrderedVocabulary(nn.Module):
    def __init__(self, config):
        super().__init__()
        cfg = config.text_config
        if cfg.vocab % config.centroids or not 0 < config.centroid_intermediate_top_k <= config.centroids:
            raise ValueError("Centroids must partition the assistant vocabulary")
        self.top_k = config.centroid_intermediate_top_k
        self.centroids = nn.Linear(cfg.hidden_size, config.centroids, bias=False)
        self.register_buffer("token_ordering", torch.arange(cfg.vocab))

    def forward(self, hidden, weights):
        groups = self.centroids(hidden).argsort(dim=-1, descending=True, stable=True)[..., :self.top_k]
        tokens = self.token_ordering.view(self.centroids.out_features, -1)[groups].flatten(-2)
        selected = F.embedding(tokens, weights)
        scores = torch.matmul(selected, hidden.unsqueeze(-1)).squeeze(-1)
        floor = scores.amin() - 1
        logits = floor.expand(*hidden.shape[:-1], weights.shape[0])
        return logits.scatter(-1, tokens, scores)


class Gemma4AssistantForCausalLM(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, inputs_embeds=True)
    consumes_shared_kv_states = True
    text_traits = PAGED_TEXT
    config_class = Gemma4AssistantConfig
    model_class = Gemma4TextModel
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        text = config.text_config
        if text.kv_shared_layers != text.layers_hidden:
            raise ValueError("Every assistant layer must use the parent KV states")
        self.model = self.model_class(text)
        self.pre_projection = nn.Linear(2 * config.backbone_hidden_size, text.hidden_size, bias=False)
        self.post_projection = nn.Linear(text.hidden_size, config.backbone_hidden_size, bias=False)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab, bias=False)
        self.masked_embedding = OrderedVocabulary(config) if config.use_ordered_embeddings else None
        self.post_init()
        self.generation_config.num_assistant_tokens = 6
        self.generation_config.num_assistant_tokens_schedule = "constant"
        self.generation_config.is_assistant = True

    def generate(self, *args, **kwargs):
        raise ValueError("Pass this model as assistant_model to the parent Gemma model's generate method")

    def get_input_embeddings(self):
        return self.model.token_embedding

    def forward(self, inputs_embeds, position_ids, shared_kv_states, attention_mask=None, use_cache=False, input_ids=None,
                **kwargs):
        if use_cache:
            raise ValueError("The assistant reads the parent's KV states and does not allocate a cache")
        masks = {}
        for kind in set(self.config.text_config.layer_types):
            key, _ = shared_kv_states[kind]
            length = key.shape[-2]
            valid = torch.ones((inputs_embeds.shape[0], length), dtype=torch.bool, device=inputs_embeds.device)
            if attention_mask is not None:
                valid = attention_mask[:, -length:].bool()
            if kind == "sliding_attention":
                window = self.config.text_config.sliding_window
                keys = torch.arange(length, device=valid.device)
                valid = valid & (keys >= length - window - 1)
            masks[kind] = valid[:, None, None, :]
        features = self.model(
            inputs_embeds=self.pre_projection(inputs_embeds), position_ids=position_ids,
            shared_kv_states=shared_kv_states, attention_mask=masks, use_cache=False,
        ).last_hidden_state
        logits = (self.lm_head(features) if self.masked_embedding is None
                  else self.masked_embedding(features, self.lm_head.weight))
        return Gemma4AssistantOutput(logits=logits, last_hidden_state=self.post_projection(features))


class Gemma4UnifiedAssistantForCausalLM(Gemma4AssistantForCausalLM):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = Gemma4UnifiedAssistantConfig
    model_class = Gemma4UnifiedTextModel


def checkpoint_key(name):
    aliases = {"embed_tokens": "token_embedding", "q_proj": "q", "o_proj": "out", "gate_proj": "gate",
               "up_proj": "up", "down_proj": "down"}
    return ".".join(aliases.get(part, part) for part in name.split("."))
