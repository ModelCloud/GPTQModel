# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Reformer with reversible residual streams and bucketed attention."""

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel_torch.cache_traits import MODEL_CACHE
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.reformer_config import REFORMER_CONFIG_GROUPS, AxialPositionConfig
from gptqmodel_torch.reformer_layers import ReformerBackbone
from gptqmodel_torch.reformer_layers import ReformerCache as ReformerCache
from gptqmodel_torch.text_traits import StateLayout, TextTraits

from ..configuration import ModelingConfig
from ..configuration_group import GroupedConfigMixin
from ..native.auto import NativeModelBase
from ..runtime import BaseModelOutputWithPast, CausalLMOutputWithPast, GenerationMixin


class ReformerConfig(GroupedConfigMixin, ModelingConfig):
    AxialPositionConfig = AxialPositionConfig
    config_groups = REFORMER_CONFIG_GROUPS
    model_type = "reformer"
    vocab_size: int = 320
    hidden_size: int = 256
    feed_forward_size: int = 512
    attention_head_size: int = 64
    num_attention_heads: int = 12
    attn_layers: list | tuple = ("local", "lsh", "local", "lsh", "local", "lsh")
    axial_pos_embds: bool = True
    axial_pos_shape: list | tuple = (64, 64)
    axial_pos_embds_dim: list | tuple = (64, 192)
    axial_norm_std: float = 1.0
    classifier_dropout: float | None = None
    hidden_act: str = "relu"
    hidden_dropout_prob: float = 0.05
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    local_num_chunks_before: int = 1
    local_num_chunks_after: int = 0
    local_attention_probs_dropout_prob: float = 0.05
    local_attn_chunk_length: int = 64
    lsh_num_chunks_before: int = 1
    lsh_num_chunks_after: int = 0
    lsh_attention_probs_dropout_prob: float = 0.0
    lsh_attn_chunk_length: int = 64
    hash_seed: int | None = None
    num_buckets: int | list | None = None
    num_hashes: int = 1
    max_position_embeddings: int = 4096
    is_decoder: bool = False
    pad_token_id: int | None = 0
    eos_token_id: int | None = 2
    tie_word_embeddings: bool = False
    use_cache: bool = True

    def __post_init__(self, **kwargs):
        self.num_hidden_layers = len(self.attn_layers)
        super().__post_init__(**kwargs)


@dataclass
class ReformerCausalLMOutput(CausalLMOutputWithPast):
    @property
    def past_buckets_states(self):
        return self.cache


class ReformerModel(ReformerBackbone, NativeModelBase):
    config_class = ReformerConfig
    base_model_prefix = "reformer"
    no_split_modules = ["ReformerLayer"]

    def __init__(self, config):
        super().__init__(config)
        self._init_reformer(config)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, cache=None,
                use_cache=None, num_hashes=None, **kwargs):
        if not self.config.is_decoder:
            if cache is not None:
                raise ValueError("Bidirectional Reformer cannot reuse cached states")
            use_cache = False
        x, cache = self.encode(
            self.config, input_ids, attention_mask, position_ids, inputs_embeds, cache, use_cache, num_hashes,
        )
        return BaseModelOutputWithPast(last_hidden_state=x, cache=cache)


class ReformerHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.decoder = nn.Linear(2 * config.hidden_size, config.vocab)

    def forward(self, x):
        return self.decoder(x)


class ReformerLanguageModel(NativeModelBase):
    config_class = ReformerConfig
    base_model_prefix = "reformer"
    no_split_modules = ["ReformerLayer"]
    # Older releases serialized constants that the attention code supplies.
    _keys_to_ignore_on_load_unexpected = {
        r"^reformer\.encoder\.layers\.\d+\.attention\.self_attention\.(?:self_)?mask_value_float(?:16|32)$",
    }

    def __init__(self, config):
        super().__init__(config)
        self.reformer = ReformerModel(config)
        self.lm_head = ReformerHead(config)
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        # Released checkpoints can store an unused outer head bias, and some
        # older exports store the decoder bias under that name alone.
        if "lm_head.bias" in state_dict:
            state_dict = dict(state_dict)
            legacy_bias = state_dict.pop("lm_head.bias")
            state_dict.setdefault("lm_head.decoder.bias", legacy_bias)
        return state_dict

    def get_input_embeddings(self):
        return self.reformer.get_input_embeddings()

    def get_output_embeddings(self):
        return self.lm_head.decoder


class ReformerModelWithLMHead(ReformerLanguageModel, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    cache_traits = MODEL_CACHE
    text_traits = TextTraits(state=StateLayout.REQUEST_CACHE, full_prefill=True)

    def __init__(self, config):
        if not config.is_decoder:
            raise ValueError("Reformer decoder quantization requires is_decoder=True")
        super().__init__(config)

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, cache=None, past_buckets_states=None, labels=None,
                logits_to_keep=0, use_cache=None, **kwargs):
        cache = past_buckets_states if cache is None else cache
        out = self.reformer(input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds,
                            cache=cache, use_cache=use_cache, **kwargs)
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(out.last_hidden_state[:, indices])
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab, **kwargs) if labels is not None else None
        return ReformerCausalLMOutput(logits=logits, loss=loss, cache=out.cache)
