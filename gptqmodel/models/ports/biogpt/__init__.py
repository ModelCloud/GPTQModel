# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BioGPT's autoregressive biomedical text decoder."""
import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, Objective
from gptqmodel_torch.model_nodes import inherit_module_node
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..configuration import ModelingConfig
from ..native.bart.modeling_bart import BartScaledWordEmbedding
from ..native.llama.modeling_llama import LlamaForCausalLM
from ..native.opt.modeling_opt import OPTAttn, OPTModelBase
from ..runtime import (
    BaseModelOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
    capture_outputs,
    create_causal_mask,
    merge_with_config_defaults,
)


class BioGptConfig(ModelingConfig):
    model_type = "biogpt"
    vocab_size: int = 42384
    hidden_size: int = 1024
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    intermediate_size: int = 4096
    max_position_embeddings: int = 1024
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.1
    classifier_dropout: float | None = None
    attention_probs_dropout_prob: float = 0.1
    activation_dropout: float = 0.0
    layerdrop: float = 0.0
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-12
    scale_embedding: bool = True
    use_cache: bool = True
    tie_word_embeddings: bool = True
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int = 2
    enable_bias = True
    attribute_map = {"attention_dropout": "attention_probs_dropout_prob"}


class BioGptDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.self_attn = OPTAttn(config, index, pre_scale_query=False)
        self.self_attn_layer_norm = nn.LayerNorm(config.hidden_size)
        self.final_layernorm = nn.LayerNorm(config.hidden_size)
        self.up = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act = ACT2FN[config.hidden_act]
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.act_dropout = nn.Dropout(config.activation_dropout)

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        delta, _ = self.self_attn(self.self_attn_layer_norm(hidden_states), attention_mask=attention_mask,
                                  cache=cache, **kwargs)
        hidden_states = hidden_states + self.dropout(delta)
        activated = self.act(self.up(self.final_layernorm(hidden_states)))
        return hidden_states + self.dropout(self.down(self.act_dropout(activated)))


class BioGptModel(OPTModelBase):
    config_class = BioGptConfig
    base_model_prefix = "biogpt"
    no_split_modules = ["BioGptDecoderLayer"]
    _can_record_outputs = {"hidden_states": BioGptDecoderLayer, "attentions": OPTAttn}

    def __init__(self, config):
        super().__init__(config)
        scale = config.hidden_size**0.5 if config.scale_embedding else 1.0
        self.token_embedding = BartScaledWordEmbedding(config.vocab, config.hidden_size, config.pad_token_id, scale)
        self.embed_positions = nn.Embedding(config.max_position_embeddings + 2, config.hidden_size)
        self.layers = nn.ModuleList(BioGptDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.layer_norm = nn.LayerNorm(config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, cache=None,
                use_cache=None, position_ids=None, **kwargs):
        if (inputs_embeds is None) == (input_ids is None):
            raise ValueError("Supply input_ids or inputs_embeds.")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        past = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(past, past + x.shape[1], device=x.device)[None]
        mask = create_causal_mask(config=self.config, inputs_embeds=x, attention_mask=attention_mask, cache=cache)
        x = self.dropout(x + self.embed_positions(position_ids + 2))
        for layer in self.layers:
            if self.training and self.config.layerdrop and torch.rand(()) < self.config.layerdrop:
                continue
            x = layer(x, attention_mask=mask, cache=cache, **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=self.layer_norm(x), cache=cache)


class BioGptForCausalLM(OPTModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = BioGptConfig
    base_model_prefix = "biogpt"
    no_split_modules = BioGptModel.no_split_modules
    _can_record_outputs = BioGptModel._can_record_outputs
    _tied_weights_keys = {"output_projection.weight": "biogpt.token_embedding.weight"}
    forward = LlamaForCausalLM.forward

    def __init__(self, config):
        super().__init__(config)
        self.biogpt = BioGptModel(config)
        self.output_projection = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    @property
    def model(self):
        return self.biogpt

    @property
    def lm_head(self):
        return self.output_projection

    def set_output_embeddings(self, new_embeddings):
        self.output_projection = inherit_module_node(self.output_projection, new_embeddings)

    def get_input_embeddings(self):
        return self.biogpt.token_embedding


class BioGptClassificationBase(OPTModelBase):
    config_class = BioGptConfig
    no_split_modules = BioGptModel.no_split_modules
    _can_record_outputs = BioGptModel._can_record_outputs

    def get_input_embeddings(self):
        return self.biogpt.token_embedding


class BioGptForSequenceClassification(GenericForSequenceClassification, BioGptClassificationBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    base_model_prefix = "biogpt"
    base_model_class = BioGptModel


class BioGptForTokenClassification(GenericForTokenClassification, BioGptClassificationBase):
    objective = Objective.TOKEN_CLASSIFICATION
    base_model_prefix = "biogpt"
    base_model_class = BioGptModel

    def __init__(self, config):
        BioGptClassificationBase.__init__(self, config)
        self.num_labels = config.labels
        self._register_base_model(config)
        dropout = config.hidden_dropout_prob if config.classifier_dropout is None else config.classifier_dropout
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @property
    def score(self):
        return self.classifier
