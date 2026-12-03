# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Autoregressive ModernBERT with interleaved full and sliding-window layers."""
from torch import nn
from transformers.activations import ACT2FN
from transformers.configuration_utils import PreTrainedConfig
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import slice_logits_to_keep
from transformers.utils import can_return_tuple

from ..native.gemma2.modeling_gemma2 import Gemma2Model
from ..native.gemma3.modeling_gemma3 import Gemma3PreTrainedModel, Gemma3RotaryEmbedding
from ..native.llama.modeling_llama import LlamaAttention


class ModernBertDecoderConfig(PreTrainedConfig):
    model_type = "modernbert-decoder"
    vocab_size: int = 50368
    hidden_size: int = 768
    intermediate_size: int = 1152
    num_hidden_layers: int = 22
    num_attention_heads: int = 12
    max_position_embeddings: int = 8192
    hidden_activation: str = "gelu"
    classifier_activation: str = "gelu"
    norm_eps: float = 1e-5
    norm_bias: bool = False
    attention_bias: bool = False
    mlp_bias: bool = False
    decoder_bias: bool = True
    classifier_bias: bool = False
    embedding_dropout: float = 0.0
    attention_dropout: float = 0.0
    mlp_dropout: float = 0.0
    classifier_dropout: float = 0.0
    local_attention: int = 128
    layer_types: list[str] | None = None
    rope_parameters: dict | None = None
    initializer_range: float = 0.02
    initializer_cutoff_factor: float = 2.0
    tie_word_embeddings: bool = True
    use_cache: bool = True
    pad_token_id: int = 50283
    bos_token_id: int = 50281
    eos_token_id: int = 50282
    cls_token_id: int = 50281
    sep_token_id: int = 50282

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            stride = kwargs.pop("global_attn_every_n_layers", 3)
            self.layer_types = ["full_attention" if i % stride == 0 else "sliding_attention"
                                for i in range(self.num_hidden_layers)]
        if self.rope_parameters is None:
            self.rope_parameters = {
                "sliding_attention": {"rope_type": "default", "rope_theta": kwargs.pop("local_rope_theta", 10000.0)},
                "full_attention": {"rope_type": "default", "rope_theta": kwargs.pop("global_rope_theta", 160000.0)},
            }
        self.sliding_window = self.local_attention // 2
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.num_key_value_heads = self.num_attention_heads
        super().__post_init__(**kwargs)


def _norm(config):
    return nn.LayerNorm(config.hidden_size, eps=config.norm_eps, bias=config.norm_bias)


class ModernBertDecoderMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.Wi = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=config.mlp_bias)
        self.Wo = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)
        self.act = ACT2FN[config.hidden_activation]
        self.drop = nn.Dropout(config.mlp_dropout)

    def forward(self, x):
        gate, value = self.Wi(x).chunk(2, dim=-1)
        return self.Wo(self.drop(self.act(gate) * value))


class ModernBertDecoderAttention(nn.Module):
    forward = LlamaAttention.forward

    def __init__(self, config, index):
        super().__init__()
        self.config = config
        self.layer_idx = index
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        size = config.hidden_size
        kv_size = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(size, kv_size, bias=config.attention_bias)
        self.v_proj = nn.Linear(size, kv_size, bias=config.attention_bias)
        self.Wo = nn.Linear(config.num_attention_heads * self.head_dim, size, bias=config.attention_bias)

    @property
    def o_proj(self):
        return self.Wo


class ModernBertDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.attn_norm = _norm(config) if index else nn.Identity()
        self.attn = ModernBertDecoderAttention(config, index)
        self.mlp_norm = _norm(config)
        self.mlp = ModernBertDecoderMLP(config)
        self.attn_drop = nn.Dropout(config.attention_dropout)
        self.layer_type = config.layer_types[index]

    def forward(self, hidden_states, position_embeddings, **kwargs):
        delta, _ = self.attn(self.attn_norm(hidden_states),
                             position_embeddings=position_embeddings[self.layer_type], **kwargs)
        x = hidden_states + self.attn_drop(delta)
        return x + self.mlp(self.mlp_norm(x))


class ModernBertEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.norm = _norm(config)
        self.drop = nn.Dropout(config.embedding_dropout)


class ModernBertRotaryEmbedding(Gemma3RotaryEmbedding):
    def forward(self, x, position_ids):
        rotary = super().forward
        return {kind: rotary(x, position_ids, kind) for kind in self.layer_types}


class ModernBertDecoderModel(Gemma3PreTrainedModel):
    input_modalities = ("text",)
    config_class = ModernBertDecoderConfig
    _no_split_modules = ["ModernBertDecoderLayer"]
    _can_record_outputs = {"hidden_states": ModernBertDecoderLayer, "attentions": ModernBertDecoderAttention}

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = ModernBertEmbeddings(config)
        self.layers = nn.ModuleList(ModernBertDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.final_norm = _norm(config)
        self.rotary_emb = ModernBertRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @property
    def norm(self):
        return self.final_norm

    def get_input_embeddings(self):
        return self.embeddings.tok_embeddings

    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply input_ids or inputs_embeds.")
        x = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        x = self.embeddings.drop(self.embeddings.norm(x))
        return Gemma2Model.forward(self, inputs_embeds=x, **kwargs)


class ModernBertPredictionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size, bias=config.classifier_bias)
        self.act = ACT2FN[config.classifier_activation]
        self.norm = _norm(config)

    def forward(self, x):
        return self.norm(self.act(self.dense(x)))


class ModernBertDecoderForCausalLM(Gemma3PreTrainedModel, GenerationMixin):
    input_modalities = ("text",)
    config_class = ModernBertDecoderConfig
    _no_split_modules = ModernBertDecoderModel._no_split_modules
    _can_record_outputs = ModernBertDecoderModel._can_record_outputs
    _tied_weights_keys = {"decoder.weight": "model.embeddings.tok_embeddings.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = ModernBertDecoderModel(config)
        self.lm_head = ModernBertPredictionHead(config)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=config.decoder_bias)
        self.post_init()

    def get_output_embeddings(self):
        return self.decoder

    @can_return_tuple
    def forward(self, input_ids=None, labels=None, logits_to_keep=0, **kwargs):
        outputs = self.model(input_ids=input_ids, **kwargs)
        logits = self.decoder(self.lm_head(slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)))
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size)
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=outputs.cache,
                                      hidden_states=outputs.hidden_states, attentions=outputs.attentions)
