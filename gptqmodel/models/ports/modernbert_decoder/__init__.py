# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Autoregressive ModernBERT with interleaved full and sliding-window layers."""
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import ForwardTraits, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..configuration import ModelingConfig
from ..inkling2_loop.conversion import CheckpointRename
from ..native.gemma2.modeling_gemma2 import Gemma2Model
from ..native.gemma3.modeling_gemma3 import Gemma3ModelBase, Gemma3RotaryEmbedding
from ..native.llama.modeling_llama import LlamaAttn
from ..runtime import (
    CausalLMOutputWithPast,
    GenerationMixin,
    GenericForSequenceClassification,
    GradientCheckpointingLayer,
    can_return_tuple,
    get_checkpoint_conversion_mapping,
    register_checkpoint_conversion_mapping,
    slice_logits_to_keep,
)


_CHECKPOINT_CONVERSION_MAPPING = [
    CheckpointRename(source_patterns=r"\.attn\.q_proj\.", target_patterns=r".attn.q."),
    CheckpointRename(source_patterns=r"\.attn\.k_proj\.", target_patterns=r".attn.k."),
    CheckpointRename(source_patterns=r"\.attn\.v_proj\.", target_patterns=r".attn.v."),
    CheckpointRename(source_patterns=r"\.attn\.Wo\.", target_patterns=r".attn.out."),
    CheckpointRename(source_patterns=r"\.mlp\.Wi\.", target_patterns=r".mlp.gate_up."),
    CheckpointRename(source_patterns=r"\.mlp\.Wo\.", target_patterns=r".mlp.down."),
]
if get_checkpoint_conversion_mapping("modernbert-decoder") is None:
    register_checkpoint_conversion_mapping("modernbert-decoder", _CHECKPOINT_CONVERSION_MAPPING)


class ModernBertDecoderConfig(ModelingConfig):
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
        self.fused_gate_up = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=config.mlp_bias)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)
        self.act = ACT2FN[config.hidden_activation]
        self.drop = nn.Dropout(config.mlp_dropout)

    def forward(self, x):
        gate, value = self.fused_gate_up(x).chunk(2, dim=-1)
        return self.down(self.drop(self.act(gate) * value))


class ModernBertDecoderAttn(LlamaAttn):
    """Attention with the canonical ``out`` projection registered by ``LlamaAttn``."""


class ModernBertDecoderLayer(GradientCheckpointingLayer):
    attn_class = ModernBertDecoderAttn

    def __init__(self, config, index):
        super().__init__()
        self.attn_norm = _norm(config) if index else nn.Identity()
        self.self_attn = self.attn_class(config, index)
        self.mlp_norm = _norm(config)
        self.mlp = ModernBertDecoderMLP(config)
        self.attn_drop = nn.Dropout(config.attention_dropout)
        self.layer_type = config.layer_types[index]

    def forward(self, hidden_states, position_embeddings, **kwargs):
        delta, _ = self.self_attn(self.attn_norm(hidden_states),
                             position_embeddings=position_embeddings[self.layer_type], **kwargs)
        x = hidden_states + self.attn_drop(delta)
        return x + self.mlp(self.mlp_norm(x))


class ModernBertEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.norm = _norm(config)
        self.drop = nn.Dropout(config.embedding_dropout)


class ModernBertRotaryEmbedding(Gemma3RotaryEmbedding):
    def forward(self, x, position_ids):
        rotary = super().forward
        return {kind: rotary(x, position_ids, kind) for kind in self.layer_types}


class ModernBertDecoderModel(Gemma3ModelBase):
    input_modalities = ("text",)
    config_class = ModernBertDecoderConfig
    no_split_modules = ["ModernBertDecoderLayer"]
    _can_record_outputs = {"hidden_states": ModernBertDecoderLayer, "attentions": ModernBertDecoderAttn}

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = ModernBertEmbeddings(config)
        self.layers = nn.ModuleList(ModernBertDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.final_norm = _norm(config)
        self.rotary_emb = ModernBertRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @property
    def norm(self):
        return self.final_norm

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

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


class ModernBertDecoderForCausalLM(Gemma3ModelBase, GenerationMixin):
    forward_traits = ForwardTraits(logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    input_modalities = ("text",)
    config_class = ModernBertDecoderConfig
    no_split_modules = ModernBertDecoderModel.no_split_modules
    _can_record_outputs = ModernBertDecoderModel._can_record_outputs
    _tied_weights_keys = {"decoder.weight": "model.embeddings.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = ModernBertDecoderModel(config)
        self.lm_head = ModernBertPredictionHead(config)
        self.decoder = nn.Linear(config.hidden_size, config.vocab, bias=config.decoder_bias)
        self.post_init()

    def get_output_embeddings(self):
        return self.decoder

    @can_return_tuple
    def forward(self, input_ids=None, labels=None, logits_to_keep=0, **kwargs):
        outputs = self.model(input_ids=input_ids, **kwargs)
        logits = self.decoder(self.lm_head(slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)))
        loss = None if labels is None else self.loss_function(
            logits=logits, labels=labels, vocab_size=self.config.vocab, **kwargs,
        )
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=outputs.cache,
                                      hidden_states=outputs.hidden_states, attentions=outputs.attentions)


class ModernBertDecoderForSequenceClassification(GenericForSequenceClassification, Gemma3ModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = ModernBertDecoderConfig
    base_model_class = ModernBertDecoderModel
    input_modalities = ("text",)
    no_split_modules = ModernBertDecoderModel.no_split_modules
    _can_record_outputs = ModernBertDecoderModel._can_record_outputs

    def _init_sequence_head(self, config):
        self.head = ModernBertPredictionHead(config)
        self.drop = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, self.num_labels, bias=config.classifier_bias)

    def score(self, hidden_states):
        return self.classifier(self.drop(self.head(hidden_states)))
