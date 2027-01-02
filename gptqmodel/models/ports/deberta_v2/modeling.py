# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import EAGER
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.bert_layers import BertPredictionTransform
from gptqmodel_torch.execution_traits import Objective

from ..bert_decoders.modeling import BertPredictionHead
from ..configuration import ModelingConfig
from ..native.roberta.modeling_roberta import RobertaFFNOutput, RobertaIntermediate, RobertaModelBase, RobertaOutput
from ..runtime import (
    BaseModelOutput,
    GradientCheckpointingLayer,
    MaskedLMOutput,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
    capture_outputs,
    merge_with_config_defaults,
)
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output
from .checkpoint import checkpoint_key


class DebertaV2Config(ModelingConfig):
    model_type = "deberta-v2"
    vocab_size: int = 128100
    hidden_size: int = 1536
    intermediate_size: int = 6144
    num_hidden_layers: int = 24
    num_attention_heads: int = 24
    hidden_act: str = "gelu"
    max_position_embeddings: int = 512
    type_vocab_size: int = 0
    relative_attention: bool = False
    position_biased_input: bool = True
    share_att_key: bool = False
    max_relative_positions: int = -1
    position_buckets: int = -1
    pos_att_type: list | str | None = None
    norm_rel_ebd: str = "none"
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    pad_token_id: int = 0
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-7
    tie_word_embeddings: bool = True
    legacy: bool = True
    pooler_hidden_act: str = "gelu"
    pooler_dropout: float = 0.0
    cls_dropout: float | None = None
    embedding_size: int | None = None

    def __post_init__(self, **kwargs):
        if self.embedding_size is None:
            self.embedding_size = self.hidden_size
        super().__post_init__(**kwargs)


class DebertaV2Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.embedding_size
        self.token_embedding = nn.Embedding(config.vocab, width, config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, width) if config.position_biased_input else None
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, width) if config.type_vocab_size else None
        self.embed_proj = nn.Linear(width, config.hidden_size, bias=False) if width != config.hidden_size else None
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, x, mask, token_type_ids, position_ids):
        if self.position_embeddings is not None:
            if position_ids is None:
                position_ids = torch.arange(x.size(1), device=x.device)
            x = x + self.position_embeddings(position_ids)
        if self.token_type_embeddings is not None:
            if token_type_ids is None:
                token_type_ids = torch.zeros(x.shape[:2], device=x.device, dtype=torch.long)
            x = x + self.token_type_embeddings(token_type_ids)
        if self.embed_proj is not None:
            x = self.embed_proj(x)
        return self.dropout(self.LayerNorm(x) * mask.unsqueeze(-1))


class DisentangledAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.attn_heads = config.attn_heads
        self.head_dim = width // self.attn_heads
        self.fused = config.model_type == "deberta"
        if self.fused:
            self.in_proj = nn.Linear(width, 3 * width, bias=False)
            self.q_bias = nn.Parameter(torch.zeros(width))
            self.v_bias = nn.Parameter(torch.zeros(width))
        else:
            self.q = nn.Linear(width, width)
            self.k = nn.Linear(width, width)
            self.v = nn.Linear(width, width)
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.pos_dropout = nn.Dropout(config.hidden_dropout_prob)
        terms = config.pos_att_type or ()
        self.c2p = config.relative_attention and "c2p" in terms
        self.p2c = config.relative_attention and "p2c" in terms
        if self.fused:
            if self.c2p:
                self.pos_proj = nn.Linear(width, width, bias=False)
            if self.p2c:
                self.pos_q_proj = nn.Linear(width, width)
        elif self.c2p and not config.share_att_key:
            self.pos_key_proj = nn.Linear(width, width)
        if self.p2c and not self.fused and not config.share_att_key:
            self.pos_query_proj = nn.Linear(width, width)
        self.scale = math.sqrt(self.head_dim * (1 + self.c2p + self.p2c))

    def split(self, x):
        return x.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)

    def forward(self, x, attention_mask, table, offsets):
        if self.fused:
            # Original DeBERTa interleaves Q, K and V within each head.
            packed = self.in_proj(x).unflatten(-1, (self.attn_heads, 3, self.head_dim))
            q, k, v = packed.transpose(1, 2).unbind(3)
            q = q + self.q_bias.view(self.attn_heads, 1, self.head_dim)
            v = v + self.v_bias.view(self.attn_heads, 1, self.head_dim)
        else:
            q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))
        scores = q @ k.transpose(-1, -2)
        if table is not None:
            positions = self.pos_dropout(table.unsqueeze(0))
            indices = offsets.expand_as(scores)
            if self.c2p:
                project = self.pos_proj if self.fused else getattr(self, "pos_key_proj", self.k)
                keys = self.split(project(positions))
                scores = scores + (q @ keys.transpose(-1, -2)).gather(-1, indices)
            if self.p2c:
                project = self.pos_q_proj if self.fused else getattr(self, "pos_query_proj", self.q)
                queries = self.split(project(positions))
                bias = (k @ queries.transpose(-1, -2)).gather(-1, indices.transpose(-1, -2))
                scores = scores + bias.transpose(-1, -2)
        logits = (scores / self.scale).masked_fill(~attention_mask, torch.finfo(scores.dtype).min)
        weights = self.dropout(logits.softmax(-1))
        return (weights @ v).transpose(1, 2).reshape_as(x), weights


class DebertaV2Layer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.attn = nn.ModuleDict({"self": DisentangledAttn(config), "output": RobertaOutput(config, config.hidden_size)})
        self.intermediate = RobertaIntermediate(config)
        self.output = RobertaFFNOutput(config, config.intermediate_size)

    def forward(self, hidden_states, attention_mask, table=None, offsets=None, **kwargs):
        context, _ = self.attn.self(hidden_states, attention_mask, table, offsets)
        x = self.attn.output(context, hidden_states)
        return self.output(self.intermediate(x), x)


class DebertaV2Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList(DebertaV2Layer(config) for _ in range(config.layers_hidden))
        self.relative = config.relative_attention
        if self.relative:
            self.limit = config.max_relative_positions if config.max_relative_positions > 0 else config.max_position_embeddings
            self.buckets = config.position_buckets
            self.span = self.buckets if self.buckets > 0 else self.limit
            self.rel_embeddings = nn.Embedding(self.span * 2, config.hidden_size)
        self.LayerNorm = (nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
                          if "layer_norm" in config.norm_rel_ebd else nn.Identity())

    def indices(self, length, device):
        positions = torch.arange(length, device=device)
        delta = positions[:, None] - positions
        if self.buckets > 0:
            # Exact distances near the diagonal, logarithmic buckets farther away.
            mid = self.buckets // 2
            magnitude = delta.abs()
            log_distance = (magnitude.clamp_min(mid) / mid).log() / math.log((self.limit - 1) / mid)
            outer = mid + (log_distance * (mid - 1)).ceil().long()
            delta = torch.where(magnitude <= mid, delta, delta.sign() * outer)
        return (delta + self.span).clamp(0, 2 * self.span - 1)

    def forward(self, x, mask):
        table = self.LayerNorm(self.rel_embeddings.weight) if self.relative else None
        offsets = self.indices(x.size(1), x.device) if self.relative else None
        for layer in self.layer:
            x = layer(x, attention_mask=mask, table=table, offsets=offsets)
        return x


class DebertaV2Model(RobertaModelBase):
    config_class = DebertaV2Config
    base_model_prefix = "deberta"
    attn_features = EAGER
    no_split_modules = ["DebertaV2Layer"]
    _can_record_outputs = {"hidden_states": DebertaV2Layer, "attentions": DisentangledAttn}

    def __init__(self, config):
        super().__init__(config)
        if getattr(config, "conv_kernel_size", 0):
            raise ValueError("Convolutional DeBERTa checkpoints are unsupported")
        size = getattr(config, "attention_head_size", config.hidden_size // config.attn_heads)
        if size * config.attn_heads != config.hidden_size:
            raise ValueError("DeBERTa requires equally sized heads spanning the hidden width")
        self.embeddings = DebertaV2Embeddings(config)
        self.encoder = DebertaV2Encoder(config)
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return {checkpoint_key(name): value for name, value in state_dict.items()}

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    def set_input_embeddings(self, value):
        self.embeddings.token_embedding = value

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                output_attentions=None, output_hidden_states=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds")
        x = self.embeddings.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device) if attention_mask is None else attention_mask.bool()
        x = self.embeddings(x, mask, token_type_ids, position_ids)
        pairs = mask[:, None, :, None] & mask[:, None, None, :]
        return BaseModelOutput(last_hidden_state=self.encoder(x, pairs))


class DebertaV2TaskModel(RobertaModelBase):
    encoder_class = DebertaV2Model
    config_class = DebertaV2Config
    base_model_prefix = "deberta"
    attn_features = EAGER
    no_split_modules = DebertaV2Model.no_split_modules

    def __init__(self, config):
        super().__init__(config)
        self.deberta = self.encoder_class(config)

    def get_input_embeddings(self):
        return self.deberta.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.deberta.set_input_embeddings(value)


class DebertaV2ForMaskedLM(DebertaV2TaskModel):
    objective = Objective.MASKED_LM

    def __init__(self, config):
        super().__init__(config)
        if config.legacy:
            self._tied_weights_keys = {
                "cls.predictions.decoder.weight": "deberta.embeddings.token_embedding.weight",
                "cls.predictions.decoder.bias": "cls.predictions.bias",
            }
            self.cls = nn.ModuleDict({"predictions": BertPredictionHead(config, with_transform=True)})
        else:
            head = BertPredictionTransform(
                config.hidden_size, config.embedding_size, config.layer_norm_eps, ACT2FN[config.hidden_act],
            )
            head.bias = nn.Parameter(torch.zeros(config.vocab))
            self.lm_predictions = nn.ModuleDict({"lm_head": head})
        self.post_init()

    def get_output_embeddings(self):
        if self.config.legacy:
            return self.cls.predictions.decoder
        return self.lm_predictions.lm_head.dense

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.deberta(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        if self.config.legacy:
            logits = self.cls.predictions(encoded.last_hidden_state)
        else:
            head = self.lm_predictions.lm_head
            logits = F.linear(head(encoded.last_hidden_state), self.get_input_embeddings().weight, head.bias)
        return MaskedLMOutput(
            logits=logits, loss=None if labels is None else aligned_cross_entropy(logits, labels),
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class DebertaV2Pooler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dropout = nn.Dropout(config.pooler_dropout)
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = ACT2FN[config.pooler_hidden_act]

    def forward(self, x):
        return self.activation(self.dense(self.dropout(x[:, 0])))


class DebertaV2PooledClassifier(DebertaV2TaskModel):
    def __init__(self, config, outputs):
        super().__init__(config)
        self.pooler = DebertaV2Pooler(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob if config.cls_dropout is None else config.cls_dropout)
        self.classifier = nn.Linear(config.hidden_size, outputs)
        self.post_init()

    def classify(self, encoded):
        return self.classifier(self.dropout(self.pooler(encoded.last_hidden_state)))


class DebertaV2ForMultipleChoice(DebertaV2PooledClassifier):
    def __init__(self, config):
        super().__init__(config, 1)

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds)
        encoded = self.deberta(**inputs, **kwargs)
        return multiple_choice_output(self.classify(encoded), choices, encoded, labels)


class DebertaV2ForSequenceClassification(DebertaV2PooledClassifier):
    objective = Objective.SEQUENCE_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config, config.labels)

    def classification_loss(self, logits, labels):
        labels = labels.to(logits.device)
        if self.config.problem_type is not None:
            return self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        if self.config.labels == 1:
            return F.mse_loss(logits.flatten(), labels.flatten().to(logits.dtype))
        if labels.ndim > 1 and labels.shape[-1] != 1:
            return F.cross_entropy(logits, labels)
        # DeBERTa ignores negative class IDs in partially labelled batches.
        targets = labels.flatten()
        valid = targets >= 0
        return F.cross_entropy(logits[valid], targets[valid]) if valid.any() else logits.sum() * 0

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.deberta(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classify(encoded)
        if labels is not None and self.config.problem_type is None and self.config.labels == 1:
            logits = logits.flatten()
        return SequenceClassifierOutput(
            logits=logits, loss=None if labels is None else self.classification_loss(logits, labels),
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class DebertaV2ForTokenClassification(DebertaV2TaskModel):
    objective = Objective.TOKEN_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.deberta(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            logits=logits, loss=None if labels is None else aligned_cross_entropy(logits, labels),
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class DebertaV2ForQuestionAnswering(DebertaV2TaskModel):
    objective = Objective.QUESTION_ANSWERING

    def __init__(self, config):
        super().__init__(config)
        if config.labels != 2:
            raise ValueError("DeBERTa-v2 question answering requires two span scores per token")
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        encoded = self.deberta(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        start, end = self.qa_outputs(encoded.last_hidden_state).unbind(-1)
        return QuestionAnsweringModelOutput(
            loss=self.loss_function(start, end, start_positions, end_positions),
            start_logits=start.contiguous(), end_logits=end.contiguous(),
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )
