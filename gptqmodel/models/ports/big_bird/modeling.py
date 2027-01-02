# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import EAGER
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import Objective

from ..bert.checkpoint import checkpoint_key
from ..bert.modeling import BertForMaskedLM, BertForTokenClassification, BertModelBase
from ..bert_decoders.configuration import BigBirdConfig
from ..native.roberta.modeling_roberta import (
    RobertaClassificationHead,
    RobertaEmbeddings,
    RobertaLayer,
    RobertaModelBase,
    RobertaSelfAttn,
)
from ..runtime import (
    BaseModelOutputWithPooling,
    SequenceClassifierOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)


class BigBirdSelfAttn(RobertaSelfAttn):
    """Score one query block at a time using the evaluation-time sparse layout."""

    def __init__(self, config, index):
        super().__init__(config, layer_idx=index)
        if not config.use_bias:
            self.q.bias = self.k.bias = self.v.bias = None

    def forward(self, hidden_states, attention_mask=None, *, sparse=False, output_attentions=False, **kwargs):
        if not sparse:
            return super().forward(hidden_states, attention_mask, output_attentions=output_attentions, **kwargs)
        if self.training:
            raise ValueError("BigBird block-sparse inference requires eval mode")
        batch, length, width = hidden_states.shape
        block = self.config.block_size
        count = length // block
        heads = self.attn_heads

        def project(layer):
            return layer(hidden_states).unflatten(-1, (heads, self.head_dim)).transpose(1, 2)

        q, k, v = project(self.q), project(self.k), project(self.v)
        indices = torch.arange(length, device=q.device).reshape(count, block)
        weights = q.new_zeros(batch, heads, length, length) if output_attentions else None
        contexts = []
        for i in range(count):
            rows = slice(i * block, (i + 1) * block)
            endpoint = i in (0, count - 1)
            if endpoint:
                keys = indices.flatten()
            else:
                # The first and last blocks are global. In evaluation the
                # additional random slots all point to block zero, with repeats.
                local = indices[max(1, i - 1):min(count - 1, i + 2)]
                extra = indices[:1].expand(self.config.num_random_blocks, -1)
                keys = torch.cat((indices[:1], local, indices[-1:], extra)).flatten()
            scores = (q[:, :, rows] @ k.index_select(2, keys).transpose(-1, -2)) * self.scaling
            valid = attention_mask.index_select(1, keys)[:, None, None, :]
            if not endpoint and output_attentions:
                # Padded queries have no random slots. Interior sliding windows
                # also mask the query side. This affects attention diagnostics.
                query_valid = attention_mask[:, None, rows, None]
                visible = valid.expand(-1, -1, block, -1).clone()
                stop = (2 + len(local)) * block
                visible[..., stop:] &= query_valid
                if 1 < i < count - 2:
                    visible[..., block:stop - block] &= query_valid
                valid = visible
            probs = (scores + (~valid).to(scores.dtype) * -10000.0).softmax(-1)
            contexts.append(probs @ v.index_select(2, keys))
            if weights is not None:
                # In a dense diagnostic map repeated keys share a single slot.
                if endpoint or not self.config.num_random_blocks:
                    weights[:, :, rows, keys] = probs
                else:
                    weights[:, :, rows, keys[block:stop]] = probs[..., block:stop]
                    weights[:, :, rows, :block] = probs[..., -block:]
        result = torch.cat(contexts, dim=2).transpose(1, 2).reshape(batch, length, width)
        return result * attention_mask.unsqueeze(-1), weights


class BigBirdModel(RobertaModelBase):
    config_class = BigBirdConfig
    base_model_prefix = "bert"
    attn_features = EAGER
    _can_record_outputs = {"hidden_states": RobertaLayer, "attentions": BigBirdSelfAttn}

    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("BigBird encoder requires bidirectional attention")
        if config.attention_type not in ("original_full", "block_sparse"):
            raise ValueError("Unsupported BigBird attention type")
        if config.block_size <= 0 or config.num_random_blocks < 0:
            raise ValueError("Invalid BigBird block geometry")
        self.embeddings = RobertaEmbeddings(config)
        self.embeddings.position_embeddings.padding_idx = None
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList()
        for index in range(config.layers_hidden):
            layer = RobertaLayer(config, index)
            layer.attention.self = BigBirdSelfAttn(config, index)
            self.encoder.layer.append(layer)
        self.pooler = nn.Linear(config.hidden_size, config.hidden_size) if add_pooling_layer else None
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
                output_hidden_states=None, output_attentions=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("BigBird requires exactly one token or embedding input")
        config = self.config
        tokens = input_ids if input_ids is not None else inputs_embeds
        batch, length = tokens.shape[:2]
        if not batch or not length:
            raise ValueError("BigBird requires nonempty token rows")
        threshold = (5 + 2 * config.num_random_blocks) * config.block_size
        sparse = config.attention_type == "block_sparse" and length > threshold
        padding = -length % config.block_size if sparse else 0
        if attention_mask is None:
            attention_mask = torch.ones((batch, length), device=tokens.device, dtype=torch.bool)
        if padding:
            attention_mask = F.pad(attention_mask, (0, padding))
            if input_ids is not None:
                input_ids = F.pad(input_ids, (0, padding), value=config.pad_token_id)
            else:
                inputs_embeds = F.pad(inputs_embeds, (0, 0, 0, padding))
            if token_type_ids is not None:
                token_type_ids = F.pad(token_type_ids, (0, padding))
            if position_ids is not None:
                position_ids = F.pad(position_ids, (0, padding), value=config.pad_token_id)
        if position_ids is None:
            position_ids = self.embeddings.position_ids[:, :length + padding]
        if config.rescale_embeddings:
            if inputs_embeds is None:
                inputs_embeds = self.embeddings.token_embedding(input_ids)
            inputs_embeds = inputs_embeds * config.hidden_size ** 0.5
        hidden = self.embeddings(input_ids, token_type_ids, position_ids, inputs_embeds)
        mask = attention_mask.bool() if sparse else create_bidirectional_mask(config, hidden, attention_mask)
        for layer in self.encoder.layer:
            hidden = layer(hidden, attention_mask=mask, sparse=sparse, output_attentions=output_attentions)
        hidden = hidden[:, :length]
        pooled = self.pooler(hidden[:, 0]).tanh() if self.pooler is not None else None
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=pooled)


class BigBirdForMaskedLM(BertForMaskedLM):
    add_pooling_layer = True
    config_class = BigBirdConfig
    backbone_class = BigBirdModel
    attn_features = EAGER


class BigBirdForTokenClassification(BertForTokenClassification):
    add_pooling_layer = True
    config_class = BigBirdConfig
    backbone_class = BigBirdModel
    attn_features = EAGER


class BigBirdClassificationHead(RobertaClassificationHead):
    def __init__(self, config):
        super().__init__(config)
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, hidden):
        first = self.dropout(hidden[:, 0])
        return self.out_proj(self.dropout(self.activation(self.dense(first))))


class BigBirdForSequenceClassification(BertModelBase):
    config_class = BigBirdConfig
    backbone_class = BigBirdModel
    attn_features = EAGER
    objective = Objective.SEQUENCE_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config)
        self.classifier = BigBirdClassificationHead(config)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.bert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(encoded.last_hidden_state)
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )
