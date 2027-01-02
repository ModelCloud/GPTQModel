# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Long-document conditional generation with a sparse LED encoder."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE, FLASH, SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import (
    BartAttn,
    BartDecoder,
    BartDecoderLayer,
    BartVocabularyMixin,
    shift_tokens_right,
)
from ..runtime import (
    BaseModelOutput,
    GenerationMixin,
    OutputRecorder,
    Seq2SeqLMOutput,
    Seq2SeqModelOutput,
    Seq2SeqQuestionAnsweringModelOutput,
    can_return_tuple,
    capture_outputs,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..runtime.loss import ForQuestionAnsweringLoss, seq2seq_logits_and_loss
from ..speech_to_text.modeling import Speech2TextMLP
from .attention import LEDAttn, LEDAttnMask
from .checkpoint import normalize_checkpoint_state
from .configuration import LEDConfig, LEDStackConfig


@dataclass
class LEDEncoderOutput(BaseModelOutput):
    global_attentions: tuple[torch.Tensor, ...] | None = None


@dataclass
class LEDSeq2SeqModelOutput(Seq2SeqModelOutput):
    encoder_global_attentions: tuple[torch.Tensor, ...] | None = None


@dataclass
class LEDSeq2SeqLMOutput(Seq2SeqLMOutput):
    encoder_global_attentions: tuple[torch.Tensor, ...] | None = None


class LEDLayer(BartDecoderLayer):
    """Use BART's post-norm layer flow with LED's canonical MLP and attention."""

    def __init__(self, config, index):
        nn.Module.__init__(self)
        width = config.hidden_size
        if config.is_causal:
            self.self_attn = BartAttn(
                width, config.attn_heads, config.attention_dropout, is_decoder=True,
                is_causal=True, config=config, layer_idx=index,
            )
            self.cross_attn = BartAttn(
                width, config.attn_heads, config.attention_dropout, is_decoder=True,
                config=config, layer_idx=index,
            )
            self.cross_attn_layer_norm = nn.LayerNorm(width)
        else:
            self.self_attn = LEDAttn(config, config.attention_window[index])
        self.self_attn_layer_norm = nn.LayerNorm(width)
        self.final_layernorm = nn.LayerNorm(width)
        self.mlp = Speech2TextMLP(config)
        self.dropout = config.dropout

    def feed_forward(self, state):
        return self.residual(state, self.mlp(state), self.final_layernorm)

    def forward(self, hidden_states, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                cache=None, use_cache=None, **kwargs):
        if isinstance(self.self_attn, LEDAttn):
            delta, _, _ = self.self_attn(hidden_states, attention_mask, **kwargs)
            output = self.feed_forward(self.residual(hidden_states, delta, self.self_attn_layer_norm))
            if output.dtype == torch.float16 and not torch.isfinite(output).all():
                limit = torch.finfo(output.dtype).max - 1000
                output = output.clamp(-limit, limit)
            return output
        return super().forward(
            hidden_states, attention_mask=attention_mask, encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask, cache=cache, use_cache=use_cache, **kwargs,
        )


class LEDStack(BartDecoder):
    config_class = LEDStackConfig
    attn_features = BartDecoder.attn_features - FLASH - {FEATURE.ATTN_FLEX}
    _can_record_outputs = {
        "hidden_states": LEDLayer,
        "attentions": OutputRecorder(BartAttn, index=1, layer_name="self_attn"),
        "cross_attentions": OutputRecorder(BartAttn, index=1, layer_name="cross_attn"),
    }

    def __init__(self, config):
        # Reuse BART's layer loop and cache without its two-position offset.
        TypedModelBase.__init__(self, config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_embedding_layernorm = nn.LayerNorm(config.hidden_size)
        self.layers = nn.ModuleList(LEDLayer(config, index) for index in range(config.layers_hidden))
        self.gradient_checkpointing = False
        self.layerdrop = config.layerdrop
        self.dropout = config.dropout
        self.post_init()

    def input_states(self, input_ids, inputs_embeds, seen=0):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one LED token or embedding input")
        tokens = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if not tokens.shape[0] or not tokens.shape[1] or seen + tokens.shape[1] > self.position_embedding.num_embeddings:
            raise ValueError("LED requires a nonempty batch and sequence within its position table")
        positions = torch.arange(seen, seen + tokens.shape[1], device=tokens.device)
        state = self.token_embedding_layernorm(tokens + self.position_embedding(positions).to(tokens))
        return F.dropout(state, self.dropout, self.training)


class LEDEncoder(LEDStack):
    encoder_inputs = EncoderInputTraits("input_ids", ("attention_mask", "global_attention_mask", "inputs_embeds"))

    _can_record_outputs = {
        "hidden_states": LEDLayer,
        "attentions": OutputRecorder(LEDAttn, index=1),
        "global_attentions": OutputRecorder(LEDAttn, index=2),
    }

    @merge_with_config_defaults
    def forward(self, input_ids=None, attention_mask=None, global_attention_mask=None, inputs_embeds=None,
                output_attentions=None, **kwargs):
        state = self.input_states(input_ids, inputs_embeds)
        shape = state.shape[:2]
        keep = torch.ones(shape, dtype=torch.bool, device=state.device)
        if attention_mask is not None:
            if attention_mask.shape != shape:
                raise ValueError("LED attention_mask must match the source token rows")
            keep = attention_mask.to(device=state.device, dtype=torch.bool)
        global_keep = torch.zeros_like(keep)
        if global_attention_mask is not None:
            if global_attention_mask.shape != shape:
                raise ValueError("LED global_attention_mask must match the source token rows")
            global_keep = global_attention_mask.to(device=state.device, dtype=torch.bool) & keep
        mask = LEDAttnMask.build(keep, global_keep, max(self.config.attention_window))
        return self.run_layers(
            state, mask, output_attentions=output_attentions,
            output_global_attentions=output_attentions and bool(mask.positions.numel()), **kwargs,
        )

    @capture_outputs
    def run_layers(self, state, mask, *, output_attentions, **kwargs):
        for layer in self.active_layers():
            state = layer(state, attention_mask=mask, output_attentions=output_attentions)
        return LEDEncoderOutput(last_hidden_state=state)


class LEDModelBase(TypedModelBase):
    config_class = LEDConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    attn_features = SDPA
    no_split_modules = ["LEDLayer"]

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, with_head=True)


class LEDModel(LEDModelBase):
    _tied_weights_keys = {
        "encoder.token_embedding.weight": "shared.weight",
        "decoder.token_embedding.weight": "shared.weight",
    }

    def __init__(self, config):
        super().__init__(config)
        self.shared = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.encoder = LEDEncoder(config.encoder)
        # Packed loading can select attention after the stack configs were created.
        config.decoder.resolved_attn = config.resolved_attn
        self.decoder = LEDStack(config.decoder)
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, with_head=False)

    def get_input_embeddings(self):
        return self.shared

    def set_input_embeddings(self, embeddings):
        self.shared = self.encoder.token_embedding = self.decoder.token_embedding = embeddings

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, global_attention_mask=None, decoder_input_ids=None,
                decoder_attention_mask=None, encoder_outputs=None, cache=None, inputs_embeds=None,
                decoder_inputs_embeds=None, use_cache=None, **kwargs):
        if decoder_input_ids is None and decoder_inputs_embeds is None:
            if input_ids is None:
                raise ValueError("LED requires decoder tokens or embeddings when source token IDs are unavailable")
            decoder_input_ids = shift_tokens_right(input_ids, self.config.pad_token_id, self.config.decoder_start_token_id)
        if encoder_outputs is None:
            encoder_outputs = self.encoder(
                input_ids, attention_mask=attention_mask, global_attention_mask=global_attention_mask,
                inputs_embeds=inputs_embeds, **kwargs,
            )
        elif isinstance(encoder_outputs, (tuple, list)):
            encoder_outputs = LEDEncoderOutput(*encoder_outputs)
        decoded = self.decoder(
            decoder_input_ids, attention_mask=decoder_attention_mask, encoder_hidden_states=encoder_outputs.last_hidden_state,
            encoder_attention_mask=attention_mask, cache=cache, inputs_embeds=decoder_inputs_embeds,
            use_cache=use_cache, **kwargs,
        )
        return LEDSeq2SeqModelOutput(
            last_hidden_state=decoded.last_hidden_state, cache=decoded.cache, decoder_hidden_states=decoded.hidden_states,
            decoder_attentions=decoded.attentions, cross_attentions=decoded.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state, encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions, encoder_global_attentions=encoder_outputs.get("global_attentions"),
        )


class LEDForConditionalGeneration(BartVocabularyMixin, LEDModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.shared.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = LEDModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.register_buffer("final_logits_bias", torch.zeros(1, config.vocab))
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if module is self:
            init.zeros_(self.final_logits_bias)

    def prepare_decoder_input_ids_from_labels(self, labels):
        return shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_ids=None, attention_mask=None, global_attention_mask=None, decoder_input_ids=None,
                decoder_attention_mask=None, encoder_outputs=None, cache=None, inputs_embeds=None,
                decoder_inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        if labels is not None:
            use_cache = False
            if decoder_input_ids is None and decoder_inputs_embeds is None:
                decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
        outputs = self.model(
            input_ids, attention_mask=attention_mask, global_attention_mask=global_attention_mask,
            decoder_input_ids=decoder_input_ids, decoder_attention_mask=decoder_attention_mask,
            encoder_outputs=encoder_outputs, cache=cache, inputs_embeds=inputs_embeds,
            decoder_inputs_embeds=decoder_inputs_embeds, use_cache=use_cache, **kwargs,
        )
        logits, loss = seq2seq_logits_and_loss(
            self.lm_head, outputs.last_hidden_state, labels, logits_to_keep, bias=self.final_logits_bias,
        )
        fields = {name: value for name, value in outputs.items() if name != "last_hidden_state"}
        return LEDSeq2SeqLMOutput(loss=loss, logits=logits, **fields)


@dataclass
class LEDQuestionAnsweringOutput(Seq2SeqQuestionAnsweringModelOutput):
    encoder_global_attentions: tuple[torch.Tensor, ...] | None = None


class LEDForQuestionAnswering(LEDModelBase):
    objective = Objective.QUESTION_ANSWERING
    def __init__(self, config):
        super().__init__(config)
        self.model = LEDModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.shared

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, global_attention_mask=None, start_positions=None, end_positions=None,
                inputs_embeds=None, decoder_inputs_embeds=None, use_cache=None, **kwargs):
        labeled = start_positions is not None and end_positions is not None
        outputs = self.model(
            input_ids, attention_mask=attention_mask, global_attention_mask=global_attention_mask,
            decoder_input_ids=decoder_input_ids, decoder_attention_mask=decoder_attention_mask,
            encoder_outputs=encoder_outputs, inputs_embeds=inputs_embeds, decoder_inputs_embeds=decoder_inputs_embeds,
            use_cache=False if labeled else use_cache, **kwargs,
        )
        start, end = self.qa_outputs(outputs.last_hidden_state).unbind(-1)
        fields = {name: value for name, value in outputs.items() if name != "last_hidden_state"}
        return LEDQuestionAnsweringOutput(
            loss=ForQuestionAnsweringLoss(start, end, start_positions, end_positions),
            start_logits=start.contiguous(), end_logits=end.contiguous(), **fields,
        )
