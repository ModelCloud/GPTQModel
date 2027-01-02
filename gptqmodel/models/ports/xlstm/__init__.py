# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""xLSTM Large from the stabilized matrix-memory recurrence."""

from torch import nn

from gptqmodel_torch.cache_traits import MODEL_CACHE
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import StateLayout, TextTraits
from gptqmodel_torch.xlstm_blocks import FeedForward as FeedForward
from gptqmodel_torch.xlstm_blocks import MatrixMemory as MatrixMemory
from gptqmodel_torch.xlstm_blocks import Norm, soft_cap, xLSTMBlock

from ..configuration import ModelingConfig
from ..native.auto import NativeModelBase
from ..runtime import BaseModelOutputWithPast, CausalLMOutputWithPast, GenerationMixin


class xLSTMConfig(ModelingConfig):
    model_type = "xlstm"
    vocab_size: int = 50304
    hidden_size: int = 4096
    num_hidden_layers: int = 32
    embedding_dim: int | None = None
    num_blocks: int | None = None
    num_heads: int = 8
    use_bias: bool = False
    norm_reduction_force_float32: bool = True
    tie_word_embeddings: bool = False
    add_out_norm: bool = True
    norm_eps: float = 1e-6
    qk_dim_factor: float = 0.5
    v_dim_factor: float = 1.0
    eps: float = 1e-6
    inference_state_dtype: str = "float32"
    ffn_proj_factor: float = 2.667
    ffn_round_up_to_multiple_of: int = 64
    gate_soft_cap: float = 15.0
    output_logit_soft_cap: float = 30.0
    weight_mode: str = "single"
    return_last_states: bool = True
    use_cache: bool = True
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int = 2

    def __post_init__(self, **kwargs):
        self.embedding_dim = self.hidden_size if self.embedding_dim is None else self.embedding_dim
        self.num_blocks = self.layers_hidden if self.num_blocks is None else self.num_blocks
        self.layers_hidden = self.num_blocks
        super().__post_init__(**kwargs)


class xLSTMCache:
    supports_beam_reorder = True

    def __init__(self):
        self.rnn_state = {}
        self.seqlen_offset = 0

    def get_seq_length(self, layer_idx=0):
        return self.seqlen_offset

    def reorder_cache(self, beam_idx):
        for idx, state in self.rnn_state.items():
            self.rnn_state[idx] = tuple(x.index_select(0, beam_idx.to(x.device)) for x in state)


class xLSTMModel(NativeModelBase):
    config_class = xLSTMConfig
    base_model_prefix = "backbone"
    no_split_modules = ["xLSTMBlock"]

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab, config.embedding_dim)
        self.blocks = nn.ModuleList(xLSTMBlock(config) for _ in range(config.layers_hidden))
        self.out_norm = Norm(config.embedding_dim, config) if config.add_out_norm else nn.Identity()
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings

    def forward(self, input_ids=None, inputs_embeds=None, cache=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
        x = self.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        if cache is None and (self.config.use_cache if use_cache is None else use_cache):
            cache = xLSTMCache()
        for index, block in enumerate(self.blocks):
            x, state = block(x, state=cache.rnn_state.get(index) if cache is not None else None)
            if cache is not None:
                cache.rnn_state[index] = state
        if cache is not None:
            cache.seqlen_offset += x.shape[1]
        return BaseModelOutputWithPast(last_hidden_state=self.out_norm(x), cache=cache)


class xLSTMForCausalLM(NativeModelBase, GenerationMixin):
    forward_traits = ForwardTraits(logits_to_keep=True, inputs_embeds=True)
    cache_traits = MODEL_CACHE
    text_traits = TextTraits(state=StateLayout.LAYER_TUPLES, state_slots=3)
    config_class = xLSTMConfig
    base_model_prefix = "backbone"
    no_split_modules = ["xLSTMBlock"]
    _tied_weights_keys = {"lm_head.weight": "backbone.embeddings.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.backbone = xLSTMModel(config)
        self.lm_head = nn.Linear(config.embedding_dim, config.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.backbone.embeddings

    def forward(self, input_ids=None, inputs_embeds=None, cache=None, use_cache=None, labels=None, logits_to_keep=0, **kwargs):
        out = self.backbone(input_ids, inputs_embeds=inputs_embeds, cache=cache, use_cache=use_cache, **kwargs)
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = soft_cap(self.lm_head(out.last_hidden_state[:, indices]).float(), self.config.output_logit_soft_cap)
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab, **kwargs) if labels is not None else None
        return CausalLMOutputWithPast(logits=logits, loss=loss, cache=out.cache)
