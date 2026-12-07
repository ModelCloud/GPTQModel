# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone packed RWKV-4 using the same time-mix/channel-mix blocks as the integrated port."""

from types import SimpleNamespace

from torch import nn

from .dispatch import ContinuousBatcher, ContinuousDispatch
from .llama import _positive_float, _positive_int, packed_group_size, packed_linear
from .outputs import DecoderOutput
from .rwkv_blocks import RwkvBlock


class _RecurrentCache:
    def __init__(self):
        self.layers = {}
        self.length = 0

    def get_seq_length(self, layer_idx=0):
        return self.length

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self.layers.get((layer_idx, state_idx))

    def update_recurrent_state(self, value, layer_idx, state_idx=0):
        self.layers[layer_idx, state_idx] = value


class StandaloneRWKV(nn.Module):
    family = "rwkv"
    tied_embedding_key = "rwkv.embeddings.weight"
    tied_head_key = "head.weight"

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            ["RwkvForCausalLM"],
        ):
            raise ValueError("Expected a RwkvForCausalLM checkpoint")
        self.config = config.copy()
        width = _positive_int(config.get("hidden_size", 4096), "hidden_size")
        vocab = _positive_int(config.get("vocab_size", 50277), "vocab_size")
        count = _positive_int(config.get("num_hidden_layers", 32), "num_hidden_layers")
        attention = config.get("attention_hidden_size")
        intermediate = config.get("intermediate_size")
        eps = _positive_float(config.get("layer_norm_epsilon", 1e-5), "layer_norm_epsilon")
        rescale = config.get("rescale_every", 6)
        tied = config.get("tie_word_embeddings", False)
        if type(rescale) is not int or type(tied) is not bool:
            raise ValueError("Expected integer rescale_every and boolean tie_word_embeddings")
        sizes = SimpleNamespace(
            hidden_size=width,
            attention_hidden_size=_positive_int(width if attention is None else attention, "attention_hidden_size"),
            intermediate_size=_positive_int(4 * width if intermediate is None else intermediate, "intermediate_size"),
            layer_norm_epsilon=eps,
            rescale_every=rescale,
        )
        group = packed_group_size(config)

        def linear(in_features, out_features, bias=False):
            return packed_linear(config, in_features, out_features, group, bias)

        self.rwkv = nn.Module()
        self.rwkv.embeddings = nn.Embedding(vocab, width)
        self.rwkv.blocks = nn.ModuleList(RwkvBlock(sizes, i, linear=linear) for i in range(count))
        self.rwkv.ln_out = nn.LayerNorm(width, eps=eps)
        self.head = nn.Linear(width, vocab, bias=False)
        if tied:
            self.head.weight = self.rwkv.embeddings.weight
        self.eval()

    @property
    def device(self):
        return self.rwkv.embeddings.weight.device

    @property
    def dtype(self):
        return self.rwkv.embeddings.weight.dtype

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
    ):
        # RWKV's recurrence advances once per supplied token, including padding, matching the published decoder.
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        hidden = self.rwkv.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden.ndim != 3 or not hidden.size(1) or hidden.size(2) != self.rwkv.embeddings.embedding_dim:
            raise ValueError("Expected nonempty [batch, sequence, hidden] embeddings")
        if use_cache and cache is None:
            cache = _RecurrentCache()
        for i, block in enumerate(self.rwkv.blocks):
            state = None
            if cache is not None and cache.get_seq_length():
                state = tuple(cache.get_recurrent_state(i, j) for j in range(5))
            hidden, next_state, _ = block(hidden, state=state)
            if cache is not None:
                for j, value in enumerate(next_state):
                    cache.update_recurrent_state(value, i, j)
        if isinstance(cache, _RecurrentCache):
            cache.length += hidden.size(1)
        return DecoderOutput(self.head(self.rwkv.ln_out(hidden)), cache)

    def continuous_dispatch(self, *, page_size=16, max_batch_size=8, max_prefix_pages=256):
        if self.training or self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Continuous dispatch requires an evaluation-mode CPU or CUDA model")
        return ContinuousDispatch(
            self,
            device=self.device,
            dtype=self.dtype,
            vocab_size=self.head.out_features,
            layer_count=len(self.rwkv.blocks),
            model_masks=True,
            page_size=page_size,
            max_batch_size=max_batch_size,
            max_prefix_pages=max_prefix_pages,
        )

    def continuous_batcher(self, **kwargs):
        return ContinuousBatcher(self.continuous_dispatch(**kwargs))
