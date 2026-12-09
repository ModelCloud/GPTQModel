# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone packed RWKV-4 using the same time-mix/channel-mix blocks as the integrated port."""

from types import SimpleNamespace

from torch import nn

from .llama import _positive_float, _positive_int, packed_group_size, packed_linear
from .recurrent import RecurrentDecoder
from .rwkv_blocks import RwkvBlock


class StandaloneRWKV(RecurrentDecoder):
    states_per_layer = 5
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

    def get_input_embeddings(self):
        return self.rwkv.embeddings

    def get_blocks(self):
        return self.rwkv.blocks

    def project_logits(self, hidden):
        return self.head(self.rwkv.ln_out(hidden))
