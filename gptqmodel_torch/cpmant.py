# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed CPM-Ant decoding with learned prefix tokens and segment-relative bias."""

from functools import partial
from types import SimpleNamespace

from torch import nn
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_keys, rename_checkpoint_prefixes
from .cpmant_layers import CpmAntLayer, build_backbone, decode
from .llama import _positive_float, _positive_int, _StandaloneDecoder, packed_group_size, packed_linear
from .outputs import DecoderOutput


class StandaloneCpmAnt(_StandaloneDecoder):
    family = "cpmant"
    token_embedding_name = "input_embedding"
    tied_embedding_key = "cpmant.input_embedding.weight"
    # A shared head uses a slice of the embedding, not an equal-shaped tensor alias.
    tied_weights = False
    dispatch_model_masks = True
    dispatch_full_prefill = True
    mixed_windows = False
    window = None

    def __init__(self, config, *, sliced_head=False):
        nn.Module.__init__(self)
        if config.get("architectures", ["CpmAntForCausalLM"]) not in (
            ["CpmAntForCausalLM"], ["CPMAntForCausalLM"],
        ):
            raise ValueError("Expected CpmAntForCausalLM or CPMAntForCausalLM")
        if config.get("mask_modules"):
            raise ValueError("Standalone CPM-Ant requires complete attention and feed-forward layers")
        self.config = {
            "hidden_size": 4096,
            "dim_ff": 10240,
            "dim_head": 128,
            "attention_heads": 32,
            "layers_hidden": 48,
            "vocab": 30720,
            "prompt_length": 32,
            "prompt_types": 32,
            "segment_types": 32,
            "position_bias_num_buckets": 512,
            "position_bias_max_distance": 2048,
            "dropout_p": 0.0,
            "eps": 1e-6,
            "init_std": 1.0,
            **config,
        }
        cfg = self.settings = SimpleNamespace(**self.config)
        for key in (
            "hidden_size", "dim_ff", "dim_head", "attention_heads", "layers_hidden",
            "vocab", "prompt_types", "segment_types", "position_bias_num_buckets", "position_bias_max_distance",
        ):
            _positive_int(self.config[key], key)
        _positive_float(cfg.eps, "eps")
        if (
            type(cfg.prompt_length) is not int or cfg.prompt_length < 0
            or (cfg.prompt_length and cfg.prompt_types < 3)
            or cfg.segment_types < 3
            or cfg.position_bias_num_buckets < 4
            or cfg.position_bias_num_buckets % 2
            or cfg.position_bias_max_distance <= cfg.position_bias_num_buckets // 4
        ):
            raise ValueError("Invalid CPM-Ant prompt, segment or position-bias dimensions")
        self.layer_windows = (None,) * cfg.layers_hidden
        self.cpmant = nn.Module()
        linear = partial(packed_linear, self.config, group_size=packed_group_size(self.config))
        build_backbone(self.cpmant, cfg, partial(CpmAntLayer, linear=linear))
        self.lm_head = None if sliced_head else nn.Linear(cfg.hidden_size, cfg.vocab, bias=False)
        self.packed_config = {**self.config, "tie_word_embeddings": sliced_head}
        self.eval()

    @classmethod
    def from_dense_index(cls, config, index):
        sliced_head = "lm_head.weight" not in index.refs
        if sliced_head and config.get("tie_word_embeddings") is not True:
            raise ValueError("Missing CPM-Ant lm_head.weight. Supply its physical tensor or explicitly declare tied embeddings")
        return cls(config, sliced_head=sliced_head)

    from_packed_index = from_dense_index

    @property
    def text_backbone(self):
        return self.cpmant

    def normalize_checkpoint_index(self, index):
        aliases = tuple((prefix, "cpmant." + prefix) for prefix in (
            "encoder.", "segment_embedding.", "input_embedding.", "position_bias.",
        ))
        index = rename_checkpoint_prefixes(index, aliases, "CPM-Ant")
        return rename_checkpoint_keys(
            index,
            lambda name: name.replace(".position_bias.relative_attention_bias", ".position_bias.relative_attn_bias")
            .replace(".self_att.self_attention.", ".self_attn.attn.")
            .replace(".self_att.", ".self_attn.")
            .replace(".layernorm_before_attention.", ".layernorm_before_attn.")
            .replace(".self_attn.attn.project_q.", ".self_attn.attn.q.")
            .replace(".self_attn.attn.project_k.", ".self_attn.attn.k.")
            .replace(".self_attn.attn.project_v.", ".self_attn.attn.v.")
            .replace(".self_attn.attn.attention_out.", ".self_attn.attn.out.")
            .replace(".ffn.layernorm_before_ffn.", ".mlp.layernorm_before_ffn.")
            .replace(".ffn.ffn.", ".mlp.ffn."),
            "CPM-Ant attention container",
        )

    @staticmethod
    def checkpoint_export_key(name):
        """Emit the released ``self_att``/``ffn`` containers."""
        return (
            name.replace(".position_bias.relative_attn_bias", ".position_bias.relative_attention_bias")
            .replace(".layernorm_before_attn.", ".layernorm_before_attention.")
            .replace(".self_attn.attn.q.", ".self_att.self_attention.project_q.")
            .replace(".self_attn.attn.k.", ".self_att.self_attention.project_k.")
            .replace(".self_attn.attn.v.", ".self_att.self_attention.project_v.")
            .replace(".self_attn.attn.out.", ".self_att.self_attention.attention_out.")
            .replace(".self_attn.attn.", ".self_att.self_attention.")
            .replace(".self_attn.", ".self_att.")
            .replace(".mlp.layernorm_before_ffn.", ".ffn.layernorm_before_ffn.")
            .replace(".mlp.ffn.", ".ffn.ffn.")
        )

    def project_logits(self, hidden):
        if self.lm_head is None:
            return F.linear(hidden, self.token_embedding.weight[:self.settings.vocab])
        return self.lm_head(hidden)

    def forward(self, input_ids, attention_mask=None, cache=None, use_cache=False, *, logits_to_keep=0):
        if input_ids.ndim != 2 or not input_ids.size(1):
            raise ValueError("CPM-Ant requires a nonempty matrix of token IDs")
        if self.training:
            raise ValueError("Standalone CPM-Ant supports inference only")
        if getattr(cache, "is_paged_dispatch_cache", False):
            past, query_length = cache.get_seq_length(), input_ids.size(1)
            prompt_length = self.settings.prompt_length
            if past:
                input_ids = input_ids.new_tensor([req.tokens[:past + query_length] for req in cache.requests])
            cache = cache.for_expanded_prompt(prompt_length, query_length if past else prompt_length + query_length)
            logits_to_keep = 1
        elif use_cache and cache is None:
            cache = self.cache_class(self.layer_windows)
        if cache is not None and cache.get_seq_length() >= input_ids.size(1) + self.settings.prompt_length:
            raise ValueError("Supply the complete CPM-Ant token prefix, including new tokens")
        hidden = decode(self.cpmant, input_ids, self.settings, cache)
        return DecoderOutput(self.project_logits(hidden[:, -logits_to_keep:]), cache)
