# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.core_model_loading import WeightRenaming
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils.generic import can_return_tuple

from ..configuration import ModelingConfig
from ..native.auto import NativePreTrainedModel


class XLMConfig(ModelingConfig):
    model_type = "xlm"
    attribute_map = {
        "hidden_size": "emb_dim",
        "num_hidden_layers": "n_layers",
        "num_attention_heads": "n_heads",
        "n_words": "vocab_size",
        "pad_index": "pad_token_id",
        "bos_index": "bos_token_id",
        "eos_index": "eos_token_id",
    }
    vocab_size: int = 30145
    emb_dim: int = 2048
    n_layers: int = 12
    n_heads: int = 16
    dropout: float = 0.1
    attention_dropout: float = 0.1
    gelu_activation: bool = True
    sinusoidal_embeddings: bool = False
    causal: bool = False
    asm: bool = False
    asm_cutoffs: list[int] | None = None
    asm_div_value: float = 4.0
    n_langs: int = 1
    use_lang_emb: bool = True
    max_position_embeddings: int = 512
    layer_norm_eps: float = 1e-12
    init_std: float = 0.02
    lang_id: int | None = 0
    mask_token_id: int = 0
    pad_token_id: int = 2
    bos_token_id: int = 0
    eos_token_id: int = 1
    tie_word_embeddings: bool = True


def release_names(config):
    """Map canonical runtime names to the released XLM checkpoint layout.

    The released model nests every block inside its own ``ModuleList``:
    ``transformer.attentions.{i}.q_lin``, ``transformer.ffns.{i}.lin1`` and
    ``transformer.layer_norm{1,2}.{i}``. The canonical runtime registers the
    attention container as ``self_attn`` and renames the leaves
    (``q``/``up``), so the released block and leaf spellings live here.
    """

    paths = {}
    for i in range(config.layers_hidden):
        for block, released_block, leaves in [
            ("self_attn", "attentions", (("q", "q_lin"), ("k", "k_lin"), ("v", "v_lin"), ("out", "out_lin"))),
            ("ffns", "ffns", (("up", "lin1"), ("down", "lin2"))),
            ("input_layernorm", "layer_norm1", (("", ""),)),
            ("post_attention_layernorm", "layer_norm2", (("", ""),)),
        ]:
            for leaf, released in leaves:
                for attr in ("weight", "bias"):
                    suffix = f"{leaf}.{attr}" if leaf else attr
                    released_suffix = f"{released}.{attr}" if released else attr
                    paths[f"transformer.layers.{i}.{block}.{suffix}"] = (
                        f"transformer.{released_block}.{i}.{released_suffix}"
                    )
    return paths


class _Attention(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.index = index
        self.heads = config.attention_heads
        self.width = config.emb_dim // self.heads
        self.q = nn.Linear(config.emb_dim, config.emb_dim)
        self.k = nn.Linear(config.emb_dim, config.emb_dim)
        self.v = nn.Linear(config.emb_dim, config.emb_dim)
        self.out = nn.Linear(config.emb_dim, config.emb_dim)
        self.dropout = nn.Dropout(config.attention_dropout)

    def forward(self, hidden, allowed, cache):
        shape = (*hidden.shape[:2], self.heads, self.width)
        q = self.q(hidden).reshape(shape).transpose(1, 2)
        k = self.k(hidden).reshape(shape).transpose(1, 2)
        v = self.v(hidden).reshape(shape).transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        scores = (q * self.width**-0.5) @ k.transpose(-1, -2)
        probs = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min).float().softmax(-1).to(q.dtype)
        return self.out((self.dropout(probs) @ v).transpose(1, 2).reshape_as(hidden)), probs


class _Layer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.self_attn = _Attention(config, index)
        self.input_layernorm = nn.LayerNorm(config.emb_dim, eps=config.layer_norm_eps)
        self.ffns = nn.Module()
        self.ffns.up = nn.Linear(config.emb_dim, 4 * config.emb_dim)
        self.ffns.down = nn.Linear(4 * config.emb_dim, config.emb_dim)
        self.post_attention_layernorm = nn.LayerNorm(config.emb_dim, eps=config.layer_norm_eps)
        self.activation = nn.GELU() if config.gelu_activation else nn.ReLU()
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states, *, allowed, valid, cache=None, output_attentions=False, **kwargs):
        delta, weights = self.self_attn(hidden_states, allowed, cache)
        hidden = self.input_layernorm(hidden_states + self.dropout(delta))
        ffn = self.ffns.down(self.activation(self.ffns.up(hidden)))
        hidden = self.post_attention_layernorm(hidden + self.dropout(ffn)) * valid
        return (hidden, weights) if output_attentions else hidden


class XLMWithLMHeadModel(NativePreTrainedModel, GenerationMixin):
    base_model_prefix = "transformer"
    config_class = XLMConfig
    _tied_weights_keys = {"pred_layer.proj.weight": "transformer.embeddings.weight"}

    def __init__(self, config):
        if not config.causal:
            raise ValueError("XLM decoder quantization requires causal=true")
        super().__init__(config)
        self.transformer = nn.Module()
        t = self.transformer
        t.embeddings = nn.Embedding(config.vocab, config.emb_dim, padding_idx=config.pad_token_id)
        t.position_embeddings = nn.Embedding(config.max_position_embeddings, config.emb_dim)
        self.has_lang_embeddings = config.use_lang_emb and config.n_langs > 1
        if self.has_lang_embeddings:
            t.lang_embeddings = nn.Embedding(config.n_langs, config.emb_dim)
        t.layer_norm_emb = nn.LayerNorm(config.emb_dim, eps=config.layer_norm_eps)
        t.layers = nn.ModuleList(_Layer(config, i) for i in range(config.layers_hidden))
        self.pred_layer = nn.Module()
        if config.asm:
            self.pred_layer.proj = nn.AdaptiveLogSoftmaxWithLoss(
                config.emb_dim, config.vocab, config.asm_cutoffs, div_value=config.asm_div_value, head_bias=True
            )
        else:
            self.pred_layer.proj = nn.Linear(config.emb_dim, config.vocab)
        self.dropout = nn.Dropout(config.dropout)
        self.post_init()
        if config.sinusoidal_embeddings:
            width = config.emb_dim
            angles = torch.outer(
                torch.arange(config.max_position_embeddings, device=self.device),
                10000.0 ** (-torch.arange(0, width, 2, device=self.device) / width),
            )
            weights = t.position_embeddings.weight
            with torch.no_grad():
                weights[:, 0::2].copy_(angles.sin())
                weights[:, 1::2].copy_(angles[:, : width // 2].cos())
            weights.requires_grad_(False)

    def get_input_embeddings(self):
        return self.transformer.embeddings

    def get_output_embeddings(self):
        return self.pred_layer.proj

    def save_pretrained(self, *args, save_original_format=False, **kwargs):
        return super().save_pretrained(*args, save_original_format=save_original_format, **kwargs)

    @staticmethod
    def _load_pretrained_model(model, state_dict, checkpoint_files, load_config, expected_keys=None):
        conversions = [
            WeightRenaming("^" + old.replace(".", r"\.") + "$", new)
            for new, old in release_names(model.config).items()
        ]
        return PreTrainedModel._load_pretrained_model(
            model,
            state_dict,
            checkpoint_files,
            replace(load_config, weight_mapping=[*conversions, *(load_config.weight_mapping or ())]),
            expected_keys,
        )

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        # XLM generation scores a new mask position with the configured language.
        ids = torch.nn.functional.pad(input_ids, (0, 1), value=self.config.mask_token_id)
        langs = torch.full_like(ids, self.config.lang_id) if self.config.lang_id is not None else None
        return {"input_ids": ids, "langs": langs, "use_cache": False}

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        langs=None,
        token_type_ids=None,
        position_ids=None,
        lengths=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=False,
        logits_to_keep=0,
        output_hidden_states=None,
        output_attentions=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        t = self.transformer
        words = t.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        b, s = words.shape[:2]
        if cache is None and use_cache:
            cache = DynamicCache(config=self.config)
        offset = cache.get_seq_length() if cache is not None else 0
        # XLM accepts the entire growing prefix with an externally managed cache.
        if offset and s > offset and (attention_mask is None or attention_mask.size(-1) == s):
            words = words[:, offset:]
            s = words.size(1)
            input_ids = None if input_ids is None else input_ids[:, offset:]
            langs = None if langs is None else langs[:, offset:]
            token_type_ids = None if token_type_ids is None else token_type_ids[:, offset:]
            position_ids = None if position_ids is None else position_ids[:, offset:]
            lengths = None if lengths is None else (lengths - offset).clamp_min(0)
        positions = torch.arange(s, device=words.device)[None] + offset
        hidden = words + t.position_embeddings(positions if position_ids is None else position_ids)
        if langs is not None and self.has_lang_embeddings:
            hidden = hidden + t.lang_embeddings(langs)
        if token_type_ids is not None:
            hidden = hidden + t.embeddings(token_type_ids)
        if attention_mask is None:
            if lengths is None:
                lengths = (
                    torch.full((b,), s, device=words.device)
                    if input_ids is None
                    else input_ids.ne(self.config.pad_token_id).sum(1)
                )
            valid = (positions - offset < lengths[:, None])[:, :, None]
        else:
            valid = attention_mask[:, -s:, None].bool()
        hidden = self.dropout(t.layer_norm_emb(hidden)) * valid
        allowed = torch.arange(s + offset, device=words.device)[None, None, None, :] <= positions[:, None, :, None]
        record_hidden = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        record_attention = self.config.output_attentions if output_attentions is None else output_attentions
        states, attentions = [], []
        for layer in t.layers:
            if record_hidden:
                states.append(hidden)
            hidden = layer(hidden, allowed=allowed, valid=valid, cache=cache, output_attentions=record_attention)
            if record_attention:
                hidden, weights = hidden
                attentions.append(weights)
        if record_hidden:
            states.append(hidden)
        select = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        selected = hidden[:, select]
        if self.config.asm:
            log_probs = self.pred_layer.proj.log_prob(selected.flatten(0, 1))
            logits = log_probs.unflatten(0, selected.shape[:2])
        else:
            logits = self.pred_layer.proj(selected)
        # XLM receives token-aligned targets, including mask positions.
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten()) if labels is not None else None
        return CausalLMOutputWithPast(
            logits=logits,
            loss=loss,
            cache=cache,
            hidden_states=tuple(states) if record_hidden else None,
            attentions=tuple(attentions) if record_attention else None,
        )
