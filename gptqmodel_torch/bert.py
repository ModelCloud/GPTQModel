# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BERT-family causal decoders with absolute or rotary positions."""

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .bart import _SelfCache, _SourceAdapter
from .bert_layers import BertPredictionTransform, CharacterEmbeddings, RemBertPredictionHead
from .checkpoint import CheckpointIndexView
from .dispatch import ContinuousDispatch
from .encoder_decoder import _CrossAttnCache, _EncoderDecoderCache
from .llama import _positive_float, _positive_int, _StandaloneDecoder, packed_group_size, packed_linear
from .nn import positions_from_nonpadding_ids, rotate_pairs
from .outputs import DecoderOutput
from .roc_bert import CharacterAdapter
from .xmod import LanguageAdapter, LanguageBank, XmodCache, language_rows, validate_xmod_config


_ROBERTA_HEADS = {
    "roberta": "RobertaForCausalLM",
    "roberta-prelayernorm": "RobertaPreLayerNormForCausalLM",
    "camembert": "CamembertForCausalLM",
    "xlm-roberta": "XLMRobertaForCausalLM",
    "xlm-roberta-xl": "XLMRobertaXLForCausalLM",
    "data2vec-text": "Data2VecTextForCausalLM",
    "xmod": "XmodForCausalLM",
}
_HEADS = {
    "bert": "BertLMHeadModel",
    "big_bird": "BigBirdForCausalLM",
    "bert-generation": "BertGenerationDecoder",
    "ernie": "ErnieForCausalLM",
    "electra": "ElectraForCausalLM",
    "megatron-bert": "MegatronBertForCausalLM",
    "rembert": "RemBertForCausalLM",
    "roformer": "RoFormerForCausalLM",
    "roc_bert": "RoCBertForCausalLM",
    **_ROBERTA_HEADS,
}


class _Attn(nn.Module):
    def __init__(self, config, group, index, cross):
        super().__init__()
        width = config["hidden_size"]
        self.attn_heads = config["attn_heads"]
        self.index = index
        self.cross = cross
        self.rotary_value = config.get("rotary_value", False)
        self.xmod_pre_norm = config["model_type"] == "xmod" and config["pre_norm"]

        def projection(bias=True):
            return nn.Linear(width, width, bias=bias) if cross else packed_linear(config, width, width, group, bias)

        self.self = nn.Module()
        qkv_bias = config["model_type"] != "big_bird" or config.get("use_bias", True)
        for name in ("q", "k", "v"):
            setattr(self.self, name, projection(qkv_bias))
        self.output = nn.Module()
        self.output.out = projection()
        norm = nn.LayerNorm(width, eps=config["layer_norm_eps"])
        self.input_norm = {
            "roberta-prelayernorm": "LayerNorm", "megatron-bert": "ln", "xlm-roberta-xl": "self_attn_layer_norm",
        }.get(config["model_type"])
        if self.input_norm:
            setattr(self, self.input_norm, norm)
            self.output.LayerNorm = nn.Identity()
        else:
            self.output.LayerNorm = norm

    def split(self, tensor):
        return tensor.unflatten(-1, (self.attn_heads, -1)).transpose(1, 2)

    def forward(self, hidden, source, mask, cache, rotations=None):
        if self.xmod_pre_norm:
            query_input = self.output.LayerNorm(hidden)
        else:
            query_input = getattr(self, self.input_norm)(hidden) if self.input_norm else hidden
        if not self.cross:
            source = query_input
        q = self.split(self.self.q(query_input))
        if self.cross and cache is not None and cache.is_updated.get(self.index):
            k, v = cache.layers[self.index]
        else:
            k, v = self.split(self.self.k(source)), self.split(self.self.v(source))
            if rotations is not None:
                q, k = rotate_pairs(q, *rotations), rotate_pairs(k, *rotations)
                if self.rotary_value:
                    v = rotate_pairs(v, *rotations)
            if cache is not None:
                k, v = cache.update(k, v, self.index)
                if self.cross:
                    cache.is_updated[self.index] = True
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        residual = hidden + self.output.out(mixed.transpose(1, 2).reshape_as(hidden))
        return residual if self.xmod_pre_norm else self.output.LayerNorm(residual)


class _Layer(nn.Module):
    def __init__(self, config, index, group, activation):
        super().__init__()
        width, inner = config["hidden_size"], config["intermediate_size"]
        self.attention = _Attn(config, group, index, False)
        if config.get("add_cross_attention"):
            self.cross_attn = _Attn(config, group, index, True)
        self.intermediate = nn.Module()
        self.intermediate.up = packed_linear(config, width, inner, group, True)
        self.output = nn.Module()
        self.output.down = packed_linear(config, inner, width, group, True)
        norm = nn.LayerNorm(width, eps=config["layer_norm_eps"])
        self.input_norm = {
            "roberta-prelayernorm": "intermediate.LayerNorm",
            "xlm-roberta-xl": "LayerNorm",
            "megatron-bert": "ln",
        }.get(config["model_type"])
        if self.input_norm:
            self.set_submodule(self.input_norm, norm)
            self.output.LayerNorm = nn.Identity()
        else:
            self.output.LayerNorm = norm
        self.activate = activation

    def forward(self, x, mask, source, source_mask, cache, rotations, rows=None):
        x = self.attention(x, x, mask, getattr(cache, "self_attention_cache", cache), rotations)
        if source is not None:
            x = self.cross_attn(x, source, source_mask, getattr(cache, "cross_attention_cache", None))
        return self.feed_forward(x, rows)

    def mlp_update(self, x):
        return self.output.down(self.activate(self.intermediate.up(x)))

    def feed_forward(self, x, rows):
        mlp_input = self.get_submodule(self.input_norm)(x) if self.input_norm else x
        return self.output.LayerNorm(x + self.mlp_update(mlp_input))


class _XmodLayer(_Layer):
    def __init__(self, config, index, group, activation):
        super().__init__(config, index, group, activation)
        width = config["hidden_size"]
        narrow = width // config["adapter_reduction_factor"]
        self.pre_norm = config["pre_norm"]
        self.reuse_norm = config["adapter_reuse_layer_norm"]
        self.normalized_residual = config["ln_before_adapter"]
        self.output.adapter_modules = LanguageBank(config["languages"], width, narrow, activation)
        if config["adapter_layer_norm"]:
            self.output.adapter_layer_norm = nn.LayerNorm(width, eps=config["layer_norm_eps"])

    def feed_forward(self, x, rows):
        out = self.output
        residual = x + self.mlp_update(out.LayerNorm(x) if self.pre_norm else x)
        adapter_norm = getattr(out, "adapter_layer_norm", out.LayerNorm if self.reuse_norm else None)
        adapter_input = residual if adapter_norm is None else adapter_norm(residual)
        update = out.adapter_modules(adapter_input, rows)
        hidden = (adapter_input if self.normalized_residual else residual) + update
        return hidden if self.pre_norm else out.LayerNorm(hidden)


class _LMHead(nn.Module):
    def __init__(self, config, transform, activation, embedding_width, *, separate_bias):
        super().__init__()
        width, vocab = config["hidden_size"], config["vocab"]
        self.has_dense = config["model_type"] in _ROBERTA_HEADS
        self.has_transform = not self.has_dense and transform
        if self.has_dense:
            self.dense = nn.Linear(width, width)
            self.layer_norm = nn.LayerNorm(width, eps=config["layer_norm_eps"])
        elif self.has_transform:
            self.transform = BertPredictionTransform(width, embedding_width, config["layer_norm_eps"], activation)
        self.decoder = nn.Linear(embedding_width, vocab, bias=separate_bias)
        self.bias = nn.Parameter(torch.zeros(vocab))

    def forward(self, x):
        if self.has_dense:
            x = self.layer_norm(F.gelu(self.dense(x)))
        elif self.has_transform:
            x = self.transform(x)
        bias = self.decoder.bias if self.decoder.bias is not None else self.bias
        return F.linear(x, self.decoder.weight, bias)


class StandaloneBert(_StandaloneDecoder):
    """BERT-family decoder with checkpoint-specific heads and norm placement."""

    @classmethod
    def from_packed_index(cls, config, index):
        has_both_biases = "lm_head.bias" in index.refs and "lm_head.decoder.bias" in index.refs
        return cls(config, has_both_biases=has_both_biases)

    from_dense_index = from_packed_index

    def __init__(self, config, *, has_both_biases=False):
        nn.Module.__init__(self)
        family = config.get("model_type")
        architectures = config.get("architectures")
        if (
            family not in _HEADS
            or config.get("is_decoder") is not True
            or (architectures and _HEADS[family] not in architectures)
        ):
            raise ValueError("Expected a registered BERT-family causal LM with is_decoder=true")
        if family == "big_bird" and config.get("attention_type", "block_sparse") != "original_full":
            raise ValueError("BigBird causal inference requires original_full attention")
        if config.get("position_embedding_type", "absolute") != "absolute":
            raise ValueError("BERT-family decoder requires absolute position embeddings")
        config = config.copy()
        self.family = family
        for name in (
            "vocab",
            "hidden_size",
            "intermediate_size",
            "layers_hidden",
            "attn_heads",
            "max_position_embeddings",
        ):
            _positive_int(config.get(name), name)
        width = config["hidden_size"]
        if family == "xmod":
            validate_xmod_config(config, width)
        if width % config["attn_heads"]:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        eps = _positive_float(config.setdefault("layer_norm_eps", 1e-5 if family == "xlm-roberta-xl" else 1e-12), "layer_norm_eps")
        act = config.get("hidden_act", "gelu_new" if family == "big_bird" else "gelu")
        if act not in ("gelu", "gelu_new", "relu", "silu", "gelu_pytorch_tanh"):
            raise ValueError(f"Unsupported BERT activation {act!r}")
        activation = ACT2FN[act]
        self.config = config
        group = packed_group_size(config)
        roformer = family == "roformer"
        embedding_width = (config.get("embedding_size") or width) if roformer else width
        if family == "electra":
            embedding_width = _positive_int(config.get("embedding_size", 128), "embedding_size")
        elif family == "rembert":
            embedding_width = _positive_int(config.get("input_embedding_size", 256), "input_embedding_size")
        self.relative_to_pad = family in _ROBERTA_HEADS
        if self.relative_to_pad:
            self.prefix = {
                "data2vec-text": "data2vec_text", "roberta-prelayernorm": "roberta_prelayernorm",
            }.get(family, "roberta")
        else:
            self.prefix = family if family in {"ernie", "roformer", "electra", "rembert", "roc_bert"} else "bert"
        backbone = nn.Module()
        setattr(self, self.prefix, backbone)
        self.embedding_scale = 1.0
        if family == "big_bird":
            backbone.pooler = nn.Linear(width, width)
            if config.get("rescale_embeddings", False):
                self.embedding_scale = width**0.5
        self.pad_id = config.get("pad_token_id", 1 if self.relative_to_pad else 0)
        emb = backbone.embeddings = CharacterEmbeddings() if family == "roc_bert" else nn.Module()
        if family == "roc_bert":
            emb.configure_character_features(config)
        emb.token_embedding = nn.Embedding(config["vocab"], embedding_width, padding_idx=self.pad_id)
        if not roformer:
            emb.position_embeddings = nn.Embedding(
                config["max_position_embeddings"], embedding_width, padding_idx=self.pad_id if self.relative_to_pad else None
            )
        if family != "bert-generation":
            emb.token_type_embeddings = nn.Embedding(config.get("type_vocab_size", 1 if family == "xlm-roberta-xl" else 2), embedding_width)
        if family == "ernie" and config.get("use_task_id"):
            emb.task_type_embeddings = nn.Embedding(config.get("task_type_vocab_size", 3), width)
        emb.LayerNorm = nn.Identity() if family in {"megatron-bert", "xlm-roberta-xl"} else nn.LayerNorm(embedding_width, eps=eps)
        backbone.encoder = nn.Module()
        backbone.has_embedding_hidden_mapping = family == "rembert"
        backbone.has_embeddings_project = not backbone.has_embedding_hidden_mapping and embedding_width != width
        if backbone.has_embedding_hidden_mapping:
            backbone.encoder.embedding_hidden_mapping_in = nn.Linear(embedding_width, width)
        elif backbone.has_embeddings_project:
            backbone.embeddings_project = nn.Linear(embedding_width, width)
        if roformer:
            head_dim = width // config["attn_heads"]
            if head_dim % 2:
                raise ValueError("RoFormer requires even attention head dimensions")
            backbone.encoder.embed_positions = nn.Embedding(config["max_position_embeddings"], head_dim, _freeze=True)
        backbone.encoder.layer = nn.ModuleList(
            (_XmodLayer if family == "xmod" else _Layer)(config, i, group, activation)
            for i in range(config["layers_hidden"])
        )
        self.final_norm = {
            "roberta-prelayernorm": "LayerNorm", "megatron-bert": "encoder.ln", "xlm-roberta-xl": "encoder.LayerNorm",
        }.get(family)
        if family == "xmod" and config["pre_norm"]:
            self.final_norm = "encoder.LayerNorm"
        if self.final_norm:
            backbone.set_submodule(self.final_norm, nn.LayerNorm(width, eps=eps))
        self.layer_windows = (None,) * len(backbone.encoder.layer)
        self.window, self.mixed_windows = None, False
        self.tied_weights = family != "rembert" and config.get("tie_word_embeddings", True)
        generation = family == "bert-generation"
        if family == "electra":
            self.head_path = "generator_lm_head"
            self.generator_predictions = BertPredictionTransform(width, embedding_width, eps, ACT2FN["gelu"])
            self.generator_lm_head = nn.Linear(embedding_width, config["vocab"])
            self.tied_head_key = "generator_lm_head.weight"
        else:
            self.head_path = "lm_head" if generation or self.relative_to_pad else "cls.predictions"
            if family == "rembert":
                output_width = _positive_int(config.get("output_embedding_size", 1664), "output_embedding_size")
                head = RemBertPredictionHead(width, output_width, eps, activation, config["vocab"])
            else:
                separate_bias = self.relative_to_pad and (has_both_biases or not self.tied_weights)
                head = _LMHead(config, not generation, activation, embedding_width, separate_bias=separate_bias)
            if self.head_path == "lm_head":
                self.lm_head = head
            else:
                self.cls = nn.Module()
                self.cls.predictions = head
            self.tied_head_key = self.head_path + ".decoder.weight"
        self.tied_embedding_key = self.prefix + ".embeddings.token_embedding.weight"
        self.tie_weights()
        self.eval()

    def normalize_checkpoint_index(self, index):
        if self.family in {"electra", "rembert"}:
            return index
        canonical = self.head_path + ".bias"
        alias = self.head_path + ".decoder.bias"
        refs = dict(index.refs)
        if self.relative_to_pad and self.lm_head.decoder.bias is not None:
            # Keep independent checkpoint values and restore either missing bias alias.
            if canonical in refs:
                refs.setdefault(alias, refs[canonical])
            elif alias in refs:
                refs[canonical] = refs[alias]
            return CheckpointIndexView(refs)
        if alias in refs:
            alternate = refs.pop(alias)
            if canonical in refs and not torch.equal(refs[canonical].load(), alternate.load()):
                raise ValueError("Tied prediction biases contain different values")
            refs.setdefault(canonical, alternate)
        return CheckpointIndexView(refs)

    def tie_weights(self):
        if self.tied_weights:
            self.get_submodule(self.tied_head_key.removesuffix(".weight")).weight = self.backbone.embeddings.token_embedding.weight

    @property
    def backbone(self):
        return getattr(self, self.prefix)

    @property
    def dtype(self):
        return self.backbone.embeddings.token_embedding.weight.dtype

    @property
    def device(self):
        return self.backbone.embeddings.token_embedding.weight.device

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
        token_type_ids=None,
        task_type_ids=None,
        input_shape_ids=None,
        input_pronunciation_ids=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        lang_ids=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        emb = self.backbone.embeddings
        x = emb.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if x.ndim != 3 or x.size(-1) != emb.token_embedding.embedding_dim or not x.size(1):
            raise ValueError("Expected a nonempty sequence of decoder embeddings")
        if use_cache and cache is None:
            cache = (XmodCache if self.family == "xmod" else _SelfCache)(self.layer_windows)
        rows = None
        if self.family == "xmod":
            rows = language_rows(self.config, lang_ids, x, getattr(cache, "self_attention_cache", cache))
        elif lang_ids is not None:
            raise ValueError("lang_ids requires an X-MOD checkpoint")
        if encoder_hidden_states is not None:
            if not self.config.get("add_cross_attention"):
                raise ValueError("Encoder states require add_cross_attention=True")
            if encoder_hidden_states.ndim != 3 or (encoder_hidden_states.size(0), encoder_hidden_states.size(2)) != (
                x.size(0),
                self.config["hidden_size"],
            ):
                raise ValueError("Source must have shape [batch, source length, hidden size]")
            if cache is not None and not hasattr(cache, "cross_attention_cache"):
                cache = _EncoderDecoderCache(cache, _CrossAttnCache())
        offset = cache.get_seq_length() if cache is not None else 0
        timeline = torch.arange(x.size(1), device=x.device) + offset
        if position_ids is None:
            if self.relative_to_pad and input_ids is not None:
                position_ids = positions_from_nonpadding_ids(input_ids, self.pad_id, offset)
            elif self.relative_to_pad:
                position_ids = torch.arange(x.size(1), device=x.device)[None] + self.pad_id + 1
            else:
                position_ids = timeline[None]
        character_features = ()
        if self.family == "roc_bert":
            x, character_features = emb.character_features(x, input_shape_ids, input_pronunciation_ids)
        if self.embedding_scale != 1.0:
            x = x * self.embedding_scale
        for name, ids in (("token_type_embeddings", token_type_ids), ("task_type_embeddings", task_type_ids)):
            bank = getattr(emb, name, None)
            if bank is not None:
                x = x + (bank.weight[0] if ids is None else bank(ids))
        rotations = None
        if self.family == "roformer":
            rotations = self.backbone.encoder.embed_positions(position_ids).unsqueeze(1).chunk(2, dim=-1)
        else:
            x = x + emb.position_embeddings(position_ids)
        x = emb.LayerNorm(x)
        if character_features:
            x = emb.combine_character_features(x, character_features)
        if self.backbone.has_embeddings_project:
            x = self.backbone.embeddings_project(x)
        if self.backbone.has_embedding_hidden_mapping:
            x = self.backbone.encoder.embedding_hidden_mapping_in(x)
        mask = attention_mask
        if mask is None or mask.ndim == 2:
            causal = torch.arange(offset + x.size(1), device=x.device) <= timeline[:, None]
            if mask is not None and mask.shape != (x.size(0), offset + x.size(1)):
                raise ValueError("attention_mask must cover the decoder sequence")
            mask = causal if mask is None else causal & mask[:, None, None, :].bool()
        source_mask = None
        if encoder_attention_mask is not None:
            if encoder_hidden_states is None or encoder_attention_mask.shape != encoder_hidden_states.shape[:2]:
                raise ValueError("encoder_attention_mask must cover the encoder states")
            source_mask = encoder_attention_mask[:, None, None, :].bool()
        for layer in self.backbone.encoder.layer:
            x = layer(x, mask, encoder_hidden_states, source_mask, cache, rotations, rows)
        if self.final_norm:
            x = self.backbone.get_submodule(self.final_norm)(x)
        if self.family == "electra":
            x = self.generator_predictions(x)
        return DecoderOutput(self.get_submodule(self.head_path)(x), cache)

    def continuous_dispatch(self, *, page_size=16, max_batch_size=8, max_prefix_pages=256):
        if self.training or self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Continuous dispatch requires an evaluation-mode CPU or CUDA model")
        return ContinuousDispatch(
            self,
            device=self.device,
            dtype=self.dtype,
            page_size=page_size,
            max_batch_size=max_batch_size,
            max_prefix_pages=max_prefix_pages,
            layer_count=len(self.layer_windows),
            vocab_size=self.config["vocab"],
            conditional={"roc_bert": CharacterAdapter, "xmod": LanguageAdapter}.get(self.family, _SourceAdapter)(self),
            model_masks=self.relative_to_pad,
            full_prefill=self.relative_to_pad,
        )
