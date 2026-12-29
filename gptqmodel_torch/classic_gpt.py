# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OpenAI GPT, GPT-Neo, GPTBigCode, CodeGen and MOSS on the standalone GPT backbone."""

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .checkpoint import CheckpointIndexView
from .gpt2 import _MLP, StandaloneGPT2, _Attn, _Transformer
from .gptj import _MLP as _ParallelMLP
from .gptj import StandaloneGPTJ, _rotate_prefix
from .llama import _positive_float, _positive_int, _StandaloneDecoder, packed_group_size, packed_linear


def _attend(query, key, value, index, mask, cache, scale=None, dropout=0.0, training=False):
    if cache is not None:
        key, value = cache.update(key, value, index)
    mixed = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=mask,
        is_causal=mask is None and query.size(2) > 1,
        scale=scale,
        dropout_p=dropout if training else 0.0,
        enable_gqa=query.size(1) != key.size(1),
    )
    return mixed.transpose(1, 2).flatten(2)


def _attend_fp32(query, key, value, index, mask, cache, scale=None, dropout=0.0, training=False):
    if cache is not None:
        key, value = cache.update(key, value, index)
    scores = query.float() @ key.float().transpose(-1, -2)
    if scale is not None:
        scores = scores * scale
    if mask is None:
        if query.size(-2) > 1:
            query_positions = torch.arange(query.size(-2), device=query.device)
            key_positions = torch.arange(key.size(-2), device=key.device)
            query_positions = query_positions + (key.size(-2) - query.size(-2))
            allowed = key_positions[None, :] <= query_positions[:, None]
            scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    elif mask.dtype == torch.bool:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    else:
        scores = scores + mask
    weights = scores.softmax(dim=-1).to(value.dtype)
    weights = F.dropout(weights, p=dropout, training=training)
    return (weights @ value).transpose(1, 2).flatten(2)


def _attend_softmax_fp32(query, key, value, index, mask, cache, scale=None, dropout=0.0, training=False):
    if cache is not None:
        key, value = cache.update(key, value, index)
    scores = (query @ key.transpose(-1, -2)) * scale
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + mask
    weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, p=dropout, training=training)
    return (weights @ value).transpose(1, 2).flatten(2)


def _backend_name(config):
    implementation = config.get("_attn_implementation") or config.get("attn_implementation")
    return "sdpa" if implementation is None else implementation


class _SplitAttn(nn.Module):
    projection_bias = False
    input_projection_names = ("q", "k", "v")
    output_projection_name = "out"
    scaled_attention = False
    eager_fp32 = False

    def __init__(self, config, index, group):
        super().__init__()
        self.index = index
        width = config["hidden_size"]
        self.head_dim = width // config["attention_heads"]
        self.scale = self.head_dim**-0.5 if self.scaled_attention and config.get("scale_attn_weights", True) else 1.0
        for name in self.input_projection_names:
            self.add_module(name, packed_linear(config, width, width, group, self.projection_bias))
        self.add_module(self.output_projection_name, packed_linear(config, width, width, group, True))

    def forward(self, hidden, mask, cache, *, custom_query=None):
        query_source = hidden if custom_query is None else custom_query
        query, key, value = (
            getattr(self, name)(source).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
            for name, source in zip(self.input_projection_names, (query_source, hidden, hidden), strict=True)
        )
        attend = _attend_fp32 if self.eager_fp32 else _attend
        mixed = attend(query, key, value, self.index, mask, cache, self.scale)
        return getattr(self, self.output_projection_name)(mixed)


class _NeoProjectionAttn(_SplitAttn):
    eager_fp32 = True


class _NeoAttn(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.attn = _NeoProjectionAttn(config, index, group)

    def forward(self, x, mask, cache):
        return self.attn(x, mask, cache)


class _BigCodeAttn(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.index = index
        width = config["hidden_size"]
        self.head_dim = width // config["attention_heads"]
        self.multi_query = config.get("multi_query", True)
        kv_width = self.head_dim if self.multi_query else width
        self.scale = self.head_dim**-0.5 if config.get("scale_attn_weights", True) else 1.0
        self.eager_attn = _backend_name(config) == "eager"
        self.attn_dropout = config.get("attn_pdrop", 0.0)
        self.fused_qkv = packed_linear(config, width, width + 2 * kv_width, group, True)
        self.out = packed_linear(config, width, width, group, True)

    def forward(self, x, mask, cache):
        packed = self.fused_qkv(x)
        if self.multi_query:
            parts = packed.split((x.size(-1), self.head_dim, self.head_dim), dim=-1)
            q, k, v = (p.unflatten(-1, (-1, self.head_dim)).transpose(1, 2) for p in parts)
        else:
            q, k, v = packed.unflatten(-1, (-1, 3 * self.head_dim)).transpose(1, 2).chunk(3, dim=-1)
        attend = _attend_softmax_fp32 if self.eager_attn else _attend
        return self.out(
            attend(
                q, k, v, self.index, mask, cache, self.scale,
                dropout=self.attn_dropout, training=self.training,
            )
        )


class _CodeGenAttn(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        width = config["hidden_size"]
        self.index = index
        self.partitions = config["partitions"]
        self.head_dim = width // config["attention_heads"]
        self.eager_attn = _backend_name(config) == "eager"
        self.attn_dropout = config.get("attn_pdrop", 0.0)
        self.fused_qkv = packed_linear(config, width, 3 * width, group, False)
        self.out = packed_linear(config, width, width, group, False)

    def forward(self, x, rotations, mask, cache):
        shards = self.fused_qkv(x).unflatten(-1, (self.partitions, -1))
        parts = shards.chunk(3, dim=-1)
        q, v, k = (p.reshape(*x.shape[:2], -1, self.head_dim).transpose(1, 2) for p in parts)
        q, k = (_rotate_prefix(p, *rotations) for p in (q, k))
        return self.out(self.attend(q, k, v, mask, cache))

    def attend(self, q, k, v, mask, cache):
        attend = _attend_fp32 if self.eager_attn else _attend
        return attend(
            q.to(v.dtype), k.to(v.dtype), v, self.index, mask, cache, self.head_dim**-0.5,
            dropout=self.attn_dropout, training=self.training,
        )


class _MossAttn(_CodeGenAttn):
    def attend(self, q, k, v, mask, cache):
        if cache is not None:
            k, v = cache.update(k, v, self.index)
            if mask is not None and mask.dtype != torch.bool and getattr(cache, "is_paged_dispatch_cache", False):
                mask = mask == 0
        keys = torch.arange(k.size(2), device=q.device)
        causal = keys <= keys[-q.size(2):, None]
        with torch.autocast(q.device.type, enabled=False):
            scores = (q @ k.transpose(-1, -2)) / self.head_dim**0.5
            minimum = torch.finfo(scores.dtype).min
            scores.masked_fill_(~causal, minimum)
            if mask is not None:
                if mask.dtype == torch.bool:
                    scores.masked_fill_(~mask, minimum)
                else:
                    scores = scores + mask
            probabilities = F.dropout(
                scores.softmax(-1).to(v.dtype), p=self.attn_dropout, training=self.training
            )
            return (probabilities @ v).transpose(1, 2).flatten(2)


def _activation(config):
    name = config["activation_function"]
    if name not in ("gelu_pytorch_tanh", "gelu_new", "gelu", "relu", "silu"):
        raise ValueError(f"Unsupported activation {name!r}")
    return ACT2FN[name]


class _SerialBlock(nn.Module):
    attn_class = None

    def __init__(self, config, index, group):
        super().__init__()
        width, eps = config["hidden_size"], config["layer_norm_epsilon"]
        attn = self.attn_class
        if attn is None:
            attn = _NeoAttn if config["model_type"] == "gpt_neo" else _BigCodeAttn
        self.self_attn = attn(config, index, group)
        self.input_layernorm = nn.LayerNorm(width, eps)
        self.post_attn_layernorm = nn.LayerNorm(width, eps)
        self.mlp = _MLP(config, group, _activation(config))

    def forward(self, x, rotations, mask, cache, **attn_inputs):
        x = x + self.self_attn(self.input_layernorm(x), mask, cache, **attn_inputs)
        return x + self.mlp(self.post_attn_layernorm(x))


class _ParallelBlock(nn.Module):
    attn_class = _CodeGenAttn

    def __init__(self, config, index, group):
        super().__init__()
        self.self_attn = self.attn_class(config, index, group)
        self.input_layernorm = nn.LayerNorm(config["hidden_size"], config["layer_norm_epsilon"])
        self.mlp = _ParallelMLP(config, group)

    def forward(self, x, rotations, mask, cache):
        normalized = self.input_layernorm(x)
        return self.self_attn(normalized, rotations, mask, cache) + self.mlp(normalized) + x


class _MossBlock(_ParallelBlock):
    attn_class = _MossAttn


class _PanguAttn(_SplitAttn):
    projection_bias = True
    output_projection_name = "out"
    scaled_attention = True


class _PanguBlock(_SerialBlock):
    attn_class = _PanguAttn

    def __init__(self, config, index, group):
        super().__init__(config, index, group)
        self.top_query = index == config["layers_hidden"] - 1


class _PostNormBlock(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.self_attn = _Attn(config, index, group)
        self.mlp = _MLP(config, group, _activation(config))
        self.input_layernorm = nn.LayerNorm(config["hidden_size"], config["layer_norm_epsilon"])
        self.post_attn_layernorm = nn.LayerNorm(config["hidden_size"], config["layer_norm_epsilon"])

    def forward(self, x, rotations, mask, cache):
        x = self.input_layernorm(x + self.self_attn(x, mask, cache))
        return self.post_attn_layernorm(x + self.mlp(x))


class _OpenAIBackbone(_Transformer):
    @property
    def token_embedding(self):
        return self.tokens_embed

    @property
    def norm(self):
        return self.layernorm


class _CTRLBackbone(_Transformer):
    @property
    def token_embedding(self):
        return self.w

    @property
    def norm(self):
        return self.layernorm


class _CTRLAttn(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.index = index
        width = config["hidden_size"]
        self.head_dim = width // config["attention_heads"]
        for name in ("q", "k", "v", "out"):
            self.add_module(name, packed_linear(config, width, width, group, True))

    def forward(self, hidden, mask, cache):
        query, key, value = (
            projection(hidden).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
            for projection in (self.q, self.k, self.v)
        )
        return self.out(_attend(query, key, value, self.index, mask, cache))


class _CTRLBlock(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        width, inner = config["hidden_size"], config["dff"]
        eps = config["layer_norm_epsilon"]
        self.self_attn = _CTRLAttn(config, index, group)
        self.layernorm1 = nn.LayerNorm(width, eps)
        self.layernorm2 = nn.LayerNorm(width, eps)
        self.mlp = nn.Sequential(
            packed_linear(config, width, inner, group, True),
            nn.ReLU(),
            packed_linear(config, inner, width, group, True),
        )

    def forward(self, hidden, rotations, mask, cache):
        hidden = hidden + self.self_attn(self.layernorm1(hidden), mask, cache)
        return hidden + self.mlp(self.layernorm2(hidden))


class _ClassicGPT(StandaloneGPTJ):
    block_class = _SerialBlock
    learned_positions = True
    backbone_class = _Transformer
    embedding_name = "token_embedding"
    backbone_norm_name = "final_layernorm"
    position_name = "wpe"
    post_norm = False

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            [self.architecture],
        ):
            raise ValueError(f"Expected a {self.architecture} checkpoint")
        if config.get("is_encoder_decoder") or config.get("add_cross_attention"):
            raise ValueError(f"{self.family} requires decoder-only attention")
        config = {**self.defaults, **config}
        self.configure(config)
        width = _positive_int(config["n_embd"], "n_embd")
        heads = _positive_int(config["attention_heads"], "attention_heads")
        count = _positive_int(config["layers_hidden"], "layers_hidden")
        if width % heads:
            raise ValueError("hidden width must be divisible by the attention head count")
        for name in ("tie_word_embeddings", "multi_query", "scale_attn_weights"):
            if name in config and type(config[name]) is not bool:
                raise ValueError(f"{name} must be boolean")
        config["hidden_size"] = width
        if config.get("n_inner") is not None:
            _positive_int(config["n_inner"], "n_inner")
        vocab = _positive_int(config["vocab"], "vocab")
        context = _positive_int(config["n_positions"], "n_positions")
        eps = _positive_float(config["layer_norm_epsilon"], "layer_norm_epsilon")
        self.layer_windows = self.windows(config, count)
        self.mixed_windows = len(set(self.layer_windows)) > 1
        self.window = None if self.mixed_windows else self.layer_windows[0]
        group = packed_group_size(config)
        self.transformer = self.backbone_class()
        setattr(self.transformer, self.embedding_name, nn.Embedding(vocab, width))
        if self.learned_positions:
            setattr(self.transformer, self.position_name, nn.Embedding(context, width))
        self.transformer.h = nn.ModuleList(self.block_class(config, i, group) for i in range(count))
        if self.post_norm:
            self.transformer.layernorm = nn.Identity()
        else:
            self.transformer.add_module(self.backbone_norm_name, nn.LayerNorm(width, eps))
        self.lm_head = nn.Linear(width, vocab, bias=not self.learned_positions)
        self.config = config
        self.tie_weights()
        self.eval()

    def configure(self, config):
        pass

    def windows(self, config, count):
        return (None,) * count

    def rotary_embeddings(self, position_ids, dtype):
        if self.learned_positions:
            return None
        return super().rotary_embeddings(position_ids, torch.float32)

    def add_position_embeddings(self, hidden, position_ids):
        return (
            hidden + getattr(self.transformer, self.position_name)(position_ids) if self.learned_positions else hidden
        )

    def project_logits(self, hidden):
        logits = self.lm_head(hidden)
        return logits if self.learned_positions else logits.float()


class StandaloneGPTBigCode(_ClassicGPT):
    family = "gpt_bigcode"
    architecture = "GPTBigCodeForCausalLM"
    defaults = {
        "n_embd": 768,
        "attention_heads": 12,
        "layers_hidden": 12,
        "n_positions": 1024,
        "vocab": 50257,
        "activation_function": "gelu_pytorch_tanh",
        "tie_word_embeddings": True,
        "layer_norm_epsilon": 1e-5,
    }


class StandaloneGPTNeo(_ClassicGPT):
    family = "gpt_neo"
    architecture = "GPTNeoForCausalLM"
    defaults = {
        "hidden_size": 2048,
        "attention_heads": 16,
        "layers_hidden": 24,
        "max_position_embeddings": 2048,
        "vocab": 50257,
        "activation_function": "gelu_new",
        "tie_word_embeddings": True,
        "layer_norm_epsilon": 1e-5,
    }

    def configure(self, config):
        config.update(
            n_embd=config["hidden_size"],
            n_positions=config["max_position_embeddings"],
            n_inner=config.get("intermediate_size"),
        )

    def windows(self, config, count):
        schedule = config.get("attention_types")
        if schedule is None:
            schedule = [[["global", "local"], 12]]
        kinds = []
        for names, repetitions in schedule:
            if not isinstance(names, (list, tuple)) or any(name not in ("global", "local") for name in names):
                raise ValueError("Invalid GPT-Neo attention_types")
            repeats = _positive_int(repetitions, "attention repetitions")
            if len(names) * repeats + len(kinds) > count:
                raise ValueError("GPT-Neo attention schedule exceeds num_layers")
            kinds.extend(list(names) * repeats)
        if len(kinds) != count or ("attention_layers" in config and config["attention_layers"] != kinds):
            raise ValueError("GPT-Neo attention schedule must match its decoder layers")
        window = _positive_int(config.get("window_size", 256), "window_size")
        return tuple(window if name == "local" else None for name in kinds)


    def normalize_checkpoint_index(self, index):
        # GPT-Neo 4.x sometimes persisted the otherwise derived causal masks.
        refs = index.refs.copy()
        size = self.config["n_positions"]
        for i, window in enumerate(self.layer_windows):
            prefix = f"transformer.h.{i}.attn.attention."
            scalar = refs.pop(prefix + "masked_bias", None)
            mask = refs.pop(prefix + "bias", None)
            _validate_attn_metadata(mask, scalar, size, window, "GPT-Neo")
        return CheckpointIndexView(refs) if len(refs) != len(index.refs) else index


def _validate_attn_metadata(mask, scalar, size, window, family, *, sentinel=-1e9, dtypes=(torch.float32,)):
    if scalar is not None and (
        scalar.shape != () or scalar.dtype not in dtypes
        or scalar.load().item() != torch.tensor(sentinel, dtype=scalar.dtype, device="cpu").item()
    ):
        raise ValueError(f"Invalid historical {family} masked_bias at {scalar.name}")
    if mask is None:
        return
    if mask.shape != (1, 1, size, size) or mask.dtype not in (torch.uint8, torch.bool):
        raise ValueError(f"Invalid historical {family} mask at {mask.name}")
    values = mask.load()[0, 0]
    positions = torch.arange(size, device="cpu")
    # Bound the validation scratch even when the context is long.
    rows = max(1, 262144 // size)
    for start in range(0, size, rows):
        queries = positions[start : start + rows, None]
        expected = positions <= queries
        if window is not None:
            expected &= positions > queries - window
        if not torch.equal(values[start : start + rows], expected):
            raise ValueError(f"Invalid historical {family} mask values at {mask.name}")


class StandalonePangu(_ClassicGPT):
    family = "gpt_pangu"
    architecture = "GPTPanguForCausalLM"
    block_class = _PanguBlock
    final_norm_name = "output_norm"
    auxiliary_files = ("vocab.model",)
    defaults = {
        "vocab": 40000, "max_position_embeddings": 1024, "hidden_size": 2560, "attention_heads": 32,
        "layers_hidden": 32, "activation_function": "gelu", "layer_norm_epsilon": 1e-5,
        "tie_word_embeddings": True, "scale_attn_weights": True,
    }

    def __init__(self, config):
        super().__init__(config)
        self.transformer.wqe = nn.Embedding(self.config["n_positions"], self.config["hidden_size"])
        self.transformer.output_norm = nn.Identity()
        self.auxiliary_tensor_keys = tuple(
            f"transformer.h.{i}.{container}.{name}"
            for i in range(len(self.layer_windows))
            for container in ("attn", "self_attn")
            for name in ("bias", "masked_bias")
        )

    def configure(self, config):
        config.update(
            n_embd=config["hidden_size"],
            n_positions=config["max_position_embeddings"],
            n_inner=config.get("intermediate_size"),
        )

    def normalize_checkpoint_index(self, index):
        # Validate the release buffers. Conversion keeps them for the integrated
        # loader, while the standalone cache builds the active mask per request.
        for i in range(len(self.layer_windows)):
            prefix = f"transformer.h.{i}.attn."
            _validate_attn_metadata(
                index.refs.get(prefix + "bias"), index.refs.get(prefix + "masked_bias"),
                self.config["n_positions"], None, "PanGu", sentinel=-10000.0,
                dtypes=(torch.float32, torch.float16, torch.bfloat16),
            )
        return index

    forward = _StandaloneDecoder.forward

    def rotary_embeddings(self, position_ids, dtype):
        return position_ids

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        if getattr(cache, "is_paged_dispatch_cache", False):
            past = max(request.position for request in cache.requests)
        else:
            past = 0 if cache is None else cache.get_seq_length()
        if past + position_ids.size(-1) > self.config["n_positions"]:
            raise ValueError("PanGu context exceeds max_position_embeddings")
        return position_ids

    def run_block(self, layer, hidden, position_ids, mask, cache):
        if layer.top_query:
            query = self.transformer.wqe(position_ids).expand(hidden.size(0), -1, -1)
            return layer(self.transformer.final_layernorm(hidden), None, mask, cache, custom_query=query)
        return layer(hidden, None, mask, cache)

    def run_layers(self, hidden, input_ids, rotations, masks, cache, *, token_type_ids=None):
        if token_type_ids is not None:
            hidden = hidden + self.embed(token_type_ids)
        for layer in self.transformer.h:
            hidden = self.run_block(layer, hidden, rotations, masks[None], cache)
        return hidden


class StandaloneCodeGen(_ClassicGPT):
    family = "codegen"
    architecture = "CodeGenForCausalLM"
    block_class = _ParallelBlock
    learned_positions = False
    defaults = {
        "n_embd": 4096,
        "attention_heads": 16,
        "layers_hidden": 28,
        "n_positions": 2048,
        "vocab": 50400,
        "activation_function": "gelu_new",
        "tie_word_embeddings": False,
        "layer_norm_epsilon": 1e-5,
    }

    def configure(self, config):
        heads = _positive_int(config["attention_heads"], "attention_heads")
        width = _positive_int(config["n_embd"], "n_embd")
        dim = width // heads
        head_dim = config.get("head_dim", dim)
        layout = config.get("qkv_layout")
        if head_dim is None:
            if layout is None:
                raise ValueError("A null CodeGen head_dim requires an explicit qkv_layout")
        elif type(head_dim) is not int or head_dim != dim:
            raise ValueError("Invalid CodeGen head_dim")
        if layout is None:
            layout = "qvk_8" if "head_dim" in config else "qvk_4"
        partitions = {"qvk_4": 4, "qvk_8": 8}.get(layout)
        if partitions is None or heads % partitions:
            raise ValueError("CodeGen attention heads must match the QVK partition layout")
        config["partitions"] = partitions
        self.head_dim = config.get("rotary_dim", 64)
        if self.head_dim is None:
            self.head_dim = dim
        _positive_int(self.head_dim, "rotary_dim")
        if self.head_dim % 2 or self.head_dim > dim:
            raise ValueError("CodeGen rotary_dim must be even and fit the attention head")
        self.rope = {"type": "default", "theta": 10000.0}


class StandaloneMoss(StandaloneCodeGen):
    """MOSS Moon-003 with FP32 rotary keys and compute-dtype value pages."""

    family = "moss"
    architecture = "MossForCausalLM"
    block_class = _MossBlock
    defaults = {**StandaloneCodeGen.defaults, "n_embd": 6144, "attention_heads": 24, "layers_hidden": 34, "vocab": 107008}

    def __init__(self, config):
        super().__init__(config)
        self.auxiliary_tensor_keys = tuple(
            f"transformer.h.{i}.self_attn.causal_mask" for i in range(len(self.layer_windows))
        )

    def configure(self, config):
        for local, standard in (
            ("n_embd", "hidden_size"),
            ("n_positions", "max_position_embeddings"),
        ):
            if standard in config:
                config[local] = config[standard]
        if (
            config.get("qkv_layout") not in (None, "qvk_4") or config.get("wbits", 32) != 32
            or config.get("key_value_heads", config["attention_heads"]) != config["attention_heads"]
        ):
            raise ValueError("MOSS requires four-way QVK multi-head attention and GPT-QModel checkpoint quantization")
        config["qkv_layout"] = "qvk_4"
        super().configure(config)

    def normalize_checkpoint_index(self, index):
        for key in self.auxiliary_tensor_keys:
            _validate_attn_metadata(index.refs.get(key), None, self.config["n_positions"], None, "MOSS")
        return index

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        if getattr(cache, "is_paged_dispatch_cache", False):
            past = max(request.position for request in cache.requests)
        else:
            past = 0 if cache is None else cache.get_seq_length()
        limit = self.config["n_positions"]
        if past + position_ids.size(-1) > limit or (position_ids < 0).any() or (position_ids >= limit).any():
            raise ValueError("MOSS context or position IDs exceed n_positions")
        return self.rotary_embeddings(position_ids, dtype)

    def padding_attn_mask(self, causal, padding, dtype):
        return (1 - padding[:, None, None, :].to(dtype)) * torch.finfo(dtype).min


class StandaloneOpenAIGPT(_ClassicGPT):
    family = "openai-gpt"
    architecture = "OpenAIGPTLMHeadModel"
    block_class = _PostNormBlock
    backbone_class = _OpenAIBackbone
    embedding_name = "tokens_embed"
    position_name = "positions_embed"
    tied_embedding_key = "transformer.tokens_embed.weight"
    post_norm = True
    defaults = {
        "n_embd": 768,
        "attention_heads": 12,
        "layers_hidden": 12,
        "n_positions": 512,
        "vocab": 40478,
        "afn": "gelu",
        "tie_word_embeddings": True,
        "layer_norm_epsilon": 1e-5,
    }
    normalize_checkpoint_index = StandaloneGPT2.normalize_checkpoint_index

    def configure(self, config):
        config["activation_function"] = "gelu_new" if config["afn"] == "gelu" else config["afn"]
        config["n_inner"] = 4 * config["n_embd"]
        config["_attn_implementation"] = "eager"
        config["_divide_attention_scale"] = True


class StandaloneCTRL(_ClassicGPT):
    family = "ctrl"
    architecture = "CTRLLMHeadModel"
    block_class = _CTRLBlock
    backbone_class = _CTRLBackbone
    backbone_norm_name = "layernorm"
    embedding_name = "w"
    tied_embedding_key = "transformer.w.weight"
    learned_positions = False
    defaults = {
        "vocab": 246534, "n_positions": 256, "n_embd": 1280, "attention_heads": 16,
        "layers_hidden": 48, "dff": 8192, "layer_norm_epsilon": 1e-6, "tie_word_embeddings": True,
    }

    def configure(self, config):
        _positive_int(config["dff"], "dff")

    def rotary_embeddings(self, position_ids, dtype):
        return None

    def add_position_embeddings(self, hidden, position_ids):
        width = hidden.size(-1)
        exponent = torch.arange(0, width, 2, device=hidden.device, dtype=torch.float32) / width
        phase = position_ids.unsqueeze(-1) * 10000.0**(-exponent)
        position = torch.cat((phase.sin(), phase[..., :width // 2].cos()), dim=-1)
        return hidden * width**0.5 + position.to(hidden.dtype)

    def project_logits(self, hidden):
        return self.lm_head(hidden)

    forward = _StandaloneDecoder.forward

    def run_layers(self, hidden, input_ids, rotations, masks, cache, *, token_type_ids=None):
        if token_type_ids is not None:
            hidden = hidden + self.embed(token_type_ids) * hidden.size(-1)**0.5
        return super().run_layers(hidden, input_ids, rotations, masks, cache)
