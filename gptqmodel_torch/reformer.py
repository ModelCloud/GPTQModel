# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Reformer decoding with checkpoint-owned axial positions and LSH."""

import math
from functools import partial
from types import SimpleNamespace

from torch import nn

from .dimensions import StandaloneConfigBoundary
from .activations import ACT2FN
from .checkpoint import CheckpointIndexView
from .dispatch import ContinuousBatcher, ContinuousDispatch
from .llama import packed_linear
from .model_config import _positive_float, _positive_int, packed_group_size
from .outputs import DecoderOutput
from .reformer_layers import MASK_VALUES, SELF_MASK_VALUES, ReformerBackbone, ReformerCache


def _settings(config):
    if config.get("model_type") != "reformer" or config.get("architectures") not in (
        None, [], ["ReformerModelWithLMHead"],
    ) or config.get("is_decoder") is not True:
        raise ValueError("Reformer requires an autoregressive ReformerModelWithLMHead checkpoint")
    if config.get("tie_word_embeddings"):
        raise ValueError("Reformer's two-stream LM head cannot share the token embedding")
    settings = {
        "vocab": 320, "hidden_size": 256, "feed_forward_size": 512, "attention_head_size": 64,
        "num_attention_heads": 12, "attn_layers": ("local", "lsh") * 3, "axial_pos_embds": True,
        "axial_pos_shape": (64, 64), "axial_pos_embds_dim": (64, 192), "axial_norm_std": 1.0,
        "hidden_act": "relu", "hidden_dropout_prob": 0.0, "layer_norm_eps": 1e-12,
        "local_attention_probs_dropout_prob": 0.0, "lsh_attention_probs_dropout_prob": 0.0,
        "local_attn_chunk_length": 64, "lsh_attn_chunk_length": 64,
        "local_num_chunks_before": 1, "local_num_chunks_after": 0,
        "lsh_num_chunks_before": 1, "lsh_num_chunks_after": 0,
        "hash_seed": None, "num_buckets": None, "num_hashes": 1, "max_position_embeddings": 4096,
        "use_cache": True, "pad_token_id": 0, **config,
    }
    for name in ("vocab", "hidden_size", "feed_forward_size", "attention_head_size", "num_attention_heads",
                 "local_attn_chunk_length", "lsh_attn_chunk_length", "num_hashes", "max_position_embeddings"):
        _positive_int(settings[name], name)
    _positive_float(settings["layer_norm_eps"], "layer_norm_eps")
    kinds = settings["attn_layers"]
    if not isinstance(kinds, (tuple, list)) or not kinds or any(kind not in ("local", "lsh") for kind in kinds):
        raise ValueError("Reformer attn_layers must list local or lsh attention")
    for kind in ("local", "lsh"):
        for side in ("before", "after"):
            name = f"{kind}_num_chunks_{side}"
            if type(settings[name]) is not int or settings[name] < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
    buckets = settings["num_buckets"]
    factors = buckets if isinstance(buckets, (tuple, list)) else [buckets]
    if buckets is not None and (not factors or any(type(x) is not int or x < 2 or x % 2 for x in factors)):
        raise ValueError("Reformer num_buckets requires positive even factors")
    seed = settings["hash_seed"]
    if seed is not None and (type(seed) is not int or not -(1 << 63) <= seed < 1 << 64):
        raise ValueError("Invalid Reformer hash_seed")
    if settings["hidden_act"] not in ACT2FN:
        raise ValueError("Unknown Reformer feed-forward activation")
    if settings["axial_pos_embds"]:
        axes, dims = (settings[key] for key in ("axial_pos_shape", "axial_pos_embds_dim"))
        if (not isinstance(axes, (tuple, list)) or not isinstance(dims, (tuple, list)) or not axes
            or len(axes) != len(dims) or any(type(x) is not int or x <= 0 for x in (*axes, *dims))
            or math.prod(axes) < settings["max_position_embeddings"] or sum(dims) != settings["hidden_size"]):
            raise ValueError("Reformer axial table must cover position and hidden dimensions")
    return settings


class _PackedBackbone(ReformerBackbone, nn.Module):
    def __init__(self, config, linear):
        super().__init__()
        self._init_reformer(config, linear)


class _PagedReformerCache(ReformerCache):
    """Each request owns its hash rotations and chunk history."""

    def append_states(self, layer_idx, current):
        # Reformer stores one normalized input stream. Local keys/values and
        # LSH query/key vectors are projected from those same states on append.
        stream = current.unsqueeze(1)
        empty = stream[..., :0]
        history, _ = self.pages.update(stream, empty, layer_idx)
        return history.squeeze(1)


class _ReformerDispatch:
    requires_rotary_context = True

    def __init__(self, model):
        self.model = model

    def new_context(self, processor_inputs=None):
        if processor_inputs is not None:
            raise ValueError("Reformer continuous dispatch accepts token IDs only")
        return _PagedReformerCache()

    def forward_step(self, *, input_ids, attention_mask, cache, context, position):
        context.pages = cache
        try:
            return self.model(input_ids, attention_mask=attention_mask, cache=context).logits[:, -1]
        finally:
            context.pages = None


class StandaloneReformer(nn.Module, metaclass=StandaloneConfigBoundary):
    family = "reformer"
    tied_embedding_key = activation_dtype_key = "reformer.embeddings.word_embeddings.weight"

    def __init__(self, config):
        super().__init__()
        self.config = _settings(config)
        self._settings = SimpleNamespace(**self.config)
        self.layer_windows = (None,) * len(self._settings.attn_layers)
        group = packed_group_size(config) if config.get("quantization_config") is not None else None
        self.reformer = _PackedBackbone(self._settings, partial(self._projection, group))
        self.lm_head = nn.Module()
        self.lm_head.decoder = nn.Linear(2 * self._settings.hidden_size, self._settings.vocab)
        self.eval()

    def _projection(self, group, in_features, out_features, bias=True):
        return packed_linear(self.config, in_features, out_features, group, bias)

    def normalize_checkpoint_index(self, index):
        refs = dict(index.refs)
        # Publisher checkpoints carry an unused outer bias. Integrated GPT-QModel
        # also accepts exports where that alias contains the only copy.
        legacy_bias = refs.pop("lm_head.bias", None)
        if legacy_bias is not None:
            refs.setdefault("lm_head.decoder.bias", legacy_bias)
        for layer, kind in enumerate(self._settings.attn_layers):
            values = MASK_VALUES | SELF_MASK_VALUES if kind == "lsh" else MASK_VALUES
            prefix = f"reformer.encoder.layers.{layer}.attention.self_attention."
            for suffix, expected in values.items():
                ref = refs.pop(prefix + suffix, None)
                if ref is not None and (ref.shape or not ref.is_floating or ref.load().item() != expected):
                    raise ValueError(f"Invalid legacy Reformer mask constant {ref.name}")
        return CheckpointIndexView(refs) if refs != index.refs else index

    def get_input_embeddings(self):
        return self.reformer.get_input_embeddings()

    def embed(self, ids):
        return self.get_input_embeddings()(ids)

    def prepare_embeddings(self, hidden):
        return hidden

    def add_position_embeddings(self, hidden, positions):
        if hidden.size(1) > self._settings.max_position_embeddings:
            raise ValueError("Reformer input exceeds its maximum position")
        return self.reformer.reversible_embeddings(hidden, positions)

    def rotary_embeddings(self, positions, dtype):
        return positions

    def forward(self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
                inputs_embeds=None, num_hashes=None):
        seq = input_ids if input_ids is not None else inputs_embeds
        if seq is None or seq.ndim != (2 if input_ids is not None else 3) or not seq.size(0) or not seq.size(1):
            raise ValueError("Reformer requires nonempty batched token IDs or embeddings")
        batch, length = seq.shape[:2]
        seen = cache.get_seq_length() if cache is not None else 0
        if seen and length != 1:
            raise ValueError("Cached Reformer attention expects one new token per step")
        if seen + length > self._settings.max_position_embeddings:
            raise ValueError("Reformer input exceeds its maximum position")
        if attention_mask is not None and attention_mask.shape not in ((batch, length), (batch, seen + length)):
            raise ValueError("Reformer attention_mask must cover the new tokens or the full sequence")
        if num_hashes is not None:
            _positive_int(num_hashes, "num_hashes")
        if seen and cache.num_hashes != (num_hashes or self._settings.num_hashes):
            raise ValueError("Cannot change num_hashes while continuing a Reformer cache")
        if cache is None and use_cache:
            cache = ReformerCache()
        hidden, cache = self.reformer.encode(
            self._settings, input_ids, attention_mask, position_ids, inputs_embeds, cache, use_cache, num_hashes,
        )
        if cache is not None:
            cache.num_hashes = num_hashes or self._settings.num_hashes
        return DecoderOutput(self.lm_head.decoder(hidden), cache)

    def continuous_dispatch(self, **kwargs):
        if self.training:
            raise ValueError("Continuous dispatch requires evaluation mode")
        weight = self.get_input_embeddings().weight
        return ContinuousDispatch(
            self.forward, device=weight.device, dtype=weight.dtype, vocab_size=self._settings.vocab,
            layer_count=len(self.reformer.encoder.layers), conditional=_ReformerDispatch(self), **kwargs,
        )

    def continuous_batcher(self, **kwargs):
        return ContinuousBatcher(self.continuous_dispatch(**kwargs))
