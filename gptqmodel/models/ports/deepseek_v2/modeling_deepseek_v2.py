# SPDX-FileCopyrightText: 2023 DeepSeek-AI and The HuggingFace Inc. team
# SPDX-FileCopyrightText: 2025 HuggingFace Inc. team
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native Transformers 5 MLA/cache/generation with legacy V2 layout semantics.

Adapted from Transformers 5.23 and DeepSeek-Coder-V2-Lite-Instruct@e434a23f. No
checkpoint Python or global Transformers registration is used.
"""

from contextlib import contextmanager
from functools import wraps

import torch
from torch import nn

from ..native.deepseek_v2.modeling_deepseek_v2 import (
    DeepseekV2Attention,
    DeepseekV2Experts,
    DeepseekV2MLP,
    DeepseekV2PreTrainedModel,
    DeepseekV2RMSNorm,
)
from ..native.deepseek_v2.modeling_deepseek_v2 import (
    DeepseekV2DecoderLayer as NativeDeepseekV2DecoderLayer,
)
from ..native.deepseek_v2.modeling_deepseek_v2 import (
    DeepseekV2ForCausalLM as NativeDeepseekV2ForCausalLM,
)
from ..native.deepseek_v2.modeling_deepseek_v2 import (
    DeepseekV2Model as NativeDeepseekV2Model,
)
from ..native.deepseek_v2.modeling_deepseek_v2 import (
    DeepseekV2Moe as NativeDeepseekV2Moe,
)
from ..native.deepseek_v2.modeling_deepseek_v2 import (
    DeepseekV2RotaryEmbedding as NativeDeepseekV2RotaryEmbedding,
)
from ..native.deepseek_v2.modeling_deepseek_v2 import (
    DeepseekV2TopkRouter as NativeDeepseekV2TopkRouter,
)
from ..rope_parameters import ROPE_INIT_FUNCTIONS
from ..runtime import DynamicCache, DynamicLayer, GradientCheckpointingLayer, deprecate_kwarg
from .configuration_deepseek_v2 import DeepseekV2Config


class DeepseekV2TopkRouter(NativeDeepseekV2TopkRouter):
    def __init__(self, config):
        super().__init__(config)
        self.weight = nn.Parameter(self.weight.to(dtype=torch.get_default_dtype()))
        self.norm_topk_prob = self.selection.normalize_weights


class DeepseekV2RotaryEmbedding(NativeDeepseekV2RotaryEmbedding):
    def _refresh_frequencies(self):
        # These are derived, nonpersistent FP32 tables, not learned tensors.
        # Recompute from the native recipe rather than widening rounded values.
        device = self.inv_freq.device
        init_fn = self.compute_default_rope_parameters if self.rope_type == "default" else ROPE_INIT_FUNCTIONS[self.rope_type]
        with torch.device(device):
            original, scaling = init_fn(self.config, device=device)
            current = original
            if "dynamic" in self.rope_type:
                seq_len = self.max_seq_len_cached
                if seq_len > self.original_max_seq_len:
                    # Match the tensor arithmetic used when the context grew.
                    seq_len = torch.tensor(seq_len, device=device)
                current, scaling = init_fn(self.config, device=device, seq_len=seq_len)
        self.register_buffer("inv_freq", current.to(dtype=torch.float32), persistent=False)
        self.register_buffer("original_inv_freq", original.to(dtype=torch.float32), persistent=False)
        self.attention_scaling = scaling
        # Native longrope lazily rebuilds this plain attribute on the next call.
        self.long_inv_freq = None

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._refresh_frequencies()
        return result


def _is_dynamic_cache(cache):
    cache_type = type(cache)
    return cache_type is DynamicCache or (
        cache_type.__name__ == "DynamicCache"
        and cache_type.__qualname__ == "DynamicCache"
        and cache_type.__module__ == "transformers.cache_utils"
    )


def _is_dynamic_layer(layer_type):
    return layer_type is DynamicLayer or (
        isinstance(layer_type, type)
        and layer_type.__name__ == "DynamicLayer"
        and layer_type.__qualname__ == "DynamicLayer"
        and layer_type.__module__ == "transformers.cache_utils"
    )


@contextmanager
def _cache_transaction(cache, num_layers):
    """Keep native in-place success and restore the caller's state on failure.

    Qualified DynamicLayer.update appends with torch.cat, replacing rather than
    modifying prefix tensors. Retain their references and the complete layer
    metadata, including lazy-initialization state. Rollback also removes layers
    appended to an empty lazy cache, retaining the original list/layer objects.
    The CausalLM boundary covers head, loss and native tuple conversion failures;
    the decoder boundary also protects direct DeepseekV2Model callers.
    """
    if cache is None:
        yield
        return
    if (
        not _is_dynamic_cache(cache) or cache.offloading
        or (
            cache.layer_class_to_replicate is not None
            and not _is_dynamic_layer(cache.layer_class_to_replicate)
        )
        or any(not _is_dynamic_layer(type(layer)) for layer in cache.layers)
    ):
        raise TypeError("DeepSeek V2 cache must be a non-offloaded DynamicCache with DynamicLayer layers")
    lengths = [layer.get_seq_length() for layer in cache.layers]
    if len(cache.layers) not in (0, num_layers) or len(set(lengths)) > 1:
        raise ValueError("DeepSeek V2 cache must have a complete, uniform decoder prefix")
    layers = cache.layers
    states = [(layer, vars(layer).copy()) for layer in layers]
    try:
        yield
    except BaseException:
        for layer, state in states:
            vars(layer).clear()
            vars(layer).update(state)
        layers[:] = [layer for layer, _ in states]
        cache.layers = layers
        raise


class DeepseekV2Moe(NativeDeepseekV2Moe):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.experts = DeepseekV2Experts(config)
        self.router = DeepseekV2TopkRouter(config)
        self.shared_experts = (
            DeepseekV2MLP(config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts)
            if config.n_shared_experts is not None else None
        )

    def forward(self, hidden_states):
        if self.shared_experts is not None:
            return super().forward(hidden_states)
        shape = hidden_states.shape
        _, weights, indices = self.router(hidden_states)
        return self.experts(hidden_states.reshape(-1, shape[-1]), indices, weights).view(shape)


class DeepseekV2DecoderLayer(NativeDeepseekV2DecoderLayer):
    def __init__(self, config, layer_idx):
        # Retain the native decoder forward, including residual and cache order.
        GradientCheckpointingLayer.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = DeepseekV2Attention(config, layer_idx)
        is_moe = (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % config.moe_layer_freq == 0
        )
        self.mlp = DeepseekV2Moe(config) if is_moe else DeepseekV2MLP(config)
        self.input_layernorm = DeepseekV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class _NativeCheckpointLayout:
    # Cache rollback uses eager Python metadata snapshots; do not inherit the
    # native fullgraph/static-cache generation capability advertisement.
    _can_compile_fullgraph = False
    # Legacy V2 checkpoints keep router weights in the requested checkpoint dtype.
    _keep_in_fp32_modules_strict = []

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DeepseekV2RotaryEmbedding):
            # HF's meta/low-dtype materialization may allocate nonpersistent
            # buffers in the parameter dtype before initializing them.
            module._refresh_frequencies()


class DeepseekV2Model(_NativeCheckpointLayout, NativeDeepseekV2Model):
    config_class = DeepseekV2Config

    def __init__(self, config):
        DeepseekV2PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(DeepseekV2DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = DeepseekV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = DeepseekV2RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()

    @wraps(NativeDeepseekV2Model.forward)
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None,
        cache=None, inputs_embeds=None, use_cache=None, **kwargs,
    ):
        with _cache_transaction(cache, self.config.layers_hidden):
            return super().forward(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs,
            )


class DeepseekV2ForCausalLM(_NativeCheckpointLayout, NativeDeepseekV2ForCausalLM):
    config_class = DeepseekV2Config

    def __init__(self, config):
        DeepseekV2PreTrainedModel.__init__(self, config)
        self.model = DeepseekV2Model(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    @wraps(NativeDeepseekV2ForCausalLM.forward)
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None,
        cache=None, inputs_embeds=None, labels=None, use_cache=None,
        logits_to_keep=0, **kwargs,
    ):
        with _cache_transaction(cache, self.config.layers_hidden):
            return super().forward(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                cache=cache, inputs_embeds=inputs_embeds,
                labels=labels, use_cache=use_cache, logits_to_keep=logits_to_keep, **kwargs,
            )
