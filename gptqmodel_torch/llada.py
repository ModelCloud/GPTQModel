# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed LLaDA2 block diffusion with grouped-query attention and routed experts."""

from types import SimpleNamespace

import torch

from .bailing import _PackedGroupedAttention
from .deepseek import _RoutedMLP
from .diffusion_dispatch import DiffusionDispatch
from .dispatch import _BatchCache, _Page
from .llada_sampling import LLADA_VERSIONS, LLaDA2Generation, block_visibility, prepare_attention_mask
from .llama import _MLP, _Layer, _rotary, _StandaloneDecoder
from .mixtral import apply_experts
from .model_config import _partial_rotary_width, _positive_float, _positive_int, rotary_parameters


def _llada_config(config):
    if config.get("architectures") not in (None, [], ["LLaDA2MoeModelLM"]):
        raise ValueError("Expected a LLaDA2MoeModelLM checkpoint")
    settings = {
        "num_experts": 16, "num_experts_per_tok": 2, "num_shared_experts": 0,
        "n_group": 8, "topk_group": 4, "first_k_dense_replace": 0, "routed_scaling_factor": 2.5,
        "use_qkv_bias": False, "use_bias": True, "use_qk_norm": True, "rms_norm_eps": 1e-5,
        **config, "architectures": None, "sliding_window": None,
    }
    settings["num_key_value_heads"] = config.get("num_key_value_heads") or config.get("num_attention_heads")
    signature = [config.get(key) for key in ("expert_capacity", "block_size", "delete_token_id", "split_token_id")]
    version = settings.get("llada_version")
    if any(value is not None for value in signature):
        if version not in (None, "2.2") or any(type(value) is not int for value in signature):
            raise ValueError("LLaDA2.2 requires all four integer routing and edit fields")
        version = "2.2"
    if version not in LLADA_VERSIONS:
        raise ValueError("Ambiguous or unsupported LLaDA2 checkpoint. Set llada_version in config.json")
    settings["llada_version"] = version
    if any(config.get(flag) for flag in ("using_split_qkv_in_self_attention", "use_sliding_window", "mlp_bias")):
        raise ValueError("LLaDA2 requires packed QKV, full attention and a bias-free MLP")
    for name in ("use_qkv_bias", "use_bias", "use_qk_norm"):
        if type(settings[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    rope = rotary_parameters(config)
    settings["partial_rotary_factor"] = rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 0.5))
    if rope.get("rope_type", rope.get("type", "default")) != "default":
        raise ValueError("Packed LLaDA2 requires default partial rotary embeddings")
    experts = settings["num_experts"]
    settings["n_routed_experts"] = experts
    shared = settings["num_shared_experts"]
    if shared is not None and (type(shared) is not int or shared < 0):
        raise ValueError("num_shared_experts must be nonnegative")
    settings["n_shared_experts"] = shared or 0
    first = settings["first_k_dense_replace"]
    if type(first) is not int or first < 0:
        raise ValueError("first_k_dense_replace must be nonnegative")
    top_k = settings["num_experts_per_tok"]
    settings["norm_topk_prob"] = top_k > 1 if type(top_k) is int else False
    if version == "2.2":
        capacity, block, delete, split = signature
        vocab = _positive_int(settings.get("vocab_size"), "vocab_size")
        if any(value is None for value in signature) or not (0 <= delete < vocab and 0 <= split < vocab and delete != split):
            raise ValueError("LLaDA2.2 requires block routing and distinct in-vocabulary edit tokens")
        _positive_int(block, "block_size")
    if experts is not None:
        _positive_int(experts, "num_experts")
        _positive_int(top_k, "num_experts_per_tok")
        _positive_int(settings.get("moe_intermediate_size"), "moe_intermediate_size")
        _positive_float(settings["routed_scaling_factor"], "routed_scaling_factor")
        if version == "2.2":
            if not top_k <= capacity <= experts:
                raise ValueError("LLaDA2.2 capacity must contain top-k and fit the expert count")
        else:
            groups = _positive_int(settings["n_group"], "n_group")
            keep = _positive_int(settings["topk_group"], "topk_group")
            if experts % groups or experts // groups < 2 or keep > groups or top_k > keep * (experts // groups):
                raise ValueError("Invalid LLaDA2 group-limited routing geometry")
    return settings


class _LladaAttention(_PackedGroupedAttention):
    is_causal = False


class _LladaExperts(_RoutedMLP):
    router_bias_path = "gate.expert_bias"
    stable_routing = True
    inactive_router_score = -torch.inf

    def route(self, logits, **kwargs):
        if self.config["llada_version"] != "2.2":
            return super().route(logits, **kwargs)
        scores = logits.sigmoid()
        corrected = (scores + self.gate.expert_bias).unflatten(0, (-1, self.config["block_size"]))
        ranking = corrected.amax(dim=1)
        candidates = ranking.argsort(dim=-1, descending=True, stable=True)[..., : self.config["expert_capacity"]]
        permitted = torch.zeros_like(ranking, dtype=torch.bool).scatter_(1, candidates, True)
        selected = corrected.masked_fill(~permitted[:, None, :], -torch.inf).flatten(0, 1)
        selected = selected.argsort(dim=-1, descending=True, stable=True)[..., : self.config["num_experts_per_tok"]]
        weights = scores.gather(1, selected)
        if self.config["norm_topk_prob"]:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.config["routed_scaling_factor"], selected

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        weights, selected = self.route(self.router_logits(tokens))
        result = apply_experts(
            tokens, self.experts, selected, weights, accumulation_dtype=torch.float32, reduction="slots",
        ).to(hidden.dtype).reshape_as(hidden)
        return result if self.shared_experts is None else result + self.shared_experts(hidden)


class _LladaLayer(_Layer):
    attention_class = _LladaAttention
    attention_name = "attention"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        routed = config["num_experts"] is not None and index >= config["first_k_dense_replace"]
        super().__init__(config, index, heads, kv_heads, head_dim, group, mlp_class=_LladaExperts if routed else _MLP)


class _MutableBlockCache:
    def __init__(self, history):
        self.history = history

    def get_seq_length(self):
        return self.history.get_seq_length()

    def update(self, keys, values, layer_idx):
        return self.history.preview(keys, values, layer_idx)


class _LladaRefiner(LLaDA2Generation):
    def __init__(self, model, block_length, page_size, generator, prefix_index):
        self.model = model
        self.config = model.config
        self.device = model.device
        self.random_generator = generator
        self.prefix_index = prefix_index
        self.block_length = block_length
        self.page_size = (page_size + block_length - 1) // block_length * block_length
        self.history = SimpleNamespace(position=0, pages=[])
        self.cache = _BatchCache([self.history], self.page_size, layer_count=self.config["num_hidden_layers"])
        self.mutable_cache = _MutableBlockCache(self.cache)

    def _commit_prefix(self, ids, positions, stop, additive):
        history = self.history
        while history.position < stop:
            offset = history.position
            partial = offset % self.page_size
            end = min(stop, offset + self.page_size - partial)
            complete_page = end % self.page_size == 0
            page_number = offset // self.page_size
            parent = history.pages[page_number - 1] if page_number else None
            edge = page = None
            if complete_page and self.prefix_index is not None:
                # Token sequences with different diffusion block boundaries
                # can build different keys from the same local tokens.
                edge = (self.block_length, *ids[0, end - self.page_size:end].tolist())
                page = self.prefix_index.lookup(parent, edge)
            if page is not None:
                if partial:
                    history.pages[-1] = page
                else:
                    history.pages.append(page)
            else:
                if not partial:
                    history.pages.append(_Page())
                mask = None
                if end - offset > self.block_length:
                    mask = block_visibility(positions[:, :end], self.block_length, start=offset, additive=additive)
                self.model(
                    ids[:, offset:end], position_ids=positions[:, offset:end],
                    attention_mask=mask, cache=self.cache, use_cache=True,
                )
                # Only fully computed blocks and complete pages are shareable.
                if edge is not None and self.prefix_index.reserve(parent):
                    self.prefix_index.publish(parent, edge, history.pages[-1])
            history.position = end

    def block_logits(self, ids, positions, start, *, additive=True):
        self._commit_prefix(ids, positions, start, additive)
        # This block attends to all committed keys and all keys in its own draft.
        return self.model(
            ids[:, start:], position_ids=positions[:, start:], cache=self.mutable_cache, use_cache=True,
        ).logits


class StandaloneLlada2(_StandaloneDecoder, LLaDA2Generation):
    """Standalone inference using the pinned LLaDA2 block generation policy."""

    family = "llada2_moe"
    layer_class = _LladaLayer
    token_embedding_name = "word_embeddings"
    tied_embedding_key = "model.word_embeddings.weight"
    keep_in_fp32 = ("expert_bias",)

    def __init__(self, config):
        super().__init__(_llada_config(config))
        self.rotary_width = _partial_rotary_width(self.config, self.head_dim, 0.5)
        self.routing_block = self.config.get("block_size") if self.config["llada_version"] == "2.2" else 1

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)

    def prepare_embeddings(self, hidden):
        if hidden.shape[1] % self.routing_block:
            raise ValueError("LLaDA2.2 routing requires complete block_size token blocks")
        return hidden

    def full_attention_mask(self, mask, offset, timeline, hidden):
        return prepare_attention_mask(mask, hidden, offset)

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()

    def generation_runner(self, block_length, page_size, generator=None, prefix_index=None):
        _positive_int(page_size, "page_size")
        return _LladaRefiner(self, block_length, page_size, generator, prefix_index)

    def dispatch_refinement(self, ids, budget, options, page_size, prefix_index):
        options = dict(options)
        source = options.pop("generator", None)
        generator = (
            torch.Generator(device=self.device).manual_seed(torch.empty((), dtype=torch.int64).random_().item())
            if source is None else source.clone_state()
        )
        yield from self.generation_steps(
            ids, gen_length=budget, page_size=page_size, generator=generator, prefix_index=prefix_index, **options,
        )

    def continuous_dispatch(self, *, max_batch_size=8, page_size=16, max_prefix_pages=256, generation_kwargs=None):
        return DiffusionDispatch(
            self, max_batch_size=max_batch_size, page_size=page_size,
            max_prefix_pages=max_prefix_pages, generation_kwargs=generation_kwargs,
        )

    def continuous_batcher(self, **kwargs):
        return self.continuous_dispatch(**kwargs)
