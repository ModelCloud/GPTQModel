# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dispatch finalized tokens from native text diffusion samplers."""

from collections import OrderedDict, deque
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from operator import index
from threading import Lock

import torch

from .dispatch import (
    _BatchCache,
    _Page,
    _PrefixPageIndex,
    _publish_prefix_page,
    _trim_window_pages,
)
from .dispatch import (
    _Request as _PageRequest,
)


def _config_value(config, name, default=None):
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def supports_diffusion_dispatch(model):
    family = _config_value(getattr(model, "config", None), "model_type", "").lower()
    if family == "diffusion_gemma":
        return callable(getattr(model, "_generate_canvases", None)) or callable(getattr(model, "_denoising_step", None))
    if family == "nemotron_labs_diffusion":
        return callable(getattr(model, "_generate_blocks", None))
    if family == "dream":
        return callable(getattr(model, "diffusion_generate", None))
    return family == "llada2_moe" and callable(getattr(model, "generate", None))


@dataclass(eq=False)
class _Request:
    ident: object
    tokens: tuple
    budget: int
    eos: frozenset
    processor_inputs: dict | None = None
    processor_ready: torch.cuda.Event | None = None
    produced: int = 0


class _EncoderLayerKV:
    """Grow full-attention storage in pages, or retain a bounded sliding tail."""

    def __init__(self, window, max_length, page_size):
        self.window = window
        self.max_length = max_length
        self.page_size = page_size
        self.seen = self.length = 0
        self._keys = self._values = None

    @property
    def keys(self):
        return None if self._keys is None else self._keys[:, :, : self.length]

    @property
    def values(self):
        return None if self._values is None else self._values[:, :, : self.length]

    def append(self, keys, values):
        total = self.length + keys.size(2)
        self.seen += keys.size(2)
        if self.window is not None:
            if self.length:
                keys = torch.cat((self.keys, keys), dim=2)
                values = torch.cat((self.values, values), dim=2)
            self.length = min(total, self.window - 1)
            # Clone the tail so a long prefill backing tensor is released.
            self._keys = keys[:, :, total - self.length :].clone()
            self._values = values[:, :, total - self.length :].clone()
            return keys, values

        if self._keys is None or self._keys.size(2) < total:
            old_capacity = self._keys.size(2) if self._keys is not None else 0
            capacity = min(
                self.max_length, max(old_capacity * 2, (total + self.page_size - 1) // self.page_size * self.page_size)
            )

            def grow(source, previous):
                buf = source.new_empty((*source.shape[:2], capacity, source.size(-1)))
                if previous is not None:
                    buf[:, :, : self.length].copy_(previous)
                return buf

            self._keys = grow(keys, self.keys)
            self._values = grow(values, self.values)
        self._keys[:, :, self.length : total].copy_(keys)
        self._values[:, :, self.length : total].copy_(values)
        self.length = total
        return self.keys, self.values


class BlockDiffusionCache:
    """Committed encoder KV. Mutable canvas keys never enter these per-layer stores."""

    is_compileable = False

    def __init__(self, config, max_length, page_size, *, full_cache=False):
        self.is_full_block_cache = full_cache
        kinds = _config_value(config, "layer_types")
        if full_cache:
            kinds = ["full_attention"] * _config_value(config, "num_hidden_layers")
        self.layers = [
            _EncoderLayerKV(_config_value(config, "sliding_window") if kind == "sliding_attention" else None, max_length, page_size)
            for kind in kinds
        ]

    def get_seq_length(self, layer_idx=0):
        return self.layers[layer_idx].seen

    get_query_offset = get_seq_length

    def get_mask_sizes(self, query_length, layer_idx=0):
        layer = self.layers[layer_idx]
        return layer.length + query_length, layer.seen - layer.length

    def update(self, key_states, value_states, layer_idx, **kwargs):
        return self.layers[layer_idx].append(key_states, value_states)


def _clone_page(source):
    page = _Page()
    page.layers = {key: tensor.clone() for key, tensor in source.layers.items()}
    return page


def _clone_prompt_tail(pages, windows, length, page_size):
    pages = list(pages)
    windows = {layer: entries.copy() for layer, entries in windows.items()}
    if length % page_size:
        # The last physical page will grow when the first canvas is committed.
        tail = length // page_size
        pages[tail] = _clone_page(pages[tail])
        for entries in windows.values():
            if tail in entries:
                entries[tail] = _clone_page(entries[tail])
    return pages, windows


class _GemmaFullPromptIndex:
    """Bound exact prefill snapshots by their number of physical pages."""

    def __init__(self, limit):
        self.limit = limit
        self.page_count = 0
        self.entries = OrderedDict()

    def lookup(self, key):
        match = self.entries.get(key)
        if match is not None:
            self.entries.move_to_end(key)
            return match[1]
        return None

    def publish(self, key, rows, page_size):
        count = sum(len(row.pages) for row in rows)
        if count > self.limit or key in self.entries:
            return
        while self.page_count + count > self.limit:
            _, (removed, _) = self.entries.popitem(last=False)
            self.page_count -= removed
        layouts = tuple(_clone_prompt_tail(row.pages, row.window_pages, row.position, page_size) for row in rows)
        self.entries[key] = count, layouts
        self.page_count += count


class _GemmaPagedHistory:
    """Causal encoder pages with an optional shared text-prefix index."""

    def __init__(self, text_config, ids, page_size, prefix):
        windows = tuple(
            text_config["sliding_window"] if kind == "sliding_attention" else None
            for kind in text_config["layer_types"]
        )
        self.page_size = page_size
        self.prefix = prefix
        self.windows = windows
        prompts = ids.tolist() if prefix is not None else [[] for _ in ids]
        self.rows = [_PageRequest(tokens, 0, frozenset()) for tokens in prompts]
        self.cache = _BatchCache(self.rows, page_size, len(windows), layer_windows=windows)
        self.exact = isinstance(prefix, _GemmaFullPromptIndex)
        self.prompt_key = tuple(map(tuple, prompts)) if self.exact else None
        if self.exact:
            layouts = self.prefix.lookup(self.prompt_key)
            if layouts is not None:
                for row, (pages, windows) in zip(self.rows, layouts, strict=True):
                    row.position = ids.size(1)
                    row.pages, row.window_pages = _clone_prompt_tail(pages, windows, row.position, self.page_size)
        elif self.prefix is not None:
            self._restore_prompts()

    def _matching_pages(self, tokens):
        pages = []
        parent = None
        for start in range(0, len(tokens) - self.page_size + 1, self.page_size):
            edge = tuple(tokens[start : start + self.page_size])
            page = self.prefix.lookup(parent, edge)
            if page is None:
                break
            pages.append(page)
            parent = page
        return pages

    def _restore_prompts(self):
        matches = [self._matching_pages(row.tokens) for row in self.rows]
        # The mixed-window mask is shared across a cohort. Restore the depth
        # that every row can reuse and preserve one physical query offset.
        common = min(map(len, matches))
        for row, pages in zip(self.rows, matches, strict=True):
            row.pages = pages[:common]
            for i, page in enumerate(row.pages):
                for layer, payload in page.window_payloads.items():
                    row.window_pages.setdefault(layer, {})[i] = payload
            row.position = common * self.page_size
            _trim_window_pages(row, self.windows, self.page_size)

    def commit(self, model, ids, media, *, prompt):
        start = self.cache.get_seq_length()
        pending = ids[:, start:] if prompt else ids
        if not pending.size(1):
            return
        end = start + pending.size(1)
        page_count = (end + self.page_size - 1) // self.page_size
        for row in self.rows:
            row.pages.extend(_Page() for _ in range(page_count - len(row.pages)))
        model.encode(pending, self.cache, **media)
        for row in self.rows:
            row.position = end
            if prompt and self.prefix is not None and not self.exact:
                for position in range(start + self.page_size, end + 1, self.page_size):
                    _publish_prefix_page(self.prefix, row, self.page_size, position)
            _trim_window_pages(row, self.windows, self.page_size)
        if prompt and self.exact:
            self.prefix.publish(self.prompt_key, self.rows, self.page_size)


def gemma_encoder_masks(text_config, cache, position, query_length, dtype, vision_groups=None):
    masks = {}
    device = position.device
    for layer, kind in enumerate(_config_value(text_config, "layer_types")):
        if kind in masks:
            continue
        length, offset = cache.get_mask_sizes(query_length, layer)
        keys = torch.arange(offset, offset + length, device=device)
        query = position[..., None]
        valid = keys <= query
        if kind == "sliding_attention":
            valid = valid & (keys > query - _config_value(text_config, "sliding_window"))
        if vision_groups is not None:
            left = vision_groups[:, offset : offset + length]
            right = vision_groups[:, -query_length:]
            valid = valid | ((right[..., None] >= 0) & (right[..., None] == left[:, None, :]))
        bias = torch.zeros(valid.shape, dtype=dtype, device=device)
        masks[kind] = bias.masked_fill_(~valid, torch.finfo(dtype).min)[:, None]
    return masks


def _gemma_canvases(model, ids, budget, _eos, options, page_size, prefix_index):
    """Yield between encoder and denoiser passes, and expose only accepted complete canvases."""

    native = getattr(model, "_generate_canvases", None)
    if native is not None:
        yield from native(ids, budget, options, page_size, prefix_index)
        return
    batch, prompt_length = ids.shape
    width = model.config.canvas_length
    device = ids.device
    opts = dict(options)
    config, kwargs = model._prepare_generation_config(
        opts.pop("generation_config", None), max_new_tokens=budget, **opts
    )
    # A cohort owns this cache. The encoder appends immutable prompt/committed canvas keys.
    # Each denoiser pass reads those keys and computes fresh bidirectional keys for the draft.
    text_config = model.config.get_text_config(decoder=True)
    cache = BlockDiffusionCache(text_config, prompt_length + budget, page_size)
    sampler = model._prepare_sampler(config)
    processor = model._prepare_logits_processor(config)
    adaptive_stop = model._prepare_diffusion_stopping_criteria(config)
    mask = torch.ones_like(ids, dtype=torch.bool)
    query_mask = torch.nn.functional.pad(mask, (0, width), value=True)
    position = torch.arange(prompt_length, device=device, dtype=torch.int32)[None]
    next_position = torch.arange(prompt_length, prompt_length + width, device=device, dtype=torch.int32)[None]
    length = prompt_length
    for start in range(0, budget, width):
        tokens = ids if start == 0 else ids[:, -width:]
        enc_mask = gemma_encoder_masks(text_config, cache, position, tokens.size(1), model.dtype)

        cache = model.model.encoder(
            input_ids=tokens, attention_mask=enc_mask, cache=cache, position_ids=position, **kwargs
        ).cache
        yield None
        draft, signal, dec_mask, stable = model._prepare_denoiser_inputs(
            query_mask, cache, sampler, adaptive_stop, batch, device, kwargs
        )
        best = draft
        for step in range(config.max_denoising_steps, 0, -1):
            draft, best, signal, stable = model._denoising_step(
                model.forward,
                draft,
                best,
                ids,
                next_position,
                signal,
                dec_mask,
                cache,
                stable,
                step,
                sampler,
                processor,
                adaptive_stop,
                **kwargs,
            )
            if step == 1 or stable.all():
                break
            yield None
        ids = torch.cat((ids, best), dim=1)
        yield best[:, : budget - start]
        length, query_mask, mask, position, next_position = model._prepare_kwargs_for_next_canvas(
            mask, query_mask, next_position, width, length
        )


def _nemotron_blocks(model, ids, budget, eos, options, page_size):
    opts = dict(options)
    if "block_length" not in opts:
        # The native sampler requires a whole number of blocks. Choose a divisor
        # of the requested budget when the caller did not specify a width.
        from math import gcd
        opts["block_length"] = gcd(budget, _config_value(model.config, "block_size", 32))
    if isinstance(model.config, dict):
        yield from model._generate_blocks(ids, max_new_tokens=budget, page_size=page_size, eos_token_ids=eos, **opts)
        return
    if len(eos) == 1:
        opts["eos_token_id"] = next(iter(eos))
    cache = BlockDiffusionCache(model.config, ids.size(1) + budget, page_size, full_cache=True)
    yield from model._generate_blocks(ids, max_new_tokens=budget, initial_cache=cache, **opts)


def _native_refinement(model, ids, budget, eos, options, page_size, prefix_index):
    """Dream refines a bidirectional sequence; LLaDA2 uses its checkpoint's version-specific edit loop."""
    if _config_value(model.config, "model_type").lower() == "dream":
        if (refine := getattr(model, "dispatch_refinement", None)) is not None:
            yield from refine(ids, budget, options)
            return
        output = model.diffusion_generate(ids, max_new_tokens=budget, **options)
        sequences = getattr(output, "sequences", output)
        yield sequences[:, ids.size(1) :]
        return
    options = dict(options)
    # All versions expose the same public entry point, but preview returns the prompt as well.
    options["eos_id"] = next(iter(eos)) if len(eos) == 1 else None
    options["eos_early_stop"] = False
    mask_id = _config_value(model.config, "mask_token_id")
    if mask_id is not None:
        options.setdefault("mask_id", mask_id)
    refine = getattr(model, "dispatch_refinement", None)
    steps = (
        (model.generate(ids, gen_length=budget, **options),)
        if refine is None else refine(ids, budget, options, page_size, prefix_index)
    )
    for output in steps:
        if output is not None and _config_value(model.config, "llada_version") == "2.0-mini-preview":
            output = output[:, ids.size(1) :]
        yield output


class DiffusionDispatch:
    """Token-event dispatcher for DiffusionGemma, Dream and LLaDA2 text generation.

    Submit equal-length prompts with the same budget and EOS set to batch compatible native
    samplers. LLaDA2's native edit loop accepts one prompt. Gemma advances one encoder or
    denoising pass per cohort per step. Standalone Dream advances one refinement pass
    per cohort and emits its completed canvas. Integrated Dream and LLaDA2 finish the
    native refinement loop before emitting tokens. Each emitted tuple is (request_id, token_id, finished).
    """

    def __init__(
        self, model, *, max_batch_size=8, page_size=16, max_prefix_pages=0,
        generation_kwargs=None, forward_context=nullcontext,
    ):
        if not supports_diffusion_dispatch(model):
            raise ValueError("model does not expose a supported native diffusion sampler")
        self.max_batch_size = index(max_batch_size)
        if self.max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        self.page_size = index(page_size)
        if self.page_size < 1:
            raise ValueError("page_size must be positive")
        max_prefix_pages = index(max_prefix_pages)
        if max_prefix_pages < 0:
            raise ValueError("max_prefix_pages must be nonnegative")
        self.forward_context = forward_context
        self.model = model
        self.device = torch.device(model.device)
        self.stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        self.family = _config_value(model.config, "model_type").lower()
        # Reduced-precision CUDA projections may round differently with a
        # shorter suffix or a different number and ordering of expert rows.
        exact_prefill = (
            self.family == "diffusion_gemma" and self.device.type == "cuda"
            and callable(getattr(model, "_generate_canvases", None))
            and model.dtype in (torch.float16, torch.bfloat16)
        )
        prefix_type = _GemmaFullPromptIndex if exact_prefill else _PrefixPageIndex
        self._prefix = prefix_type(max_prefix_pages) if max_prefix_pages else None
        text_config = _config_value(model.config, "text_config") if self.family == "diffusion_gemma" else model.config
        self.vocab_size = _config_value(text_config, "vocab_size")
        self.options = dict(generation_kwargs or {})
        self.processor_fields = getattr(model, "diffusion_processor_inputs", frozenset())
        if self.processor_fields.intersection(self.options):
            raise ValueError("Supply diffusion media tensors through request processor_inputs")
        self._waiting = deque()
        self._requests = {}
        self._cohorts = []
        self._lock = Lock()

    def submit(self, request_id, input_ids, *, max_new_tokens, eos_token_ids=(), processor_inputs=None):
        if processor_inputs is not None:
            if not isinstance(processor_inputs, Mapping):
                raise TypeError("Diffusion processor_inputs must be a mapping")
            if unknown := processor_inputs.keys() - self.processor_fields:
                raise ValueError(f"Unsupported diffusion processor inputs: {sorted(unknown)}")
            if any(not isinstance(value, torch.Tensor) for value in processor_inputs.values()):
                raise ValueError("Diffusion processor inputs must be prepared tensors")
        tokens = tuple(map(index, input_ids))
        budget = index(max_new_tokens)
        eos = frozenset(map(index, eos_token_ids))
        if self.family == "nemotron_labs_diffusion" and not eos:
            configured = self.options.get("eos_token_id", _config_value(self.model.config, "eos_token_id"))
            if configured is not None:
                eos = frozenset([configured] if isinstance(configured, int) else configured)
        if not tokens or budget < 1:
            raise ValueError("a nonempty prompt and positive max_new_tokens are required")
        if any(not 0 <= token < self.vocab_size for token in (*tokens, *eos)):
            raise ValueError("token ID outside model vocabulary")
        with self._lock:
            if request_id in self._requests:
                raise ValueError("duplicate request ID")
            ready = None
            if processor_inputs:
                processor_inputs = {
                    key: tensor.detach().to(self.device, copy=True) for key, tensor in processor_inputs.items()
                }
                if self.stream is not None:
                    ready = torch.cuda.current_stream(self.device).record_event()
            req = _Request(request_id, tokens, budget, eos, processor_inputs, ready)
            self._requests[request_id] = req
            self._waiting.append(req)

    def cancel(self, request_id):
        with self._lock:
            request = self._requests.pop(request_id, None)
            if request is None:
                return False
            self._waiting = deque(row for row in self._waiting if row is not request)
            self._prune()
            return True

    def _live(self, row):
        return self._requests.get(row.ident) is row

    def _prune(self):
        for rows, iterator in self._cohorts[:]:
            if not any(map(self._live, rows)):
                iterator.close()
                self._cohorts.remove((rows, iterator))

    def _admit(self):
        room = self.max_batch_size - sum(len(rows) for rows, _ in self._cohorts)
        while self._waiting and room:
            first = self._waiting.popleft()
            rows = [first]
            if self.family != "llada2_moe" and not first.processor_inputs:
                for other in list(self._waiting):
                    if len(rows) == room:
                        break
                    if not other.processor_inputs and (len(other.tokens), other.budget, other.eos) == (len(first.tokens), first.budget, first.eos):
                        rows.append(other)
                        self._waiting.remove(other)
            ids = torch.tensor([r.tokens for r in rows], device=self.device)
            options = self.options
            if first.processor_inputs:
                if first.processor_ready is not None:
                    self.stream.wait_event(first.processor_ready)
                    for tensor in first.processor_inputs.values():
                        tensor.record_stream(self.stream)
                options = options | first.processor_inputs
            arguments = (self.model, ids, first.budget, first.eos, options, self.page_size)
            if self.family == "diffusion_gemma":
                steps = _gemma_canvases(*arguments, self._prefix)
            elif self.family == "nemotron_labs_diffusion":
                steps = _nemotron_blocks(*arguments)
            else:
                steps = _native_refinement(*arguments, self._prefix)
            self._cohorts.append((rows, steps))
            room -= len(rows)

    @torch.inference_mode()
    def step(self):
        stream_scope = torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        with self._lock, self.forward_context(), stream_scope:
            try:
                self._admit()
                events = []
                for rows, sampler in self._cohorts:
                    block = next(sampler)
                    if block is None:
                        continue
                    for row, values in zip(rows, block.tolist(), strict=True):
                        if not self._live(row):
                            continue
                        for i, token in enumerate(values):
                            row.produced += 1
                            final_native_token = self.family not in {"diffusion_gemma", "nemotron_labs_diffusion"} and i == len(values) - 1
                            done = row.produced == row.budget or token in row.eos or final_native_token
                            events.append((row.ident, token, done))
                            if done:
                                del self._requests[row.ident]
                                break
                self._prune()
                return events
            except Exception:
                for _, sampler in self._cohorts:
                    sampler.close()
                self._cohorts.clear()
                self._waiting.clear()
                self._requests.clear()
                raise
