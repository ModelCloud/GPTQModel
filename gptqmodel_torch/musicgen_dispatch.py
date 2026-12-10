# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Greedy MusicGen codebook decoding on request-owned attention pages."""

from collections import OrderedDict
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass, field
from itertools import islice
from operator import index
from threading import Condition, Lock

import torch

from .dimensions import dispatch_layers_hidden, dispatch_vocab
from .dispatch import _BatchCache, _Page, _PrefixPageIndex
from .encoder_decoder import _CrossAttentionCache, _CrossLayer, _EncoderDecoderCache
from .speech_dispatch import SpeechBatcher


MUSICGEN_MODEL_TYPES = frozenset({"musicgen_decoder", "musicgen_melody_decoder"})


@dataclass
class _AudioRow:
    position: int = 0
    pages: list = field(default_factory=list)


@dataclass
class _Recording:
    ids: torch.Tensor
    pattern: torch.Tensor
    mask: torch.Tensor
    condition: torch.Tensor | None
    condition_mask: torch.Tensor | None
    rows: list
    cross: dict
    pad: int
    guidance: float
    ready: object
    eos: tuple
    finished: torch.Tensor
    output_pad: int
    prefix_keys: tuple
    future: Future = field(default_factory=Future)

    def group(self):
        return (
            self.ids.size(1),
            self.rows[0].position,
            len(self.rows),
            None if self.condition is None else self.condition.shape,
            self.condition_mask is None,
        )


class MusicgenDispatch:
    """Submit one [codebooks, prompt length] audio prompt per request.

    One step evaluates one compatible cohort and selects one token per codebook.
    Completion returns the native [1, codebooks, frames] delayed-pattern reconstruction.
    """

    def __init__(
        self, model, *, max_batch_size=8, page_size=16, max_prefix_pages=256,
        generation_kwargs=None, forward_context=nullcontext,
    ):
        self.config = model.codebook_config if isinstance(model.config, dict) else model.config
        if self.config.model_type not in MUSICGEN_MODEL_TYPES or model.training:
            raise ValueError("MusicgenDispatch requires an evaluation-mode MusicGen decoder")
        self.vocab = dispatch_vocab(model.config)
        self.layers_hidden = dispatch_layers_hidden(model.config)
        self.codebooks = model.config["codebooks"] if isinstance(model.config, dict) else model.config.num_codebooks
        self.model = model
        self.device = model.device
        self.stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        self.forward_context = forward_context
        self.max_batch_size = index(max_batch_size)
        self.page_size = index(page_size)
        if min(self.max_batch_size, self.page_size) < 1:
            raise ValueError("max_batch_size and page_size must be positive")
        max_prefix_pages = index(max_prefix_pages)
        if max_prefix_pages < 0:
            raise ValueError("max_prefix_pages must be nonnegative")
        self._prefix = _PrefixPageIndex(max_prefix_pages)
        self.options = dict(generation_kwargs or {})
        self._pending = OrderedDict()
        self._condition = Condition()
        self._step_lock = Lock()
        self._closed = False

    def submit(self, request_id, input_ids=None, *, max_new_tokens, processor_inputs=None, eos_token_ids=(), **kwargs):
        options = {**self.options, **(processor_inputs or {}), **kwargs}
        config = self.model.generation_config
        books = self.codebooks
        pad = options.pop("decoder_start_token_id", config.decoder_start_token_id)
        pad = self.config.pad_token_id if pad is None else index(pad)
        guidance = options.pop("guidance_scale", config.guidance_scale) or 1.0
        branches = 2 if guidance > 1 else 1
        if options.pop("do_sample", False) or options.pop("num_beams", 1) != 1:
            raise ValueError("MusicgenDispatch supports greedy codebook decoding")
        eos = options.pop("eos_token_id", config.eos_token_id)
        if eos_token_ids:
            eos = eos_token_ids
        eos = () if eos is None else (index(eos),) if isinstance(eos, int) else tuple(map(index, eos))
        output_pad = config.pad_token_id if config.pad_token_id is not None else self.config.pad_token_id
        budget = index(max_new_tokens)
        if input_ids is None:
            input_ids = torch.full((books, 1), pad, device=self.device)
        ids = torch.as_tensor(input_ids, device=self.device)
        if ids.ndim != 2 or ids.size(0) != books or not ids.size(1) or budget < 1:
            raise ValueError("Expected one [num_codebooks, time] prompt and positive max_new_tokens")
        if (
            ids.dtype not in (torch.int32, torch.int64)
            or (ids < 0).any()
            or (ids > self.vocab).any()
        ):
            raise ValueError("Codebook IDs must be valid integer embedding indices")
        ids = ids.detach().clone()
        mask = options.pop("attention_mask", None)
        mask = ids.ne(pad).long() if mask is None else torch.as_tensor(mask, device=self.device).clone()
        if mask.ndim != 2 or mask.size(0) not in (1, books) or mask.size(1) != ids.size(1):
            raise ValueError("attention_mask must cover the prompt for one sample or all codebooks")
        condition = options.pop("encoder_hidden_states", None)
        condition_mask = options.pop("encoder_attention_mask", None)
        if options:
            raise ValueError(f"Unsupported MusicGen generation options: {sorted(options)}")
        if condition is not None:
            condition = condition.detach().to(device=self.device, dtype=self.model.dtype, copy=True)
            if (
                condition.ndim != 3
                or condition.size(0) != branches
                or condition.size(2) != self.config.hidden_size
            ):
                raise ValueError("encoder_hidden_states must contain one sample per guidance branch")
        if condition_mask is not None:
            condition_mask = torch.as_tensor(condition_mask, device=self.device).clone()
            if condition is None or condition_mask.shape != condition.shape[:2]:
                raise ValueError("encoder_attention_mask must match the conditioning sequence")
        ids, pattern = self.model.build_delay_pattern_mask(ids, pad, ids.size(1) + budget)
        prefix_keys = ()
        reusable = ((ids.size(1) - 1) // self.page_size) * self.page_size
        if self._prefix.limit and condition is None and branches == 1 and reusable:
            # Cache the delayed codes and effective padding together. The final
            # prompt column must run to produce a new set of codebook scores.
            steps = tuple((tuple(codes), valid) for codes, valid in zip(
                ids[:, :reusable].T.tolist(), mask[0, :reusable].bool().tolist(), strict=True,
            ))
            prefix_keys = tuple(steps[i : i + self.page_size] for i in range(0, reusable, self.page_size))
        ready = torch.cuda.current_stream(self.device).record_event() if self.stream is not None else None
        req = _Recording(
            ids,
            pattern,
            mask[:1],
            condition,
            condition_mask,
            [_AudioRow() for _ in range(branches)],
            {},
            pad,
            guidance,
            ready,
            eos,
            torch.zeros(books, dtype=torch.bool, device=ids.device),
            output_pad,
            prefix_keys,
        )
        with self._condition:
            if self._closed:
                raise RuntimeError("MusicGen dispatcher is closed")
            if request_id in self._pending:
                raise ValueError("Duplicate request ID")
            self._pending[request_id] = req
            self._condition.notify()
        return req.future

    def cancel(self, request_id):
        with self._condition:
            req = self._pending.pop(request_id, None)
        return req is not None and req.future.cancel()

    def close(self):
        with self._condition:
            self._closed = True
            pending, self._pending = self._pending, OrderedDict()
            self._condition.notify_all()
        for req in pending.values():
            req.future.cancel()

    def _admit_prefix(self, request):
        row = request.rows[0]
        if row.position != 0:
            return
        parent = None
        for codes in request.prefix_keys:
            parent = self._prefix.lookup(parent, codes)
            if parent is None:
                break
            row.pages.append(parent)
            row.position += self.page_size

    def _publish_prefix(self, request, start):
        row = request.rows[0]
        for i in range(start // self.page_size, len(request.prefix_keys)):
            parent = row.pages[i - 1] if i else None
            codes = request.prefix_keys[i]
            if (shared := self._prefix.lookup(parent, codes)) is not None:
                row.pages[i] = shared
            else:
                self._prefix.publish(parent, codes, row.pages[i])

    def _advance(self, requests):
        first = requests[0]
        rows = [row for req in requests for row in req.rows]
        branches = len(first.rows)
        past = rows[0].position
        width = first.ids.size(1) - past
        if first.condition is not None and self.config.model_type == "musicgen_melody_decoder":
            width += first.condition.size(1)
        page_count = (past + width + self.page_size - 1) // self.page_size
        for row in rows:
            row.pages.extend(_Page() for _ in range(page_count - len(row.pages)))
        cross = _CrossAttentionCache()
        for layer in first.cross:
            cross.update(*(torch.cat([req.cross[layer][slot] for req in requests]) for slot in (0, 1)), layer)
            cross.is_updated[layer] = True
        cache = _EncoderDecoderCache(_BatchCache(rows, self.page_size, self.layers_hidden), cross)
        prepared = [
            self.model.prepare_inputs_for_generation(
                req.ids,
                cache=cache,
                next_sequence_length=width if past else None,
                attention_mask=req.mask,
                delay_pattern_mask=req.pattern,
                codebook_guidance=branches == 2,
                encoder_hidden_states=req.condition,
                encoder_attention_mask=req.condition_mask,
            )
            for req in requests
        ]
        kwargs = {
            key: torch.cat([values[key] for values in prepared])
            for key in ("input_ids", "attention_mask", "encoder_hidden_states", "encoder_attention_mask")
            if prepared[0][key] is not None
        }
        result = self.model(**kwargs, cache=cache, use_cache=True, logits_to_keep=1)
        scores = result.logits[:, -1].float().reshape(len(requests), branches, self.codebooks, -1)
        results = []
        for i, req in enumerate(requests):
            if not past:
                for layer, (keys, values) in cross.layers.items():
                    sl = slice(i * branches, (i + 1) * branches)
                    req.cross[layer] = _CrossLayer(keys[sl].clone(), values[sl].clone())
            for row in req.rows:
                row.position += width
            self._publish_prefix(req, past)
            logits = scores[i, 0]
            if branches == 2:
                logits = scores[i, 1] + req.guidance * (logits - scores[i, 1])
            tokens = logits.argmax(-1)
            if req.eos:
                tokens = tokens.masked_fill(req.finished, req.output_pad)
                req.finished |= torch.isin(tokens, tokens.new_tensor(req.eos))
            req.ids = torch.cat((req.ids, tokens[:, None]), dim=1)
            req.mask = torch.nn.functional.pad(req.mask, (0, 1), value=1)
            if req.ids.size(1) == req.pattern.size(1) or (req.eos and bool(req.finished.all())):
                fixed = req.pattern[:, : req.ids.size(1)]
                sequence = torch.where(fixed < 0, req.ids, fixed)
                keep = sequence != req.pad
                frames = int(keep[0].sum())
                if bool((keep.sum(-1) != frames).any()):
                    results.append(ValueError("The completed codebooks have different frame counts"))
                else:
                    results.append(sequence.masked_select(keep).reshape(1, self.codebooks, frames))
            else:
                results.append(None)
        return results

    @torch.inference_mode()
    def step(self):
        with self._step_lock:
            with self._condition:
                for key in [key for key, req in self._pending.items() if req.future.cancelled()]:
                    del self._pending[key]
                if not self._pending:
                    return []
                for req in self._pending.values():
                    self._admit_prefix(req)
                signature = next(iter(self._pending.values())).group()
                group = list(
                    islice(((k, r) for k, r in self._pending.items() if r.group() == signature), self.max_batch_size)
                )
                for key, _ in group:
                    self._pending.move_to_end(key)
            try:
                with (
                    self.forward_context(),
                    torch.cuda.stream(self.stream) if self.stream is not None else nullcontext(),
                ):
                    for _, req in group:
                        if req.ready is not None:
                            self.stream.wait_event(req.ready)
                            for t in (req.ids, req.pattern, req.mask, req.condition, req.condition_mask, req.finished):
                                if t is not None:
                                    t.record_stream(self.stream)
                            req.ready = None
                    results = self._advance([req for _, req in group])
                    if self.stream is not None and any(result is not None for result in results):
                        self.stream.synchronize()
            except Exception as exc:
                results = [exc] * len(group)
            completed = []
            with self._condition:
                for (key, req), result in zip(group, results):
                    if result is not None and self._pending.get(key) is req:
                        del self._pending[key]
                        if req.future.set_running_or_notify_cancel():
                            completed.append((key, req.future, result))
        for _, future, result in completed:
            if isinstance(result, Exception):
                future.set_exception(result)
            else:
                future.set_result(result)
        return [(key, result, True) for key, _, result in completed]


class MusicgenBatcher(SpeechBatcher):
    """Drive the codebook scheduler on the shared speech worker."""

    def submit(self, input_ids=None, **kwargs):
        return self.dispatcher.submit(object(), input_ids, **kwargs)
