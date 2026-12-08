# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Continuous greedy transcription of Parakeet RNN-T and TDT utterances."""

from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass, field
from itertools import islice
from operator import index
from threading import Condition, Lock, Thread, current_thread

import torch


SPEECH_MODEL_TYPES = frozenset({"parakeet_rnnt", "parakeet_tdt"})


@dataclass
class TranscriptionOutput(Mapping):
    """Greedy Parakeet output with token IDs and per-token frame advances."""

    sequences: torch.Tensor
    durations: torch.Tensor
    attentions = None
    hidden_states = None

    def __iter__(self):
        return iter(("sequences", "durations"))

    def __len__(self):
        return 2

    def __getitem__(self, key):
        if isinstance(key, (int, slice)):
            return self.to_tuple()[key]
        if key in ("sequences", "durations"):
            return getattr(self, key)
        raise KeyError(key)

    def to_tuple(self):
        return self.sequences, self.durations


@dataclass
class _Utterance:
    features: torch.Tensor | None
    mask: torch.Tensor | None
    limit: int | None
    start: int
    eos: frozenset
    future: Future = field(default_factory=Future)
    ready: tuple = ()
    encoded: torch.Tensor | None = None
    valid_length: int = 0
    frame: int = 0
    symbols: int = 0
    tokens: list = field(default_factory=list)
    durations: list = field(default_factory=list)
    predictor: tuple | None = None

    def group(self):
        if self.encoded is None:
            return ("encode", self.features.shape, self.features.device, self.features.dtype, self.mask is None)
        return ("decode", self.predictor is None)


class _PredictorCache:
    """Gather request-local LSTM state, preserving it across blank predictions."""

    def __init__(self, states):
        self.is_initialized = states[0] is not None
        if self.is_initialized:
            self.cache, self.hidden_state, self.cell_state = (
                torch.cat([state[i] for state in states], dim=axis) for i, axis in enumerate((0, 1, 1))
            )

    def update(self, output, hidden, cell, mask=None):
        if mask is not None:
            output = torch.where(mask[:, None, None], output, self.cache)
            hidden = torch.where(mask[None, :, None], hidden, self.hidden_state)
            cell = torch.where(mask[None, :, None], cell, self.cell_state)
        self.cache, self.hidden_state, self.cell_state = output, hidden, cell
        self.is_initialized = True

    def row(self, i):
        return self.cache[i:i+1].clone(), self.hidden_state[:, i:i+1].clone(), self.cell_state[:, i:i+1].clone()


class SpeechDispatch:
    """Submit one processor-produced utterance per ID and receive its native transcription result.

    RNN-T and TDT retain a recurrent predictor
    and frame pointer per utterance. Each transducer step emits one greedy symbol.
    """

    def __init__(self, model, *, max_batch_size=8, forward_context=nullcontext, result_factory=TranscriptionOutput):
        self.result_factory = result_factory
        self.forward_context = forward_context
        self.model = model
        self.kind = model.config.model_type
        if self.kind not in SPEECH_MODEL_TYPES or model.training:
            raise ValueError("SpeechDispatch requires an evaluation-mode Parakeet RNNT or TDT head")
        self.device = next(model.encoder.parameters()).device
        self.stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        self.max_batch_size = index(max_batch_size)
        if self.max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        self._pending = OrderedDict()
        self._condition = Condition()
        self._step_lock = Lock()
        self._closed = False

    def submit(self, request_id, inputs=None, **options):
        values = dict(inputs or {})
        if values.keys() & options.keys():
            raise ValueError("Duplicate transcription input")
        values.update(options)
        features = values.pop("input_features", None)
        mask = values.pop("attention_mask", None)
        if not torch.is_tensor(features) or features.ndim != 3 or features.size(0) != 1 or not features.size(1):
            raise ValueError("Submit one nonempty utterance with [1, frames, features] input_features")
        if mask is not None and (not torch.is_tensor(mask) or mask.shape != features.shape[:2]):
            raise ValueError("attention_mask must match the input time axis")
        values.pop("return_dict_in_generate", None)  # Transducer heads always return sequences and durations.
        config = self.model.generation_config
        limit = values.pop("max_new_tokens", config.max_new_tokens)
        if limit is not None and index(limit) < 1:
            raise ValueError("max_new_tokens must be positive")
        start = values.pop("decoder_start_token_id", config.decoder_start_token_id)
        if start is None:
            start = getattr(self.model.config, "blank_token_id", self.model.config.pad_token_id)
        eos = values.pop("eos_token_id", config.eos_token_id)
        if eos is None:
            eos = ()
        elif isinstance(eos, int):
            eos = (eos,)
        if values:
            raise ValueError(f"Unsupported greedy transcription options: {sorted(values)}")
        features = features.detach().clone()
        mask = None if mask is None else mask.detach().clone()
        req = _Utterance(features, mask, limit, start, frozenset(eos))
        devices = {x.device for x in (features, mask) if x is not None and x.is_cuda}
        req.ready = tuple(torch.cuda.current_stream(device).record_event() for device in devices)
        with self._condition:
            if self._closed:
                raise RuntimeError("Speech dispatcher is closed")
            if request_id in self._pending:
                raise ValueError("Request ID is already active")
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

    def _encode(self, group):
        for req in group:
            for event in req.ready:
                torch.cuda.current_stream(event.device).wait_event(event)
            for value in (req.features, req.mask):
                if value is not None and value.is_cuda:
                    value.record_stream(torch.cuda.current_stream(value.device))
        parameter = next(self.model.encoder.parameters())
        features = torch.cat([req.features for req in group]).to(device=parameter.device, dtype=parameter.dtype)
        mask = None if group[0].mask is None else torch.cat([req.mask for req in group]).to(parameter.device)
        out = self.model.get_audio_features(features, attention_mask=mask, output_attention_mask=True)
        lengths = (
            out.attention_mask.sum(-1).tolist() if out.attention_mask is not None
            else [out.pooler_output.size(1)] * len(group)
        )
        for i, req in enumerate(group):
            req.encoded = out.pooler_output[i, :max(lengths[i], 1)].clone()
            req.valid_length = lengths[i]
            req.tokens.append(req.start)
            req.durations.append(0)
            if req.limit is None:
                req.limit = max(1, self.model.max_symbols_per_step * out.pooler_output.size(1) - 1)
            req.features = req.mask = None
            req.ready = ()
        return [None] * len(group)

    def _decode(self, group):
        frames = torch.stack([req.encoded[req.frame] for req in group])[:, None]
        ids = torch.tensor([[req.tokens[-1]] for req in group], device=frames.device)
        cache = _PredictorCache([req.predictor for req in group])
        decoder = self.model.decoder(ids, cache)
        logits = self.model.joint(decoder, frames)[:, 0, 0]
        vocab = self.model.config.vocab_size
        tokens = logits[:, :vocab].argmax(-1).tolist()
        durations = logits[:, vocab:].argmax(-1).tolist() if self.kind == "parakeet_tdt" else None
        outputs = []
        for i, (req, token) in enumerate(zip(group, tokens)):
            blank = token == self.model.config.blank_token_id
            if durations is None:
                req.symbols += 1
                advance = int(blank or req.symbols >= self.model.max_symbols_per_step)
                if advance:
                    req.symbols = 0
            else:
                advance = max(int(blank), durations[i])
            req.frame += advance
            req.tokens.append(token)
            req.durations.append(advance)
            if req.frame >= req.valid_length or len(req.tokens) - 1 >= req.limit or token in req.eos:
                outputs.append(self.result_factory(
                    sequences=ids.new_tensor([req.tokens]), durations=ids.new_tensor([req.durations])
                ))
            else:
                req.predictor = cache.row(i)
                outputs.append(None)
        return outputs

    @torch.inference_mode()
    def step(self):
        """Run one compatible encoder or transducer group and return completion events."""
        with self._step_lock, self.forward_context():
            with self._condition:
                for key in tuple(self._pending):
                    if self._pending[key].future.cancelled():
                        del self._pending[key]
                if not self._pending:
                    return []
                signature = next(iter(self._pending.values())).group()
                matches = ((key, req) for key, req in self._pending.items() if req.group() == signature)
                selected = list(islice(matches, self.max_batch_size))
                for key, _ in selected:
                    self._pending.move_to_end(key)
            requests = [req for _, req in selected]
            try:
                with torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
                    results = self._encode(requests) if signature[0] == "encode" else self._decode(requests)
                    if self.stream is not None and any(result is not None for result in results):
                        self.stream.synchronize()
            except Exception as error:
                results = [error] * len(requests)
            completed = []
            with self._condition:
                for (key, req), result in zip(selected, results):
                    if result is None or self._pending.get(key) is not req:
                        continue
                    del self._pending[key]
                    if req.future.set_running_or_notify_cancel():
                        completed.append((key, req.future, result))
        for _, future, result in completed:
            if isinstance(result, Exception):
                future.set_exception(result)
            else:
                future.set_result(result)
        return [(key, result, True) for key, _, result in completed]


class SpeechBatcher:
    """Drive the transducer scheduler on a worker and return a future per utterance."""

    def __init__(self, dispatcher):
        self.dispatcher = dispatcher
        self._worker = Thread(target=self._run, daemon=True, name="gptqmodel-speech")
        self._worker.start()

    def submit(self, inputs=None, **options):
        return self.dispatcher.submit(object(), inputs, **options)

    def _run(self):
        dispatcher = self.dispatcher
        if dispatcher.stream is not None:
            torch.cuda.set_device(dispatcher.device)
        while True:
            with dispatcher._condition:
                dispatcher._condition.wait_for(lambda: dispatcher._closed or dispatcher._pending)
                if dispatcher._closed:
                    return
            dispatcher.step()

    def close(self):
        self.dispatcher.close()
        if current_thread() is not self._worker:
            self._worker.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
