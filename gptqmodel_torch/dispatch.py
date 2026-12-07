# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Step-driven greedy decoding for native causal attention with paged KV storage."""

from collections import OrderedDict, deque
from contextlib import nullcontext
from dataclasses import dataclass, field
from operator import index
from threading import Lock

import torch


class _Page:
    def __init__(self):
        self.layers = {}
        self.indexed = False
        self.children = 0


@dataclass
class _Request:
    tokens: list[int]
    remaining: int
    eos: frozenset
    pages: list = field(default_factory=list)
    position: int = 0


class _BatchCache:
    """Gather each sequence's pages into a masked attention operand for this step."""

    def __init__(self, requests, page_size):
        self.requests = requests
        self.page_size = page_size

    def update(self, key, value, layer_idx):
        lengths = [req.position + 1 for req in self.requests]

        def gather(tensor, slot):
            batch, heads, _, width = tensor.shape
            output = tensor.new_zeros(batch, heads, max(lengths), width)
            for row, req in enumerate(self.requests):
                page = req.pages[-1]
                key = (layer_idx, slot)
                if key not in page.layers:
                    page.layers[key] = tensor.new_empty(heads, self.page_size, width)
                page.layers[key][:, req.position % self.page_size].copy_(tensor[row, :, 0])
                for page_index, stored in enumerate(req.pages):
                    start = page_index * self.page_size
                    count = min(lengths[row] - start, self.page_size)
                    output[row, :, start : start + count].copy_(stored.layers[key][:, :count])
            return output

        return gather(key, 0), gather(value, 1)


class ContinuousDispatch:
    """Submit token IDs and call step() once per batched prefill/decode iteration.

    Each step returns (request_id, token_id, finished) for rows producing output.
    The caller owns the loop and may submit or cancel between steps. Use one
    instance per immutable model. Prefix pages are private to that instance.
    """

    def __init__(
        self, forward, *, device, dtype, vocab_size=None, page_size=16, max_batch_size=8, max_prefix_pages=256
    ):
        if page_size < 1 or max_batch_size < 1 or max_prefix_pages < 0:
            raise ValueError("invalid page size, batch size or prefix cache capacity")
        self.forward = forward
        self.device = torch.device(device)
        self.dtype = dtype
        self.vocab_size = vocab_size
        self.stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        self.page_size = page_size
        self.max_batch_size = max_batch_size
        self.max_prefix_pages = max_prefix_pages
        self._prefix = OrderedDict()
        self._waiting = deque()
        self._active = {}
        self._ids = set()
        self._lock = Lock()

    def submit(self, request_id, input_ids, *, max_new_tokens, eos_token_ids=()):
        tokens = [index(token) for token in input_ids]
        max_new_tokens = index(max_new_tokens)
        if not tokens or max_new_tokens < 1:
            raise ValueError("a nonempty prompt and positive max_new_tokens are required")
        if self.vocab_size is not None and any(t < 0 or t >= self.vocab_size for t in tokens):
            raise ValueError("prompt token ID outside model vocabulary")
        with self._lock:
            if request_id in self._ids:
                raise ValueError("duplicate request ID")
            self._waiting.append((request_id, _Request(tokens, max_new_tokens, frozenset(eos_token_ids))))
            self._ids.add(request_id)

    def cancel(self, request_id):
        with self._lock:
            if request_id not in self._ids:
                return False
            self._ids.remove(request_id)
            if self._active.pop(request_id, None) is None:
                self._waiting = deque(item for item in self._waiting if item[0] != request_id)
            return True

    def _admit(self):
        while self._waiting and len(self._active) < self.max_batch_size:
            ident, req = self._waiting.popleft()
            self._active[ident] = req
            # Replay the final prompt token to produce its next-token logits.
            parent = None
            while req.position + self.page_size < len(req.tokens):
                chunk = tuple(req.tokens[req.position : req.position + self.page_size])
                page = self._prefix.get((parent, chunk))
                if page is None:
                    break
                self._prefix.move_to_end((parent, chunk))
                req.pages.append(page)
                req.position += self.page_size
                parent = page

    @torch.no_grad()
    def step(self):
        with self._lock:
            self._admit()
            if not self._active:
                return []
            try:
                stream = torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
                with stream:
                    return self._advance()
            except BaseException:
                # A layer may already have appended KV. Drop affected requests
                # while retaining completed immutable pages and queued requests.
                self._ids.difference_update(self._active)
                self._active.clear()
                raise

    def _advance(self):
        requests = list(self._active.values())
        device = self.device
        positions = [r.position for r in requests]
        ids = torch.tensor([[r.tokens[r.position]] for r in requests], device=device)
        pos = torch.tensor(positions, device=device)[:, None]
        valid = torch.arange(max(positions) + 1, device=device) <= pos
        mask = torch.zeros(valid.shape, device=device, dtype=self.dtype)
        mask.masked_fill_(~valid, torch.finfo(mask.dtype).min)
        for req in requests:
            if req.position % self.page_size == 0:
                req.pages.append(_Page())
        logits = self.forward(
            input_ids=ids,
            position_ids=pos,
            attention_mask=mask[:, None, None, :],
            cache=_BatchCache(requests, self.page_size),
            use_cache=True,
        ).logits
        choices = logits[:, -1].argmax(-1).tolist()
        output = []
        for (ident, req), token in zip(list(self._active.items()), choices):
            req.position += 1
            if self.max_prefix_pages and req.position % self.page_size == 0:
                self._publish_page(req)
            if req.position == len(req.tokens):
                req.tokens.append(token)
                req.remaining -= 1
                done = not req.remaining or token in req.eos
                output.append((ident, token, done))
                if done:
                    del self._active[ident]
                    self._ids.remove(ident)
        return output

    def _publish_page(self, req):
        parent = req.pages[-2] if len(req.pages) > 1 else None
        if parent is not None and not parent.indexed:
            return
        key = parent, tuple(req.tokens[req.position - self.page_size : req.position])
        if key in self._prefix:
            req.pages[-1] = self._prefix[key]
            self._prefix.move_to_end(key)
            return
        if len(self._prefix) == self.max_prefix_pages:
            # Evict the least recently used leaf. Active sequences keep their
            # references. Never evict an ancestor of the page being published.
            victim = next(
                (edge for edge, page in self._prefix.items() if page.children == 0 and page is not parent), None
            )
            if victim is None:
                return
            self._prefix.pop(victim).indexed = False
            if victim[0] is not None:
                victim[0].children -= 1
        page = req.pages[-1]
        self._prefix[key] = page
        page.indexed = True
        if parent is not None:
            parent.children += 1


class ContinuousBatcher:
    """Drive a dispatcher on one worker thread and return a future for each prompt."""

    def __init__(self, dispatcher):
        from threading import Condition, Thread

        self.dispatcher = dispatcher
        self._condition = Condition()
        self._pending = deque()
        self._closed = False
        self._worker = Thread(target=self._run, name="gptqmodel-decode", daemon=True)
        self._worker.start()

    def submit(self, input_ids, *, max_new_tokens, eos_token_ids=()):
        from concurrent.futures import Future

        future = Future()
        request = (future, tuple(input_ids), max_new_tokens, tuple(eos_token_ids))
        with self._condition:
            if self._closed:
                raise RuntimeError("continuous batcher is closed")
            self._pending.append(request)
            self._condition.notify()
        return future

    def _run(self):
        from concurrent.futures import InvalidStateError

        active = {}
        while True:
            with self._condition:
                self._condition.wait_for(lambda: active or self._pending or self._closed)
                pending, self._pending = self._pending, deque()
                closed = self._closed
            if closed:
                for future in active:
                    self.dispatcher.cancel(future)
                    future.cancel()
                for future, *_ in pending:
                    future.cancel()
                self.dispatcher = None
                return
            for future, tokens, budget, eos in pending:
                if future.cancelled():
                    continue
                try:
                    self.dispatcher.submit(future, tokens, max_new_tokens=budget, eos_token_ids=eos)
                    active[future] = []
                except Exception as error:
                    try:
                        future.set_exception(error)
                    except InvalidStateError:
                        pass  # The submitting thread cancelled during validation.
            for future in list(active):
                if future.cancelled():
                    self.dispatcher.cancel(future)
                    del active[future]
            try:
                results = self.dispatcher.step()
            except Exception as error:
                for future in active:
                    self.dispatcher.cancel(future)
                    try:
                        future.set_exception(error)
                    except InvalidStateError:
                        pass
                active.clear()
                continue
            for future, token, finished in results:
                active[future].append(token)
                if finished:
                    tokens = active.pop(future)
                    try:
                        future.set_result(tokens)
                    except InvalidStateError:
                        pass  # Cancellation raced the final decode.

    def close(self):
        from threading import current_thread

        with self._condition:
            self._closed = True
            self._condition.notify()
        if current_thread() is not self._worker:
            self._worker.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
