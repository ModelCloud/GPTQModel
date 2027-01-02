# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Step-driven greedy decoding for native causal attention with paged KV storage."""

from collections import OrderedDict, defaultdict, deque
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from operator import index
from threading import Lock
from weakref import WeakSet

import torch

from .compressed_cache import CompressedCacheMixin
from .kv_policy import KVCacheConfig, RadixConfig, dispatch_batch_size
from .paged_kv import CacheStats, PageCodec, SealedRows, paged_attn, read_rows


DEFAULT_PREFIX_STATE_BYTES = 1 << 30


def _state_storage_bytes(snapshot):
    return sum(tensor.untyped_storage().nbytes() for tensor in snapshot.values())


class _Page:
    def __init__(self):
        self.layers = {}
        self.sequence_state = {}
        self.indexed = False
        self.children = 0
        self.prefix_parent = None
        self.snapshot_bytes = 0


class _PrefixPageIndex(OrderedDict):
    """Keep immutable KV spans under a shared page and snapshot budget."""

    def __init__(self, limit, state_limit=DEFAULT_PREFIX_STATE_BYTES):
        super().__init__()
        if type(state_limit) is not int or state_limit < 0:
            raise ValueError("max_prefix_state_bytes must be a nonnegative integer")
        self.limit = limit
        self.state_limit = state_limit
        self.state_bytes = 0
        self.evictions = 0
        self.branches = defaultdict(dict)

    def partial(self, parent, tokens, page_size):
        """Find the longest common leading span under one radix parent."""
        if not tokens:
            return None, 0
        best, count = None, 0
        for edge, page in self.branches.get((parent, tokens[0]), {}).items():
            if page.sequence_state or not page.layers or not all(
                isinstance(t, torch.Tensor) and t.ndim == 3 for t in page.layers.values()
            ):
                continue
            length = 0
            for a, b in zip(tokens, edge):
                if a != b:
                    break
                length += 1
            if length > count:
                best, count = edge, length
                if length == len(tokens):
                    break
        if best is None:
            return None, 0
        page = self.lookup(parent, best)
        return _copy_span(page, count, page_size), count

    def lookup(self, parent, tokens):
        edge = parent, tokens
        page = self.get(edge)
        if page is not None:
            self.move_to_end(edge)
        return page

    def _reserve(self, parent, size):
        if not self.limit or size > self.state_limit or (parent is not None and not parent.indexed):
            return False
        if len(self) < self.limit and self.state_bytes + size <= self.state_limit:
            return True
        # This lineage must stay indexed. Check feasibility before removing
        # any unrelated leaves if the new snapshot would not fit at all.
        ancestor, required_pages, required_bytes = parent, 1, size
        while ancestor is not None:
            required_pages += 1
            required_bytes += ancestor.snapshot_bytes
            ancestor = ancestor.prefix_parent
        if required_pages > self.limit or required_bytes > self.state_limit:
            return False
        while len(self) >= self.limit or self.state_bytes + size > self.state_limit:
            victim = next(edge for edge, page in self.items() if page.children == 0 and page is not parent)
            self._evict(victim)
        return True

    def _evict(self, victim):
        # Requests retain references to KV and independent copies of the
        # state dictionary after the index drops its snapshot.
        evicted = self.pop(victim)
        self.evictions += 1
        parent, tokens = victim
        branch = self.branches[parent, tokens[0]]
        del branch[tokens]
        if not branch:
            del self.branches[parent, tokens[0]]
        evicted.indexed = False
        evicted.prefix_parent = None
        self.state_bytes -= evicted.snapshot_bytes
        evicted.snapshot_bytes = 0
        evicted.sequence_state.clear()
        if hasattr(evicted, "window_payloads"):
            evicted.window_payloads.clear()
        if victim[0] is not None:
            victim[0].children -= 1

    def publish(self, parent, tokens, page, *, sequence_state=None, window_payloads=None):
        snapshot = page.sequence_state if sequence_state is None else sequence_state
        size = _state_storage_bytes(snapshot)
        if not self._reserve(parent, size):
            return False
        if sequence_state is not None:
            page.sequence_state = snapshot.copy()
        if window_payloads is not None:
            page.window_payloads = window_payloads
        self[parent, tokens] = page
        self.branches[parent, tokens[0]][tokens] = page
        page.indexed = True
        page.prefix_parent = parent
        page.snapshot_bytes = size
        self.state_bytes += size
        if parent is not None:
            parent.children += 1
        return True


def _copy_span(source, count, capacity):
    page = _Page()
    for name, tensor in source.layers.items():
        target = tensor.new_empty(tensor.size(0), capacity, tensor.size(2))
        target[:, :count].copy_(tensor[:, :count])
        page.layers[name] = target
    return page


def _clone_page(source):
    page = _Page()
    page.layers = {key: tensor.clone() for key, tensor in source.layers.items()}
    return page


def _clone_prompt_tail(pages, windows, length, page_size):
    pages = list(pages)
    windows = {layer: entries.copy() for layer, entries in windows.items()}
    if length % page_size:
        # The last physical page will grow when the first block is committed.
        tail = length // page_size
        pages[tail] = _clone_page(pages[tail])
        for entries in windows.values():
            if tail in entries:
                entries[tail] = _clone_page(entries[tail])
    return pages, windows


@dataclass
class _ExactPrefillSnapshot:
    page_count: int
    state_bytes: int
    length: int
    layouts: tuple
    seed_logits: torch.Tensor | None


class _ExactPrefillIndex:
    """Bound exact prefill snapshots by physical pages and recurrent state bytes."""

    def __init__(self, limit, state_limit=DEFAULT_PREFIX_STATE_BYTES):
        self.limit = limit
        self.state_limit = state_limit
        self.page_count = 0
        self.state_bytes = 0
        self.entries = OrderedDict()

    def restore(self, key, cache, *, advance=True):
        match = self.entries.get(key)
        if match is None:
            return False, None
        self.entries.move_to_end(key)
        for row, (pages, windows, state) in zip(cache.requests, match.layouts, strict=True):
            if advance:
                row.position = match.length
            row.pages, row.window_pages = _clone_prompt_tail(pages, windows, match.length, cache.page_size)
            row.sequence_state = state.copy()
        return True, match.seed_logits

    def publish(self, key, cache, seed_logits=None, *, length=None):
        count = sum(len(row.pages) for row in cache.requests)
        state_bytes = sum(_state_storage_bytes(row.sequence_state) for row in cache.requests)
        if seed_logits is not None:
            state_bytes += seed_logits.numel() * seed_logits.element_size()
        if count > self.limit or state_bytes > self.state_limit or key in self.entries:
            return
        while self.page_count + count > self.limit or self.state_bytes + state_bytes > self.state_limit:
            _, removed = self.entries.popitem(last=False)
            self.page_count -= removed.page_count
            self.state_bytes -= removed.state_bytes
        length = cache.get_seq_length() if length is None else length
        layouts = tuple(
            (*_clone_prompt_tail(row.pages, row.window_pages, length, cache.page_size), row.sequence_state.copy())
            for row in cache.requests
        )
        seed = seed_logits.clone() if seed_logits is not None else None
        self.entries[key] = _ExactPrefillSnapshot(count, state_bytes, length, layouts, seed)
        self.page_count += count
        self.state_bytes += state_bytes


def _trim_window_pages(req, windows, page_size):
    for layer, pages in req.window_pages.items():
        first = max(0, req.position - windows[layer] + 1) // page_size
        while pages and (oldest := next(iter(pages))) < first:
            del pages[oldest]


def _prefix_edge(req, parent, tokens):
    # Only the root needs qualification. Child pages inherit identity from
    # their parent. Preserve token count for partial-page prefix matching.
    if parent is None and tokens and (selection := getattr(req, "selection", None)) is not None:
        if selection.cache_key is not None:
            return ((selection.cache_key, tokens[0]), *tokens[1:])
    return tokens


def _publish_prefix_page(prefix, req, page_size, end):
    page_index = end // page_size - 1
    slot = page_index - req.first_page
    parent = req.pages[slot - 1] if slot else None
    if parent is not None and not parent.indexed:
        return
    tokens = _prefix_edge(req, parent, tuple(req.tokens[end - page_size : end]))
    if (page := prefix.lookup(parent, tokens)) is not None:
        req.pages[slot] = page
        req.sequence_state = page.sequence_state.copy()
    else:
        prefix.publish(
            parent, tokens, req.pages[slot], sequence_state=req.sequence_state,
            window_payloads={layer: pages[page_index] for layer, pages in req.window_pages.items()},
        )


@dataclass
class _Request:
    tokens: list[int]
    remaining: int
    eos: frozenset
    context: object = None
    prompt_length: int = 0
    model_state: dict = field(default_factory=dict)
    sequence_state: dict = field(default_factory=dict)
    pages: list = field(default_factory=list)
    position: int = 0
    first_page: int = 0
    window_pages: dict = field(default_factory=dict)
    cuda_tables: dict = field(default_factory=dict)
    selection: object = None
    group_rows: bool = False


class _LayerView:
    def __init__(self, cache, index):
        self.cache = cache
        self.index = index

    @property
    def prefill_length(self):
        return self.cache.requests[0].prompt_length

    @property
    def recurrent_states(self):
        return [self.cache.get_recurrent_state(self.index)]

    @property
    def is_initialized(self):
        req = self.cache.requests[0]
        return req.position > 0 and any((self.index, 0) in page.layers for _, page in self.cache._layer_pages(req, self.index))

    def _history(self, slot):
        output = None
        offsets = self.cache.key_offsets_for_layer(self.index)
        max_history = max(req.position - offset for req, offset in zip(self.cache.requests, offsets))
        for row, (req, offset) in enumerate(zip(self.cache.requests, offsets)):
            for i, page in self.cache._layer_pages(req, self.index):
                start = i * self.cache.page_size
                lo = max(offset - start, 0)
                hi = min(self.cache.page_size, req.position - start)
                if lo < hi:
                    data = read_rows(page.layers[self.index, slot])
                    if output is None:
                        output = data.new_zeros(len(offsets), data.size(0), max_history, data.size(-1))
                    output[row, :, start + lo - offset:start + hi - offset].copy_(data[:, lo:hi])
        if output is None:
            data = next(read_rows(page.layers[self.index, slot]) for req in self.cache.requests
                        for _, page in self.cache._layer_pages(req, self.index) if (self.index, slot) in page.layers)
            return data.new_empty(len(offsets), data.size(0), 0, data.size(-1))
        return output

    @property
    def keys(self):
        return self._history(0)

    @property
    def values(self):
        return self._history(1)


class _Layers:
    def __init__(self, cache, count):
        self.cache = cache
        self.count = count

    def __len__(self):
        return self.count

    def __iter__(self):
        return (_LayerView(self.cache, i) for i in range(self.count))

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [_LayerView(self.cache, i) for i in range(*index.indices(self.count))]
        return _LayerView(self.cache, index)


class _BatchCache(CompressedCacheMixin):
    """Gather each sequence's pages into a masked attention operand for this step."""

    def __init__(self, requests, page_size, layer_count=0, sliding_window=None, layer_windows=None):
        self.native = False
        self.native_calls = 0
        self.dispatch_mask = None
        self.layer_windows = layer_windows
        self.layers = _Layers(self, layer_count)
        self.requests = requests
        self.page_size = page_size
        self.sliding_window = sliding_window
        self.key_offsets = (
            [max(0, req.position - sliding_window + 1) for req in requests] if sliding_window is not None
            else [0] * len(requests)
        )

    def key_offsets_for_layer(self, layer_idx):
        window = self.layer_windows[layer_idx] if self.layer_windows is not None else None
        if window is None:
            return self.key_offsets
        return [max(0, req.position - window + 1) for req in self.requests]

    def _layer_pages(self, req, layer_idx, *, allocate_through=None):
        if self.layer_windows is None or self.layer_windows[layer_idx] is None:
            return enumerate(req.pages, start=getattr(req, "first_page", 0))
        if allocate_through is None:
            return req.window_pages.get(layer_idx, {}).items()
        pages = req.window_pages.setdefault(layer_idx, {})
        for i in range(req.position // self.page_size, (allocate_through + self.page_size - 1) // self.page_size):
            if i not in pages:
                pages[i] = _Page()
        return pages.items()

    is_paged_dispatch_cache = True
    offloading = False
    is_compileable = False
    is_initialized = True

    def get_seq_length(self, layer_idx=0):
        return self.requests[0].position

    get_query_offset = get_seq_length

    def get_mask_sizes(self, query_length, layer_idx=0):
        offset = self.key_offsets_for_layer(layer_idx)[0]
        return self.get_seq_length() + query_length - offset, offset

    def for_expanded_prompt(self, extra_prompt_tokens, query_length):
        """Address expanded or learned prefix KV in physical token space for a private prompt."""
        rows = []
        for req in self.requests:
            position = req.position + extra_prompt_tokens if req.position else 0
            count = (position + query_length + self.page_size - 1) // self.page_size
            req.pages.extend(_Page() for _ in range(count - len(req.pages)))
            rows.append(
                replace(
                    req,
                    pages=req.pages[:count],
                    position=position,
                    prompt_length=req.prompt_length + extra_prompt_tokens,
                )
            )
        return type(self)(rows, self.page_size, len(self.layers))

    def _read_state(self, key, *, fill_missing=False, immutable=False):
        parts = [req.sequence_state.get(key) for req in self.requests]
        if any(part is None for part in parts):
            template = next((part for part in parts if part is not None), None) if fill_missing else None
            if template is None:
                return None
            parts = [torch.zeros_like(template) if part is None else part for part in parts]
        if immutable and len(parts) == 1:
            return parts[0].unsqueeze(0)
        return torch.stack(parts)

    def _write_state(self, key, state):
        for req, row in zip(self.requests, state):
            req.sequence_state[key] = row.clone()
        return state

    def has_previous_state(self, layer_idx=None, state_idx=0):
        if layer_idx is None:
            return bool(self.get_seq_length())
        keys = (("conv", layer_idx, state_idx), ("recurrent", layer_idx, state_idx))
        return any(key in self.requests[0].sequence_state for key in keys)

    def get_conv_state(self, layer_idx, state_idx=0):
        return self._read_state(("conv", layer_idx, state_idx))

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self._read_state(("recurrent", layer_idx, state_idx))

    def read_immutable_recurrent_state(self, layer_idx, state_idx=0):
        """Borrow existing storage when the caller replaces state instead of mutating it."""
        return self._read_state(("recurrent", layer_idx, state_idx), immutable=True)

    def update_recurrent_state(self, state, layer_idx, state_idx=0):
        key = ("recurrent", layer_idx, state_idx)
        if state is None:
            for req in self.requests:
                req.sequence_state.pop(key, None)
            return None
        if isinstance(state, list):
            state = state[-1]
        return self._write_state(key, state)

    def update_conv_state(self, state, layer_idx, state_idx=0, conv_kernel_size=None):
        previous = self.get_conv_state(layer_idx, state_idx)
        width = conv_kernel_size or (previous.size(-1) if previous is not None else state.size(-1))
        joined = (
            torch.cat((previous, state), -1)
            if previous is not None
            else torch.nn.functional.pad(state, (max(0, width - state.size(-1)), 0))
        )
        self._write_state(("conv", layer_idx, state_idx), joined[..., -width:])
        return joined

    def sealkv_decode(self, module, query, key, value, mask, options):
        """Native Llama/Qwen hook. Custom attention outputs need the model path."""
        if not self.native or options.get("output_attentions") or getattr(module, "sliding_window", None) is not None:
            return None
        result = self.attend(query, key, value, module.layer_idx, mask, module.scaling)
        return result.transpose(1, 2) if result is not None else None

    def attend(self, query, key, value, layer_idx, mask, scale):
        if (not self.native or query.ndim != 4 or query.size(2) != 1 or key.shape != value.shape
                or key.ndim != 4 or key.size(2) != 1 or query.size(-1) != key.size(-1)
                or query.size(1) % key.size(1) or query.dtype != key.dtype or key.dtype != value.dtype
                or query.dtype not in (torch.float16, torch.float32, torch.bfloat16)
                or query.stride(-1) != 1 or self.layer_windows is not None or self.sliding_window is not None):
            return None
        if mask is self.dispatch_mask:
            # Row spans already exclude right padding.
            mask = None
        if mask is not None and (mask.ndim != 4 or mask.shape[1:3] != (1, 1)
                                 or mask.size(0) not in (1, len(self.requests))
                                 or mask.size(-1) < max(r.position for r in self.requests) + 1):
            return None

        decode = None
        if (mask is None and self.page_size == 16 and query.is_cuda and torch.version.hip is None
                and query.dtype in (torch.float16, torch.bfloat16) and query.size(-1) in (64, 128)
                and torch.cuda.get_device_capability(query.device)[0] >= 8):
            try:
                from .paged_kv_cuda import decode
            except ImportError:
                pass

        def spans(row, pages, position):
            for i, (keys, values) in enumerate(pages):
                start = i * self.page_size
                length = min(self.page_size, position + 1 - start)
                bias = None if mask is None else mask[row % mask.size(0), :, :, start:start + length]
                yield read_rows(keys)[:, :length], read_rows(values)[:, :length], bias

        self.native_calls += 1
        output = torch.empty_like(query)
        for row, request in enumerate(self.requests):
            index, offset = divmod(request.position, self.page_size)
            tail = request.pages[index]
            for slot, tensor in enumerate((key, value)):
                name = layer_idx, slot
                if name not in tail.layers:
                    tail.layers[name] = tensor.new_empty(tensor.size(1), self.page_size, tensor.size(3))
                tail.layers[name][:, offset].copy_(tensor[row, :, 0])
            pages = [(p.layers[layer_idx, 0], p.layers[layer_idx, 1]) for p in request.pages[:index + 1]]
            result = None
            if decode and index:
                result = decode(query[row], pages, offset + 1, scale, request.cuda_tables, layer_idx)
            if result is None:
                result = paged_attn(query[row], spans(row, pages, request.position), scale, single_page=index == 0)
            output[row] = result
        return output

    def update(self, key, value, layer_idx, *args, **kwargs):
        return self._gather_kv(key, value, layer_idx, write=True)

    def preview(self, key, value, layer_idx):
        """Gather request history and transient KV without modifying pages."""
        return self._gather_kv(key, value, layer_idx, write=False)

    def _gather_kv(self, key, value, layer_idx, *, write):
        query_length = key.shape[-2]
        lengths = [req.position + query_length for req in self.requests]

        offsets = self.key_offsets_for_layer(layer_idx)
        page_size = self.page_size

        def gather(tensor, slot):
            batch, heads, _, width = tensor.shape
            visible = max(end - start for end, start in zip(lengths, offsets))
            output = tensor.new_zeros(batch, heads, visible, width)
            name = (layer_idx, slot)
            for row, req in enumerate(self.requests):
                first_key = offsets[row]
                end = lengths[row] if write else req.position
                parts = []
                part_start = cursor = 0
                for page_index, stored in self._layer_pages(req, layer_idx, allocate_through=end if write else None):
                    start = page_index * page_size
                    stop = min(end, start + page_size)
                    if write and start < end and stop > req.position:
                        begin = max(start, req.position)
                        if name not in stored.layers:
                            stored.layers[name] = tensor.new_empty(heads, page_size, width)
                        stored.layers[name][:, begin - start : stop - start].copy_(
                            tensor[row, :, begin - req.position : stop - req.position]
                        )
                    lo = max(first_key, start)
                    if lo < stop:
                        destination = lo - first_key
                        if parts and destination != cursor:
                            _join_pages(parts, output[row, :, part_start:cursor])
                            parts = []
                        if not parts:
                            part_start = destination
                        page = stored.layers[name]
                        if isinstance(page, SealedRows):
                            if parts:
                                _join_pages(parts, output[row, :, part_start:cursor])
                                parts = []
                            output[row, :, destination:destination + stop - lo].copy_(page.read()[:, lo - start:stop - start])
                            continue
                        if lo == start and stop == start + page_size:
                            parts.append(page)
                        else:
                            parts.append(page[:, lo - start : stop - start])
                        cursor = destination + stop - lo
                if not write:
                    begin = req.position - first_key
                    if parts and begin != cursor:
                        _join_pages(parts, output[row, :, part_start:cursor])
                        parts = []
                    if not parts:
                        part_start = begin
                    parts.append(tensor[row])
                    cursor = begin + query_length
                if parts:
                    _join_pages(parts, output[row, :, part_start:cursor])
            return output

        return gather(key, 0), gather(value, 1)


def _join_pages(parts, destination):
    """Write directly into the compatibility operand without a second full KV allocation."""
    if len(parts) == 1:
        destination.copy_(parts[0])
    elif torch.is_grad_enabled() and any(part.requires_grad for part in parts):
        destination.copy_(torch.cat(parts, dim=1))
    else:
        torch.cat(parts, dim=1, out=destination)


def _prefill_width(page_size, batch, free_bytes):
    """Budget a quarter of free VRAM across slots, rounding down to stable shapes."""
    # The 1B BF16 sweep used ~112 KiB of incremental workspace per prompt row.
    # Allow 128 KiB per row and leave headroom for KV growth and graph pools.
    limit = min(page_size, 2048)
    if free_bytes is not None:
        limit = min(limit, max(1, free_bytes // (4 * batch * 128 * 1024)))
    return 1 << (limit.bit_length() - 1)


class ContinuousDispatch:
    """Submit token IDs and call step() once per batched prefill/decode iteration.

    Each step returns (request_id, token_id, finished) for rows producing output.
    The caller owns the loop and may submit or cancel between steps. Use one
    instance per immutable model. Prefix pages are private to that instance.
    """

    def __init__(
        self,
        forward,
        *,
        device,
        dtype,
        vocab_size=None,
        model_masks=False,
        layer_count=0,
        forward_context=nullcontext,
        projection_context=None,
        decode_plan=None,
        page_backend=None,
        prefill_chunk_size=None,
        adapter_manager=None,
        group_adapters=False,
        conditional=None,
        requires_source=False,
        replay_prefix=False,
        independent_prefix_replay=False,
        full_prefill=False,
        exact_text_prefill=False,
        prompt_only_prefix=False,
        batching=None,
        max_prefix_position=None,
        sliding_window=None,
        layer_windows=None,
        kv: KVCacheConfig | None = None,
    ):
        if kv is None:
            kv = KVCacheConfig(backend="paged", radix=RadixConfig(), attn="gather")
        if not isinstance(kv, KVCacheConfig):
            raise TypeError("kv must be a KVCacheConfig")
        if kv.backend != "paged":
            raise ValueError("Continuous dispatch requires a paged KV policy")
        page_size = kv.tokens_per_page
        max_prefix_pages = kv.radix.max_pages if kv.radix else 0
        max_prefix_state_bytes = kv.radix.max_state_bytes if kv.radix else 0
        batch = dispatch_batch_size(batching)
        if max_prefix_position is not None and (type(max_prefix_position) is not int or max_prefix_position < 0):
            raise ValueError("max_prefix_position must be a nonnegative integer")
        if sliding_window is not None and (type(sliding_window) is not int or sliding_window < 1):
            raise ValueError("sliding_window must be a positive integer")
        if sliding_window is not None and conditional is not None:
            raise ValueError("sliding_window requires a text-only dispatcher")
        self.layer_windows = tuple(layer_windows) if layer_windows is not None else None
        if self.layer_windows is not None:
            if sliding_window is not None or conditional is not None:
                raise ValueError("layer_windows requires a text-only dispatcher without a global sliding_window")
            if len(self.layer_windows) != layer_count or any(
                w is not None and (type(w) is not int or w < 1) for w in self.layer_windows
            ):
                raise ValueError("layer_windows requires one positive window or None per layer")
        self.sliding_window = sliding_window
        self.conditional = conditional
        self.requires_source = requires_source
        self.replay_prefix = replay_prefix
        self.independent_prefix_replay = independent_prefix_replay
        self.full_prefill = full_prefill or exact_text_prefill
        self.prompt_only_prefix = prompt_only_prefix
        self.layer_count = layer_count
        self.model_masks = model_masks
        self.forward_context = forward_context
        self.projection_context = projection_context
        if isinstance(prefill_chunk_size, str) and prefill_chunk_size == "auto":
            target = torch.device(device)
            free = torch.cuda.mem_get_info(target)[0] if target.type == "cuda" else None
            prefill_chunk_size = _prefill_width(page_size, batch, free)
        if prefill_chunk_size is not None:
            if type(prefill_chunk_size) is not int or prefill_chunk_size < 1:
                raise ValueError("prefill_chunk_size must be a positive integer or auto")
            if full_prefill or replay_prefix or requires_source or independent_prefix_replay or exact_text_prefill:
                raise ValueError("Chunked prefill requires incremental text decoding")
        self.prefill_chunk_size = prefill_chunk_size
        self.adapter_manager = adapter_manager
        self._prepared_adapters = WeakSet()
        if not isinstance(group_adapters, bool):
            raise TypeError("group_adapters must be a bool")
        self._row_targets = (
            adapter_manager.row_preserving_targets(forward)
            if group_adapters and adapter_manager is not None
            and not (full_prefill or replay_prefix or independent_prefix_replay or exact_text_prefill or requires_source)
            else frozenset()
        )
        self.forward = forward
        self.device = torch.device(device)
        self.dtype = dtype
        self.vocab_size = vocab_size
        self.stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        self.page_size = page_size
        self.batch = batch
        self.max_prefix_pages = max_prefix_pages
        self.max_prefix_position = max_prefix_position
        self.kv_config = kv
        self._codec = None
        if self.kv_config.quantization is not None:
            if self.full_prefill or replay_prefix or requires_source or sliding_window or self.layer_windows:
                raise ValueError("Paged SealKV requires token-wise full attention")
            self._codec = PageCodec(self.kv_config.quantization, self.device, page_backend)
        self.decode_plan = decode_plan
        if decode_plan is not None:
            decode_plan.bind_batch(self.batch)
            self._codec.compact_page_size = page_size
            self._codec.capture_sealing = True
        radix = self.kv_config.radix
        self._partial = bool(radix and radix.partial_prefix and not (sliding_window or self.layer_windows))
        self._text_forwards = self._mixed_adapter_forwards = self._mixed_adapter_rows = 0
        self._requests = self._hits = self._partial_hits = self._reused = self._native_calls = 0
        self._prefix = _PrefixPageIndex(max_prefix_pages, max_prefix_state_bytes)
        self._exact_prefix = (
            _ExactPrefillIndex(max_prefix_pages, max_prefix_state_bytes) if exact_text_prefill else None
        )
        self._waiting = deque()
        self._active = {}
        self._pending_events = []
        self._ids = set()
        self._lock = Lock()

    def graph_stats(self):
        """Successful CUDA captures and replays by phase for this dispatcher."""
        with self._lock:
            projection = self.projection_context
            prefill = getattr(projection, "prefill_workspaces", {}).values()
            decode = self.decode_plan.buckets.values() if self.decode_plan is not None else ()
            seal = self._codec.seal_workspace if self._codec is not None else None
            return {
                phase: {key: sum(getattr(w, key, 0) for w in workspaces) for key in ("captures", "replays")}
                for phase, workspaces in (
                    ("prefill", prefill), ("decode", [b.workspace for b in decode]),
                    ("seal", [seal]), ("projection", [projection]),
                )
            }

    def cache_stats(self):
        """Snapshot radix counters and physical KV payloads without reading device data."""
        with self._lock:
            unique = {}
            logical = 0
            for req in self._active.values():
                for page in req.pages:
                    unique[page] = unique.get(page, 0) + 1
                for entries in req.window_pages.values():
                    for page in entries.values():
                        unique[page] = unique.get(page, 0) + 1
            for page in self._prefix.values():
                unique.setdefault(page, 0)
                for payload in getattr(page, "window_payloads", {}).values():
                    unique.setdefault(payload, 0)
            physical = shared = 0
            for page, refs in unique.items():
                for rows in page.layers.values():
                    if isinstance(rows, (torch.Tensor, SealedRows)):
                        physical += rows.nbytes
                        logical += rows.dense_bytes if isinstance(rows, SealedRows) else rows.nbytes
                        shared += max(0, refs - 1) * rows.nbytes
            return CacheStats(self._requests, self._hits, self._partial_hits, self._reused,
                              self._prefix.evictions, len(self._prefix), self._prefix.state_bytes,
                              physical, logical, shared, self._native_calls,
                              self._text_forwards, self._mixed_adapter_forwards, self._mixed_adapter_rows)

    @property
    def conditional(self):
        return self._conditional

    @conditional.setter
    def conditional(self, adapter):
        # Capture the adapter's optional protocol once. Generation then calls
        # the hooks directly instead of probing the adapter on every request.
        self._conditional = adapter
        self._valid_prompt_token = getattr(adapter, "valid_prompt_token", None)
        self._prepare_prompt = getattr(adapter, "prepare_prompt", None)
        self._requires_rotary_context = bool(getattr(adapter, "requires_rotary_context", False))

    def _adapter_snapshot(self, adapters):
        if self.adapter_manager is None:
            if adapters is not None:
                raise ValueError("Named adapters require a dispatcher with an adapter manager")
            return None
        return self.adapter_manager.snapshot(adapters)

    def submit(self, request_id, input_ids, *, max_new_tokens, eos_token_ids=(), processor_inputs=None,
               adapters=None):
        if adapters is not None and (self.requires_source or processor_inputs is not None):
            raise ValueError("Named adapters require a text-only decoder request")
        selection = self._adapter_snapshot(adapters)
        if self.requires_source and processor_inputs is None:
            raise ValueError("Encoder-decoder generation requires source processor_inputs and decoder prompt IDs")
        tokens = [index(token) for token in input_ids]
        max_new_tokens = index(max_new_tokens)
        if not tokens or max_new_tokens < 1:
            raise ValueError("a nonempty prompt and positive max_new_tokens are required")
        if self.vocab_size is not None:
            for token in tokens:
                if 0 <= token < self.vocab_size:
                    continue
                if (
                    processor_inputs is not None
                    and not self.requires_source
                    and self._valid_prompt_token is not None
                    and self._valid_prompt_token(token, self.vocab_size)
                ):
                    continue
                raise ValueError("prompt token ID outside model vocabulary")
        with self._lock:
            if request_id in self._ids:
                raise ValueError("duplicate request ID")
            context = None
            if processor_inputs is not None:
                if self.conditional is None:
                    raise ValueError("This dispatcher accepts token IDs only")
                context = self.conditional.new_context(processor_inputs)
                if self._prepare_prompt is not None:
                    tokens = self._prepare_prompt(tokens, context)
            elif not self.replay_prefix and self._requires_rotary_context:
                context = self.conditional.new_context()
                context.text_forward = self.forward
            if context is not None and self._codec:
                raise ValueError("Paged SealKV requires plain text without a private model context")
            req = _Request(tokens, max_new_tokens, frozenset(eos_token_ids), context, len(tokens), selection=selection)
            if self._row_targets and context is None:
                req.group_rows = selection.entries.keys() <= self._row_targets
            self._waiting.append((request_id, req))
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
        while self._waiting and len(self._active) < self.batch:
            ident, req = self._waiting.popleft()
            self._active[ident] = req
            if req.context is not None or self.replay_prefix or self.full_prefill:
                continue
            self._requests += 1
            # Replay the final prompt token to produce its next-token logits.
            parent = None
            while req.position + self.page_size < len(req.tokens):
                chunk = tuple(req.tokens[req.position : req.position + self.page_size])
                page = self._prefix.lookup(parent, _prefix_edge(req, parent, chunk))
                if page is None:
                    break
                req.pages.append(page)
                if self.layer_windows is not None:
                    for layer, payload in page.window_payloads.items():
                        req.window_pages.setdefault(layer, {})[req.position // self.page_size] = payload
                req.position += self.page_size
                self._release_old_pages(req)
                parent = page
            if parent is not None:
                req.sequence_state.update(parent.sequence_state)
            if self._partial and self.max_prefix_pages and not req.sequence_state:
                stop = min(len(req.tokens) - 1, req.position + self.page_size - 1)
                edge = _prefix_edge(req, parent, req.tokens[req.position:stop])
                page, count = self._prefix.partial(parent, edge, self.page_size)
                if page is not None:
                    req.pages.append(page)
                    req.position += count
                    self._partial_hits += 1
            if req.position:
                self._hits += 1
                self._reused += req.position

    @torch.no_grad()
    def step(self, *, return_exceptions=False):
        """Advance admitted requests; optional error events identify a failed cohort."""
        with self._lock:
            events, self._pending_events = self._pending_events, []
            if not events:
                stream = torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
                with stream:
                    self._admit()
                    if not self._active:
                        return []
                    with self.forward_context():
                        events = self._advance()
            if not return_exceptions:
                for i, (_, value, _) in enumerate(events):
                    if isinstance(value, Exception):
                        self._pending_events.extend(events[:i] + events[i + 1 :])
                        raise value
            return events

    def _forward_tokens(self, requests, length):
        device = self.device
        positions = [r.position for r in requests]
        graph_decode = (self.decode_plan is not None and length == 1
                        and self.decode_plan.accepts(requests))
        if not graph_decode:
            ids = torch.tensor([r.tokens[r.position : r.position + length] for r in requests], device=device)
        if self.replay_prefix and requests[0].context is None:
            ids = torch.tensor([r.tokens[: r.position + length] for r in requests], device=device)
            logits = self.forward(input_ids=ids, attention_mask=torch.ones_like(ids), cache=None).logits
            self._text_forwards += 1
            return self._text_choices(logits[:, -1])
        cache = _BatchCache(requests, self.page_size, self.layer_count, self.sliding_window, self.layer_windows)
        cache.native = self.kv_config.attn == "native" and requests[0].context is None and not self.full_prefill
        exact_key = None
        if self._exact_prefix is not None and requests[0].context is None and positions[0] == 0:
            exact_key = _prefix_edge(requests[0], None, tuple(requests[0].tokens))
            restored, seed = self._exact_prefix.restore(exact_key, cache, advance=False)
            if restored:
                return self._text_choices(seed)
        for req in requests:
            total = req.position + length
            pages = (total + self.page_size - 1) // self.page_size - req.first_page
            req.pages.extend(_Page() for _ in range(pages - len(req.pages)))
        options = {"logits_to_keep": 1} if self.prefill_chunk_size is not None else {}
        if graph_decode:
            choices = self.decode_plan.run(requests, self._codec, self.forward)
            cache.native_calls = self.layer_count
        elif self.model_masks or requests[0].context is not None:
            mask = ids.new_ones(len(requests), positions[0] + length)
            if requests[0].context is not None:
                return self._conditioned_choices(requests[0], ids, mask, cache)
            logits = self.forward(input_ids=ids, attention_mask=mask, cache=cache, use_cache=True, **options).logits
        else:
            pos = torch.tensor(positions, device=device)[:, None]
            if self.sliding_window is None and length == 1:
                valid = torch.arange(max(positions) + 1, device=device) <= pos
                mask = torch.zeros(valid.shape, device=device, dtype=self.dtype)
                mask.masked_fill_(~valid, torch.finfo(mask.dtype).min)
                mask = mask[:, None, None, :]
                cache.dispatch_mask = mask
            else:
                pos = pos + torch.arange(length, device=device)
                visible = max(p + length - k for p, k in zip(positions, cache.key_offsets))
                keys = torch.tensor(cache.key_offsets, device=device)[:, None] + torch.arange(visible, device=device)
                distance = pos[:, :, None] - keys[:, None, :]
                valid = distance >= 0
                if self.sliding_window is not None:
                    valid &= distance < self.sliding_window
                mask = torch.zeros_like(valid, dtype=self.dtype).masked_fill_(~valid, torch.finfo(self.dtype).min)
                mask = mask[:, None]
            logits = self.forward(
                input_ids=ids, position_ids=pos, attention_mask=mask, cache=cache, use_cache=True, **options
            ).logits
        self._text_forwards += 1
        self._native_calls += cache.native_calls
        if self._codec:
            for req in requests:
                page = req.pages[-1]
                if req.sequence_state or not page.layers or not all(
                    isinstance(t, torch.Tensor) and t.ndim == 3 and t.size(1) == self.page_size
                    and isinstance(name, tuple) and len(name) == 2 and name[1] in (0, 1)
                    for name, t in page.layers.items()
                ):
                    raise ValueError("Paged SealKV requires dense attention KV")
                if (req.position + length) % self.page_size == 0:
                    page.layers = self._codec.pack_page(page.layers)
                    req.cuda_tables.clear()
        if graph_decode:
            return choices.tolist()
        logits = logits[:, -1]
        if exact_key is not None and (self.max_prefix_position is None or length <= self.max_prefix_position):
            self._exact_prefix.publish(exact_key, cache, logits, length=length)
        return self._text_choices(logits)

    def _text_choices(self, logits):
        return logits.argmax(-1).tolist()

    def _conditioned_choices(self, request, ids, mask, cache):
        logits = self.conditional.forward_step(
            input_ids=ids, attention_mask=mask, cache=cache, context=request.context, position=request.position,
        )
        return self._text_choices(logits)

    def _unpack_choice(self, request, token):
        return token, token, token in request.eos

    def _advance(self):
        groups = defaultdict(list)
        for ident, req in self._active.items():
            # Conditioned prompts prefill their media together. Exact text prefill and
            # continuation keep the same singleton projection shape across requests.
            if self.prefill_chunk_size is not None and req.context is None and req.position < req.prompt_length:
                # Keep the prompt projection shape independent of the active cohort.
                # Stop at page boundaries so sealing and radix publication see every page.
                width = min(self.prefill_chunk_size, req.prompt_length - req.position,
                            self.page_size - req.position % self.page_size)
                group = ("prompt", ident, width)
            elif req.context is not None or self.independent_prefix_replay or self._exact_prefix is not None:
                group = ("private", ident)
            else:
                group = (
                    "text", req.group_rows,
                    req.selection.cache_key if req.selection is not None and not req.group_rows else None,
                    req.position if self.model_masks or self.replay_prefix else None,
                    req.prompt_length if (self.full_prefill or self.replay_prefix) and req.position == 0 else None,
                )
            groups[group].append((ident, req))
        choices = {}
        for group, rows in groups.items():
            first = rows[0][1]
            if group[0] == "prompt":
                length = group[2]
            elif (first.context is not None or self.replay_prefix or self.full_prefill) and first.position == 0:
                length = first.prompt_length
            else:
                length = 1
            try:
                requests = [req for _, req in rows]
                selections = [req.selection for req in requests] if first.group_rows else [first.selection]
                for selection in selections:
                    if selection is not None and selection.ready and selection not in self._prepared_adapters:
                        # A dispatcher retains one CUDA stream for its entire lifetime.
                        selection.prepare_stream()
                        self._prepared_adapters.add(selection)
                mixed = first.group_rows and any(s.cache_key != first.selection.cache_key for s in selections)
                if mixed:
                    scope = self.adapter_manager._use_rows(selections)
                else:
                    scope = first.selection.use() if first.selection is not None else nullcontext()
                projections = nullcontext()
                if self.projection_context is not None and first.context is None:
                    prefill = self.replay_prefix or any(r.position < r.prompt_length for r in requests)
                    width = first.position + length if self.replay_prefix else length
                    # Prompt chunks run one request at a time, even at full concurrency.
                    max_rows = width if group[0] == "prompt" else self.batch * width
                    projections = self.projection_context(prefill, max_rows)
                with scope, projections:
                    tokens = self._forward_tokens(requests, length)
                if mixed:
                    self._mixed_adapter_forwards += 1
                    self._mixed_adapter_rows += len(requests)
            except Exception as error:
                # A partially written page belongs only to these rows. Leave
                # other cohorts and reusable, previously committed pages intact.
                for ident, _ in rows:
                    choices[ident] = (error, 0)
                continue
            choices.update((ident, (token, length)) for (ident, _), token in zip(rows, tokens))
        output = []
        for ident, req in list(self._active.items()):
            token, length = choices[ident]
            if isinstance(token, Exception):
                output.append((ident, token, True))
                del self._active[ident]
                self._ids.remove(ident)
                continue
            req.position += length
            if (
                req.context is None
                and not self.full_prefill
                and not self.replay_prefix
                and (not self.prompt_only_prefix or req.position <= req.prompt_length)
                and (self.max_prefix_position is None or req.position <= self.max_prefix_position)
                and self.max_prefix_pages
                and req.position % self.page_size == 0
            ):
                self._publish_page(req)
            elif (
                self._partial and self.max_prefix_pages and req.position == req.prompt_length
                and req.context is None and not self.full_prefill and not self.replay_prefix
                and not req.sequence_state and not req.model_state and req.position % self.page_size
                and (self.max_prefix_position is None or req.position <= self.max_prefix_position)
            ):
                self._publish_tail(req)
            self._release_old_pages(req)
            if req.position == len(req.tokens):
                token_id, event, stop = self._unpack_choice(req, token)
                req.tokens.append(token_id)
                req.remaining -= 1
                done = not req.remaining or stop
                output.append((ident, event, done))
                if done:
                    del self._active[ident]
                    self._ids.remove(ident)
        return output

    def _release_old_pages(self, req):
        _trim_window_pages(req, self.layer_windows, self.page_size)
        if self.sliding_window is None:
            return
        # Drop full pages before the next query's earliest visible key.
        first_page = max(0, req.position - self.sliding_window + 1) // self.page_size
        if self.max_prefix_pages and req.context is None and not self.replay_prefix and not self.full_prefill:
            # A partial page needs its immediately preceding full page as its
            # radix parent. Older ancestors are owned solely by the bounded index.
            first_page = min(first_page, max(0, req.position // self.page_size - 1))
        count = first_page - req.first_page
        if count > 0:
            del req.pages[:count]
            req.first_page = first_page

    def _publish_tail(self, req):
        # Never let a short prompt displace a reusable complete page.
        if len(self._prefix) >= self.max_prefix_pages:
            return
        page = req.pages[-1]
        if not page.layers or not all(isinstance(t, torch.Tensor) and t.ndim == 3 for t in page.layers.values()):
            return
        parent = req.pages[-2] if len(req.pages) > 1 else None
        if parent is not None and not parent.indexed:
            return
        count = req.position % self.page_size
        tokens = _prefix_edge(req, parent, tuple(req.tokens[-count:]))
        if any(edge[:count] == tokens for edge in self._prefix.branches.get((parent, tokens[0]), ())):
            return
        self._prefix.publish(parent, tokens, _copy_span(page, count, count))

    def _publish_page(self, req):
        _publish_prefix_page(self._prefix, req, self.page_size, req.position)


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

    def cache_stats(self):
        return self.dispatcher.cache_stats()

    def submit(self, input_ids, *, max_new_tokens, eos_token_ids=(), processor_inputs=None, **dispatch_options):
        from concurrent.futures import Future

        future = Future()
        if dispatch_options.get("adapters") is not None:
            if not isinstance(self.dispatcher, ContinuousDispatch):
                raise ValueError("Named adapters require a text dispatcher")
            dispatch_options["adapters"] = self.dispatcher._adapter_snapshot(dispatch_options["adapters"])
        # The worker can run on a different CUDA stream from the caller
        # that produced the processor tensors. Keep inputs alive until the
        # worker has enqueued its request-private snapshot.
        ready = ()
        if processor_inputs is not None:
            from torch.utils._pytree import tree_leaves

            devices = {t.device for t in tree_leaves(processor_inputs) if torch.is_tensor(t) and t.is_cuda}
            ready = tuple(torch.cuda.current_stream(d).record_event() for d in devices)
        request = (future, tuple(map(index, input_ids)), max_new_tokens, tuple(eos_token_ids),
                   processor_inputs, ready, dispatch_options)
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
            for future, tokens, budget, eos, processor_inputs, ready, options in pending:
                if future.cancelled():
                    options.clear()
                    continue
                try:
                    if ready:
                        from torch.utils._pytree import tree_leaves

                        for event in ready:
                            torch.cuda.current_stream(event.device).wait_event(event)
                        for tensor in tree_leaves(processor_inputs):
                            if torch.is_tensor(tensor) and tensor.is_cuda:
                                tensor.record_stream(torch.cuda.current_stream(tensor.device))
                    extra = {} if processor_inputs is None else {"processor_inputs": processor_inputs}
                    self.dispatcher.submit(future, tokens, max_new_tokens=budget, eos_token_ids=eos, **extra, **options)
                    active[future] = []
                except Exception as error:
                    try:
                        future.set_exception(error)
                    except InvalidStateError:
                        pass  # The submitting thread cancelled during validation.
                finally:
                    # The worker can idle indefinitely after this batch. Release
                    # queued snapshots as soon as the dispatcher owns the request.
                    options.clear()
            for future in list(active):
                if future.cancelled():
                    self.dispatcher.cancel(future)
                    del active[future]
            try:
                results = (
                    self.dispatcher.step(return_exceptions=True)
                    if isinstance(self.dispatcher, ContinuousDispatch)
                    else self.dispatcher.step()
                )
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
                if isinstance(token, Exception):
                    del active[future]
                    try:
                        future.set_exception(token)
                    except InvalidStateError:
                        pass  # Cancellation raced the failed forward.
                    continue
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
