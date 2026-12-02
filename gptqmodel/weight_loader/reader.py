# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Module-scoped partial mmaps of safetensors shards.

``safe_open`` (and Accelerate on top of it) maps a *whole* shard, and every
tensor it hands out keeps that one giant mapping alive. A shard that spans
many decoder layers then stays mapped while one module loads and is carried
into every later load; the only way GPT-QModel could release it was the
``LazyTurtle`` machinery (now replaced by ``CheckpointSource``).

This reader never maps a whole file. Mappings are *targeted* and their
lifetime is the lifetime of the tensors that use them:

* The validated header (:func:`.safety.parse_safetensors`) gives the exact
  absolute byte range of every tensor.
* Requested tensors are grouped (``granularity``): ``"tensor"`` (one
  mapping per tensor), ``"module"`` (default: the tensors of one leaf
  module, e.g. ``weight`` + ``bias`` + ``scales``), or a caller-provided
  group key such as the decoder layer. A window never crosses a group, so a
  mapping never holds bytes of another module.
* Each window is ``mmap``-ed privately (copy-on-write, page aligned) for just
  its byte range.
* Zero-copy: a CPU tensor kept at its stored dtype is a *view* of its window.
  The window is unmapped by the kernel as soon as the last tensor viewing it is
  freed: when a layer moves to an accelerator, is replaced, or is dropped.
* Copy: a tensor read onto an accelerator or cast to another dtype is copied
  out and the window is released immediately. A copy larger than
  ``window_bytes`` is streamed chunk by chunk, so it never needs a large
  mapping either.

Keep ``vm.max_map_count`` in mind for ``granularity="tensor"`` on models with
very many tensors; ``"module"`` is the default for that reason.
"""

from __future__ import annotations

import mmap
import os
import sys
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import torch

from ..utils.fd_limit import map_file_window
from .safety import UnsafeCheckpointError, parse_safetensors


__all__ = [
    "DEFAULT_WINDOW_BYTES",
    "CheckpointIndex",
    "TensorRef",
    "mapped_bytes",
    "SafetensorsHandle",
    "read_tensors",
    "safe_open",
]

# Upper bound on bytes mapped at once by one reader.
DEFAULT_WINDOW_BYTES = 256 * 1024 * 1024
_PAGE = mmap.ALLOCATIONGRANULARITY

# safetensors dtype -> (torch dtype, logical elements per stored element)
_TORCH_DTYPES = {
    "BOOL": (torch.bool, 1),
    "U8": (torch.uint8, 1),
    "I8": (torch.int8, 1),
    "I16": (torch.int16, 1),
    "U16": (torch.uint16, 1),
    "F16": (torch.float16, 1),
    "BF16": (torch.bfloat16, 1),
    "I32": (torch.int32, 1),
    "U32": (torch.uint32, 1),
    "F32": (torch.float32, 1),
    "I64": (torch.int64, 1),
    "U64": (torch.uint64, 1),
    "F64": (torch.float64, 1),
    "C64": (torch.complex64, 1),
    "F8_E5M2": (getattr(torch, "float8_e5m2", None), 1),
    "F8_E4M3": (getattr(torch, "float8_e4m3fn", None), 1),
    "F8_E8M0": (getattr(torch, "float8_e8m0fnu", None), 1),
    # FNUZ float8 (AMD MI300 FP8); safetensors names them natively.
    "F8_E5M2FNUZ": (getattr(torch, "float8_e5m2fnuz", None), 1),
    "F8_E4M3FNUZ": (getattr(torch, "float8_e4m3fnuz", None), 1),
    # Two FP4 values per byte; safetensors counts logical elements.
    "F4": (getattr(torch, "float4_e2m1fn_x2", None), 2),
}
_FLOATING = frozenset({
    "F16", "BF16", "F32", "F64", "F8_E5M2", "F8_E4M3", "F8_E8M0", "F8_E5M2FNUZ", "F8_E4M3FNUZ", "F4",
})


@dataclass(frozen=True)
class TensorRef:
    """One tensor of a validated shard: where its bytes are and what they are."""

    name: str
    path: str
    dtype: str
    shape: Tuple[int, ...]
    begin: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.begin

    @property
    def is_floating(self) -> bool:
        return self.dtype in _FLOATING

    def torch_dtype(self) -> torch.dtype:
        dtype, _ = _TORCH_DTYPES.get(self.dtype, (None, 1))
        if dtype is None:
            raise UnsafeCheckpointError(f"{self.path}: tensor {self.name!r} dtype {self.dtype} has no torch dtype.")
        return dtype

    def torch_shape(self) -> Tuple[int, ...]:
        _, per_element = _TORCH_DTYPES[self.dtype]
        if per_element == 1 or not self.shape:
            return self.shape
        if self.shape[-1] % per_element:
            raise UnsafeCheckpointError(f"{self.path}: packed tensor {self.name!r} has odd last dim {self.shape}.")
        return (*self.shape[:-1], self.shape[-1] // per_element)


class CheckpointIndex:
    """``source name -> TensorRef`` over validated safetensors shards (headers only)."""

    def __init__(self, files: Sequence[str]):
        if sys.byteorder != "little":
            raise RuntimeError("safetensors data is little-endian; big-endian hosts are not supported.")
        self.files = list(files)
        self.refs: Dict[str, TensorRef] = {}
        for path in self.files:
            header = parse_safetensors(path)
            for name, (dtype, shape, begin, end) in header.tensors.items():
                if name in self.refs:
                    raise UnsafeCheckpointError(
                        f"tensor {name!r} appears in both {self.refs[name].path} and {path}."
                    )
                self.refs[name] = TensorRef(name, path, dtype, shape, begin, end)

    def __contains__(self, name: str) -> bool:
        return name in self.refs

    def __getitem__(self, name: str) -> TensorRef:
        return self.refs[name]

    def __iter__(self):
        return iter(self.refs)

    def __len__(self) -> int:
        return len(self.refs)

    def keys(self):
        return self.refs.keys()


def _windows(refs: Sequence[TensorRef], window_bytes: int, max_gap: int) -> Iterator[Tuple[str, int, int, List[TensorRef]]]:
    by_file: Dict[str, List[TensorRef]] = {}
    for ref in refs:
        by_file.setdefault(ref.path, []).append(ref)
    for path, members in by_file.items():
        members.sort(key=lambda ref: ref.begin)
        current: List[TensorRef] = []
        start = end = 0
        for ref in members:
            if current and (ref.begin - end <= max_gap) and (ref.end - start <= window_bytes):
                current.append(ref)
                end = max(end, ref.end)
                continue
            if current:
                yield path, start, end, current
            current, start, end = [ref], ref.begin, ref.end
        if current:
            yield path, start, end, current


def _materialize(view: torch.Tensor, device: torch.device, dtype: Optional[torch.dtype]) -> torch.Tensor:
    """Copy ``view`` (which aliases a mapping) to an owning tensor on ``device``."""

    out = view.to(device=device)
    if out.data_ptr() == view.data_ptr():
        out = view.clone()
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype)
    return out


def _view(buffer, ref: TensorRef, offset: int) -> torch.Tensor:
    dtype = ref.torch_dtype()
    shape = ref.torch_shape()
    if ref.nbytes == 0:
        return torch.empty(shape, dtype=dtype)
    raw = torch.frombuffer(buffer, dtype=torch.uint8, count=ref.nbytes, offset=offset)
    itemsize = torch.empty((), dtype=dtype).element_size()
    if offset % itemsize:
        # safetensors does not align tensors to their element size; realign.
        raw = raw.clone()
    return raw.view(dtype).view(shape)


def _advise(mapping) -> None:
    advise = getattr(mapping, "madvise", None)
    flag = getattr(mmap, "MADV_SEQUENTIAL", None)
    if advise is not None and flag is not None:
        try:
            advise(flag)
        except OSError:
            # Read-ahead advice is only a hint: a kernel or filesystem that
            # rejects it still serves the mapping correctly, just without it.
            return


def _stream_large(fd: int, ref: TensorRef, device: torch.device, dtype, window_bytes: int) -> torch.Tensor:
    """Fill one oversized tensor chunk by chunk; never maps more than ``window_bytes``."""

    target = torch.empty(ref.nbytes, dtype=torch.uint8, device=device)
    position = ref.begin
    while position < ref.end:
        aligned = position - position % _PAGE
        stop = min(ref.end, aligned + window_bytes)
        if stop <= position:
            stop = min(ref.end, position + window_bytes)
            aligned = position - position % _PAGE
        mapping = map_file_window(
            fd, stop - aligned, offset=aligned, access=mmap.ACCESS_COPY
        )
        try:
            _advise(mapping)
            chunk = torch.frombuffer(mapping, dtype=torch.uint8, count=stop - position, offset=position - aligned)
            target[position - ref.begin : stop - ref.begin].copy_(chunk)
            del chunk
        finally:
            mapping.close()
        position = stop
    value = target.view(ref.torch_dtype()).view(ref.torch_shape())
    if dtype is not None and value.dtype != dtype:
        value = value.to(dtype)
    return value


DeviceFor = Callable[[TensorRef], Union[str, torch.device]]
DtypeFor = Callable[[TensorRef], Optional[torch.dtype]]
GroupFor = Callable[[TensorRef], str]

_GRANULARITY = {
    "tensor": lambda ref: ref.name,
    "module": lambda ref: ref.name.rpartition(".")[0],
}


def _group_key(granularity) -> GroupFor:
    if callable(granularity):
        return granularity
    try:
        return _GRANULARITY[granularity]
    except KeyError:
        raise ValueError(f"granularity must be 'tensor', 'module' or a callable, got {granularity!r}.") from None


def read_tensors(
    refs: Iterable[TensorRef],
    *,
    device: Union[str, torch.device, DeviceFor] = "cpu",
    dtype: Union[None, torch.dtype, DtypeFor] = None,
    granularity: Union[str, GroupFor] = "module",
    zero_copy: bool = True,
    window_bytes: int = DEFAULT_WINDOW_BYTES,
) -> Iterator[Tuple[TensorRef, torch.Tensor]]:
    """Yield ``(ref, tensor)`` for ``refs`` through targeted mappings.

    ``device`` / ``dtype`` may be per-tensor callables (``dtype=None`` keeps
    the stored dtype). With ``zero_copy`` a CPU tensor at its stored dtype is a
    view of a mapping covering only its group; every other tensor is an owning
    copy. Mapped windows are capped at ``window_bytes`` for copies; zero-copy
    windows cover exactly their group (pages fault in on first touch).
    """

    device_for = device if callable(device) else (lambda _ref, _d=torch.device(device): _d)
    dtype_for = dtype if callable(dtype) else (lambda _ref, _t=dtype: _t)
    group_for = _group_key(granularity)

    groups: Dict[Tuple[str, str], List[TensorRef]] = {}
    for ref in refs:
        groups.setdefault((group_for(ref), ref.path), []).append(ref)

    for (_group, path), members in groups.items():
        members.sort(key=lambda ref: ref.begin)
        mapped, copied = [], []
        for ref in members:
            target = torch.device(device_for(ref))
            cast = dtype_for(ref)
            keeps_view = (
                zero_copy
                and target.type == "cpu"
                and (cast is None or cast == ref.torch_dtype())
                and ref.nbytes > 0
            )
            (mapped if keeps_view else copied).append((ref, target, cast))
        fd = os.open(path, os.O_RDONLY)
        try:
            if mapped:
                # One window for the group's zero-copy tensors; it lives exactly
                # as long as the tensors viewing it.
                start = min(ref.begin for ref, _, _ in mapped)
                stop = max(ref.end for ref, _, _ in mapped)
                aligned = start - start % _PAGE
                try:
                    window = map_file_window(
                        fd, stop - aligned, offset=aligned, access=mmap.ACCESS_COPY
                    )
                except OSError:
                    # e.g. vm.max_map_count exhausted: read these as copies.
                    copied = [(ref, target, cast) for ref, target, cast in mapped] + copied
                    mapped = []
            if mapped:
                _advise(window)
                for ref, _target, _cast in mapped:
                    view = _view(window, ref, ref.begin - aligned)
                    yield ref, view
                del window, view
            # A shared window only pays off for zero-copy views. Device copies
            # gain nothing from it, and a second copy out of one MAP_PRIVATE
            # window can take a pathological driver path (aarch64 GB10 with
            # CUDA 13.4: ~0.25 s/MiB, versus ~2 ms from a fresh mapping of the
            # same bytes). Map each accelerator copy exactly once instead.
            accelerator_copies = any(target.type != "cpu" for _ref, target, _cast in copied)
            copy_chunks = (
                ((path, ref.begin, ref.end, [ref]) for ref, _target, _cast in copied)
                if accelerator_copies
                else _windows([ref for ref, _, _ in copied], window_bytes, 0)
            )
            for _path, start, end, chunk in copy_chunks:
                wanted = {ref.name: (target, cast) for ref, target, cast in copied}
                if end - start > window_bytes or end == start:
                    for ref in chunk:
                        target, cast = wanted[ref.name]
                        if ref.nbytes == 0:
                            empty = torch.empty(ref.torch_shape(), dtype=ref.torch_dtype())
                            yield ref, _materialize(empty, target, cast)
                        else:
                            yield ref, _stream_large(fd, ref, target, cast, window_bytes)
                    continue
                aligned = start - start % _PAGE
                window = map_file_window(
                    fd, end - aligned, offset=aligned, access=mmap.ACCESS_COPY
                )
                try:
                    _advise(window)
                    for ref in chunk:
                        target, cast = wanted[ref.name]
                        view = _view(window, ref, ref.begin - aligned)
                        value = _materialize(view, target, cast)
                        del view
                        yield ref, value
                finally:
                    # Copies never alias the window, so it can go right away.
                    window.close()
        finally:
            os.close(fd)


def mapped_bytes(path: str) -> int:
    """Bytes of ``path`` currently mapped into this process (Linux ``/proc/self/maps``)."""

    real = os.path.realpath(path)
    total = 0
    try:
        with open("/proc/self/maps", encoding="utf-8") as handle:
            for line in handle:
                parts = line.split(None, 5)
                if len(parts) == 6 and parts[5].strip() == real:
                    low, high = (int(value, 16) for value in parts[0].split("-"))
                    total += high - low
    except OSError:
        return -1
    return total


# ---------------------------------------------------------------------------
# Drop-in ``safe_open`` over targeted mappings.
# ---------------------------------------------------------------------------

# Tensors below this size are copied instead of mapped: a mapping per tiny
# tensor buys nothing and would only spend ``vm.max_map_count``.
SMALL_TENSOR_BYTES = 1 << 20

def _read_one(ref: TensorRef, device: torch.device, *, rows: Optional[Tuple[int, int]] = None) -> torch.Tensor:
    """One tensor (or a leading-dim row range of it) through its own targeted window."""

    if rows is not None:
        start, stop = rows
        shape = ref.torch_shape()
        row_bytes = ref.nbytes // shape[0] if shape and shape[0] else 0
        ref = TensorRef(
            ref.name, ref.path, ref.dtype,
            (stop - start, *ref.shape[1:]), ref.begin + start * row_bytes, ref.begin + stop * row_bytes,
        )
    zero_copy = ref.nbytes >= SMALL_TENSOR_BYTES
    try:
        for _ref, tensor in read_tensors([ref], device=device, granularity="tensor", zero_copy=zero_copy):
            return tensor
    except OSError:
        if not zero_copy:
            raise
        # e.g. vm.max_map_count exhausted: an owning copy needs no lasting map.
        for _ref, tensor in read_tensors([ref], device=device, granularity="tensor", zero_copy=False):
            return tensor
    raise AssertionError("unreachable")


class _SafetensorsSlice:
    """``safe_open(...).get_slice(name)`` equivalent."""

    def __init__(self, ref: TensorRef, device: torch.device):
        self._ref = ref
        self._device = device

    def get_shape(self) -> List[int]:
        return list(self._ref.shape)

    def get_dtype(self) -> str:
        return self._ref.dtype

    def __getitem__(self, index) -> torch.Tensor:
        leading = index[0] if isinstance(index, tuple) and index else index
        rest = index[1:] if isinstance(index, tuple) else ()
        shape = self._ref.torch_shape()
        if shape and isinstance(leading, slice) and leading.step in (None, 1) and all(
            isinstance(part, slice) and part == slice(None) for part in rest
        ):
            start, stop, _ = leading.indices(shape[0])
            stop = max(start, stop)
            return _read_one(self._ref, self._device, rows=(start, stop))
        return _read_one(self._ref, self._device)[index]


class SafetensorsHandle:
    """``safetensors.safe_open`` replacement: validated, targeted, lifetime-bound.

    Every ``get_tensor`` maps only that tensor's bytes; a CPU tensor >= 1 MiB is
    a zero-copy view whose mapping is released when the tensor is freed, smaller
    tensors and non-CPU reads are owning copies. Closing the handle releases
    nothing that is still in use, because nothing whole-file is held.
    """

    def __init__(self, path, framework: str = "pt", device="cpu"):
        if framework not in ("pt", "torch", "pytorch"):
            raise ValueError(f"weight_loader.safe_open supports framework='pt' only, got {framework!r}.")
        if isinstance(device, int) and not isinstance(device, bool):
            device = torch.device("cuda", device)
        self._device = torch.device(device)
        self._index = CheckpointIndex([os.fspath(path)])
        from .safety import parse_safetensors

        self._metadata = parse_safetensors(os.fspath(path)).metadata

    def __enter__(self) -> "SafetensorsHandle":
        return self

    def __exit__(self, *exc) -> None:
        return None

    def keys(self) -> List[str]:
        return list(self._index.keys())

    def metadata(self) -> Optional[Dict[str, str]]:
        return None if self._metadata is None else dict(self._metadata)

    def get_tensor(self, name: str) -> torch.Tensor:
        return _read_one(self._index[name], self._device)

    def get_slice(self, name: str) -> _SafetensorsSlice:
        return _SafetensorsSlice(self._index[name], self._device)


def safe_open(path, framework: str = "pt", device="cpu") -> SafetensorsHandle:
    """Drop-in for ``safetensors.safe_open`` that never maps a whole file."""

    return SafetensorsHandle(path, framework=framework, device=device)
