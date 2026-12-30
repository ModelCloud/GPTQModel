# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import copy
import hashlib
import json
import os
import shutil
import tempfile
import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch

from ..utils._xxh3 import xxh3_128_file as _xxh3_128_file
from ..utils.safe import safetensors_save_file as save_safetensors_file
from ..weight_loader import safe_open  # targeted mmaps, never a whole shard


class CapturedAttnMasks(Sequence):
    """Decoder masks with compact per-batch keep masks from the same capture."""

    def __init__(self):
        self._entries = []

    def __len__(self):
        return len(self._entries)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [attention_mask for attention_mask, _ in self._entries[index]]
        return self._entries[index][0]

    def capture(self, attention_mask, keep_mask):
        self._entries.append((attention_mask, keep_mask))

    @staticmethod
    def keep_for_batch(masks, batch_index):
        if isinstance(masks, CapturedAttnMasks):
            return masks._entries[batch_index][1]
        return None

    def copy_for_consumer(self, memo=None):
        """Return independent containers that alias the captured mask storage."""

        if memo is None:
            memo = {}
        copied = CapturedAttnMasks()
        for attention_mask, keep_mask in self._entries:
            copied._entries.append(
                (
                    _alias_capture_storage(attention_mask, memo),
                    _alias_capture_storage(keep_mask, memo),
                )
            )
        return copied


@dataclass
class InputCache:
    """Stores captured layer inputs and per-batch kwargs for replayed forwards."""

    layer_inputs: List[List[torch.Tensor]]
    layer_input_kwargs: List[Dict[str, torch.Tensor]]
    # One entry per captured batch, parallel to `layer_inputs`. The entry is
    # `None` when that batch's first decoder layer received no explicit
    # `position_ids` (for example a Qwen3-VL row whose mRoPE ids are carried
    # by the rotary embeddings); replay then omits the kwarg so the layer
    # takes the same default it took during capture (#6355).
    position_ids: List[Optional[torch.Tensor]]
    attention_masks: Sequence[torch.Tensor]
    src_inputs: Optional[List[List[torch.Tensor]]] = None
    # Concurrent module-tree branches are replayed independently.  The first
    # layer of each branch maps to the cache captured by that branch's own
    # calibration forward, so a vision stack never consumes the text decoder's
    # last hidden state.  None keeps the historical single-stack behavior.
    branch_first_layer_inputs: Optional[Dict[int, "InputCache"]] = None

    def __post_init__(self):
        if self.src_inputs is None:
            self.src_inputs = list(self.layer_inputs) if self.layer_inputs is not None else []

    def module_kwargs(self):
        """Returns the replay kwargs that are shared across cached module calls."""

        result = {}
        result["position_ids"] = self.position_ids
        result["attention_masks"] = self.attention_masks
        return result

    def copy_for_consumer(self, memo=None):
        """Clone the cache containers while sharing read-only tensor storage.

        ``ModuleLooper`` hands a completed native capture to the following
        GPTQ-family processor.  ``copy.deepcopy`` used to duplicate every
        hidden state, mask and position tensor, doubling the live capture for
        the whole replay.  The processors only mutate the surrounding lists
        and dictionaries; the captured tensors are read-only.  This method
        gives each consumer its own containers and distinct tensor objects
        that share the source storage, so the two streams cannot overwrite
        each other's list slots or kwargs while their activation bytes remain
        one copy.
        """

        if memo is None:
            memo = {}
        return InputCache(
            layer_inputs=_alias_capture_storage(self.layer_inputs, memo),
            layer_input_kwargs=_alias_capture_storage(self.layer_input_kwargs, memo),
            position_ids=_alias_capture_storage(self.position_ids, memo),
            attention_masks=_alias_capture_storage(self.attention_masks, memo),
            src_inputs=_alias_capture_storage(self.src_inputs, memo),
            branch_first_layer_inputs=_alias_capture_storage(
                self.branch_first_layer_inputs, memo
            ),
        )

    def reuse_captured_keep_masks(self, fresh: "InputCache") -> None:
        """Attach compact masks from the fresh capture to matching restored masks."""
        captured = fresh.attention_masks
        if isinstance(captured, CapturedAttnMasks) and len(captured) == len(self.attention_masks):
            restored = CapturedAttnMasks()
            for index, mask in enumerate(self.attention_masks):
                keep = CapturedAttnMasks.keep_for_batch(captured, index)
                fresh_mask = captured[index]
                if (
                    keep is not None and torch.is_tensor(mask) and torch.is_tensor(fresh_mask)
                    and mask.device == fresh_mask.device and mask.dtype == fresh_mask.dtype
                    and torch.equal(mask, fresh_mask)
                ):
                    restored.capture(mask, keep)
                else:
                    restored.capture(mask, None)
            self.attention_masks = restored

        fresh_branches = fresh.branch_first_layer_inputs or {}
        for index, decoded in (self.branch_first_layer_inputs or {}).items():
            if index in fresh_branches:
                decoded.reuse_captured_keep_masks(fresh_branches[index])

    def cleanup(self):
        """Release captured tensors so a per-layer caller can reclaim them.

        Staged GSQ keeps one captured input cache alive per decoder block.
        ``quantize_llama_gsq_model`` releases each cache in a ``finally`` block
        once its block is written, but only for caches that expose
        ``cleanup``. Without this method the guard silently matched nothing and
        GPU-resident captures accumulated for the whole model: at paper scale
        one block's capture is ~69 GB, so the run exhausted a 287 GiB device
        part-way through the blocks even though each block in isolation fits.
        """

        self.layer_inputs = []
        self.layer_input_kwargs = []
        self.position_ids = []
        self.attention_masks = []
        self.src_inputs = []
        if self.branch_first_layer_inputs:
            for branch_cache in self.branch_first_layer_inputs.values():
                branch_cache.cleanup()
            self.branch_first_layer_inputs = None


def _alias_capture_storage(value: Any, memo: Optional[Dict[int, Any]] = None) -> Any:
    """Clone capture containers while sharing tensor storage between streams.

    Captured activations, masks and position tensors are read-only after the
    capture forward.  The native and quantized processors need independent
    list/dict slots so each pass can consume or replace its own frontier, but
    duplicating the tensor bytes is pure scratch.  Tensor leaves therefore get
    a distinct ``Tensor`` object (``detach`` shares storage) and containers are
    recreated recursively.  Non-tensor leaves keep normal ``deepcopy``
    semantics.
    """

    if memo is None:
        memo = {}

    if isinstance(value, torch.Tensor):
        key = id(value)
        cached = memo.get(key)
        if cached is not None:
            return cached
        if value.requires_grad:
            # Captured inference tensors never require grad; keep autograd
            # metadata intact if a caller supplies one anyway.
            alias = value.detach().clone().requires_grad_(True)
        else:
            alias = value.detach()
        memo[key] = alias
        return alias

    if isinstance(value, CapturedAttnMasks):
        return value.copy_for_consumer(memo)
    if isinstance(value, InputCache):
        return value.copy_for_consumer(memo)

    if isinstance(value, list):
        return [_alias_capture_storage(item, memo) for item in value]
    if isinstance(value, tuple):
        items = tuple(_alias_capture_storage(item, memo) for item in value)
        if hasattr(value, "_fields"):
            return type(value)(*items)
        return items
    if isinstance(value, dict):
        return {
            _alias_capture_storage(key, memo): _alias_capture_storage(item, memo)
            for key, item in value.items()
        }

    # Disk-backed sequences are immutable, and custom leaves such as
    # dataclasses or enum values keep their normal deepcopy behavior.
    return copy.deepcopy(value)


_DISK_BATCH_SCHEMA = "gptqmodel.disk-backed-layer-outputs"
_DISK_BATCH_SCHEMA_VERSION = 1


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _atomic_safetensors_file(
    path: Path, tensors: dict[str, torch.Tensor], durable: bool = True
) -> None:
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as output:
        temporary = Path(output.name)
    try:
        save_safetensors_file(tensors, temporary)
        if durable:
            with temporary.open("rb") as source:
                os.fsync(source.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _contained_path(root: Path, name: Any) -> Path:
    """Resolve a manifest-relative shard path and reject escapes."""

    if not isinstance(name, str) or not name:
        raise ValueError("disk-backed layer output shard path is invalid")
    raw = root / name
    if raw.is_symlink():
        raise ValueError("disk-backed layer output shard is a symlink")
    candidate = raw.resolve()
    root = root.resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise ValueError("disk-backed layer output shard path escapes its root")
    return candidate


def _atomic_json(path: Path, value: dict[str, Any], durable: bool = True) -> None:
    encoded = _canonical_json(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary = Path(output.name)
            output.write(encoded)
            output.flush()
            os.chmod(temporary, 0o644)
            if durable:
                os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _fsync_directory(path: Path) -> None:
    if os.name != "posix":
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class DiskBackedLayerOutputSequence(Sequence[List[torch.Tensor]]):
    """Random-access tensor batches stored in content-checked shards."""

    def __init__(
        self,
        root: Optional[Path],
        manifest: dict[str, Any],
        devices: Optional[List[torch.device]] = None,
        path_resolver: Optional[Callable[[str], Path]] = None,
    ):
        self.root = root
        self.manifest = manifest
        self._path_resolver = path_resolver
        self._shards = list(manifest["shards"])
        self._checkpoint_digests: dict[Path, tuple[tuple[int, ...], str]] = {}
        self._batch_count = int(manifest["batch_count"])
        self._shard_batches = int(manifest["shard_batches"])
        self._row_counts = [0] * self._batch_count
        for shard in self._shards:
            start = int(shard["start"])
            for offset, shape in enumerate(shard["shapes"]):
                self._row_counts[start + offset] = int(shape[0])
        if any(count < 0 for count in self._row_counts):
            raise ValueError("disk-backed layer output manifest has invalid rows")
        # The device each batch was written from; a reopened sequence reads CPU.
        self._devices = devices or [torch.device("cpu")] * self._batch_count

    def __deepcopy__(self, memo):
        # Immutable files: a copy shares them, and sharing keeps them alive.
        return self

    @classmethod
    def open(
        cls,
        root: str | os.PathLike,
        *,
        verify_hashes: bool = True,
        devices: Optional[List[torch.device]] = None,
        path_resolver: Optional[Callable[[str], Path]] = None,
    ):
        """Optionally skip eager hashes; every later batch read still verifies its shard."""

        root = Path(root).resolve()
        manifest_path = root / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("cannot read disk-backed layer output manifest") from error
        cls._validate_manifest(
            manifest,
            root=root,
            verify_hashes=verify_hashes,
            path_resolver=path_resolver,
        )
        return cls(root, manifest, devices, path_resolver)

    @classmethod
    def from_manifest(
        cls,
        manifest: dict[str, Any],
        *,
        devices: Optional[List[torch.device]] = None,
        path_resolver: Callable[[str], Path],
        verify_hashes: bool = False,
    ):
        """Reopen a checkpoint-owned manifest whose shards live elsewhere."""

        cls._validate_manifest(
            manifest,
            root=None,
            verify_hashes=verify_hashes,
            path_resolver=path_resolver,
        )
        return cls(None, manifest, devices, path_resolver)

    @staticmethod
    def _validate_manifest(
        manifest: dict[str, Any],
        *,
        root: Optional[Path],
        verify_hashes: bool,
        path_resolver: Optional[Callable[[str], Path]],
    ) -> None:
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema") != _DISK_BATCH_SCHEMA
            or manifest.get("schema_version") != _DISK_BATCH_SCHEMA_VERSION
            or manifest.get("status") != "complete"
            or manifest.get("hash_algorithm") != "xxh3-128"
            or not isinstance(manifest.get("shards"), list)
        ):
            raise ValueError("disk-backed layer output manifest is malformed")
        digest = manifest.get("manifest_sha256")
        body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        import hashlib

        if digest != hashlib.sha256(_canonical_json(body)).hexdigest():
            raise ValueError("disk-backed layer output manifest digest differs")
        expected_start = 0
        for shard in manifest["shards"]:
            if path_resolver is not None:
                try:
                    path = path_resolver(shard.get("path"))
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(
                        "disk-backed layer output shard set is malformed"
                    ) from error
            else:
                try:
                    path = _contained_path(root, shard.get("path"))
                except ValueError as error:
                    raise ValueError(
                        "disk-backed layer output shard set is malformed"
                    ) from error
            shapes = shard.get("shapes")
            if (
                not path.is_file()
                or shard.get("start") != expected_start
                or not isinstance(shapes, list)
                or not shapes
            ):
                raise ValueError("disk-backed layer output shard set is malformed")
            expected_start += len(shapes)
            if verify_hashes and _xxh3_128_file(path) != shard.get("xxh3_128"):
                raise ValueError("disk-backed layer output shard hash differs")
        if expected_start != manifest.get("batch_count"):
            raise ValueError("disk-backed layer output coverage is incomplete")

    def __len__(self) -> int:
        return self._batch_count

    @property
    def row_counts(self) -> list[int]:
        return list(self._row_counts)

    @property
    def devices(self) -> list[torch.device]:
        return list(self._devices)

    def shard_path(self, shard: dict[str, Any]) -> Path:
        if self._path_resolver is not None:
            return self._path_resolver(shard["path"])
        return _contained_path(self.root, shard["path"])

    def checkpoint_shard_digest(self, path: Path) -> str:
        """SHA-256 of a finalized shard, reused while the file identity matches."""

        def identity(stat: os.stat_result) -> tuple[int, ...]:
            return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

        current = identity(path.stat())
        cached = self._checkpoint_digests.get(path)
        if cached is not None and current == cached[0]:
            return cached[1]

        with path.open("rb") as stream:
            before = identity(os.fstat(stream.fileno()))
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            after = identity(os.fstat(stream.fileno()))
        if before != after or after != identity(path.stat()):
            raise ValueError("disk-backed calibration shard changed during checkpoint capture")
        self._checkpoint_digests[path] = (after, digest)
        return digest

    def batch_placement(self, index: int) -> tuple[bool, torch.device]:
        """Return one batch's presence and device without opening its shard.

        ``open()`` validated the manifest, so every declared batch is present,
        and ``__getitem__`` returns it on its recorded device. Multi-device
        scheduling can therefore place a batch from this metadata instead of
        materializing it; reading a batch opens its shard and hashes the whole
        file.
        """

        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._row_counts[index] == 0:
            # A legitimate early stop records an explicit empty batch so the
            # positional contract is preserved without inventing a tensor.
            return False, None
        return True, self._devices[index]

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            return [self[item] for item in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard_index = index // self._shard_batches
        shard = self._shards[shard_index]
        path = self.shard_path(shard)
        with safe_open(path, framework="pt", device="cpu") as source:
            tensor = source.get_tensor(
                "hidden"
                if self._shard_batches == 1
                else f"batch_{index:09d}"
            )
        # open() checks the manifest's shards once, but replay may access a
        # shard much later. Check the bytes read for this access before issuing
        # its tensor to the caller, including sequences returned by finalize().
        if _xxh3_128_file(path) != shard["xxh3_128"]:
            raise ValueError("disk-backed layer output shard hash differs")
        expected_shape = tuple(shard["shapes"][index - int(shard["start"])])
        if tuple(tensor.shape) != expected_shape:
            raise ValueError("disk-backed layer output tensor shape differs")
        if expected_shape[0] == 0:
            return []
        return [tensor.to(self._devices[index])]


@dataclass(frozen=True)
class _StagedLayerOutputBatch:
    path: Path
    xxh3_128: str


class _EmptyLayerOutputBatch:
    """An early-stopped batch: a real slot with no tensor payload."""


class DiskBackedLayerOutputWriter:
    """Bounded, crash-consistent collector for a layer's replay outputs."""

    def __init__(
        self,
        root: str | os.PathLike,
        *,
        layer_index: int,
        expected_batches: int,
        provenance: dict[str, Any],
        shard_batches: int = 128,
        on_finalize: Callable[["DiskBackedLayerOutputSequence"], None] | None = None,
        durable: bool = True,
    ) -> None:
        """``durable=False`` is scratch space: no fsync and no resume journal."""

        if layer_index < 0 or expected_batches <= 0 or shard_batches <= 0:
            raise ValueError("disk-backed output geometry must be positive")
        if not isinstance(provenance, dict) or not provenance:
            raise ValueError("disk-backed outputs require provenance")
        if on_finalize is not None and not callable(on_finalize):
            raise TypeError("disk-backed output finalizer must be callable")
        self.parent = Path(root).expanduser().resolve()
        self.parent.mkdir(parents=True, exist_ok=True)
        self.destination = self.parent / f"layer-{layer_index:06d}"
        self.temporary = self.parent / f".layer-{layer_index:06d}.partial"
        self.layer_index = int(layer_index)
        self.expected_batches = int(expected_batches)
        self.provenance = json.loads(json.dumps(provenance, sort_keys=True))
        self.shard_batches = int(shard_batches)
        self.durable = durable
        self._pending: dict[
            int, dict[int, torch.Tensor | _StagedLayerOutputBatch | _EmptyLayerOutputBatch]
        ] = {}
        self._shards: dict[int, dict[str, Any]] = {}
        self._committed_indices: set[int] = set()
        self._devices: dict[int, torch.device] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._complete: DiskBackedLayerOutputSequence | None = None
        self._on_finalize = on_finalize
        self._on_finalize_called = False
        self._scratch_cleanup: weakref.finalize | None = None

        if self.destination.exists():
            complete = DiskBackedLayerOutputSequence.open(
                self.destination, verify_hashes=True
            )
            manifest = complete.manifest
            if (
                manifest.get("layer_index") != self.layer_index
                or manifest.get("batch_count") != self.expected_batches
                or manifest.get("shard_batches") != self.shard_batches
                or manifest.get("provenance") != self.provenance
            ):
                raise ValueError("completed disk-backed layer output identity differs")
            self._complete = complete
            self._committed_indices.update(range(self.expected_batches))
            return

        self.temporary.mkdir(exist_ok=True)
        progress_path = self.temporary / "progress.json"
        if progress_path.exists():
            self._restore_progress(progress_path)
        else:
            self._write_progress()
        # Only complete shards occur in progress.json. A previous run may have
        # left uncommitted batch spills after abort or an interrupted put().
        self._discard_uncommitted_stages()

    def __len__(self) -> int:
        return self.expected_batches

    @property
    def row_counts(self) -> list[int]:
        if self._complete is None:
            raise RuntimeError("disk-backed outputs are not finalized")
        return self._complete.row_counts

    @property
    def committed_indices(self) -> frozenset[int]:
        """Batches already durable and safe for the executor to skip."""

        with self._lock:
            return frozenset(self._committed_indices)

    def _progress_body(self) -> dict[str, Any]:
        return {
            "schema": _DISK_BATCH_SCHEMA,
            "schema_version": _DISK_BATCH_SCHEMA_VERSION,
            "status": "partial",
            "hash_algorithm": "xxh3-128",
            "layer_index": self.layer_index,
            "batch_count": self.expected_batches,
            "shard_batches": self.shard_batches,
            "provenance": self.provenance,
            "shards": [self._shards[index] for index in sorted(self._shards)],
        }

    def _write_progress(self) -> None:
        if not self.durable:
            return
        _atomic_json(self.temporary / "progress.json", self._progress_body())
        _fsync_directory(self.temporary)

    def _restore_progress(self, path: Path) -> None:
        try:
            progress = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("cannot read disk-backed output progress") from error
        expected = self._progress_body()
        for key in (
            "schema",
            "schema_version",
            "status",
            "hash_algorithm",
            "layer_index",
            "batch_count",
            "shard_batches",
            "provenance",
        ):
            if progress.get(key) != expected[key]:
                raise ValueError("disk-backed output progress identity differs")
        shards = progress.get("shards")
        if not isinstance(shards, list):
            raise ValueError("disk-backed output progress has no shard list")
        for shard in shards:
            start = shard.get("start")
            shapes = shard.get("shapes")
            if (
                isinstance(start, bool)
                or not isinstance(start, int)
                or start < 0
                or start % self.shard_batches
                or not isinstance(shapes, list)
                or not shapes
            ):
                raise ValueError("disk-backed output progress shard is malformed")
            shard_index = start // self.shard_batches
            expected_count = min(
                self.shard_batches, self.expected_batches - start
            )
            try:
                file_path = _contained_path(self.temporary, shard.get("path"))
            except ValueError as error:
                raise ValueError(
                    "disk-backed output progress shard differs"
                ) from error
            if (
                len(shapes) != expected_count
                or not file_path.is_file()
                or _xxh3_128_file(file_path) != shard.get("xxh3_128")
                or shard_index in self._shards
            ):
                raise ValueError("disk-backed output progress shard differs")
            self._shards[shard_index] = shard
            self._committed_indices.update(range(start, start + expected_count))

    def _staged_batch_path(self, index: int) -> Path:
        return self.temporary / f"pending-{index:09d}.safetensors"

    def _discard_uncommitted_stages(self) -> None:
        for pattern in ("pending-*.safetensors", ".pending-*.tmp"):
            for path in self.temporary.glob(pattern):
                path.unlink()

    @staticmethod
    def _pending_tensor(
        value: torch.Tensor | _StagedLayerOutputBatch | _EmptyLayerOutputBatch,
    ) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, _EmptyLayerOutputBatch):
            # safetensors accepts a zero-row tensor; readers map it back to [].
            return torch.empty(0)
        with safe_open(value.path, framework="pt", device="cpu") as source:
            tensor = source.get_tensor("hidden")
        if _xxh3_128_file(value.path) != value.xxh3_128:
            raise ValueError("disk-backed output pending batch hash differs")
        return tensor

    def _flush_shard(self, shard_index: int) -> None:
        pending = self._pending.get(shard_index)
        if not pending:
            return
        start = shard_index * self.shard_batches
        count = min(self.shard_batches, self.expected_batches - start)
        expected_indices = set(range(start, start + count))
        if set(pending) != expected_indices:
            return
        filename = f"outputs-{shard_index:06d}.safetensors"
        final_path = self.temporary / filename
        batches = [
            self._pending_tensor(pending[index])
            for index in range(start, start + count)
        ]
        ordered = (
            {"hidden": batches[0]}
            if self.shard_batches == 1
            else {
                f"batch_{index:09d}": batch
                for index, batch in zip(range(start, start + count), batches)
            }
        )
        _atomic_safetensors_file(final_path, ordered, self.durable)
        record = {
            "path": filename,
            "start": start,
            "shapes": [list(batch.shape) for batch in batches],
            "dtype": str(batches[0].dtype),
            "bytes": final_path.stat().st_size,
            "xxh3_128": _xxh3_128_file(final_path),
        }
        self._shards[shard_index] = record
        self._write_progress()
        self._committed_indices.update(expected_indices)
        del self._pending[shard_index]
        for value in pending.values():
            if isinstance(value, _StagedLayerOutputBatch):
                value.path.unlink(missing_ok=True)

    def put(
        self, index: int, value: List[torch.Tensor], *, restore_device: torch.device | None = None
    ) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("disk-backed output writer is closed")
            if not 0 <= index < self.expected_batches:
                raise IndexError(index)
            if index in self._committed_indices:
                return
            if isinstance(value, list) and not value:
                self._put_empty_locked(index)
                return
            if (
                not isinstance(value, list)
                or len(value) != 1
                or not isinstance(value[0], torch.Tensor)
            ):
                raise TypeError("disk-backed output writer requires one tensor batch")
            self._devices[index] = restore_device if restore_device is not None else value[0].device
            tensor = value[0].detach().to(device="cpu").contiguous()
            if tensor.ndim == 0 or int(tensor.shape[0]) <= 0:
                raise ValueError("disk-backed output batch has no rows")
            shard_index = index // self.shard_batches
            pending = self._pending.get(shard_index)
            if pending is not None and index in pending:
                raise RuntimeError("disk-backed output batch was written twice")
            # A one-batch shard flushes immediately. Multi-batch shards spill
            # each arrival, so many incomplete shards cannot retain activations.
            pending_value: torch.Tensor | _StagedLayerOutputBatch = tensor
            if self.shard_batches > 1:
                path = self._staged_batch_path(index)
                _atomic_safetensors_file(path, {"hidden": tensor}, self.durable)
                pending_value = _StagedLayerOutputBatch(path, _xxh3_128_file(path))
            self._pending.setdefault(shard_index, {})[index] = pending_value
            self._flush_shard(shard_index)

    def _put_empty_locked(self, index: int) -> None:
        """Record one legitimate early-stopped batch without a tensor payload."""

        shard_index = index // self.shard_batches
        pending = self._pending.get(shard_index)
        if pending is not None and index in pending:
            return
        self._devices[index] = torch.device("cpu")
        self._pending.setdefault(shard_index, {})[index] = _EmptyLayerOutputBatch()
        self._flush_shard(shard_index)

    def put_empty(self, index: int) -> None:
        """Record an explicit empty batch slot, idempotently."""

        with self._lock:
            if self._closed:
                raise RuntimeError("disk-backed output writer is closed")
            if not 0 <= index < self.expected_batches:
                raise IndexError(index)
            if index in self._committed_indices:
                return
            self._put_empty_locked(index)

    def fill_missing(self) -> None:
        """Give every unwritten slot an explicit empty batch before finalize."""

        with self._lock:
            for index in range(self.expected_batches):
                if index in self._committed_indices:
                    continue
                if index in self._pending.get(index // self.shard_batches, {}):
                    continue
                self._put_empty_locked(index)

    def append(self, value: List[torch.Tensor]) -> None:
        # Sequential ForwardExecutor compatibility.
        with self._lock:
            index = len(self._committed_indices) + sum(
                len(values) for values in self._pending.values()
            )
            self.put(index, value)

    def finalize(self) -> DiskBackedLayerOutputSequence:
        with self._lock:
            if self._complete is not None:
                self._closed = True
                return self._notify_finalized()
            for shard_index in list(self._pending):
                self._flush_shard(shard_index)
            if len(self._committed_indices) != self.expected_batches or self._pending:
                raise RuntimeError(
                    "disk-backed layer output coverage is incomplete: "
                    f"actual={len(self._committed_indices)} "
                    f"expected={self.expected_batches}"
                )
            body = self._progress_body()
            body["status"] = "complete"
            import hashlib

            body["manifest_sha256"] = hashlib.sha256(
                _canonical_json(body)
            ).hexdigest()
            _atomic_json(self.temporary / "manifest.json", body, self.durable)
            if self.durable:
                _fsync_directory(self.temporary)
            os.replace(self.temporary, self.destination)
            # Drop the partial marker only after the rename commits. A crash
            # before this point leaves progress.json behind, so a retry can
            # restore the completed shards instead of recomputing them.
            (self.destination / "progress.json").unlink(missing_ok=True)
            if self.durable:
                _fsync_directory(self.destination)
                _fsync_directory(self.parent)
            cpu = torch.device("cpu")
            self._complete = DiskBackedLayerOutputSequence.open(
                self.destination,
                verify_hashes=False,
                devices=[
                    self._devices.get(index, cpu)
                    for index in range(self.expected_batches)
                ],
            )
            self._closed = True
            return self._notify_finalized()

    def _notify_finalized(self) -> DiskBackedLayerOutputSequence:
        if self._complete is None:
            raise RuntimeError("disk-backed outputs are not finalized")
        if self._on_finalize is not None and not self._on_finalize_called:
            self._on_finalize(self._complete)
            self._on_finalize_called = True
        return self._complete

    def abort(self) -> None:
        with self._lock:
            self._pending.clear()
            self._closed = True
            if self._scratch_cleanup is not None:
                self._scratch_cleanup()
            else:
                # Durable shards and their progress manifest survive an abort.
                self._discard_uncommitted_stages()


def spill_writer(
    spill_path: str | os.PathLike, *, layer_index: int, expected_batches: int
) -> DiskBackedLayerOutputWriter:
    """Collect one pass's layer inputs under ``CalibrationConfig.spill_path``.

    Each writer owns a private directory, so two passes over the same layer
    never share files. The directory is deleted with the finalized sequence,
    or with the writer when a failed pass never finalizes it.
    """

    os.makedirs(spill_path, exist_ok=True)
    # Resolve once: the finalizers below may run after the process changed
    # directory, and a relative root would then name the wrong tree.
    root = Path(
        tempfile.mkdtemp(prefix=f"layer-{layer_index:06d}-", dir=spill_path)
    ).resolve()

    def adopt(sequence: DiskBackedLayerOutputSequence) -> None:
        unfinished.detach()
        weakref.finalize(sequence, shutil.rmtree, root, True)

    try:
        writer = DiskBackedLayerOutputWriter(
            root,
            layer_index=layer_index,
            expected_batches=expected_batches,
            provenance={"source": "CalibrationConfig.spill_path"},
            shard_batches=1,
            on_finalize=adopt,
            durable=False,
        )
    except BaseException:
        # The writer owns the directory from here on; a rejected geometry
        # would otherwise leave an empty scratch directory behind.
        shutil.rmtree(root, True)
        raise
    unfinished = weakref.finalize(writer, shutil.rmtree, root, True)
    writer._scratch_cleanup = unfinished
    return writer
