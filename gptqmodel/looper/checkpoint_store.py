# SPDX-License-Identifier: Apache-2.0
"""Transactional, content-addressed checkpoint storage, independent of the looper.

Only CURRENT publishes a generation. Directory listings are never recovery
candidates: they may contain writes from an interrupted transaction. A manifest
names *all* artifacts needed by its continuation, including earlier layers.
"""

import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import get_ident
from uuid import uuid4

import pcre

from .._file_lock import FileLock


class CheckpointError(RuntimeError):
    pass


class CheckpointCorrupt(CheckpointError):
    pass


@dataclass(frozen=True)
class CheckpointConfig:
    path: str | Path = "auto"
    resume: str = "auto"
    # "layer:<n>" commits after every n layers; "subset:<n>" also plans one
    # step per module subset, so at most one subset is lost on a crash.
    interval: str = "layer:1"
    # Persist each module's result inside the running subset as soon as it is
    # solved; a resume skips process() for modules whose inputs are unchanged.
    module_results: bool = False
    keep_last: int = 2
    strict_device_check: bool = True
    # Checkpointed runs must rebuild the same shuffled calibration batch order.
    calibration_shuffle_seed: int = 0
    _resolved_path: str | Path | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self):
        if type(self.calibration_shuffle_seed) is not int:
            raise ValueError("calibration_shuffle_seed must be an integer")
        if type(self.strict_device_check) is not bool:
            raise ValueError("strict_device_check must be a boolean")
        if self.resume not in {"auto", "required", "never"}:
            raise ValueError("resume must be auto, required, or never")
        if not isinstance(self.interval, str):
            raise ValueError(  # noqa: TRY004 - preserve config validation API
                "interval must be a string such as 'layer:1'"
            )
        match = pcre.fullmatch(r"(layer|subset):(\d+)", self.interval.strip())
        if match is None or int(match.group(2)) < 1:
            raise ValueError(
                "interval must use the form 'layer:<positive integer>' or "
                "'subset:<positive integer>'"
            )
        if type(self.module_results) is not bool:
            raise ValueError("module_results must be a boolean")
        if self.module_results and match.group(0) != "subset:1":
            raise ValueError("module_results requires interval='subset:1'")
        if type(self.keep_last) is not int or self.keep_last < 2:
            raise ValueError("keep_last must be at least two")
        if not str(self.path):
            raise ValueError("checkpoint path cannot be empty")

    @property
    def subset_steps(self) -> bool:
        """Whether the execution plan carries one step per module subset."""
        return self.interval.strip().startswith("subset:")

    @property
    def interval_steps(self) -> int:
        """Return the number of planned steps between commits."""
        return int(self.interval.split(":", 1)[1])

    def resolve_path(self, offload_path: str | Path) -> str | Path:
        """Resolve ``auto`` once and retain the checkpoint root across retries."""
        if self.path != "auto":
            return self.path
        if self._resolved_path is None:
            if offload_path is None or not str(offload_path):
                raise ValueError(
                    "checkpoint path='auto' requires quantize_config.offload_to_disk_path"
                )
            object.__setattr__(self, "_resolved_path", offload_path)
        return self._resolved_path


def _json(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _sync_directory(path):
    # Do not silently promise host-crash durability on unsupported filesystems.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class CheckpointStore:
    VERSION = 1

    def __init__(self, config: CheckpointConfig, *, identity_projection=None):
        self.config = config
        self._identity_projection = identity_projection or (lambda identity: identity)
        self.root = Path(config.path).absolute()
        self._lease = None
        self._owner = None
        self._identity = None
        self._cursor = -1
        self._verified_continuations = {}
        self._verified_objects = {}

    def __enter__(self):
        if self._lease is not None:
            raise CheckpointError("checkpoint lease is already held")
        missing = []
        parent = self.root
        while not parent.exists():
            missing.append(parent)
            parent = parent.parent
        self.root.mkdir(parents=True, exist_ok=True)
        for directory in reversed(missing):
            _sync_directory(directory.parent)
        lease = FileLock(self.root / "writer.lock", timeout=0)
        try:
            lease.acquire()
        except TimeoutError as exc:
            raise CheckpointError(
                "another writer owns this checkpoint directory"
            ) from exc
        self._lease, self._owner = lease, get_ident()
        self._identity = None
        self._cursor = -1
        self._verified_continuations = {}
        self._verified_objects = {}
        try:
            (self.root / "objects").mkdir(exist_ok=True)
            _sync_directory(self.root)
            _sync_directory(self.root.parent)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        self._check_owner()
        self._lease.release()
        self._lease = self._owner = None

    def _check_owner(self):
        if self._lease is None or self._owner != get_ident():
            raise CheckpointError(
                "checkpoint operations require the lease-owning thread"
            )

    @staticmethod
    def _signature(stat):
        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )

    def _remember_object(self, digest, path):
        self._verified_objects[digest] = self._signature(path.stat())

    def _atomic_write(self, destination, data):
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
            _sync_directory(destination.parent)
        finally:
            temporary.unlink(missing_ok=True)

    @contextmanager
    def stage(self):
        """Yield a private path for streaming an object into the store."""
        self._check_owner()
        path = self.root / f".{uuid4().hex}.tmp"
        try:
            yield path
        finally:
            path.unlink(missing_ok=True)

    def put(self, data: bytes) -> str:
        """Persist an immutable object; publishing its reference is separate."""
        self._check_owner()
        digest = hashlib.sha256(data).hexdigest()
        path = self.root / "objects" / digest
        if path.exists():
            try:
                self.object_path(digest)
            except CheckpointCorrupt:
                # Recomputed content may repair a damaged object, but can never
                # change the bytes promised by this content-addressed name.
                self._atomic_write(path, data)
                self._remember_object(digest, path)
        else:
            self._atomic_write(path, data)
            self._remember_object(digest, path)
        return digest

    def get(self, digest: str) -> bytes:
        self._check_owner()
        if not isinstance(digest, str) or pcre.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise CheckpointCorrupt("invalid object reference")
        try:
            data = (self.root / "objects" / digest).read_bytes()
        except FileNotFoundError as exc:
            raise CheckpointCorrupt(f"missing checkpoint object {digest}") from exc
        if hashlib.sha256(data).hexdigest() != digest:
            raise CheckpointCorrupt(f"checksum mismatch for checkpoint object {digest}")
        return data

    def object_path(self, digest: str) -> Path:
        """Verify an object without allocating its tensor payload in memory."""
        self._check_owner()
        if not isinstance(digest, str) or pcre.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise CheckpointCorrupt("invalid object reference")
        path = self.root / "objects" / digest
        try:
            signature = self._signature(path.stat())
        except FileNotFoundError as exc:
            raise CheckpointCorrupt(f"missing checkpoint object {digest}") from exc
        if self._verified_objects.get(digest) == signature:
            return path
        try:
            with path.open("rb") as stream:
                before = self._signature(os.fstat(stream.fileno()))
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
                after = self._signature(os.fstat(stream.fileno()))
        except FileNotFoundError as exc:
            raise CheckpointCorrupt(f"missing checkpoint object {digest}") from exc
        if actual != digest:
            raise CheckpointCorrupt(f"checksum mismatch for checkpoint object {digest}")
        # Cache the signature of the inode that was actually hashed, and only
        # when it did not change during the read. A replacement at the path
        # yields a different stat next time, so the object is hashed again.
        if before == after:
            self._verified_objects[digest] = after
        return path

    def continuation_path(self, digest: str) -> Path:
        """Return a continuation verified by the latest manifest load.

        Manifest verification already streamed this object; reusing that path
        avoids hashing the payload twice before the single decode on resume.
        """
        self._check_owner()
        path = self._verified_continuations.pop(digest, None)
        if path is not None:
            return path
        return self.object_path(digest)

    def put_file(self, source: Path, *, digest: str | None = None) -> str:
        """Stream a quiesced artifact into the store using bounded host memory.

        ``digest`` is an optional caller-computed content digest. When the
        object it names is already stored and verified, the source is not read,
        copied, or fsynced again. This is what keeps a checkpoint that
        references an unchanged spill shard from rewriting it (#7899).
        """
        self._check_owner()
        source = source.absolute()
        if source.parent == self.root / "objects":
            self.object_path(source.name)
            return source.name
        if digest is not None:
            if (
                not isinstance(digest, str)
                or pcre.fullmatch(r"[0-9a-f]{64}", digest) is None
            ):
                raise CheckpointCorrupt("invalid object reference")
            destination = self.root / "objects" / digest
            if destination.exists():
                try:
                    self.object_path(digest)
                    return digest
                except CheckpointCorrupt:
                    # Fall through to the repair path below.
                    pass
        temporary = self.root / "objects" / f".{uuid4().hex}.tmp"
        computed = hashlib.sha256()
        try:
            with source.open("rb") as reader, temporary.open("xb") as writer:
                while chunk := reader.read(8 * 1024 * 1024):
                    computed.update(chunk)
                    writer.write(chunk)
                writer.flush()
                os.fsync(writer.fileno())
            ref = computed.hexdigest()
            if digest is not None and ref != digest:
                raise CheckpointCorrupt(
                    f"source changed while publishing checkpoint object {digest}"
                )
            destination = self.root / "objects" / ref
            if destination.exists():
                try:
                    self.object_path(ref)
                except CheckpointCorrupt:
                    os.replace(temporary, destination)
                    _sync_directory(destination.parent)
                    self._remember_object(ref, destination)
            else:
                os.replace(temporary, destination)
                _sync_directory(destination.parent)
                self._remember_object(ref, destination)
            return ref
        finally:
            temporary.unlink(missing_ok=True)

    def put_result(self, key: str, data: bytes) -> None:
        """Store an object under a caller-derived key until the next commit.

        Results are a cache inside one uncommitted step: a commit captures
        everything they describe, so ``drop_results`` clears them afterwards.
        """
        if pcre.fullmatch(r"[0-9a-f]{64}", key) is None:
            raise ValueError("result key must be a sha256 hex digest")
        digest = self.put(data)
        directory = self.root / "results"
        directory.mkdir(exist_ok=True)
        self._atomic_write(directory / key, digest.encode())

    def result_path(self, key: str) -> Path | None:
        """Return the verified object stored under ``key``, or None on a miss."""
        self._check_owner()
        try:
            digest = (self.root / "results" / key).read_text()
            return self.object_path(digest)
        except (FileNotFoundError, CheckpointCorrupt):
            # A damaged cache entry is recomputed, never trusted.
            return None

    def _result_digests(self):
        directory = self.root / "results"
        if not directory.is_dir():
            return set()
        return {
            path.read_text()
            for path in directory.iterdir()
            if pcre.fullmatch(r"[0-9a-f]{64}", path.name)
        }

    def drop_results(self):
        self._check_owner()
        directory = self.root / "results"
        if directory.is_dir():
            for path in directory.iterdir():
                path.unlink()
            _sync_directory(directory)

    def _current(self):
        path = self.root / "CURRENT"
        if not path.exists():
            return []
        try:
            current = json.loads(path.read_bytes())
            refs = current["generations"]
            if (
                current["version"] != self.VERSION
                or not isinstance(refs, list)
                or not refs
                or len(refs) != len(set(refs))
                or any(
                    not isinstance(ref, str)
                    or pcre.fullmatch(r"[0-9a-f]{64}", ref) is None
                    for ref in refs
                )
            ):
                raise ValueError("invalid CURRENT")
            return refs
        except (ValueError, KeyError, TypeError) as exc:
            raise CheckpointCorrupt(
                "invalid CURRENT; refusing to scan unpublished generations"
            ) from exc

    def _manifest_metadata(self, ref):
        try:
            manifest = json.loads(self.get(ref))
            if (
                manifest["version"] != self.VERSION
                or type(manifest["cursor"]) is not int
                or manifest["cursor"] < 0
                or not isinstance(manifest["artifacts"], dict)
                or not isinstance(manifest["identity"], dict)
                or any(
                    size is not None and (type(size) is not int or size < 1)
                    for size in (manifest.get("calibration_batch_size"), manifest.get("adapter_calibration_batch_size"))
                )
            ):
                raise ValueError("invalid manifest")
            return manifest
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise CheckpointCorrupt(f"invalid checkpoint manifest {ref}") from exc

    def _manifest(self, ref):
        manifest = self._manifest_metadata(ref)
        try:
            self._verified_continuations[manifest["continuation"]] = (
                self.object_path(manifest["continuation"])
            )
            for digest in manifest["artifacts"].values():
                self.object_path(digest)
            return manifest
        except (ValueError, KeyError, TypeError) as exc:
            raise CheckpointCorrupt(f"invalid checkpoint manifest {ref}") from exc

    def published_calibration_batch_sizes(self) -> tuple[int | None, int | None] | None:
        """Read preparation metadata without opening the checkpoint tensors."""
        self._check_owner()
        for ref in self._current():
            try:
                manifest = self._manifest_metadata(ref)
                return manifest.get("calibration_batch_size"), manifest.get("adapter_calibration_batch_size")
            except CheckpointCorrupt:
                continue
        return None

    def load(self, identity: dict, *, identity_compat=None):
        """Load the newest complete *published* generation, or fail closed."""
        self._check_owner()
        refs = self._current()
        if self.config.resume == "never" and refs:
            raise CheckpointError(
                "checkpoint exists; resume='never' requires a new directory"
            )
        failures = []
        for ref in refs:
            try:
                manifest = self._manifest(ref)
            except CheckpointCorrupt as exc:
                failures.append(str(exc))
                continue
            expected_identity = self._identity_projection(manifest["identity"])
            actual_identity = self._identity_projection(identity)
            if _json(expected_identity) != _json(actual_identity):
                compatible = None
                if identity_compat is not None:
                    compatible = identity_compat(manifest["identity"], identity)
                if compatible is not None and _json(
                    self._identity_projection(compatible)
                ) == _json(expected_identity):
                    self._identity = _json(identity)
                    self._cursor = manifest["cursor"]
                    return manifest
                fields = sorted(
                    key
                    for key in actual_identity.keys() | expected_identity.keys()
                    if _json(actual_identity.get(key))
                    != _json(expected_identity.get(key))
                    or (key in actual_identity) != (key in expected_identity)
                )
                raise CheckpointError(
                    f"incompatible checkpoint identity fields: {', '.join(fields)}"
                )
            self._identity = _json(identity)
            self._cursor = manifest["cursor"]
            return manifest
        if refs:
            raise CheckpointCorrupt(
                "no complete published checkpoint: " + "; ".join(failures)
            )
        if self.config.resume == "required":
            raise CheckpointError("resume='required' but no checkpoint is published")
        self._identity = _json(identity)
        self._cursor = -1
        return None

    def commit(
        self,
        *,
        identity: dict,
        cursor: int,
        continuation: str,
        artifacts: dict[str, str],
        calibration_batch_size: int | None = None,
        adapter_calibration_batch_size: int | None = None,
    ):
        self._check_owner()
        # Enforce policy and identity even when callers forget to call load().
        if self._identity is None:
            self.load(identity)
        if self._identity != _json(identity):
            raise CheckpointError("cannot change checkpoint identity within a run")
        if type(cursor) is not int or cursor < 0:
            raise ValueError("cursor must be a nonnegative integer")
        if cursor <= self._cursor:
            raise CheckpointError("checkpoint cursor must advance")
        manifest = {
            "version": self.VERSION,
            "identity": identity,
            "cursor": cursor,
            "continuation": continuation,
            "artifacts": artifacts,
        }
        for key, size in (
            ("calibration_batch_size", calibration_batch_size),
            ("adapter_calibration_batch_size", adapter_calibration_batch_size),
        ):
            if size is not None:
                if type(size) is not int or size < 1:
                    raise ValueError("checkpoint calibration batch size must be a positive integer")
                manifest[key] = size
        self.object_path(continuation)
        for digest in artifacts.values():
            self.object_path(digest)
        ref = self.put(_json(manifest))
        # Retain only verified generations. Broken generations must not evict
        # the last good fallback when recovery publishes its next checkpoint.
        retained = []
        for old in self._current():
            if old == ref:
                continue
            try:
                self._manifest(old)
            except CheckpointCorrupt:
                continue
            retained.append(old)
        self._atomic_write(
            self.root / "CURRENT",
            _json(
                {
                    "version": self.VERSION,
                    "generations": ([ref] + retained)[: self.config.keep_last],
                }
            ),
        )
        self._cursor = cursor
        return manifest

    def collect(self):
        """Remove unreachable objects under the run lease, after publication.

        Kept separate from commit so a cleanup failure cannot report a durable
        commit as failed. Corrupt retained metadata aborts cleanup conservatively.
        """
        self._check_owner()
        reachable = set(self._current())
        for ref in tuple(reachable):
            manifest = self._manifest(ref)
            reachable.add(manifest["continuation"])
            reachable.update(manifest["artifacts"].values())
        reachable |= self._result_digests()
        for path in (self.root / "objects").iterdir():
            if pcre.fullmatch(r"\.(?:[0-9a-f]{64}\.)?[0-9a-f]{32}\.tmp", path.name) or (
                pcre.fullmatch(r"[0-9a-f]{64}", path.name) and path.name not in reachable
            ):
                path.unlink()
        _sync_directory(self.root / "objects")
        for path in self.root.iterdir():
            if pcre.fullmatch(r"\.[0-9a-f]{32}\.tmp", path.name) or pcre.fullmatch(
                r"\.CURRENT\.[0-9a-f]{32}\.tmp", path.name
            ):
                path.unlink()
        _sync_directory(self.root)
