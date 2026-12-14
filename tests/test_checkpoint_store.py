# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import os
import signal
import subprocess
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

import gptqmodel.looper.checkpoint_store as checkpoint_store_module
from gptqmodel.looper.checkpoint_store import (
    CheckpointConfig,
    CheckpointCorrupt,
    CheckpointError,
    CheckpointStore,
)
from gptqmodel.looper.continuation import ContinuationCodec
from gptqmodel.looper.input_cache import spill_writer


IDENTITY = {"model": "dense", "algorithm": {"bits": 4}}


def commit(store, cursor):
    return store.commit(
        identity=IDENTITY,
        cursor=cursor,
        continuation=store.put(f"state-{cursor}".encode()),
        artifacts={"layer": store.put(f"weights-{cursor}".encode())},
    )


class HashCounter:
    def __init__(self):
        self.bytes = 0
        self.file_digests = 0


def count_store_hashing(monkeypatch):
    """Count only the bytes ``CheckpointStore`` feeds to SHA-256."""
    counter = HashCounter()
    real_sha256 = hashlib.sha256
    real_file_digest = hashlib.file_digest

    class CountingHash:
        def __init__(self, inner):
            self._inner = inner

        def update(self, data):
            counter.bytes += len(data)
            self._inner.update(data)

        def hexdigest(self):
            return self._inner.hexdigest()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class CountingStream:
        def __init__(self, inner):
            self._inner = inner

        def readinto(self, buffer):
            size = self._inner.readinto(buffer)
            counter.bytes += size or 0
            return size

        def readable(self):
            return True

    class CountingHashlib:
        @staticmethod
        def sha256(data=b""):
            counter.bytes += len(data)
            return CountingHash(real_sha256(data))

        @staticmethod
        def file_digest(stream, digest, **kwargs):
            counter.file_digests += 1
            return real_file_digest(CountingStream(stream), digest, **kwargs)

    monkeypatch.setattr(checkpoint_store_module, "hashlib", CountingHashlib)
    return counter


@pytest.mark.parametrize(
    "kwargs",
    [
        {"resume": "sometimes"},
        {"interval": "layer:0"},
        {"interval": "layer:step"},
        {"interval": "subset:0"},
        {"module_results": 1},
        {"module_results": True},
        {"interval": "subset:2", "module_results": True},
        {"strict_device_check": 1},
        {"keep_last": 1},
    ],
)
def test_invalid_config(tmp_path, kwargs):
    with pytest.raises(ValueError):
        CheckpointConfig(tmp_path, **kwargs)


def test_checkpoint_config_defaults_and_interval(tmp_path):
    config = CheckpointConfig()
    assert config.path == "auto"
    config = CheckpointConfig(tmp_path)
    assert config.interval == "layer:1"
    assert config.interval_steps == 1
    assert config.strict_device_check is True
    assert CheckpointConfig(tmp_path, interval="layer:3").interval_steps == 3
    assert config.module_results is False and config.subset_steps is False
    subset = CheckpointConfig(tmp_path, interval="subset:1", module_results=True)
    assert subset.subset_steps and subset.interval_steps == 1


def test_module_results_live_until_dropped(tmp_path):
    key = "a" * 64
    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        assert store.result_path(key) is None
        store.put_result(key, b"solved module")
        store.collect()  # Results are reachable although no manifest names them.
        assert store.result_path(key).read_bytes() == b"solved module"
        commit(store, 1)
        store.drop_results()
        store.collect()
        assert store.result_path(key) is None
        assert not list((tmp_path / "objects").glob(hashlib.sha256(b"solved module").hexdigest()))
        with pytest.raises(ValueError):
            store.put_result("not-a-digest", b"")


def test_commit_load_and_retention(tmp_path):
    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        assert store.load(IDENTITY) is None
        first = commit(store, 1)
        second = commit(store, 2)
        third = commit(store, 3)
        assert store.load(IDENTITY) == third
        store.collect()
        with pytest.raises(CheckpointCorrupt):
            store.get(first["continuation"])
        assert store.get(second["continuation"]) == b"state-2"


def test_streamed_artifact_is_immutable_and_reused(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"packed weights")
    with CheckpointStore(CheckpointConfig(tmp_path / "checkpoint")) as store:
        ref = store.put_file(source)
        source.write_bytes(b"changed speculative weights")
        assert store.get(ref) == b"packed weights"
        assert store.put_file(store.object_path(ref)) == ref


def test_stored_spill_shards_are_not_rewritten(tmp_path, monkeypatch):
    """Issue #7899: an unchanged spill shard must not be copied or fsynced again."""

    writer = spill_writer(tmp_path / "spill", layer_index=0, expected_batches=4)
    for index in range(4):
        writer.put(
            index,
            [torch.full((256, 256), float(index), dtype=torch.float32)],
        )
    sequence = writer.finalize()

    with CheckpointStore(CheckpointConfig(tmp_path / "checkpoint")) as store:
        shards = ContinuationCodec.dump_file(
            sequence, tmp_path / "continuation.safetensors"
        )
        assert shards

        synced = []
        real_fsync = os.fsync

        def counting_fsync(descriptor):
            try:
                synced.append(os.fstat(descriptor).st_size)
            except OSError:
                pass
            return real_fsync(descriptor)

        monkeypatch.setattr(os, "fsync", counting_fsync)
        for digest, source in shards:
            assert store.put_file(source, digest=digest) == digest
        first_bytes = sum(synced)
        assert first_bytes >= sum(source.stat().st_size for _, source in shards)

        synced.clear()
        for digest, source in shards:
            assert store.put_file(source, digest=digest) == digest
        assert synced == []


def test_digest_hint_repairs_a_corrupt_stored_object(tmp_path):
    payload = b"spill-shard-payload"
    digest = hashlib.sha256(payload).hexdigest()
    source = tmp_path / "shard"
    source.write_bytes(payload)
    with CheckpointStore(CheckpointConfig(tmp_path / "checkpoint")) as store:
        assert store.put_file(source, digest=digest) == digest
        (tmp_path / "checkpoint" / "objects" / digest).write_bytes(b"corrupt")
        assert store.put_file(source, digest=digest) == digest
        assert store.get(digest) == payload


def test_commit_hashes_only_new_artifacts(tmp_path, monkeypatch):
    """Issue #6188: commit k must not re-hash the k-1 committed modules."""
    counter = count_store_hashing(monkeypatch)
    layers = 8
    artifact_bytes = 64 * 1024
    with CheckpointStore(CheckpointConfig(tmp_path / "checkpoint")) as store:
        store.load(IDENTITY)
        artifacts = {}
        per_commit = []
        for layer in range(layers):
            source = tmp_path / f"layer-{layer}.safetensors"
            source.write_bytes(bytes([layer + 1]) * artifact_bytes)
            before = counter.bytes
            artifacts[f"model.layers.{layer}"] = store.put_file(source)
            store.commit(
                identity=IDENTITY,
                cursor=layer + 1,
                continuation=store.put(f"state-{layer}".encode()),
                artifacts=dict(artifacts),
            )
            store.collect()
            per_commit.append(counter.bytes - before)

    # One pass over the new artifact plus its small manifest/continuation is
    # allowed. Re-reading any completed layer would add at least artifact_bytes.
    limit = artifact_bytes + 8 * 1024
    assert all(size < limit for size in per_commit), per_commit
    assert sum(per_commit) < layers * limit, per_commit


def test_changed_object_invalidates_verified_cache(tmp_path):
    """A modified packed module must never be served from the lease cache."""
    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        ref = store.put(b"packed-module-v1")
        assert store.object_path(ref) == tmp_path / "objects" / ref
        (tmp_path / "objects" / ref).write_bytes(b"packed-module-v2")
        with pytest.raises(CheckpointCorrupt, match="checksum mismatch"):
            store.object_path(ref)
        with pytest.raises(CheckpointCorrupt, match="checksum mismatch"):
            store.put_file(tmp_path / "objects" / ref)


def test_changed_source_module_is_rehashed(tmp_path):
    source = tmp_path / "module.safetensors"
    source.write_bytes(b"packed-module-v1")
    with CheckpointStore(CheckpointConfig(tmp_path / "checkpoint")) as store:
        first = store.put_file(source)
        first_manifest = store.commit(
            identity=IDENTITY,
            cursor=1,
            continuation=store.put(b"state-1"),
            artifacts={"layer": first},
        )
        source.write_bytes(b"packed-module-v2")
        second = store.put_file(source)
        assert second != first
        second_manifest = store.commit(
            identity=IDENTITY,
            cursor=2,
            continuation=store.put(b"state-2"),
            artifacts={"layer": second},
        )
        assert store.get(first_manifest["artifacts"]["layer"]) == b"packed-module-v1"
        assert store.get(second_manifest["artifacts"]["layer"]) == b"packed-module-v2"


def test_missing_and_corrupt_generations_fail_closed(tmp_path):
    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        manifest = commit(store, 1)
        (tmp_path / "objects" / manifest["continuation"]).unlink()
        with pytest.raises(CheckpointCorrupt, match="no complete published"):
            store.load(IDENTITY)


def test_recomputed_artifact_repairs_corruption_after_fallback(tmp_path):
    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        first = commit(store, 1)
        second = commit(store, 2)
    (tmp_path / "objects" / second["artifacts"]["layer"]).write_bytes(b"corrupt")
    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        assert store.load(IDENTITY) == first
        assert commit(store, 2) == second
        assert store.load(IDENTITY) == second


def test_corruption_falls_back_without_promoting_orphan(tmp_path):
    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        first = commit(store, 1)
        second = commit(store, 2)
        (tmp_path / "objects" / second["artifacts"]["layer"]).write_bytes(b"corrupt")
        # Even a valid manifest cannot be recovered unless CURRENT published it.
        orphan = {**first, "cursor": 999}
        store.put(json.dumps(orphan).encode())
        assert store.load(IDENTITY) == first
        commit(store, 3)
        refs = json.loads((tmp_path / "CURRENT").read_bytes())["generations"]
        assert [store._manifest(ref)["cursor"] for ref in refs] == [3, 1]


def test_identity_mismatch_is_not_fallback(tmp_path):
    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        commit(store, 1)
        with pytest.raises(CheckpointError, match="algorithm"):
            store.load({**IDENTITY, "algorithm": {"bits": 8}})


def test_resume_policies(tmp_path):
    with (
        CheckpointStore(CheckpointConfig(tmp_path, resume="required")) as store,
        pytest.raises(CheckpointError, match="no checkpoint"),
    ):
        store.load(IDENTITY)
    with CheckpointStore(CheckpointConfig(tmp_path, resume="never")) as store:
        commit(store, 1)
        commit(store, 2)
    with (
        CheckpointStore(CheckpointConfig(tmp_path, resume="never")) as store,
        pytest.raises(CheckpointError, match="requires a new directory"),
    ):
        commit(store, 3)


def test_exclusive_lease_and_thread_ownership(tmp_path):
    store = CheckpointStore(CheckpointConfig(tmp_path))
    with pytest.raises(CheckpointError, match="lease-owning"):
        store.put(b"bad")
    with store:
        with (
            pytest.raises(CheckpointError, match="another writer"),
            CheckpointStore(CheckpointConfig(tmp_path)),
        ):
            pytest.fail("duplicate lease")
        with (
            ThreadPoolExecutor(1) as pool,
            pytest.raises(CheckpointError, match="lease-owning"),
        ):
            pool.submit(store.put, b"bad").result()
    with CheckpointStore(CheckpointConfig(tmp_path)):
        pass


def test_failed_publication_preserves_current(tmp_path, monkeypatch):
    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        first = commit(store, 1)
        original = os.replace

        def fail(src, dst):
            if Path(dst).name == "CURRENT":
                raise OSError("simulated disk failure")
            return original(src, dst)

        monkeypatch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="disk failure"):
            commit(store, 2)
        assert store.load(IDENTITY) == first


def test_invalid_current_fails_closed(tmp_path):
    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        commit(store, 1)
        (tmp_path / "CURRENT").write_text("{")
        with pytest.raises(CheckpointCorrupt, match="refusing to scan"):
            store.load(IDENTITY)


def test_path_traversal_rejected(tmp_path):
    with (
        CheckpointStore(CheckpointConfig(tmp_path)) as store,
        pytest.raises(CheckpointCorrupt, match="invalid object reference"),
    ):
        store.get("../../secret")


# Import the storage module directly: subprocess fault injection should not
# initialize CUDA, transformers, or the quantization worker pool.
DRIVER = r"""
import json, os, signal, sys, types, uuid
from pathlib import Path
# Import the storage module and its stdlib lock without running gptqmodel.__init__.
package = types.ModuleType("gptqmodel")
package.__path__ = [str(Path(sys.argv[1]).resolve().parents[1])]
sys.modules["gptqmodel"] = package
from gptqmodel.looper import checkpoint_store as module
if hasattr(sys, "_is_gil_enabled"):
    if os.environ.get("PYTHON_GIL") == "0":
        assert not sys._is_gil_enabled()
with module.CheckpointStore(module.CheckpointConfig(sys.argv[2])) as store:
    original = store._atomic_write
    def interrupt(destination, data):
        if destination.parent.name == "objects" and sys.argv[3] == "partial-object":
            temporary = destination.parent / f".{uuid.uuid4().hex}.tmp"
            with temporary.open("wb") as stream:
                stream.write(data[:max(1, len(data) // 2)])
                stream.flush()
                os.kill(os.getpid(), int(sys.argv[4]))
        if destination.name == "CURRENT":
            if sys.argv[3] == "after":
                original(destination, data)
            os.kill(os.getpid(), int(sys.argv[4]))
        original(destination, data)
    store._atomic_write = interrupt
    store.commit(identity={"model": "dense", "algorithm": {"bits": 4}}, cursor=2,
                 continuation=store.put(b"state-2"), artifacts={"layer": store.put(b"weights-2")})
"""


@pytest.mark.skipif(os.name != "posix", reason="POSIX process termination")
@pytest.mark.parametrize(
    "when,expected", [("partial-object", 1), ("before", 1), ("after", 2)]
)
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_process_death_at_publication(tmp_path, when, expected, sig):
    import gptqmodel.looper.checkpoint_store as module

    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        commit(store, 1)
    environment = dict(os.environ)
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        environment["PYTHON_GIL"] = "0"
    result = subprocess.run(
        [sys.executable, "-c", DRIVER, module.__file__, str(tmp_path), when, str(sig)],
        env=environment,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == -sig, result.stderr.decode()
    with CheckpointStore(CheckpointConfig(tmp_path, resume="required")) as store:
        manifest = store.load(IDENTITY)
        assert manifest["cursor"] == expected
        assert store.get(manifest["continuation"]) == f"state-{expected}".encode()
        assert (
            store.get(manifest["artifacts"]["layer"]) == f"weights-{expected}".encode()
        )
        store.collect()
        assert not list((tmp_path / "objects").glob(".*.tmp"))


def test_file_lock_deadline_then_reacquire(tmp_path):
    from gptqmodel._file_lock import FileLock

    path = tmp_path / "writer.lock"
    contender = FileLock(path, timeout=0.05)
    with FileLock(path, timeout=0):
        with pytest.raises(TimeoutError):
            contender.acquire()
        original = path.stat()
    with contender:
        assert os.path.samestat(original, path.stat())


def test_file_lock_defers_missing_fcntl_to_acquire(tmp_path, monkeypatch):
    import gptqmodel._file_lock as file_lock

    if not hasattr(file_lock, "fcntl"):
        pytest.skip("the POSIX fcntl branch is not active on this host")
    monkeypatch.setattr(file_lock, "fcntl", None)

    with pytest.raises(OSError, match="fcntl"):
        with file_lock.FileLock(tmp_path / "writer.lock", timeout=0):
            pass
