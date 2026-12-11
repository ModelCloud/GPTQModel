from __future__ import annotations

import copy
import gc
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel import CalibrationConfig
from gptqmodel.looper.continuation import ContinuationCodec
from gptqmodel.looper.forward_executor import ForwardExecutor
from gptqmodel.looper.input_cache import (
    DiskBackedLayerOutputSequence,
    DiskBackedLayerOutputWriter,
    spill_writer,
)
from gptqmodel.looper.loop_processor import ForwardConfig


def test_disk_backed_layer_outputs_are_sharded_and_random_access(tmp_path):
    root = tmp_path / "activations"
    provenance = {"plan_sha256": "a" * 64, "replay_batch_size": 4}
    writer = DiskBackedLayerOutputWriter(
        root,
        layer_index=1,
        expected_batches=5,
        provenance=provenance,
        shard_batches=2,
    )
    expected = {
        index: torch.full((1 if index == 4 else 4, 3, 2), index, dtype=torch.bfloat16)
        for index in range(5)
    }
    # Exercise out-of-order writes as used by two-device forward replay.
    for index in (0, 2, 1, 4, 3):
        writer.put(index, [expected[index]])
    sequence = writer.finalize()

    assert len(sequence) == 5
    assert sequence.row_counts == [4, 4, 4, 4, 1]
    for index in range(5):
        assert torch.equal(sequence[index][0], expected[index])

    manifest = json.loads((root / "layer-000001" / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["hash_algorithm"] == "xxh3-128"
    assert len(manifest["shards"]) == 3
    reopened = DiskBackedLayerOutputSequence.open(root / "layer-000001")
    assert torch.equal(reopened[3][0], expected[3])


def test_out_of_order_batches_spill_payloads_until_each_shard_is_complete(tmp_path):
    writer = DiskBackedLayerOutputWriter(
        tmp_path, layer_index=0, expected_batches=64,
        provenance={"plan": "out-of-order"}, shard_batches=2,
    )
    for index in range(0, 64, 2):
        writer.put(index, [torch.full((1, 1024), index, dtype=torch.float32)])

    # Every shard is incomplete. Its activation must live on disk, even when
    # many different shards have received their first out-of-order batch.
    assert len(writer._pending) == 32
    assert all(
        not isinstance(batch, torch.Tensor)
        for shard in writer._pending.values() for batch in shard.values()
    )
    assert len(list(writer.temporary.glob("pending-*.safetensors"))) == 32

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(writer.put, index, [torch.full((1, 1024), index, dtype=torch.float32)])
            for index in range(1, 64, 2)
        ]
        for future in futures:
            future.result()
    assert not writer._pending
    assert not list(writer.temporary.glob("pending-*.safetensors"))
    sequence = writer.finalize()
    for index in (0, 1, 31, 32, 63):
        assert torch.equal(sequence[index][0], torch.full((1, 1024), index))


def test_concurrent_append_reserves_distinct_batch_indices(tmp_path):
    writer = DiskBackedLayerOutputWriter(
        tmp_path, layer_index=0, expected_batches=32,
        provenance={"plan": "concurrent-append"}, shard_batches=1,
    )
    batches = [[torch.full((1, 2), index)] for index in range(32)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(writer.append, batch) for batch in batches]
        for future in futures:
            future.result()
    sequence = writer.finalize()
    assert sorted(int(sequence[index][0][0, 0]) for index in range(32)) == list(range(32))


@pytest.mark.parametrize("abort", [False, True])
def test_uncommitted_batch_spills_are_discarded_on_resume(tmp_path, abort):
    provenance = {"plan": "interrupted-partial-shard"}
    writer = DiskBackedLayerOutputWriter(
        tmp_path, layer_index=0, expected_batches=2,
        provenance=provenance, shard_batches=2,
    )
    writer.put(0, [torch.full((1, 2), 7.0)])
    assert list(writer.temporary.glob("pending-*.safetensors"))
    if abort:
        writer.abort()
        assert not list(writer.temporary.glob("pending-*.safetensors"))

    # A restarted writer trusts only complete shards in progress.json.
    resumed = DiskBackedLayerOutputWriter(
        tmp_path, layer_index=0, expected_batches=2,
        provenance=provenance, shard_batches=2,
    )
    assert not list(resumed.temporary.glob("pending-*.safetensors"))
    resumed.put(0, [torch.zeros(1, 2)])
    resumed.put(1, [torch.ones(1, 2)])
    sequence = resumed.finalize()
    assert torch.equal(sequence[0][0], torch.zeros(1, 2))
    assert torch.equal(sequence[1][0], torch.ones(1, 2))


def test_changed_uncommitted_spill_cannot_enter_committed_shard(tmp_path):
    writer = DiskBackedLayerOutputWriter(
        tmp_path, layer_index=0, expected_batches=2,
        provenance={"plan": "spill-integrity"}, shard_batches=2,
    )
    writer.put(0, [torch.zeros(1, 2)])
    staged = next(writer.temporary.glob("pending-*.safetensors"))
    save_file({"hidden": torch.full((1, 2), 7.0)}, staged)
    with pytest.raises(ValueError, match="pending batch hash differs"):
        writer.put(1, [torch.ones(1, 2)])
    assert not writer.committed_indices


@pytest.mark.parametrize("shard_batches", [1, 2])
def test_open_sequence_rechecks_shard_hash_on_every_read(tmp_path, shard_batches):
    writer = DiskBackedLayerOutputWriter(
        tmp_path, layer_index=0, expected_batches=shard_batches,
        provenance={"plan": "read-after-replace"}, shard_batches=shard_batches,
    )
    for index in range(shard_batches):
        writer.put(index, [torch.full((1, 2), index, dtype=torch.float32)])
    finalized = writer.finalize()  # finalize skips the redundant open-time hash.
    reopened = DiskBackedLayerOutputSequence.open(writer.destination)
    assert torch.equal(finalized[0][0], torch.zeros(1, 2))
    assert torch.equal(reopened[0][0], torch.zeros(1, 2))

    contents = (
        {"hidden": torch.full((1, 2), 7.0)}
        if shard_batches == 1 else {
            f"batch_{index:09d}": torch.full((1, 2), 7.0)
            for index in range(shard_batches)
        }
    )
    save_file(contents, writer.destination / "outputs-000000.safetensors")
    for sequence in (finalized, reopened):
        with pytest.raises(ValueError, match="shard hash differs"):
            _ = sequence[shard_batches - 1]


def test_spilled_batches_read_back_on_the_device_they_were_written_from(tmp_path):
    writer = DiskBackedLayerOutputWriter(
        tmp_path / "activations",
        layer_index=0,
        expected_batches=2,
        provenance={"plan": "devices"},
        shard_batches=1,
    )
    batches = [torch.randn(1, 3, 4), torch.randn(1, 5, 4)]
    for index, batch in enumerate(batches):
        writer.put(index, [batch])
    sequence = writer.finalize()
    assert [sequence.batch_placement(index) for index in range(2)] == [
        (True, torch.device("cpu")),
        (True, torch.device("cpu")),
    ]
    for index, batch in enumerate(batches):
        assert torch.equal(sequence[index][0], batch)

    # The recorded device is what a reader gets back, not the CPU staging copy.
    meta = DiskBackedLayerOutputSequence.open(
        writer.destination, devices=[torch.device("meta")] * 2
    )
    assert meta.batch_placement(1) == (True, torch.device("meta"))
    assert meta[1][0].device.type == "meta"
    assert meta[1][0].shape == batches[1].shape
    # A reopened sequence has no record and reads CPU, as before.
    assert DiskBackedLayerOutputSequence.open(writer.destination)[0][0].device.type == "cpu"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_spilled_batches_keep_their_dtype(tmp_path, dtype):
    writer = spill_writer(tmp_path, layer_index=0, expected_batches=1)
    batch = torch.randn(2, 3, 4).to(dtype)
    writer.put(0, [batch])
    sequence = writer.finalize()
    assert sequence[0][0].dtype == dtype
    assert torch.equal(sequence[0][0], batch)


def test_spill_writer_rejected_geometry_leaves_no_directory(tmp_path):
    with pytest.raises(ValueError, match="geometry"):
        spill_writer(tmp_path, layer_index=0, expected_batches=0)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires cuda:0")
def test_spilled_cuda_batch_reads_back_on_cuda(tmp_path):
    writer = spill_writer(tmp_path, layer_index=3, expected_batches=1)
    batch = torch.randn(2, 3, 4, device="cuda:0")
    writer.put(0, [batch])
    sequence = writer.finalize()
    assert sequence.batch_placement(0) == (True, batch.device)
    assert torch.equal(sequence[0][0], batch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires pinned memory")
def test_spilled_pinned_batch_is_not_retained(tmp_path):
    import weakref

    writer = spill_writer(tmp_path, layer_index=0, expected_batches=1)
    batch = torch.randn(2, 3, 4, pin_memory=True)
    assert batch.is_pinned()
    expected = batch.clone()
    batch_ref = weakref.ref(batch)
    writer.put(0, [batch])
    del batch
    gc.collect()
    # The writer stages one batch at a time; after the shard flush it holds no
    # reference to the pinned tensor, so the caller's allocation is released.
    assert batch_ref() is None
    sequence = writer.finalize()
    assert torch.equal(sequence[0][0], expected)


def test_spill_writer_files_live_exactly_as_long_as_their_sequence(tmp_path, monkeypatch):
    def no_fsync(_descriptor):
        raise AssertionError("spill files are scratch space and never fsync")

    monkeypatch.setattr(os, "fsync", no_fsync)
    first = spill_writer(tmp_path, layer_index=1, expected_batches=2)
    second = spill_writer(tmp_path, layer_index=1, expected_batches=2)
    # Two passes over the same layer never share files.
    assert first.parent != second.parent
    assert first.parent.parent == tmp_path.resolve()
    first.put(0, [torch.ones(1, 2, 4)])
    first.put(1, [torch.zeros(1, 2, 4)])
    sequence = first.finalize()
    root = first.parent
    # No resume journal either: only the manifest and the batch files.
    assert sorted(path.name for path in first.destination.iterdir()) == [
        "manifest.json",
        "outputs-000000.safetensors",
        "outputs-000001.safetensors",
    ]
    del first
    gc.collect()
    assert copy.deepcopy(sequence) is sequence
    assert torch.equal(sequence[0][0], torch.ones(1, 2, 4))
    assert root.is_dir()
    del sequence
    gc.collect()
    assert not root.exists()

    # A pass that fails before finalize leaves nothing behind either.
    second.put(0, [torch.ones(1, 2, 4)])
    abandoned = second.parent
    del second
    gc.collect()
    assert not abandoned.exists()
    assert list(tmp_path.iterdir()) == []


def test_disk_backed_layer_outputs_resume_complete_shards(tmp_path):
    root = tmp_path / "activations"
    provenance = {"plan_sha256": "b" * 64}
    first = DiskBackedLayerOutputWriter(
        root,
        layer_index=0,
        expected_batches=3,
        provenance=provenance,
        shard_batches=2,
    )
    first.put(0, [torch.zeros(2, 4)])
    first.put(1, [torch.ones(2, 4)])
    first.abort()

    resumed = DiskBackedLayerOutputWriter(
        root,
        layer_index=0,
        expected_batches=3,
        provenance=provenance,
        shard_batches=2,
    )
    assert resumed.committed_indices == frozenset({0, 1})
    # The complete first shard is content-validated and need not be rewritten.
    resumed.put(0, [torch.full((2, 4), 99.0)])
    resumed.put(1, [torch.full((2, 4), 99.0)])
    resumed.put(2, [torch.full((1, 4), 2.0)])
    sequence = resumed.finalize()
    assert resumed.committed_indices == frozenset({0, 1, 2})
    assert torch.equal(sequence[0][0], torch.zeros(2, 4))
    assert torch.equal(sequence[1][0], torch.ones(2, 4))
    assert torch.equal(sequence[2][0], torch.full((1, 4), 2.0))


def test_disk_backed_layer_outputs_reject_provenance_drift(tmp_path):
    root = tmp_path / "activations"
    writer = DiskBackedLayerOutputWriter(
        root,
        layer_index=0,
        expected_batches=1,
        provenance={"plan": "one"},
    )
    writer.put(0, [torch.zeros(1, 2)])
    writer.abort()

    with pytest.raises(ValueError, match="identity differs"):
        DiskBackedLayerOutputWriter(
            root,
            layer_index=0,
            expected_batches=1,
            provenance={"plan": "two"},
        )


def test_disk_backed_layer_outputs_retry_post_commit_finalizer(tmp_path):
    root = tmp_path / "activations"
    calls = []

    def fail_once(sequence):
        calls.append(sequence.manifest["manifest_sha256"])
        if len(calls) == 1:
            raise RuntimeError("injected finalizer interruption")

    writer = DiskBackedLayerOutputWriter(
        root,
        layer_index=0,
        expected_batches=1,
        provenance={"plan": "callback"},
        on_finalize=fail_once,
    )
    writer.put(0, [torch.zeros(1, 2)])
    with pytest.raises(RuntimeError, match="injected"):
        writer.finalize()
    assert (root / "layer-000000" / "manifest.json").is_file()

    resumed = DiskBackedLayerOutputWriter(
        root,
        layer_index=0,
        expected_batches=1,
        provenance={"plan": "callback"},
        on_finalize=fail_once,
    )
    sequence = resumed.finalize()
    assert len(sequence) == 1
    assert calls == [sequence.manifest["manifest_sha256"]] * 2
    assert resumed.finalize() is sequence
    assert len(calls) == 2


def test_disk_backed_layer_outputs_resume_after_finalize_rename_crash(tmp_path, monkeypatch):
    root = tmp_path / "activations"
    provenance = {"plan": "rename-crash"}
    writer = DiskBackedLayerOutputWriter(
        root,
        layer_index=0,
        expected_batches=2,
        provenance=provenance,
        shard_batches=2,
    )
    writer.put(0, [torch.zeros(1, 2)])
    writer.put(1, [torch.ones(1, 2)])

    real_replace = os.replace

    def crash(src, dst):
        if Path(dst) == writer.destination:
            raise OSError("injected rename crash")
        return real_replace(src, dst)

    monkeypatch.setattr("gptqmodel.looper.input_cache.os.replace", crash)
    with pytest.raises(OSError, match="injected rename crash"):
        writer.finalize()
    assert not writer.destination.exists()

    monkeypatch.setattr("gptqmodel.looper.input_cache.os.replace", real_replace)
    resumed = DiskBackedLayerOutputWriter(
        root,
        layer_index=0,
        expected_batches=2,
        provenance=provenance,
        shard_batches=2,
    )
    # The completed shards survive the failed rename and need no rewrite.
    assert resumed.committed_indices == frozenset({0, 1})
    sequence = resumed.finalize()
    assert torch.equal(sequence[0][0], torch.zeros(1, 2))
    assert torch.equal(sequence[1][0], torch.ones(1, 2))
    assert not (writer.destination / "progress.json").exists()


@pytest.mark.parametrize(
    ("forward", "ordered_module_names", "spills"),
    [
        # Layer replay: every batch produces the next layer's input.
        (ForwardConfig(), None, True),
        # Native capture subset forward: no hook stops it early.
        (ForwardConfig(replay_after_process=False), ["mlp.down_proj"], True),
        # Hooked subset forwards stop each batch early and produce no output.
        (ForwardConfig(), ["mlp.down_proj"], False),
        (ForwardConfig(replay_after_process=False, subset_early_stop=True), ["mlp.down_proj"], False),
    ],
)
def test_forward_executor_spills_only_complete_passes(tmp_path, forward, ordered_module_names, spills):
    executor = ForwardExecutor(SimpleNamespace(gptq_model=SimpleNamespace()))

    def collection(spill_path, need_outputs=True):
        return executor._output_collection(
            processor=SimpleNamespace(calibration=CalibrationConfig(spill_path=spill_path), forward=forward),
            ordered_module_names=ordered_module_names,
            layer_index=2,
            expected_batches=3,
            need_outputs=need_outputs,
            progress_stage=None,
            apply_moe_config=False,
        )

    assert collection(None) == []
    assert collection(tmp_path, need_outputs=False) == []
    outputs = collection(tmp_path)
    assert isinstance(outputs, DiskBackedLayerOutputWriter) is spills
    if spills:
        assert outputs.layer_index == 2 and outputs.expected_batches == 3
        assert outputs.parent.parent == tmp_path.resolve()
    else:
        assert outputs == []


def _spilled_sequence(tmp_path, batches=8):
    writer = spill_writer(tmp_path / "spill", layer_index=0, expected_batches=batches)
    for index in range(batches):
        writer.put(
            index, [torch.full((32, 32), float(index), dtype=torch.float32)]
        )
    return writer.finalize()


def test_continuation_codec_keeps_spilled_sequence_lazy(tmp_path, monkeypatch):
    """Encoding a spilled cache must not materialize every batch (#7817)."""

    sequence = _spilled_sequence(tmp_path)

    def materialized(*args, **kwargs):
        raise AssertionError("continuation codec materialized a spilled batch")

    monkeypatch.setattr(DiskBackedLayerOutputSequence, "__getitem__", materialized)
    restored = ContinuationCodec.loads(ContinuationCodec.dumps(sequence))

    assert isinstance(restored, DiskBackedLayerOutputSequence)
    assert len(restored) == len(sequence)


def test_continuation_file_keeps_spilled_sequence_lazy(tmp_path, monkeypatch):
    """File checkpoints reference checkpoint-owned shards instead of a list."""

    sequence = _spilled_sequence(tmp_path)
    path = tmp_path / "continuation.safetensors"

    def materialized(*args, **kwargs):
        raise AssertionError("continuation codec materialized a spilled batch")

    monkeypatch.setattr(DiskBackedLayerOutputSequence, "__getitem__", materialized)
    shards = ContinuationCodec.dump_file(sequence, path)
    restored = ContinuationCodec.load_file(
        path,
        object_resolver=dict(shards).__getitem__,
    )

    assert isinstance(restored, DiskBackedLayerOutputSequence)
    assert len(restored) == len(sequence)
