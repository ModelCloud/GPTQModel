# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""The routed-expert reservoir must merge incrementally (#5233).

The dynamic AWQ capture path used to concatenate, re-sort and rebuild the whole
kept buffer plus a Python provenance list on every capture, all under the
processor-wide lock. That made AWQ quantize 3-6x slower on MoE models. The
buffer is now a fixed set of slots that receives only the surviving new rows,
and provenance is materialized once per layer.
"""

import threading
from types import SimpleNamespace

import torch

from gptqmodel.looper.awq_processor import AWQProcessor, _AWQLayerState, _TokenRowPlan
from gptqmodel.quantization.config import AttentionSinkConfig, CalibrationConfig


def _processor(max_tokens, hidden):
    processor = AWQProcessor.__new__(AWQProcessor)
    processor.lock = threading.Lock()
    processor._batch_tls = threading.local()
    processor._mask_tls = threading.local()
    processor.tasks = {}
    processor._reservoir_locks = {}
    processor._capture_host_cache = {}
    processor._capture_sampled_cache = {}
    processor._token_row_plans = {}
    processor._capture_host_batch = None
    processor._module_forward_kwargs = {}
    processor._feature_task_names = set()
    processor._feature_stats = {}
    processor._awq_feature_kwargs = {}
    processor._scale_feature_by_module = {}
    processor._nsamples_total = 1
    cache = SimpleNamespace(
        layer_inputs=None,
        attention_masks=[],
        position_ids=[],
        layer_input_kwargs=[],
    )
    processor.inputs_cache = cache
    processor.calibration = CalibrationConfig(attention_sink=AttentionSinkConfig(exclude=False))
    gptq_model = SimpleNamespace()
    gptq_model.awq_input_feature_aggregation = lambda name: {
        "mode": "token_rows",
        "max_tokens": max_tokens,
    }
    processor.gptq_model = gptq_model
    return processor


def _cache(lengths, hidden):
    """A minimal inputs cache with per-batch masks and position ids."""

    cache = SimpleNamespace(
        layer_inputs=[],
        attention_masks=[],
        position_ids=[],
        layer_input_kwargs=[],
    )
    for length in lengths:
        cache.layer_inputs.append([torch.randn(1, length, hidden)])
        cache.attention_masks.append(torch.ones(1, length, dtype=torch.bool))
        cache.position_ids.append(torch.arange(length, dtype=torch.long).unsqueeze(0))
        cache.layer_input_kwargs.append({})
    return cache


def test_reservoir_reuses_one_buffer_instead_of_rebuilding_it():
    hidden = 4
    processor = _processor(max_tokens=64, hidden=hidden)
    module_name = "mlp.experts.0.gate_proj"

    for batch in range(20):
        processor._set_current_batch_index(batch)
        processor._record_input_feature(module_name, torch.randn(1, 5, hidden))

        entry = processor.tasks[module_name]
        buffer = entry["reservoir_buffer"]
        if batch == 0:
            first_buffer = buffer
        assert buffer is first_buffer
        # ``inputs`` is a view of the live buffer: no copy of the kept rows.
        captured = entry["inputs"][0]
        assert captured.untyped_storage().data_ptr() == buffer.untyped_storage().data_ptr()
        # Provenance stays in integer tensors until replay.
        assert "provenance" not in entry

    entry = processor.tasks[module_name]
    assert int(entry["reservoir_used"]) == 64
    assert entry["inputs"][0].shape == (1, 64, hidden)


def test_reservoir_keeps_every_row_aligned_with_its_provenance():
    hidden = 3
    processor = _processor(max_tokens=40, hidden=hidden)
    module_name = "mlp.experts.1.gate_proj"

    lengths = [7, 3, 9, 5, 11, 6]
    for batch, length in enumerate(lengths):
        processor._set_current_batch_index(batch)
        # Every row of a batch carries its batch id so provenance can be
        # verified against the retained values.
        processor._record_input_feature(
            module_name, torch.full((1, length, hidden), float(batch))
        )

    state = _AWQLayerState(modules={module_name: torch.nn.Linear(hidden, hidden)})
    features = processor._layer_input_features(state)
    retained = features[module_name]
    entry = processor.tasks[module_name]

    assert retained.shape == (1, 40, hidden)
    provenance = entry["provenance"]
    assert len(provenance) == 40
    for packed_row, (source_index, row_index) in enumerate(provenance):
        assert 0 <= source_index < len(lengths)
        assert 0 <= row_index < lengths[source_index]
        assert torch.all(retained[0, packed_row] == float(source_index))

    # Every batch that contributed rows keeps them, and the cap is exact.
    assert {source for source, _row in provenance} == set(range(len(lengths)))


def test_reservoir_handles_a_batch_larger_than_the_cap():
    hidden = 2
    processor = _processor(max_tokens=8, hidden=hidden)
    module_name = "mlp.experts.2.down_proj"

    processor._set_current_batch_index(0)
    processor._record_input_feature(module_name, torch.full((1, 20, hidden), 0.0))
    processor._set_current_batch_index(1)
    processor._record_input_feature(module_name, torch.full((1, 20, hidden), 1.0))

    state = _AWQLayerState(modules={module_name: torch.nn.Linear(hidden, hidden)})
    features = processor._layer_input_features(state)
    entry = processor.tasks[module_name]

    assert features[module_name].shape == (1, 8, hidden)
    provenance = entry["provenance"]
    assert len(provenance) == 8
    for packed_row, (source_index, row_index) in enumerate(provenance):
        assert 0 <= row_index < 20
        assert torch.all(features[module_name][0, packed_row] == float(source_index))


def test_reservoir_keeps_rows_captured_before_it_took_over():
    """A plan capture followed by a dynamic one must not drop the plan rows."""

    hidden = 2
    processor = _processor(max_tokens=16, hidden=hidden)
    module_name = "self_attn.q_proj"
    # A precomputed-plan capture already stored three rows from source 0.
    processor.tasks[module_name] = {
        "inputs": [torch.full((1, 3, hidden), 7.0)],
        "batch_indices": [0],
        "batch_row_counts": [3],
        "provenance": [(0, 0), (0, 1), (0, 2)],
        "raw_tokens": 3,
    }

    processor._set_current_batch_index(1)
    processor._record_input_feature(module_name, torch.full((1, 5, hidden), 9.0))

    entry = processor.tasks[module_name]
    processor._materialize_reservoir_provenance(entry)
    rows = entry["inputs"][0][0]
    assert rows.shape[0] == 8
    assert int((rows == 7.0).sum()) == 3 * hidden
    assert int((rows == 9.0).sum()) == 5 * hidden
    assert {source for source, _row in entry["provenance"]} == {0, 1}


def test_plan_capture_after_reservoir_keeps_its_rows():
    """A plan capture after the reservoir exists must merge, not vanish (#5264).

    Batches are processed longest first, so the short batch that matches the
    precomputed plan often arrives after the routed expert's reservoir already
    exists. The plan path used to append to ``inputs``/``provenance``, which the
    next reservoir merge overwrote, so the whole batch was silently dropped.
    """

    processor = _processor(max_tokens=64, hidden=2)
    lengths = [5, 3, 4, 6]
    plan = _TokenRowPlan(
        lengths=lengths,
        budget=18,
        max_tokens=64,
        quotas=list(lengths),
        local_indices={batch: torch.arange(length) for batch, length in enumerate(lengths)},
    )
    processor._token_row_plan_for_module = lambda *args, **kwargs: plan
    module_name = "mlp.experts.3.gate_proj"

    # Batch 0 keeps 2 of 5 rows through the reservoir, batch 1 matches the plan
    # exactly (3 of 3), then two more reservoir captures follow.
    for batch, length in [(0, 2), (1, 3), (2, 1), (3, 2)]:
        processor._set_current_batch_index(batch)
        processor._record_input_feature(
            module_name, torch.full((1, length, 2), float(batch))
        )

    features = processor._layer_input_features(
        _AWQLayerState(modules={module_name: torch.nn.Linear(2, 2)})
    )
    rows = features[module_name][0, :, 0].tolist()
    assert rows == [0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0]


def test_plan_capture_after_reservoir_keeps_its_local_row_indices():
    """A partial plan quota merged after the reservoir keeps its own rows (#5264).

    The reservoir stores each surviving row's index inside its calibration
    batch; a plan capture that keeps only ``local_indices`` must pass those
    indices instead of renumbering the sampled rows from zero.
    """

    processor = _processor(max_tokens=64, hidden=2)
    lengths = [5, 3, 4, 6]
    plan = _TokenRowPlan(
        lengths=lengths,
        budget=7,
        max_tokens=64,
        quotas=[2, 2, 1, 2],
        local_indices={
            0: torch.tensor([0, 3]),
            1: torch.tensor([0, 2]),
            2: torch.tensor([1]),
            3: torch.tensor([0, 5]),
        },
    )
    processor._token_row_plan_for_module = lambda *args, **kwargs: plan
    module_name = "mlp.experts.5.down_proj"

    # Batch 0 falls out of the plan (2 of 5 rows) and creates the reservoir;
    # batch 1 matches the plan with a partial quota of 2 of its 3 rows.
    for batch, length in [(0, 2), (1, 3)]:
        processor._set_current_batch_index(batch)
        processor._record_input_feature(
            module_name, torch.full((1, length, 2), float(batch))
        )

    entry = processor.tasks[module_name]
    processor._materialize_reservoir_provenance(entry)
    assert entry["provenance"] == [(0, 0), (0, 1), (1, 0), (1, 2)]
    assert entry["inputs"][0][0, :, 0].tolist() == [0.0, 0.0, 1.0, 1.0]


def test_out_of_order_merge_never_shrinks_the_reservoir():
    """A stale smaller cap must not evict rows a larger capture merged (#5333).

    Two captures of one module book their budget caps under the processor lock
    but merge under the per-module lock, so they can merge in the opposite
    order. The first capture used to book a smaller cap; when its merge ran
    second it resized the buffer down and kept only that many rows.
    """

    hidden = 4
    processor = _processor(max_tokens=None, hidden=hidden)
    lengths = {0: 8, 1: 64}
    generator = torch.Generator().manual_seed(0)
    rows = {
        source: torch.randn(length, hidden, generator=generator)
        for source, length in lengths.items()
    }
    priorities = {
        source: torch.rand(length, generator=generator, dtype=torch.float64)
        for source, length in lengths.items()
    }
    # Independent oracle: the cap is 64, so the kept rows are the 64 lowest
    # priorities of the whole 72-row stream.
    expected_indices = torch.topk(
        torch.cat([priorities[0], priorities[1]]), lengths[1], largest=False
    ).indices
    expected = {
        (0, int(index)) if index < lengths[0] else (1, int(index) - lengths[0])
        for index in expected_indices.tolist()
    }

    for order in ((0, 1), (1, 0)):
        entry = {"inputs": [], "batch_indices": []}
        caps = {}
        # Both captures book their counts and caps before either merges, as the
        # dynamic path does under ``self.lock``.
        for source in (0, 1):
            entry.setdefault("batch_row_counts", []).append(lengths[source])
            caps[source] = processor._reservoir_budget_cap(None, None, entry)
            entry["max_tokens"] = caps[source]
        assert caps == {0: 8, 1: 64}

        for source in order:
            processor._merge_reservoir_rows(
                entry,
                rows[source],
                priorities[source],
                source_index=source,
                budget_cap=caps[source],
            )

        assert entry["reservoir_buffer"].shape == (lengths[1], hidden)
        assert int(entry["reservoir_used"]) == lengths[1]
        assert entry["max_tokens"] == lengths[1]

        processor._materialize_reservoir_provenance(entry)
        assert set(entry["provenance"]) == expected
        for packed_row, (source, row) in enumerate(entry["provenance"]):
            assert torch.equal(entry["inputs"][0][0, packed_row], rows[source][row])


def test_concurrent_captures_keep_the_lowest_priority_rows():
    """The real dynamic path must not shrink when captures interleave (#5333).

    The small capture books its cap first, then waits until the larger capture
    has merged. It then merges with its now-stale smaller cap.
    """

    hidden = 3
    processor = _processor(max_tokens=None, hidden=hidden)
    module_name = "mlp.experts.7.gate_proj"
    lengths = {0: 8, 1: 64}
    small_ready = threading.Event()
    large_merged = threading.Event()
    recorded = {}
    record_lock = threading.Lock()
    real_priorities = processor._reservoir_priorities

    def gated_priorities(source_index, count):
        values = real_priorities(source_index, count)
        with record_lock:
            recorded[source_index] = values.clone()
        if count == lengths[0]:
            small_ready.set()
            assert large_merged.wait(10), "the larger capture did not merge"
        else:
            assert small_ready.wait(10), "the smaller capture did not book its cap"
        return values

    processor._reservoir_priorities = gated_priorities
    errors = []

    def capture(source, length):
        try:
            processor._set_current_batch_index(source)
            processor._record_input_feature(
                module_name, torch.full((1, length, hidden), float(source))
            )
        except BaseException as exc:  # surfaced on the test thread below
            errors.append(exc)
        finally:
            if source == 1:
                large_merged.set()

    small = threading.Thread(target=capture, args=(0, lengths[0]), daemon=True)
    large = threading.Thread(target=capture, args=(1, lengths[1]), daemon=True)
    small.start()
    small_booked = small_ready.wait(10)
    large.start()
    small.join(timeout=15)
    large.join(timeout=15)

    assert small_booked, "the smaller capture did not reach its merge"
    assert not small.is_alive() and not large.is_alive()
    assert errors == []

    entry = processor.tasks[module_name]
    assert entry["reservoir_buffer"].shape == (lengths[1], hidden)
    assert int(entry["reservoir_used"]) == lengths[1]
    assert entry["max_tokens"] == lengths[1]

    expected_indices = torch.topk(
        torch.cat([recorded[0], recorded[1]]), lengths[1], largest=False
    ).indices
    expected = {
        (0, int(index)) if index < lengths[0] else (1, int(index) - lengths[0])
        for index in expected_indices.tolist()
    }
    processor._materialize_reservoir_provenance(entry)
    assert set(entry["provenance"]) == expected


def test_one_expert_mixed_plan_reservoir_replays_exact_rows_and_mapping():
    """Plan -> reservoir -> partial plan -> reservoir keeps one owned row set.

    The routed expert alternates between plan-matched and dynamic captures, and
    the batches complete out of calibration order.  Every retained row must
    replay exactly once with its own local row index and position, and the
    finalized entry must still map each row back to its calibration batch.
    """

    hidden = 2
    processor = _processor(max_tokens=16, hidden=hidden)
    lengths = [6, 4, 5, 3]
    processor.inputs_cache = _cache(lengths, hidden)
    plan = _TokenRowPlan(
        lengths=lengths,
        budget=8,
        max_tokens=16,
        quotas=[2, 2, 2, 2],
        local_indices={
            0: torch.tensor([0, 4]),
            1: torch.tensor([1, 3]),
            2: torch.tensor([1, 3]),
            3: torch.tensor([0, 2]),
        },
    )
    processor._token_row_plan_for_module = lambda *args, **kwargs: plan
    module_name = "mlp.experts.11.gate_proj"

    # Batch 0 and the partial-plan batch 3 match; batches 2 and 1 arrive with
    # routed row counts that do not match the plan and open the reservoir.
    captures = [
        (0, 6),  # plan: rows 0 and 4
        (2, 4),  # routed mismatch: every row
        (3, 3),  # partial plan: rows 0 and 2
        (1, 2),  # routed mismatch: every row
    ]
    for batch, length in captures:
        processor._set_current_batch_index(batch)
        values = (
            torch.arange(length, dtype=torch.float32) + 100.0 * batch
        ).reshape(1, length, 1)
        processor._record_input_feature(
            module_name, values.expand(1, length, hidden).clone()
        )

    state = _AWQLayerState(modules={module_name: torch.nn.Linear(hidden, hidden)})
    features = processor._layer_input_features(state)
    replayed = features[module_name]

    expected_values = [
        0.0,
        4.0,
        200.0,
        201.0,
        202.0,
        203.0,
        300.0,
        302.0,
        100.0,
        101.0,
    ]
    assert [int(value) for value in replayed[0, :, 0].tolist()] == expected_values
    assert processor._awq_feature_kwargs[module_name]["position_ids"].tolist() == [
        [0, 4, 0, 1, 2, 3, 0, 2, 0, 1]
    ]

    entry = processor.tasks[module_name]
    assert len(entry["provenance"]) == len(expected_values)
    for packed_row, (source, row) in enumerate(entry["provenance"]):
        batch = entry["batch_indices"][source]
        assert batch is not None
        assert 0 <= int(row) < entry["batch_row_counts"][source]
        assert expected_values[packed_row] == 100.0 * int(batch) + int(row)


def test_full_reservoir_keeps_the_owned_population_and_stable_buffer():
    """At capacity, the owner keeps the exact bottom-k rows in one buffer.

    Plan captures seed the first transition with the earliest rows still
    represented, and later routed captures reuse the same backing storage.
    """

    hidden = 1
    cap = 4
    processor = _processor(max_tokens=cap, hidden=hidden)
    lengths = [5, 4]
    plan = _TokenRowPlan(
        lengths=lengths,
        budget=5,
        max_tokens=cap,
        quotas=[3, 2],
        local_indices={0: torch.tensor([0, 2, 4]), 1: torch.tensor([1, 3])},
    )
    processor._token_row_plan_for_module = lambda *args, **kwargs: plan
    module_name = "mlp.experts.12.down_proj"

    submitted = []
    for batch, length in [(0, 5), (1, 4)]:
        processor._set_current_batch_index(batch)
        values = (
            torch.arange(length, dtype=torch.float32) + 100.0 * batch
        ).reshape(1, length, hidden)
        processor._record_input_feature(module_name, values)
        rows = plan.local_indices[batch].tolist()
        priorities = processor._reservoir_priorities(batch, length).index_select(
            0, torch.tensor(rows)
        )
        submitted.extend(
            ((batch, row), float(priority))
            for row, priority in zip(rows, priorities.tolist())
        )

    # First routed capture seeds the reservoir from the plan rows.
    processor._set_current_batch_index(2)
    processor._record_input_feature(
        module_name, torch.tensor([[[200.0], [201.0], [202.0]]])
    )
    entry = processor.tasks[module_name]
    first_buffer = entry["reservoir_buffer"]
    assert first_buffer.shape == (cap, hidden)
    assert int(entry["reservoir_used"]) == cap
    seeded_sources = set(entry["reservoir_sources"][:cap].tolist())
    assert seeded_sources & {0, 1}, "the transition must keep earlier plan rows"
    submitted.extend(
        ((2, row), float(priority))
        for row, priority in enumerate(processor._reservoir_priorities(2, 3).tolist())
    )

    for batch in range(3, 8):
        processor._set_current_batch_index(batch)
        values = (
            torch.arange(3, dtype=torch.float32) + 100.0 * batch
        ).reshape(1, 3, hidden)
        processor._record_input_feature(module_name, values)
        assert processor.tasks[module_name]["reservoir_buffer"] is first_buffer
        submitted.extend(
            ((batch, row), float(priority))
            for row, priority in enumerate(
                processor._reservoir_priorities(batch, 3).tolist()
            )
        )

    expected = {
        pair
        for pair, _priority in sorted(submitted, key=lambda item: item[1])[:cap]
    }
    state = _AWQLayerState(modules={module_name: torch.nn.Linear(hidden, hidden)})
    features = processor._layer_input_features(state)
    entry = processor.tasks[module_name]

    assert features[module_name].shape == (1, cap, hidden)
    assert int(entry["max_tokens"]) == cap
    assert set(entry["provenance"]) == expected
    for packed_row, (source, row) in enumerate(entry["provenance"]):
        batch = entry["batch_indices"][source]
        assert batch is not None
        assert (int(batch), int(row)) in expected
        assert float(features[module_name][0, packed_row, 0]) == (
            100.0 * int(batch) + int(row)
        )


def test_finalization_waits_for_a_booked_capture_before_publishing_replay():
    """A capture that booked a slot before replay must reach the replay view.

    ``_layer_input_features`` used to materialize the reservoir without the
    module lock.  A capture already past its booking could then merge after
    replay had copied the earlier rows, so its rows never reached the forward.
    """

    hidden = 2
    processor = _processor(max_tokens=64, hidden=hidden)
    processor.inputs_cache.attention_masks = [
        torch.ones(1, 3, dtype=torch.bool),
        torch.ones(1, 4, dtype=torch.bool),
    ]
    processor.inputs_cache.position_ids = [
        torch.arange(3, dtype=torch.long).unsqueeze(0),
        torch.arange(4, dtype=torch.long).unsqueeze(0),
    ]
    module_name = "mlp.experts.13.gate_proj"

    processor._set_current_batch_index(0)
    processor._record_input_feature(
        module_name, torch.tensor([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]])
    )

    real_priorities = processor._reservoir_priorities
    booked = threading.Event()
    release = threading.Event()

    def gated_priorities(seed_key, count):
        values = real_priorities(seed_key, count)
        if count == 4:
            booked.set()
            assert release.wait(10), "the replay never released the capture"
        return values

    processor._reservoir_priorities = gated_priorities
    errors = []

    def capture():
        try:
            processor._set_current_batch_index(1)
            processor._record_input_feature(
                module_name,
                torch.tensor([[[100.0, 100.0], [101.0, 101.0], [102.0, 102.0], [103.0, 103.0]]]),
            )
        except Exception as exc:
            errors.append(exc)

    capture_thread = threading.Thread(target=capture, daemon=True)
    capture_thread.start()
    assert booked.wait(10), "the second capture did not book its slot"

    def release_capture():
        assert booked.wait(10)
        release.wait(1.5)
        release.set()

    threading.Thread(target=release_capture, daemon=True).start()

    state = _AWQLayerState(modules={module_name: torch.nn.Linear(hidden, hidden)})
    features = processor._layer_input_features(state)
    capture_thread.join(timeout=15)

    assert not capture_thread.is_alive()
    assert errors == []
    values = [int(value) for value in features[module_name][0, :, 0].tolist()]
    assert values == [0, 1, 2, 100, 101, 102, 103]
    assert processor._awq_feature_kwargs[module_name]["position_ids"].tolist() == [
        [0, 1, 2, 0, 1, 2, 3]
    ]


def _planned_processor(lengths, max_tokens, hidden=4):
    """A token-row processor whose plan is built by the real plan builder."""

    processor = _processor(max_tokens=max_tokens, hidden=hidden)
    processor.inputs_cache = _cache(lengths, hidden)
    # Tag every batch's positions with its calibration index so a replay that
    # names the wrong source is visible in `position_ids`, not just provenance.
    processor.inputs_cache.position_ids = [
        torch.arange(10 * batch, 10 * batch + length, dtype=torch.long).unsqueeze(0)
        for batch, length in enumerate(lengths)
    ]
    return processor


def _capture_planned_batches(processor, module_name, lengths, hidden=4):
    """Capture one calibration batch per length, tagging rows as ``batch*100+row``."""

    for batch, length in enumerate(lengths):
        processor._set_current_batch_index(batch)
        values = (
            torch.arange(length, dtype=torch.float32) + 100.0 * batch
        ).reshape(1, length, 1).expand(1, length, hidden).clone()
        processor._record_input_feature(module_name, values)


def _assert_plan_replay(
    lengths, max_tokens, expected_provenance, expected_batches, expected_positions
):
    hidden = 4
    processor = _planned_processor(lengths, max_tokens, hidden)
    module_name = "mlp.experts.0.gate_proj"
    _capture_planned_batches(processor, module_name, lengths, hidden)

    state = _AWQLayerState(modules={module_name: torch.nn.Linear(hidden, hidden)})
    features = processor._layer_input_features(state)
    entry = processor.tasks[module_name]

    assert entry["provenance"] == expected_provenance
    assert processor._awq_feature_kwargs[module_name]["position_ids"].tolist() == [
        expected_positions
    ]
    for packed_row, (source, row) in enumerate(expected_provenance):
        batch = expected_batches[source]
        assert entry["batch_indices"][source] == batch
        assert float(features[module_name][0, packed_row, 0]) == 100.0 * batch + row


def test_token_row_provenance_keeps_sources_when_zero_quota_batches_lead():
    """A zero-quota batch before a non-empty one must not shift provenance.

    With plan lengths ``[2, 3, 4, 5, 6]`` and ``max_tokens=3`` the real plan
    builder gives quotas ``[1, 0, 1, 0, 1]``.  ``_pack_token_rows`` already
    reports the input-tensor index of each retained row, so applying the
    non-empty-only position map a second time replayed batch 2's row as batch 4
    (#6264).
    """

    lengths = [2, 3, 4, 5, 6]
    processor = _planned_processor(lengths, max_tokens=3)
    plan = processor._token_row_plan_for_module("mlp.experts.0.gate_proj", 4, 3)
    assert plan.quotas == [1, 0, 1, 0, 1]
    assert {batch: rows.tolist() for batch, rows in plan.local_indices.items()} == {
        0: [0],
        2: [2],
        4: [3],
    }

    _assert_plan_replay(
        lengths,
        max_tokens=3,
        expected_provenance=[(0, 0), (2, 2), (4, 3)],
        expected_batches=[0, 1, 2, 3, 4],
        expected_positions=[0, 22, 43],
    )


def test_token_row_provenance_keeps_sources_when_zero_quota_batch_follows():
    """A zero-quota batch after a non-empty one must not shift later sources."""

    lengths = [4, 0, 5, 6]
    processor = _planned_processor(lengths, max_tokens=3)
    plan = processor._token_row_plan_for_module("mlp.experts.0.gate_proj", 4, 3)
    assert plan.quotas == [1, 0, 1, 1]

    _assert_plan_replay(
        lengths,
        max_tokens=3,
        expected_provenance=[(0, 0), (1, 2), (2, 3)],
        expected_batches=[0, 2, 3],
        expected_positions=[0, 22, 33],
    )


def test_token_row_provenance_all_non_empty_plan_is_unchanged():
    """With no empty capture the packed position already is the source index."""

    lengths = [2, 3, 4, 5]
    processor = _planned_processor(lengths, max_tokens=4)
    plan = processor._token_row_plan_for_module("mlp.experts.0.gate_proj", 4, 4)
    assert plan.quotas == [1, 1, 1, 1]

    _assert_plan_replay(
        lengths,
        max_tokens=4,
        expected_provenance=[(0, 0), (1, 1), (2, 2), (3, 2)],
        expected_batches=[0, 1, 2, 3],
        expected_positions=[0, 11, 22, 32],
    )


def test_token_row_provenance_remaps_non_contiguous_local_rows():
    """Sampled rows keep their original row indices across an empty capture."""

    hidden = 4
    lengths = [5, 6, 7, 8]
    processor = _processor(max_tokens=6, hidden=hidden)
    processor.inputs_cache = _cache(lengths, hidden)
    processor.inputs_cache.position_ids = [
        torch.arange(10 * batch, 10 * batch + length, dtype=torch.long).unsqueeze(0)
        for batch, length in enumerate(lengths)
    ]
    plan = _TokenRowPlan(
        lengths=lengths,
        budget=6,
        max_tokens=6,
        quotas=[2, 0, 2, 2],
        local_indices={
            0: torch.tensor([0, 3]),
            2: torch.tensor([1, 5]),
            3: torch.tensor([2, 6]),
        },
    )
    processor._token_row_plan_for_module = lambda *args, **kwargs: plan
    module_name = "mlp.experts.0.gate_proj"
    _capture_planned_batches(processor, module_name, lengths, hidden)

    state = _AWQLayerState(modules={module_name: torch.nn.Linear(hidden, hidden)})
    features = processor._layer_input_features(state)
    entry = processor.tasks[module_name]
    expected_provenance = [(0, 0), (0, 3), (2, 1), (2, 5), (3, 2), (3, 6)]

    assert entry["provenance"] == expected_provenance
    assert processor._awq_feature_kwargs[module_name]["position_ids"].tolist() == [
        [0, 3, 21, 25, 32, 36]
    ]
    for packed_row, (source, row) in enumerate(expected_provenance):
        assert entry["batch_indices"][source] == source
        assert float(features[module_name][0, packed_row, 0]) == 100.0 * source + row


def test_zero_length_token_row_capture_does_not_book_a_batch_slot():
    """An empty capture must not shift the next capture onto its batch.

    The capture path used to append only ``batch_indices`` for a zero-length
    token-row feature, without the ``batch_row_counts`` slot that
    ``_AWQTokenRowOwner`` books.  The next real batch then took slot 0 and its
    provenance resolved to the empty batch (#6264 follow-up).
    """

    hidden = 4
    processor = _processor(max_tokens=4, hidden=hidden)
    processor.inputs_cache = _cache([0, 4], hidden)
    processor.inputs_cache.position_ids = [
        torch.zeros(1, 0, dtype=torch.long),
        torch.arange(10, 14, dtype=torch.long).unsqueeze(0),
    ]
    module_name = "mlp.down_proj"

    processor._set_current_batch_index(0)
    processor._record_input_feature(module_name, torch.empty(1, 0, hidden))
    processor._set_current_batch_index(1)
    processor._record_input_feature(module_name, torch.full((1, 4, hidden), 1.0))

    entry = processor.tasks[module_name]
    assert entry["batch_indices"] == [1]
    assert entry["batch_row_counts"] == [4]

    state = _AWQLayerState(modules={module_name: torch.nn.Linear(hidden, hidden)})
    features = processor._layer_input_features(state)
    assert features[module_name].shape == (1, 4, hidden)
    assert processor._awq_feature_kwargs[module_name]["position_ids"].tolist() == [
        [10, 11, 12, 13]
    ]
