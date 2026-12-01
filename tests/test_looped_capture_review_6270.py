# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for the three blocking review defects on PR #6270.

1. A CUDA looped capture must store architecture positional state on CPU, so
   the final block-boundary layer can concatenate its bank with the CPU replay
   input and no captured bank stays resident on the capture device.
2. The continuation codec must encode/decode the record-backed looped cache
   without losing record identity or payload, with a stable digest.
3. Building a second calibrated processor's cache must not release the first
   processor's records or drop its cache from the live cache list.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.looper.continuation import ContinuationCodec
from tests.test_replay_record_owner_6148 import (
    _build_inkling,
    _build_sensenova,
    _examples,
    _native_final_inputs,
)


def test_inkling_final_block_bank_is_device_consistent():
    """A CUDA capture must not leave the residual bank on the capture device."""

    if not torch.cuda.is_available():
        pytest.skip("device-consistency regression requires CUDA")
    device = torch.device("cuda:0")

    _, model, wrapper, layers, layer_names = _build_inkling(num_hidden_layers=16)
    # 16 layers with the 3-layer attention-residual block size makes the last
    # physical layer (15) both the final layer and a block boundary.
    assert layers[-1].is_block_boundary
    examples = _examples((12,))
    native_final = _native_final_inputs(model, examples)

    wrapper.quantize_config.device = device
    wrapper.build_quantization_input_cache(
        layers=layers,
        calibration_data=examples,
        use_cache=False,
        layer_names=layer_names,
    )
    owner = wrapper._looped_replay_owner
    record = owner.final_layer_records()[0]
    stored_bank = record.positional_state["block_states"]

    additional_inputs = dict(record.layer_input_kwargs)
    additional_inputs["attention_mask"] = record.attention_mask
    additional_inputs["position_ids"] = record.position_ids
    additional_inputs["use_cache"] = False
    prepared = wrapper.prepare_layer_replay_kwargs(
        layer=layers[-1],
        layer_input=list(record.hidden_inputs),
        additional_inputs=additional_inputs,
        target_device=device,
        record=record,
    )
    assert prepared["block_states"].device == device
    # The stored capture payload itself must be host-resident; the replay
    # kwargs are moved back to the target device only when handed to a layer.
    assert stored_bank.device.type == "cpu"

    # The head consumer reads the bank after replaying the final layer. It is
    # built from the stored bank plus the CPU replay input, so it must be CPU
    # and numerically equal to the native (CPU) capture.
    head_bank = record.require_head_state("final_block_bank")
    assert head_bank.device.type == "cpu"
    torch.testing.assert_close(
        head_bank, native_final[0]["bank"], atol=1e-5, rtol=1e-5
    )


def test_looped_input_cache_continuation_round_trip(tmp_path):
    """Checkpoint hashing and restore must preserve record-backed caches."""

    _, model, wrapper, layers, layer_names = _build_inkling()
    examples = _examples((10, 8))
    cache = wrapper.build_quantization_input_cache(
        layers=layers,
        calibration_data=examples,
        use_cache=False,
        layer_names=layer_names,
    )
    owner = cache.replay_owner
    final_record = owner.final_layer_records()[0]
    final_record.set_head_state(
        "probe_head_state", torch.arange(4, dtype=torch.float32)
    )

    digest = ContinuationCodec.sha256([cache], tmp_path)
    assert isinstance(digest, str)
    assert len(digest) == 64
    assert ContinuationCodec.sha256([cache], tmp_path) == digest

    restored = ContinuationCodec.loads(ContinuationCodec.dumps([cache]))[0]
    restored_owner = restored.replay_owner
    assert restored_owner.run == owner.run
    assert restored.captured_batch_count == cache.captured_batch_count
    assert restored.captured_replay_count == cache.captured_replay_count
    assert restored.layer_inputs.identities == cache.layer_inputs.identities

    for physical_layer in range(len(layers)):
        expected = owner.records_for_layer(physical_layer)
        actual = restored_owner.records_for_layer(physical_layer)
        assert [record.identity for record in actual] == [
            record.identity for record in expected
        ]
        for restored_record, original_record in zip(actual, expected):
            assert restored_record.released == original_record.released
            torch.testing.assert_close(
                restored_record.hidden_inputs[0],
                original_record.hidden_inputs[0],
            )
            torch.testing.assert_close(
                restored_record.positional_state["block_states"],
                original_record.positional_state["block_states"],
            )
    torch.testing.assert_close(
        restored_owner.final_layer_records()[0].head_state["probe_head_state"],
        final_record.head_state["probe_head_state"],
    )

    # Every record-backed view and the owner expose the same record object,
    # so a head bank written by replay is visible to the head consumer.
    restored_record = restored.layer_inputs.record_at(0)
    assert restored_record is restored.layer_input_kwargs.record_at(0)
    assert restored_record is restored_owner.records_for_layer(0)[0]
    assert ContinuationCodec.sha256([restored], tmp_path) == digest


def test_second_capture_keeps_first_processor_cache():
    """Two calibrated processors own independent, live looped captures."""

    _, model, wrapper, layers, layer_names = _build_sensenova()
    examples = _examples((6,) * 8)
    first = wrapper.build_quantization_input_cache(
        layers=layers,
        calibration_data=examples,
        use_cache=False,
        layer_names=layer_names,
    )
    first_records = list(first.replay_owner.records_for_layer(0))
    assert len(first_records) == len(examples)
    assert all(record.hidden_inputs for record in first_records)
    assert len(first.layer_inputs) == len(examples)

    second = wrapper.build_quantization_input_cache(
        layers=layers,
        calibration_data=examples,
        use_cache=False,
        layer_names=layer_names,
    )

    assert first.replay_owner.released is False
    assert first.replay_owner.run != second.replay_owner.run
    assert all(record.hidden_inputs for record in first_records)
    assert len(first.layer_inputs) == len(examples)
    assert all(bool(first.layer_inputs[index]) for index in range(len(examples)))
    live_caches = wrapper._looped_input_caches
    assert any(cache is first for cache in live_caches)
    assert any(cache is second for cache in live_caches)

    # `pre_quantize` refreshes each cache from its own capture, not from the
    # most recent processor's records.
    wrapper.pre_quantize(layers[0])
    assert first.layer_inputs.record_at(0) is first.replay_owner.records_for_layer(0)[0]
    assert second.layer_inputs.record_at(0) is second.replay_owner.records_for_layer(0)[0]
    assert all(bool(first.layer_inputs[index]) for index in range(len(examples)))
