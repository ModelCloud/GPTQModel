# SPDX-License-Identifier: Apache-2.0
"""Two-processor head-bank ownership regression for PR #6270.

The lm_head stage receives the final decoder layer's replayed outputs as a
plain list. That list no longer carries the replay records that produced it, so
the stage must name the capture run of the processor it is currently
quantizing. Reading the model-level "most recent capture" pointer instead
pairs the first processor's head inputs with the second capture's
``final_block_bank``:

* unequal sequence lengths raise a concatenation shape error,
* equal shapes silently feed the head the wrong activations.

The old code is exercised through the stage helper's pre-fix fallback (the
plain hook call), so this file fails on the PR head with those exact symptoms.
"""

from __future__ import annotations

import copy
import itertools
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.looper import replay_records, stage_layer
from gptqmodel.looper.input_cache import InputCache
from gptqmodel.looper.replay_records import ReplayRecordOwner
from tests.test_replay_record_owner_6148 import (
    _build_inkling,
    _examples,
    _native_layer_capture,
    _replay_record,
)


# The pre-fix tree has no ambiguity error; keep collection working there so the
# test fails on the head-hook symptoms instead of an import error.
AmbiguousReplayRecordOwnerError = getattr(
    replay_records, "AmbiguousReplayRecordOwnerError", None
)


@pytest.fixture(scope="module")
def inkling_case():
    _, model, wrapper, layers, layer_names = _build_inkling()
    try:
        yield SimpleNamespace(
            model=model,
            wrapper=wrapper,
            layers=layers,
            layer_names=layer_names,
        )
    finally:
        wrapper.release_looped_capture()


@pytest.fixture
def case(inkling_case):
    yield inkling_case
    # Each test owns a fresh pair of captures; release them so the next test
    # starts from the single-capture baseline.
    inkling_case.wrapper.release_looped_capture()


def _distinct_examples(lengths, *, seed):
    examples = []
    for index, length in enumerate(lengths):
        generator = torch.Generator().manual_seed(seed + index)
        input_ids = torch.randint(0, 64, (1, length), generator=generator)
        examples.append(
            {
                "input_ids": input_ids,
                "attention_mask": torch.ones(1, length, dtype=torch.long),
            }
        )
    return examples


def _build_two_captures(case, first_examples, second_examples):
    wrapper = case.wrapper
    first = wrapper.build_quantization_input_cache(
        layers=case.layers,
        calibration_data=first_examples,
        use_cache=False,
        layer_names=case.layer_names,
    )
    second = wrapper.build_quantization_input_cache(
        layers=case.layers,
        calibration_data=second_examples,
        use_cache=False,
        layer_names=case.layer_names,
    )
    # The model-level pointer names the last capture; the per-processor caches
    # stay independent and live side by side.
    assert wrapper._looped_replay_owner is second.replay_owner
    assert first.replay_owner is not second.replay_owner
    return first, second


def _replay_final_layer(wrapper, layers, owner):
    final_layer = layers[-1]
    outputs = []
    for record in owner.final_layer_records():
        prepared = _replay_record(wrapper, final_layer, record)
        with torch.no_grad():
            output = final_layer(record.hidden_inputs[0], **prepared)
        outputs.append([output.detach().clone()])
    return outputs


def _stage_head_hook(wrapper, cache, outputs):
    """Call the head hook exactly as the layer stage does on this checkout.

    The pre-fix tree has no processor-aware helper, so the fallback invokes the
    plain hook and reproduces the defect. After the fix the helper passes the
    capture run of the processor whose outputs these are.
    """

    helper = getattr(stage_layer, "_run_lm_head_pre_quantize_hook", None)
    if helper is None:
        return wrapper.lm_head_pre_quantize_generate_hook(outputs)
    processor = SimpleNamespace(inputs_cache=cache)
    return helper(wrapper, outputs, processor)


def _assert_head_matches(wrapper, outputs, owner, native_head_inputs):
    replayed = _stage_head_hook(wrapper, _cache_for_owner(wrapper, owner), outputs)
    assert len(replayed) == len(native_head_inputs)
    for batch_index, (got, expected) in enumerate(zip(replayed, native_head_inputs)):
        divergence = (got[0] - expected).abs().max().item()
        torch.testing.assert_close(
            got[0],
            expected,
            atol=1e-6,
            rtol=0,
            msg=(
                f"head calibration batch {batch_index} of run {owner.run} "
                f"(max_abs_diff {divergence:.4f})"
            ),
        )
    return replayed


def _cache_for_owner(wrapper, owner):
    for cache in wrapper._looped_input_caches:
        if cache.replay_owner is owner:
            return cache
    raise AssertionError("capture owner has no live cache")


def test_unequal_sequence_lengths_use_each_processors_bank(case):
    wrapper, layers = case.wrapper, case.layers
    first_examples = _examples((12, 9))
    second_examples = _examples((7, 11))
    _, native_head_first = _native_layer_capture(
        case.model, layers, first_examples, capture_head=True
    )
    _, native_head_second = _native_layer_capture(
        case.model, layers, second_examples, capture_head=True
    )

    first, second = _build_two_captures(case, first_examples, second_examples)
    first_outputs = _replay_final_layer(wrapper, layers, first.replay_owner)
    second_outputs = _replay_final_layer(wrapper, layers, second.replay_owner)

    # The banks have different sequence lengths: pairing the first processor's
    # outputs with the second capture raises instead of calibrating the head.
    _assert_head_matches(
        wrapper, first_outputs, first.replay_owner, native_head_first
    )
    _assert_head_matches(
        wrapper, second_outputs, second.replay_owner, native_head_second
    )

    # A plain list with two live captures cannot be attributed to one
    # processor; the hook must refuse rather than read the last capture.
    if AmbiguousReplayRecordOwnerError is None:
        pytest.fail(
            "plain head inputs with two live captures must be rejected instead "
            "of silently reading the last capture"
        )
    with pytest.raises(
        AmbiguousReplayRecordOwnerError, match="capture runs are live"
    ):
        wrapper.lm_head_pre_quantize_generate_hook(first_outputs)


def test_equal_shapes_use_each_processors_bank(case):
    wrapper, layers = case.wrapper, case.layers
    lengths = (12, 9)
    first_examples = _distinct_examples(lengths, seed=5000)
    second_examples = _distinct_examples(lengths, seed=7000)
    _, native_head_first = _native_layer_capture(
        case.model, layers, first_examples, capture_head=True
    )
    _, native_head_second = _native_layer_capture(
        case.model, layers, second_examples, capture_head=True
    )

    first, second = _build_two_captures(case, first_examples, second_examples)
    first_outputs = _replay_final_layer(wrapper, layers, first.replay_owner)
    second_outputs = _replay_final_layer(wrapper, layers, second.replay_owner)

    # Same shapes, different tokens: using the wrong bank is silent corruption.
    first_banks = [
        record.require_head_state("final_block_bank")
        for record in first.replay_owner.final_layer_records()
    ]
    second_banks = [
        record.require_head_state("final_block_bank")
        for record in second.replay_owner.final_layer_records()
    ]
    for left, right in zip(first_banks, second_banks):
        assert left.shape == right.shape
        assert not torch.allclose(left, right)

    _assert_head_matches(
        wrapper, first_outputs, first.replay_owner, native_head_first
    )
    _assert_head_matches(
        wrapper, second_outputs, second.replay_owner, native_head_second
    )

    # The defect's signature: feeding the first processor's outputs the second
    # capture's bank diverges from the native head input.
    corrupted = wrapper.lm_head_pre_quantize_generate_hook(
        first_outputs, replay_owner=second.replay_owner
    )
    divergence = max(
        (got[0] - expected).abs().max().item()
        for got, expected in zip(corrupted, native_head_first)
    )
    assert divergence > 0.1, (
        "the two processors' final banks must differ enough for this test to "
        f"detect the wrong-bank defect (max_abs_diff {divergence})"
    )


def test_explicit_run_does_not_collide_with_a_default_run(monkeypatch):
    # Pin the default sequence so the explicit id is exactly the next one a
    # default owner would mint; the old code reuses it instead of reserving it.
    monkeypatch.setattr(
        replay_records, "_RUN_SEQUENCE", itertools.count(500), raising=False
    )
    monkeypatch.setattr(replay_records, "_RUN_COUNTER", 500, raising=False)
    explicit = ReplayRecordOwner(run=500)
    default = ReplayRecordOwner()
    assert default.run != explicit.run

    explicit_record = explicit.begin_record(
        calibration_batch=0,
        physical_layer=0,
        hidden_inputs=[torch.zeros(1, 2)],
        layer_input_kwargs={},
        position_ids=None,
        attention_mask=None,
    )
    assert default.run != explicit_record.identity.run


def test_looped_input_cache_is_deepcopyable():
    owner = ReplayRecordOwner(final_layer_index=0)
    record = owner.begin_record(
        calibration_batch=0,
        physical_layer=0,
        hidden_inputs=[torch.arange(3)],
        layer_input_kwargs={},
        position_ids=None,
        attention_mask=None,
    )
    record.set_head_state("final_block_bank", torch.arange(4))
    cache = InputCache([], [], [], [])
    cache.replay_owner = owner
    cache.looped_per_layer = {0: {"records": (record,)}}

    clone = copy.deepcopy(cache)
    assert clone.replay_owner is not owner
    assert clone.replay_owner.run == owner.run
    cloned_record = clone.replay_owner.final_layer_records()[0]
    torch.testing.assert_close(
        cloned_record.head_state["final_block_bank"], torch.arange(4)
    )
