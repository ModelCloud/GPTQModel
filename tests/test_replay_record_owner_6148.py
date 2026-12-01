# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Conformance for the one-owner replay-record contract (#6148).

A looped decoder reuses one physical layer several times per forward. Every
captured invocation must carry the immutable identity
``(run, calibration_batch, physical_layer, visit)`` together with its hidden
input, mask, positions and architecture-owned positional state. Scheduling
passes that record through replay, and the final-layer producer and head
consumer read the same record identity.

The suite runs on the tiny real Inkling 2 port (three loop-core visits plus
post-loop layers) and on the Qwen3.5-shaped SenseNova-Loop fixture. Both are
CPU-only.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.looper.replay_records import (
    MissingReplayRecordStateError,
    ReplayRecordError,
    ReplayRecordIdentity,
    ReplayRecordOwner,
    ReplayRecordReleasedError,
)
from gptqmodel.models.definitions.sensenova_loop import SenseNovaLoopQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.looped_capture import LoopedLayerCaptureMixin
from gptqmodel.utils.model import get_layers_with_prefixes
from tests.module_tree.test_inkling2_loop_plan import (
    MODEL_MAP,
    _inkling2_modules,
    _tiny_config,
)
from tests.test_looped_decoder_capture import (
    _LoopedTextModel,
    _sensenova_like_config,
    _wrapper,
)


INKLING_LOOP = {"core_start": 6, "core_end": 12, "num_passes": 3, "gate_rank": 4}


def _build_inkling(*, num_hidden_layers: int = 15, num_passes: int = 3):
    configuration, modeling = _inkling2_modules()
    definition = MODEL_MAP["inkling2_loop"]
    config = _tiny_config(
        configuration,
        num_hidden_layers=num_hidden_layers,
        loop_config=dict(INKLING_LOOP, num_passes=num_passes),
    )
    torch.manual_seed(0)
    model = modeling.Inkling2LoopForConditionalGeneration(config).float().eval()
    assert _convert_model_with_defuser(definition, model, cleanup_original=False)
    layers, layer_names = get_layers_with_prefixes(
        model, definition.extract_layers_node()
    )

    previous = definition.require_load_processor
    definition.require_load_processor = False
    try:
        wrapper = definition(model=model, quantized=False, quantize_config=None)
    finally:
        definition.require_load_processor = previous
    wrapper.quantize_config = SimpleNamespace(
        device=torch.device("cpu"),
        activation_mode=None,
        activation_recipe=None,
        offload_to_disk=False,
        compute_device_filter=None,
    )
    return definition, model, wrapper, layers, layer_names


def _build_sensenova():
    config = _sensenova_like_config()
    model = _LoopedTextModel(config).eval()
    wrapper = _wrapper(model, SenseNovaLoopQModel)
    layers, layer_names = get_layers_with_prefixes(model, ["layers"])
    return config, model, wrapper, layers, layer_names


def _examples(lengths, *, equal_shapes: bool = False):
    examples = []
    for index, length in enumerate(lengths):
        if equal_shapes:
            input_ids = torch.full((1, length), 7 + index, dtype=torch.long)
        else:
            generator = torch.Generator().manual_seed(1000 + index)
            input_ids = torch.randint(0, 64, (1, length), generator=generator)
        examples.append(
            {
                "input_ids": input_ids,
                "attention_mask": torch.ones(1, length, dtype=torch.long),
            }
        )
    return examples


def _native_layer_capture(model, layers, examples, *, capture_head: bool = False):
    """Record the native hidden/bank/messages/mask/positions of every visit."""

    captured = {id(layer): [] for layer in layers}
    head_inputs = []

    def make_pre(module):
        def hook(_module, args, kwargs):
            captured[id(module)].append(
                {
                    "hidden": args[0].detach().clone(),
                    "bank": args[1].detach().clone()
                    if len(args) > 1 and torch.is_tensor(args[1])
                    else None,
                    "messages": args[2].detach().clone()
                    if len(args) > 2 and torch.is_tensor(args[2])
                    else None,
                    "mask": kwargs.get("attention_mask"),
                    "position_ids": kwargs.get("position_ids"),
                }
            )

        return hook

    def make_post(module):
        def hook(_module, _args, _kwargs, output):
            captured[id(module)][-1]["output"] = output.detach().clone()

        return hook

    handles = [
        layer.register_forward_pre_hook(make_pre(layer), with_kwargs=True)
        for layer in layers
    ]
    handles += [
        layer.register_forward_hook(make_post(layer), with_kwargs=True)
        for layer in layers
    ]
    if capture_head:
        handles.append(
            model.lm_head.register_forward_pre_hook(
                lambda _module, args: head_inputs.append(args[0].detach().clone())
            )
        )
    try:
        with torch.no_grad():
            for example in examples:
                model(**example, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return captured, head_inputs


def _assert_records_match_native(
    wrapper,
    layers,
    captured,
    *,
    calibration_batches: int,
):
    """Check every record identity and payload against the native forward."""

    owner = wrapper._looped_replay_owner
    assert isinstance(owner, ReplayRecordOwner)
    assert not owner.released
    seen_identities = set()
    for physical_layer, layer in enumerate(layers):
        records = owner.records_for_layer(physical_layer)
        native = captured[id(layer)]
        assert len(records) == len(native), (physical_layer, len(records), len(native))
        visits_per_batch = {}
        for record, expected in zip(records, native):
            assert record.identity.run == owner.run
            assert 0 <= record.identity.calibration_batch < calibration_batches
            assert record.identity.physical_layer == physical_layer
            visit = visits_per_batch.get(record.identity.calibration_batch, 0)
            assert record.identity.visit == visit
            visits_per_batch[record.identity.calibration_batch] = visit + 1
            assert record.identity not in seen_identities
            seen_identities.add(record.identity)

            assert record.hidden_inputs and len(record.hidden_inputs) == 1
            torch.testing.assert_close(record.hidden_inputs[0], expected["hidden"])
            if expected["bank"] is None:
                assert "block_states" not in record.positional_state
            else:
                torch.testing.assert_close(
                    record.positional_state["block_states"], expected["bank"]
                )
            if expected["messages"] is None:
                assert "messages" not in record.positional_state
            else:
                torch.testing.assert_close(
                    record.positional_state["messages"], expected["messages"]
                )
            if expected["mask"] is None:
                assert record.attention_mask is None
            else:
                torch.testing.assert_close(record.attention_mask, expected["mask"])
            if expected["position_ids"] is None:
                assert record.position_ids is None
            else:
                torch.testing.assert_close(
                    record.position_ids, expected["position_ids"]
                )
        assert sorted(visits_per_batch) == list(range(calibration_batches))


def _replay_record(wrapper, layer, record):
    additional_inputs = dict(record.layer_input_kwargs)
    additional_inputs["attention_mask"] = record.attention_mask
    additional_inputs["position_ids"] = record.position_ids
    additional_inputs["use_cache"] = False
    return wrapper.prepare_layer_replay_kwargs(
        layer=layer,
        layer_input=list(record.hidden_inputs),
        additional_inputs=additional_inputs,
        target_device=torch.device("cpu"),
        record=record,
    )


def _native_final_inputs(model, examples):
    final_inputs = []
    handle = model.model.language_model.final_input.register_forward_pre_hook(
        lambda _module, args: final_inputs.append(
            {"bank": args[0].detach().clone(), "hidden": args[1].detach().clone()}
        )
    )
    try:
        with torch.no_grad():
            for example in examples:
                model(**example, use_cache=False)
    finally:
        handle.remove()
    return final_inputs


def test_inkling_records_every_visit_and_exact_head_input():
    """Every core visit and post-loop layer has its own identified payload."""

    definition, model, wrapper, layers, layer_names = _build_inkling()
    assert issubclass(definition, LoopedLayerCaptureMixin)
    examples = _examples((12, 9))

    captured, native_head_inputs = _native_layer_capture(
        model, layers, examples, capture_head=True
    )
    native_final = _native_final_inputs(model, examples)
    assert len(native_final) == len(examples)

    cache = wrapper.build_quantization_input_cache(
        layers=layers,
        calibration_data=examples,
        use_cache=False,
        layer_names=layer_names,
    )
    assert cache.captured_batch_count == len(examples)
    assert cache.captured_replay_count == 6
    _assert_records_match_native(
        wrapper, layers, captured, calibration_batches=len(examples)
    )

    # Three core visits per batch, one visit for a post-loop layer.
    owner = wrapper._looped_replay_owner
    core_records = owner.records_for_layer(6)
    assert len(core_records) == 3 * len(examples)
    assert {record.identity.visit for record in core_records} == {0, 1, 2}
    post_loop_records = owner.records_for_layer(12)
    assert len(post_loop_records) == len(examples)
    assert {record.identity.visit for record in post_loop_records} == {0}

    # Replaying a record reproduces that visit's native output.
    for physical_layer, layer in enumerate(layers):
        for record, expected in zip(
            owner.records_for_layer(physical_layer), captured[id(layer)]
        ):
            prepared = _replay_record(wrapper, layer, record)
            with torch.no_grad():
                output = layer(record.hidden_inputs[0], **prepared)
            torch.testing.assert_close(output, expected["output"], atol=1e-6, rtol=0)

    # The final-layer record owns the bank the native head transform consumed.
    final_layer = layers[-1]
    final_records = owner.final_layer_records()
    assert len(final_records) == len(examples)
    final_outputs = []
    for batch_index, record in enumerate(final_records):
        bank = record.require_head_state("final_block_bank")
        torch.testing.assert_close(bank, native_final[batch_index]["bank"])
        torch.testing.assert_close(
            native_final[batch_index]["hidden"],
            captured[id(final_layer)][batch_index]["output"],
        )
        final_outputs.append([captured[id(final_layer)][batch_index]["output"]])

    replayed_head = wrapper.lm_head_pre_quantize_generate_hook(final_outputs)
    for batch_index, output in enumerate(replayed_head):
        torch.testing.assert_close(
            output[0], native_head_inputs[batch_index], atol=1e-6, rtol=0
        )


def _replay_final_layer_interleaved(
    wrapper, final_layer, records, replay_order, rounds=2
):
    by_batch = {}
    for round_index in range(rounds):
        for batch_index in replay_order:
            record = records[batch_index]
            prepared = _replay_record(wrapper, final_layer, record)
            with torch.no_grad():
                output = final_layer(record.hidden_inputs[0], **prepared)
            by_batch[batch_index] = output.detach().clone()
    return by_batch


@pytest.mark.parametrize("equal_shapes", [False, True], ids=["unequal", "equal"])
def test_inkling_interleaved_subset_replay_keeps_batch_identity(equal_shapes):
    """Eight batches, interleaved subset replay twice, one bank per batch."""

    _, model, wrapper, layers, layer_names = _build_inkling()
    lengths = (
        (12, 12, 12, 12, 12, 12, 12, 12)
        if equal_shapes
        else (12, 9, 14, 7, 11, 8, 13, 10)
    )
    examples = _examples(lengths, equal_shapes=equal_shapes)
    captured, native_head_inputs = _native_layer_capture(
        model, layers, examples, capture_head=True
    )
    native_final = _native_final_inputs(model, examples)

    wrapper.build_quantization_input_cache(
        layers=layers,
        calibration_data=examples,
        use_cache=False,
        layer_names=layer_names,
    )
    final_layer = layers[-1]
    final_records = wrapper._looped_replay_owner.final_layer_records()
    assert len(final_records) == len(examples)

    replay_order = [0, 4, 1, 5, 2, 6, 3, 7]
    assert replay_order != sorted(replay_order)
    replayed_outputs = _replay_final_layer_interleaved(
        wrapper, final_layer, final_records, replay_order, rounds=2
    )

    # One final bank per batch, each owned by that batch's record.
    banks = [
        final_records[batch_index].require_head_state("final_block_bank")
        for batch_index in range(len(examples))
    ]
    assert len(banks) == len(examples)
    for batch_index, bank in enumerate(banks):
        torch.testing.assert_close(bank, native_final[batch_index]["bank"])
    if equal_shapes:
        # Distinct values per batch: shape compatibility must not hide a
        # wrong association.
        for left in range(len(banks)):
            for right in range(left + 1, len(banks)):
                assert not torch.allclose(banks[left], banks[right])

    replayed_head = wrapper.lm_head_pre_quantize_generate_hook(
        [[replayed_outputs[index]] for index in range(len(examples))]
    )
    for batch_index, output in enumerate(replayed_head):
        torch.testing.assert_close(
            output[0],
            native_head_inputs[batch_index],
            atol=1e-6,
            rtol=0,
            msg=f"lm_head calibration batch {batch_index}",
        )


def test_missing_record_identity_and_head_state_raise():
    """Missing identity or required bank raises before head calibration."""

    _, model, wrapper, layers, layer_names = _build_inkling()
    examples = _examples((10, 8))
    captured, _ = _native_layer_capture(model, layers, examples)
    wrapper.build_quantization_input_cache(
        layers=layers,
        calibration_data=examples,
        use_cache=False,
        layer_names=layer_names,
    )
    owner = wrapper._looped_replay_owner
    final_layer = layers[-1]
    final_records = owner.final_layer_records()

    # A record from another run cannot select live state.
    foreign = ReplayRecordIdentity(
        run=owner.run + 1,
        calibration_batch=0,
        physical_layer=len(layers) - 1,
        visit=0,
    )
    with pytest.raises(ReplayRecordError, match="belongs to capture run"):
        owner.require_record(foreign)

    # Missing required head state raises instead of silently using norm(h).
    final_records[0].head_state.clear()
    head_inputs = [
        [captured[id(final_layer)][batch_index]["output"]]
        for batch_index in range(len(examples))
    ]
    with pytest.raises(MissingReplayRecordStateError, match="final_block_bank"):
        wrapper.lm_head_pre_quantize_generate_hook(head_inputs)

    # A final-layer replay without an identified record cannot associate its
    # bank with the head consumer.
    additional_inputs = dict(final_records[0].layer_input_kwargs)
    additional_inputs["attention_mask"] = final_records[0].attention_mask
    additional_inputs["position_ids"] = final_records[0].position_ids
    additional_inputs["use_cache"] = False
    with pytest.raises(MissingReplayRecordStateError, match="no identified replay record"):
        wrapper.prepare_layer_replay_kwargs(
            layer=final_layer,
            layer_input=list(final_records[0].hidden_inputs),
            additional_inputs=additional_inputs,
            target_device=torch.device("cpu"),
            record=None,
        )


def test_consumed_final_layer_keeps_head_bank_until_head_calibration():
    """Releasing the last activation consumer must not drop the head bank."""

    _, model, wrapper, layers, layer_names = _build_inkling()
    examples = _examples((8, 6))
    captured, native_head = _native_layer_capture(
        model, layers, examples, capture_head=True
    )
    wrapper.build_quantization_input_cache(
        layers=layers,
        calibration_data=examples,
        use_cache=False,
        layer_names=layer_names,
    )
    final_layer = layers[-1]
    bucket = wrapper._looped_per_layer[id(final_layer)]
    for record in bucket["records"]:
        _replay_record(wrapper, final_layer, record)

    # `ForwardExecutor._release_consumed_input` clears each batch's activation
    # after its last replay consumer. The head bank must survive that release.
    for index in range(len(bucket["layer_inputs"])):
        bucket["layer_inputs"].release_batch(index)
    assert all(not record.hidden_inputs for record in bucket["records"])
    assert all("final_block_bank" in record.head_state for record in bucket["records"])

    final_outputs = [
        [captured[id(final_layer)][index]["output"]] for index in range(len(examples))
    ]
    replayed = wrapper.lm_head_pre_quantize_generate_hook(final_outputs)
    for index, output in enumerate(replayed):
        torch.testing.assert_close(output[0], native_head[index], atol=1e-6, rtol=0)


def test_sensenova_records_share_the_same_owner_contract():
    """SenseNova-Loop migrates to the same identified records."""

    config, model, wrapper, layers, layer_names = _build_sensenova()
    assert issubclass(SenseNovaLoopQModel, LoopedLayerCaptureMixin)
    examples = _examples((6, 6, 6))
    captured, _ = _native_layer_capture(model, layers, examples)

    cache = wrapper.build_quantization_input_cache(
        layers=layers,
        calibration_data=examples,
        use_cache=False,
        layer_names=layer_names,
    )
    owner = wrapper._looped_replay_owner
    assert isinstance(owner, ReplayRecordOwner)
    assert cache.captured_batch_count == len(examples)
    assert cache.captured_replay_count == 2 * len(examples)
    _assert_records_match_native(
        wrapper, layers, captured, calibration_batches=len(examples)
    )

    # A post-loop layer has one visit per batch and replays its exact input.
    first_post_loop = config.loop_settings["end"]
    records = owner.records_for_layer(first_post_loop)
    assert len(records) == len(examples)
    for record, expected in zip(records, captured[id(layers[first_post_loop])]):
        prepared = _replay_record(wrapper, layers[first_post_loop], record)
        with torch.no_grad():
            output = layers[first_post_loop](record.hidden_inputs[0], **prepared)
        torch.testing.assert_close(output, expected["output"], atol=1e-6, rtol=0)


def test_one_visit_model_control_keeps_batch_and_replay_counts_aligned():
    """An ordinary one-visit model records one visit per calibration batch."""

    config = _sensenova_like_config()
    config.__dict__["loop_settings"] = {"start": 2, "end": 6, "eval_count": 1}
    model = _LoopedTextModel(config).eval()
    wrapper = _wrapper(model, SenseNovaLoopQModel)
    layers, layer_names = get_layers_with_prefixes(model, ["layers"])
    examples = _examples((5, 7))

    cache = wrapper.build_quantization_input_cache(
        layers=layers,
        calibration_data=examples,
        use_cache=False,
        layer_names=layer_names,
    )
    assert cache.captured_batch_count == len(examples)
    assert cache.captured_replay_count == len(examples)
    owner = wrapper._looped_replay_owner
    for physical_layer in range(len(layers)):
        records = owner.records_for_layer(physical_layer)
        assert [record.identity.visit for record in records] == [0] * len(examples)
        assert [record.identity.calibration_batch for record in records] == list(
            range(len(examples))
        )


class _FailingLoopedModel(torch.nn.Module):
    """A tiny looped decoder that raises on a sentinel calibration batch."""

    def __init__(self, dim: int = 8, loops: int = 2, vocab: int = 32):
        super().__init__()
        self.loops = loops
        self.model = torch.nn.Module()
        self.model.embed = torch.nn.Embedding(vocab, dim)
        self.model.layers = torch.nn.ModuleList(
            [torch.nn.Linear(dim, dim) for _ in range(2)]
        )
        self.lm_head = torch.nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids=None, attention_mask=None, use_cache=False):
        del attention_mask, use_cache
        if int(input_ids[0, 0]) == 0:
            raise RuntimeError("injected capture failure")
        hidden = self.model.embed(input_ids)
        for _ in range(self.loops):
            for layer in self.model.layers:
                hidden = hidden + torch.tanh(layer(hidden))
        return self.lm_head(hidden)


def _good_examples(value: int, count: int):
    return [
        {
            "input_ids": torch.full((1, 4), value, dtype=torch.long),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
        }
        for _ in range(count)
    ]


def test_capture_failure_releases_hooks_and_prior_run_identities():
    """A failed capture releases its records; a fresh run gets new identities."""

    from tests.test_looped_decoder_capture import _SyntheticLoopedQModel

    model = _FailingLoopedModel(loops=2)
    wrapper = _wrapper(model, _SyntheticLoopedQModel)
    layers, layer_names = get_layers_with_prefixes(model, ["model.layers"])
    examples = _good_examples(5, 1) + _good_examples(0, 1)

    observed = {}
    original_begin = ReplayRecordOwner.begin_record

    def begin_record(self, **kwargs):
        record = original_begin(self, **kwargs)
        observed.setdefault("owner", self)
        observed.setdefault("identity", record.identity)
        return record

    ReplayRecordOwner.begin_record = begin_record
    try:
        with pytest.raises(RuntimeError, match="injected capture failure"):
            wrapper.build_quantization_input_cache(
                layers=layers,
                calibration_data=examples,
                use_cache=False,
                layer_names=layer_names,
            )
    finally:
        ReplayRecordOwner.begin_record = original_begin

    old_owner = observed["owner"]
    old_identity = observed["identity"]
    assert old_owner.released
    with pytest.raises(ReplayRecordReleasedError):
        old_owner.require_record(old_identity)
    assert wrapper._looped_replay_owner is None
    assert wrapper._looped_per_layer is None
    assert all(not layer._forward_pre_hooks for layer in layers)

    # A fresh capture run owns fresh records with a different run id.
    wrapper.build_quantization_input_cache(
        layers=layers,
        calibration_data=_good_examples(6, 2),
        use_cache=False,
        layer_names=layer_names,
    )
    new_owner = wrapper._looped_replay_owner
    assert new_owner.run != old_owner.run
    with pytest.raises(ReplayRecordReleasedError):
        old_owner.require_record(old_identity)
    new_records = new_owner.records_for_layer(0)
    assert new_records
    assert all(record.identity.run == new_owner.run for record in new_records)


def test_failed_run_cleanup_releases_replay_records(monkeypatch):
    """A replay failure's run cleanup releases records and their head banks."""

    from gptqmodel.looper.module_looper import ModuleLooper

    _, _, wrapper, layers, layer_names = _build_inkling()
    examples = _examples((6,))
    wrapper.build_quantization_input_cache(
        layers=layers,
        calibration_data=examples,
        use_cache=False,
        layer_names=layer_names,
    )
    owner = wrapper._looped_replay_owner
    assert not owner.released
    final_layer = layers[-1]
    record = owner.final_layer_records()[0]
    _replay_record(wrapper, final_layer, record)
    assert "final_block_bank" in record.head_state

    # Inject a replay failure, then run the same failed-run cleanup the looper
    # uses on cancellation.
    def failing(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("injected replay failure")

    monkeypatch.setattr(wrapper, "prepare_layer_replay_kwargs", failing)
    with pytest.raises(RuntimeError, match="injected replay failure"):
        _replay_record(wrapper, final_layer, record)

    looper = ModuleLooper.__new__(ModuleLooper)
    looper.gptq_model = wrapper
    looper.processors = ()
    looper._release_failed_run_processors()

    assert owner.released
    assert record.released
    assert record.head_state == {}
    assert wrapper._looped_replay_owner is None
    with pytest.raises(ReplayRecordReleasedError):
        owner.require_record(record.identity)
