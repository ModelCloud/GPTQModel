# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#7894: resuming a spill checkpoint written before the encoder change."""

import pytest
import torch

from gptqmodel.looper.checkpoint_store import (
    CheckpointConfig,
    CheckpointError,
    CheckpointStore,
)
from gptqmodel.looper.continuation import ContinuationCodec
from gptqmodel.looper.gptq_checkpoint import QuantizationCheckpointAdapter
from gptqmodel.looper.input_cache import InputCache, spill_writer


# Digests measured on the two checkouts in #7894 for this exact state.
_PRE_UPDATE_DIGEST = (
    "26d4e8755af4c18017f36261c14f909e6fa57dee557e274b89d961cdeefd8079"
)
_CURRENT_DIGEST = (
    "37d63912b48ae31e9b52c387c310ad251940c8948e1f4143953b3c258cef3572"
)


def _spilled_state(spill_path):
    writer = spill_writer(spill_path, layer_index=0, expected_batches=2)
    writer.put(0, [torch.full((1, 4), 0, dtype=torch.int64)])
    writer.put(1, [torch.full((1, 4), 1, dtype=torch.int64)])
    sequence = writer.finalize()
    return [
        InputCache(
            sequence,
            [{}, {}],
            [None, None],
            [None, None],
            src_inputs=[],
        )
    ]


class _Cache:
    def __init__(self, value):
        self._value = value

    def unwrap(self):
        return self._value


class _Processor:
    def __init__(self, value):
        self.inputs_cache = _Cache(value)


def _adapter(tmp_path, state):
    adapter = object.__new__(QuantizationCheckpointAdapter)
    adapter.processors = [_Processor(state[0])]
    adapter.offload = tmp_path
    return adapter


def test_legacy_digest_reproduces_the_pre_update_encoder(tmp_path):
    state = _spilled_state(tmp_path)

    assert ContinuationCodec.sha256(state, tmp_path) == _CURRENT_DIGEST
    assert ContinuationCodec.sha256_legacy(state, tmp_path) == _PRE_UPDATE_DIGEST


def test_adapter_accepts_legacy_and_current_string_identities(tmp_path):
    state = _spilled_state(tmp_path)
    adapter = _adapter(tmp_path, state)
    actual = {
        "adapter_version": 6,
        "calibration": {"version": 2, "sha256": _CURRENT_DIGEST},
    }

    legacy = adapter.compatible_identity(
        {"adapter_version": 6, "calibration": _PRE_UPDATE_DIGEST}, actual
    )
    assert legacy == {
        "adapter_version": 6,
        "calibration": _PRE_UPDATE_DIGEST,
    }

    # Checkpoints written after #7866 but before this fingerprint was
    # versioned already carry the current digest as a bare string.
    current = adapter.compatible_identity(
        {"adapter_version": 6, "calibration": _CURRENT_DIGEST}, actual
    )
    assert current == {
        "adapter_version": 6,
        "calibration": _CURRENT_DIGEST,
    }


def test_adapter_still_rejects_changed_calibration(tmp_path):
    state = _spilled_state(tmp_path)
    adapter = _adapter(tmp_path, state)
    actual = {
        "adapter_version": 6,
        "calibration": {"version": 2, "sha256": _CURRENT_DIGEST},
    }

    assert (
        adapter.compatible_identity(
            {"adapter_version": 6, "calibration": "0" * 64}, actual
        )
        is None
    )


def test_store_load_accepts_a_legacy_manifest_through_the_compat_hook(tmp_path):
    state = _spilled_state(tmp_path)
    adapter = _adapter(tmp_path, state)
    legacy_identity = {
        "adapter_version": 6,
        "calibration": _PRE_UPDATE_DIGEST,
        "source": "unchanged",
    }
    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        assert store.load(legacy_identity) is None
        store.commit(
            identity=legacy_identity,
            cursor=1,
            continuation=store.put(b"continuation"),
            artifacts={},
        )

    current_identity = {
        **legacy_identity,
        "calibration": {"version": 2, "sha256": _CURRENT_DIGEST},
    }
    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        with pytest.raises(CheckpointError, match="calibration"):
            store.load(current_identity)

    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        manifest = store.load(
            current_identity, identity_compat=adapter.compatible_identity
        )
    assert manifest is not None
    assert manifest["cursor"] == 1


def test_captured_token_mask_does_not_change_checkpoint_identity(tmp_path):
    from gptqmodel.looper.input_cache import CapturedAttentionMasks

    hidden = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
    full_mask = torch.ones((1, 1, 3, 3), dtype=torch.bool).tril()
    compact = torch.ones((1, 3), dtype=torch.bool)
    masks = CapturedAttentionMasks()
    masks.capture(full_mask, compact)
    original = InputCache([[hidden]], [{}], [None], [full_mask])
    cached = InputCache([[hidden]], [{}], [None], masks)

    assert ContinuationCodec.sha256(cached, tmp_path) == ContinuationCodec.sha256(original, tmp_path)
    packed = ContinuationCodec.dumps(cached)
    assert packed == ContinuationCodec.dumps(original)

    restored = ContinuationCodec.loads(packed)
    assert type(restored.attention_masks) is list
    assert torch.equal(restored.attention_masks[0], full_mask)
