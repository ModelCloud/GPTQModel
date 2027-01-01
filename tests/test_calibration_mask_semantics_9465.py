# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression and contract tests for explicit calibration mask semantics (#9465)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from test_checkpoint_quantization import _tiny_native

import gptqmodel.utils.attn_mask as attn_mask_mod
from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.looper.input_cache import CapturedAttnMasks
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models.base import _calibration_tokens_per_row
from gptqmodel.quantization.config import GPTQConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.utils.attn_mask import (
    MaskKind,
    MaskShapeError,
    apply_keep_mask_bt,
    normalize_seq_mask,
)
from gptqmodel.utils.calibration import (
    calibration_masked_input_width,
    prepare_calibration_dataset,
    resolve_calibration_mask_kind,
)
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.looper_helpers import normalize_replay_keep_mask, replay_keep_mask


def _qmodel(max_positions: int = 128):
    return SimpleNamespace(
        tokenizer=SimpleNamespace(pad_token_id=0, padding_side="right", truncation_side="right"),
        support_batch_quantize=True,
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=max_positions)),
    )


def _row_form(ids_rows, mask_rows):
    return [{"input_ids": ids, "attention_mask": mask} for ids, mask in zip(ids_rows, mask_rows)]


def _column_form(ids_rows, mask_rows):
    return {"input_ids": ids_rows, "attention_mask": mask_rows}


def _rows_snapshot(prepared):
    return [(row["input_ids"].tolist(), row["attention_mask"].tolist()) for row in prepared]


@pytest.mark.parametrize("layout", ["rows", "columns"])
def test_fractional_float_keep_mask_beside_zero_row_matches_integer_control(layout):
    ids_rows = [[11, 12, 13], [21, 22, 23, 24]]
    float_masks = [[1.0, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0]]
    int_masks = [[1, 1, 0], [0, 0, 0, 0]]

    builder = _row_form if layout == "rows" else _column_form
    float_data = builder(ids_rows, float_masks)
    int_data = builder(ids_rows, int_masks)

    qmodel = _qmodel()
    assert resolve_calibration_mask_kind(_row_form(ids_rows, float_masks)) is MaskKind.KEEP
    assert _calibration_tokens_per_row(qmodel, CalibrationConfig(dataset=float_data)) == 2
    assert _calibration_tokens_per_row(qmodel, CalibrationConfig(dataset=int_data)) == 2

    float_prepared = prepare_calibration_dataset(qmodel, float_data, calibration_data_min_length=0)
    int_prepared = prepare_calibration_dataset(qmodel, int_data, calibration_data_min_length=0)
    assert _rows_snapshot(float_prepared) == _rows_snapshot(int_prepared)
    assert _rows_snapshot(float_prepared) == [([[11, 12]], [[1, 1]])]


def test_fractional_only_float_keep_mask_drops_zero_row():
    ids_rows = [[11, 12, 13], [21, 22, 23]]
    float_masks = [[0.5, 0.25, 0.0], [0.0, 0.0, 0.0]]
    int_masks = [[1, 1, 0], [0, 0, 0]]

    qmodel = _qmodel()
    for data, expected in ((_row_form(ids_rows, float_masks), _row_form(ids_rows, int_masks)),
                           (_column_form(ids_rows, float_masks), _column_form(ids_rows, int_masks))):
        assert _calibration_tokens_per_row(qmodel, CalibrationConfig(dataset=data)) == 2
        got = prepare_calibration_dataset(qmodel, data, calibration_data_min_length=0)
        ref = prepare_calibration_dataset(qmodel, expected, calibration_data_min_length=0)
        assert _rows_snapshot(got) == _rows_snapshot(ref)


@pytest.mark.parametrize("layout", ["rows", "columns"])
def test_legacy_all_zero_float_mask_stays_additive(layout):
    ids_rows = [[11, 12, 13], [21, 22, 23]]
    zero_masks = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    builder = _row_form if layout == "rows" else _column_form
    data = builder(ids_rows, zero_masks)

    qmodel = _qmodel()
    assert resolve_calibration_mask_kind(_row_form(ids_rows, zero_masks)) is MaskKind.ADDITIVE
    assert _calibration_tokens_per_row(qmodel, CalibrationConfig(dataset=data)) == 3
    prepared = prepare_calibration_dataset(qmodel, data, calibration_data_min_length=0)
    assert _rows_snapshot(prepared) == [
        ([[11, 12, 13]], [[1, 1, 1]]),
        ([[21, 22, 23]], [[1, 1, 1]]),
    ]

    single = _row_form([[11, 12, 13]], [[0.0, 0.0, 0.0]])
    assert _calibration_tokens_per_row(qmodel, CalibrationConfig(dataset=single)) == 3
    single_prepared = prepare_calibration_dataset(qmodel, single, calibration_data_min_length=0)
    assert _rows_snapshot(single_prepared) == [([[11, 12, 13]], [[1, 1, 1]])]


@pytest.mark.parametrize("layout", ["rows", "columns"])
def test_fractional_float_keep_mask_matches_integer_packed_gptq_layer(layout):
    generator = torch.Generator().manual_seed(9465)
    weight = torch.randn(8, 16, generator=generator) * 0.2
    hidden = torch.randn(2, 3, 16, generator=generator)
    ids_rows = [[11, 12, 13], [21, 22, 23]]
    float_masks = [[1.0, 0.5, 0.0], [0.0, 0.0, 0.0]]
    int_masks = [[1, 1, 0], [0, 0, 0]]
    builder = _row_form if layout == "rows" else _column_form

    def run(masks):
        prepared = prepare_calibration_dataset(
            _qmodel(), builder(ids_rows, masks), calibration_data_min_length=0
        )
        layer = nn.Linear(16, 8, bias=False)
        with torch.no_grad():
            layer.weight.copy_(weight)
        task = GPTQ(
            NamedModule(layer, "proj", "model.layers.0.proj", 0),
            GPTQConfig(bits=4, group_size=8, desc_act=False, offload=OffloadConfig(enabled=False)),
        )
        task.quantizer.configure(perchannel=True)
        for row_idx, row in enumerate(prepared):
            keep = row["attention_mask"].bool()
            task.add_batch(
                apply_keep_mask_bt(hidden[row_idx : row_idx + 1, : keep.shape[1]], keep), None
            )
        return task.quantize(blocksize=8)[:4]

    for actual, expected in zip(run(float_masks), run(int_masks)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["rows", "columns"])
def test_fractional_float_keep_mask_matches_integer_packed_model(tmp_path, layout):
    native, _ = _tiny_native(tmp_path, "llama")
    ids_rows = [[11, 12, 13, 14], [21, 22, 23, 24]]
    float_masks = [[1.0, 0.5, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0]]
    int_masks = [[1, 1, 1, 0], [0, 0, 0, 0]]
    builder = _row_form if layout == "rows" else _column_form

    def quantize(masks):
        cfg = QuantizeConfig(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
        model = GPTQModel.load(str(native), quantization=cfg, backend=BACKEND.TORCH)
        data = builder(ids_rows, masks)
        model.quantize(CalibrationConfig(dataset=data, batch_size=1, min_length=1), backend=BACKEND.TORCH)
        return {
            name: tensor.clone()
            for name, tensor in model.model.state_dict().items()
            if name.endswith(("qweight", "qzeros", "scales", "g_idx"))
        }

    float_packed = quantize(float_masks)
    int_packed = quantize(int_masks)
    assert float_packed.keys() == int_packed.keys()
    for name in float_packed:
        torch.testing.assert_close(float_packed[name], int_packed[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    "ids,bad_mask",
    [
        ([[10, 11, 12], [20, 21, 22]], [[1, 0], [0, 1], [1, 1]]),
        ([[10, 11, 12], [20, 21, 22]], torch.zeros((3, 1, 1, 3), dtype=torch.float32)),
        ([[10, 11, 12], [20, 21, 22]], torch.zeros((2, 1, 4, 4), dtype=torch.float32)),
    ],
)
def test_mismatched_and_transposed_masks_are_rejected(ids, bad_mask):
    expected_shape = (2, 3)
    with pytest.raises(MaskShapeError):
        normalize_seq_mask(torch.as_tensor(bad_mask), expected_shape=expected_shape)
    assert calibration_masked_input_width(ids, bad_mask) is None
    with pytest.raises(ValueError, match="attention_mask shape .* does not match input_ids shape"):
        prepare_calibration_dataset(
            _qmodel(),
            [{"input_ids": ids, "attention_mask": bad_mask}],
            calibration_data_min_length=0,
        )


def test_user_prefix_count_mask_rejected_while_replay_preserves_layer_arg():
    counts = torch.tensor([[0, 1, 1, 2]], dtype=torch.long)
    ids = [10, 11, 12]

    # Geometry-only seq_len must not opt user calls into prefix-count differencing.
    assert normalize_seq_mask(counts, seq_len=3).shape == (1, 4)
    with pytest.raises(MaskShapeError):
        normalize_seq_mask(counts, expected_shape=(1, 3))
    assert calibration_masked_input_width(ids, counts) is None
    with pytest.raises(ValueError, match="attention_mask shape .* does not match input_ids shape"):
        prepare_calibration_dataset(
            _qmodel(),
            [{"input_ids": ids, "attention_mask": counts}],
            calibration_data_min_length=0,
        )

    # Replay explicitly requests compression-count differencing while leaving
    # the layer's original attention_mask tensor intact.
    layer_input = [torch.empty((1, 3, 8))]
    keep = normalize_replay_keep_mask(counts, layer_input)
    assert keep.dtype is torch.bool
    assert keep.tolist() == [[True, False, True]]

    captured = CapturedAttnMasks()
    captured.capture(counts, keep)
    assert captured[0] is counts
    assert torch.equal(captured[0], counts)
    replayed = replay_keep_mask(None, captured[0], layer_input, counts.device)
    assert replayed.tolist() == [[True, False, True]]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    ],
)
@pytest.mark.parametrize("order", [(MaskKind.KEEP, MaskKind.ADDITIVE), (MaskKind.ADDITIVE, MaskKind.KEEP)])
def test_warm_cache_isolates_explicit_mask_kinds_and_mutations(monkeypatch, device, order):
    calls = []
    original = attn_mask_mod._normalize_seq_mask

    def counting(mask, seq_len=None, **kwargs):
        calls.append(kwargs.get("kind"))
        return original(mask, seq_len=seq_len, **kwargs)

    monkeypatch.setattr(attn_mask_mod, "_normalize_seq_mask", counting)
    zeros = torch.zeros((1, 4), dtype=torch.float32, device=device)
    expected = {
        MaskKind.KEEP: torch.zeros((1, 4), dtype=torch.bool, device=device),
        MaskKind.ADDITIVE: torch.ones((1, 4), dtype=torch.bool, device=device),
    }

    first_kind, second_kind = order
    first = normalize_seq_mask(zeros, kind=first_kind)
    second = normalize_seq_mask(zeros, kind=second_kind)
    assert torch.equal(first, expected[first_kind])
    assert torch.equal(second, expected[second_kind])
    assert calls == [first_kind, second_kind]

    # Warm hits reuse per-kind entries without re-running reduction.
    first.fill_(first_kind is MaskKind.KEEP)
    second.fill_(second_kind is MaskKind.KEEP)
    assert torch.equal(normalize_seq_mask(zeros, kind=first_kind), expected[first_kind])
    assert torch.equal(normalize_seq_mask(zeros, kind=second_kind), expected[second_kind])
    assert calls == [first_kind, second_kind]

    # In-place source updates invalidate both kind entries immediately.
    zeros[0, 1] = 1.0
    zeros[0, 2] = -10_000.0
    assert normalize_seq_mask(zeros, kind=MaskKind.KEEP).cpu().tolist() == [[False, True, False, False]]
    assert normalize_seq_mask(zeros, kind=MaskKind.ADDITIVE).cpu().tolist() == [[True, True, False, True]]

    # Inference tensors remain uncached and track in-place mutations directly.
    with torch.inference_mode():
        inf_mask = torch.zeros((1, 4), dtype=torch.float32, device=device)
        cache_len = len(attn_mask_mod._KEEP_MASK_CACHE)
        assert normalize_seq_mask(inf_mask, kind=MaskKind.KEEP).cpu().tolist() == [[False] * 4]
        assert normalize_seq_mask(inf_mask, kind=MaskKind.ADDITIVE).cpu().tolist() == [[True] * 4]
        assert len(attn_mask_mod._KEEP_MASK_CACHE) == cache_len
        inf_mask[0, 0] = 0.5
        inf_mask[0, 3] = -1.0
        assert normalize_seq_mask(inf_mask, kind=MaskKind.KEEP).cpu().tolist() == [[True, False, False, False]]
        assert normalize_seq_mask(inf_mask, kind=MaskKind.ADDITIVE).cpu().tolist() == [[True, True, True, False]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_normalize_seq_mask_avoids_device_sync_and_isolates_streams(monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    zeros = torch.zeros((2, 1, 8, 8), dtype=torch.float32, device=device)

    torch.cuda.set_sync_debug_mode("error")
    try:
        keep_res = normalize_seq_mask(zeros, kind=MaskKind.KEEP)
        add_res = normalize_seq_mask(zeros, kind=MaskKind.ADDITIVE)
        auto_res = normalize_seq_mask(zeros)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert keep_res.dtype is torch.bool and not bool(keep_res.any().item())
    assert add_res.dtype is torch.bool and bool(add_res.all().item())
    assert auto_res.dtype is torch.bool and bool(auto_res.all().item())

    reductions = []
    original = attn_mask_mod._normalize_seq_mask

    def record(mask, seq_len=None, **kwargs):
        reductions.append((torch.cuda.current_stream(mask.device), kwargs.get("kind")))
        return original(mask, seq_len=seq_len, **kwargs)

    monkeypatch.setattr(attn_mask_mod, "_normalize_seq_mask", record)
    first = torch.cuda.Stream(device=device)
    second = torch.cuda.Stream(device=device)
    mask = torch.zeros((1, 16), dtype=torch.float32, device=device)
    first.wait_stream(torch.cuda.current_stream(device))
    second.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(first):
        a_keep = normalize_seq_mask(mask, kind=MaskKind.KEEP)
        a_add = normalize_seq_mask(mask, kind=MaskKind.ADDITIVE)
        _ = normalize_seq_mask(mask, kind=MaskKind.KEEP)
    with torch.cuda.stream(second):
        b_keep = normalize_seq_mask(mask, kind=MaskKind.KEEP)
        b_add = normalize_seq_mask(mask, kind=MaskKind.ADDITIVE)
        _ = normalize_seq_mask(mask, kind=MaskKind.ADDITIVE)

    first.synchronize()
    second.synchronize()
    assert reductions == [
        (first, MaskKind.KEEP),
        (first, MaskKind.ADDITIVE),
        (second, MaskKind.KEEP),
        (second, MaskKind.ADDITIVE),
    ]
    assert not bool(a_keep.any().item()) and not bool(b_keep.any().item())
    assert bool(a_add.all().item()) and bool(b_add.all().item())
