# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import gptqmodel.utils.attn_mask as attn_mask
from gptqmodel.utils.attn_mask import apply_keep_mask_bt, normalize_seq_mask


def test_normalize_seq_mask_binary_mask():
    mask = torch.tensor([[1, 0, 1]])

    keep = normalize_seq_mask(mask)

    assert keep.dtype is torch.bool
    assert keep.tolist() == [[True, False, True]]


def test_compression_mask_keeps_only_valid_tokens_in_the_replayed_suffix():
    counts = torch.tensor([[0, 0, 1, 2, 2], [0, 1, 1, 1, 2]])
    keep = normalize_seq_mask({"compression": counts}, seq_len=3)
    assert keep.tolist() == [[True, True, False], [False, False, True]]


def test_normalize_seq_mask_additive_zero_keep():
    mask = torch.tensor([[[[0.0, -10000.0, 0.0]]]])

    keep = normalize_seq_mask(mask)

    assert keep.dtype is torch.bool
    assert keep.tolist() == [[True, False, True]]

    values = torch.arange(6, dtype=torch.float32).view(1, 3, 2)
    filtered = apply_keep_mask_bt(values, keep)

    assert torch.equal(filtered, torch.tensor([[0.0, 1.0], [4.0, 5.0]]))


def test_normalize_seq_mask_all_zero_extended_mask_keeps_every_token():
    """An all-zero extended/additive mask is unpadded, not all-padding (#5134).

    PanGu-alpha passes ``(1.0 - mask[:, None, None, :]) * -10000.0`` to every
    decoder block. For a row without padding that mask is all zeros, which the
    old "any negative means additive" inference read as a 0/1 mask and dropped
    every token from the layer Hessian.
    """

    mask = torch.zeros(1, 1, 1, 5)

    keep = normalize_seq_mask(mask)

    assert keep.dtype is torch.bool
    assert keep.tolist() == [[True] * 5]

    # The exact PanGu-alpha form, including a padded row as a control.
    pangu = (1.0 - torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])[:, None, None, :]) * -10000.0
    assert normalize_seq_mask(pangu).tolist() == [[True, True, True, False, False]]


def test_normalize_seq_mask_partially_padded_additive_mask_keeps_real_tokens():
    """A padded additive mask still drops only the negative (masked) keys."""

    mask = torch.tensor([[[[0.0, 0.0, -10000.0, -10000.0]]]])

    keep = normalize_seq_mask(mask)

    assert keep.tolist() == [[True, True, False, False]]


def test_normalize_seq_mask_all_negative_mask_drops_every_token():
    """A fully masked additive mask stays all-drop; zero is not "masked"."""

    mask = torch.full((1, 1, 1, 5), -10000.0)

    keep = normalize_seq_mask(mask)

    assert keep.tolist() == [[False] * 5]


def test_normalize_seq_mask_2d_integer_all_zero_row_is_all_padding():
    """The unpadded rule must not change a 2-D integer 0/1 mask's meaning."""

    mask = torch.zeros(1, 5, dtype=torch.long)

    keep = normalize_seq_mask(mask)

    assert keep.tolist() == [[False] * 5]


def test_normalize_seq_mask_all_zero_float_2d_is_fully_attended():
    """A floating 2-D mask is additive by convention, so all-zero means keep.

    This matches the calibration path's pre-existing rule; only integer 2-D
    masks carry the 0/1 all-padding meaning.
    """

    mask = torch.zeros(1, 5)

    keep = normalize_seq_mask(mask)

    assert keep.tolist() == [[True] * 5]


def test_normalize_seq_mask_all_zero_rank3_integer_is_fully_attended():
    """Rank >= 3 is the extended/causal form: all-zero is unpadded, not masked.

    An all-zero integer 0/1 causal grid is ambiguous. We follow the additive
    convention used by the extended HF masks, because a genuinely all-masked
    calibration row carries no signal and would only trigger RTN fallback.
    """

    mask = torch.zeros(1, 5, 5, dtype=torch.long)

    keep = normalize_seq_mask(mask)

    assert keep.tolist() == [[True] * 5]


def test_normalize_seq_mask_bool_mask_is_unchanged():
    mask = torch.tensor([[True, False, True, False, True]])

    keep = normalize_seq_mask(mask)

    assert keep.dtype is torch.bool
    assert keep.tolist() == [[True, False, True, False, True]]


def test_normalize_seq_mask_accepts_multirow_2d():
    mask = torch.tensor([[1, 0, 1], [0, 0, 1]])

    keep = normalize_seq_mask(mask)

    torch.testing.assert_close(
        keep,
        torch.tensor([[True, False, True], [False, False, True]]),
    )


def test_normalize_seq_mask_squeezes_singleton_dims():
    mask = torch.tensor([[[1, 0, 1]], [[0, 1, 1]]], dtype=torch.int)

    keep = normalize_seq_mask(mask)

    torch.testing.assert_close(
        keep,
        torch.tensor([[True, False, True], [False, True, True]]),
    )


def test_normalize_seq_mask_handles_causal_square():
    batch = 2
    seq_len = 5
    causal = torch.tril(torch.ones((batch, 1, seq_len, seq_len), dtype=torch.bool))

    keep = normalize_seq_mask(causal)

    assert keep.shape == (batch, seq_len)
    torch.testing.assert_close(keep, torch.ones((batch, seq_len), dtype=torch.bool))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", ["binary", "additive"])
def test_normalize_seq_mask_numeric_paths_match_reference(device, kind):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    if kind == "binary":
        mask = torch.tensor(
            [[1, 0, 1, 1], [0, 0, 1, 0]],
            device=device,
            dtype=torch.int64,
        )
    else:
        mask = torch.tensor(
            [[0.0, -10000.0, 0.0, -10000.0]],
            device=device,
            dtype=torch.float32,
        )

    expected = mask >= 0 if torch.any(mask < 0) else mask > 0
    actual = normalize_seq_mask(mask)

    assert actual.dtype is torch.bool
    assert torch.equal(actual, expected)


def test_apply_keep_mask_bt_retains_order():
    x = torch.arange(12, dtype=torch.float32).view(2, 3, 2)
    keep = torch.tensor([[True, False, True], [False, True, True]])

    compact = apply_keep_mask_bt(x, keep)

    expected = torch.stack([x[0, 0], x[0, 2], x[1, 1], x[1, 2]])
    torch.testing.assert_close(compact, expected)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_keep_mask_compacts_once_in_batch_major_order(device):
    from torch.utils._python_dispatch import TorchDispatchMode

    class CountIndex(TorchDispatchMode):
        calls = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.index.Tensor:
                self.calls += 1
            return func(*args, **(kwargs or {}))

    x = torch.arange(24, device=device).reshape(3, 4, 2)
    mask = torch.tensor([[1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.bool, device=device)
    counter = CountIndex()
    with counter:
        actual = apply_keep_mask_bt(x, mask)

    assert counter.calls == 1
    torch.testing.assert_close(actual, x.reshape(12, 2)[[0, 2, 8, 9, 10, 11]])
    assert apply_keep_mask_bt(x, torch.zeros_like(mask)).shape == (0, 2)
    torch.testing.assert_close(apply_keep_mask_bt(x, torch.ones_like(mask)), x.reshape(12, 2))


def test_replay_reuses_the_normalized_keep_mask(monkeypatch):
    """The same captured mask must reduce to token validity only once (#8379)."""
    calls = 0
    original = attn_mask._normalize_seq_mask

    def counting(mask, seq_len=None):
        nonlocal calls
        calls += 1
        return original(mask, seq_len=seq_len)

    monkeypatch.setattr(attn_mask, "_normalize_seq_mask", counting)

    # Additive quadratic form: attend is 0, padding is a large negative bias.
    mask = torch.zeros(2, 1, 5, 5, dtype=torch.bfloat16)
    mask[:, :, :, 4] = -10000.0

    first = normalize_seq_mask(mask)
    for _ in range(8):
        torch.testing.assert_close(normalize_seq_mask(mask), first)

    assert calls == 1
    assert first.tolist() == [[True, True, True, True, False]] * 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_replay_cache_scopes_versioned_cuda_masks_to_the_current_stream(monkeypatch):
    from gptqmodel.utils.looper_helpers import normalize_replay_keep_mask

    reductions = []
    original = attn_mask._normalize_seq_mask

    def record(mask, seq_len=None):
        reductions.append(torch.cuda.current_stream(mask.device))
        return original(mask, seq_len=seq_len)

    monkeypatch.setattr(attn_mask, "_normalize_seq_mask", record)
    device = torch.device("cuda", torch.cuda.current_device())
    first, second = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    expected = torch.arange(512).remainder(3).eq(1).reshape(1, -1)
    mask = expected.to(device=device, dtype=torch.int64)
    inputs = [torch.empty((1, 512, 8), device=device)]
    first.wait_stream(torch.cuda.current_stream(device))
    second.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(first):
        a = normalize_replay_keep_mask(mask, inputs)
        a_cached = normalize_replay_keep_mask(mask, inputs)
    with torch.cuda.stream(second):
        b = normalize_replay_keep_mask(mask, inputs)
        b_cached = normalize_replay_keep_mask(mask, inputs)

    first.synchronize()
    second.synchronize()
    assert reductions == [first, second]
    for keep in (a, a_cached, b, b_cached):
        assert torch.equal(keep.cpu(), expected)

def test_replay_cache_is_immune_to_caller_mutation():
    mask = torch.tensor([[1, 0, 1]], dtype=torch.long)
    expected = normalize_seq_mask(mask)
    returned = normalize_seq_mask(mask)
    returned.fill_(False)  # a consumer scribbling on its copy must not poison the cache
    assert normalize_seq_mask(mask).tolist() == expected.tolist()


def test_replay_cache_invalidates_after_in_place_mask_update():
    mask = torch.tensor([[1, 0, 1]], dtype=torch.long)
    assert normalize_seq_mask(mask).tolist() == [[True, False, True]]

    mask.add_(1)  # bumps the mutation version: [2, 1, 2] is still all-keep
    assert normalize_seq_mask(mask).tolist() == [[True, True, True]]


def test_replay_cache_releases_masks_that_go_out_of_scope():
    import gc

    mask = torch.ones(1, 1, 4, 4, dtype=torch.bfloat16)
    normalize_seq_mask(mask)
    key = attn_mask._keep_mask_cache_key(mask, None)
    assert key in attn_mask._KEEP_MASK_CACHE
    del mask
    gc.collect()
    assert key not in attn_mask._KEEP_MASK_CACHE


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_normalize_inference_mask_tracks_mutated_payload_without_version_counter(device):
    with torch.inference_mode():
        mask = torch.tensor([[1, 0]], device=device, dtype=torch.long)
        assert normalize_seq_mask(mask, seq_len=2).tolist() == [[True, False]]

        mask[0, 0] = 0
        mask[0, 1] = 1
        assert normalize_seq_mask(mask, seq_len=2).tolist() == [[False, True]]


@pytest.mark.parametrize("shape", [(1, 1, 2, 4), (1, 2, 1, 4)])
@pytest.mark.parametrize("additive", [False, True])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_calibration_keeps_keys_attended_by_any_query_or_head(shape, additive, device):
    from types import SimpleNamespace

    from gptqmodel.utils.calibration import prepare_calibration_dataset

    mask = torch.tensor(
        [[True, False, False, False], [False, True, True, False]], device=device,
    ).reshape(shape)
    if additive:
        mask = torch.where(mask, 0.0, -10_000.0)

    owner = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace()))
    samples = [{"input_ids": [11, 12, 13, 14], "attention_mask": mask}]
    prepared = prepare_calibration_dataset(owner, samples, calibration_data_min_length=0)

    assert prepared[0]["input_ids"].tolist() == [[11, 12, 13]]
    assert prepared[0]["attention_mask"].tolist() == [[1, 1, 1]]
