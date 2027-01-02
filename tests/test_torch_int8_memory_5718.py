# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""``TorchInt8Linear`` must not keep a second full-size copy of the codes.

``post_init`` repacks the checkpoint into the group-preserving INT8 runtime
layout. Before #5718 the checkpoint ``qweight`` stayed resident as well, so
every layer used about 2x its 8-bit weight bytes. The repack is an exact
inverse, so the checkpoint words are now rebuilt on ``state_dict()``/save (and
before a re-transform) instead of being kept.
"""

import weakref

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch_int8 import TorchInt8Linear
from gptqmodel.utils.model import get_state_dict_for_save
from tests.test_torch_weight_storage import build_case


def _resident_bytes(module):
    seen = set()
    total = 0
    for tensor in (*module.buffers(), *module.parameters()):
        if tensor is None or id(tensor) in seen:
            continue
        seen.add(id(tensor))
        total += tensor.numel() * tensor.element_size()
    return total


def _build(in_features=2048, out_features=512, group_size=128):
    source, weight = build_case(
        bits=8,
        group_size=group_size,
        in_features=in_features,
        out_features=out_features,
    )
    checkpoint = {name: tensor.clone() for name, tensor in source.state_dict().items()}
    module = TorchInt8Linear(
        bits=8,
        group_size=group_size,
        sym=False,
        desc_act=True,
        in_features=in_features,
        out_features=out_features,
    )
    module.load_state_dict(checkpoint, strict=True)
    module.post_init()
    module.eval()
    return module, checkpoint, weight


def test_post_init_releases_the_checkpoint_qweight_copy():
    module, _, weight = _build()
    code_bytes = module.in_features * module.out_features

    assert module._checkpoint_qweight() is None
    assert module._buffers.get("qweight") is None
    # One copy of the codes plus the small affine metadata. Before the fix the
    # checkpoint qweight doubled this (about 2.08x).
    assert _resident_bytes(module) < 1.15 * code_bytes

    activation = (
        torch.arange(7 * module.in_features).reshape(7, -1).remainder(11).sub(5).to(torch.float32) / 16
    )
    with torch.inference_mode():
        first = module(activation)
        repeated = module(activation)
    torch.testing.assert_close(repeated, first, rtol=0, atol=0)
    torch.testing.assert_close(first.double(), activation.double() @ weight.double(), rtol=2e-3, atol=2e-3)
    assert module._checkpoint_qweight() is None, "repeated forwards must not materialize qweight"


def test_state_dict_and_writer_rebuild_the_checkpoint_words():
    module, checkpoint, _ = _build()

    saved = module.state_dict()
    assert set(saved) == set(checkpoint)
    for name, tensor in checkpoint.items():
        torch.testing.assert_close(saved[name], tensor, rtol=0, atol=0)

    # The writer walks buffers, so the released slot must be published first
    # or a save would silently omit the packed weights.
    owner = torch.nn.Module()
    owner.add_module("projection", module)
    sources = get_state_dict_for_save(owner)
    assert "projection.qweight" in sources
    torch.testing.assert_close(
        sources["projection.qweight"].source, checkpoint["qweight"], rtol=0, atol=0
    )


def test_reload_after_release_keeps_the_runtime_layout_current():
    module, _, weight = _build()
    state = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    module.load_state_dict(state, strict=True)
    # Loading materializes the checkpoint words; the next forward re-derives
    # the INT8 layout and releases them again.
    activation = torch.ones(3, module.in_features, dtype=torch.float32) / 8
    with torch.inference_mode():
        output = module(activation)
    assert module._checkpoint_qweight() is None
    torch.testing.assert_close(output.double(), activation.double() @ weight.double(), rtol=2e-3, atol=2e-3)


def _build_resident(in_features=1024, out_features=4096, group_size=128):
    """Build a module with the checkpoint words still resident before release."""
    source, weight = build_case(
        bits=8,
        group_size=group_size,
        in_features=in_features,
        out_features=out_features,
    )
    checkpoint = {name: tensor.clone() for name, tensor in source.state_dict().items()}
    module = TorchInt8Linear(
        bits=8,
        group_size=group_size,
        sym=False,
        desc_act=True,
        in_features=in_features,
        out_features=out_features,
    )
    module.load_state_dict(checkpoint, strict=True)
    module._maybe_drop_checkpoint_qweight = lambda: False
    module.post_init()
    module.__dict__.pop("_maybe_drop_checkpoint_qweight")
    module.eval()
    assert module._checkpoint_qweight() is not None
    return module, checkpoint


def test_release_verification_avoids_the_full_width_inverse(monkeypatch):
    """Release verification must compare slices, not rebuild the whole layer (#5835)."""

    module, checkpoint = _build_resident()

    def forbidden(*args, **kwargs):
        raise AssertionError("release verification materialized the full-width inverse")

    monkeypatch.setattr(TorchInt8Linear, "_rebuild_checkpoint_qweight", forbidden)
    assert module._maybe_drop_checkpoint_qweight() is True
    # The export path legitimately rebuilds the full words; only the release
    # verification must avoid them.
    monkeypatch.undo()
    assert module._checkpoint_qweight() is None
    torch.testing.assert_close(
        module.state_dict()["qweight"], checkpoint["qweight"], rtol=0, atol=0
    )


def test_release_verification_walks_bounded_output_column_tiles(monkeypatch):
    """Every output column is compared, and each tile stays inside the budget."""

    from gptqmodel.nn_modules.qlinear.torch_int8 import _INT8_REBUILD_TILE_BYTES

    module, _ = _build_resident()
    calls = []
    overlapping_tiles = []
    previous = None
    original = TorchInt8Linear._rebuild_qweight_columns

    def record(self, start, stop, **kwargs):
        nonlocal previous
        calls.append((start, stop))
        if previous is not None and previous() is not None:
            overlapping_tiles.append(start)
        rebuilt = original(self, start, stop, **kwargs)
        previous = weakref.ref(rebuilt)
        return rebuilt

    monkeypatch.setattr(TorchInt8Linear, "_rebuild_qweight_columns", record)
    assert module._maybe_drop_checkpoint_qweight() is True
    assert len(calls) >= 2, calls
    assert not overlapping_tiles, f"previous verification tile still live at columns {overlapping_tiles}"
    assert calls[0][0] == 0
    assert calls[-1][1] == module.out_features
    for start, stop in calls:
        assert stop > start
        assert (stop - start) * module.in_features * 4 <= _INT8_REBUILD_TILE_BYTES


def test_release_verification_checks_the_last_output_column_tile():
    """A mismatch in the final tile keeps the checkpoint words resident."""

    module, _ = _build_resident()
    with torch.no_grad():
        module.int8_weight_gnk[:, -1, :] ^= 1
    assert module._maybe_drop_checkpoint_qweight() is False
    assert module._checkpoint_qweight() is not None


def test_unreconstructable_padding_keeps_the_checkpoint_source():
    """Fail closed: a padded tail the layout cannot reproduce stays resident."""

    in_features, out_features = 17, 8
    generator = torch.Generator().manual_seed(5718)
    padded = -(-in_features // 4) * 4
    # Padding rows carry real packed bytes, so the exact checkpoint tail has no
    # inverse. The source must stay authoritative rather than export zeros.
    codes = torch.randint(0, 256, (padded, out_features), generator=generator)
    zeros = torch.randint(0, 256, (1, out_features), generator=generator)
    scales = (torch.rand(1, out_features, generator=generator) * 0.01 + 1e-3).half()
    groups = torch.zeros(in_features, dtype=torch.int32)

    def pack(words):
        return (
            (words[..., 0] << 0)
            | (words[..., 1] << 8)
            | (words[..., 2] << 16)
            | (words[..., 3] << 24)
        ).to(torch.int32).contiguous()

    checkpoint = {
        "qweight": pack(codes.reshape(padded // 4, 4, out_features).permute(0, 2, 1)),
        "qzeros": pack(zeros.reshape(1, out_features // 4, 4)),
        "scales": scales,
        "g_idx": groups,
    }
    module = TorchInt8Linear(
        bits=8,
        group_size=-1,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
    )
    module.load_state_dict(checkpoint, strict=True)
    module.post_init()
    module.eval()

    assert module._checkpoint_qweight() is not None
    torch.testing.assert_close(module.state_dict()["qweight"], checkpoint["qweight"], rtol=0, atol=0)
    expected = (codes[:in_features] - zeros[0]).double() * scales.double()[0]
    torch.testing.assert_close(module.dequantize_weight().double(), expected, rtol=0, atol=0)


def test_repack_releases_row_major_codes_before_affine_expansion():
    from torch.multiprocessing.reductions import StorageWeakRef
    from torch.utils._python_dispatch import TorchDispatchMode

    module, checkpoint = _build_resident(in_features=512, out_features=256, group_size=32)
    code_storages = set()
    live_during_affine = []
    int16_tiles = []
    live_during_zero_decode = []

    class TrackRepack(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                if result.numel() == module.in_features * module.out_features:
                    if result.dtype == torch.int16:
                        int16_tiles.append(result.shape)
                    if result.dtype == torch.int8:
                        code_storages.add(StorageWeakRef(result.untyped_storage()))
                if result.dtype == torch.int16 and result.numel() == module.scales.numel():
                    live_during_zero_decode.append(sum(not ref.expired() for ref in code_storages))
                if result.dtype == torch.float32 and result.shape == module.scales.shape:
                    live_during_affine.append(sum(not ref.expired() for ref in code_storages))
            return result

    with TrackRepack():
        module.transform_cpu(torch.float32)

    # This layer fits one shift tile. Only the smaller zero points need INT16.
    assert not int16_tiles
    assert live_during_zero_decode and set(live_during_zero_decode) == {1}
    assert live_during_affine and max(live_during_affine) == 1
    assert torch.equal(module.state_dict()["qweight"], checkpoint["qweight"])


@pytest.mark.parametrize(
    "group_size,ragged,k",
    [(-1, False, 256), (32, False, 252), (32, False, 250), (32, True, 250)]
    + [(size, ragged, 256) for size in (16, 32, 64, 128) for ragged in (False, True)],
)
def test_transform_skips_full_ordered_staging(monkeypatch, group_size, ragged, k):
    from torch.utils._python_dispatch import TorchDispatchMode

    from gptqmodel.nn_modules.qlinear import torch_int8

    n = 128
    # Three packed rows cross panel boundaries and leave a short final tile.
    monkeypatch.setattr(torch_int8, "_INT8_TRANSFORM_CHUNK_BYTES", 3 * 4 * n * 4)
    module = TorchInt8Linear(
        bits=8, group_size=group_size, sym=True, desc_act=False, in_features=k, out_features=n
    )
    width = k if group_size == -1 else group_size
    lengths = [min(width, k - start) for start in range(0, k, width)]
    if ragged:
        lengths[:2] = [width - 3, width + 3]
        if len(lengths) >= 4:
            lengths[2:4] = [0, 2 * width]
        module.g_idx.copy_(torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths)))
    module.qweight.random_(-2147483648, 2147483647)
    words = module.qweight.clone()
    module.scales.fill_(1)
    module.qzeros.fill_(-2139062144)

    class CheckStaging(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.empty.memory_format and result.dtype == torch.int8:
                assert result.shape != (k, n)
            return result

    with CheckStaging():
        module.transform_cpu(torch.float32)
    lanes = torch.stack([(words >> shift) & 255 for shift in range(0, 32, 8)], dim=1)
    expected = []
    for rows in lanes.reshape(-1, n)[:k].split(lengths):
        panel = (rows.T - 128).to(torch.int8)
        expected.append(torch.nn.functional.pad(panel, (0, -rows.shape[0] % 8), value=-128).flatten())
    if not ragged:
        assert module.int8_weight_gnk.shape == (len(lengths), n, width)
        assert getattr(module, "int8_group_offsets", None) is None
    assert torch.equal(module.int8_weight_gnk.flatten(), torch.cat(expected))
    assert torch.equal(module.state_dict()["qweight"], words)
