# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""QQQ packing must reduce its nibble lanes without per-chunk host reads."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.qqq import QQQTorchLinear


_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
    ),
]


class _PackOpRecorder(TorchDispatchMode):
    def __init__(self):
        self.reads = 0
        self.rounds = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.reads += 1
        elif func is torch.ops.aten.round.default:
            self.rounds += 1
        return func(*args, **(kwargs or {}))


def _expected_packed_weight(module, linear, scales):
    """Reference INT4 word layout using the original eight-lane loop."""

    in_features, out_features = module.in_features, module.out_features
    raw_scales = scales.t()
    weight = linear.weight.data.t()
    if module.group_size != in_features:
        group_indices = torch.div(
            torch.arange(in_features, device=weight.device),
            module.group_size,
            rounding_mode="floor",
        )
        scale = raw_scales.index_select(0, group_indices)
        scale = scale.masked_fill(scale == 0, 1)
        codes = torch.round(weight.float() / scale.float())
        codes.add_((module.maxq + 1) // 2).clamp_(0, module.maxq)
    else:
        scale = raw_scales.expand(in_features, -1)
        codes = torch.round(weight.float() / scale.float())
        codes.clamp_(-(1 << (module.bits - 1)), (1 << (module.bits - 1)) - 1)
    codes = codes.to(torch.int32)

    tile = module.tile
    transformed = (
        codes.reshape(in_features // tile, tile, out_features // tile, tile)
        .permute(0, 2, 1, 3)
        .reshape(in_features // tile, out_features * tile)
    )
    perm = module._perm.to(codes.device)
    transformed = transformed.reshape(-1, perm.numel()).index_select(1, perm).reshape(
        in_features // tile, out_features * tile
    )
    packed = torch.zeros(
        (in_features // tile, out_features * 2),
        dtype=torch.int32,
        device=codes.device,
    )
    for lane in range(8):
        packed.bitwise_or_((transformed[:, lane::8] & 0xF) << (4 * lane))
    return packed.cpu()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("group_size", [-1, 128])
def test_qqq_pack_lane_reduction_matches_reference(device, group_size):
    torch.manual_seed(6825)
    in_features, out_features = 1152, 320
    linear = torch.nn.Linear(in_features, out_features, bias=False, device=device)
    groups = 1 if group_size == -1 else in_features // group_size
    scales = torch.rand(
        (out_features, groups), dtype=torch.float32, device=device
    ) * 0.02 + 0.01
    # Exercise every nibble, saturation, and both neighbors of a half-step.
    scales[0, 0] = 1
    half_step = torch.tensor([0.5, -0.5], device=device)
    values = torch.cat((
        torch.arange(-9, 9, device=device, dtype=torch.float32),
        torch.nextafter(half_step, torch.zeros_like(half_step)),
        half_step,
        torch.nextafter(half_step, half_step * 2),
    ))
    with torch.no_grad():
        linear.weight[0, :values.numel()] = values

    s_extra = None
    if group_size != -1:
        # Exercise the zero-scale path in a later input/output chunk alongside
        # the lane reduction.
        zero_group = 8
        zero_output = 300
        scales[zero_output, zero_group] = 0
        with torch.no_grad():
            linear.weight[
                zero_output, zero_group * group_size:(zero_group + 1) * group_size
            ] = 0
        s_extra = torch.ones(out_features, dtype=torch.float32, device=device)

    module = QQQTorchLinear(
        bits=4,
        group_size=group_size,
        desc_act=False,
        sym=True,
        in_features=in_features,
        out_features=out_features,
        bias=False,
    )
    module.pack(linear, scales, s_extra=s_extra)
    expected = _expected_packed_weight(module, linear, scales)
    assert torch.equal(module.B, expected)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("invalid_weight", [1.0, -1.0, float("nan")])
def test_qqq_pack_zero_scale_violation_raises_before_rounding(device, invalid_weight):
    linear = torch.nn.Linear(2048, 512, bias=False, device=device)
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[300, 10 * 128] = invalid_weight
    scales = torch.ones((512, 16), dtype=torch.float32, device=device)
    scales[300, 10] = 0
    s_extra = torch.ones(512, dtype=torch.float32, device=device)
    module = QQQTorchLinear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=2048,
        out_features=512,
        bias=False,
    )
    recorder = _PackOpRecorder()
    with recorder, pytest.raises(ValueError, match="zero group scale"):
        module.pack(linear, scales, s_extra)
    assert recorder.rounds == 0


@pytest.mark.parametrize("device", _DEVICES)
def test_qqq_pack_host_scalar_reads_do_not_grow_with_chunks(device):
    def pack_reads(in_features, out_features):
        linear = torch.nn.Linear(in_features, out_features, bias=False, device=device)
        with torch.no_grad():
            linear.weight.zero_()
        scales = torch.ones(
            (out_features, in_features // 128), dtype=torch.float32, device=device
        )
        scales[0, 0] = 0
        s_extra = torch.ones(out_features, dtype=torch.float32, device=device)
        module = QQQTorchLinear(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=True,
            in_features=in_features,
            out_features=out_features,
            bias=False,
        )
        recorder = _PackOpRecorder()
        with recorder:
            module.pack(linear, scales, s_extra)
        return recorder.reads

    single_chunk = pack_reads(512, 256)
    multiple_chunks = pack_reads(2048, 512)
    assert multiple_chunks == single_chunk


@pytest.mark.parametrize("device", _DEVICES)
def test_qqq_pack_scale_expansion_is_tile_local(device):
    from tests.test_qqq_sinq_quantization_scratch import _measure_peak

    k, n = 1152, 2112
    linear = torch.nn.Linear(k, n, bias=False, device=device)
    scales = torch.full((n, k // 128), 0.005, device=device)
    extra = torch.ones(n, device=device)
    module = QQQTorchLinear(
        bits=4, group_size=128, desc_act=False, sym=True, in_features=k, out_features=n, bias=False,
    )

    def run():
        module.pack(linear, scales, s_extra=extra)

    peak = _measure_peak(device, run, ignore=(linear.weight, scales, extra))
    assert torch.equal(module.B, _expected_packed_weight(module, linear, scales))
    # Two 1 MiB tiles plus metadata. CPU also holds the 1.16 MiB checkpoint.
    limit = 3.75 if device == "cpu" else 2.75
    assert peak < limit, peak
