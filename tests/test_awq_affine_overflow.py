# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ must not encode an overflowing FP32 affine offset as the clamp endpoint.

``zero * scale`` is formed in FP32 before the code is rounded. A BF16 group can
hold a finite scale whose product with a valid zero point exceeds the FP32
range, which turns the whole group into ``inf`` and then ``clamp`` writes
``max_code`` for every element. The source weight, checkpoint scale and the
correct decoded value are all finite in that case.
"""

import pytest
import torch
from torch import nn

from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.awq.utils.packing_utils import unpack_awq
from gptqmodel.utils.packing import hf_pack_layer


pytestmark = [pytest.mark.cpu]

IN_FEATURES = 256
GROUP_SIZE = 128
NUM_GROUPS = IN_FEATURES // GROUP_SIZE
CONTROL_SCALE = 2.0**124
TRIGGER_SCALE = 2.0**125
ZERO = 8


def _new_module(cls, out_features):
    """Build a packing target without triggering backend discovery."""
    module = cls.__new__(cls)
    nn.Module.__init__(module)
    module.bits = 4
    module.group_size = GROUP_SIZE
    module.in_features = IN_FEATURES
    module.out_features = out_features
    module.bias = None
    module.pack_dtype = torch.int32
    module.adapter = None
    module.zeros_name = "qzeros"
    module.compute_dtype = torch.bfloat16
    return module


def _make_case(out_features):
    linear = nn.Linear(IN_FEATURES, out_features, bias=False, dtype=torch.bfloat16)
    weight = linear.weight.detach()
    scales = torch.empty((out_features, NUM_GROUPS), dtype=torch.bfloat16)
    zeros = torch.full((out_features, NUM_GROUPS), ZERO, dtype=torch.int32)
    for group, scale in enumerate((CONTROL_SCALE, TRIGGER_SCALE)):
        scales[:, group] = scale
        columns = slice(group * GROUP_SIZE, (group + 1) * GROUP_SIZE)
        pattern = torch.tensor([-scale, 0.0, scale], dtype=torch.bfloat16)
        weight[:, columns] = pattern[torch.arange(GROUP_SIZE) % 3]
    return linear, scales, zeros


def _expected_codes():
    # round(w / scale + 8) for w in {-scale, 0, scale} is {7, 8, 9}.
    pattern = torch.tensor([7, 8, 9], dtype=torch.int32)
    return pattern[torch.arange(GROUP_SIZE) % 3]


def _packed_codes(module):
    codes, _ = unpack_awq(module.qweight, None, module.bits, count=IN_FEATURES)
    if module.qweight.shape[0] == IN_FEATURES:
        codes = codes.t()
    return codes.to(torch.int32)


def _pack_words(codes):
    """Pack eight codes per word in the AWQ wire order, independently."""
    rows = []
    for row in codes.tolist():
        words = []
        for start in range(0, len(row), 8):
            block = row[start:start + 8]
            words.append(
                sum(
                    (block[index] & 15) << (4 * slot)
                    for slot, index in enumerate((0, 2, 4, 6, 1, 3, 5, 7))
                )
            )
        rows.append(words)
    return torch.tensor(rows, dtype=torch.int64).to(torch.int32)


@pytest.mark.parametrize(
    "cls,out_features",
    [(AwqTorchLinear, 64), (AwqGEMMLinear, 128)],
)
def test_affine_offset_overflow_recovers_codes_and_survives_safetensors(
    cls, out_features, tmp_path
):
    linear, scales, zeros = _make_case(out_features)
    assert torch.isfinite(linear.weight).all()
    assert torch.isfinite(scales).all()

    module = _new_module(cls, out_features)
    hf_pack_layer(module, linear, scales, zeros)

    expected = _expected_codes().expand(out_features, -1)
    codes = _packed_codes(module)
    assert torch.equal(codes[:, :GROUP_SIZE], expected)
    assert torch.equal(codes[:, GROUP_SIZE:], expected)

    # Pin the normal group's historical FP32 bytes and the recovered extreme
    # group's bytes against an independent scalar packer.
    assert torch.equal(module.qweight[:GROUP_SIZE], _pack_words(expected.t()))
    assert torch.equal(module.qweight[GROUP_SIZE:], _pack_words(expected.t()))

    from safetensors.torch import load_file, save_file

    path = tmp_path / "awq_affine.safetensors"
    save_file(
        {
            name: value.detach().cpu().contiguous()
            for name, value in module.state_dict().items()
        },
        str(path),
    )
    state = load_file(str(path))
    restored = _new_module(cls, out_features)
    for name, value in state.items():
        restored.register_buffer(name, torch.empty_like(value))
    restored.load_state_dict(state)

    assert torch.equal(restored.qweight, module.qweight)
    assert torch.equal(_packed_codes(restored), codes)


def test_gsq_awq_gemm_predicts_the_packed_codes_after_affine_overflow():
    from gptqmodel.quantization.gsq_scalar import affine_codes

    out_features = 128
    linear, scales, zeros = _make_case(out_features)
    group_index = torch.arange(IN_FEATURES) // GROUP_SIZE

    predicted = affine_codes(
        linear.weight.detach(), scales, zeros, group_index, 4,
        packing="awq_gemm", scale_dtype=torch.bfloat16,
    )
    expected = _expected_codes().repeat(NUM_GROUPS).expand(out_features, -1)
    assert torch.equal(predicted, expected)

    module = _new_module(AwqGEMMLinear, out_features)
    hf_pack_layer(module, linear, scales, zeros)
    assert torch.equal(_packed_codes(module), predicted)


def test_affine_helper_matches_zero_centered_rounding_for_ordinary_groups():
    from gptqmodel_torch.awq import awq_affine_codes

    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(64, IN_FEATURES, generator=generator, dtype=torch.bfloat16) * 4
    scales = torch.rand(64, 1, generator=generator, dtype=torch.bfloat16)
    zeros = torch.full((64, 1), ZERO, dtype=torch.int32)
    scale = scales.expand(-1, IN_FEATURES)
    zero = zeros.expand(-1, IN_FEATURES)

    expected = ((weight.double() / scale.double()).round() + zero).clamp_(0, 15).int()

    groups = torch.zeros(IN_FEATURES, dtype=torch.long)
    assert torch.equal(awq_affine_codes(weight, scales, zeros, groups, 15), expected)


def test_affine_helper_recovers_when_only_the_sum_overflows():
    from gptqmodel_torch.awq import awq_affine_codes

    # ``zero * scale`` is finite, but ``weight + zero * scale`` exceeds FP32.
    scale = 2.0**127
    weight = torch.full((1, 8), scale, dtype=torch.bfloat16)
    scales = torch.full((1, 1), scale, dtype=torch.bfloat16)
    zeros = torch.ones((1, 1), dtype=torch.int32)
    groups = torch.zeros(8, dtype=torch.long)

    assert torch.equal(
        awq_affine_codes(weight, scales, zeros, groups, 15),
        torch.full((1, 8), 2, dtype=torch.int32),
    )


def test_large_affine_scale_does_not_shift_a_tie():
    from gptqmodel_torch.awq import awq_affine_codes

    scale = torch.tensor(2.0**125, dtype=torch.float32)
    above = torch.nextafter(scale, torch.tensor(torch.inf))
    below = torch.nextafter(scale, torch.tensor(-torch.inf))
    scales = torch.stack((scale, above, below)).unsqueeze(0)
    zeros = torch.full((1, 3), 9, dtype=torch.int32)
    weight = torch.tensor([[2.0**124, -(2.0**124)] * 3], dtype=torch.bfloat16)
    groups = torch.tensor([0, 0, 1, 1, 2, 2])

    # Scale at the midpoint and its successor produce the center code. The
    # smaller scale places both source weights just outside the midpoint.
    assert torch.equal(
        awq_affine_codes(weight, scales, zeros, groups, 15),
        torch.tensor([[9, 9, 9, 9, 10, 8]]),
    )


def test_reloaded_torch_forward_uses_recovered_trigger_codes(tmp_path):
    from safetensors.torch import load_file, save_file

    out_features = 64
    linear, scales, zeros = _make_case(out_features)
    module = AwqTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=out_features,
        dtype=torch.bfloat16,
        register_buffers=True,
    )
    hf_pack_layer(module, linear, scales, zeros)

    path = tmp_path / "awq_forward.safetensors"
    save_file(
        {
            name: value.detach().cpu().contiguous()
            for name, value in module.state_dict().items()
        },
        str(path),
    )
    restored = AwqTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=out_features,
        dtype=torch.bfloat16,
        register_buffers=True,
    )
    restored.load_state_dict(load_file(str(path)))

    # Columns 128/129/130 hold -s, 0, +s in the trigger group.
    x = torch.zeros((3, IN_FEATURES), dtype=torch.bfloat16)
    x[0, 128] = 2.0**-120
    x[1, 129] = 2.0**-120
    x[2, 130] = 2.0**-120
    with torch.no_grad():
        out = restored(x)

    reference = torch.matmul(x.float(), linear.weight.float().t()).to(torch.bfloat16)
    assert torch.equal(out, reference)
    assert out[:, 0].tolist() == [-32.0, 0.0, 32.0]


def test_allspark_8bit_affine_offset_overflow_recovers_codes():
    from gptqmodel.nn_modules.qlinear.allspark_awq import AllSparkAwqLinear

    class PackOnly(AllSparkAwqLinear):
        def clear_weight_cache(self):
            pass

    in_features, out_features = 256, 128
    scale, zero = 2.0**123, 128
    linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)
    pattern = torch.tensor([-scale, 0.0, scale], dtype=torch.bfloat16)
    linear.weight.detach()[:] = pattern[torch.arange(in_features) % 3].unsqueeze(0)
    scales = torch.full((out_features, 1), scale, dtype=torch.bfloat16)
    zeros = torch.full((out_features, 1), zero, dtype=torch.int32)

    module = PackOnly.__new__(PackOnly)
    nn.Module.__init__(module)
    module.bits = 8
    module.group_size = in_features
    module.in_features = in_features
    module.out_features = out_features
    module.requested_group_size = -1
    module.maxq = 255
    module.compute_dtype = torch.bfloat16
    module.bias = None
    module.adapter = None
    module.pack_dtype = torch.int32
    module.zeros_name = "qzeros"
    hf_pack_layer(module, linear, scales, zeros)

    codes, _ = unpack_awq(module.qweight, None, 8, count=out_features)
    expected = torch.tensor([127, 128, 129], dtype=torch.int32)[
        torch.arange(in_features) % 3
    ]
    assert torch.equal(codes, expected.unsqueeze(1).expand(-1, out_features))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_awq_regular_affine_packing_keeps_group_metadata_small(device):
    from torch.utils._python_dispatch import TorchDispatchMode

    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel_torch.awq import AWQ_ORDER

    class ExpandedGroups(TorchDispatchMode):
        allocations = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.index_select.default and result.shape == (64, 128):
                self.allocations += 1
            return result

    source = torch.nn.Linear(128, 64, bias=False, device=device, dtype=torch.float16)
    generator = torch.Generator().manual_seed(9015)
    weight = torch.randn((64, 128), generator=generator).half()
    scales = (torch.rand((64, 4), generator=generator) + 0.125).half()
    zeros = torch.randint(0, 16, (64, 4), generator=generator).int()
    with torch.no_grad():
        source.weight.copy_(weight)

    kernel = AwqTorchLinear(bits=4, group_size=32, sym=False, desc_act=False, in_features=128, out_features=64)
    with ExpandedGroups() as expanded:
        kernel.pack(source, scales.to(device), zeros.to(device))

    codes = (
        ((weight.double().reshape(64, 4, 32) / scales.double().unsqueeze(-1)).round() + zeros.unsqueeze(-1))
        .clamp(0, 15)
        .reshape(64, 128)
        .int()
        .T.tolist()
    )
    words = [
        [
            sum((row[start + lane] & 15) << (4 * slot) for slot, lane in enumerate(AWQ_ORDER))
            for start in range(0, 64, 8)
        ]
        for row in codes
    ]
    assert torch.equal(kernel.qweight.cpu(), torch.tensor(words, dtype=torch.int64).int())
    assert expanded.allocations == 0

@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
def test_awq_affine_codes_preserve_partial_and_explicit_groups(device):
    from gptqmodel_torch.awq import awq_affine_codes

    weight = torch.arange(-12, 12, dtype=torch.float16, device=device).reshape(3, 8).T
    scales = torch.tensor([[0.5, 2.0]] * 8, device=device, dtype=torch.float16)
    zeros = torch.tensor([[2, 7]] * 8, device=device, dtype=torch.int32)
    for mapping, indices in ((2, [0, 0, 1]), (torch.tensor([1, 0, 1], device=device), [1, 0, 1])):
        expected = torch.stack([
            (weight[:, column].double() / scales[:, group].double()).round() + zeros[:, group]
            for column, group in enumerate(indices)
        ], dim=1).clamp(0, 15).float()
        actual = awq_affine_codes(weight, scales, zeros, mapping, 15)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
