# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed tensor-parallel projections retain local operands and compose to a dense oracle."""

import pytest
import torch
from torch import nn

from gptqmodel.distributed.packed import shard_projection, validate_projection
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel_nfx.nf12 import codec
from gptqmodel_nfx.nf12.api import NF12Weight
from gptqmodel_nfx.nf12.nn import NF12Linear as ServingNF12Linear


def compose(parts, x, axis, bias):
    if axis == 0:
        return torch.cat([m(x) for m in parts], dim=-1)
    for m in parts:
        torch.testing.assert_close(m.bias, bias)
        m.bias = None
    return sum(m(t.contiguous()).float() for m, t in zip(parts, x.chunk(len(parts), -1))) + bias.float()


@pytest.mark.parametrize("kernel", [TorchLinear, MarlinLinear])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("rows", [1, 128])
@torch.no_grad()
def test_packed_int4_shards(kernel, axis, size, rows):
    if kernel is MarlinLinear and (not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability()[0] < 8):
        pytest.skip("Marlin needs an SM80 or newer NVIDIA GPU")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(615)
    k, n = 256 * size, 192 * size
    layer = kernel(bits=4, group_size=128, desc_act=False, sym=True, in_features=k,
                   out_features=n, bias=True, compile=False).to(device)
    layer.qweight.random_()
    layer.qzeros.fill_(-2004318072)
    layer.scales.uniform_(0.002, 0.01)
    layer.bias.uniform_()
    shifts = torch.arange(0, 32, 4, device=device)
    codes = (layer.qweight[:, None, :] >> shifts[:, None]) & 15
    reference = (codes.reshape(k, n).float() - 8) * layer.scales.float().repeat_interleave(128, 0)
    layer.post_init()
    shards = [shard_projection(layer, axis=axis, rank=r, size=size) for r in range(size)]
    for shard in shards:
        assert shard.qweight.untyped_storage().nbytes() * size == layer.qweight.nbytes
        assert shard.scales.untyped_storage().nbytes() * size == layer.scales.nbytes
    x = torch.randn(rows, k, dtype=torch.float16, device=device)
    expected = x.float() @ reference + layer.bias.float()
    actual = compose(shards, x, axis, layer.bias)
    torch.testing.assert_close(actual.float(), expected, rtol=0.002, atol=0.004)


@pytest.mark.parametrize("kernel", [NF12Linear, ServingNF12Linear])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("size", [2, 4])
@torch.no_grad()
def test_nf12_reindexes_escapes(kernel, axis, size):
    if kernel is ServingNF12Linear and not torch.cuda.is_available():
        pytest.skip("Native NF12 requires CUDA")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(615)
    weight = torch.randn(64, 256, dtype=torch.bfloat16, device=device)
    weight[::5, ::17] = 1024
    packed, escapes, base = codec.encode(weight, 60)
    assert escapes.numel()
    bias = torch.randn(64, device=device, dtype=torch.bfloat16)
    if kernel is ServingNF12Linear:
        module = kernel.from_weight(NF12Weight(packed, escapes, base), bias)
    else:
        module = kernel(bits=12, in_features=256, out_features=64, bias=True).to(device)
        module.nf12_packed = packed
        module.nf12_escapes = escapes
        module.nf12_exp_base.fill_(base)
        module.bias = bias
        module.post_init()
    shards = [shard_projection(module, axis=axis, rank=r, size=size) for r in range(size)]
    assert sum(s.nf12_escapes.numel() for s in shards) == escapes.numel()
    for shard, expected in zip(shards, weight.chunk(size, axis)):
        actual = codec.decode(shard.nf12_packed, shard.nf12_escapes, base)
        assert torch.equal(actual, expected)
    x = torch.zeros(4, 256, dtype=torch.bfloat16, device=device)
    x[:, 4] = 1
    actual = compose(shards, x, axis, bias)
    torch.testing.assert_close(actual.float(), x.float() @ weight.float().T + bias.float(), atol=0.02, rtol=0.01)


def test_invalid_packed_partitions():
    with pytest.raises(ValueError):
        validate_projection(nn.Linear(32, 32), axis=0, rank=0, size=2)
    layer = TorchLinear(bits=4, group_size=128, desc_act=False, sym=True, in_features=384,
                        out_features=256, bias=False, compile=False)
    with pytest.raises(ValueError, match="group"):
        validate_projection(layer, axis=1, rank=0, size=2)
    with pytest.raises(ValueError, match="splits"):
        validate_projection(layer, axis=0, rank=0, size=3)
    layer.g_idx.zero_()
    with pytest.raises(ValueError, match="contiguous"):
        validate_projection(layer, axis=1, rank=0, size=3)


def test_declared_shard_layout_survives_renamed_projection():
    class Renamed(TorchLinear):
        TRAITS = TorchLinear.TRAITS
        SUPPORTS = TorchLinear.SUPPORTS
        CONSTRAINTS = TorchLinear.CONSTRAINTS

    layer = Renamed(bits=4, group_size=128, desc_act=False, sym=True, in_features=512,
                    out_features=384, bias=False, compile=False)
    local = shard_projection(layer, axis=0, rank=1, size=2)
    assert isinstance(local, Renamed)
    assert local.in_features == 512 and local.out_features == 192
    layer.tp_layout = None
    with pytest.raises(ValueError, match="declare packed"):
        validate_projection(layer, axis=0, rank=1, size=2)


def test_biasless_int4_shard():
    layer = TorchLinear(bits=4, group_size=128, desc_act=False, sym=True, in_features=512,
                        out_features=384, bias=False, compile=False)
    layer.qzeros.fill_(-2004318072)
    assert shard_projection(layer, axis=0, rank=0, size=2).bias is None
