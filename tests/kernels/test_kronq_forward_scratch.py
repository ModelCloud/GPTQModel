# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""KronQ forward scratch bounds and independent numerical oracle.

The portable KronQ forward previously materialised a full FP32 activation, a
second full FP32 product, two full clones per Hadamard pass, one FP32 output
per tile plus a ``torch.cat`` copy, and two more full FP32 epilogue copies.
The owned-buffer path now scales and transforms the activation in place, fills
a single preallocated FP32 output tile-by-tile, and applies the inverse
Hadamard and epilogue in place.  These tests pin the peak live scratch while
comparing the result with an independent dense oracle and with the legacy
``torch.cat`` path bit-for-bit.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.kronq import KronQLinear
from gptqmodel.quantization.config import FORMAT
from gptqmodel.quantization.rotation.hadamard_utils import matmul_hadU, matmul_hadUt
from gptqmodel.utils.backend import BACKEND


MIB = 1024 * 1024
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensors allocated by the wrapped call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())

    def _live(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self.peak = max(self.peak, self._live())
        return result


def _build_module(
    device: torch.device,
    *,
    in_features: int = 64,
    out_features: int = 96,
    bits: int = 4,
    group_size: int = -1,
    rotation: str = "hadamard",
    bias: bool = True,
    dtype: torch.dtype = torch.float32,
    seed: int = 1234,
) -> KronQLinear:
    module = KronQLinear(
        bits=bits,
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        desc_act=False,
        bias=bias,
        rotation=rotation,
        backend=BACKEND.KRONQ_TORCH,
        format=FORMAT.KRONQ,
        dtype=dtype,
    ).to(device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    groups = module.kronq_scale.shape[1]
    packed = module.kronq_codes.shape[1]
    with torch.no_grad():
        module.kronq_codes.copy_(
            torch.randint(0, 256, (out_features, packed), generator=generator, dtype=torch.uint8)
        )
        module.kronq_scale.copy_(
            (torch.rand((out_features, groups), generator=generator) * 0.05 + 0.01)
            .to(torch.float16)
            .to(device)
        )
        module.kronq_zero.copy_(
            torch.randint(0, 1 << bits, (out_features, groups), generator=generator)
            .to(torch.float16)
            .to(device)
        )
        module.kronq_input_mul.copy_(
            (torch.rand((in_features,), generator=generator) * 0.5 + 0.5)
            .to(torch.float16)
            .to(device)
        )
        module.kronq_output_mul.copy_(
            (torch.rand((out_features,), generator=generator) * 0.5 + 0.5)
            .to(torch.float16)
            .to(device)
        )
        if module.bias is not None:
            module.bias.copy_(
                (torch.randn((out_features,), generator=generator) * 0.1).to(device)
            )
        if group_size > 0:
            module.kronq_gid.copy_(
                (torch.arange(in_features, dtype=torch.int32) // group_size).to(device)
            )
    module.post_init()
    return module


def _reference_working_weight(module: KronQLinear) -> torch.Tensor:
    """Decode the packed codes with an independent explicit unpacker."""

    bits = module.bits
    per_byte = 8 // bits
    packed = module.kronq_codes
    in_features = module.in_features
    rows = packed.shape[0]
    bytes_view = packed.unsqueeze(-1)
    shifts = torch.arange(per_byte, device=packed.device, dtype=torch.int64) * bits
    raw = (bytes_view.to(torch.int64) >> shifts.view(1, 1, per_byte)) & ((1 << bits) - 1)
    codes = raw.reshape(rows, in_features).to(torch.float32)
    scale = module.kronq_scale.to(torch.float32)
    zero = module.kronq_zero.to(torch.float32)
    if module.requested_group_size > 0:
        gid = module.kronq_gid.to(torch.int64)
        scale = scale.index_select(1, gid)
        zero = zero.index_select(1, gid)
    return scale * (codes - zero)


def _reference_forward(module: KronQLinear, x: torch.Tensor) -> torch.Tensor:
    """Independent dense oracle for the KronQ forward math."""

    rows = module.input_rows(x)
    work = _reference_working_weight(module)
    flat = x.reshape(rows, module.in_features).to(torch.float32)
    work_in = flat * module.kronq_input_mul.to(torch.float32)
    if module.rotation == "hadamard":
        work_in = matmul_hadUt(work_in)
    out = torch.nn.functional.linear(work_in, work)
    if module.rotation == "hadamard":
        out = matmul_hadU(out)
    out = out * module.kronq_output_mul.to(torch.float32)
    if module.bias is not None:
        out = out + module.bias
    return out.reshape(*x.shape[:-1], module.out_features).to(x.dtype)


def _legacy_forward(module: KronQLinear, x: torch.Tensor) -> torch.Tensor:
    """The pre-change tiled ``torch.cat`` forward, kept as a bitwise oracle."""

    rows = module.input_rows(x)
    dtype = x.dtype
    flat = x.reshape(rows, module.in_features).to(torch.float32)
    rows_per_tile = max(1, module.DECODE_TILE_VALUES // max(1, module.in_features))
    with torch.no_grad():
        work_in = flat * module.kronq_input_mul.to(torch.float32)
        if module.rotation == "hadamard":
            work_in = matmul_hadUt(work_in)
        chunks = []
        for start in range(0, module.out_features, rows_per_tile):
            stop = min(start + rows_per_tile, module.out_features)
            chunks.append(module._linear_tile(work_in, start, stop))
        out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)
        if module.rotation == "hadamard":
            out = matmul_hadU(out)
        out = out * module.kronq_output_mul.to(torch.float32)
        if module.bias is not None:
            out = out + module.bias
    return out.reshape(*x.shape[:-1], module.out_features).to(dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rotation", ["hadamard", "none"])
@pytest.mark.parametrize("group_size", [-1, 16])
def test_kronq_forward_matches_independent_oracle_and_legacy_bitwise(
    device, dtype, rotation, group_size
):
    torch.manual_seed(11)
    module = _build_module(
        torch.device(device),
        in_features=64,
        out_features=96,
        group_size=group_size,
        rotation=rotation,
        dtype=dtype,
    ).eval()
    module.DECODE_TILE_VALUES = 8 * module.in_features
    x = torch.randn(5, 64, dtype=dtype, device=device)
    with torch.inference_mode():
        actual = module(x)
        legacy = _legacy_forward(module, x)
        reference = _reference_forward(module, x)
    assert actual.dtype == dtype and actual.shape == (5, 96)
    assert torch.equal(actual, legacy)
    torch.testing.assert_close(actual, reference, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_kronq_inference_does_not_mutate_activation_or_buffers(device):
    torch.manual_seed(12)
    module = _build_module(
        torch.device(device), in_features=64, out_features=48, dtype=torch.float32
    ).eval()
    x = torch.randn(7, 64, dtype=torch.float32, device=device)
    x_copy = x.clone()
    buffers = {
        name: tensor.clone()
        for name, tensor in module.named_buffers()
        if tensor is not None
    }
    with torch.inference_mode():
        out = module(x)
    assert out.dtype == x.dtype
    assert torch.equal(x, x_copy)
    for name, expected in buffers.items():
        assert torch.equal(getattr(module, name), expected), name


@pytest.mark.parametrize("device", DEVICES)
def test_kronq_forward_non_pow2_hadamard_widths_match_legacy_bitwise(device):
    # in_features=48 -> K=12, out_features=40 -> K=40, exercising both the
    # mixed-width Hadamard branches of the owned-buffer transform.
    torch.manual_seed(13)
    module = _build_module(
        torch.device(device),
        in_features=48,
        out_features=40,
        group_size=16,
        rotation="hadamard",
        dtype=torch.float32,
    ).eval()
    module.DECODE_TILE_VALUES = 4 * module.in_features
    x = torch.randn(3, 48, dtype=torch.float32, device=device)
    with torch.inference_mode():
        actual = module(x)
        legacy = _legacy_forward(module, x)
        reference = _reference_forward(module, x)
    assert torch.equal(actual, legacy)
    torch.testing.assert_close(actual, reference, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_kronq_forward_non_contiguous_activation_matches_legacy(device):
    torch.manual_seed(14)
    module = _build_module(
        torch.device(device),
        in_features=64,
        out_features=48,
        dtype=torch.float32,
    ).eval()
    module.DECODE_TILE_VALUES = 4 * module.in_features
    base = torch.randn(7, 128, dtype=torch.float32, device=device)
    x = base[:, ::2]
    assert not x.is_contiguous()
    x_before = x.clone()
    with torch.inference_mode():
        actual = module(x)
        legacy = _legacy_forward(module, x)
    assert torch.equal(x, x_before)
    assert torch.equal(actual, legacy)


@pytest.mark.parametrize("device", DEVICES)
def test_kronq_forward_bounds_live_scratch(device):
    device = torch.device(device)
    module = _build_module(
        device,
        in_features=4096,
        out_features=4096,
        group_size=-1,
        rotation="hadamard",
        dtype=torch.bfloat16,
    ).eval()
    x = torch.randn(2048, 4096, dtype=torch.bfloat16, device=device)
    with torch.inference_mode():
        legacy = _legacy_forward(module, x)
        probe = _LiveBytesProbe([x, *module.buffers()])
        with probe:
            actual = module(x)
    assert actual.dtype == x.dtype and actual.shape == (2048, 4096)
    assert torch.equal(actual, legacy)
    # The legacy path kept the FP32 activation, product, both Hadamard clones,
    # the per-tile outputs and the ``torch.cat`` output alive together and
    # measured 208 MiB of transient live bytes.  The owned-buffer path peaks
    # at 73 MiB on CPU and CUDA; 128 MiB leaves allocator/workspace margin
    # while remaining below the legacy peak.
    peak_mib = probe.peak / MIB
    assert peak_mib < 128.0, f"KronQ forward peak scratch {peak_mib:.1f} MiB exceeds 128 MiB"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows,limit_mib", [(1, 13.0), (128, 16.0)])
def test_kronq_grouped_decode_bounds_forward_scratch(device, rows, limit_mib):
    device = torch.device(device)
    module = _build_module(
        device,
        in_features=4096,
        out_features=4096,
        group_size=128,
        rotation="hadamard",
        dtype=torch.bfloat16,
    ).eval()
    x = torch.randn(rows, 4096, dtype=torch.bfloat16, device=device)
    with torch.inference_mode():
        expected = _reference_forward(module, x)
        probe = _LiveBytesProbe([x, *module.buffers()])
        with probe:
            actual = module(x)
    # The 4096-wide random fixture has large outputs whose BF16 step is wider
    # than 2e-3; compare within one BF16 rounding step.
    torch.testing.assert_close(actual, expected, rtol=1.5e-2, atol=1e-2)
    # The previous grouped affine decode expanded the FP16 grid to full
    # [rows, columns] FP32 scale and zero planes on every tile; the base peaks
    # at 17.1 MiB for one row and 21.1 MiB for 128 rows.
    peak_mib = probe.peak / MIB
    assert peak_mib < limit_mib, (
        f"KronQ grouped forward peak scratch {peak_mib:.1f} MiB exceeds {limit_mib} MiB"
    )
