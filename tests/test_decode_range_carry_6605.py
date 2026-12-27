# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Scale range answers are computed once per scale content (#6605).

``TorchLinear`` and the AWQ Torch kernels precompute whether the decoded
weights fit each activation dtype, so a compiled graph can read the answer as
a constant. ``clear_weight_cache()`` used to recompute them on every
``_apply`` (each ``Module.to``), ``train()``/``eval()`` and ``post_init()``.
Each recompute was four full-tensor reductions with a host sync. A
whole-model ``cpu>accel`` offload moves every layer twice per forward, so
decode spent most of its time re-reducing scales that never changed.

A move copies the scale values exactly and a mode switch does not touch them,
so the answers must carry over. A transition that can change the answers
(a dtype cast, an explicit clear after an in-place write, a meta round trip)
must still recompute. The answers and forward outputs stay bit-identical.
"""

import itertools

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear._decode_dtype import decode_dtype_for_scales, scales_fit_dtype
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization import FORMAT


IN_FEATURES = 256
OUT_FEATURES = 64
GROUP_SIZE = 64
FIT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class _ScaleReductions(TorchDispatchMode):
    """Count ``abs`` calls on tensors shaped like the scales.

    Main and the fix both start a range check with ``scales.abs()``. Nothing
    else in a move or a mode switch takes ``abs`` of a scales-shaped tensor.
    """

    def __init__(self, shape):
        super().__init__()
        self.shape = tuple(shape)
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.abs.default and tuple(args[0].shape) == self.shape:
            self.count += 1
        return func(*args, **(kwargs or {}))


def _oracle_fits(scales: torch.Tensor, bits: int, dtype: torch.dtype) -> bool:
    """Elementwise range check, written independently of the code under test."""

    span = (1 << bits) - 1
    magnitude = scales.double().abs()
    converted = scales.abs().to(dtype)
    return bool(
        (converted.isfinite() & (converted * span).isfinite() & ~((magnitude > 0) & (converted == 0))).all()
    )


def _oracle_decode_dtype(scales: torch.Tensor, bits: int) -> torch.dtype:
    candidate = scales.dtype if scales.dtype in FIT_DTYPES else torch.float32
    if _oracle_fits(scales, bits, candidate):
        return candidate
    if _oracle_fits(scales, bits, torch.float32):
        return torch.float32
    return torch.float64


def _boundary_scales(dtype: torch.dtype, target: torch.dtype, bits: int):
    """Scales placed on both sides of each ``target`` range boundary."""

    span = (1 << bits) - 1
    info = torch.finfo(target)
    src = torch.finfo(dtype)
    candidates = [
        info.max,                 # largest finite scale in the target
        info.max / span,          # largest scale whose top code stays finite
        info.smallest_normal,
        info.smallest_normal / 2 ** (info.bits - 4),  # deep in the subnormal range
        float(torch.finfo(target).tiny) * 2 ** -30,   # flushes to zero in the target
    ]
    out = []
    for value in candidates:
        if not (src.tiny * 2 ** -40 <= value <= src.max):
            continue
        center = torch.tensor(value, dtype=dtype)
        for step in (-2, -1, 0, 1, 2):
            probe = center.clone()
            for _ in range(abs(step)):
                probe = torch.nextafter(probe, torch.tensor(float("inf") if step > 0 else 0.0, dtype=dtype))
            if probe.isfinite():
                out.append(probe)
    return out


@pytest.mark.parametrize(
    "scale_dtype,bits", list(itertools.product(FIT_DTYPES, (2, 3, 4, 8)))
)
def test_range_check_matches_the_elementwise_oracle(scale_dtype, bits):
    generator = torch.Generator().manual_seed(6605 + bits)
    ordinary = (torch.randn(OUT_FEATURES, 4, generator=generator) * 0.01).to(scale_dtype)
    ordinary[0, 0] = 0  # a zero scale never flushes
    ordinary[1, 1] = -ordinary[1, 1].abs() - 1e-3  # sign is ignored
    fixtures = [ordinary, torch.zeros(3, 4, dtype=scale_dtype)]
    for target in FIT_DTYPES:
        for value in _boundary_scales(scale_dtype, target, bits):
            # The boundary value sits among ordinary scales, at either end.
            fixture = ordinary.clone()
            fixture[-1, -1] = value
            fixtures.append(fixture)
            fixtures.append(-fixture)

    crossings = set()
    for scales in fixtures:
        for target in FIT_DTYPES:
            expected = _oracle_fits(scales, bits, target)
            crossings.add((target, expected))
            assert scales_fit_dtype(scales, bits, target) is expected, (scales.flatten()[-1].item(), target)
        assert decode_dtype_for_scales(scales, bits) == _oracle_decode_dtype(scales, bits)
    # The fixture must actually cross the boundaries: some fit, some do not.
    if scale_dtype != torch.float16:
        assert (torch.float16, False) in crossings and (torch.float16, True) in crossings


def _gptq_layer(scale=0.01, dtype=torch.float16):
    module = TorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=True,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
        format=FORMAT.GPTQ_V2,
    )
    generator = torch.Generator().manual_seed(6605)
    module.qweight.copy_(torch.randint(-2**31, 2**31 - 1, module.qweight.shape, generator=generator, dtype=torch.int32))
    module.qzeros.copy_(torch.randint(-2**31, 2**31 - 1, module.qzeros.shape, generator=generator, dtype=torch.int32))
    module.scales.copy_((torch.rand(module.scales.shape, generator=generator) + 0.5) * scale)
    module.post_init()
    return module.eval()


def _awq_layer(scale=0.01):
    module = AwqTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
        dtype=torch.float16,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(6606)
    module.qweight.copy_(torch.randint(-2**31, 2**31 - 1, module.qweight.shape, generator=generator, dtype=torch.int32))
    module.qzeros.copy_(torch.randint(-2**31, 2**31 - 1, module.qzeros.shape, generator=generator, dtype=torch.int32))
    module.scales.copy_((torch.rand(module.scales.shape, generator=generator) + 0.5) * scale)
    module.post_init()
    return module.eval()


def _answers(module):
    if isinstance(module, TorchLinear):
        return module._decode_dtype(), {d: module._decoded_weight_fits(d) for d in FIT_DTYPES}
    return {d: module._decode_dtype_for_activation(d) for d in (torch.float16, torch.bfloat16)}


@pytest.mark.parametrize("factory", [_gptq_layer, _awq_layer], ids=["gptq_torch", "awq_torch"])
def test_moves_and_mode_switches_reuse_the_range_answers(factory):
    module = factory()
    twin = factory()  # never moved
    x = torch.randn(3, IN_FEATURES, generator=torch.Generator().manual_seed(1), dtype=torch.float16)
    before = _answers(module)

    counter = _ScaleReductions(module.scales.shape)
    with counter:
        for _ in range(3):
            # A value-preserving ``_apply`` on CPU: every tensor is a fresh copy,
            # like a device move (``Module.to`` returns the same tensor when the
            # device already matches, which would not exercise anything).
            module._apply(lambda t: t.clone())
            module.train()
            module.eval()
        first_forward_answers = _answers(module)
        with torch.inference_mode():
            out = module(x)

    assert counter.count == 0, f"{counter.count} scale reductions for unchanged scales"
    assert first_forward_answers == before
    with torch.inference_mode():
        expected = twin(x)
    assert torch.equal(out, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an accelerator for device round trips")
@pytest.mark.parametrize("factory", [_gptq_layer, _awq_layer], ids=["gptq_torch", "awq_torch"])
def test_device_round_trips_reuse_the_range_answers(factory):
    module = factory()
    twin = factory().to("cuda:0")
    x = torch.randn(3, IN_FEATURES, generator=torch.Generator().manual_seed(2), dtype=torch.float16).to("cuda:0")
    before = _answers(module)
    module.to("cuda:0")  # first arrival: the answers carry from the CPU copy

    counter = _ScaleReductions(module.scales.shape)
    with counter, torch.inference_mode():
        for _ in range(4):
            # The whole-model ``cpu>accel`` offload: to the accelerator for the
            # forward, back to the host afterwards.
            module.to("cuda:0")
            out = module(x)
            module.to("cpu")
    assert counter.count == 0, f"{counter.count} scale reductions for unchanged scales"
    assert _answers(module) == before
    with torch.inference_mode():
        assert torch.equal(out, twin(x))


def test_transitions_that_change_the_answers_still_recompute():
    # A FP16 decode of 8192 * 15 overflows (#5606); 0.01 fits.
    module = _gptq_layer(scale=0.01)
    assert module._decoded_weight_fits(torch.float16) is True
    assert module._decode_dtype() is torch.float16

    # An in-place write through ``.data`` bumps no version counter; the
    # documented contract is an explicit clear, which must recompute.
    module.scales.data.fill_(8192.0)
    module.clear_weight_cache()
    assert module._decoded_weight_fits(torch.float16) is False
    assert module._decode_dtype() is torch.float32

    # A tracked in-place write followed by a move recomputes as well.
    with torch.no_grad():
        module.scales.fill_(0.01)
    module._apply(lambda t: t.clone())
    assert module._decoded_weight_fits(torch.float16) is True

    # A dtype cast before the first forward recomputes for the new dtype.
    module = _gptq_layer(scale=8192.0)
    assert module._decode_dtype() is torch.float32
    module = module.to(torch.bfloat16)
    assert module.scales.dtype is torch.bfloat16
    assert module._decode_dtype() is torch.bfloat16

    # A meta round trip has no values to carry: materializing recomputes.
    module = _gptq_layer(scale=8192.0)
    module.to("meta")
    module.to_empty(device="cpu")
    with torch.no_grad():
        module.scales.fill_(0.01)
    module.clear_weight_cache()
    assert module._decoded_weight_fits(torch.float16) is True


def test_awq_explicit_clear_after_data_write_recomputes():
    module = _awq_layer(scale=0.01)
    assert module._decode_dtype_for_activation(torch.float16) is torch.float16
    module.scales.data.fill_(8192.0)
    module.clear_weight_cache()
    assert module._decode_dtype_for_activation(torch.float16) is torch.float32
