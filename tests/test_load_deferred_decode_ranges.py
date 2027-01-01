# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A quant module must not reduce its zero placeholder scales at construction.

``_register_gptq_buffers`` allocates the packed buffers with zeros and the
checkpoint (or packer) fills them later. ``Module.to`` used to run
``_refresh_decode_dtypes`` on those zeros, then ``post_init`` repeated the
reduction on the real scales and discarded the first answer. The placeholder
reduction is measurable load time on a real checkpoint (issue #9644).
"""

import torch

from gptqmodel.nn_modules.qlinear import torch as torch_qlinear
from gptqmodel.nn_modules.qlinear._decode_dtype import decode_dtype_for_scales
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT


IN_FEATURES = 64
OUT_FEATURES = 64
GROUP_SIZE = 32
BITS = 4


def _layer() -> TorchLinear:
    return TorchLinear(
        bits=BITS,
        group_size=GROUP_SIZE,
        sym=True,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
        format=FORMAT.GPTQ_V2,
        compile=False,
    )


def _overflowing_scales(module: TorchLinear) -> torch.Tensor:
    # 5000 * (2**4 - 1) exceeds the FP16 maximum, so the safe decode is FP32.
    scales = torch.full_like(module.scales, 0.01)
    scales[0, 0] = 5000.0
    return scales


def _count_scale_reductions(monkeypatch):
    calls = []
    original = torch_qlinear.scale_magnitude_extremes

    def counted(scales):
        calls.append(scales.device)
        return original(scales)

    monkeypatch.setattr(torch_qlinear, "scale_magnitude_extremes", counted)
    return calls


def test_construction_and_moves_skip_the_zero_placeholder(monkeypatch):
    reductions = _count_scale_reductions(monkeypatch)
    module = _layer()

    # Same transition a device move takes: ``_apply`` clears derived caches.
    module._apply(lambda tensor: tensor.clone())

    assert reductions == [], "reduced the zero placeholder scales at construction"
    assert getattr(module, "_decode_dtype_cache", None) is None

    module.scales.copy_(_overflowing_scales(module))
    module.post_init()

    # Exactly one reduction, on the payload; the answer matches the oracle.
    assert len(reductions) == 1
    assert module._decode_dtype() == decode_dtype_for_scales(module.scales, BITS)
    assert module._decode_dtype() == torch.float32


def test_state_dict_load_clears_the_deferred_flag(monkeypatch):
    source = _layer()
    source.scales.copy_(_overflowing_scales(source))
    source.post_init()

    target = _layer()
    reductions = _count_scale_reductions(monkeypatch)
    target.load_state_dict(source.state_dict())

    assert not target.__dict__.get("_decode_range_pending", False)
    assert target._decode_dtype() == decode_dtype_for_scales(target.scales, BITS)
    assert target._decode_dtype() == torch.float32
    assert reductions, "a state-dict load must reduce the loaded scales"


def test_eager_decode_warms_directly_populated_scales(monkeypatch):
    reductions = _count_scale_reductions(monkeypatch)
    module = _layer()
    module.scales.copy_(_overflowing_scales(module))

    assert module._forward_decode_dtype(torch.float16) == torch.float32
    assert module._decode_dtype() == torch.float32
    assert not module._decoded_weight_fits(torch.float16)
    assert len(reductions) == 1

    module.scales.fill_(0.5)
    assert module._forward_decode_dtype(torch.float16) == torch.float16
    assert module._decoded_weight_fits(torch.float16)
    assert len(reductions) == 2
