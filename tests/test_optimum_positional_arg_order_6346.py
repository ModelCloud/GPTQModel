# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Issue #6346: portable GPTQ kernels must accept Optimum's positional order.

Optimum's ``GPTQQuantizer._replace_by_quant_layers`` builds the class returned
by ``hf_select_quant_linear*`` positionally::

    quant_linear(bits, group_size, desc_act, sym, in_features, out_features,
                 bias, weight_dtype=...)

``GPTQQuantLinear`` and the other GPTQ kernels declare that order, but the
portable kernels declared ``(bits, group_size, sym, desc_act, ...)``. A
``sym=True, desc_act=False`` checkpoint therefore produced a layer with the two
flags swapped. Since #6327 the bridge selects these portable kernels for
shape-blind HF loads, so #6344's repair guard read the swapped
``desc_act=True`` and refused a checkpoint it can reconstruct.
"""

from __future__ import annotations

import inspect

import pytest
import torch
from torch import nn

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import TorchCpuAvx512Linear
from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear
from gptqmodel.nn_modules.qlinear.torch_int8 import TorchInt8Linear
from gptqmodel.nn_modules.qlinear.w4a_floatx import W4AFP8Linear
from gptqmodel.nn_modules.qlinear.w4a_nvfp4 import W4ANVFP4Linear
from gptqmodel.quantization import FORMAT
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.model import hf_gptqmodel_post_init


pytestmark = [pytest.mark.cpu]

BITS = 4
IN_FEATURES = 256
OUT_FEATURES = 64
GROUP_SIZE = 32
NUM_GROUPS = IN_FEATURES // GROUP_SIZE
PACK_FACTOR = 32 // BITS

# Every portable GPTQ kernel Optimum can select through the bridge. The ATen
# AVX512 kernel subclasses TorchAtenLinear, and TorchInt8Linear is selected
# with an explicit ``gptq_torch_int8`` backend.
PORTABLE_KERNELS = [
    (TorchLinear, 4),
    (TorchAtenLinear, 4),
    (TorchCpuAvx512Linear, 4),
    (TorchFusedLinear, 4),
    (TorchInt8Linear, 8),
]

# CUDA W4A kernels are also returned by the bridge when the checkpoint names a
# saved ``gptq_w4afp8``/``gptq_w4a_nvfp4`` backend, and Optimum builds every
# returned class positionally. They only support ``sym=True, desc_act=False``,
# so the old order inverted both into a state the kernel rejects.
W4A_KERNELS = [
    (W4AFP8Linear, 4),
    (W4ANVFP4Linear, 4),
]


@pytest.mark.parametrize(
    "kernel_cls,bits",
    PORTABLE_KERNELS,
    ids=[cls.__name__ for cls, _ in PORTABLE_KERNELS],
)
def test_positional_construction_uses_optimum_order(kernel_cls, bits):
    """Optimum's positional call must land ``sym`` and ``desc_act`` correctly."""

    # The usual checkpoint: sym=True, desc_act=False.
    layer = kernel_cls(
        bits,
        GROUP_SIZE,
        False,
        True,
        IN_FEATURES,
        OUT_FEATURES,
        False,
        weight_dtype=torch.float16,
    )
    assert layer.sym is True
    assert layer.desc_act is False
    assert (layer.in_features, layer.out_features) == (IN_FEATURES, OUT_FEATURES)
    assert layer.bias is None

    # The opposite checkpoint proves the two slots are independent.
    layer = kernel_cls(bits, GROUP_SIZE, True, False, IN_FEATURES, OUT_FEATURES, False)
    assert layer.sym is False
    assert layer.desc_act is True


@pytest.mark.parametrize(
    "kernel_cls,bits",
    W4A_KERNELS,
    ids=[cls.__name__ for cls, _ in W4A_KERNELS],
)
def test_w4a_positional_construction_uses_optimum_order(kernel_cls, bits):
    """The CUDA W4A GPTQ kernels must also accept Optimum's positional order.

    Their constructors validate the accelerator, so this inspects the declared
    order instead of building a layer. A subclass that forwards ``*args``
    (``W4ANVFP4Linear``) inherits its parent's concrete signature.
    """

    for base in kernel_cls.__mro__:
        init = base.__dict__.get("__init__")
        if init is None:
            continue
        params = list(inspect.signature(init).parameters)
        if params == ["self", "args", "kwargs"]:
            continue
        break
    else:  # pragma: no cover - every kernel resolves to a concrete __init__
        raise AssertionError(f"{kernel_cls.__name__} has no concrete __init__")

    assert params[:5] == ["self", "bits", "group_size", "desc_act", "sym"], params


def _canonical_g_idx() -> torch.Tensor:
    return torch.arange(IN_FEATURES, dtype=torch.int32) // GROUP_SIZE


def _checkpoint_state() -> dict:
    generator = torch.Generator().manual_seed(6346)
    return {
        "qweight": torch.randint(
            -(2**31),
            2**31 - 1,
            (IN_FEATURES // PACK_FACTOR, OUT_FEATURES),
            generator=generator,
            dtype=torch.int32,
        ),
        "qzeros": torch.randint(
            0,
            1 << BITS,
            (NUM_GROUPS, OUT_FEATURES // PACK_FACTOR),
            generator=generator,
            dtype=torch.int32,
        ),
        "scales": (torch.rand(NUM_GROUPS, OUT_FEATURES, generator=generator) * 0.02 + 0.001).half(),
    }


def _optimum_layer(desc_act: bool, sym: bool) -> TorchLinear:
    """Build the default bridge kernel exactly as Optimum does (positionally)."""

    with torch.device("meta"):
        return TorchLinear(
            BITS,
            GROUP_SIZE,
            desc_act,
            sym,
            IN_FEATURES,
            OUT_FEATURES,
            False,
            weight_dtype=torch.float16,
            backend=BACKEND.GPTQ_TORCH,
            register_buffers=True,
            format=FORMAT.GPTQ_V2,
            compile=False,
        )


def _materialize_like_hf(module, state) -> None:
    """Assign checkpoint tensors and poison the buffers the checkpoint omitted.

    Transformers builds the layer on ``meta`` and fills every missing buffer
    with ``torch.empty_like``. The deterministic random int32 words stand in
    for the CPU-typical content of that uninitialized storage.
    """

    for name, tensor in state.items():
        setattr(module, name, tensor.clone())

    generator = torch.Generator().manual_seed(6339)
    for name, tensor in list(module.named_buffers()):
        if not tensor.is_meta:
            continue
        if tensor.dtype.is_floating_point:
            replacement = torch.zeros_like(tensor, device="cpu")
        else:
            replacement = torch.randint(
                -(2**31),
                2**31 - 1,
                tensor.shape,
                generator=generator,
                dtype=tensor.dtype,
            )
        setattr(module, name, replacement)


def test_desc_act_false_sym_true_without_g_idx_is_repaired():
    """A positional ``desc_act=False, sym=True`` layer must be repaired, not rejected."""

    state = _checkpoint_state()
    module = _optimum_layer(desc_act=False, sym=True)
    _materialize_like_hf(module, state)

    # origin/main raises #6344's ValueError here: the swapped attribute reads
    # ``desc_act=True`` even though the checkpoint config says otherwise.
    model = hf_gptqmodel_post_init(nn.Sequential(module), use_act_order=False)
    module = model[0]

    assert module.sym is True
    assert module.desc_act is False
    assert torch.equal(module.g_idx, _canonical_g_idx())


@pytest.mark.parametrize(
    "use_act_order",
    [True, False],
    ids=["checkpoint-config-desc-act", "layer-attribute-desc-act"],
)
def test_genuine_desc_act_true_without_g_idx_still_raises(use_act_order):
    """#6344's guard must keep rejecting real activation-order layers."""

    state = _checkpoint_state()
    module = _optimum_layer(desc_act=True, sym=True)
    _materialize_like_hf(module, state)

    with pytest.raises(ValueError, match=r"desc_act=True.*g_idx|g_idx.*desc_act=True"):
        hf_gptqmodel_post_init(nn.Sequential(module), use_act_order=use_act_order)
