# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Issue #6339: the HF bridge must rebuild a checkpoint-missing ``g_idx``.

Transformers builds a quantized model on ``meta`` and materializes every
buffer the checkpoint does not contain with ``torch.empty_like``
(``PreTrainedModel._move_missing_keys_from_meta_to_device``). A
``desc_act=False`` checkpoint may legitimately omit ``g_idx`` -- AutoRound's
``auto_gptq`` export does -- so the packed layer ends up with uninitialized
storage instead of the canonical ``arange(in_features) // group_size`` mapping.
On CUDA that storage is normally all zeros, which sends every input row to
group 0 and silently corrupts the output; on CPU it is random ``int32`` and
most kernels reject it.

``GPTQModel.load`` is unaffected because its constructor registers the
canonical placeholder and a missing checkpoint key leaves it in place. The
bridge must derive the same mapping before a kernel reads it.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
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


def _canonical(in_features: int = IN_FEATURES, group_size: int = GROUP_SIZE) -> torch.Tensor:
    return torch.arange(in_features, dtype=torch.int32) // group_size


def _checkpoint_state(seed: int = 0, *, g_idx: torch.Tensor = None):
    generator = torch.Generator().manual_seed(seed)
    state = {
        "qweight": torch.randint(
            -(2**31), 2**31 - 1, (IN_FEATURES // PACK_FACTOR, OUT_FEATURES),
            generator=generator, dtype=torch.int32,
        ),
        "qzeros": torch.randint(
            0, 1 << BITS, (NUM_GROUPS, OUT_FEATURES // PACK_FACTOR),
            generator=generator, dtype=torch.int32,
        ),
        "scales": (
            torch.rand(NUM_GROUPS, OUT_FEATURES, generator=generator) * 0.02 + 0.001
        ).half(),
    }
    if g_idx is not None:
        state["g_idx"] = g_idx.clone()
    return state


def _layer(desc_act: bool) -> TorchLinear:
    return TorchLinear(
        bits=BITS,
        group_size=GROUP_SIZE,
        desc_act=desc_act,
        sym=True,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
        pack_dtype=torch.int32,
        backend=BACKEND.GPTQ_TORCH,
        register_buffers=True,
        format=FORMAT.GPTQ_V2,
        compile=False,
    )


def _bridge_load(desc_act: bool, state, poison) -> TorchLinear:
    """Build the layer on ``meta`` and materialize missing buffers like HF does."""

    with torch.device("meta"):
        module = _layer(desc_act)
    # Transformers' `set_param_for_module` assigns each loaded checkpoint tensor.
    for name, tensor in state.items():
        setattr(module, name, tensor.clone())
    # `_move_missing_keys_from_meta_to_device` uses `torch.empty_like`; the
    # poison callable makes that uninitialized value deterministic per host.
    for name, tensor in list(module.named_buffers()):
        if tensor.is_meta:
            setattr(module, name, poison(tensor))
    return module


def _zeros_like(tensor: torch.Tensor) -> torch.Tensor:
    """The CUDA-typical `torch.empty_like` content: all zeros."""

    return torch.zeros_like(tensor, device="cpu")


def _random_int32_like(tensor: torch.Tensor) -> torch.Tensor:
    """The CPU-typical `torch.empty_like` content: arbitrary int32 words."""

    generator = torch.Generator().manual_seed(6339)
    if tensor.dtype.is_floating_point:
        return torch.zeros_like(tensor, device="cpu")
    return torch.randint(
        -(2**31), 2**31 - 1, tensor.shape, generator=generator, dtype=tensor.dtype
    )


def _unpack_rows(packed: torch.Tensor) -> torch.Tensor:
    """Unpack GPTQ int32 words packed along the input axis into ``[K, N]`` codes."""

    shifts = (torch.arange(PACK_FACTOR, dtype=torch.int32) * BITS).view(1, PACK_FACTOR, 1)
    words = packed.unsqueeze(1).expand(-1, PACK_FACTOR, -1)
    codes = (words >> shifts) & ((1 << BITS) - 1)
    return codes.reshape(-1, packed.shape[1])


def _unpack_cols(packed: torch.Tensor, out_features: int) -> torch.Tensor:
    """Unpack GPTQ int32 words packed along the output axis into ``[G, N]`` codes."""

    shifts = (torch.arange(PACK_FACTOR, dtype=torch.int32) * BITS).view(1, 1, PACK_FACTOR)
    words = packed.unsqueeze(2).expand(-1, -1, PACK_FACTOR)
    codes = (words >> shifts) & ((1 << BITS) - 1)
    return codes.reshape(packed.shape[0], -1)[:, :out_features]


def _reference_forward(state, g_idx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Independent FP64 oracle for the logical GPTQ decode."""

    codes = _unpack_rows(state["qweight"]).to(torch.float64)
    zeros = _unpack_cols(state["qzeros"], OUT_FEATURES).to(torch.float64)
    scales = state["scales"].to(torch.float64)
    groups = g_idx.to(torch.long)
    weight = (codes - zeros[groups]) * scales[groups]
    return x.to(torch.float64) @ weight


def _probe() -> torch.Tensor:
    generator = torch.Generator().manual_seed(7)
    return torch.randn(4, IN_FEATURES, generator=generator, dtype=torch.float16)


@pytest.mark.parametrize("poison", [_zeros_like, _random_int32_like], ids=["cuda-zeros", "cpu-random"])
def test_desc_act_false_without_g_idx_derives_canonical_and_decodes(poison):
    """A missing ``g_idx`` must become ``arange(in) // group_size``, not garbage."""

    state = _checkpoint_state()
    module = _bridge_load(False, state, poison)
    assert module.g_idx.numel() == IN_FEATURES

    model = hf_gptqmodel_post_init(nn.Sequential(module), use_act_order=False)
    module = model[0]

    expected_g_idx = _canonical()
    assert torch.equal(module.g_idx, expected_g_idx)

    x = _probe()
    with torch.inference_mode():
        actual = module(x).to(torch.float64)
    expected = _reference_forward(state, expected_g_idx, x)
    relative = ((actual - expected).norm() / expected.norm()).item()
    assert relative < 2e-2, relative

    # The all-zero buffer used to send every row to group 0. Make sure the
    # repaired mapping actually changes the result for this checkpoint.
    assert not torch.equal(expected_g_idx, torch.zeros_like(expected_g_idx))


def test_desc_act_false_keeps_a_real_g_idx_untouched():
    """A checkpoint-supplied permutation is authoritative and must not be replaced."""

    real_g_idx = _canonical().flip(0).contiguous()
    assert not torch.equal(real_g_idx, _canonical())

    state = _checkpoint_state(g_idx=real_g_idx)
    module = _bridge_load(False, state, _zeros_like)
    assert torch.equal(module.g_idx, real_g_idx)

    hf_gptqmodel_post_init(nn.Sequential(module), use_act_order=False)

    assert torch.equal(module.g_idx, real_g_idx)

    x = _probe()
    with torch.inference_mode():
        actual = module(x).to(torch.float64)
    expected = _reference_forward(state, real_g_idx, x)
    relative = ((actual - expected).norm() / expected.norm()).item()
    assert relative < 2e-2, relative


@pytest.mark.parametrize("poison", [_zeros_like, _random_int32_like], ids=["cuda-zeros", "cpu-random"])
def test_desc_act_true_without_g_idx_fails_loudly(poison):
    """Activation order cannot be reconstructed, so the bridge must refuse it."""

    state = _checkpoint_state()
    module = _bridge_load(True, state, poison)

    with pytest.raises(ValueError, match=r"desc_act=True.*g_idx|g_idx.*desc_act=True"):
        hf_gptqmodel_post_init(nn.Sequential(module), use_act_order=True)
