# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""VPTQ checkpoint validation must reject non-bijective permutations (#10531)."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear


IN_FEATURES = 8
OUT_FEATURES = 4


def _module() -> VPTQLinear:
    module = VPTQLinear(
        bits=4,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
        vector_lens=(-1, 4),
        num_centroids=(-1, 16),
        num_res_centroids=(-1, 2),
        dtype=torch.float16,
        group_size=-1,
        enable_perm=True,
    )
    # Validation runs before compilation; skip the compile step so these
    # fixtures stay independent of the Triton toolchain.
    module.optimized = True
    return module


@pytest.mark.parametrize(
    "bad_perm",
    [
        torch.zeros(IN_FEATURES, dtype=torch.int32),
        torch.tensor([0, 1, 1, 3, 4, 5, 6, 7], dtype=torch.int32),
        torch.tensor([0, 1, 2, 3, 4, 5, 6, 8], dtype=torch.int32),
        torch.tensor([-1, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32),
    ],
    ids=["all-zero", "duplicate", "too-high", "negative"],
)
def test_vptq_rejects_non_permutation_perm(bad_perm):
    module = _module()
    sentinel = torch.arange(IN_FEATURES, dtype=torch.int32) + 100
    module.inverse_perm.copy_(sentinel)
    module.perm.copy_(bad_perm)

    with pytest.raises(ValueError, match="`perm`"):
        module.post_init()

    assert torch.equal(module.inverse_perm, sentinel)


def test_vptq_loaded_checkpoint_rejects_corrupt_perm():
    module = _module()
    state = module.state_dict()
    state["perm"] = torch.zeros(IN_FEATURES, dtype=torch.int32)
    module.load_state_dict(state)

    with pytest.raises(ValueError, match="`perm`"):
        module.post_init()


def test_vptq_rejects_reshaped_perm():
    module = _module()
    module.perm = torch.arange(IN_FEATURES, dtype=torch.int32).reshape(2, 4)

    with pytest.raises(ValueError, match="`perm`"):
        module.post_init()


def test_vptq_accepts_bijection_and_recomputes_inverse():
    module = _module()
    perm = torch.tensor([2, 0, 3, 1, 5, 4, 7, 6], dtype=torch.int32)
    expected_inverse = torch.argsort(perm.to(torch.int64), stable=True).to(torch.int32)
    module.perm.copy_(perm)
    module.inverse_perm.zero_()

    module.post_init()

    assert torch.equal(module.perm, perm)
    assert torch.equal(module.inverse_perm, expected_inverse)
