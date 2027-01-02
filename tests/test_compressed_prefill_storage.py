# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.dispatch import _BatchCache, _Page, _Request


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
))])
def test_full_page_compressed_prefill_stores_only_candidates(device):
    row = _Request([], 1, frozenset(), pages=[_Page()])
    cache = _BatchCache([row], 4)
    counts = torch.arange(6, device=device).unsqueeze(0)
    states = torch.arange(6, device=device, dtype=torch.float32).view(1, 3, 2)
    got = cache.update_compressed_states(states[:, :2], 0, counts[:, :5], 4, 2)
    assert torch.equal(got, states[:, :2])
    stored = row.pages[0].layers[("compressed", 0, "indexer")].values
    assert stored.untyped_storage().nbytes() == got.nbytes
    row.pages.append(_Page())
    decoded = cache.update_compressed_states(states[:, 2:], 0, counts, 1, 2)
    assert torch.equal(decoded, states)
    assert torch.equal(stored, states[0, :2])
