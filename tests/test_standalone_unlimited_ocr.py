# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Unlimited-OCR view ordering, packing and reference-window parity."""

from copy import deepcopy

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_beam import unpack_weights
from tests.test_standalone_deepseek_ocr2 import _fuse_expert_banks
from tests.test_unlimited_ocr_local_port import (
    UNUSED_PATCH_NAME,
    UnlimitedOcrForConditionalGeneration,
    source_fixture,
)


@pytest.fixture(scope="module", params=("gemm", "gptq_v2"))
def packed_model(request, tmp_path_factory):
    from safetensors.torch import load_file, save_file

    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    root = tmp_path_factory.mktemp("standalone-unlimited-ocr")
    source = root / "source"
    kind = request.param
    legacy = kind == "gptq_v2"
    source_model = source_fixture(source, legacy=legacy)
    archive = source / "model.safetensors"
    source_weights = load_file(archive)
    position = "model.sam_model.pos_embed"
    shape = source_weights[position].shape
    source_weights[position] = torch.randn(shape, generator=torch.Generator().manual_seed(830)) * 0.1
    save_file(source_weights, archive, metadata={"format": "pt"})
    config = deepcopy(source_model.config)
    config._experts_implementation = "eager"
    oracle = UnlimitedOcrForConditionalGeneration(config).eval()
    packed = root / "packed"
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=kind)
    tensors = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in tensors) == 26
    weights = unpack_weights(tensors, kind, 16, torch.float32)
    if kind == "gptq_v2":
        unused_patch = weights.pop(UNUSED_PATCH_NAME)
        assert unused_patch.shape == (8, 3, 1, 1)
    oracle.load_state_dict(_fuse_expert_banks(weights, (1,), 4), strict=True)
    return packed, oracle


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required",
))])
@torch.inference_mode()
def test_local_mosaic_and_paged_reference_window(packed_model, device):
    from gptqmodel_torch import load_checkpoint

    path, oracle = packed_model
    oracle.to(device)
    model = load_checkpoint(path, device=device, dtype=torch.float32)
    rng = torch.Generator().manual_seed(43)
    local = torch.randn(2, 3, 16, 16, generator=rng).to(device)
    media = {
        "pixel_values": torch.randn(1, 3, 32, 32, generator=rng).to(device),
        "pixel_values_local": local,
        "num_local_patches": [2],
        "patches_grid": [[2, 1]],
    }
    visual_ids = [4, *([3] * 10), 5, 7]
    text_ids = list(range(4, 23))
    with pytest.raises(ValueError, match="placeholder groups"):
        model(torch.tensor([visual_ids[2:]], device=device), **media)
    with pytest.raises(ValueError, match="patches_grid"):
        model(torch.tensor([visual_ids], device=device), **(media | {"patches_grid": [[1, 1]]}))

    expected = {}
    for key, ids, options in (("text", text_ids, {}), ("page", visual_ids, media)):
        prompt = torch.tensor([ids], device=device)
        packed = model(prompt, **options, use_cache=True)
        dense = oracle(prompt, **options, use_cache=True)
        if options:
            torch.testing.assert_close(model.get_image_features(**options), dense.image_hidden_states[0],
                                       atol=8e-5, rtol=8e-5)
        tokens = []
        for step in range(9):
            torch.testing.assert_close(packed.logits, dense.logits, atol=8e-5, rtol=8e-5)
            token = dense.logits[:, -1:].argmax(-1)
            tokens.append(token.item())
            if step < 8:
                packed = model(token, cache=packed.cache, use_cache=True)
                dense = oracle(token, cache=dense.cache, use_cache=True)
        expected[key] = tokens

    dispatched = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    dispatched.submit("warm", text_ids, max_new_tokens=9)
    for _ in range(len(text_ids) + 8):
        dispatched.step()
    assert len(dispatched._prefix) == len(text_ids) // 4
    extended = text_ids + expected["text"]
    dispatched.submit("extended", extended, max_new_tokens=1)
    dispatched._admit()
    assert dispatched._active["extended"].position == len(text_ids) // 4 * 4
    cancelled = dispatched.cancel("extended")
    assert cancelled
    dispatched.submit("text", text_ids, max_new_tokens=9)
    dispatched.submit("page", visual_ids, processor_inputs=media, max_new_tokens=9)
    actual = {key: [] for key in expected}
    for _ in range(len(text_ids) % 4 + 8):
        for key, token, done in dispatched.step():
            actual[key].append(token)
            assert done == (len(actual[key]) == 9)
    assert actual == expected
