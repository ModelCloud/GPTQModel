# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Full mixed-source V4.1 conversion and text generation parity."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _block_model_dependencies


@pytest.fixture
def source(request, tmp_path):
    from tests.module_tree.test_deepseek_v41_flash import v41_checkpoint

    return v41_checkpoint.__wrapped__(tmp_path, request)


def _worker(mode, source, output, device):
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_deepseek_v41", mode, str(source), str(output), device],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=180,
    )


@torch.inference_mode()
def _run_model(model, device, standalone):
    ids = torch.tensor([[3, 7, 11, 14, 2, 9, 18, 20]], device=device)
    full = model(ids, use_cache=False).logits.float().cpu()
    patches = torch.linspace(-1, 1, 108, device=device).reshape(9, 12)
    visual = (
        model(
            torch.tensor([[4, *([31] * 8), 6]], device=device),
            pixel_values=patches,
            image_grid_thw=torch.tensor([[1, 3, 3]], device=device),
            use_cache=False,
        )
        .logits.float()
        .cpu()
    )
    cache, parts = None, []
    for chunk in ids.split([3, 1, 4], dim=1):
        result = model(chunk, cache=cache, use_cache=True)
        parts.append(result.logits.float().cpu())
        cache = result.cache
    seed = model(ids[:, :3], use_cache=True, output_mtp_features=True)
    draft_cache = seed.cache
    assert model.forward_spec(ids[:, 3], seed.mtp_features, cache=draft_cache) is None
    accepted = model(ids[:, 3:4], cache=draft_cache, use_cache=True, output_mtp_features=True)
    draft = model.forward_spec(ids[:, 3], accepted.mtp_features, start_pos=3, cache=draft_cache)
    prompts = {"a": [3, 7, 11, 14, 8], "b": [3, 7, 11, 14, 6, 20]}
    tokens = {name: [] for name in prompts}
    if standalone:
        batcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        batcher.submit("a", prompts["a"], max_new_tokens=4)
        for _ in range(32):
            for key, token, _ in batcher.step():
                tokens[key].append(token)
                if key == "a" and len(tokens[key]) == 1:
                    batcher.submit("b", prompts["b"], max_new_tokens=4)
            if all(len(row) == 4 for row in tokens.values()):
                break
    else:
        for key, prompt in prompts.items():
            for _ in range(4):
                token = (
                    model(torch.tensor([prompt + tokens[key]], device=device), use_cache=False)
                    .logits[0, -1]
                    .argmax()
                    .item()
                )
                tokens[key].append(token)
    return {
        "draft_tokens": draft[0].cpu(),
        "draft_logits": draft[1].float().cpu(),
        "confidence": draft[2].float().cpu(),
        "full": full,
        "visual": visual,
        "cached": torch.cat(parts, dim=1),
        "tokens": torch.tensor(list(tokens.values())),
    }


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@pytest.mark.parametrize("packed", [True, False], ids=["packed", "source"])
def test_v41_mixed_checkpoint(source, tmp_path, device, packed):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig

    path = source
    if packed:
        path = tmp_path / "packed"
        _worker("convert", source, path, "cpu")
    _worker("infer", path, tmp_path / "actual.pt", device)
    actual = torch.load(tmp_path / "actual.pt", weights_only=True)
    prod = GPTQModel.load(str(path), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.bfloat16))
    if packed:
        assert prod.quantized
    expected = _run_model(prod.model, device, False)
    for name in ("full", "cached", "visual", "draft_logits", "confidence"):
        torch.testing.assert_close(actual[name], expected[name], rtol=1e-2, atol=2e-2)
    assert torch.equal(actual["draft_tokens"], expected["draft_tokens"])
    assert torch.equal(actual["tokens"], expected["tokens"])


def test_engram_checkpoint_multiplier_convention():
    import numpy as np

    from gptqmodel_torch.deepseek_v41.engram_rng import hash_multipliers

    for layer in (0, 1, 19, 3200000000):
        for bound in (1, 7, 2**31 + 101, 2**32, 2**50, 2**61 - 1):
            expected = np.random.default_rng(10007 * layer).integers(bound, size=20, dtype=np.int64) * 2 + 1
            assert hash_multipliers(layer, bound, 20) == expected.tolist()


if __name__ == "__main__":
    _block_model_dependencies()
    mode, source, output, device = sys.argv[1:]
    if mode == "convert":
        from gptqmodel_torch import checkpoint

        checkpoint._TILE_BYTES = 1024
        quantize_checkpoint = checkpoint.quantize_checkpoint

        quantize_checkpoint(source, output, checkpoint_format="gptq_v2", group_size=32)
    else:
        from gptqmodel_torch import load_checkpoint

        model = load_checkpoint(source, device=device, dtype=torch.bfloat16)
        torch.save(_run_model(model, device, True), output)
