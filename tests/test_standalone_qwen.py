# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Original Qwen fused checkpoints and per-request dynamic NTK continuations."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module", params=["convert", "convert_gptq"])
def checkpoint(request, tmp_path_factory):
    from gptqmodel import SaveConfig, ShardConfig
    from gptqmodel.models.ports.qwen.configuration_qwen import QWenConfig
    from gptqmodel.models.ports.qwen.modeling_qwen import QWenLMHeadModel
    from tests.port_assets import read_port_asset

    root = tmp_path_factory.mktemp(request.param)
    torch.manual_seed(502)
    config = QWenConfig(
        vocab_size=96,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        kv_channels=16,
        rotary_pct=0.5,
        seq_length=4,
        intermediate_size=192,
        no_bias=False,
        tie_word_embeddings=True,
        eos_token_id=None,
        pad_token_id=None,
    )
    model = QWenLMHeadModel(config).half().eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".bias"):
                parameter.uniform_(-0.08, 0.08)
    model.save(root / "source", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="48KB")))
    ranks = Path(__file__).resolve().parents[1] / "gptqmodel/models/ports/qwen/fixtures/qwen.tiktoken"
    (root / "source" / "qwen.tiktoken").write_bytes(read_port_asset(ranks))
    (root / "source" / "tokenizer_config.json").write_text('{"pad_token":"<|endoftext|>"}')
    _worker(request.param, root / "source", "cpu", root / "packed")
    return root / "packed"


@torch.inference_mode()
def _run(mode, path, device, output):
    if mode == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint

        model = load_checkpoint(path, device=device, dtype=torch.float16)
        dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    else:
        from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig

        model = GPTQModel.load(
            path, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), backend=BACKEND.TORCH, attn=EagerAttn()
        ).model.eval()
    results = {}
    prompts = [[1, 3, 5], [1, 3, 5, 7, 9, 11, 13, 15, 17]]
    for i, prompt in enumerate(prompts):
        x = torch.tensor([prompt], device=device)
        cache = None
        tokens = []
        for step in range(5):
            result = model(input_ids=x, cache=cache, use_cache=True)
            if step == 0:
                results[f"prefill_{i}"] = result.logits.float().cpu().contiguous()
            else:
                results[f"decode_{i}_{step}"] = result.logits.float().cpu().contiguous()
            cache = result.cache
            x = result.logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(x.item())
        if mode == "standalone":
            dispatch.submit(str(i), prompt, max_new_tokens=5)
        else:
            generate = model.generate(
                torch.tensor([prompt], device=device), max_new_tokens=5, do_sample=False, eos_token_id=None
            )
            assert tokens == generate[0, len(prompt) :].tolist()
        results[f"tokens_{i}"] = torch.tensor(tokens)
    padded = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 3, 5], prompts[1]], device=device)
    attn = padded.ne(0)
    prefill = model(input_ids=padded, attention_mask=attn, use_cache=True)
    results["padded_prefill"] = prefill.logits[attn].float().cpu()
    last = torch.tensor([[7], [19]], device=device)
    continued = model(
        input_ids=last,
        attention_mask=torch.cat((attn, torch.ones_like(last)), dim=1),
        cache=prefill.cache,
        use_cache=True,
    )
    results["padded_decode"] = continued.logits.float().cpu()
    if mode == "standalone":
        rows = [[], []]
        for _ in range(20):
            for key, token, _ in dispatch.step():
                rows[int(key)].append(token)
        for i, row in enumerate(rows):
            assert row == results[f"tokens_{i}"].tolist()
    save_file(results, output)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_original_qwen_cached_dispatch(checkpoint, device, tmp_path):
    files = []
    for mode in ("standalone", "production"):
        path = tmp_path / (mode + ".safetensors")
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_qwen", mode, str(checkpoint), device, str(path)],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            timeout=180,
        )
        files.append(load_file(path))
    for name, values in files[0].items():
        torch.testing.assert_close(values, files[1][name], atol=1e-3, rtol=2e-3)


if __name__ == "__main__":
    _run(*sys.argv[1:])
