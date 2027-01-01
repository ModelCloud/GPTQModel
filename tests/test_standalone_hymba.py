# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Hymba parity over unequal QK/V widths and persistent sliding memory."""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import convert_sharded


@pytest.fixture(scope="module", params=["prefix", "interspersed"])
def checkpoint(request, tmp_path_factory):
    from tokenizers import Tokenizer, models

    from gptqmodel import SaveConfig, ShardConfig
    from gptqmodel.models.ports.runtime import TokenizersBackend
    from tests.test_hymba_local_port import tiny_model

    root = tmp_path_factory.mktemp("hymba")
    interspersed = request.param == "interspersed"
    model = tiny_model(
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=4,
        num_memory_tokens=3,
        memory_tokens_interspersed_every=2 if interspersed else 0,
        kv_reuse_group=[[1, 2]] if interspersed else [[0, 2]],
        global_attn_idx=[0] if interspersed else [1, 2],
        sliding_window=3,
        mlp_hidden_act="relu2" if interspersed else "silu",
        num_experts=2 if interspersed else 1,
        kq_norm="perhead-rms" if interspersed else "none",
        mamba_proj_bias=True,
        rope_type="ntk",
        orig_max_position_embeddings=16,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        calc_logits_for_entire_prompt=True,
    ).half()
    dense = root / "dense"
    model.save(dense, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="4KB")))
    TokenizersBackend(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(37)}, unk_token="0")),
        unk_token="0", pad_token="0", bos_token="1",
    ).save(dense)
    conversion = "convert_gptq_v2" if interspersed else "convert"
    return convert_sharded(dense, root / "packed", conversion)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_packed_hymba_append_batched_and_radix(checkpoint, device, tmp_path):
    from safetensors.torch import load_file

    results = {}
    for mode in ("reference", "standalone"):
        output = tmp_path / f"{mode}.safetensors"
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_hymba", str(checkpoint), device, mode, str(output)], check=True,
        )
        results[mode] = load_file(output)
    for key, actual in results["standalone"].items():
        torch.testing.assert_close(actual, results["reference"][key], rtol=5e-3, atol=5e-3, msg=lambda error: f"{key}: {error}")


def test_hymba_released_dense_and_packed_projection_inventory():
    from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf
    from gptqmodel_torch.hymba import StandaloneHymba

    metadata = Path(__file__).parent / "fixtures" / "ports" / "hymba" / "upstream_config.json"
    config = json.loads(metadata.read_text())
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 32, "version": "gemm"}
    with torch.device("meta"):
        model = StandaloneHymba(config)
    shapes, projections = _source_shapes(model)
    del shapes["lm_head.weight"]  # The release serializes the tied embedding once.
    released = {default_checkpoint_leaf(default_checkpoint_attn_key(name)): shape for name, shape in shapes.items()}
    assert len(released) == len(shapes)
    digest = hashlib.sha256(json.dumps(released, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # Independently audited from both NVIDIA safetensors headers.
    assert len(shapes) == 611
    assert digest == "5feca650c966d932355c705dd2139a9f616b6fc199bcf41cd593dd78ae5635ca"
    expected = {"mamba.in_proj", "mamba.out_proj", *(f"moe.experts.0.{p}" for p in ("gate", "up", "down"))}
    assert projections == {f"model.layers.{index}.{name}.weight" for name in expected for index in range(32)}


def _collect_logits(model, ids):
    # The first row's internal padding forces memory and text into different
    # physical slots. Continue both rows through the local query window.
    padded_ids = ids.repeat(2, 1)
    padding = torch.ones_like(padded_ids)
    padding[0, [0, 2]] = 0
    prefix, continuation = padded_ids.split([5, padded_ids.size(1) - 5], dim=1)
    first = model(prefix, attention_mask=padding[:, :5], use_cache=True)
    last = model(continuation, attention_mask=padding, cache=first.cache, use_cache=True)
    return {
        "full": model(ids, use_cache=False).logits.float().cpu(),
        "padded_append": torch.cat((first.logits, last.logits), dim=1)[padding.bool()].float().cpu(),
    }


def _verify_dispatch(model, device):
    page_size = 2
    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=page_size, attn="gather", radix=RadixConfig(max_pages=5)))
    a = [3, 13, 23, 4, 22, 9, 8, 14, 18, 12, 6]
    b = [*a[:6], 15, 7, 16]
    c = [23, 4, 6, 11, 3, 19, 21, 16]
    prompts = {}
    consumed = {}
    tokens = {}

    def submit(name, row):
        prompts[name] = row
        tokens[name] = []
        dispatch.submit(name, row, max_new_tokens=2)

    def compare_forward(input_ids, attention_mask, cache, use_cache):
        actual = model(input_ids=input_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache)
        for name, req in dispatch._active.items():
            if not any(req is row for row in cache.requests):
                continue
            row = next(i for i, value in enumerate(cache.requests) if value is req)
            assert req.position < len(req.tokens)
            consumed.setdefault(name, req.position)
            history = torch.tensor([req.tokens[:req.position + 1]], device=device)
            expected = model(history, use_cache=False).logits[:, -1]
            torch.testing.assert_close(actual.logits[row, -1].float(), expected[0].float(), atol=4e-3, rtol=4e-3)
        return actual

    def step():
        for name, token, _ in dispatch.step():
            tokens[name].append(token)

    dispatch.forward = compare_forward
    submit("warm", a)
    step()
    submit("other", c)
    for _ in range(len(a) + 3):
        step()
    assert len(dispatch._prefix) == dispatch.max_prefix_pages
    submit("reuse", b)
    submit("other_again", c)
    for _ in range(len(a) + 4):
        step()
    assert consumed["warm"] == consumed["other"] == 0
    assert consumed["reuse"] >= 2  # A logical radix hit restored memory keys and recurrent state.
    assert tokens["other"] == tokens["other_again"]
    for name, row in prompts.items():
        for token in tokens[name]:
            logits = model(torch.tensor([row], device=device)).logits[0, -1]
            assert token == logits.argmax().item()
            row = [*row, token]
        assert len(tokens[name]) == 2
    cache = model(torch.tensor([a], device=device), use_cache=True).cache
    for index, source in enumerate(model.sources):
        assert cache.get_conv_state(index).size(-1) == model.config["mamba_d_conv"]
        assert cache.get_recurrent_state(index).dtype == torch.float32
        assert model.model.layers[index].mamba.A_log[0].dtype == torch.float32
        assert (index in cache.layers) == (index == source)
        if index == source:
            window = model.layer_windows[index]
            assert cache.layers[index][0].size(-2) == (len(a) if window is None else window - 1)
            expected_memory = model.memory_layout.groups(len(a)) * model.memory_layout.count
            assert cache.registers[index][0].size(-2) == expected_memory


def _verify_cache_failure(model, device):
    ids = torch.tensor([[3, 9, 2]], device=device)
    cache = model(ids[:, :2], use_cache=True).cache
    with cache.advance(), ThreadPoolExecutor(max_workers=1) as pool:
        continuation = pool.submit(model, ids[:, 2:], cache=cache, use_cache=True)
        with pytest.raises(RuntimeError, match="concurrent forwards"):
            continuation.result()
    assert cache.get_seq_length() == 2

    def fail(_, __):
        raise RuntimeError("head failure")

    handle = model.lm_head.register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="head failure"):
            model(ids[:, 2:], cache=cache, use_cache=True)
    finally:
        handle.remove()
    with pytest.raises(RuntimeError, match="incomplete forward"):
        model(ids[:, 2:], cache=cache, use_cache=True)
    assert torch.isfinite(model(ids, use_cache=True).logits).all()


@torch.no_grad()
def _worker(checkpoint, device, mode, path):
    from safetensors.torch import save_file

    torch.set_num_threads(1)
    if mode == "reference":
        from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig, SDPAttn

        model = GPTQModel.load(
            checkpoint, backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), attn=SDPAttn(),
        ).model.eval()
    else:
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint

        model = load_checkpoint(checkpoint, device=device, dtype=torch.float16)
        _verify_dispatch(model, device)
        _verify_cache_failure(model, device)
    ids = torch.tensor([[3, 8, 17, 4, 7, 16, 10, 22, 29, 5, 9, 11, 25]], device=device)
    outputs = _collect_logits(model, ids)
    save_file({key: values.contiguous() for key, values in outputs.items()}, path)


if __name__ == "__main__":
    _worker(*sys.argv[1:])
