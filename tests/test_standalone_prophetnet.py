# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real packed ProphetNet logits, future streams and request-private caches."""

import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _block_model_dependencies, _worker


@pytest.fixture(scope="module", params=[1, 3])
def packed(tmp_path_factory, request):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, ProphetNetConfig, ProphetNetForCausalLM

    root = tmp_path_factory.mktemp("prophetnet")
    source = root / "dense"
    spec = ProphetNetConfig(
        vocab_size=96,
        hidden_size=64,
        num_decoder_layers=2,
        num_decoder_attention_heads=4,
        decoder_ffn_dim=128,
        num_encoder_attention_heads=4,
        max_position_embeddings=128,
        ngram=request.param,
        add_cross_attention=True,
        is_decoder=True,
        is_encoder_decoder=False,
        tie_word_embeddings=request.param != 1,
    )
    torch.manual_seed(401)
    ProphetNetForCausalLM(spec).half().save_pretrained(source, max_shard_size="40KB")
    vocab = {"<unk>": 0, **{chr(i + 31): i for i in range(1, 96)}}
    tokenizer = Tokenizer(models.BPE(vocab, [], unk_token="<unk>"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>").save_pretrained(source)
    _worker("convert", source, "cpu", root / "packed")
    return root / "packed"


@torch.inference_mode()
def probe(mode, path, device, output):
    if mode == "standalone":
        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint

        model = load_checkpoint(path, device=device, dtype=torch.float16)
    else:
        from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
        from gptqmodel.nn_modules.qlinear import BaseQuantLinear

        model = GPTQModel.load(str(path), placement=PlacementConfig(device=device), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16)).model.eval()
        assert type(model).__name__ == "ProphetNetForCausalLM"
        assert sum(isinstance(m, BaseQuantLinear) for m in model.modules()) == 14
    torch.manual_seed(17)
    prompts = [[1, 3, 8], [1, 3, 8], [3, 9, 7, 8]]
    sources = [
        {
            "encoder_hidden_states": torch.randn(1, n, 64).to(device, torch.float16),
            "encoder_attention_mask": (torch.arange(n, device=device)[None] != 2),
        }
        for n in (4, 7)
    ] + [{}]
    result, greedy = {}, []
    for row, (prefix, source) in enumerate(zip(prompts, sources)):
        ids = torch.tensor([prefix], device=device)
        cache = None
        tokens = []
        for step in range(4):
            out = model(
                input_ids=ids, cache=cache, use_cache=True, output_attentions=True, output_hidden_states=True, **source
            )
            for field in (
                "logits",
                "logits_ngram",
                "hidden_states",
                "hidden_states_ngram",
                "attentions",
                "ngram_attentions",
                "cross_attentions",
            ):
                values = getattr(out, field)
                for i, tensor in enumerate(values if isinstance(values, tuple) else (values,)):
                    if tensor is not None:
                        result[f"{row}_{step}_{field}_{i}"] = tensor.float().cpu().contiguous().clone()
            cache = out.cache
            ids = out.logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(ids.item())
        greedy.append(tokens)
    if mode == "standalone":
        counts = Counter()
        for i, layer in enumerate(model.decoder.layers):

            def count(module, args, output, index=i):
                counts[index] += 1

            layer.cross_attn.key_proj.register_forward_hook(count)
        engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
        engine.submit(0, prompts[0], processor_inputs=sources[0], max_new_tokens=4)
        emitted = [[], [], []]
        for step in range(6):
            if step == 1:
                engine.submit(1, prompts[1], processor_inputs=sources[1], max_new_tokens=4)
                engine.submit(2, prompts[2], max_new_tokens=4)
            for row, token, done in engine.step():
                emitted[row].append(token)
        assert emitted == greedy
        assert counts == {0: 2, 1: 2}
    result["greedy"] = torch.tensor(greedy)
    save_file(result, output)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_packed_streams(packed, device, tmp_path):
    for mode in ("reference", "standalone"):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tests.test_standalone_prophetnet",
                mode,
                str(packed),
                device,
                str(tmp_path / mode),
            ],
            check=True,
            timeout=240,
        )
    expected, actual = [load_file(tmp_path / mode) for mode in ("reference", "standalone")]
    assert actual.keys() == expected.keys()
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], atol=0.002, rtol=0.004)


@torch.inference_mode()
def test_packed_external_oracle(packed):
    from transformers import ProphetNetForCausalLM

    from gptqmodel_torch import load_checkpoint
    from tests.test_standalone_llama import released_key_map

    model = load_checkpoint(packed, dtype=torch.float32)
    oracle = ProphetNetForCausalLM.from_pretrained(packed.parent / "dense", dtype=torch.float32).eval()
    projections = {f"{name}.weight": module for name, module in model.named_modules() if hasattr(module, "qweight")}
    names = released_key_map(oracle, projections)
    assert projections and set(names.values()) == set(projections)
    for target, source in names.items():
        module = projections[source]
        oracle.get_parameter(target).copy_(module(torch.eye(module.in_features)).T - module.bias[:, None])
    ids = torch.tensor([[4, 5, 0], [7, 6, 2]])
    args = {
        "attention_mask": ids.ne(0).long(),
        "labels": ids,
        "output_hidden_states": True,
        "output_attentions": True,
        "use_cache": False,
    }
    expected, actual = oracle(ids, **args), model(ids, **args)
    assert list(expected.keys()) == list(actual.keys())
    for name in expected:
        left, right = expected[name], actual[name]
        for value, target in zip(
            left if isinstance(left, tuple) else (left,), right if isinstance(right, tuple) else (right,), strict=True
        ):
            if value is None:
                assert target is None
            else:
                torch.testing.assert_close(value, target, atol=3e-6, rtol=2e-5)


if __name__ == "__main__":
    mode, path, device, output = sys.argv[1:]
    probe(mode, Path(path), device, output)
