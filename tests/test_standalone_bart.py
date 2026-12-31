# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Production registry BART causal decoder with caller-supplied encoder states."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _block_model_dependencies, _worker


@pytest.fixture(
    scope="module",
    params=[
        "Bart",
        "MBart",
        "Pegasus",
        "Blenderbot",
        "BlenderbotSmall",
        "PLBart",
        "Marian",
        "Mvp",
        "TrOCR",
        "TrOCRFixed",
        "BigBirdPegasus",
    ],
)
def packed_bart(tmp_path_factory, request):
    import transformers
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    family = request.param
    root = tmp_path_factory.mktemp(family)
    source = root / "dense"
    fixed = family == "TrOCRFixed"
    if fixed:
        family = "TrOCR"
    config = getattr(transformers, family + "Config")(
        vocab_size=96,
        d_model=64,
        decoder_layers=2,
        decoder_attention_heads=4,
        decoder_ffn_dim=128,
        max_position_embeddings=128,
        scale_embedding=family != "BlenderbotSmall",
        tie_word_embeddings=family == "TrOCR" and not fixed,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        decoder_start_token_id=1,
        **(
            {
                "cross_attention_hidden_size": 48,
                "use_learned_position_embeddings": not fixed,
                "layernorm_embedding": not fixed,
            }
            if family == "TrOCR"
            else {}
        ),
    )
    torch.manual_seed(918)
    getattr(transformers, family + "ForCausalLM")(config).half().save_pretrained(source, max_shard_size="40KB")
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    vocab.update({chr(i + 32): i for i in range(4, config.vocab_size)})
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.BPE(vocab, [], unk_token="<unk>")),
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    ).save_pretrained(source)
    _worker("convert", source, "cpu", root / "packed")
    return root / "packed"


@torch.inference_mode()
def _conditioned(mode, path, device, output):
    from safetensors.torch import save_file

    torch.set_num_threads(1)
    if mode == "standalone":
        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint

        model = load_checkpoint(path, device=device, dtype=torch.float16)
    else:
        from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
        from gptqmodel.nn_modules.qlinear import BaseQuantLinear

        model = GPTQModel.load(
            str(path), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
        ).model.eval()
        expected_head = json.loads((path / "config.json").read_text())["architectures"][0]
        assert type(model).__name__ == expected_head
        assert sum(isinstance(module, BaseQuantLinear) for module in model.modules()) == 12
    source_width = json.loads((path / "config.json").read_text()).get("cross_attention_hidden_size") or 64
    torch.manual_seed(33)
    sources = [
        {
            "encoder_hidden_states": torch.randn(1, length, source_width).to(device, torch.float16),
            "encoder_attention_mask": (torch.arange(length, device=device)[None] != 1),
        }
        for length in (5, 7)
    ]
    prefix = [1, 4, 5, 6]
    scores, tokens = {}, {0: [], 1: []}
    for i, source in enumerate(sources):
        ids = torch.tensor([prefix], device=device)
        scores[f"prompt{i}"] = model(input_ids=ids, **source).logits.float().cpu()
        for step in range(4):
            logits = model(input_ids=ids, **source).logits[:, -1]
            if mode == "reference":
                scores[f"{i}_{step}"] = logits.float().cpu()
                tokens[i].append(logits.argmax().item())
            ids = torch.cat((ids, logits.argmax(-1, keepdim=True)), dim=1)
    assert not torch.equal(scores["prompt0"], scores["prompt1"])
    if mode == "standalone":
        ids = torch.tensor([prefix], device=device)
        cache = None
        streamed = []
        for piece in ids.split([1, 2, 1], dim=1):
            out = model(input_ids=piece, **sources[0], cache=cache, use_cache=True)
            cache = out.cache
            streamed.append(out.logits.float().cpu())
        assert cache.get_seq_length() == len(prefix)
        torch.testing.assert_close(torch.cat(streamed, dim=1), scores["prompt0"], atol=1e-3, rtol=2e-3)
    if mode == "standalone":
        calls = Counter()
        for i, layer in enumerate(model.decoder.layers):

            def count(_module, _inputs, _output, index=i):
                calls[index] += 1

            layer.cross_attn.k.register_forward_hook(count)
        observed = []
        model.register_forward_hook(lambda module, inputs, result: observed.append(result.logits[:, -1].float().cpu()))
        scheduler = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
        scheduler.submit(0, prefix, processor_inputs=sources[0], max_new_tokens=4)
        for _ in range(16):
            for i, token, done in scheduler.step():
                scores[f"{i}_{len(tokens[i])}"] = observed.pop(0)
                tokens[i].append(token)
                assert done == (len(tokens[i]) == 4)
                if i == 0 and len(tokens[0]) == 1:
                    scheduler.submit(1, prefix, processor_inputs=sources[1], max_new_tokens=4)
        assert not observed and all(len(row) == 4 for row in tokens.values())
        assert calls == {0: 2, 1: 2}
    save_file({key: value.contiguous() for key, value in scores.items()}, str(output))
    output.with_suffix(".json").write_text(json.dumps(tokens))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_bart_masked_source_decoding(packed_bart, device, tmp_path):
    check_masked_source_decoding(packed_bart, device, tmp_path)


def check_masked_source_decoding(checkpoint, device, tmp_path):
    from safetensors.torch import load_file

    def worker(mode, run_device, destination):
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_bart", mode, str(checkpoint), run_device, str(destination)],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            timeout=180,
        )

    reference = checkpoint.parent / "masked_reference.safetensors"
    actual = tmp_path / "standalone.safetensors"
    reference_json = reference.with_suffix(".json")
    actual_json = actual.with_suffix(".json")
    tasks = [] if reference.is_file() else [("reference", "cpu", reference)]
    tasks.append(("standalone", device, actual))
    if len(tasks) == 1:
        worker(*tasks[0])
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            for future in [pool.submit(worker, *task) for task in tasks]:
                future.result()
    outputs = [load_file(reference), load_file(actual)]
    reference, actual = outputs
    assert actual.keys() == reference.keys()
    for key in reference:
        torch.testing.assert_close(actual[key], reference[key], atol=1e-3, rtol=2e-3)
    assert actual_json.read_text() == reference_json.read_text()


@torch.inference_mode()
def test_decoder_against_external_oracle(packed_bart):
    import transformers

    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed_bart, dtype=torch.float32)
    architecture = model.config["architectures"][0]
    oracle = getattr(transformers, architecture).from_pretrained(
        packed_bart.parent / "dense", dtype=torch.float32, attn_implementation="eager"
    ).eval()
    if model.config.get("use_learned_position_embeddings") is False:
        # Transformers 5.26 leaves its nonpersistent sinusoidal table on meta after loading.
        oracle.model.decoder.embed_positions = type(oracle)(oracle.config).model.decoder.embed_positions
    for name, layer in model.named_modules():
        if hasattr(layer, "qweight"):
            weights = layer(torch.eye(layer.in_features)).T
            if layer.bias is not None:
                weights = weights - layer.bias[:, None]
            oracle.get_submodule(_oracle_module_path(oracle, name)).weight.copy_(weights)
    ids = torch.tensor([[1, 7, 4], [1, 8, 0]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    width = model.config.get("cross_attention_hidden_size") or 64
    source = torch.arange(10 * width, dtype=torch.float32).sin().reshape(2, 5, width)
    cross_mask = torch.tensor([[1, 0, 1, 1, 0], [1, 1, 0, 0, 0]])
    for conditioning in ({}, {"encoder_hidden_states": source, "encoder_attention_mask": cross_mask}):
        args = dict(input_ids=ids, attention_mask=mask, **conditioning)
        logits = oracle(**args, use_cache=False).logits
        torch.testing.assert_close(model(**args).logits, logits, atol=2e-5, rtol=2e-5)


def _oracle_module_path(oracle, name):
    """Resolve a canonical runtime module path to the oracle's published spelling."""
    from gptqmodel_torch.attention_keys import attn_checkpoint_key_candidates
    from gptqmodel_torch.checkpoint_keys import checkpoint_leaf_candidates

    for candidate in (name, *attn_checkpoint_key_candidates(name), *checkpoint_leaf_candidates(name)):
        try:
            oracle.get_submodule(candidate)
        except AttributeError:
            continue
        return candidate
    raise AttributeError(f"oracle has no module for canonical path {name!r}")


def test_native_marian_decoder_vocabulary(tmp_path):
    from gptqmodel.models.ports.seq_decoders import MarianConfig, MarianForCausalLM
    from gptqmodel_torch import load_checkpoint

    config = MarianConfig(
        vocab_size=64, decoder_vocab_size=96, d_model=64, decoder_layers=1,
        decoder_attention_heads=4, decoder_ffn_dim=128, max_position_embeddings=32,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1,
    )
    source, packed = tmp_path / "source", tmp_path / "packed"
    MarianForCausalLM(config).half().save(source)
    _worker("convert", source, "cpu", packed)
    model = load_checkpoint(packed, dtype=torch.float32)
    # The native checkpoint stores a decoder-sized target embedding and head.
    assert model(torch.tensor([[2, 84]])).logits.shape == (1, 2, 96)


def test_full_encoder_decoder_checkpoint_rejected():
    from gptqmodel_torch.bart import StandaloneBart

    with pytest.raises(ValueError, match="BartForCausalLM"):
        StandaloneBart({"model_type": "bart", "architectures": ["BartForConditionalGeneration"]})


if __name__ == "__main__":
    mode, checkpoint, device, output = sys.argv[1:]
    _conditioned(mode, Path(checkpoint), device, Path(output))
