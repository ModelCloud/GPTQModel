# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare standalone paged Whisper decoding with the packed conditional model."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


def _make_checkpoint(tmp_path_factory, causal):
    import numpy as np
    from safetensors.torch import save_file
    from transformers import (
        WhisperConfig,
        WhisperFeatureExtractor,
        WhisperForCausalLM,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        WhisperTokenizer,
    )

    from tests.test_standalone_llama import _worker

    root = tmp_path_factory.mktemp("whisper-causal" if causal else "whisper")
    source = root / "source"
    cfg = WhisperConfig(
        d_model=64,
        num_mel_bins=16,
        vocab_size=64,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        max_source_positions=50,
        max_target_positions=32,
        pad_token_id=0,
        bos_token_id=1,
        decoder_start_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=not causal,
        suppress_tokens=[],
        begin_suppress_tokens=[],
    )
    torch.manual_seed(320)
    model = WhisperForConditionalGeneration(cfg).half().eval()
    acoustic_encoder = model.model.encoder
    if causal:
        model = WhisperForCausalLM(cfg).half().eval()
    model.save_pretrained(source, max_shard_size="100KB")
    vocab = {"<|pad|>": 0, "<|startoftranscript|>": 1, "<|endoftext|>": 2, **{chr(i + 62): i for i in range(3, 64)}}
    tokenizer = WhisperTokenizer(
        vocab=vocab, merges=[], bos_token="<|startoftranscript|>", unk_token="<|endoftext|>", pad_token="<|pad|>"
    )
    processor = WhisperProcessor(
        WhisperFeatureExtractor(feature_size=16, sampling_rate=16000, hop_length=160, chunk_length=1), tokenizer
    )
    processor.save_pretrained(source)
    for i, frequency in enumerate((370, 1230)):
        samples = np.sin(np.arange(9000 + i * 1300, dtype=np.float32) * 2 * np.pi * frequency / 16000)
        if not causal:
            save_file({"pcm": torch.from_numpy(samples)}, root / f"pcm{i}.safetensors")
        features = processor(audio=samples, sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
        if causal:
            with torch.inference_mode():
                states = acoustic_encoder(features.input_features.half()).last_hidden_state
            features = {"encoder_outputs": states}
        save_file({key: value.contiguous() for key, value in features.items()}, root / f"source{i}.safetensors")
    _worker("convert", source, "cpu", root / "packed")
    return root


@pytest.fixture(scope="module")
def whisper_checkpoint(tmp_path_factory):
    return _make_checkpoint(tmp_path_factory, causal=False)


@pytest.fixture(scope="module")
def whisper_causal_checkpoint(tmp_path_factory):
    return _make_checkpoint(tmp_path_factory, causal=True)


@torch.inference_mode()
def _run(mode, root, device):
    from safetensors.torch import load_file, save_file

    architecture = json.loads((root / "packed" / "config.json").read_text())["architectures"][0]
    causal = architecture == "WhisperForCausalLM"
    if mode == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint

        model = load_checkpoint(root / "packed", device=device, dtype=torch.float16)
    else:
        from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
        from gptqmodel.nn_modules.qlinear import BaseQuantLinear

        model = GPTQModel.load(
            str(root / "packed"),
            backend=BACKEND.TORCH,
            placement=PlacementConfig(device=device),
            dtypes=DtypeConfig(compute=torch.float16),
            attn=EagerAttn(),
        ).model.eval()
        assert type(model).__name__ == architecture
        assert sum(isinstance(layer, BaseQuantLinear) for layer in model.modules()) == 12
    torch.set_num_threads(1)
    sources = [load_file(root / f"source{i}.safetensors", device=device) for i in range(2)]
    if mode == "standalone" and not causal:
        from gptqmodel_torch.whisper_audio import WhisperWaveformProcessor

        processor = WhisperWaveformProcessor.load(src=root / "packed")
        for i, reference in enumerate(sources):
            pcm = load_file(root / f"pcm{i}.safetensors", device=device)["pcm"]
            source = processor(pcm, sampling_rate=16000)
            torch.testing.assert_close(source["input_features"], reference["input_features"], atol=3e-5, rtol=2e-5)
            torch.testing.assert_close(source["attention_mask"], reference["attention_mask"])
            sources[i] = source
    if causal:
        sources = [None, *({"encoder_outputs": (p["encoder_outputs"],)} for p in sources), None]
    prompts = [[1, 8, 9] for _ in sources]
    if causal:
        prompts[-1] = [1, 11]
    tokens_field = "input_ids" if causal else "decoder_input_ids"
    result = {}
    for i, source in enumerate(sources):
        ids = torch.tensor([prompts[i]], device=device)
        if causal:
            encoder = source or {}
        else:
            source["input_features"] = source["input_features"].half()
            encoded = model.model.encoder(**source)
            result[f"encoder{i}"] = encoded.last_hidden_state.float()
            encoder = {"encoder_outputs": encoded}
        out = model(**{tokens_field: ids}, **encoder, use_cache=True)
        result[f"prompt{i}"] = out.logits.float()
        tokens = []
        for step in range(4):
            token = out.logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(token.item())
            if mode == "standalone":
                out = model(**{tokens_field: token}, **(encoder if causal else {}), cache=out.cache, use_cache=True)
            else:
                ids = torch.cat((ids, token), dim=-1)
                out = model(**{tokens_field: ids}, **encoder, use_cache=False)
            result[f"next{i}_{step}"] = out.logits[:, -1].float()
        result[f"greedy{i}"] = torch.tensor(tokens)
    assert not torch.equal(result["prompt0"], result["prompt1"])
    if causal:
        assert not torch.equal(result["prompt1"], result["prompt2"])
    if mode == "standalone":
        calls = Counter()

        def counter(name):
            def record(*args):
                calls[name] += 1

            return record

        if not causal:
            model.get_encoder().register_forward_hook(counter("encoder"))
        for index, layer in enumerate(model.decoder.layers):
            layer.cross_attn.k.register_forward_hook(counter(index))
        engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=len(sources)))
        tokens = {i: [] for i in range(len(sources))}
        engine.submit(0, prompts[0], processor_inputs=sources[0], max_new_tokens=4)
        for _ in range(10):
            for i, token, done in engine.step():
                tokens[i].append(token)
                if i == 0 and len(tokens[0]) == 1:
                    for j in range(1, len(sources)):
                        engine.submit(j, prompts[j], processor_inputs=sources[j], max_new_tokens=4)
                        if sources[j]:
                            tensor = sources[j]["encoder_outputs"][0] if causal else sources[j]["input_features"]
                            tensor.zero_()
        expected_calls = {0: 2, 1: 2}
        if not causal:
            expected_calls["encoder"] = 2
        assert calls == expected_calls
        for i, values in tokens.items():
            assert values == result[f"greedy{i}"].tolist()
    save_file({k: v.cpu().contiguous() for k, v in result.items()}, root / f"{mode}_{device}.safetensors")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@pytest.mark.parametrize("fixture", ["whisper_checkpoint", "whisper_causal_checkpoint"])
def test_whisper_conditioned_decode(request, fixture, device):
    from safetensors.torch import load_file

    whisper_checkpoint = request.getfixturevalue(fixture)

    for mode in ("standalone", "reference"):
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_whisper", mode, str(whisper_checkpoint), device],
            check=True,
            timeout=180,
        )
    got, want = [load_file(whisper_checkpoint / f"{m}_{device}.safetensors") for m in ("standalone", "reference")]
    for key in got:
        torch.testing.assert_close(
            got[key],
            want[key],
            atol=0 if key.startswith("greedy") else 0.002,
            rtol=0 if key.startswith("greedy") else 0.004,
        )


@torch.inference_mode()
@pytest.mark.parametrize("fixture", ["whisper_checkpoint", "whisper_causal_checkpoint"])
def test_whisper_independent_dense_oracle(request, fixture):
    from safetensors.torch import load_file
    from transformers import WhisperForCausalLM, WhisperForConditionalGeneration

    from gptqmodel_torch import load_checkpoint

    causal = fixture == "whisper_causal_checkpoint"
    root = request.getfixturevalue(fixture)
    standalone = load_checkpoint(root / "packed", dtype=torch.float32)
    cls = WhisperForCausalLM if causal else WhisperForConditionalGeneration
    # Use the same attention backend for fully masked padding queries: eager
    # and SDPA assign different weights when a row has no visible key.
    reference = cls.from_pretrained(
        root / "source", dtype=torch.float32, attn_implementation="sdpa" if causal else "eager"
    ).eval()
    for name, layer in standalone.named_modules():
        if hasattr(layer, "qweight"):
            weight = layer(torch.eye(layer.in_features)).T
            if layer.bias is not None:
                weight = weight - layer.bias[:, None]
            reference_name = name.replace(".cross_attn.", ".encoder_attn.").replace(
                ".cross_attn_layer_norm.", ".encoder_attn_layer_norm."
            )
            for canonical, published in ((".up", ".fc1"), (".down", ".fc2")):
                if reference_name.endswith(canonical):
                    reference_name = reference_name[: -len(canonical)] + published
                else:
                    reference_name = reference_name.replace(canonical + ".", published + ".")
            for leaf in ("q", "k", "v", "out"):
                if reference_name.endswith(f".{leaf}"):
                    reference_name = reference_name[: -len(leaf)] + f"{leaf}_proj"
                else:
                    reference_name = reference_name.replace(f".{leaf}.", f".{leaf}_proj.")
            reference.get_submodule(reference_name).weight.copy_(weight)
    features = load_file(root / "source0.safetensors")
    ids = torch.tensor([[1, 8, 9]])
    if causal:
        embeddings = standalone.decoder.token_embedding(ids)
        positions = torch.tensor([[0, 0, 1]])
        mask = torch.tensor([[0, 1, 1]])
        for source in ({}, {"encoder_outputs": (features["encoder_outputs"].float(),)}):
            for tokens in ({"input_ids": ids}, {"inputs_embeds": embeddings}):
                kwargs = {**tokens, **source, "position_ids": positions, "attention_mask": mask}
                expected = reference(**kwargs, use_cache=False).logits
                torch.testing.assert_close(standalone(**kwargs).logits, expected, atol=3e-6, rtol=2e-5)
        return
    expected = reference(**features, decoder_input_ids=ids).logits
    torch.testing.assert_close(standalone(**features, decoder_input_ids=ids).logits, expected, atol=3e-6, rtol=2e-5)
    encoded = standalone.get_encoder()(**features)
    mask = torch.tensor([[0, 1, 1]])
    masked = reference(
        **features, decoder_input_ids=ids, decoder_attention_mask=mask, decoder_position_ids=torch.tensor([[0, 0, 1]])
    ).logits
    expected_token = masked[:, -1].argmax().item()
    dispatch = standalone.continuous_dispatch()
    with pytest.raises(ValueError, match="requires source"):
        dispatch.submit(1, ids[0].tolist(), max_new_tokens=1)
    dispatch.submit(
        1,
        ids[0].tolist(),
        processor_inputs={"encoder_outputs": encoded, "decoder_attention_mask": mask},
        max_new_tokens=1,
    )
    encoded.last_hidden_state.fill_(torch.nan)
    assert dispatch.step() == [(1, expected_token, True)]


def test_whisper_checkpoint_heads():
    from gptqmodel_torch.llama import decoder_class
    from gptqmodel_torch.whisper import StandaloneWhisperCausal

    assert (
        decoder_class({"model_type": "whisper", "is_decoder": True, "is_encoder_decoder": False})
        is StandaloneWhisperCausal
    )
    with pytest.raises(ValueError, match="WhisperForCausalLM"):
        decoder_class({"model_type": "whisper", "architectures": ["WhisperForAudioClassification"]})


if __name__ == "__main__":
    _run(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
