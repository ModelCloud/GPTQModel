# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare standalone paged Whisper decoding with the packed conditional model."""

import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="module")
def whisper_checkpoint(tmp_path_factory):
    import numpy as np
    from safetensors.torch import save_file
    from transformers import (
        WhisperConfig,
        WhisperFeatureExtractor,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        WhisperTokenizer,
    )

    from tests.test_standalone_llama import _worker

    root = tmp_path_factory.mktemp("whisper")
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
        suppress_tokens=[],
        begin_suppress_tokens=[],
    )
    torch.manual_seed(320)
    model = WhisperForConditionalGeneration(cfg).half().eval()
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
        features = processor(audio=samples, sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
        save_file({key: value.contiguous() for key, value in features.items()}, root / f"source{i}.safetensors")
    _worker("convert", source, "cpu", root / "packed")
    return root


@torch.inference_mode()
def _run(mode, root, device):
    from safetensors.torch import load_file, save_file

    if mode == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint

        model = load_checkpoint(root / "packed", device=device, dtype=torch.float16)
    else:
        from gptqmodel import BACKEND, GPTQModel
        from gptqmodel.nn_modules.qlinear import BaseQuantLinear

        model = GPTQModel.load(
            str(root / "packed"),
            backend=BACKEND.TORCH,
            device=device,
            dtype=torch.float16,
            attn_implementation="eager",
        ).model.eval()
        assert type(model).__name__ == "WhisperForConditionalGeneration"
        assert sum(isinstance(layer, BaseQuantLinear) for layer in model.modules()) == 12
    torch.set_num_threads(1)
    sources = [load_file(root / f"source{i}.safetensors", device=device) for i in range(2)]
    prefix = [1, 8, 9]
    result = {}
    for i, source in enumerate(sources):
        source["input_features"] = source["input_features"].half()
        ids = torch.tensor([prefix], device=device)
        encoded = model.model.encoder(**source)
        result[f"encoder{i}"] = encoded.last_hidden_state.float()
        out = model(decoder_input_ids=ids, encoder_outputs=encoded, use_cache=True)
        result[f"prompt{i}"] = out.logits.float()
        tokens = []
        for step in range(4):
            token = out.logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(token.item())
            if mode == "standalone":
                out = model(decoder_input_ids=token, cache=out.cache, use_cache=True)
            else:
                ids = torch.cat((ids, token), dim=-1)
                out = model(decoder_input_ids=ids, encoder_outputs=encoded, use_cache=False)
            result[f"next{i}_{step}"] = out.logits[:, -1].float()
        result[f"greedy{i}"] = torch.tensor(tokens)
    assert not torch.equal(result["prompt0"], result["prompt1"])
    if mode == "standalone":
        calls = Counter()

        def counter(name):
            def record(*args):
                calls[name] += 1

            return record

        model.get_encoder().register_forward_hook(counter("encoder"))
        for index, layer in enumerate(model.decoder.layers):
            layer.encoder_attn.k_proj.register_forward_hook(counter(index))
        engine = model.continuous_dispatch(page_size=2, max_batch_size=2)
        tokens = {0: [], 1: []}
        engine.submit(0, prefix, processor_inputs=sources[0], max_new_tokens=4)
        for _ in range(10):
            for i, token, done in engine.step():
                tokens[i].append(token)
                if i == 0 and len(tokens[0]) == 1:
                    engine.submit(1, prefix, processor_inputs=sources[1], max_new_tokens=4)
                    sources[1]["input_features"].zero_()
        assert calls == {"encoder": 2, 0: 2, 1: 2}
        for i, values in tokens.items():
            assert values == result[f"greedy{i}"].tolist()
    save_file({k: v.cpu().contiguous() for k, v in result.items()}, root / f"{mode}_{device}.safetensors")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_whisper_conditioned_decode(whisper_checkpoint, device):
    from safetensors.torch import load_file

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
def test_whisper_independent_dense_oracle(whisper_checkpoint):
    from safetensors.torch import load_file
    from transformers import WhisperForConditionalGeneration

    from gptqmodel_torch import load_checkpoint

    root = whisper_checkpoint
    standalone = load_checkpoint(root / "packed", dtype=torch.float32)
    reference = WhisperForConditionalGeneration.from_pretrained(
        root / "source", dtype=torch.float32, attn_implementation="eager"
    ).eval()
    for name, layer in standalone.named_modules():
        if hasattr(layer, "qweight"):
            weight = layer(torch.eye(layer.in_features)).T
            if layer.bias is not None:
                weight = weight - layer.bias[:, None]
            reference.get_submodule(name).weight.copy_(weight)
    features = load_file(root / "source0.safetensors")
    ids = torch.tensor([[1, 8, 9]])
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


if __name__ == "__main__":
    _run(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
