# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare packed audio-conditioned generation on real waveform processor outputs."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


@torch.inference_mode()
def _worker(mode, root, device):
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(1)
    if mode == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint
        from gptqmodel_torch.checkpoint import quantize_checkpoint

        quantize_checkpoint(root / "source", root / "packed", group_size=16)
        model = load_checkpoint(root / "packed", device=device, dtype=torch.float16)
    else:
        from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig

        model = GPTQModel.load(
            str(root / "packed"),
            backend=BACKEND.TORCH,
            placement=PlacementConfig(device=device),
            dtypes=DtypeConfig(compute=torch.float16),
            attn=EagerAttn(),
        ).model.eval()

    requests = [load_file(root / f"prompt{i}.safetensors", device=device) for i in (0, 1)]
    results = {}
    for i, inputs in enumerate(requests):
        inputs["input_features"] = inputs["input_features"].half()
        output = model(**inputs, use_cache=True)
        results[f"prefill{i}"] = output.logits.float()
        results[f"decode{i}"] = model(
            input_ids=torch.tensor([[6]], device=device), cache=output.cache, use_cache=True
        ).logits.float()
    assert (results["prefill0"][:, -1] - results["prefill1"][:, -1]).abs().max() > 1e-4
    legacy = dict(requests[0])
    ids = legacy["input_ids"]
    select = ~((ids[0, 1:] == 4) & (ids[0, :-1] == 4))
    select = torch.cat([select.new_ones(1), select])
    legacy["input_ids"] = ids[:, select]
    legacy["attention_mask"] = legacy["attention_mask"][:, select]
    results["legacy"] = model(**legacy).logits.float()
    torch.testing.assert_close(results["legacy"], results["prefill0"])
    pair = {
        "input_ids": legacy["input_ids"].expand(2, -1),
        "attention_mask": legacy["attention_mask"].expand(2, -1),
        "input_features": torch.cat([request["input_features"] for request in requests]),
        "feature_attention_mask": torch.cat([request["feature_attention_mask"] for request in requests]),
    }
    batched = model(**pair)
    results["merged_mask"] = batched.attention_mask
    results["merged_logits"] = batched.logits[batched.attention_mask.bool()].float()
    if mode == "standalone":
        engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=3, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        events = {0: [], 1: []}
        for i, inputs in enumerate((legacy, requests[1])):
            engine.submit(i, inputs["input_ids"][0].tolist(), processor_inputs=inputs, max_new_tokens=3)
            for key, token, _ in engine.step():
                events[key].append(token)
        while len(events[1]) < 3:
            for key, token, _ in engine.step():
                events[key].append(token)
        results["tokens"] = torch.tensor([events[0], events[1]])
    else:
        results["tokens"] = torch.cat(
            [
                model.generate(**inputs, do_sample=False, max_new_tokens=3, eos_token_id=None)[:, -3:]
                for inputs in requests
            ]
        )
    save_file({k: v.cpu().contiguous() for k, v in results.items()}, root / f"{mode}.safetensors")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_processor_audio_packed_parity(tmp_path, device):
    import numpy as np
    from safetensors.torch import load_file, save_file
    from transformers import Qwen2AudioProcessor as ReferenceProcessor

    from tests.test_qwen2_audio_support import _build_tiny_fixture, _synthetic_audio

    source = _build_tiny_fixture(tmp_path / "source")
    source.config.tie_word_embeddings = device == "cpu"
    source.config.pad_token_id = 0
    source.config.save_pretrained(tmp_path / "source")
    processor = ReferenceProcessor.from_pretrained(tmp_path / "source")
    audio = _synthetic_audio()
    for i, wave in enumerate((audio, np.cos(np.arange(5200, dtype=np.float32) * 0.3))):
        inputs = processor(text=["tok5 <|AUDIO|> tok10"], audio=[wave], sampling_rate=16000, return_tensors="pt")
        save_file(
            {
                k: inputs[k].contiguous()
                for k in ("input_ids", "input_features", "feature_attention_mask", "attention_mask")
            },
            tmp_path / f"prompt{i}.safetensors",
        )
    for mode in ("standalone", "reference"):
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_qwen2_audio", mode, str(tmp_path), device],
            check=True,
            timeout=180,
        )
    got = load_file(tmp_path / "standalone.safetensors")
    want = load_file(tmp_path / "reference.safetensors")
    for key in got:
        torch.testing.assert_close(
            got[key], want[key], atol=0 if key == "tokens" else 0.002, rtol=0 if key == "tokens" else 0.004
        )


@torch.inference_mode()
def test_audio_prefill_accepts_zero_and_one_audio_slots(tmp_path):
    from transformers import Qwen2AudioProcessor as ReferenceProcessor

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint
    from tests.test_qwen2_audio_support import AUDIO_TOKEN, AUDIO_TOKEN_ID, _build_tiny_fixture

    source = tmp_path / "source"
    _build_tiny_fixture(source)
    prepare = ReferenceProcessor.from_pretrained(source)
    model = load_checkpoint(quantize_checkpoint(source, tmp_path / "packed", group_size=16), dtype=torch.float32)
    cases = ((320, f"tok5 {AUDIO_TOKEN} tok10", 0), (321, AUDIO_TOKEN, 1))
    requests = []
    direct_tokens = {}
    for index, (samples, prompt, token_count) in enumerate(cases):
        wave = torch.linspace(-0.5, 0.5, samples).numpy()
        row = dict(prepare(text=prompt, audio=[wave], sampling_rate=16000, return_tensors="pt"))
        assert row["input_ids"].eq(AUDIO_TOKEN_ID).sum() == token_count
        logits = model(**row, use_cache=True)
        text_logits = model(row["input_ids"]).logits
        assert torch.equal(logits.logits, text_logits) == (token_count == 0)
        next_id = logits.logits[:, -1:].argmax(-1)
        expected = model(next_id, cache=logits.cache, use_cache=True)
        cached = model(**row, use_cache=True).cache
        with_audio = model(
            next_id, cache=cached, use_cache=True,
            input_features=row["input_features"], feature_attention_mask=row["feature_attention_mask"],
        )
        torch.testing.assert_close(with_audio.logits, expected.logits, atol=0, rtol=0)
        direct_tokens[index] = [next_id.item(), expected.logits[:, -1].argmax(-1).item()]
        requests.append(row)
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    served = {index: [] for index in range(len(requests))}
    for index, row in enumerate(requests):
        engine.submit(index, row["input_ids"][0].tolist(), processor_inputs=row, max_new_tokens=2)
        for request, token, _ in engine.step():
            served[request].append(token)
    for request, token, _ in engine.step():
        served[request].append(token)
    assert served == direct_tokens


def test_qwen2_audio_raw_pcm_matches_reference_after_conversion(tmp_path):
    from transformers import Qwen2AudioProcessor as ReferenceProcessor

    from gptqmodel_torch.checkpoint import quantize_checkpoint
    from gptqmodel_torch.qwen2_audio import Qwen2AudioProcessor
    from tests.test_qwen2_audio_support import AUDIO_TOKEN, _build_tiny_fixture

    source = tmp_path / "source"
    _build_tiny_fixture(source)
    reference = ReferenceProcessor.from_pretrained(source)
    packed = quantize_checkpoint(source, tmp_path / "packed", group_size=16)
    prepare = Qwen2AudioProcessor.load(src=packed)
    short = torch.arange(320, dtype=torch.int16) * 7
    long = torch.arange(34000).float().div(31).cos()
    prompt = f"tok5 {AUDIO_TOKEN} tok10 {AUDIO_TOKEN} tok13"
    expected = reference(
        text=prompt, audio=[short.float().div(32768).numpy(), long.numpy()], sampling_rate=16000, return_tensors="pt",
    )
    actual = prepare(prompt, audio=[short, long], sampling_rate=16000)
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        torch.testing.assert_close(value, expected[key], atol=0, rtol=0)
    assert actual["feature_attention_mask"].sum(-1).tolist() == [2, 200]
    assert prepare("tok5", add_special_tokens=False)["input_ids"].tolist() == [[10]]
    with pytest.raises(ValueError, match="one recording per"):
        prepare(prompt, audio=short, sampling_rate=16000)


if __name__ == "__main__":
    _worker(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
