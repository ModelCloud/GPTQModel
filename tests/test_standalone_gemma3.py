# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 3 local/global rotary and per-head normalization parity."""


import pytest
import torch
from safetensors.torch import load_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker, assert_greedy_decoding


@pytest.fixture(scope="module")
def gemma3_text_checkpoint(tmp_path_factory):
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    from tests.test_llama_local_port import save_tokenizer

    config = Gemma3TextConfig(
        vocab_size=96,
        hidden_size=96,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=3,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
        rope_parameters={
            "full_attention": {"rope_type": "linear", "rope_theta": 1000000.0, "factor": 3.0},
            "sliding_attention": {"rope_type": "default", "rope_theta": 137.0},
        },
        query_pre_attn_scalar=13,
        tie_word_embeddings=False,
    )
    root = tmp_path_factory.mktemp("gemma3_text")
    torch.manual_seed(781)
    model = Gemma3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name.endswith("norm.weight"):
                value.uniform_(-0.15, 0.2)
    source, packed = root / "source", root / "packed"
    model.save_pretrained(source, max_shard_size="64KB")
    save_tokenizer(source)
    _worker("convert_gptq_v2", source, "cpu", packed)
    return packed


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_gemma3_text_blocked_quantized_generation(gemma3_text_checkpoint, tmp_path, device):
    expected, actual = tmp_path / "production", tmp_path / "standalone"
    _worker("reference", gemma3_text_checkpoint, device, expected)
    _worker("standalone", gemma3_text_checkpoint, device, actual)
    logits = load_file(expected.with_suffix(".safetensors"))["logits"]
    for output in load_file(actual.with_suffix(".safetensors")).values():
        torch.testing.assert_close(output, logits, atol=2e-3, rtol=2e-3)
    assert_greedy_decoding(actual, expected, atol=2e-3, rtol=2e-3)


@pytest.fixture(scope="module")
def gemma3_vision_checkpoint(tmp_path_factory):
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig, SiglipVisionConfig

    from tests.test_llama_local_port import save_tokenizer

    text = Gemma3TextConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=3,
        layer_types=["sliding_attention", "full_attention"],
        tie_word_embeddings=False,
    )
    vision = SiglipVisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, image_size=16, patch_size=4
    )
    config = Gemma3Config(
        text_config=text, vision_config=vision, image_token_index=103, mm_tokens_per_image=4, tie_word_embeddings=False
    )
    torch.manual_seed(913)
    model = Gemma3ForConditionalGeneration(config).half().eval()
    with torch.no_grad():
        model.model.multi_modal_projector.mm_input_projection_weight.normal_(std=0.125)
    root = tmp_path_factory.mktemp("gemma3_images")
    model.save_pretrained(root / "source", max_shard_size="64KB")
    save_tokenizer(root / "source")
    _worker("convert", root / "source", "cpu", root / "packed")
    return root / "packed"


@torch.inference_mode()
def _image_worker(mode, packed, device, output):
    from safetensors.torch import save_file

    if mode == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint

        model = load_checkpoint(packed, device=device, dtype=torch.float16)
        dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    else:
        from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig

        model = GPTQModel.load(
            str(packed), placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), backend=BACKEND.TORCH, attn=EagerAttn()
        ).model.eval()
    ids = torch.tensor([[2, 103, 103, 103, 103, 7, 9]], device=device)
    types = ids.eq(103).long()
    results = {}
    torch.manual_seed(271)
    for i in range(2):
        pixels = torch.randn(1, 3, 16, 16).to(device=device, dtype=torch.float16)
        if mode == "standalone":
            features = model.get_image_features(pixels)
            dispatch.submit(
                str(i),
                ids.flatten().tolist(),
                max_new_tokens=3,
                processor_inputs={"pixel_values": pixels, "token_type_ids": types},
            )
        else:
            features = model.model.get_image_features(pixels).pooler_output
        results[f"vision{i}"] = features.cpu().float()
        generated = []
        prompt, labels = ids, types
        for step in range(3):
            logits = model(prompt, pixel_values=pixels, token_type_ids=labels, use_cache=False).logits
            if step == 0:
                results[f"prefill{i}"] = logits.cpu().float()
            token = logits[:, -1].argmax(-1, keepdim=True)
            generated.append(token.item())
            prompt = torch.cat((prompt, token), dim=1)
            labels = torch.cat((labels, torch.zeros_like(token)), dim=1)
        if mode == "production":
            sequence = model.generate(
                input_ids=ids,
                pixel_values=pixels,
                token_type_ids=types,
                max_new_tokens=3,
                do_sample=False,
                eos_token_id=None,
            )
            assert sequence[0, ids.size(1) :].tolist() == generated
        results[f"greedy{i}"] = torch.tensor(generated)
    if mode == "standalone":
        generated = [[], []]
        for _ in range(10):
            for key, token, _ in dispatch.step():
                generated[int(key)].append(token)
        for i, tokens in enumerate(generated):
            assert tokens == results[f"greedy{i}"].tolist()
    save_file(results, output)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_gemma3_vision_blocked_images(gemma3_vision_checkpoint, tmp_path, device):
    import subprocess
    import sys
    from pathlib import Path

    outputs = []
    for mode in ("standalone", "production"):
        path = tmp_path / (mode + ".safetensors")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tests.test_standalone_gemma3",
                mode,
                str(gemma3_vision_checkpoint),
                device,
                str(path),
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            timeout=180,
        )
        outputs.append(load_file(path))
    for name, expected in outputs[1].items():
        torch.testing.assert_close(outputs[0][name], expected, atol=3e-3, rtol=3e-3)
    assert not torch.equal(outputs[1]["prefill0"][:, -1], outputs[1]["prefill1"][:, -1])


if __name__ == "__main__":
    import sys

    _image_worker(*sys.argv[1:])
