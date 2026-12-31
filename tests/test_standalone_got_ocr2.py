# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checks for GOT-OCR2 projection ownership, vision geometry and cached generation."""

import hashlib
import json
from collections import defaultdict

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_beam import unpack_weights
from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module", params=("gemm", "gptq_v2"))
def got_checkpoint(request, tmp_path_factory):
    from safetensors.torch import save_file
    from transformers import GotOcr2Config, GotOcr2ForConditionalGeneration

    from gptqmodel_torch.checkpoint import checkpoint_tensors, runtime_checkpoint_key_map
    from gptqmodel_torch.got_ocr2 import StandaloneGotOcr2

    source = tmp_path_factory.mktemp("got-ocr2")
    config = GotOcr2Config(
        image_token_index=63, image_seq_length=576, tie_word_embeddings=True,
        text_config={
            "model_type": "qwen2", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 64, "tie_word_embeddings": True,
        },
        vision_config={
            "hidden_size": 32, "output_channels": 8, "num_hidden_layers": 2, "num_attention_heads": 4,
            "image_size": 28, "patch_size": 4, "window_size": 3, "global_attn_indexes": [1], "mlp_dim": 64,
        },
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(587)
        reference = GotOcr2ForConditionalGeneration(config).eval()
        for name, weights in reference.named_parameters():
            if name.endswith(("attn.rel_pos_h", "attn.rel_pos_w", "pos_embed")):
                weights.normal_(std=0.15)
            elif name.startswith(("model.vision_tower", "model.multi_modal_projector")) and weights.ndim >= 2:
                weights.normal_(std=0.1)

    def published_key(key):
        return key.removeprefix("model.").replace("language_model.", "language_model.model.", 1)

    source_weights = {
        published_key(name): value
        for name, value in reference.state_dict().items() if name != "lm_head.weight"
    }
    payload = config.to_dict() | {
        "architectures": ["GotOcr2ForConditionalGeneration"], "auto_map": {"AutoModel": "missing.Model"},
    }
    (source / "config.json").write_text(json.dumps(payload))
    save_file(source_weights, source / "model.safetensors")
    packed = source / "packed"
    _worker("convert" if request.param == "gemm" else "convert_gptq_v2", source, "cpu", packed)
    tensors = dict(checkpoint_tensors(packed))
    with torch.device("meta"):
        runtime = StandaloneGotOcr2(json.loads((packed / "config.json").read_text()))
    names = runtime_checkpoint_key_map(runtime, reference.state_dict())
    expected_keys = {
        names[f"model.language_model.layers.{layer}.{key}.weight"].removesuffix(".weight") + ".qweight" for layer in range(2)
        for key in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    }
    assert {name for name in tensors if name.endswith(".qweight")} == expected_keys
    for name, values in reference.state_dict().items():
        if name != "lm_head.weight" and names[name].removesuffix(".weight") + ".qweight" not in expected_keys:
            assert torch.equal(values, tensors[names[name]]), name
    dense_weights = unpack_weights(tensors, request.param, 32, torch.float32)
    dense_weights[names["lm_head.weight"]] = dense_weights[names["model.language_model.embed_tokens.weight"]]
    assert set(dense_weights) == set(names.values())
    reference.load_state_dict({name: dense_weights[key] for name, key in names.items()}, strict=True)
    return packed, reference


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required",
))])
@torch.inference_mode()
def test_got_projected_image_and_private_cached_requests(got_checkpoint, device, monkeypatch):
    from gptqmodel_torch import load_checkpoint, vision_windows

    checkpoint, reference = got_checkpoint
    control = reference.to(device)
    model = load_checkpoint(checkpoint, device=device)
    # Force the small fixture through the same score tiling as the release.
    monkeypatch.setattr(vision_windows, "_ATTN_SCORE_ELEMENTS", 2048)
    assert model.get_input_embeddings().weight is model.lm_head.weight
    assert model.tokens_per_image == 4
    rng = torch.Generator().manual_seed(66)
    images = torch.randn(2, 3, 28, 28, generator=rng).to(device)
    ids = torch.tensor([[3, 63, 63, 63, 63, 5, 9, 13]], device=device)
    assert model.get_image_features(images).shape == (2, 4, 32)
    with pytest.raises(ValueError, match="complete placeholder group"):
        model(ids[:, :3].expand(2, -1), pixel_values=images[:1])
    with pytest.raises(ValueError, match="pixel_values"):
        model(ids, pixel_values=images[:1, :, :, :-4])
    direct = [model(ids, pixel_values=image).logits[:, -1] for image in images.split(1)]
    assert not torch.equal(*direct)
    torch.testing.assert_close(
        model(ids.expand(2, -1), pixel_values=images).logits[:, -1], torch.cat(direct), atol=2e-5, rtol=2e-5,
    )
    valid = torch.ones_like(ids)
    supplied = model(ids, pixel_values=images[:1], attention_mask=valid).logits[:, -1]
    torch.testing.assert_close(supplied, direct[0], atol=0, rtol=0)
    valid[:, 0] = 0
    padded = model(ids, pixel_values=images[:1], attention_mask=valid).logits[:, -1]
    expected_padding = control(ids, pixel_values=images[:1], attention_mask=valid, use_cache=False).logits[:, -1]
    assert not torch.equal(supplied, padded)
    torch.testing.assert_close(padded, expected_padding, atol=2e-5, rtol=2e-5)
    expected_rows = {}

    for index, image in enumerate(images.split(1)):
        expected_features = control.get_image_features(image).pooler_output
        torch.testing.assert_close(model.get_image_features(image), expected_features, atol=2e-5, rtol=2e-5)
        expected = control(ids, pixel_values=image, use_cache=False).logits
        prefill = model(ids[:, :-2], pixel_values=image, use_cache=True)
        tail = model(ids[:, -2:], cache=prefill.cache, use_cache=True)
        torch.testing.assert_close(prefill.logits, expected[:, :-2], atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(tail.logits, expected[:, -2:], atol=2e-5, rtol=2e-5)

        expected_rows[index] = []
        sequence = ids
        for _ in range(3):
            token = control(sequence, pixel_values=image, use_cache=False).logits[:, -1:].argmax(-1)
            expected_rows[index].append(token.item())
            sequence = torch.cat((sequence, token), dim=1)

    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    prompt = ids.flatten().tolist()
    engine.submit("text", prompt, max_new_tokens=1)
    text_events = [event for _ in prompt for event in engine.step()]
    assert len(text_events) == 1 and text_events[0][2]
    text_pages = tuple(engine._prefix.values())
    assert text_pages
    for index, image in enumerate(images.split(1)):
        engine.submit(index, prompt, processor_inputs={"pixel_values": image}, max_new_tokens=3)
    images.zero_()
    events = engine.step()
    first, second = engine._active[0], engine._active[1]
    assert all(left is not right for left, right in zip(first.pages, second.pages, strict=True))
    assert all(all(page is not text for text in text_pages) for req in (first, second) for page in req.pages)
    events += engine.step() + engine.step()
    actual = defaultdict(list)
    for key, token, _ in events:
        actual[key].append(token)
    assert dict(actual) == expected_rows


def test_released_got_ocr2_tensor_inventory():
    from transformers import GotOcr2Config, GotOcr2ForConditionalGeneration

    from gptqmodel_torch.checkpoint import _source_shapes, runtime_checkpoint_key_map
    from gptqmodel_torch.got_ocr2 import StandaloneGotOcr2

    config = {
        "model_type": "got_ocr2", "image_seq_length": 576,
        "vision_config": {"model_type": ""},
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
    }
    with torch.device("meta"):
        model = StandaloneGotOcr2(config)
        reference = GotOcr2ForConditionalGeneration(GotOcr2Config())
    shapes, packed = _source_shapes(model)
    assert (model.tokens_per_image, len(shapes), len(packed)) == (256, 472, 168)
    released = {name: tuple(tensor.shape) for name, tensor in reference.state_dict().items()}
    names = runtime_checkpoint_key_map(model, released)
    assert {names[name]: shape for name, shape in released.items()} == shapes
    digest = hashlib.sha256(json.dumps(released, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "98319eb524fa8c5a76c4aa25dceee7a260d53b13038ab610b69a765cb8f19c1b"
