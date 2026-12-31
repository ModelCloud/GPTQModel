# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Black-box replay and integration tests for the Kimi-VL A3B port."""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from gptqmodel import OffloadConfig


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "cleanroom" / "kimi_vl"


def _persistent_work_root():
    root = os.environ.get("CLEANROOM_TEST_OUTPUT")
    if not root:
        raise RuntimeError("CLEANROOM_TEST_OUTPUT must name a persistent test output directory")
    root = Path(root).resolve()
    forbidden = (Path("/tmp"), Path("/dev/shm"), Path("/fast/tmp"))
    if any(root == base or base in root.parents for base in forbidden):
        raise RuntimeError(f"CLEANROOM_TEST_OUTPUT must not be under a forbidden temporary root: {root}")
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture
def work_root():
    root = _persistent_work_root() / f"kimi-vl-{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _fixture_tensors(name):
    return load_file(FIXTURE_DIR / name)


def _write_fixture_checkpoint(root: Path, *, auto_map=False, mutate=None, extra=None, drop=None):
    checkpoint = root / "checkpoint"
    checkpoint.mkdir(parents=True)
    config = json.loads((FIXTURE_DIR / "config.json").read_text())
    if auto_map:
        config["auto_map"] = {
            "AutoConfig": "evil_auto.EvilConfig",
            "AutoModel": "evil_auto.EvilModel",
        }
    (checkpoint / "config.json").write_text(json.dumps(config))
    weights = dict(_fixture_tensors("weights.safetensors"))
    if mutate:
        mutate(weights)
    if drop:
        weights.pop(drop)
    if extra:
        weights.update(extra)
    save_file(weights, str(checkpoint / "model.safetensors"))
    return checkpoint


def _release_to_runtime_key(name: str) -> str:
    """Test-owned translation of the frozen released fixture inventory."""
    if name == "language_model.model.embed_tokens.weight":
        return "language_model.model.token_embedding.weight"
    if name == "language_model.model.norm.weight":
        return "language_model.model.norm.weight"
    if name == "language_model.lm_head.weight":
        return "language_model.lm_head.weight"
    if name.startswith("language_model.model.layers."):
        parts = name.split(".")
        layer, tail = parts[3], parts[4:]
        if tail[:2] == ["input_layernorm", "weight"]:
            return name
        if tail[:2] == ["post_attention_layernorm", "weight"]:
            return name.replace(".post_attention_layernorm.", ".post_attn_layernorm.")
        if tail[0] == "self_attn":
            leaf = tail[1]
            leaf = {
                "q_proj": "q",
                "o_proj": "out",
                "kv_a_proj_with_mqa": "wkv_a",
                "kv_b_proj": "wkv_b",
            }.get(leaf, leaf)
            return f"language_model.model.layers.{layer}.self_attn.{leaf}.{'.'.join(tail[2:])}"
        if tail[0] == "mlp":
            rest = tail[1:]
            if rest[0] == "gate":
                return f"language_model.model.layers.{layer}.mlp.router.{'.'.join(rest[1:])}"
            if rest[0] == "gate_proj":
                return f"language_model.model.layers.{layer}.mlp.gate.{'.'.join(rest[1:])}"
            if rest[0] == "up_proj":
                return f"language_model.model.layers.{layer}.mlp.up.{'.'.join(rest[1:])}"
            if rest[0] == "down_proj":
                return f"language_model.model.layers.{layer}.mlp.down.{'.'.join(rest[1:])}"
            if rest[0] in ("experts", "shared_experts"):
                projection = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}[rest[-2]]
                middle = [part for part in rest[1:-2] if part]
                middle_path = ".".join(middle)
                prefix = f"{rest[0]}.{middle_path}" if middle_path else rest[0]
                return (
                    f"language_model.model.layers.{layer}.mlp.{prefix}."
                    f"{projection}.{rest[-1]}"
                )
    if name.startswith("multi_modal_projector."):
        return name.replace("multi_modal_projector.", "modality_projector.", 1)
    if name.startswith("vision_tower."):
        out = name.replace("vision_tower.patch_embed.proj.", "vision_tower.patch_embedding.proj.")
        out = out.replace("vision_tower.patch_embed.pos_emb.", "vision_tower.position_embedding.")
        out = out.replace("vision_tower.encoder.blocks.", "vision_tower.encoder.layers.")
        out = out.replace(".norm0.", ".input_layernorm.")
        out = out.replace(".norm1.", ".post_attn_layernorm.")
        out = out.replace(".wqkv.", ".self_attn.fused_qkv.")
        out = out.replace(".wo.", ".self_attn.out.")
        out = out.replace(".mlp.fc0.", ".mlp.up.")
        out = out.replace(".mlp.fc1.", ".mlp.down.")
        return out
    return name


def _load_fixture_model(checkpoint: Path, dtype=torch.float32):
    from gptqmodel.models.auto import MODEL_MAP

    definition = MODEL_MAP["kimi_vl"]
    model = definition.loader.load(
        str(checkpoint),
        local_files_only=True,
        attn_implementation="eager",
        dtype=dtype,
    )
    return model.eval()


class _StubTokenizer:
    """Tokenize the frozen chat fixture without an unavailable release vocab file."""

    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 163585
        self.pieces = {
            "<|im_system|>": [163594],
            "system": [14062],
            "<|im_middle|>": [163601],
            "You are a helpful assistant": [3900, 554, 261, 13205, 26626],
            "<|im_end|>": [163586],
            "<|im_user|>": [163587],
            "user": [2482],
            "<|media_start|>": [163602],
            "image": [4017],
            "<|media_content|>": [163603],
            "<|media_pad|>": [163605],
            "<|media_end|>": [163604],
            "Describe 月亮!": [48848, 220, 22262, 0],
            "<|im_assistant|>": [163588],
            "assistant": [69702],
        }
        self._keys = sorted(self.pieces, key=len, reverse=True)

    def encode(self, text, add_special_tokens=False, **kwargs):
        result = []
        index = 0
        while index < len(text):
            for key in self._keys:
                if text.startswith(key, index):
                    result.extend(self.pieces[key])
                    index += len(key)
                    break
            else:
                result.append(ord(text[index]) + 1)
                index += 1
        return result

    def decode(self, ids, skip_special_tokens=False, **kwargs):
        return ""


def test_config_defaults_and_fixture_ingress():
    from gptqmodel.models.ports.kimi_vl.configuration_kimi_vl import KimiVLConfig

    config = KimiVLConfig()
    assert config.model_type == "kimi_vl"
    assert config.ignore_index == -100
    assert config.media_placeholder_token_id == 163605
    assert config.pad_token_id == 0
    assert config.vocab_size == 163840
    assert config.tie_word_embeddings is False
    assert config.transformers_version == "4.50.3"
    assert config.text_config.vocab == 163840
    assert config.text_config.layers_hidden == 27
    assert config.text_config.attn_heads == 16
    assert config.text_config.kv_heads == 16
    assert config.text_config.experts == 64
    assert config.text_config.shared_experts == 2
    assert config.text_config.experts_per_token == 6
    assert config.text_config.hidden_size == 2048
    assert config.text_config.intermediate_size == 11264
    assert config.text_config.expert_width == 1408
    assert config.text_config.routed_scale == pytest.approx(2.446)
    assert config.text_config.rope_parameters["rope_theta"] == pytest.approx(800000.0)
    assert config.vision_config.layers_hidden == 27
    assert config.vision_config.attn_heads == 16
    assert config.vision_config.hidden_size == 1152
    assert config.vision_config.intermediate_size == 4304
    assert config.vision_config.init_pos_emb_height == 64
    assert config.vision_config.init_pos_emb_width == 64
    assert tuple(config.vision_config.merge_kernel_size) == (2, 2)
    assert config.vision_config.dtype == torch.bfloat16

    loaded = KimiVLConfig.load(str(FIXTURE_DIR))
    assert loaded.text_config.layers_hidden == 2
    assert loaded.text_config.attn_heads == 4
    assert loaded.text_config.experts == 4
    assert loaded.vision_config.layers_hidden == 2
    assert loaded.vision_config.hidden_size == 32
    assert loaded.vision_config.dtype == torch.float32
    assert loaded.dtype == torch.float32

    nested = KimiVLConfig.from_dict(
        {
            "model_type": "kimi_vl",
            "text_config": loaded.text_config.to_dict(),
            "vision_config": loaded.vision_config.to_dict(),
            "torch_dtype": "float32",
            "auto_map": {"AutoConfig": "evil.EvilConfig"},
        }
    )
    assert nested.text_config.layers_hidden == 2
    assert nested.vision_config.hidden_size == 32
    assert nested.dtype == torch.float32
    assert not hasattr(nested, "auto_map")


def test_image_processor_fixture_and_geometry_contracts():
    from gptqmodel.models.ports.kimi_vl.configuration_kimi_vl import KimiVLConfig
    from gptqmodel.models.ports.kimi_vl.image_processing_kimi_vl import KimiVLImageProcessor

    config = KimiVLConfig.load(str(FIXTURE_DIR))
    loaded = KimiVLImageProcessor.load(src=FIXTURE_DIR, auth="fixture-credential")
    processor = KimiVLImageProcessor.build(config)
    inputs = _fixture_tensors("inputs.safetensors")
    expected = _fixture_tensors("expected.safetensors")
    images = [Image.fromarray(inputs["rgb0"].numpy()), Image.fromarray(inputs["rgb1"].numpy())]
    torch.testing.assert_close(loaded(images=images, return_tensors="pt")["pixel_values"], expected["pixel_values"])
    batch = processor(images=images, return_tensors="pt")
    assert batch["pixel_values"].shape == (12, 3, 14, 14)
    assert batch["image_grid_hws"].tolist() == [[2, 4], [2, 2]]
    torch.testing.assert_close(batch["pixel_values"], expected["pixel_values"], atol=1e-7, rtol=0)

    # Padding to whole 28-pixel blocks changes the patch grid.
    padded = processor(images=[Image.new("RGB", (30, 30), (255, 0, 0))], return_tensors="pt")
    assert padded["image_grid_hws"].tolist() == [[4, 4]]
    # Center cropping to whole patches without padding.
    cropped = processor(images=[Image.new("RGB", (30, 30), (255, 0, 0))], padding=False, return_tensors="pt")
    assert cropped["image_grid_hws"].tolist() == [[2, 2]]

    small = Image.new("RGB", (7, 9), (255, 0, 0))
    assert processor(images=small, return_tensors="pt")["image_grid_hws"].tolist() == [[2, 2]]
    with pytest.raises(ValueError, match="smaller than one patch"):
        processor(images=small, padding=False)

    # A patch dimension at or above 512 is rejected before constructing a tensor.
    with pytest.raises(ValueError, match="512"):
        processor(images=[Image.new("RGB", (7168, 14))], return_tensors="pt")

    # The release applies its resize budget before padding to merge blocks.
    large = Image.new("RGB", (1000, 1000), (32, 64, 96))
    resized = processor(images=[large], return_tensors="pt")
    assert resized["image_grid_hws"].tolist() == [[66, 66]]
    assert resized["pixel_values"].shape == (66 * 66, 3, 14, 14)


def test_processor_chat_fixture_expansion_and_validation():
    from gptqmodel.models.definitions.kimi_vl import KimiVLQModel
    from gptqmodel.models.ports.kimi_vl.configuration_kimi_vl import KimiVLConfig
    from gptqmodel.models.ports.kimi_vl.image_processing_kimi_vl import KimiVLImageProcessor
    from gptqmodel.models.ports.kimi_vl.processing_kimi_vl import KimiVLProcessor

    config = KimiVLConfig.load(str(FIXTURE_DIR))
    image_processor = KimiVLImageProcessor.build(config)
    tokenizer = _StubTokenizer()
    processor = KimiVLProcessor(image_processor=image_processor, tokenizer=tokenizer, config=config)
    chat = json.loads((FIXTURE_DIR / "chat.json").read_text())
    inputs = _fixture_tensors("inputs.safetensors")
    image = Image.fromarray(inputs["rgb0"].numpy())

    rendered = processor.apply_chat_template(
        chat["messages"],
        tokenize=False,
        add_generation_prompt=True,
    )
    assert rendered == chat["rendered"]

    encoded = processor.apply_chat_template(
        chat["messages"],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        images=[image],
    )
    assert encoded["input_ids"].tolist() == [chat["input_ids"]]
    assert encoded["attention_mask"].tolist() == [chat["attention_mask"]]
    assert encoded["image_grid_hws"].tolist() == [[2, 4]]
    conversation = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Describe 月亮!"},
        ],
    }]
    calibration = KimiVLQModel.prepare_inputs_for_conversations(processor, [conversation])
    for key, tensor in encoded.items():
        torch.testing.assert_close(calibration[key], tensor)


    default_system = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    assert default_system.startswith(
        "<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|>"
    )
    assert default_system.endswith("<|im_assistant|>assistant<|im_middle|>")

    explicit_system = processor.apply_chat_template(
        [
            {"role": "system", "content": "Custom system"},
            {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    assert explicit_system.startswith(
        "<|im_system|>system<|im_middle|>Custom system<|im_end|>"
    )
    assert "You are a helpful assistant" not in explicit_system
    assert "<|im_assistant|>assistant<|im_middle|>" not in explicit_system

    ordered = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "A"},
                    {"type": "image"},
                    {"type": "text", "text": "B"},
                ],
            }
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    assert "A<|media_start|>image<|media_content|><|media_pad|><|media_end|>B" in ordered

    with pytest.raises(ValueError):
        processor.apply_chat_template([], tokenize=False)
    with pytest.raises(ValueError):
        processor.apply_chat_template(
            chat["messages"],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            images=[],
        )
    with pytest.raises(ValueError):
        processor.apply_chat_template(
            chat["messages"],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            images=[image, image],
        )

    # image_url parts accept a self-contained data URI.
    buffer = io.BytesIO()
    Image.new("RGB", (28, 28), (1, 2, 3)).save(buffer, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    image_url = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": "Describe"},
                ],
            }
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    assert "<|media_start|>image<|media_content|><|media_pad|><|media_end|>Describe" in image_url


def test_tokenizer_tiktoken_roundtrip_literals_and_save_reload(work_root):
    from gptqmodel.models.ports.kimi_vl.tokenization_kimi_vl import KimiVLTokenizer
    from gptqmodel_torch.tokenization import Encoding
    from gptqmodel_torch.tokenization.bpe import bytes_to_unicode
    from gptqmodel_torch.tokenization.engines.tiktoken import load_tiktoken_bpe
    from gptqmodel_torch.tokenization.kimi_decode import KimiNativeDecodeMixin

    # The test builds its own tiny rank file; it never reads an upstream vocabulary.
    vocab_path = work_root / "tiktoken.model"
    ranks = {}
    tokens = [bytes([value]) for value in range(256)]
    tokens += [b"aa", b"  ", "月亮".encode()]
    lines = []
    for rank, token in enumerate(tokens):
        ranks[token] = rank
        lines.append(f"{base64.b64encode(token).decode()} {rank}")
    vocab_path.write_text("\n".join(lines) + "\n")

    assert len(load_tiktoken_bpe(str(vocab_path))) == len(tokens)
    assert bytes_to_unicode()
    assert KimiNativeDecodeMixin
    assert Encoding is not None

    special_tokens = {
        "<|im_end|>": 259,
        "<|im_user|>": 260,
        "<|im_system|>": 261,
        "<|im_middle|>": 262,
    }
    tokenizer = KimiVLTokenizer(
        vocab_file=str(vocab_path),
        special_tokens=special_tokens,
        bos_token="<|im_system|>",
        eos_token="<|im_end|>",
        pad_token=None,
        unk_token=None,
        additional_special_tokens=list(special_tokens),
    )

    text = "月亮 aa  <|im_end|><|im_user|>"
    ids = tokenizer.encode(text, allow_special_tokens=True)
    assert ids.count(259) == 1 and ids.count(260) == 1
    assert ids.index(260) == ids.index(259) + 1
    assert tokenizer.decode(ids) == text

    ordinary = tokenizer.encode(text, allow_special_tokens=False)
    assert 259 not in ordinary and 260 not in ordinary
    assert tokenizer.decode(ordinary) == text
    assert tokenizer.encode("月亮 aa") == tokenizer.encode("月亮 aa", allow_special_tokens=False)
    assert tokenizer.decode(tokenizer.encode("月亮 aa")) == "月亮 aa"

    saved = work_root / "saved_tokenizer"
    tokenizer.save(saved)
    assert (saved / "tiktoken.model").is_file()
    reloaded = KimiVLTokenizer.load(str(saved))
    assert reloaded.encode(text, allow_special_tokens=True) == ids
    assert reloaded.decode(ids) == text
    assert reloaded.encode(text, allow_special_tokens=False) == ordinary


def test_model_fixture_loading_replay_and_cache(work_root):
    torch.set_num_threads(1)
    checkpoint = _write_fixture_checkpoint(work_root)
    model = _load_fixture_model(checkpoint)
    weights = _fixture_tensors("weights.safetensors")
    expected = _fixture_tensors("expected.safetensors")
    inputs = _fixture_tensors("inputs.safetensors")

    state = model.state_dict()
    expected_keys = {_release_to_runtime_key(name) for name in weights}
    assert set(state) == expected_keys
    for name, tensor in weights.items():
        runtime_name = _release_to_runtime_key(name)
        torch.testing.assert_close(state[runtime_name], tensor, rtol=0, atol=0)

    from gptqmodel.nn_modules.qlinear.torch import TorchLinear

    assert not any(isinstance(module, TorchLinear) for module in model.modules())

    def run_cached(prefix, prompt_ids, pixel_values=None, grid=None):
        from gptqmodel.models.ports.runtime import DynamicCache

        cache = DynamicCache()
        output = model(
            input_ids=prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            pixel_values=pixel_values,
            image_grid_hws=grid,
            cache=cache,
            use_cache=True,
        )
        torch.testing.assert_close(
            output.logits, expected[f"{prefix}.logits"], atol=2e-5, rtol=2e-5
        )
        greedy = expected[f"{prefix}.cached"][0, prompt_ids.size(1):].tolist()
        sequence = prompt_ids[0].tolist()
        assert int(output.logits[:, -1].argmax()) == greedy[0]
        cache_ref = cache
        for step, token in enumerate(greedy):
            for layer in range(2):
                torch.testing.assert_close(
                    cache_ref.layers[layer].keys,
                    expected[f"{prefix}.{step}.{layer}.k"],
                    atol=2e-5,
                    rtol=2e-5,
                )
                torch.testing.assert_close(
                    cache_ref.layers[layer].values,
                    expected[f"{prefix}.{step}.{layer}.v"],
                    atol=2e-5,
                    rtol=2e-5,
                )
            if step == 0:
                # Single-token decode with an all-visible 4-D key mask.
                mask = torch.ones((1, 1, 1, len(sequence) + 1), dtype=torch.bool)
            else:
                mask = torch.ones((1, len(sequence) + 1), dtype=torch.long)
            output = model(
                input_ids=torch.tensor([[token]], dtype=torch.long),
                attention_mask=mask,
                cache=cache_ref,
                use_cache=True,
            )
            torch.testing.assert_close(
                output.logits, expected[f"{prefix}.{step}.decode"], atol=2e-5, rtol=2e-5
            )
            if step + 1 < len(greedy):
                assert int(output.logits[:, -1].argmax()) == greedy[step + 1]
            sequence.append(token)
        assert sequence == expected[f"{prefix}.cached"][0].tolist()
        return cache_ref

    def run_full(prefix, prompt_ids, pixel_values=None, grid=None):
        greedy = expected[f"{prefix}.cached"][0, prompt_ids.size(1):].tolist()
        sequence = prompt_ids.clone()
        for step in range(3):
            output = model(
                input_ids=sequence,
                attention_mask=torch.ones_like(sequence),
                pixel_values=pixel_values,
                image_grid_hws=grid,
                use_cache=False,
            )
            torch.testing.assert_close(
                output.logits, expected[f"{prefix}.{step}.full"], atol=2e-5, rtol=2e-5
            )
            sequence = torch.cat(
                [sequence, torch.tensor([[greedy[step]]], dtype=torch.long)], dim=1
            )
        assert sequence[0].tolist() == expected[f"{prefix}.uncached"][0].tolist()

    run_cached("text", inputs["text"], None, None)
    run_full("text", inputs["text"], None, None)

    # Causal visibility is synthesized when no mask is supplied; explicit
    # position IDs reproduce the same contiguous positions.
    unmasked = model(input_ids=inputs["text"], use_cache=False)
    torch.testing.assert_close(
        unmasked.logits, expected["text.logits"], atol=2e-5, rtol=2e-5
    )
    positioned = model(
        input_ids=inputs["text"],
        attention_mask=torch.ones_like(inputs["text"]),
        position_ids=torch.arange(inputs["text"].size(1)).unsqueeze(0),
        use_cache=False,
    )
    torch.testing.assert_close(
        positioned.logits, expected["text.logits"], atol=2e-5, rtol=2e-5
    )

    image_grid = expected["image_grid_hws"][:1]
    image_pixels = expected["pixel_values"][:8]
    run_cached("image", inputs["image"], image_pixels, image_grid)
    run_full("image", inputs["image"], image_pixels, image_grid)

    visible = torch.ones(1, 1, inputs["text"].size(1), inputs["text"].size(1), dtype=torch.bool).tril()
    additive = torch.zeros_like(visible, dtype=torch.float32).masked_fill(~visible, float("-inf"))
    for mask in (visible, additive):
        masked = model(input_ids=inputs["text"], attention_mask=mask, use_cache=False)
        torch.testing.assert_close(masked.logits, expected["text.logits"], atol=2e-5, rtol=2e-5)

    # Check what reaches the head, since slicing full logits returns the same values.
    projected_lengths = []
    handle = model.get_output_embeddings().register_forward_pre_hook(
        lambda _module, args: projected_lengths.append(args[0].size(1))
    )
    try:
        output = model(
            input_ids=inputs["text"],
            attention_mask=torch.ones_like(inputs["text"]),
            use_cache=False,
            logits_to_keep=2,
        )
        indices = torch.tensor([0, 2])
        indexed = model(input_ids=inputs["text"], use_cache=False, logits_to_keep=indices)
    finally:
        handle.remove()
    assert projected_lengths == [2, 2]
    torch.testing.assert_close(output.logits, expected["text.logits"][:, -2:], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(indexed.logits, expected["text.logits"][:, indices], atol=2e-5, rtol=2e-5)
    embeds = model.get_input_embeddings()(inputs["text"])
    embedded = model(
        inputs_embeds=embeds,
        attention_mask=torch.ones_like(inputs["text"]),
        use_cache=False,
    )
    torch.testing.assert_close(embedded.logits, expected["text.logits"], atol=2e-5, rtol=2e-5)

    labels = inputs["text"].clone()
    output = model(
        input_ids=inputs["text"],
        attention_mask=torch.ones_like(inputs["text"]),
        labels=labels,
        use_cache=False,
    )
    expected_loss = torch.nn.functional.cross_entropy(
        output.logits[:, :-1].reshape(-1, 64),
        labels[:, 1:].reshape(-1),
    )
    torch.testing.assert_close(output.loss, expected_loss, rtol=0, atol=0)


def test_model_image_features_and_error_contracts(work_root):
    torch.set_num_threads(1)
    model = _load_fixture_model(_write_fixture_checkpoint(work_root))
    expected = _fixture_tensors("expected.safetensors")
    pixels = expected["pixel_values"]
    grids = expected["image_grid_hws"]

    packed = model.get_image_features(pixels, grids)
    torch.testing.assert_close(packed, expected["isolated"], atol=2e-5, rtol=2e-5)
    first = model.get_image_features(pixels[:8], grids[:1])
    second = model.get_image_features(pixels[8:], grids[1:])
    torch.testing.assert_close(torch.cat([first, second], dim=0), expected["isolated"], atol=2e-5, rtol=2e-5)

    with pytest.raises(ValueError):
        model.get_image_features(pixels[:1], torch.tensor([[1, 3]]))
    with pytest.raises(ValueError):
        model.get_image_features(pixels, torch.tensor([[0, 2], [2, 2]]))
    with pytest.raises(ValueError):
        model(
            input_ids=torch.tensor([[1, 60, 7]]),
            pixel_values=pixels[:8],
            image_grid_hws=grids[:1],
        )
    with pytest.raises(TypeError):
        model(input_ids=torch.tensor([[1, 2]]), unexpected_media_kw=1)


def test_model_strict_sentinel_save_reload_and_auto_map_isolation(work_root):
    torch.set_num_threads(1)
    sentinel = 0.31415927
    checkpoint = _write_fixture_checkpoint(
        work_root,
        auto_map=True,
        extra={
            f"language_model.model.layers.{layer}.self_attn.rotary_emb.inv_freq":
                torch.arange(4, dtype=torch.float32)
            for layer in range(2)
        },
        mutate=lambda weights: weights.__setitem__(
            "language_model.model.layers.1.mlp.gate.e_score_correction_bias",
            torch.full_like(
                weights["language_model.model.layers.1.mlp.gate.e_score_correction_bias"],
                sentinel,
            ),
        ),
    )
    model = _load_fixture_model(checkpoint)
    torch.testing.assert_close(
        model.language_model.model.layers[1].mlp.router.e_score_correction_bias,
        torch.full((4,), sentinel),
        rtol=0,
        atol=0,
    )

    missing = _write_fixture_checkpoint(
        work_root / "missing",
        drop="language_model.model.layers.0.mlp.gate_proj.weight",
    )
    with pytest.raises((ValueError, RuntimeError, KeyError)):
        _load_fixture_model(missing)
    extra = _write_fixture_checkpoint(
        work_root / "extra",
        extra={"unexpected.weight": torch.zeros(1)},
    )
    with pytest.raises((ValueError, RuntimeError)):
        _load_fixture_model(extra)

    saved = work_root / "saved"
    model.save(saved)
    reloaded = _load_fixture_model(saved)
    assert set(reloaded.state_dict()) == set(model.state_dict())
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[name], tensor, rtol=0, atol=0)
    inputs = _fixture_tensors("inputs.safetensors")
    with torch.no_grad():
        before = model(input_ids=inputs["text"], attention_mask=torch.ones_like(inputs["text"]), use_cache=False).logits
        after = reloaded(input_ids=inputs["text"], attention_mask=torch.ones_like(inputs["text"]), use_cache=False).logits
    torch.testing.assert_close(after, before, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_router_ties_are_stable_and_expert_selection_is_independent(work_root, dtype):
    torch.set_num_threads(1)
    model = _load_fixture_model(_write_fixture_checkpoint(work_root), dtype=dtype)
    router = model.language_model.model.layers[1].mlp.router
    with torch.no_grad():
        router.weight.zero_()
        router.e_score_correction_bias.zero_()
    tokens = torch.arange(32, dtype=torch.float32).reshape(1, 1, 32) / 32
    module = model.language_model.model.layers[1].mlp
    router_logits = module.router_logits(tokens)
    weights, selected = module.route(router_logits)
    assert selected.tolist() == [[0, 1]]
    expected_weights = torch.full((1, 2), 2.446 / 2)
    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=1e-6)

    # Distinct rows route to different experts; compare against an independent
    # hand evaluation of the same tiny dense expert weights.
    with torch.no_grad():
        router.weight.zero_()
        router.weight[0, 0] = 10.0
        router.weight[1, 1] = 10.0
        router.weight[2, 0] = 1.0
        router.weight[3, 1] = 1.0
        router.e_score_correction_bias.zero_()
    hidden = torch.zeros((1, 2, 32), dtype=dtype)
    hidden[0, 0, 0] = 1.0
    hidden[0, 1, 1] = 1.0
    router_logits = module.router_logits(hidden)
    weights, selected = module.route(router_logits)
    assert selected.tolist() == [[0, 2], [1, 3]]
    expected_weights = torch.sigmoid(router_logits).gather(-1, selected)
    expected_weights = (
        expected_weights / (expected_weights.sum(-1, keepdim=True) + 1e-20)
    ) * 2.446
    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=1e-6)

    # The correction bias changes ranking only; selected weights stay based on
    # the original sigmoid scores.
    with torch.no_grad():
        router.e_score_correction_bias.copy_(torch.tensor([0.0, 0.0, 0.5, 0.0]))
    router_logits = module.router_logits(hidden)
    weights, selected = module.route(router_logits)
    assert selected.tolist() == [[2, 0], [2, 1]]
    expected_weights = torch.sigmoid(router_logits).gather(-1, selected)
    expected_weights = (
        expected_weights / (expected_weights.sum(-1, keepdim=True) + 1e-20)
    ) * 2.446
    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=1e-6)

    actual = module(hidden)
    rows = hidden.reshape(2, 32)
    expected_rows = []
    for row in range(2):
        token = rows[row]
        routed = None
        for expert_index, weight in zip(
            selected[row].tolist(), weights[row].tolist()
        ):
            expert = module.experts[expert_index]
            gate = torch.nn.functional.silu(token @ expert.gate.weight.T)
            value = (gate * (token @ expert.up.weight.T)) @ expert.down.weight.T
            contribution = value.float() * weight
            routed = contribution if routed is None else routed + contribution
        expected_rows.append(routed.to(dtype) + module.shared_experts(token))
    expected = torch.stack(expected_rows).reshape(1, 2, 32)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_model_masked_tokens_and_full_key_mask(work_root):
    torch.set_num_threads(1)
    model = _load_fixture_model(_write_fixture_checkpoint(work_root))
    ids = torch.tensor([[1, 4, 6, 9]], dtype=torch.long)
    with torch.no_grad():
        expected = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
        ).logits

        padded_ids = torch.tensor([[7, 1, 4, 6, 9]], dtype=torch.long)
        padded_mask = torch.tensor([[0, 1, 1, 1, 1]], dtype=torch.long)
        masked = model(
            input_ids=padded_ids,
            attention_mask=padded_mask,
            use_cache=False,
        ).logits
        torch.testing.assert_close(masked[:, 1:], expected, atol=2e-5, rtol=2e-5)

        causal = torch.tril(torch.ones(4, 4, dtype=torch.bool)).view(1, 1, 4, 4)
        full_mask = model(
            input_ids=ids,
            attention_mask=causal,
            use_cache=False,
        ).logits
        torch.testing.assert_close(full_mask, expected, atol=2e-5, rtol=2e-5)

        labels = torch.tensor([[-100, 4, 6, -100]], dtype=torch.long)
        output = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            labels=labels,
            use_cache=False,
        )
        expected_loss = torch.nn.functional.cross_entropy(
            output.logits[:, 0:2].reshape(-1, 64),
            labels[:, 1:3].reshape(-1),
        )
        torch.testing.assert_close(output.loss, expected_loss, atol=1e-7, rtol=1e-7)
        additive = torch.zeros_like(causal, dtype=torch.float32).masked_fill(~causal, float("-inf"))
        for mask in (causal, additive):
            output = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
            torch.testing.assert_close(output.loss, expected_loss, atol=1e-7, rtol=1e-7)

        masked_labels = torch.tensor([[-100, 4, 6, 9]], dtype=torch.long)
        masked_attention = torch.tensor([[1, 1, 1, 0]], dtype=torch.long)
        output = model(
            input_ids=ids,
            attention_mask=masked_attention,
            labels=masked_labels,
            use_cache=False,
        )
        expected_loss = torch.nn.functional.cross_entropy(
            output.logits[:, 0:2].reshape(-1, 64),
            masked_labels[:, 1:3].reshape(-1),
        )
        torch.testing.assert_close(output.loss, expected_loss, atol=1e-7, rtol=1e-7)


def test_model_and_processor_import_without_transformers(work_root):
    checkpoint = _write_fixture_checkpoint(work_root / "no-transformers")
    vocab = work_root / "synthetic_tiktoken.model"
    tokens = [bytes([value]) for value in range(256)] + [b"aa", b"  ", "月亮".encode()]
    vocab.write_text(
        "\n".join(
            f"{base64.b64encode(token).decode()} {rank}"
            for rank, token in enumerate(tokens)
        )
        + "\n"
    )
    repo = Path(__file__).resolve().parents[1]
    program = textwrap.dedent(
        """
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        import torch
        from PIL import Image
        from gptqmodel.models.auto import MODEL_MAP
        from gptqmodel.models.ports.kimi_vl import (
            KimiVLConfig,
            KimiVLForConditionalGeneration,
            KimiVLImageProcessor,
            KimiVLProcessor,
            KimiVLTokenizer,
        )

        torch.set_num_threads(1)
        checkpoint = sys.argv[1]
        vocab_file = sys.argv[2]
        config = KimiVLConfig.load(src=checkpoint)
        model = MODEL_MAP["kimi_vl"].loader.load(
            checkpoint,
            local_files_only=True,
            attn_implementation="eager",
            dtype=torch.float32,
        )
        assert isinstance(model, KimiVLForConditionalGeneration)
        ids = torch.tensor([[1, 4, 6, 9]], dtype=torch.long)
        with torch.no_grad():
            logits = model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
            ).logits
        assert logits.shape == (1, 4, 64)
        assert torch.isfinite(logits).all()
        assert config.vision_config.hidden_size == 32

        tokenizer = KimiVLTokenizer(vocab_file=vocab_file)
        assert tokenizer.decode(tokenizer.encode("月亮 aa")) == "月亮 aa"
        image_processor = KimiVLImageProcessor.build(config)
        processor = KimiVLProcessor(
            image_processor=image_processor,
            tokenizer=tokenizer,
            config=config,
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hi"},
                    {"type": "image"},
                ],
            }
        ]
        rendered = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        assert rendered.startswith("<|im_system|>system<|im_middle|>You are a helpful assistant")
        encoded = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            images=[Image.new("RGB", (28, 28), (1, 2, 3))],
        )
        assert encoded["input_ids"].tolist()[0].count(163605) == 1
        assert encoded["image_grid_hws"].tolist() == [[2, 2]]
        assert encoded["pixel_values"].shape == (4, 3, 14, 14)
        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("WITHOUT_TRANSFORMERS_KIMI_VL_OK")
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(repo), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, "-c", program, str(checkpoint), str(vocab)],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0 and "WITHOUT_TRANSFORMERS_KIMI_VL_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\n"
        f"stderr:\n{result.stderr[-4000:]}"
    )


@pytest.mark.parametrize("offload_to_disk", [False, True], ids=["text", "lazy-image"])
def test_tiny_gptq_quantize_pack_save_reload_and_generate(work_root, offload_to_disk):
    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig, QuantizeConfig
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear

    torch.set_num_threads(1)
    checkpoint = _write_fixture_checkpoint(work_root)
    inputs = _fixture_tensors("inputs.safetensors")
    model = GPTQModel.load(
        str(checkpoint),
        quantization=QuantizeConfig(
            bits=4,
            group_size=-1,
            desc_act=False,
            placement=PlacementConfig(device="cpu"),
            offload=OffloadConfig(enabled=offload_to_disk, path=str(work_root / 'offload') if offload_to_disk else None),
        ),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float32),
    )
    assert (model.checkpoint_source is not None) == offload_to_disk
    sample = {"input_ids": inputs["text"], "attention_mask": torch.ones_like(inputs["text"])}
    samples = [sample]
    if offload_to_disk:
        features = _fixture_tensors("expected.safetensors")
        pixels = features["pixel_values"][:8]
        grids = features["image_grid_hws"][:1]
        samples.append(
            {
                "input_ids": inputs["image"],
                "attention_mask": torch.ones_like(inputs["image"]),
                "pixel_values": pixels,
                "image_grid_hws": grids,
            }
        )
    prepared = model.prepare_dataset(samples, calibration_data_min_length=1)
    if offload_to_disk:
        image_row = next(row for row in prepared if "pixel_values" in row)
        torch.testing.assert_close(image_row["pixel_values"], pixels)
        torch.testing.assert_close(image_row["image_grid_hws"], grids)

    model.quantize(
        CalibrationConfig(dataset=samples, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )

    expected = {
        f"language_model.model.layers.0.self_attn.{name}"
        for name in ("q", "wkv_a", "wkv_b", "out")
    } | {
        f"language_model.model.layers.0.mlp.{name}"
        for name in ("gate", "up", "down")
    } | {
        f"language_model.model.layers.1.self_attn.{name}"
        for name in ("q", "wkv_a", "wkv_b", "out")
    } | {
        f"language_model.model.layers.1.mlp.experts.{expert}.{name}"
        for expert in range(4)
        for name in ("gate", "up", "down")
    } | {
        f"language_model.model.layers.1.mlp.shared_experts.{name}"
        for name in ("gate", "up", "down")
    }
    packed = {
        name
        for name, module in model.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert packed == expected
    assert not any("router" in name or "vision" in name for name in packed)
    q = model.model.language_model.model.layers[0].self_attn.q
    assert (q.node_name, q.node_path) == ("q", ".text.layer.0.self_attn.q")

    with torch.no_grad():
        logits = model.model(
            input_ids=inputs["text"],
            attention_mask=torch.ones_like(inputs["text"]),
            use_cache=False,
        ).logits
    assert logits.shape == (1, 4, 64)
    assert torch.isfinite(logits).all()

    saved = work_root / "quantized"
    model.save(str(saved))
    with (saved / "config.json").open() as stream:
        assert json.load(stream)["quantization_config"]["bits"] == 4
    from gptqmodel.weight_loader import safe_open

    saved_keys = set()
    for shard in saved.glob("*.safetensors"):
        with safe_open(shard, framework="pt") as handle:
            saved_keys.update(handle.keys())
    assert {key.removesuffix(".qweight") for key in saved_keys if key.endswith(".qweight")} == expected
    assert "modality_projector.linear_1.weight" in saved_keys
    reloaded = GPTQModel.load(
        str(saved),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
    )
    reloaded_packed = {
        name
        for name, module in reloaded.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert reloaded_packed == expected
    with torch.no_grad():
        reloaded_logits = reloaded.model(
            input_ids=inputs["text"],
            attention_mask=torch.ones_like(inputs["text"]),
            use_cache=False,
        ).logits
    assert torch.isfinite(reloaded_logits).all()
    generated = reloaded.model.generate(
        inputs["text"],
        attention_mask=torch.ones_like(inputs["text"]),
        max_new_tokens=2,
        do_sample=False,
        eos_token_id=None,
    )
    assert generated.shape == (1, 6)
