# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    ModelConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.idefics3 import Idefics3QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.idefics3.configuration import Idefics3Config
from gptqmodel.models.ports.idefics3.modeling import Idefics3ForConditionalGeneration
from gptqmodel.models.ports.idefics3.processing import Idefics3ImageProcessor, Idefics3Processor
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel_torch.vision_patches import patch_position_ids
from tests.tiny_tokenizer import write_tiny_tokenizer


def test_released_tensor_owners_and_decoder_plan():
    config = ModelConfig.build(
        "idefics3",
        vision_config={
            "hidden_size": 1152, "intermediate_size": 4304, "num_hidden_layers": 27,
            "num_attention_heads": 16, "patch_size": 14, "image_size": 364,
        },
        text_config={
            "model_type": "llama", "vocab_size": 128259, "hidden_size": 4096, "intermediate_size": 14336,
            "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
        },
    )
    with torch.device("meta"):
        model = Idefics3ForConditionalGeneration(config)
    owners = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert len(owners) == 729
    # The release digest predates the native post_attn_layernorm rename.
    released = {k.replace(".post_attn_layernorm.", ".post_attention_layernorm."): v for k, v in owners.items()}
    assert {k.replace(".post_attention_layernorm.", ".post_attn_layernorm."): v for k, v in released.items()} == owners
    assert hashlib.sha256(json.dumps(released, sort_keys=True).encode()).hexdigest() == (
        "d958bb875997413f27966aeecb28340b2bb5aef353c870efc0d43e1042b734bb"
    )
    assert config.image_sequence_length == 169
    plan = ModulePlan.from_tree(Idefics3QModel.module_tree)
    dense = {"input_layernorm", "post_attn_layernorm"}
    packed = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
    assert {name.rsplit(".", 1)[0] for name in model.model.text_model.layers[0].state_dict()} == dense | packed
    assert all(plan.find(name).quantize for name in packed)
    assert all(not plan.find(name).quantize for name in dense)
    assert plan.find("self_attn.q.extension") is None


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_idefics_patch_boundaries_follow_the_released_grid(device):
    # The 26 x 26 released grid exposed CUDA division rounding at exact
    # boundaries. The second image also checks a shorter valid row extent.
    mask = torch.ones((2, 26, 26), dtype=torch.bool, device=device)
    mask[1, 13:] = False
    positions = patch_position_ids(mask, 26, reciprocal_step=True).reshape_as(mask)
    y = torch.arange(26, device=device)
    torch.testing.assert_close(positions[0], y[:, None] * 26 + y)
    torch.testing.assert_close(positions[1, :13], y[:13, None] * 52 + y)
    assert not positions[1, 13:].any()


@pytest.fixture
def checkpoint(tmp_path):
    write_tiny_tokenizer(tmp_path, vocab_size=64, texts=["compare the pictures", "a red block", "no image"])
    tokenizer = TokenizersBackend.load(tmp_path)
    tokenizer.add_special_tokens({"additional_special_tokens": [
        "<image>", "<fake_token_around_image>", "<end_of_utterance>", "<global-img>", "<row_1_col_1>",
        "<row_1_col_2>", "<row_2_col_1>", "<row_2_col_2>",
    ]})
    config = Idefics3Config(
        image_token_id=tokenizer.convert_tokens_to_ids("<image>"),
        vision_config={
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
            "image_size": 16, "patch_size": 4,
        },
        text_config={
            "model_type": "llama", "vocab_size": len(tokenizer), "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 128,
            "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id,
        },
    )
    processor = Idefics3Processor(
        Idefics3ImageProcessor(size={"longest_edge": 32}, max_image_size={"longest_edge": 16}),
        tokenizer,
        config.image_sequence_length,
        "{% for message in messages %}{% for part in message.content %}{% if part.type == 'image' %}<image>"
        "{% else %}{{ part.text }}{% endif %}{% endfor %}{% endfor %}",
    )
    processor.save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(816)
        model = Idefics3ForConditionalGeneration(config).eval()
    state = dict(model.state_dict())
    renames = {
        "model.vision_model.final_layernorm.weight": "model.vision_model.post_layernorm.weight",
        "model.vision_model.encoder.layers.0.input_layernorm.weight": "model.vision_model.encoder.layers.0.layer_norm1.weight",
        "model.vision_model.encoder.layers.0.self_attn.q.weight": "model.vision_model.encoder.layers.0.self_attn.q_proj.weight",
        "model.text_model.token_embedding.weight": "model.text_model.embed_tokens.weight",
    }
    for native, released in renames.items():
        state[released] = state.pop(native)
    model.save(tmp_path, state_dict=state)
    return model, processor


def image():
    return torch.arange(3 * 18 * 24).reshape(3, 18, 24).remainder(235).to(torch.uint8)


@torch.no_grad()
def test_padded_images_and_cached_generation(checkpoint, tmp_path):
    expected, original_processor = checkpoint
    wrapped = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    model = wrapped.model
    conversation = [{"role": "user", "content": [{"type": "image", "image": image()}, {"type": "text", "text": "a red block"}]}]
    opts = {"tokenize": True, "return_dict": True, "return_tensors": "pt"}
    original = original_processor.apply_chat_template(conversation, **opts)
    reopened = wrapped.processor.apply_chat_template(conversation, **opts)
    for name in original:
        torch.testing.assert_close(reopened[name], original[name])
    torch.testing.assert_close(model(**reopened, use_cache=False).logits, expected(**original, use_cache=False).logits)
    input_ids = reopened.input_ids
    assert input_ids.eq(model.config.image_token_id).sum().item() == 20
    generated = model.generate(**reopened, do_sample=False, max_new_tokens=3, suppress_tokens=[2])
    torch.testing.assert_close(
        generated, model.generate(**reopened, do_sample=False, max_new_tokens=3, use_cache=False, suppress_tokens=[2]),
    )
    mixed = wrapped.processor(text=["no image", "<image> a red block"], images=[[], [image()]],
                              size={"longest_edge": 16}, padding=True, return_tensors="pt")
    features = model.get_image_features(mixed.pixel_values, mixed.pixel_attention_mask).pooler_output
    assert [len(row) for row in features] == [0, 4]
    assert torch.isfinite(model(**mixed).logits).all()
    with pytest.raises(ValueError, match="each prompt"):
        wrapped.processor(text=["no image", "<image> a red block"], images=[[image()], []], return_tensors="pt")


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_quantized_decoder_reloads_with_native_image_processing(checkpoint, tmp_path, method):
    quantizer = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quantizer.fallback = None
    loaded = GPTQModel.load(tmp_path, quantization=quantizer, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    options = {"images": image(), "text": "<image> a red block", "size": {"longest_edge": 16}, "return_tensors": "pt"}
    calibration = loaded.processor(**options)
    loaded.quantize(CalibrationConfig(dataset=[calibration], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "quantized"
    loaded.save(output)
    reopened = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    actual = reopened.processor(**options)
    for name in calibration:
        torch.testing.assert_close(actual[name], calibration[name])
    assert sum(hasattr(module, "qweight") for module in reopened.model.model.text_model.modules()) == 14
    assert not any(hasattr(module, "qweight") for module in reopened.model.model.vision_model.modules())
    with torch.no_grad():
        scores = reopened.model(**actual, logits_to_keep=1).logits
        tokens = reopened.generate(**actual, max_new_tokens=2, suppress_tokens=[2])
    assert torch.isfinite(scores).all()
    assert tokens.shape[-1] > actual.input_ids.shape[-1]
