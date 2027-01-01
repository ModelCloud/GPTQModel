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
from gptqmodel.models.definitions.idefics2 import Idefics2QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.idefics2.processing import Idefics2Processor, LlamaTokenizer
from gptqmodel.models.ports.native.idefics2.configuration_idefics2 import Idefics2Config
from gptqmodel.models.ports.native.idefics2.image_processing_pil_idefics2 import Idefics2ImageProcessorPil
from gptqmodel.models.ports.native.idefics2.modeling_idefics2 import Idefics2ForConditionalGeneration
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.mark.parametrize(("vocab", "digest"), [
    (32002, "6c894b46e9dd33ca9a4e3936757c5bd4b3d022be90aac4465a27cba0f8597c3a"),
    (32003, "fbaf2b91ef6187a473b5cdd934763c9919cad28b3a0da18f83c0a5e470e46280"),
])
def test_released_tensor_owners_and_decoder_plan(vocab, digest):
    config = ModelConfig.build(
        "idefics2",
        vision_config={
            "hidden_size": 1152, "intermediate_size": 4304, "num_hidden_layers": 27,
            "num_attention_heads": 16, "patch_size": 14, "image_size": 980,
        },
        text_config={"model_type": "mistral", "vocab_size": vocab, "rms_norm_eps": 1e-5},
    )
    with torch.device("meta"):
        model = Idefics2ForConditionalGeneration(config)
    owners = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert len(owners) == 763
    # The release digest predates the native post_attn_layernorm rename.
    released = {k.replace(".post_attn_layernorm.", ".post_attention_layernorm."): v for k, v in owners.items()}
    assert {k.replace(".post_attention_layernorm.", ".post_attn_layernorm."): v for k, v in released.items()} == owners
    assert hashlib.sha256(json.dumps(released, sort_keys=True).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(Idefics2QModel.module_tree)
    dense = {"input_layernorm", "post_attn_layernorm"}
    packed = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
    assert {name.rsplit(".", 1)[0] for name in model.model.text_model.layers[0].state_dict()} == dense | packed
    assert all(plan.find(name).quantize for name in packed)
    assert all(not plan.find(name).quantize for name in dense)
    assert plan.find("self_attn.q.not_a_weight") is None


@pytest.fixture
def checkpoint(tmp_path):
    write_tiny_tokenizer(tmp_path, vocab_size=64, texts=["describe the image", "a red rectangle", "text only"])
    tokenizer = LlamaTokenizer.load(tmp_path)
    tokenizer.add_special_tokens({
        "additional_special_tokens": ["<fake_token_around_image>", "<image>", "<end_of_utterance>"],
    })
    config = Idefics2Config(
        image_token_id=tokenizer.convert_tokens_to_ids("<image>"),
        vision_config={
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
            "image_size": 32, "patch_size": 4,
        },
        perceiver_config={
            "hidden_size": 32, "resampler_n_latents": 4, "resampler_depth": 2,
            "resampler_n_heads": 4, "resampler_head_dim": 8, "num_key_value_heads": 2,
        },
        text_config={
            "model_type": "mistral", "vocab_size": len(tokenizer), "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 128,
            "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id,
            "sliding_window": None,
        },
    )
    template = (
        "{% for message in messages %}{% for part in message.content %}"
        "{% if part.type == 'image' %}<image>{% else %}{{ part.text }}{% endif %}"
        "{% endfor %}{% endfor %}"
    )
    Idefics2Processor(
        Idefics2ImageProcessorPil(
            size={"shortest_edge": 16, "longest_edge": 32}, do_image_splitting=False,
        ),
        tokenizer, config.perceiver_config.resampler_n_latents, template,
    ).save(tmp_path)
    # The published tokenizer JSON uses Prepend and Replace normalization.
    # Reproduce those settings to exercise the wrapper's tokenizer selection.
    tokenizer_file = tmp_path / "tokenizer.json"
    serialized = json.loads(tokenizer_file.read_text())
    serialized["pre_tokenizer"] = None
    serialized["normalizer"] = {
        "type": "Sequence",
        "normalizers": [
            {"type": "Prepend", "prepend": "▁"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        ],
    }
    tokenizer_file.write_text(json.dumps(serialized))
    with torch.random.fork_rng():
        torch.manual_seed(782)
        model = Idefics2ForConditionalGeneration(config).eval()
    torch.testing.assert_close(
        model.model.connector.perceiver_resampler.latents,
        torch.ones_like(model.model.connector.perceiver_resampler.latents),
    )
    state = dict(model.state_dict())
    renames = {
        "model.vision_model.final_layernorm.weight": "model.vision_model.post_layernorm.weight",
        "model.connector.modality_projection.up.weight": "model.connector.modality_projection.up_proj.weight",
        "model.connector.perceiver_resampler.layers.0.self_attn.q.weight":
            "model.connector.perceiver_resampler.layers.0.self_attn.q_proj.weight",
        "model.text_model.token_embedding.weight": "model.text_model.embed_tokens.weight",
    }
    for native, released in renames.items():
        state[released] = state.pop(native)
    model.save(tmp_path, state_dict=state)
    return model


def image():
    return torch.arange(3 * 21 * 29).reshape(3, 21, 29).remainder(235).to(torch.uint8)


@torch.no_grad()
def test_split_override_and_aligned_image_features(checkpoint, tmp_path):
    wrapped = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    model, processor = wrapped.model, wrapped.processor
    args = {"images": image(), "text": "<image>describe the image", "return_tensors": "pt"}
    one_view = processor(**args)
    standalone = Idefics2Processor.load(tmp_path)
    assert processor.tokenizer.backend_tokenizer.normalizer is None
    assert torch.equal(one_view.input_ids, standalone(**args).input_ids)
    five_views = processor(**args, do_image_splitting=True)
    for batch, count in ((one_view, 1), (five_views, 5)):
        assert batch.pixel_values.shape[1] == count
        assert batch.input_ids.eq(model.config.image_token_id).sum().item() == count * 4
        torch.testing.assert_close(
            model(**batch, use_cache=False).logits, checkpoint(**batch, use_cache=False).logits,
        )
    mixed = processor(
        images=image(), text=["text only", "<image> a red rectangle"], padding=True, return_tensors="pt",
    )
    features = model.get_image_features(mixed.pixel_values, mixed.pixel_attention_mask).pooler_output
    assert [len(row) for row in features] == [0, 4]
    generation = {"max_new_tokens": 3, "do_sample": False, "suppress_tokens": [2]}
    torch.testing.assert_close(
        model.generate(**one_view, **generation), model.generate(**one_view, use_cache=False, **generation),
    )
    with pytest.raises(ValueError, match="each prompt"):
        processor(images=[[image()], []], text=["text only", "<image> a red rectangle"], return_tensors="pt")


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_quantize_and_reload_existing_perceiver(checkpoint, tmp_path, method):
    quantizer = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quantizer.fallback = None
    source = GPTQModel.load(tmp_path, quantization=quantizer, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    args = {"images": image(), "text": "<image> a red rectangle", "return_tensors": "pt"}
    inputs = source.processor(**args)
    source.quantize(CalibrationConfig(dataset=[inputs], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "quantized"
    source.save(output)
    loaded = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    saved_inputs = loaded.processor(**args)
    for key in inputs:
        torch.testing.assert_close(inputs[key], saved_inputs[key])
    assert sum(hasattr(module, "qweight") for module in loaded.model.model.text_model.modules()) == 14
    connector = loaded.model.model.connector
    assert not any(hasattr(module, "qweight") for module in connector.modules())
    torch.testing.assert_close(
        connector.perceiver_resampler.latents, checkpoint.model.connector.perceiver_resampler.latents.bfloat16(),
    )
    with torch.no_grad():
        scores = loaded.model(**saved_inputs, logits_to_keep=1).logits
        answer = loaded.generate(**saved_inputs, max_new_tokens=2, suppress_tokens=[2])
    assert torch.isfinite(scores).all()
    assert answer.shape[-1] > saved_inputs.input_ids.shape[-1]
