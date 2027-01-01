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
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.granite_speech_plus import GraniteSpeechPlusQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.granite_speech_plus.configuration import GraniteSpeechPlusConfig
from gptqmodel.models.ports.granite_speech_plus.modeling import GraniteSpeechPlusForConditionalGeneration
from gptqmodel.models.ports.granite_speech_plus.processing import GraniteSpeechPlusProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from tests.tiny_tokenizer import write_tiny_tokenizer


def test_released_tensor_inventory_and_plan():
    config = GraniteSpeechPlusConfig(
        audio_token_index=100352,
        text_config={"vocab_size": 100353, "hidden_size": 2048, "intermediate_size": 4096,
                     "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 4},
    )
    with torch.device("meta"):
        model = GraniteSpeechPlusForConditionalGeneration(config)
    # The release omits the tied language head.
    shapes = {name: tuple(value.shape) for name, value in model.state_dict().items() if name != "lm_head.weight"}
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "7dab288987d2dc9ceca90cd58bf623d97df2ca54537021500730d35ae6dfe9d6"
    )
    plan = ModulePlan.from_tree(GraniteSpeechPlusQModel.module_tree)
    layer = model.model.language_model.layers[0]
    assert {key.rsplit(".", 1)[0] for key in layer.state_dict()} == {
        "self_attn.q.base_layer", "self_attn.k", "self_attn.v.base_layer", "self_attn.out",
        "input_layernorm", "post_attn_layernorm", "mlp.gate", "mlp.up", "mlp.down",
    }
    assert all(plan.find(key.rsplit(".", 1)[0]) is not None for key in layer.state_dict())
    # The speech LoRA leaves stay dense: declared, never quantized.
    assert all(not plan.find(f"self_attn.{proj}.lora_{side}").quantize for proj in "qv" for side in "ab")


@pytest.fixture
def checkpoint(tmp_path):
    config = GraniteSpeechPlusConfig(
        audio_token_index=61, pad_token_id=0, eos_token_id=2,
        encoder_config={"input_dim": 16, "hidden_dim": 32, "num_heads": 4, "dim_head": 8,
                        "num_layers": 4, "context_size": 6, "conv_kernel_size": 5, "cat_hidden_layers": [2, 0]},
        projector_config={"hidden_size": 32, "num_attention_heads": 4, "intermediate_size": 64},
        text_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                     "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 64,
                     "pad_token_id": 0, "eos_token_id": 2},
    )
    write_tiny_tokenizer(tmp_path, vocab_size=61, texts=["transcribe this clip"])
    tokenizer = TokenizersBackend.load(tmp_path)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|audio|>"]})
    config.audio_token_id = tokenizer.convert_tokens_to_ids("<|audio|>")
    processor = GraniteSpeechPlusProcessor(tokenizer, config)
    processor.save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(19)
        model = GraniteSpeechPlusForConditionalGeneration(config).eval()
    state = dict(model.state_dict())
    state["language_model.model.model.layers.0.self_attn.q_proj.weight"] = state.pop(
        "model.language_model.layers.0.self_attn.q.base_layer.weight"
    )
    model.save(tmp_path, state_dict=state)
    return model, processor


def speech():
    return torch.linspace(-0.4, 0.3, 8000)


@torch.no_grad()
def test_plus_projector_reads_ordered_block_inputs(tmp_path, checkpoint):
    model, processor = checkpoint
    data = processor("<|audio|> transcribe this clip", audio=speech())
    encoder = model.model.audio_tower
    features = data.input_features
    captured = []
    handles = [encoder.layers[index].register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
               for index in (0, 2)]
    try:
        result = encoder(features)
    finally:
        for handle in handles:
            handle.remove()
    for expected, actual in zip(captured, result.split(32, dim=-1)[:2], strict=True):
        torch.testing.assert_close(actual, expected)
    assert result.shape[-1] == 96
    for settings, error in (({"cat_hidden_layers": [4]}, "index encoder"),
                            ({"cat_hidden_layers": [0]}, "projector width")):
        with pytest.raises(ValueError, match=error):
            GraniteSpeechPlusConfig(
                encoder_config={"num_layers": 4, "hidden_dim": 32, **settings},
                projector_config={"encoder_hidden_size": 32},
            )
    loaded = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    torch.testing.assert_close(loaded.model(**data).logits, model(**data).logits)
    generated = loaded.generate(**data, max_new_tokens=2)
    torch.testing.assert_close(generated, loaded.generate(**data, max_new_tokens=2, use_cache=False))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_plus_quantization_round_trip(tmp_path, checkpoint, method):
    initial, processor = checkpoint
    example = processor("<|audio|> transcribe this clip", audio=speech())
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    wrapper = GPTQModel.load(str(tmp_path), quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    wrapper.quantize(CalibrationConfig(dataset=[example], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    wrapper.save(str(dest))
    loaded = GPTQModel.load(str(dest), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    prepared = loaded.processor("<|audio|> transcribe this clip", audio=speech())
    torch.testing.assert_close(prepared, example)
    for layer in loaded.model.model.language_model.layers:
        assert sum(hasattr(part, "qweight") for part in layer.modules()) == 7
    source = initial.model.projector.layers[0].cross_attn.k.weight
    torch.testing.assert_close(loaded.model.model.projector.layers[0].cross_attn.k.weight, source.bfloat16())
    assert loaded.generate(**prepared, max_new_tokens=2).shape[1] > example.input_ids.shape[1]
