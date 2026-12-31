# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.granite4_vision import Granite4VisionQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.granite4_vision.adapter import _TARGETS, ADAPTER_FILES
from gptqmodel.models.ports.granite4_vision.configuration import Granite4VisionConfig
from gptqmodel.models.ports.granite4_vision.modeling import Granite4VisionForConditionalGeneration
from gptqmodel.models.ports.granite4_vision.processing import Granite4VisionProcessor
from gptqmodel.models.ports.native.auto import NativeForImageTextToText, NativeProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


RELEASE = Path(__file__).resolve().parents[1] / "fixtures/ports/granite4_vision/config.json"


def test_release_checkpoint_inventory_and_plan():
    config = Granite4VisionConfig(**json.loads(RELEASE.read_text()))
    with torch.device("meta"):
        model = Granite4VisionForConditionalGeneration(config)
    manifest = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert len(manifest) == 1044
    assert (
        hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        == "5132a25e52bf4b86c0ecccd453a604da6de3ba47835f0df616cd260ee3b60534"
    )
    plan = ModulePlan.from_tree(Granite4VisionQModel.module_tree)
    for layer in model.model.language_model.layers:
        modules = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert all(plan.find(name) is not None for name in modules)
        assert {name for name in modules if plan.find(name).quantize} == {
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
            "self_attn.out",
            "mlp.fused_gate_up",
            "mlp.down",
        }
        assert Granite4VisionQModel.awq_fold_declarations(None, layer) == []
    assert model.lm_head.weight is model.model.language_model.token_embedding.weight


def _tiny_config():
    return Granite4VisionConfig(
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": 3,
            "vocab_size": 32,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "tie_word_embeddings": True,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "image_size": 8,
            "patch_size": 2,
            "vision_use_head": False,
        },
        qformer_config={
            "hidden_size": 32,
            "encoder_hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "cross_attention_frequency": 1,
        },
        image_token_index=3,
        image_grid_pinpoints=[[8, 8], [8, 16]],
        deepstack_layer_map=[[-2, 0], [-1, 2]],
        use_spatial_sampling=False,
        downsample_rate="1/2",
    )


def _write_tokenizer(path):
    vocab = {
        "<pad>": 0,
        "<s>": 1,
        "</s>": 2,
        "<image>": 3,
        "<unk>": 4,
        **{f"word{index}": index for index in range(5, 32)},
    }
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.add_special_tokens(["<pad>", "<s>", "</s>", "<image>", "<unk>"])
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "padding_side": "left",
                "unk_token": "<unk>",
                "pad_token": "<pad>",
                "eos_token": "</s>",
                "bos_token": "<s>",
            }
        )
    )
    (path / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "Granite4VisionProcessor",
                "image_token": "<image>",
                "image_processor": {"image_mean": [0.5] * 3, "image_std": [0.5] * 3, "resample": 3},
            }
        )
    )


@pytest.fixture
def nested_checkpoint(tmp_path):
    root = tmp_path / "snapshot"
    subfolder = "release/vision"
    nested = root / subfolder
    nested.mkdir(parents=True)
    with torch.random.fork_rng():
        torch.manual_seed(37)
        model = Granite4VisionForConditionalGeneration(_tiny_config())
        model.save(nested)
        state = {}
        for index, layer in enumerate(model.model.language_model.layers):
            for source, (block, name) in _TARGETS.items():
                projection = layer.get_submodule(f"{block}.{name}")
                prefix = f"base_model.model.model.language_model.layers.{index}.{source}"
                state[f"{prefix}.lora_A.weight"] = torch.randn(4, projection.in_features) / 10
                state[f"{prefix}.lora_B.weight"] = torch.randn(projection.out_features, 4) / 10
        (nested / ADAPTER_FILES[0]).write_text(
            json.dumps({"peft_type": "LORA", "bias": "none", "r": 4, "lora_alpha": 4})
        )
        save_file(state, nested / ADAPTER_FILES[1])
    _write_tokenizer(nested)
    return root, subfolder


def test_nested_assets_and_mixed_cached_vision_rows(nested_checkpoint):
    root, folder = nested_checkpoint
    model, report = NativeForImageTextToText.load(root, subfolder=folder, output_loading_info=True)
    assert not any(report.values()), report
    processor = NativeProcessor.load(root, subfolder=folder)
    image = Image.new("RGB", (16, 8), "#438ec5")
    batch = processor(text=["<image> word5", "word7 word8"], images=[image], padding=True)
    text = processor(text="word7 word8")
    assert batch.pixel_values.shape == (1, 3, 3, 8, 8)
    assert batch.input_ids[0].eq(3).sum() == 14
    with torch.inference_mode():
        direct = model(**batch, use_cache=True, logits_to_keep=1)
        text_only = model(**text, use_cache=True, logits_to_keep=1)
        torch.testing.assert_close(direct.logits[1], text_only.logits[0])
        assert direct.cache._granite_vision_rows.flatten().tolist() == [True, False]

        continued = model(
            input_ids=torch.tensor([[9], [9]]),
            cache=direct.cache,
            attention_mask=torch.cat((batch.attention_mask, torch.ones(2, 1, dtype=torch.long)), dim=1),
            use_cache=True,
            logits_to_keep=1,
        )
        image_again = model(
            input_ids=torch.cat((batch.input_ids[:1], torch.tensor([[9]])), dim=1),
            pixel_values=batch.pixel_values,
            image_sizes=batch.image_sizes,
            use_cache=False,
            logits_to_keep=1,
        )
        torch.testing.assert_close(continued.logits[0], image_again.logits[0])
        assert continued.cache._granite_vision_rows.flatten().tolist() == [True, False]
        continued.cache.crop(-1)
        assert continued.cache.get_seq_length() == batch.input_ids.shape[-1]
        continued.cache.reorder_cache(torch.tensor([1, 0]))
        continued.cache.batch_repeat_interleave(2)
        continued.cache.batch_select_indices(torch.tensor([2, 0]))
        assert continued.cache._granite_vision_rows.flatten().tolist() == [True, False]
        continued.cache.crop(-continued.cache.get_seq_length())
        assert continued.cache._granite_vision_rows is None
        direct = model(**batch, use_cache=True, logits_to_keep=1)
        direct.cache.reset()
        assert direct.cache._granite_vision_rows is None
        beam = model.generate(**batch, max_new_tokens=2, num_beams=2, use_cache=True, return_dict_in_generate=True)
        assert beam.sequences.shape[0] == 2
        assert type(beam.cache) is type(direct.cache)
        assert beam.cache._granite_vision_rows.flatten().tolist() == [True, True, False, False]


@pytest.mark.parametrize("quantization, packed_device", [
    (GPTQConfig, "cpu"),
    (AWQConfig, "cpu"),
    pytest.param(GPTQConfig, "cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_tiny_nested_quantization_keeps_adapter_and_image_generation(
    tmp_path, nested_checkpoint, quantization, packed_device,
):
    root, folder = nested_checkpoint
    params = {'backend': BACKEND.TORCH, 'dtypes': DtypeConfig(compute=torch.bfloat16)}
    quant = quantization(
        bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=quantization is GPTQConfig), fallback=None
    )
    source = GPTQModel.load(root, hub=HubConfig(subfolder=folder), quantization=quant, **params)
    processor = Granite4VisionProcessor.load(root, subfolder=folder)
    rows = [
        dict(processor(text="<image> word5 word6", images=Image.new("RGB", (8, 8), color)))
        for color in ("red", "blue")
    ]
    rows.append(dict(processor(text="word5 word6 word7 word8")))
    replayed = set()

    def capture_replay(_module, _args, kwargs):
        routes = kwargs.get("deepstack_features")
        if routes is None:
            replayed.add((False, ()))
        else:
            assert kwargs["vision_rows"].all()
            assert kwargs["vision_mask"].sum() == routes[2].shape[0]
            replayed.add((True, tuple(sorted(routes))))

    layer = source.model.model.language_model.layers[2]
    with layer.register_forward_pre_hook(capture_replay, with_kwargs=True):
        source.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    assert replayed == {(False, ()), (True, (0, 2))}
    saved = tmp_path / "saved"
    source.save(saved)
    assert all((saved / name).is_file() for name in ADAPTER_FILES)
    restored = GPTQModel.load(saved, placement=PlacementConfig(device=packed_device), **params)
    assert sum(isinstance(module, BaseQuantLinear) for module in restored.model.modules()) == 18
    original = source.model.model.language_model.layers[0].self_attn.vision_adapter["q"]
    reloaded = restored.model.model.language_model.layers[0].self_attn.vision_adapter["q"]
    assert reloaded.a.device == reloaded.b.device == torch.device(packed_device)
    torch.testing.assert_close(original.a, reloaded.a.cpu())
    torch.testing.assert_close(original.b, reloaded.b.cpu())
    held_out = restored.processor(text="<image> word6 word5", images=Image.new("RGB", (12, 8), "green")).to(packed_device)
    with torch.inference_mode():
        logits = restored.model(**held_out, logits_to_keep=1).logits
        assert logits.isfinite().all()
        assert restored.generate(**held_out, max_new_tokens=2).shape[0] == 1
