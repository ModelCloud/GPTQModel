# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels
from PIL import Image, ImageDraw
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
from gptqmodel.models.definitions.minicpm_ocr import MiniCPMOcrQModel
from gptqmodel.models.ports.minicpm_ocr.configuration import MiniCPMOcrConfig, MiniCPMOcrVisionConfig
from gptqmodel.models.ports.minicpm_ocr.modeling import MiniCPMOcrForConditionalGeneration
from gptqmodel.models.ports.minicpm_ocr.processing import (
    MiniCPMOcrImageProcessor,
    MiniCPMOcrProcessor,
    MiniCPMOcrVideoProcessor,
)
from gptqmodel.models.ports.native.auto import NativeConfig, NativeModel, NativeProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


RELEASE_CONFIG = Path(__file__).parent / "fixtures/ports/minicpm_ocr/config.json"


def _pages():
    tiny = Image.new("RGB", (74, 46), "white")
    page = Image.new("RGB", (768, 416), "white")
    draw = ImageDraw.Draw(page)
    for y in range(8, 416, 12):
        for x in range(8, 384, 10):
            draw.rectangle((x, y, x + 3, y + 5), fill="black")
    return [tiny, page]


def _conversation(image, question="read text"):
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]


def test_released_inventory_selects_typed_native_ocr():
    config = NativeConfig.build(**json.loads(RELEASE_CONFIG.read_text()))
    assert isinstance(config, MiniCPMOcrConfig)
    assert isinstance(config.vision_config, MiniCPMOcrVisionConfig)
    assert config.downsample_mode == "4x"
    assert config.tie_word_embeddings
    assert config.text_config.layer_types.count("linear_attention") == 18
    with torch.device("meta"):
        base = NativeModel.build(config)
        model = MiniCPMOcrForConditionalGeneration(config)
    assert len(base.language_model.layers) == 24
    assert base.merger is not None and base.vision_tower.vit_merger is not None
    assert model.get_input_embeddings().weight is model.lm_head.weight
    schema = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert schema.pop("lm_head.weight") == schema["model.language_model.token_embedding.weight"]
    assert len(schema) == 779
    assert hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest() == (
        "8c7f35cd9cb348b1cb00513ec9fe50770e6c90e76efb98f04208e95e4552ae07"
    )


@pytest.mark.parametrize("downsample_mode", ["4x", "16x"])
@pytest.mark.parametrize("policy", ["always", "never", "adaptive"])
def test_mixed_image_tiles_match_transformers(downsample_mode, policy):
    if policy == "adaptive":
        pytest.importorskip("cv2", exc_type=ImportError)
    pytest.importorskip("transformers")
    from transformers import MiniCPMOcrImageProcessor as ReferenceImageProcessor

    options = {"downsample_mode": downsample_mode, "small_image_upsize": policy, "return_tensors": "pt"}
    pages = _pages()
    expected = ReferenceImageProcessor()(pages, **options)
    actual = MiniCPMOcrImageProcessor()(pages, **options)

    assert actual.grids == expected.grids == [[0, 0], [1, 2]]
    assert actual.num_patches_per_image == expected.num_patches_per_image == [1, 3]
    torch.testing.assert_close(actual.target_sizes, expected.target_sizes, rtol=0, atol=0)
    torch.testing.assert_close(actual.pixel_values, expected.pixel_values, rtol=0, atol=0)
    if policy == "adaptive":
        assert actual.target_sizes[-2].prod() > actual.target_sizes[-1].prod()


def _tiny_source(path):
    specials = {
        "image_token": "<pic>", "video_token": "<vid>",
        "image_start_token": "<im>", "image_end_token": "</im>",
        "slice_start_token": "<slice>", "slice_end_token": "</slice>",
        "image_id_start_token": "<number>", "image_id_end_token": "</number>",
    }
    words = ["[PAD]", "[BOS]", "[EOS]", "[UNK]", "read", "text", *list(specials.values())[2:]]
    words.extend(f"unused{index}" for index in range(len(words), 62))
    words.extend(["<pic>", "<vid>"])
    backend = Tokenizer(WordLevel({word: index for index, word in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = TokenizersBackend(tokenizer_object=backend, pad_token="[PAD]", bos_token="[BOS]",
                                  eos_token="[EOS]", unk_token="[UNK]", extra_special_tokens=specials)
    processor = MiniCPMOcrProcessor(
        image_processor=MiniCPMOcrImageProcessor(scale_resolution=8, patch_size=2, use_image_id=False),
        video_processor=MiniCPMOcrVideoProcessor(scale_resolution=8, patch_size=2), tokenizer=tokenizer,
        chat_template=("{% for item in messages[0].content %}"
                       "{% if item.type == 'image' %}<pic>{% else %}{{item.text}}{% endif %}"
                       "{% endfor %}{% if enable_thinking %}[BOS]{% endif %}"),
    )
    config = MiniCPMOcrConfig(
        image_token_id=62, video_token_id=63, insert_layer_id=0, image_size=8,
        text_config={"vocab_size": 64, "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2,
                         "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 8, "max_position_embeddings": 64,
                         "layer_types": ["linear_attention", "full_attention"], "linear_num_key_heads": 1,
                         "linear_num_value_heads": 2, "linear_key_head_dim": 8, "linear_value_head_dim": 32,
                         "linear_conv_kernel_dim": 2, "eos_token_id": 2, "pad_token_id": 0},
        vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
                           "image_size": 8, "patch_size": 2},
    )
    MiniCPMOcrForConditionalGeneration(config).save(path)
    processor.save(path)
    config_path = path / "config.json"
    metadata = json.loads(config_path.read_text())
    metadata["auto_map"] = {
        "AutoConfig": "checkpoint_code.MiniCPMOcrConfig",
        "AutoModelForImageTextToText": "checkpoint_code.MiniCPMOcrForConditionalGeneration",
    }
    config_path.write_text(json.dumps(metadata))
    (path / "checkpoint_code.py").write_text("raise AssertionError('checkpoint code was executed')\n")


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_public_ocr_calibration_packs_and_reloads_with_image_conditioning(tmp_path, method):
    torch.manual_seed(5)
    source = tmp_path / "dense"
    subfolder = "published/variant"
    _tiny_source(source / subfolder)
    processor = NativeProcessor.load(source, subfolder=subfolder)
    assert isinstance(processor, MiniCPMOcrProcessor)
    red = Image.new("RGB", (8, 8), "red")
    blue = Image.new("RGB", (8, 8), "blue")
    red_prompt = _conversation(red)
    blue_prompt = _conversation(blue, "text read")
    batch = MiniCPMOcrQModel.prepare_inputs_for_conversations(processor, red_prompt)
    assert batch.target_sizes.tolist() == [[4, 4]]
    assert batch.input_ids.eq(62).sum().item() == 4
    qconfig = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=False))
    options = {'backend': BACKEND.TORCH, 'dtypes': DtypeConfig(compute=torch.bfloat16)}

    with eager_torch_ssm_kernels(), torch.inference_mode():
        model = GPTQModel.load(source, hub=HubConfig(subfolder=subfolder, offline=True), quantization=qconfig, **options)
        rows = [red_prompt, blue_prompt]
        if method is AWQConfig:
            rows = [MiniCPMOcrQModel.prepare_inputs_for_conversations(processor, row) for row in rows]
        model.quantize(CalibrationConfig(dataset=rows, min_length=1), backend=BACKEND.TORCH)
        before = model.model(**batch, use_cache=False).logits
        destination = tmp_path / "packed"
        model.save(destination)
        reloaded = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
        packed = {name for name, layer in reloaded.model.named_modules() if isinstance(layer, BaseQuantLinear)}
        mlp = ("mlp.gate", "mlp.up", "mlp.down")
        slots = [
            (*mlp, "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"),
            (*mlp, "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out"),
        ]
        assert packed == {f"model.language_model.layers.{index}.{name}"
                          for index, names in enumerate(slots) for name in names}
        first_layer = reloaded.model.model.language_model.layers[0]
        assert isinstance(first_layer.linear_attn.in_proj_a, torch.nn.Linear)
        assert isinstance(first_layer.linear_attn.in_proj_b, torch.nn.Linear)
        assert reloaded.model.get_input_embeddings().weight is reloaded.model.lm_head.weight
        assert isinstance(reloaded.processor, MiniCPMOcrProcessor)

        prepared = MiniCPMOcrQModel.prepare_inputs_for_conversations(reloaded.processor, red_prompt)
        for key in batch:
            torch.testing.assert_close(prepared[key], batch[key], rtol=0, atol=0)
        actual = reloaded.model(**prepared, use_cache=False).logits
        torch.testing.assert_close(actual, before, rtol=0, atol=0)
        different_pixels = MiniCPMOcrQModel.prepare_inputs_for_conversations(
            reloaded.processor, _conversation(blue),
        )
        assert not torch.equal(reloaded.model(**different_pixels, use_cache=False).logits, actual)

        prefix = reloaded.model(**prepared, use_cache=True)
        token = prefix.logits[:, -1:].argmax(-1)
        mask = torch.cat((prepared.attention_mask, torch.ones_like(token)), dim=-1)
        with_cache = reloaded.model(input_ids=token, attention_mask=mask, cache=prefix.cache, use_cache=True).logits
        extended = dict(prepared, input_ids=torch.cat((prepared.input_ids, token), dim=-1), attention_mask=mask)
        no_cache = reloaded.model(**extended, use_cache=False).logits[:, -1:]
        torch.testing.assert_close(with_cache, no_cache, rtol=2e-2, atol=1e-2)
