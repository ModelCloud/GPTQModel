# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels
from PIL import Image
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
    SDPAttn,
)
from gptqmodel.models.ports.minicpmv4_7.configuration import MiniCPMV4_7Config, MiniCPMV4_7VisionConfig
from gptqmodel.models.ports.minicpmv4_7.modeling import MiniCPMV4_7ForConditionalGeneration
from gptqmodel.models.ports.minicpmv4_7.processing import MiniCPMV4_7Processor
from gptqmodel.models.ports.native.auto import NativeConfig, NativeModel, NativeProcessor
from gptqmodel.models.ports.native.minicpmv4_6.image_processing_minicpmv4_6 import MiniCPMV4_6ImageProcessor
from gptqmodel.models.ports.native.minicpmv4_6.video_processing_minicpmv4_6 import MiniCPMV4_6VideoProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.utils.model_dequant import _resolve_dense_export_key_fn


RELEASE = Path(__file__).parent / "fixtures/ports/minicpmv4_7/config.json"


def test_released_dense_tensor_inventory():
    config = NativeConfig.build(**json.loads(RELEASE.read_text()))
    assert isinstance(config, MiniCPMV4_7Config)
    assert isinstance(config.vision_config, MiniCPMV4_7VisionConfig)
    with torch.device("meta"):
        model = MiniCPMV4_7ForConditionalGeneration(config)
    assert model.get_input_embeddings().weight is not model.lm_head.weight
    export_key = _resolve_dense_export_key_fn(config.to_dict())
    shapes = {export_key(name): list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert len(shapes) == 780
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == "8e22a1a44b8cfec24dcd2c01c75845c84b7425d761e7f00788a6f34aee233cd9"


@pytest.fixture
def tiny_components():
    tokens = ["[PAD]", "[EOS]", "[UNK]", "follow", "color", "name", "<im>", "</im>", "<slice>", "</slice>",
              "<pic>", "<vid>", "<id>", "</id>"]
    specials = dict(zip(("image_start_token", "image_end_token", "slice_start_token", "slice_end_token",
                         "image_token", "video_token", "image_id_start_token", "image_id_end_token"), tokens[6:]))
    graph = Tokenizer(WordLevel({word: index for index, word in enumerate(tokens)}, unk_token="[UNK]"))
    graph.pre_tokenizer = Whitespace()
    tokenizer = TokenizersBackend(tokenizer_object=graph, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]",
                                  extra_special_tokens=specials)
    processor = MiniCPMV4_7Processor(
        image_processor=MiniCPMV4_6ImageProcessor(scale_resolution=8, patch_size=2, use_image_id=False),
        video_processor=MiniCPMV4_6VideoProcessor(scale_resolution=8, patch_size=2), tokenizer=tokenizer,
    )
    config = MiniCPMV4_7Config(
        image_token_id=10, video_token_id=11, image_start_id=6, image_end_id=7, slice_start_id=8, slice_end_id=9,
        newline_id=14, insert_layer_id=0, image_size=8, pad_token_id=0, eos_token_id=1,
        text_config={"vocab_size": 32, "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2,
                     "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "max_position_embeddings": 96,
                     "layer_types": ["linear_attention", "full_attention"], "linear_num_key_heads": 1,
                     "linear_num_value_heads": 2, "linear_key_head_dim": 8, "linear_value_head_dim": 32,
                     "linear_conv_kernel_dim": 2, "eos_token_id": 1, "pad_token_id": 0,
                     "rope_parameters": {"mrope_section": [1, 1, 2], "partial_rotary_factor": 1.0}},
        vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
                       "image_size": 8, "patch_size": 2},
    )
    return config, processor


def test_canvas_corners_align_thumbnail_and_detail_slices(tiny_components):
    config, _ = tiny_components
    model = NativeModel.build(config)
    thumb = [6, *([10] * 4), 7]
    tile = [8, *([10] * 4), 9]
    tokens = [5, *thumb, *tile, *tile, 14, *tile, *tile, 4]
    prompt = torch.tensor([tokens, [0] * (len(tokens) - 2) + [5, 4]])
    positions, delta = model.get_rope_index(
        prompt, target_sizes=torch.tensor([[4, 4]] * 5), downsample_mode="4x", attention_mask=prompt.ne(0),
    )
    assert positions[:, 0, 1:7].tolist() == [[1] * 6, [0, 1, 1, 4, 4, 5], [0, 1, 4, 1, 4, 5]]
    assert positions[:, 0, 7:13].tolist() == [[1] * 6, [1, 1, 1, 2, 2, 2], [1, 1, 2, 1, 2, 2]]
    assert positions[:, 0, 13:20].tolist() == [[1] * 7, [1, 1, 1, 2, 2, 2, 2], [3, 3, 4, 3, 4, 4, 5]]
    assert positions[:, 0, -2:].tolist() == [[1, 6], [4, 6], [4, 6]]
    assert positions[:, 1, -2:].tolist() == [[0, 1]] * 3
    assert positions[:, 1, :-2].count_nonzero() == 0
    assert delta.tolist() == [[7 - len(tokens)], [0]]
    with pytest.raises(ValueError, match="Missing MiniCPM-V 4.7 patch grid"):
        model.get_rope_index(prompt, target_sizes=torch.tensor([[4, 4]]), downsample_mode="4x")


def test_cache_delta_follows_padded_image_and_video_rows(tiny_components):
    torch.manual_seed(5)
    config, processor = tiny_components
    model = MiniCPMV4_7ForConditionalGeneration(config).eval()
    picture = Image.new("RGB", (8, 8), "red")
    video = np.stack([np.asarray(picture), np.asarray(Image.new("RGB", (8, 8), "blue"))])
    batch = processor(images=[picture], videos=[video], text=["name <pic>", "name name <vid>"],
                      do_sample_frames=False)
    assert batch.attention_mask[0, 0] == 0
    assert batch.mm_token_type_ids.max(-1).values.tolist() == [1, 2]
    assert (batch.input_ids == 12).sum() == 0  # Videos carry no image identifier.
    with pytest.raises(ValueError, match="same as the number of images"):
        processor(images=[picture], text="name color")
    token = torch.tensor([[3], [3]])
    mask = torch.cat((batch.attention_mask, torch.ones_like(token)), dim=-1)
    extended = dict(batch, input_ids=torch.cat((batch.input_ids, token), dim=-1), attention_mask=mask,
                    mm_token_type_ids=torch.cat((batch.mm_token_type_ids, torch.zeros_like(token)), dim=-1))
    with eager_torch_ssm_kernels(), torch.inference_mode():
        prefix = model(**batch, use_cache=True)
        cache = prefix.cache
        delta = cache.multimodal_rope_delta.clone()
        assert delta[0] != delta[1]
        separate = model(input_ids=torch.tensor([[3, 4]]), use_cache=True).cache
        assert separate.multimodal_rope_delta is None
        order = torch.tensor([1, 0])
        cache.reorder_cache(order)
        cache.reorder_cache(torch.tensor([0, 0, 1, 1]))
        cache.reorder_cache(torch.tensor([0, 2]))
        torch.testing.assert_close(cache.multimodal_rope_delta, delta[order])
        cached = model(input_ids=token, attention_mask=mask[order], cache=cache, use_cache=True).logits
        dense = model(**extended, use_cache=False).logits[order, -1:]
        torch.testing.assert_close(cached, dense, atol=4e-6, rtol=2e-5)
        cache.reset()
        assert cache.multimodal_rope_delta is None
        reused = model(input_ids=torch.tensor([[3, 4], [5, 4]]), cache=cache, use_cache=True).logits
        fresh = model(input_ids=torch.tensor([[3, 4], [5, 4]]), use_cache=False).logits
        torch.testing.assert_close(reused, fresh)
        cached_ids = model.generate(**batch, use_cache=True, do_sample=False, pad_token_id=0, max_new_tokens=3)
        full_ids = model.generate(**batch, use_cache=False, do_sample=False, pad_token_id=0, max_new_tokens=3)
        torch.testing.assert_close(cached_ids, full_ids)
        static_ids = model.generate(
            **batch, cache_implementation="static", disable_compile=True, do_sample=False, pad_token_id=0,
            max_new_tokens=3,
        )
        torch.testing.assert_close(static_ids, full_ids)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_offline_quantization_keeps_canvas_processor_and_untied_weights(tmp_path, tiny_components, method):
    torch.manual_seed(5)
    config, processor = tiny_components
    source = tmp_path / "source"
    subfolder = "published/1b"
    MiniCPMV4_7ForConditionalGeneration(config).save(source / subfolder)
    processor.save(source / subfolder)
    loaded = NativeProcessor.load(source, subfolder=subfolder, local_files_only=True)
    assert isinstance(loaded, MiniCPMV4_7Processor)
    rows = [dict(loaded(images=[Image.new("RGB", (8, 8), color)], text="name <pic> color"))
            for color in ("red", "green")]
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=False))
    options = {'backend': BACKEND.TORCH, 'dtypes': DtypeConfig(compute=torch.bfloat16), 'attn': SDPAttn()}
    with eager_torch_ssm_kernels(), torch.inference_mode():
        packed = GPTQModel.load(source, hub=HubConfig(subfolder=subfolder, offline=True), quantization=quant, **options)
        packed.quantize(CalibrationConfig(dataset=rows, min_length=1), backend=BACKEND.TORCH)
        before = packed.model(**rows[0], use_cache=False).logits
        destination = tmp_path / "packed"
        packed.save(destination)
        reloaded = GPTQModel.load(destination, hub=HubConfig(offline=True), placement=PlacementConfig(device="cpu"), **options)
        assert isinstance(reloaded.processor, MiniCPMV4_7Processor)
        assert reloaded.model.get_input_embeddings().weight is not reloaded.model.lm_head.weight
        paths = {name for name, layer in reloaded.model.named_modules() if isinstance(layer, BaseQuantLinear)}
        mlp = ("mlp.gate", "mlp.up", "mlp.down")
        slots = [(*mlp, "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"),
                 (*mlp, "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out")]
        assert paths == {f"model.language_model.layers.{i}.{path}" for i, group in enumerate(slots) for path in group}
        after = reloaded.model(**rows[0], use_cache=False).logits
        torch.testing.assert_close(before, after, atol=0, rtol=0)
        assert not torch.equal(after, reloaded.model(**rows[1], use_cache=False).logits)
