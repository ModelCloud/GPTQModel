# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from datashoal import SafeTensors
from test_standalone_qwen2_5_omni import _dequantize

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


@pytest.fixture(scope="module")
def minicpmv46_source(tmp_path_factory):
    from transformers import MiniCPMV4_6Config, MiniCPMV4_6ForConditionalGeneration

    config = MiniCPMV4_6Config(
        text_config={
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 8,
            "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4, "vocab_size": 64,
            "layer_types": ["linear_attention", "full_attention"], "tie_word_embeddings": True,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000., "partial_rotary_factor": 0.25},
        },
        vision_config={
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
            "image_size": 16, "patch_size": 2, "num_channels": 3,
        },
        insert_layer_id=0, image_token_id=62, video_token_id=63, tie_word_embeddings=True,
    )
    torch.manual_seed(119)
    model = MiniCPMV4_6ForConditionalGeneration._from_config(config, attn_implementation="sdpa").eval()
    root = tmp_path_factory.mktemp("minicpmv46")
    (root / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    state = {name: tensor.contiguous() for name, tensor in model.state_dict().items() if name != "lm_head.weight"}
    SafeTensors.save(root / "model.safetensors", state)
    return root, config


@pytest.mark.parametrize("fmt", ("gemm", "gptq_v2", "calibrated"))
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
@torch.inference_mode()
def test_packed_minicpmv46_prepared_image_and_video(minicpmv46_source, fmt, device):
    from transformers import MiniCPMV4_6ForConditionalGeneration

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint
    from gptqmodel_torch.vision_patches import pack_image_tiles

    root, config = minicpmv46_source
    group = 16
    pixels = torch.linspace(-1, 1, 3 * 8 * 16).reshape(3, 8, 16)
    options = {}
    if fmt == "calibrated":
        image, image_sizes = pack_image_tiles([pixels], (2, 2))
        video, video_sizes = pack_image_tiles([pixels.transpose(-2, -1)], (2, 2))
        options = {"calibration_data": [[1, 7, 4, 6], {
            "input_ids": [[1, 6, 62, 62, 11, 63, 63, 9]],
            "pixel_values": image, "target_sizes": image_sizes,
            "pixel_values_videos": video, "target_sizes_videos": video_sizes,
        }], "desc_act": True}
    packed = quantize_checkpoint(
        root, root / f"{fmt}-{device}", group_size=group,
        checkpoint_format="gemm" if fmt == "gemm" else "gptq_v2", **options,
    )
    with SafeTensors.load(packed / "model.safetensors") as archive:
        state = {key: archive.torch(key) for key in archive.wire.tensors}
    dense = {key: value for key, value in state.items() if not key.endswith((".qweight", ".qzeros", ".scales", ".g_idx"))}
    for name in state:
        if name.endswith(".qweight"):
            projection = name.removesuffix(".qweight")
            dense[projection + ".weight"] = _dequantize(state, projection, fmt == "gemm", group)
    dense["lm_head.weight"] = dense["model.language_model.token_embedding.weight"]
    from tests.test_standalone_llama import released_state_dict

    oracle = MiniCPMV4_6ForConditionalGeneration._from_config(config, attn_implementation="sdpa").eval()
    oracle.load_state_dict(released_state_dict(oracle, dense))
    oracle.to(device)
    model = load_checkpoint(packed, device=device)
    pixels = pixels.to(device)
    image = model.prepare_tiles([pixels])
    video = model.prepare_tiles([pixels.transpose(-2, -1)])
    for mode, count in (("16x", 2), ("4x", 8)):
        prompt = [1, 6, *([62] * count), 11, *([63] * count), 9]
        ids = torch.tensor([prompt], device=device)
        media = dict(image, pixel_values_videos=video["pixel_values"], target_sizes_videos=video["target_sizes"],
                     downsample_mode=mode)
        expected = oracle(ids, use_cache=True, **media)
        actual = model(ids, use_cache=True, **media)
        torch.testing.assert_close(actual.logits, expected.logits, atol=5e-5, rtol=3e-4)
        append = torch.tensor([[17, 18]], device=device)
        want = oracle(append, cache=expected.cache, use_cache=True).logits
        have = model(append, cache=actual.cache, use_cache=True).logits
        torch.testing.assert_close(have, want, atol=5e-5, rtol=3e-4)
        queue = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=1))
        queue.submit("media", prompt, max_new_tokens=1, processor_inputs=media)
        assert queue.step() == [("media", int(actual.logits[0, -1].argmax()), True)]
