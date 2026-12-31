# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_qwen2_vl_local_port import _tiny_tokenizer, native_model, tiny_config


_PROMPT = "a<|vision_start|><|image_pad|><|vision_end|>b<|vision_start|><|image_pad|><|vision_end|>c"


def _images():
    rng = torch.Generator().manual_seed(52)
    return [torch.randint(256, shape, generator=rng, dtype=torch.uint8) for shape in ((3, 7, 9), (3, 24, 13))]


@pytest.mark.parametrize("family,patch,mean", [
    ("qwen2_vl", 2, [0.48145466, 0.4578275, 0.40821073]),
    ("qwen3_5", 4, [0.5, 0.5, 0.5]),
    ("sensenova_loop", 16, [0.5, 0.5, 0.5]),
])
def test_qwen_raw_image_processor_matches_reference(tmp_path, family, patch, mean):
    from gptqmodel.models.ports.native.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from gptqmodel_torch.qwen_image import QwenVLImageProcessor

    vision = {"patch_size": patch, "spatial_merge_size": 2, "temporal_patch_size": 2}
    area = max(8, patch * 2)**2
    processor = {"patch_size": patch, "merge_size": 2, "temporal_patch_size": 2, "image_mean": mean,
                 "size": {"shortest_edge": area, "longest_edge": area * 4}}
    tok = _tiny_tokenizer("")
    tok.save(tmp_path)
    if family == "qwen2_vl":
        asset = tmp_path / "tokenizer.json"
        tokenizer = json.loads(asset.read_text())
        (tmp_path / "vocab.json").write_text(json.dumps(tokenizer["model"]["vocab"]))
        (tmp_path / "merges.txt").write_text("")
        added = tokenizer["added_tokens"]
        tokenizer["added_tokens"] = [token for token in added if token["id"] < 60]
        asset.write_text(json.dumps(tokenizer))
        settings = tmp_path / "tokenizer_config.json"
        config = json.loads(settings.read_text())
        config.update(tokenizer_class="Qwen2Tokenizer", clean_up_tokenization_spaces=False)
        config["added_tokens_decoder"] = {
            str(token["id"]): {key: value for key, value in token.items() if key != "id"} for token in added
        }
        settings.write_text(json.dumps(config))
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": family, "image_token_id": 60, "vision_config": vision,
    }))
    metadata = processor if family == "qwen2_vl" else {"image_processor": processor}
    filename = "preprocessor_config.json" if family == "qwen2_vl" else "processor_config.json"
    (tmp_path / filename).write_text(json.dumps(metadata))
    raw = QwenVLImageProcessor.load(src=tmp_path)
    images = _images()
    if family == "qwen3_5":
        images[-1] = torch.full((3, 65, 65), 37, dtype=torch.uint8)
    actual = raw(_PROMPT, images=images, add_special_tokens=False)
    expected = Qwen2VLImageProcessor(**processor)(images, return_tensors="pt")
    torch.testing.assert_close(actual["image_grid_thw"], expected["image_grid_thw"], atol=0, rtol=0)
    torch.testing.assert_close(actual["pixel_values"], expected["pixel_values"], atol=0, rtol=0)
    if family == "qwen3_5":
        assert actual["image_grid_thw"][-1].tolist() == [1, 4, 4]
    counts = [int(t * h * w) // 4 for t, h, w in expected["image_grid_thw"].tolist()]
    ids = tok.encode(
        "a<|vision_start|>" + "<|image_pad|>" * counts[0] + "<|vision_end|>b<|vision_start|>"
        + "<|image_pad|>" * counts[1] + "<|vision_end|>c",
        add_special_tokens=False,
    )
    assert actual["input_ids"].tolist() == [ids]
    assert actual["mm_token_type_ids"].tolist() == [[int(token == 60) for token in ids]]
    with pytest.raises(ValueError, match="one image per"):
        raw(_PROMPT, images=images[:1])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_qwen_raw_image_packed_decode_and_dispatch(tmp_path, device):
    from gptqmodel.models.ports.native.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint
    from gptqmodel_torch.qwen_image import QwenVLImageProcessor

    torch.manual_seed(14)
    config = tiny_config()
    source = tmp_path / "raw"
    native_model(config).save(source)
    _tiny_tokenizer("").save(source)
    metadata = {"patch_size": 2, "merge_size": 2, "temporal_patch_size": 2,
                "size": {"shortest_edge": 64, "longest_edge": 192}}
    (source / "preprocessor_config.json").write_text(json.dumps(metadata))
    prepare = QwenVLImageProcessor.load(src=source)
    rows = [prepare(_PROMPT, images=items) for items in (_images(), list(reversed(_images())))]
    target = quantize_checkpoint(source, tmp_path / "packed", checkpoint_format="gptq_v2", group_size=16)
    reloaded = QwenVLImageProcessor.load(src=target)(_PROMPT, images=_images())
    assert all(torch.equal(value, reloaded[key]) for key, value in rows[0].items())
    model = load_checkpoint(target, device=device, dtype=torch.float32)
    oracle = Qwen2VLImageProcessor(**metadata)
    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    expected = {}
    for label, row in enumerate(rows):
        options = {key: value.to(device) for key, value in row.items()}
        items = _images() if label == 0 else list(reversed(_images()))
        patches = {key: value.to(device) for key, value in oracle(items, return_tensors="pt").items()}
        ref_out = model(**(options | patches), use_cache=True)
        out = model(**options, use_cache=True)
        torch.testing.assert_close(out.logits, ref_out.logits, atol=0, rtol=0)
        ids = options.pop("input_ids")
        options.pop("attention_mask")
        dispatch.submit(label, ids[0].tolist(), processor_inputs=options, max_new_tokens=1)
        expected[label] = ref_out.logits[:, -1].argmax(-1).item()
    assert {label: token for label, token, _ in dispatch.step()} == expected
