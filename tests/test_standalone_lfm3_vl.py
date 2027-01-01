# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel import SaveConfig, ShardConfig


def _source(root):
    from tests.test_lfm3_vl_local_port import legacy_checkpoint_state, media_inputs, native_model, tiny_processor

    source = root / "source"
    native = native_model().half()
    native.config.eos_token_id = None
    native.config.text_config.eos_token_id = None
    native.generation_config.eos_token_id = None
    native.config.auto_map = {"AutoModelForImageTextToText": "missing.Model"}
    native.save(source, state_dict=legacy_checkpoint_state(native), config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="16KB")))
    processor = tiny_processor()
    processor.save(source)
    image = dict(media_inputs(processor, "image"))
    video = dict(media_inputs(processor, "video"))
    mixed = {
        **image, **video,
        "input_ids": torch.cat((image["input_ids"], video["input_ids"]), dim=1),
        "attention_mask": torch.cat((image["attention_mask"], video["attention_mask"]), dim=1),
    }
    for index, prompt in enumerate((image, video, mixed)):
        save_file({key: tensor.contiguous() for key, tensor in prompt.items()}, root / f"prompt{index}.safetensors")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_lfm3_vl_packed_image_and_video(tmp_path, device):
    _source(tmp_path)
    for mode in ("standalone", "reference"):
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_gemma4_unified", mode, str(tmp_path), device],
            check=True, timeout=180,
        )
    actual, expected = (load_file(tmp_path / f"{mode}.safetensors") for mode in ("standalone", "reference"))
    for name in expected:
        torch.testing.assert_close(
            actual[name], expected[name], atol=0 if name == "tokens" else 0.0025, rtol=0 if name == "tokens" else 0.004,
        )


def test_lfm3_vl_checkpoint_names():
    from gptqmodel_torch.checkpoint import CheckpointIndexView, _source_shapes
    from gptqmodel_torch.lfm3_vl import StandaloneLfm3Vl

    path = Path(__file__).parent / "fixtures/ports/lfm3_vl/checkpoint_config.json"
    config = json.loads(path.read_text())
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True}
    with torch.device("meta"):
        model = StandaloneLfm3Vl(config)
    shapes, packed = _source_shapes(model)
    del shapes["lm_head.weight"]
    release = {}
    for name, shape in shapes.items():
        name = name.replace(".g_proj.", ".gate_proj.")
        if name.startswith("model.vision_tower."):
            name = name.replace(".patch_embed.", ".patchifier.").replace(".q_norm.", ".q_layernorm.")
            name = name.replace(".k_norm.", ".k_layernorm.")
        release[name] = shape
    assert model.normalize_checkpoint_index(CheckpointIndexView(release)).refs == shapes
    assert len(release) == 424 and len(packed) == 142
    digest = hashlib.sha256(json.dumps(release, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "88032d932236bec6dae859d25cb938b3391ef35aa0528ca6ec16682e2628e88b"
