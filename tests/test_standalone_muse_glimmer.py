# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_beam import unpack_weights


_RELEASE = Path(__file__).parent / "fixtures/ports/muse_glimmer/released_config.json"


def test_muse_glimmer_released_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    config = json.loads(_RELEASE.read_text())
    config["quantization_config"] = {"bits": 4, "group_size": 128, "quant_method": "awq", "checkpoint_format": "gemm"}
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    inventory = {model.checkpoint_export_key(name): list(shape) for name, shape in shapes.items()}
    # Canonical name/shape map from the two publisher shard headers at 1297fd7d.
    canonical = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    assert len(inventory) == 1436
    assert len(projections) == 416
    assert hashlib.sha256(canonical).hexdigest() == "c6a1324ec62e5adca8ed2ebb0d654c808c61fe1cfdeda7bc341db10f9ae19f81"


def _tiny_config():
    config = json.loads(_RELEASE.read_text())
    config.update(image_token_id=124, video_token_id=125, out_hidden_size=128, projector_hidden_size=32)
    config["text_config"].update(
        vocab_size=128, hidden_size=48, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0], sliding_window=4, eos_token_id=3, bos_token_id=1,
    )
    config["vision_config"].update(
        hidden_size=32, intermediate_size=48, num_attention_heads=2, num_hidden_layers=2,
        layer_types=["window_attention", "full_attention"], pos_emb_height=4, pos_emb_width=3, patch_size=2,
    )
    return config


@pytest.mark.parametrize("mode", ["gemm", "gptq_v2", "calibrated"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_muse_glimmer_packed_media_and_dispatch(tmp_path, mode, device):
    from gptqmodel.models.ports.native.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from gptqmodel.models.ports.native.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    torch.manual_seed(37)
    config = MuseGlimmerConfig.from_dict(_tiny_config())
    config._attn_implementation = "eager"
    oracle = MuseGlimmerForConditionalGeneration(config).eval()
    source = tmp_path / "source"
    oracle.save(dst=source)
    rows = [
        {"input_ids": torch.tensor([[1, 124, 124, 124, 124, 124, 124, 11]]),
         "pixel_values": torch.randn(24, 24), "image_grid_thw": torch.tensor([[1, 4, 6]])},
        {"input_ids": torch.tensor([[1, 125, 125, 125, 125, 15, 17]]),
         "pixel_values_videos": torch.randn(16, 24), "video_grid_thw": torch.tensor([[2, 2, 4]])},
        {"input_ids": torch.tensor([[1, 2, 13, 19, 23, 27, 29]])},
        {"input_ids": torch.tensor([[1, 2, 13, 19, 23, 27, 31]])},
    ]
    fmt = "gptq_v2" if mode == "calibrated" else mode
    packed = quantize_checkpoint(
        source, tmp_path / "packed", checkpoint_format=fmt, group_size=16,
        calibration_data=rows if mode == "calibrated" else None,
    )
    tensors = dict(checkpoint_tensors(packed))
    assert "model.vision_tower.layers.0.attn.q_proj.weight" in tensors
    assert "model.language_model.layers.0.self_attn.gate.qweight" in tensors
    from gptqmodel_torch.attention_keys import canonicalize_attn_key
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf, canonicalize_container_key

    oracle.load_state_dict(
        {
            canonicalize_checkpoint_leaf(canonicalize_attn_key(canonicalize_container_key(name))): value
            for name, value in unpack_weights(tensors, fmt, 16, torch.float32).items()
        },
        strict=True,
    )
    oracle.to(device)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=4))
    rows = [{key: tensor.to(device) for key, tensor in row.items()} for row in rows]
    expected = []
    for label, row in enumerate(rows[:3]):
        ids = row["input_ids"]
        media = {key: value for key, value in row.items() if key != "input_ids"}
        out, ref = model(**row, use_cache=True), oracle(**row, use_cache=True)
        tokens = []
        for _ in range(3):
            torch.testing.assert_close(out.logits, ref.logits, atol=2e-5, rtol=8e-5)
            token = ref.logits[:, -1].argmax(-1).unsqueeze(-1)
            tokens.append(int(token))
            out = model(token, cache=out.cache, use_cache=True)
            ref = oracle(token, cache=ref.cache, use_cache=True)
        expected.append(tokens)
        dispatch.submit(label, ids[0].tolist(), processor_inputs=media or None, max_new_tokens=3)
    received = [[], [], []]
    for _ in range(12):
        for label, token, _ in dispatch.step():
            received[label].append(token)
    assert received == expected

    ids = rows[-1]["input_ids"]
    ref = oracle(ids, use_cache=True).logits[:, -1].argmax(-1)
    dispatch.submit(3, ids[0].tolist(), max_new_tokens=1)
    dispatch._admit()
    assert dispatch._active[3].position == 6
    assert dispatch.step()[0][:2] == (3, int(ref))
