# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.port_assets import read_port_asset
from tests.test_qwen_drive_local_port import FIXTURES, media_inputs, tiny_config
from tests.test_standalone_beam import unpack_weights


def test_public_qwen_drive_standalone_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping
    from gptqmodel_torch.llama import decoder_class

    config = json.loads(read_port_asset(FIXTURES / "released_config.json"))
    config["quantization_config"] = {"bits": 4, "group_size": 128, "quant_method": "gptq", "checkpoint_format": "gptq_v2"}
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    actual = {model.checkpoint_export_key(key): list(shape) for key, shape in shapes.items()}
    lm_head_shape = actual.pop("vlm.lm_head.weight")
    assert lm_head_shape == actual["vlm.model.language_model.token_embedding.weight"]
    header = json.loads(read_port_asset(FIXTURES / "released_header.json"))
    released = {key: info["shape"] for key, info in header.items() if key != "__metadata__"}
    renames = native_checkpoint_key_mapping(actual, released)
    assert actual == {renames.get(key, key): shape for key, shape in released.items()}
    assert len(projections) == 200


@pytest.mark.parametrize("mode", ["gemm", "gptq_v2", "calibrated"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_qwen_drive_native_checkpoint_and_dispatch(tmp_path, mode, device):
    from gptqmodel.models.ports.qwen_drive import QwenDriveForConditionalGeneration
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    torch.manual_seed(11)
    config = tiny_config()
    config.vlm_config.tie_word_embeddings = config.tie_word_embeddings = True
    config._attn_implementation = "eager"
    oracle = QwenDriveForConditionalGeneration(config).eval()
    source = tmp_path / "raw"
    oracle.save(dst=source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")))
    rows = [media_inputs("image"), media_inputs("video"), {"input_ids": torch.tensor([[1, 5, 12, 13]])}]
    fmt = "gptq_v2" if mode == "calibrated" else mode
    packed = quantize_checkpoint(source, tmp_path / "packed", group_size=16, checkpoint_format=fmt,
                                 calibration_data=rows if mode == "calibrated" else None)
    tensors = dict(checkpoint_tensors(packed))
    assert tensors and all(key.startswith("vlm.") for key in tensors)
    assert "vlm.model.language_model.layers.0.linear_attn.in_proj_qkv.qweight" in tensors
    dequantized = unpack_weights(tensors, fmt, 16, torch.float32)
    dequantized["vlm.lm_head.weight"] = dequantized["vlm.model.language_model.token_embedding.weight"]
    oracle.load_state_dict(dequantized)
    oracle.to(device)
    model = load_checkpoint(packed, device=device)
    assert model.config["model_type"] == "qwen_drive"
    assert model.lm_head.weight is model.get_input_embeddings().weight
    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    expected = [[], [], []]
    with eager_torch_ssm_kernels():
        for label, row in enumerate(rows):
            tokens = row["input_ids"].to(device)
            full = {key: val.to(device) for key, val in row.items() if key != "input_ids"}
            result = model(tokens, **full, use_cache=True)
            ref = oracle(tokens, **full, use_cache=True)
            for _ in range(3):
                torch.testing.assert_close(result.logits, ref.logits, atol=6e-5, rtol=3e-4)
                token = ref.logits[:, -1].argmax(-1).unsqueeze(1)
                expected[label].append(int(token))
                result = model(token, cache=result.cache, use_cache=True)
                ref = oracle(token, cache=ref.cache, use_cache=True)
            dispatcher.submit(label, tokens[0].tolist(), max_new_tokens=3, processor_inputs=full or None)
    received = [[], [], []]
    for _ in range(12):
        for label, token, _ in dispatcher.step():
            received[label].append(token)
    assert received == expected
