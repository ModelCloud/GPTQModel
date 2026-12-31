# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise the original MiMo checkpoint and its auxiliary MTP tensors."""

import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module", params=["convert", "calibrate_gptq_v2"])
def packed(request, tmp_path_factory):
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_llama_local_port import save_tokenizer
    from tests.test_mimo_local_port import ASSETS, tiny_model

    folder = tmp_path_factory.mktemp("mimo")
    source = folder / "source"
    model = tiny_model(vocab_size=96, hidden_size=64, intermediate_size=128, num_nextn_predict_layers=2)
    with torch.no_grad():
        for layer in model.model.layers:
            for name in ("q", "k", "v"):
                getattr(layer.self_attn, name).bias.uniform_(-0.1, 0.1)
    model.half().save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="40KB")), save_original_format=False)
    save_tokenizer(source)

    # Retain the published Qwen2 attention metadata and rope_theta spelling.
    config_file = source / "config.json"
    config = json.loads(config_file.read_text())
    released = json.loads((ASSETS / "config.json").read_text())
    config.pop("rope_parameters", None)
    config.update({key: released[key] for key in ("rope_theta", "sliding_window", "use_sliding_window", "auto_map")})
    config_file.write_text(json.dumps(config))
    path = convert_sharded(source, folder / request.param, request.param)

    # MTP remains a dense payload for consumers that implement speculative decoding.
    auxiliary = {key: value for key, value in model.state_dict().items() if key.startswith("model.mtp_layers.")}
    assert len(auxiliary) == 32
    for key, value in checkpoint_tensors(path):
        if key.startswith("model.mtp_layers."):
            torch.testing.assert_close(value, auxiliary.pop(key), rtol=0, atol=0)
    assert not auxiliary
    return path


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_mimo_packed_cached_and_interleaved(packed, tmp_path, device):
    check_packed_moe(packed, tmp_path, device, 14)
