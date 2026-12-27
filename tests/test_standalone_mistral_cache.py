# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import quantize_checkpoint
from tests.test_standalone_checkpoint_io import _dense, legacy_attention_names


@pytest.mark.parametrize("window", [1, 3, 8])
@torch.inference_mode()
def test_window_cache_tracks_absolute_positions_and_releases_prompt_storage(tmp_path, window):
    torch.manual_seed(665)
    directory, weights = _dense(tmp_path)
    weights = legacy_attention_names(weights)
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text())
    config.update(model_type="mistral", sliding_window=window)
    config_path.write_text(json.dumps(config))
    save_file(weights, directory / "model.safetensors")
    model = load_checkpoint(quantize_checkpoint(directory, tmp_path / "packed", group_size=16))

    ids = torch.randint(1, 16, (2, 19))
    padding = torch.ones_like(ids, dtype=torch.bool)
    padding[0, :3] = False
    positions = (padding.long().cumsum(-1) - 1).clamp_min(0)
    valid = padding[:, None, None, :] & torch.ones(19, 19, dtype=torch.bool).tril()
    additive = torch.zeros_like(valid, dtype=model.dtype).masked_fill(~valid, float("-inf"))
    expected = model(ids, position_ids=positions, attention_mask=padding).logits
    cache = None
    start = 0
    for end in (11, 12, 15, 19):
        out = model(ids[:, start:end], position_ids=positions[:, start:end],
                    attention_mask=additive[:, :, start:end, :end], cache=cache, use_cache=True)
        torch.testing.assert_close(out.logits, expected[:, start:end], atol=5e-5, rtol=1e-4)
        cache = out.cache
        assert cache.get_seq_length() == end
        for key, value in cache.layers.values():
            for tensor in (key, value):
                assert tensor.size(-2) == min(end, window - 1)
                assert tensor.untyped_storage().nbytes() == tensor.nbytes
        start = end
