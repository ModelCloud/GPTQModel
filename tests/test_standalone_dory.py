# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from copy import deepcopy

import pytest
import torch

from tests.test_dory_ergo_local_ports import save_release
from tests.test_standalone_llama import _worker, compare_decoding


@pytest.fixture(scope="module", params=[("per_loop", "convert"), ("last_loop", "convert_gptq_v2")])
def checkpoint(request, tmp_path_factory):
    mode, conversion = request.param
    root = tmp_path_factory.mktemp(f"dory-{mode}")
    torch.manual_seed(311)
    save_release(root / "source", "dory", vocab_size=96, recurrent_kv_cache_mode=mode)
    packed = root / "packed"
    _worker(conversion, root / "source", "cpu", packed)
    return packed


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_dory_packed_logits_and_requests(checkpoint, device, tmp_path):
    compare_decoding(checkpoint, tmp_path, device, atol=4e-3, rtol=4e-3)

    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(checkpoint, device=device)
    assert model.layer_windows == (
        (3, None, None, 3) if model.config["recurrent_kv_cache_mode"] == "per_loop" else (3, None, 3)
    )
    ids = torch.tensor([[3, 7, 5, 13, 14, 15, 17]], device=device)
    with torch.inference_mode():
        value = model(ids[:, :4], use_cache=True)
        cached = model(ids[:, 4:], cache=value.cache, use_cache=True)
        whole = model(ids, use_cache=True)
    torch.testing.assert_close(cached.logits, whole.logits[:, 4:], atol=4e-3, rtol=4e-3)
    for slot, window in enumerate(model.layer_windows):
        for actual, expected in zip(cached.cache.layers[slot], whole.cache.layers[slot], strict=True):
            assert actual.size(2) == (ids.size(1) if window is None else window - 1)
            torch.testing.assert_close(actual, expected, atol=4e-3, rtol=4e-3)


def test_published_dory_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.dory import StandaloneDory, dory_release_names

    schedule = ["sliding_attention", "mlp"] * 3 + ["full_attention", "mlp"]
    config = {
        "model_type": "dory", "architectures": ["DoryForCausalLM"],
        "num_hidden_layers": 72, "layer_types": schedule * 9,
        "n_input_layers": 16, "n_recurrent_layers": 40, "n_output_layers": 16,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
    }
    with torch.device("meta"):
        model = StandaloneDory(config)
        shapes, projections = _source_shapes(model)
    names = dory_release_names(model.config["layers_hidden"])
    inventory = {names.get(key, key): shape for key, shape in shapes.items()}
    digest = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "17a4e2c21181135f7d9a41dd87a4d9e159d4b228041506bb3676bfe6f45a7c13"
    assert (len(inventory), len(projections), len(model.layer_windows)) == (507, 288, 56)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dory_bfloat16_append_chunking_matches_grouped(checkpoint):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(checkpoint, device="cuda", dtype=torch.bfloat16)
    ids = (torch.arange(1028, device="cuda") * 7 + 3).remainder(95)[None]
    positions = (65529 + torch.arange(ids.size(1), device="cuda"))[None]
    with torch.inference_mode():
        prefix = model(ids[:, :1023], position_ids=positions[:, :1023], use_cache=True)
        sequential = deepcopy(prefix.cache)
        grouped = model(ids[:, 1023:], position_ids=positions[:, 1023:], cache=prefix.cache, use_cache=True)
        rows = []
        for index in range(1023, ids.size(1)):
            step = slice(index, index + 1)
            rows.append(model(ids[:, step], position_ids=positions[:, step], cache=sequential, use_cache=True).logits)
    # BF16 reduction order differs between batched and single-token projections,
    # matching the reference implementation's behavior. Keep the check within
    # the same BF16 tolerance used by the decoding tests above.
    torch.testing.assert_close(torch.cat(rows, dim=1), grouped.logits, atol=4e-3, rtol=4e-3)
    for slot in range(len(model.layer_windows)):
        for actual, expected in zip(sequential.layers[slot], grouped.cache.layers[slot], strict=True):
            torch.testing.assert_close(actual, expected, atol=4e-3, rtol=4e-3)
