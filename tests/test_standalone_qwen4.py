# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import load_file

from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module", params=["convert", "native_awq"])
def packed(tmp_path_factory, request):
    from gptqmodel.models.ports.qwen4.modeling_qwen4 import Qwen4ForCausalLM
    from tests.test_llama_local_port import save_tokenizer
    from tests.test_qwen4_released_ports import text_config

    root = tmp_path_factory.mktemp("qwen4_dense")
    config = text_config(
        False,
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        indexer_head_dim=16,
        layer_types=["linear_attention", "indexed_attention", "linear_attention"],
        indexer_budget=9,
        indexer_compress_ratio=3,
        output_gate_type="sigmoid",
    )
    torch.manual_seed(932)
    model = Qwen4ForCausalLM(config).half().eval()
    model.save_pretrained(root / "source", max_shard_size="48KB")
    save_tokenizer(root / "source")
    if request.param == "convert":
        _worker("convert", root / "source", "cpu", root / "packed")
    else:
        from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
        from gptqmodel.quantization import AWQConfig

        quant = AWQConfig(bits=4, group_size=32, sym=False, device="cpu", offload_to_disk=False, fallback=None)
        wrapper = GPTQModel.load(
            str(root / "source"), quant, backend=BACKEND.TORCH, dtype=torch.float16, attn_implementation="eager"
        )
        ids = torch.randint(3, 96, (5, 48), generator=torch.Generator().manual_seed(55))
        batches = [{"input_ids": row.tolist(), "attention_mask": [1] * len(row)} for row in ids]
        wrapper.quantize(CalibrationConfig(dataset=batches, min_length=1), backend=BACKEND.AWQ_TORCH)
        wrapper.save(str(root / "packed"))
    return root / "packed"


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_qwen4_compressed_and_recurrent_decoding(packed, tmp_path, device):
    actual, expected = tmp_path / "standalone", tmp_path / "production"
    _worker("standalone", packed, device, actual)
    _worker("reference", packed, device, expected)
    logits = load_file(expected.with_suffix(".safetensors"))["logits"]
    for values in load_file(actual.with_suffix(".safetensors")).values():
        torch.testing.assert_close(values, logits, atol=1e-3, rtol=2e-3)
    assert json.loads(actual.read_text()) == json.loads(expected.read_text())


@torch.inference_mode()
def test_dense_alias_masked_compression(packed, tmp_path):
    from gptqmodel_torch import load_checkpoint

    config = json.loads((packed / "config.json").read_text())
    config["model_type"] = "qwen4_dense_text"
    (tmp_path / "config.json").write_text(json.dumps(config))
    for file in packed.iterdir():
        if file.is_file() and file.name != "config.json":
            (tmp_path / file.name).hardlink_to(file)

    model = load_checkpoint(tmp_path, device="cpu", dtype=torch.float16)
    ids = torch.tensor([[0, 0, 1, 7, 4, 8, 6, 5], [1, 3, 2, 7, 4, 9, 6, 2]])
    valid = ids.ne(0)
    positions = (valid.cumsum(dim=1) - 1).clamp_min(0)
    axes = positions.unsqueeze(0)
    expected = model(ids, position_ids=positions, attention_mask=valid).logits
    cache = None
    pieces = []
    for start, end in ((0, 4), (4, 7), (7, 8)):
        result = model(
            ids[:, start:end],
            position_ids=axes[:, :, start:end],
            attention_mask=valid[:, :end],
            cache=cache,
            use_cache=True,
        )
        pieces.append(result.logits)
        cache = result.cache
    torch.testing.assert_close(torch.cat(pieces, dim=1)[valid], expected[valid], atol=1e-3, rtol=2e-3)
