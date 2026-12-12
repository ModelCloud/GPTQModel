# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise MiniMax M2's released FP8 layout, packed inference, and paged decoding."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors

from tests.test_standalone_llama import _worker
from tests.test_standalone_mixtral import check_packed_moe


def _reference_block_fp8(weight, block, scale_range):
    rows, columns = weight.shape
    grid = ((rows + block - 1) // block, columns // block)
    scales = torch.linspace(*scale_range, grid[0] * grid[1]).reshape(grid)
    expanded = scales.repeat_interleave(block, 0).repeat_interleave(block, 1)[:rows]
    codes = (weight.float() / expanded).to(torch.float8_e4m3fn)
    return codes, scales, (codes.float() * expanded).bfloat16()


@pytest.mark.parametrize("segment", [None, 5], ids=["continuous", "head_aligned"])
def test_block_fp8_reads_only_the_needed_rows(segment):
    from dataclasses import dataclass

    from gptqmodel_torch.checkpoint import CheckpointIndexView
    from gptqmodel_torch.fp8_checkpoint import dequantize_block_fp8_index

    @dataclass
    class MemoryRef:
        tensor: torch.Tensor
        calls: list

        @property
        def shape(self):
            return self.tensor.shape

        @property
        def dtype(self):
            return self.tensor.dtype

        def load(self, *, rows):
            self.calls.append(rows)
            return self.tensor[slice(*rows)]

    bits = torch.arange(80).reshape(10, 8).to(torch.float8_e4m3fn)
    blocks = 3 if segment is None else 4
    scales = torch.arange(2 * blocks, dtype=torch.float32).reshape(blocks, 2)
    weight = MemoryRef(bits, [])
    scale = MemoryRef(scales, [])
    name = "weight"
    index = CheckpointIndexView({name: weight, name + "_scale_inv": scale})
    layout = {name: segment} if segment is not None else None
    ref = dequantize_block_fp8_index(index, {name}, (4, 4), row_segments=layout).refs[name]
    if segment is None:
        row_scales = scales.repeat_interleave(4, 0)[:10]
    else:
        row_scales = torch.cat([head.repeat_interleave(4, 0)[:5] for head in scales.split(2)])
    expected = (bits.float() * row_scales.repeat_interleave(4, 1)).bfloat16()
    torch.testing.assert_close(ref.load(rows=(3, 9)), expected[3:9], rtol=0, atol=0)
    torch.testing.assert_close(ref.load(rows=(8, 10)), expected[8:], rtol=0, atol=0)
    assert weight.calls == [(3, 9), (8, 10)]
    assert scale.calls == [(0, 3), (2, blocks)]

    scales[-1, 1] = -1
    with pytest.raises(ValueError, match="finite nonnegative"):
        ref.load(rows=(8, 10))
    scale.tensor = scales[:2]
    with pytest.raises(ValueError, match="missing or invalid"):
        dequantize_block_fp8_index(index, {name}, (4, 4))


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    from gptqmodel.models.ports.native.minimax_m2.configuration_minimax_m2 import MiniMaxM2Config
    from gptqmodel.models.ports.native.minimax_m2.modeling_minimax_m2 import MiniMaxM2ForCausalLM
    from tests.test_llama_local_port import save_tokenizer
    from tests.test_minimax_m2_local_port import source_state

    root = tmp_path_factory.mktemp("minimax-m2")
    ckpt_config = {
        "model_type": "minimax_m2", "architectures": ["MiniMaxM2ForCausalLM"], "use_qk_norm": True,
        "vocab_size": 96, "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "rotary_dim": 8, "intermediate_size": 64,
        "num_local_experts": 4, "num_experts_per_tok": 2, "bos_token_id": 1, "eos_token_id": 2,
    }
    torch.manual_seed(4323)
    reference = MiniMaxM2ForCausalLM(MiniMaxM2Config(**ckpt_config)).eval().bfloat16()
    with torch.no_grad():
        for layer in reference.model.layers:
            layer.mlp.e_score_correction_bias.copy_(torch.tensor([0.23, -0.23, -0.03, 0.03]))
    dense, encoded = {}, {}
    for name, weight in source_state(reference).items():
        if weight.ndim != 2 or (".experts." not in name and ".self_attn." not in name):
            dense[name] = weight.float() if name.endswith(".e_score_correction_bias") else weight
            encoded[name] = dense[name]
            continue
        encoded[name], encoded[name + "_scale_inv"], dense[name] = _reference_block_fp8(weight, 32, (0.012, 0.045))

    for name, weights in (("dense", dense), ("fp8", encoded)):
        source = root / name
        source.mkdir()
        config = {**ckpt_config, "auto_map": {"AutoModelForCausalLM": "missing.Model"}}
        if name == "fp8":
            config["quantization_config"] = {
                "quant_method": "fp8", "fmt": "float8_e4m3fn", "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
            }
        (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
        shards = [{}, {}]
        for index, (key, weight) in enumerate(sorted(weights.items())):
            shards[index % 2][key] = weight.contiguous().clone()
        paths = {}
        for number, shard in enumerate(shards, start=1):
            filename = f"model-{number:05d}-of-00002.safetensors"
            SafeTensors.save(source / filename, shard)
            paths.update(dict.fromkeys(shard, filename))
        index = {"weight_map": paths}
        (source / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
        save_tokenizer(source)
    return root


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"], ids=["awq", "gptq-v2"])
def packed(sources, request):
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    direct = sources / (request.param + "-fp8")
    expanded = sources / (request.param + "-dense")
    _worker(request.param, sources / "fp8", "cpu", direct)
    _worker(request.param, sources / "dense", "cpu", expanded)
    a, b = (dict(checkpoint_tensors(path)) for path in (direct, expanded))
    assert set(a) == set(b)
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
    return direct


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_minimax_m2_packed_prefill_and_dispatch(packed, tmp_path, device):
    check_packed_moe(packed, tmp_path, device, projection_count=2 * (4 + 3 * 4), attention="sdpa")


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_minimax_m2_correction_changes_only_stable_selection(device):
    from gptqmodel_torch.minimax_m2 import _MiniMaxExperts

    config = {"hidden_size": 16, "intermediate_size": 16, "local_experts": 4, "experts_per_token": 2}
    module = _MiniMaxExperts(config, None).to(device)
    module.e_score_correction_bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.4], device=device))
    weights, ids = module.route(torch.tensor([[0.0, 0.0, 0.0, -1.0]], dtype=torch.bfloat16, device=device))
    assert ids.tolist() == [[3, 0]]
    sigmoid = torch.tensor([-1.0, 0.0], device=device).sigmoid()
    torch.testing.assert_close(weights[0], sigmoid / sigmoid.sum(), rtol=0, atol=0)


def test_minimax_m2_released_shape_manifest():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.minimax_m2 import StandaloneMiniMaxM2

    fixture = Path(__file__).parent / "fixtures/ports/minimax_m2/minimax_m2_released_config.json"
    config = json.loads(fixture.read_text(encoding="utf-8"))
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128}
    with torch.device("meta"):
        model = StandaloneMiniMaxM2(config)
    shapes, quantized = _source_shapes(model)
    assert len(quantized) == 62 * (4 + 3 * 256)
    keys = {}
    for name, shape in shapes.items():
        # Runtime leaves are canonical; the released checkpoint keeps
        # ``embed_tokens``/``q_proj``/``block_sparse_moe.gate``/``w1|w3|w2``.
        key = (
            name.replace(".token_embedding.", ".embed_tokens.")
            .replace(".self_attn.q.", ".self_attn.q_proj.")
            .replace(".self_attn.k.", ".self_attn.k_proj.")
            .replace(".self_attn.v.", ".self_attn.v_proj.")
            .replace(".self_attn.out.", ".self_attn.o_proj.")
            .replace(".mlp.", ".block_sparse_moe.")
            .replace(".block_sparse_moe.router.", ".block_sparse_moe.gate.")
        )
        if ".experts." in name:
            for part, old in (
                ("gate", "w1"),
                ("up", "w3"),
                ("down", "w2"),
                ("gate_proj", "w1"),
                ("up_proj", "w3"),
                ("down_proj", "w2"),
            ):
                key = key.replace("." + part + ".", "." + old + ".")
        keys[key] = shape
        if name in quantized:
            keys[key + "_scale_inv"] = tuple(size // 128 for size in shape)
    assert len(keys) == 96103
    digest = hashlib.sha256(json.dumps(keys, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "13f6eb517c6a3aefa8d4bd9df9d00c81824ec8682aa1b0bc5ee4351bf2177c5d"
