# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _worker
from tests.test_standalone_rwkv import compare_decoding, write_tokenizer


@pytest.fixture(scope="module", params=["dense", "moe", "calibrated-dense"])
def packed_checkpoint(request, tmp_path_factory):
    from gptqmodel.models.ports.minicpm.configuration_minicpm import MiniCPMConfig
    from gptqmodel.models.ports.minicpm.modeling_minicpm import MiniCPMForCausalLM

    layout = request.param.removeprefix("calibrated-")
    options = (
        {"attention_bias": True, "rope_scaling": {"type": "linear", "factor": 2.0}}
        if layout == "dense"
        else {
            "num_experts": 3,
            "num_experts_per_tok": 2,
            "tie_word_embeddings": False,
            "rope_parameters": {
                "rope_type": "longrope",
                "original_max_position_embeddings": 64,
                "short_factor": [1.2] * 8,
                "long_factor": [3.0] * 8,
            },
            "max_position_embeddings": 128,
        }
    )
    torch.manual_seed(1133)
    config = MiniCPMConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        scale_emb=2.1,
        scale_depth=1.2,
        dim_model_base=32,
        **options,
    )
    model = MiniCPMForCausalLM(config).half().eval()
    source = tmp_path_factory.mktemp(layout)
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")))
    write_tokenizer(source)
    target = source / "packed"
    conversion = {
        "dense": "convert", "moe": "convert_gptq_v2", "calibrated-dense": "calibrate_gptq_v2",
    }[request.param]
    _worker(conversion, source, "cpu", target)
    return target


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_minicpm_packed_decode(packed_checkpoint, device, tmp_path):
    compare_decoding(packed_checkpoint, tmp_path, device)


@pytest.fixture(scope="module", params=[("convert", None), ("convert_gptq", 32), ("calibrate_gptq_v2", 64)])
def packed_minicpm3(request, tmp_path_factory):
    from transformers import MiniCPM3Config, MiniCPM3ForCausalLM

    conversion, query_rank = request.param
    config = MiniCPM3Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=query_rank,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        scale_emb=12,
        scale_depth=1.4,
        dim_model_base=16,
        max_position_embeddings=64,
        rope_parameters={
            "rope_type": "longrope",
            "original_max_position_embeddings": 64,
            "short_factor": [1.0, 1.2, 1.5, 2.0],
            "long_factor": [1.0, 1.2, 1.5, 2.0],
        },
    )
    torch.manual_seed(2443)
    source = tmp_path_factory.mktemp("minicpm3")
    MiniCPM3ForCausalLM(config).half().eval().save_pretrained(source, max_shard_size="64KB")
    write_tokenizer(source)
    target = source / "packed"
    _worker(conversion, source, "cpu", target)
    return target


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_minicpm3_packed_latent_cache_and_dispatch(packed_minicpm3, device, tmp_path):
    compare_decoding(packed_minicpm3, tmp_path, device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("checkpoint_format", ["gemm", "gptq_v2"])
@torch.inference_mode()
def test_minicpm3_cuda_latent_projection_is_independent_of_chunk_size(checkpoint_format):
    from gptqmodel_torch.awq_quantize import quantize_awq_weight
    from gptqmodel_torch.gptq import quantize_gptq_weight
    from gptqmodel_torch.llama import packed_linear

    is_awq = checkpoint_format == "gemm"
    config = {
        "model_type": "minicpm3",
        "quantization_config": {
            "bits": 4, "group_size": 128, "quant_method": "awq" if is_awq else "gptq",
            "checkpoint_format": checkpoint_format,
        },
    }
    generator = torch.Generator().manual_seed(523)
    weight = torch.randn(288, 2560, generator=generator, dtype=torch.bfloat16) / 32
    quantize = quantize_awq_weight if is_awq else quantize_gptq_weight
    projection = packed_linear(config, 2560, 288, 128, False)
    projection.load_state_dict(quantize(weight, group_size=128))
    projection.to(device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(1, 19, 2560, generator=generator, dtype=torch.bfloat16).cuda()
    expected = projection(hidden)
    chunks = [projection(hidden[:, start:stop]) for start, stop in ((0, 3), (3, 14), (14, 19))]
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_minicpm3_longrope_scales_positions_before_frequencies(dtype):
    from gptqmodel_torch.minicpm import StandaloneMiniCPM3

    factors = [1.0591234, 1.1241891, 1.2596936, 1.538038]
    with torch.device("meta"):
        decoder = StandaloneMiniCPM3({
            "model_type": "minicpm3",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "qk_rope_head_dim": 8,
            "rope_scaling": {
                "type": "longrope",
                "original_max_position_embeddings": 32768,
                "short_factor": factors,
                "long_factor": factors,
            },
            "quantization_config": {"bits": 4, "group_size": 32, "quant_method": "awq"},
        })
    positions = torch.tensor([[0, 32756, 32766, 32767]])
    frequency = 10000 ** (-torch.arange(0, 8, 2).float() / 8)
    phase = (positions[..., None].float() * torch.tensor(factors).reciprocal()) * frequency
    angles = torch.cat((phase, phase), dim=-1).unsqueeze(1)
    cos, sin = decoder.rotary_embeddings(positions, dtype)
    torch.testing.assert_close(cos, angles.cos().to(dtype), atol=0, rtol=0)
    torch.testing.assert_close(sin, angles.sin().to(dtype), atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["longrope", "dynamic"])
def test_rotary_basis_uses_cached_length_with_explicit_positions(kind):
    from types import SimpleNamespace

    from gptqmodel.models.ports.minicpm.configuration_minicpm import MiniCPMConfig
    from gptqmodel.models.ports.minicpm.modeling_minicpm import MiniCPMRotaryEmbedding
    from gptqmodel_torch.minicpm import StandaloneMiniCPM

    rope = {"rope_type": kind, "factor": 2.0}
    if kind == "longrope":
        rope.update(original_max_position_embeddings=8, short_factor=[1.0] * 8, long_factor=[3.0] * 8)
    cfg = MiniCPMConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        max_position_embeddings=8,
        rope_parameters=rope,
    )
    with torch.device("meta"):
        model = StandaloneMiniCPM(
            {
                **cfg.to_dict(),
                "quantization_config": {"bits": 4, "group_size": 32, "quant_method": "awq", "zero_point": True},
            }
        )
    native = MiniCPMRotaryEmbedding(cfg)
    # Both queries use the same position IDs but straddle the original context length in their own cache.
    pos = torch.tensor([[5, 6], [5, 6]])
    ends = [7, 13]
    cache = SimpleNamespace(is_paged_dispatch_cache=True, requests=[SimpleNamespace(position=end - 2) for end in ends])
    actual = model.rotary_embeddings_for_step(pos, torch.float16, cache)
    for row, end in enumerate(ends):
        expected = native(torch.empty(1), pos[row : row + 1], seq_len=end)
        for table, want in zip(actual, expected):
            torch.testing.assert_close(table[row : row + 1], want)
    assert not torch.equal(actual[0][0], actual[0][1])
