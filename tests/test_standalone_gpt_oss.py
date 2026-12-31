# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released formats, bias ordering, and paged inference for standalone GPT-OSS."""

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from gptqmodel_torch import KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from gptqmodel_torch.gpt_oss import StandaloneGptOss
from tests.test_standalone_falcon_h1 import compare_request_state


_CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))
_CONFIG = {
    "model_type": "gpt_oss", "architectures": ["GptOssForCausalLM"], "vocab_size": 96,
    "hidden_size": 64, "intermediate_size": 64, "head_dim": 16, "sliding_window": 4,
    "num_attention_heads": 4, "num_key_value_heads": 2, "num_local_experts": 4,
    "num_experts_per_tok": 2, "num_hidden_layers": 2, "tie_word_embeddings": False,
    "rms_norm_eps": 1e-5, "max_position_embeddings": 256, "swiglu_limit": 0.12,
    "layer_types": ["sliding_attention", "full_attention"],
    "rope_parameters": {"rope_type": "yarn", "rope_theta": 150000.0, "factor": 4.0,
                        "original_max_position_embeddings": 64, "truncate": False},
}
_MX = {"quant_method": "mxfp4"}


def _expand(blocks, exponents):
    # Read even channels from the low nibble, odd from the high nibble.
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    nibbles = torch.stack((blocks % 16, blocks // 16), -1).flatten(-2).long()
    scale = (exponents.to(torch.int32) - 127).unsqueeze(-1)
    return torch.ldexp(levels[nibbles % 8] * (1 - 2 * (nibbles >= 8)), scale).flatten(-2)


def _published_name(name):
    """Express the runtime's canonical slots in the pinned GPT-OSS checkpoint vocabulary."""
    for local, released in (
        (".token_embedding.", ".embed_tokens."), (".self_attn.q.", ".self_attn.q_proj."),
        (".self_attn.k.", ".self_attn.k_proj."), (".self_attn.v.", ".self_attn.v_proj."),
        (".self_attn.out.", ".self_attn.o_proj."), (".experts.fused_gate_up_", ".experts.gate_up_proj_"),
        (".experts.down_", ".experts.down_proj_"),
    ):
        name = name.replace(local, released)
    return name


def _fixture(directory):
    from gptqmodel.models.ports.native.gpt_oss.configuration_gpt_oss import GptOssConfig
    from gptqmodel.models.ports.native.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

    generator = torch.Generator().manual_seed(4192)
    oracle = GptOssForCausalLM(GptOssConfig(**_CONFIG)).eval()
    oracle.config._attn_implementation = "eager"
    state = oracle.state_dict()
    fused, published = {}, {}
    for key, tensor in state.items():
        if key.endswith((".experts.gate_up_proj", ".experts.down")):
            experts, width, out = tensor.shape
            blocks = torch.randint(256, (experts, out, width // 32, 16), generator=generator, dtype=torch.uint8)
            exponents = torch.randint(119, 123, blocks.shape[:-1], generator=generator, dtype=torch.uint8)
            bank = key + "_proj" if key.endswith(".down") else key
            published[bank + "_blocks"] = blocks
            published[bank + "_scales"] = exponents
            fused[key] = _expand(blocks, exponents).transpose(-1, -2).contiguous().bfloat16()
        else:
            dtype = torch.bfloat16
            if key.endswith("norm.weight"):
                fused[key] = (0.6 + torch.rand(tensor.shape, generator=generator)).to(dtype)
            elif key.endswith(".sinks"):
                fused[key] = torch.linspace(-1, 2, tensor.numel()).to(dtype)
            else:
                fused[key] = torch.randn(tensor.shape, generator=generator).mul_(0.1).to(dtype)
            published[key] = fused[key]
    oracle.load_state_dict(fused)

    fused = {k + "_proj" if k.endswith(".experts.down") else k: v for k, v in fused.items()}
    split = {}
    for key, tensor in fused.items():
        if ".mlp.experts." not in key:
            split[key] = tensor
            continue
        owner, _, leaf = key.rpartition(".")
        projection = leaf.removesuffix("_bias")
        bias = projection != leaf
        projection_names = ("gate_proj", "up_proj") if projection == "gate_up_proj" else (projection,)
        for expert, values in enumerate(tensor):
            rows = values if bias else values.T
            for offset, name in enumerate(projection_names):
                kind = "bias" if bias else "weight"
                split[f"{owner}.{expert}.{name}.{kind}"] = rows[offset::len(projection_names)].contiguous().clone()

    for layout, data in (("native", published), ("dense", fused), ("split", split)):
        path = directory / layout
        path.mkdir()
        config = dict(_CONFIG, auto_map={"AutoModelForCausalLM": "missing.File"})
        if layout == "native":
            config["quantization_config"] = _MX
        (path / "config.json").write_text(json.dumps(config))
        keys = sorted(data)
        weight_map = {}
        for i, names in enumerate((keys[::2], keys[1::2])):
            shard = f"model-{i}.safetensors"
            save_file({name: data[name] for name in names}, path / shard)
            weight_map.update(dict.fromkeys(names, shard))
        (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return oracle


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("gpt_oss")
    oracle = _fixture(root)
    packed = {
        fmt: quantize_checkpoint(root / "native", root / fmt, group_size=32, checkpoint_format=fmt)
        for fmt in ("gemm", "gptq_v2")
    }
    for fmt, expected in packed.items():
        a = dict(checkpoint_tensors(expected))
        for layout in ("dense", "split"):
            path = quantize_checkpoint(root / layout, root / f"{layout}-{fmt}", group_size=32, checkpoint_format=fmt)
            b = dict(checkpoint_tensors(path))
            assert a.keys() == b.keys()
            assert all(torch.equal(a[key], b[key]) for key in a)
    return oracle, {"native": root / "native", **packed}


def _greedy(model, prompt):
    tokens = prompt.copy()
    for _ in range(3):
        ids = torch.tensor([tokens], device=model.device)
        tokens.append(model(ids).logits[:, -1].argmax(-1).item())
    return tokens[-3:]


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@torch.inference_mode()
def test_gpt_oss_native_and_packed_dispatch(checkpoints, device):
    oracle, paths = checkpoints
    prompts = {"first": [7, 17, 3, 8, 11, 20, 9], "second": [7, 17, 3, 8, 22, 10]}
    ids = torch.tensor([prompts["first"]], device=device)
    expected = oracle(ids.cpu(), use_cache=False).logits.to(device)
    baseline = {}
    for checkpoint_type, path in paths.items():
        model = load_checkpoint(path, device=device, dtype=torch.float32)
        expert = model.model.layers[0].mlp.experts[0]
        assert expert.down.bias.dtype == torch.bfloat16
        logits = model(ids).logits
        if checkpoint_type == "native":
            torch.testing.assert_close(logits, expected, atol=2e-5, rtol=2e-5)
        baseline[checkpoint_type] = logits
        compare_request_state(model, device, atol=2e-5, rtol=2e-5)
        assert model.layer_windows == (4, None)
        first = model(ids[:, :5], use_cache=True)
        tail = model(ids[:, 5:], cache=first.cache, use_cache=True)
        torch.testing.assert_close(tail.logits, logits[:, 5:], atol=2e-5, rtol=2e-5)
        assert [tail.cache.layers[i][0].size(2) for i in range(2)] == [3, ids.size(1)]

        dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
        dispatch.submit("first", prompts["first"], max_new_tokens=3)
        for _ in range(4):
            assert not dispatch.step()
        dispatch.submit("second", prompts["second"], max_new_tokens=3)
        actual = {request: [] for request in prompts}
        for _ in range(15):
            for name, token, _ in dispatch.step():
                actual[name].append(token)
        assert actual == {name: _greedy(model, prompt) for name, prompt in prompts.items()}

    for checkpoint_type, path in reversed(paths.items()):
        model = load_checkpoint(path, device=device, dtype=torch.float32)
        assert torch.equal(model(ids).logits, baseline[checkpoint_type])


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@torch.inference_mode()
def test_gpt_oss_native_bias_keeps_a_wide_epilogue(device):
    from gptqmodel_torch.mx import E8M0Linear

    linear = E8M0Linear(32, 2).to(device=device, dtype=torch.bfloat16)
    # The first two weights are +1. At 1 + 0.00390625 the dot is a BF16 tie.
    linear.blocks.zero_()
    linear.blocks[..., 0] = 0x22
    linear.scales.fill_(127)
    linear.bias.copy_(torch.tensor([0.00390625, 0.0078125], device=device))
    x = torch.zeros((1, 32), device=device, dtype=torch.bfloat16)
    x[0, :2] = torch.tensor([1.0, 0.00390625], device=device)
    weight = _expand(linear.blocks.cpu(), linear.scales.cpu()).to(device)
    wide = F.linear(x.float(), weight, linear.bias.float()).to(x.dtype)
    early = (F.linear(x, weight.to(x.dtype)) + linear.bias).to(x.dtype)
    assert not torch.equal(early, wide)
    for _ in range(3):
        assert torch.equal(linear(x), wide)
    assert dict(linear.named_buffers()).keys() == {"blocks", "scales"}
    with pytest.raises(RuntimeError, match="forward received"):
        linear(x.float())
    with pytest.raises(RuntimeError, match="cannot change the module dtype"):
        linear.float()
    with pytest.raises(RuntimeError, match="cannot set MXFP4 scales"):
        linear.set_scales(linear.scales, device=device)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@torch.inference_mode()
def test_sink_is_inside_softmax_before_bfloat16_rounding(device):
    from gptqmodel_torch.attention import eager_gqa

    generator = torch.Generator().manual_seed(4037)
    query, key, value = (torch.randn((1, 2, 7, 16), generator=generator).to(device, torch.bfloat16)
                         for _ in range(3))
    sink = torch.tensor([0.4, 0.9], device=device, dtype=query.dtype)
    scores = (query @ key.transpose(-1, -2)) * 0.25
    weights = torch.cat((scores, sink.reshape(1, 2, 1, 1).expand(1, 2, 7, 1)), -1).softmax(-1)[..., :-1]
    expected = (weights @ value).transpose(1, 2)
    actual, _ = eager_gqa(query, key, value, None, 0.25, 1, 0, False, sinks=sink, normalize_sink_weights=True)
    previous, _ = eager_gqa(query, key, value, None, 0.25, 1, 0, False, sinks=sink)
    assert torch.equal(actual, expected)
    assert not torch.equal(previous, expected)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@torch.inference_mode()
def test_mxfp4_large_finite_scale_uses_wide_decode(device):
    from gptqmodel_torch.mx import E8M0Linear

    linear = E8M0Linear(32, 1).to(device)
    with pytest.raises(ValueError, match="E8M0 NaN"):
        linear.set_scales(torch.full((1, 1), 255, dtype=torch.uint8), device=device)
    linear.set_scales(torch.full((1, 1), 254, dtype=torch.uint8), device=device)
    linear.blocks.zero_()
    linear.blocks[..., 0] = 0xE7
    linear.bias.zero_()
    x = torch.zeros((1, 32), device=device)
    x[0, 0] = 2.0 ** -128
    # The decoded first weight 6 * 2**127 exceeds float32. Its product is exactly 3.
    assert torch.equal(linear(x), torch.tensor([[3.0]], device=device))


@pytest.mark.parametrize("layers,experts,digest", [
    (24, 32, "8312ae2e46583c21b6ea67085bbba426806d545374323d7b572f3115a70a67b6"),
    (36, 128, "c7cbb4d0f3b4fe13c1a8b31da2c034c43a7705f591d71f5590e231b83cb9644d"),
], ids=["20b", "120b"])
def test_published_gpt_oss_geometry(layers, experts, digest):
    width = 2880
    config = dict(_CONFIG, vocab_size=201088, hidden_size=width, intermediate_size=width, head_dim=64,
                  num_hidden_layers=layers, num_local_experts=experts, layer_types=None, num_attention_heads=64,
                  num_key_value_heads=8, quantization_config=_MX, max_position_embeddings=131072)
    with torch.device("meta"):
        model = StandaloneGptOss(config)
    banks = {}
    shapes = {}
    for name, slot in model.state_dict().items():
        if ".mlp.experts." not in name:
            shapes[name] = tuple(slot.shape)
            continue
        owner, _, expert = name.partition(".experts.")
        _, _, projection = expert.partition(".")
        key = f"{owner}.experts.{projection.replace('.', '_')}"
        banks.setdefault(key, []).append(tuple(slot.shape))
    for key, records in banks.items():
        first = records[0]
        assert len(records) == experts and all(shape == first for shape in records)
        shapes[key] = (experts, *first)
    shapes = {_published_name(name): shape for name, shape in shapes.items()}
    assert len(shapes) == layers * 19 + 3
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest
