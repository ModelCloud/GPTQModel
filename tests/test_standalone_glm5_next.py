# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Transformers-free GLM-5 Next KDA, pooled MLA and media generation."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


_ROOT = Path(__file__).resolve().parents[1]
_GROUP = 16
_MTP = "model.language_model.layers.4.eh_proj.weight"
_MTP_FUSED = "model.language_model.layers.4.mlp.experts.gate_up_proj"
_IMAGE, _VIDEO = 88, 89
_DEVICES = ("cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")))


def test_glm5_next_pinned_target_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.glm5_next import StandaloneGlm5Next

    sparse = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43}
    config = {
        "model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {
            "layer_types": ["deepseek_sparse_attention" if i in sparse else "linear_attention" for i in range(45)],
            "index_kpool": 4, "num_nextn_predict_layers": 1,
        },
        "vision_config": {"out_hidden_size": 4096},
        "quantization_config": {"bits": 4, "group_size": 128, "quant_method": "gptq", "checkpoint_format": "gptq_v2"},
    }
    with torch.device("meta"):
        model = StandaloneGlm5Next(config)
    shapes, projections = _source_shapes(model)
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert len(shapes) == 37881
    assert len(projections) == 36466
    assert "model.visual.final_layernorm.weight" in shapes
    assert digest == "239f39f4a9fe423d02c8074a662d101ba491a8cc8409db89865d0b7bda5ad9ae"
    assert model.auxiliary_tensor_prefixes == ("model.language_model.layers.45.",)


@pytest.mark.parametrize("device", _DEVICES)
def test_kpool_ties_keep_first_complete_group_and_include_live_tail(device):
    from gptqmodel_torch.glm5_next_attention import _Glm5KPool
    from gptqmodel_torch.mla_config import LatentProjectionConfig

    settings = {"index_kpool": 2, "index_n_heads": 1, "index_head_dim": 4, "index_topk": 2,
                "index_kpool_always_select_tail": True, "hidden_size": 4,
                "latent_projection": LatentProjectionConfig(rotary_dim=0, content_dim=4, value_dim=4,
                                                            key_value_rank=4, query_rank=4)}
    with torch.no_grad():
        indexer = _Glm5KPool(settings, 0).to(device)
        for parameter in indexer.parameters():
            parameter.zero_()
        hidden = torch.zeros(1, 7, 4, device=device)
        counts = torch.tensor([[0, 0, 1, 2, 3, 4, 5, 6]], device=device)
        selected = indexer(hidden, hidden, counts, None, capacity=7)
    assert selected.tolist() == [[[7, 7, 7], [7, 7, 1], [1, 2, 7], [1, 2, 3], [1, 2, 7], [1, 2, 5], [1, 2, 7]]]


def _reference():
    from gptqmodel.models.ports.native.glm5_next.configuration_glm5_next import Glm5NextConfig
    from gptqmodel.models.ports.native.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration

    config = Glm5NextConfig(
        text_config={
            "hidden_size": 32, "intermediate_size": 64, "moe_intermediate_size": 32, "vocab_size": 96,
            "num_attention_heads": 4, "num_key_value_heads": 4, "num_hidden_layers": 4, "pad_token_id": 0,
            "n_routed_experts": 3, "n_shared_experts": 1, "num_experts_per_tok": 2, "q_lora_rank": 16,
            "kv_lora_rank": 16, "qk_nope_head_dim": 8, "v_head_dim": 8, "index_topk": 4, "index_kpool": 2,
            "index_head_dim": 8, "index_n_heads": 8, "linear_head_dim": 8, "linear_num_heads": 4,
            "hc_mult": 2, "hc_sinkhorn_iters": 3, "swiglu_limit": 0.2, "max_position_embeddings": 128,
            "layer_types": ["linear_attention", "indexed_attention", "linear_attention", "indexed_attention"],
            "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
            "indexer_types": ["full", "full", "full", "shared"],
        },
        vision_config={
            "depth": 2, "hidden_size": 16, "num_heads": 2, "intermediate_size": 32,
            "projection_intermediate_size": 48, "out_hidden_size": 32, "patch_size": 2,
            "temporal_patch_size": 2, "spatial_merge_size": 2, "swiglu_limit": 0.2,
        },
        image_token_id=_IMAGE, video_token_id=_VIDEO,
    )
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(290)
        model = Glm5NextForConditionalGeneration(config).eval()
        for name, weight in model.named_parameters():
            if "norm.weight" in name or name.endswith("_hc.scale"):
                weight.uniform_(0.8, 1.2)
            else:
                weight.normal_(std=0.12)
    return model


def _requests():
    random = torch.Generator().manual_seed(910)
    pixels = torch.randn(24, 24, generator=random)
    text = [1, 21, 11, 7, 45, 37, 12, 17, 19, 29, 39, 49, 59]
    return {
        "text": (torch.tensor([text]), {}),
        "image": (torch.tensor([[*text[:6], _IMAGE, *text[7:]]]), {
            "pixel_values": pixels[:4], "image_grid_thw": torch.tensor([[1, 2, 2]]),
        }),
        "other": (torch.tensor([[*text[:6], _IMAGE, *text[7:]]]), {
            "pixel_values": pixels[4:8], "image_grid_thw": torch.tensor([[1, 2, 2]]),
        }),
        "video": (torch.tensor([[*text[:6], _IMAGE, _VIDEO, _VIDEO, *text[8:]]]), {
            "pixel_values": pixels[8:12], "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "pixel_values_videos": pixels[16:24], "video_grid_thw": torch.tensor([[2, 2, 2]]),
        }),
    }


def _slot(name):
    """Map the model's dense slots to physical publisher names, independently of the loader."""
    for native, released in ((".attn_hc.", ".hc_attn_"), (".ffn_hc.", ".hc_ffn_"), (".forget_gate.", ".")):
        name = name.replace(native, released)
    return name


def _oracle_weights(template, packed):
    dense = {}
    for name in template:
        if name.endswith(".experts.gate_up_proj"):
            stem = name.removesuffix("gate_up_proj")
            dense[name] = torch.stack([torch.cat([packed[f"{stem}{i}.{part}.weight"]
                                                for part in ("gate", "up")]) for i in range(3)])
        elif name.endswith(".experts.down_proj"):
            stem = name.removesuffix("down_proj")
            dense[name] = torch.stack([packed[f"{stem}{i}.down.weight"] for i in range(3)])
        elif name.endswith(".self_attn.conv1d.weight"):
            dense[name] = torch.cat([packed[name.replace("conv1d", f"{part}_conv1d")] for part in "qkv"])
        else:
            dense[name] = packed.get(name, packed.get(_slot(name)))
    return dense


@torch.inference_mode()
def _trace(model, device):
    logits, tokens = {}, {}
    for label, (ids, media) in _requests().items():
        if media:
            ids_on_device = ids.to(device)
            media["mm_token_type_ids"] = (ids == _IMAGE).long() + 2 * (ids == _VIDEO).long()
            media = {key: value.to(device) for key, value in media.items()}
        else:
            ids_on_device = ids.to(device)
        first = model(ids_on_device, use_cache=True, **media)
        token = first.logits[:, -1:].argmax(-1)
        mask = torch.ones((1, ids.size(1) + 1), dtype=torch.long, device=device)
        second = model(token, cache=first.cache, attention_mask=mask, use_cache=True)
        logits[f"{label}.prefill"] = first.logits.cpu()
        logits[f"{label}.cached"] = second.logits.cpu()
        tokens[label] = [token.item(), second.logits[:, -1].argmax(-1).item()]
    ids = torch.tensor([[0, 0, 1, 7, 12, 18, 22, 8, 9], [1, 5, 24, 29, 7, 10, 72, 41, 60]], device=device)
    mask = ids != 0
    padded = model(ids, attention_mask=mask, use_cache=True)
    extended = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
    next_ids = padded.logits[:, -1:].argmax(-1)
    logits["padded.prefill"] = padded.logits[mask].cpu()
    logits["padded.cached"] = model(next_ids, attention_mask=extended, cache=padded.cache, use_cache=True).logits.cpu()
    return logits, tokens


def _worker(source, packed, output, fmt, device):
    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    torch.set_num_threads(1)
    quantize_checkpoint(source, packed, group_size=_GROUP, checkpoint_format=fmt)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    logits, expected = _trace(model, device)
    assert not torch.equal(logits["image.prefill"], logits["other.prefill"])
    requests = _requests()
    for page_size in (3, 4):
        dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=page_size, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
        for label, (ids, media) in requests.items():
            dispatch.submit(label, ids[0].tolist(), max_new_tokens=2,
                            processor_inputs={"input_ids": ids, **media} if media else None)
        actual = {label: [] for label in expected}
        for _ in range(24):
            for label, token, done in dispatch.step():
                actual[label].append(token)
                assert done == (len(actual[label]) == 2)
        assert actual == expected, (actual, expected)
        dispatch.submit("repeat", requests["text"][0][0].tolist(), max_new_tokens=2)
        dispatch._admit()
        assert dispatch._active["repeat"].position > 0
        assert [token for _ in range(8) for _, token, _ in dispatch.step()] == expected["text"]
    SafeTensors.save(output, logits)


@pytest.mark.parametrize("fmt", ("gemm", "gptq_v2"))
@pytest.mark.parametrize("device", _DEVICES)
def test_glm5_next_packed_oracle(tmp_path, fmt, device):
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_standalone_beam import unpack_weights

    reference = _reference()
    config = reference.config.to_dict()
    config["text_config"]["num_nextn_predict_layers"] = 1
    config["auto_map"] = {"AutoModelForCausalLM": "untrusted.Invalid"}
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config))
    mtp = torch.arange(32, dtype=torch.bfloat16).expand(32, -1).contiguous()
    fused_auxiliary = mtp.repeat(3, 2, 1)
    weights = dict(reference.state_dict()) | {_MTP: mtp, _MTP_FUSED: fused_auxiliary}
    if fmt == "gptq_v2":
        weights = {_slot(name): value for name, value in weights.items()}
    SafeTensors.save(source / "model.safetensors", {name: value.contiguous() for name, value in weights.items()})
    packed, output = tmp_path / "packed", tmp_path / "trace.safetensors"
    subprocess.run([sys.executable, "-m", "tests.test_standalone_glm5_next", str(source), str(packed), str(output),
                    fmt, device], cwd=_ROOT, check=True, timeout=150)
    tensors = dict(checkpoint_tensors(packed))
    torch.testing.assert_close(tensors[_MTP], mtp, rtol=0, atol=0)
    torch.testing.assert_close(tensors[_MTP_FUSED], fused_auxiliary, rtol=0, atol=0)
    packed_names = [name for name in tensors if name.endswith(".qweight")]
    assert len(packed_names) == 44
    assert not any(".shared_experts." in name or ".indexer." in name or "self_attn.q_a_proj." in name
                   or "self_attn.kv_a_proj_with_mqa." in name for name in packed_names)
    dense = unpack_weights(tensors, fmt, _GROUP, torch.float32)
    reference.load_state_dict(_oracle_weights(reference.state_dict(), dense), strict=True)
    reference.to(device)
    expected, _ = _trace(reference, device)
    with SafeTensors.load(output) as traces:
        for name, logits in expected.items():
            got = traces.torch(name)
            torch.testing.assert_close(got, logits, rtol=4e-4, atol=4e-5, msg=lambda error: f"{name}: {error}")
            assert torch.equal(got.argmax(-1), logits.argmax(-1))


if __name__ == "__main__":
    _worker(*(Path(value) for value in sys.argv[1:4]), *sys.argv[4:])
