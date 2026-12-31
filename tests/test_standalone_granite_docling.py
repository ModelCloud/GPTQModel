# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite Docling V2 packed checkpoint and private image decode regressions."""

import hashlib
import json
from collections import defaultdict

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_docling_onevision_local_ports import configuration
from tests.test_standalone_beam import unpack_weights
from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module", params=[("gemm", True), ("gptq_v2", False), ("gptq_v2", True), ("gemm", False)])
def docling_checkpoint(request, tmp_path_factory):
    from safetensors.torch import save_file
    from transformers import GraniteDoclingConfig, GraniteDoclingForConditionalGeneration

    from gptqmodel_torch.checkpoint import checkpoint_tensors, runtime_checkpoint_key_map
    from gptqmodel_torch.granite_docling import StandaloneGraniteDocling

    fmt, has_fine = request.param
    config = GraniteDoclingConfig(
        **configuration("GraniteDocling", fine=has_fine),
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        oracle = GraniteDoclingForConditionalGeneration(config).eval()
    state = oracle.state_dict()
    state.pop("lm_head.weight")
    aux = "mtp.layers.0.post_norm.weight"
    state[aux] = torch.rand(config.text_config.hidden_size)
    source = tmp_path_factory.mktemp("docling")
    (source / "config.json").write_text(json.dumps(config.to_dict() | {
        "architectures": ["GraniteDoclingForConditionalGeneration"],
        "auto_map": {"AutoModelForMultimodalLM": "missing.Dependency"},
    }))
    save_file(state, source / "model.safetensors")
    packed = source / "packed"
    _worker("convert" if fmt == "gemm" else "convert_gptq_v2", source, "cpu", packed)
    tensors = dict(checkpoint_tensors(packed))
    plan = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
            "mlp.gate", "mlp.up", "mlp.down"}
    projected = {f"model.text_model.layers.{i}.{entry}.qweight" for i in range(2) for entry in plan}
    assert {name for name in tensors if name.endswith(".qweight")} == projected
    runtime_config = config.to_dict() | {
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32, "zero_point": True},
    }
    with torch.device("meta"):
        runtime = StandaloneGraniteDocling(runtime_config)
    mapping = runtime_checkpoint_key_map(runtime, state.keys())
    assert all(torch.equal(tensors[mapping[name]], value) for name, value in state.items()
               if name in mapping and mapping[name].removesuffix(".weight") + ".qweight" not in projected)
    dense = unpack_weights(tensors, fmt, 32, torch.float32)
    dense.pop(aux)
    dense["lm_head.weight"] = dense["model.text_model.token_embedding.weight"]
    from tests.test_standalone_llama import released_state_dict

    oracle.load_state_dict(released_state_dict(oracle, dense), strict=True)
    return packed, oracle, has_fine


def media_trace(model, prompt, media):
    symbols = prompt
    logits = []
    for _ in range(3):
        out = model(symbols, **media).logits[:, -1:]
        logits.append(out)
        symbols = torch.cat((symbols, out.argmax(-1)), dim=-1)
    return torch.cat(logits, dim=1)


@pytest.mark.parametrize("small", [True, False], ids=["500m", "2b"])
def test_docling_release_tensor_inventory(small):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.granite_docling import StandaloneGraniteDocling

    text_width = 1024 if small else 2048
    config = {
        "model_type": "granite_docling",
        "image_token_id": 100337,
        "density_router_hidden_size": 128 if small else None,
        "vision_config": {
            "image_size": 512,
            "patch_size": 16,
            "hidden_size": 768 if small else 1152,
            "intermediate_size": 3072 if small else 4304,
            "num_attention_heads": 12 if small else 16,
            "num_hidden_layers": 12 if small else 27,
            "deepstack_visual_indexes": [3, 7, 10] if small else [8, 16, 24],
            "scale_factor": 4 if small else 2,
            "use_fine_route": small,
        },
        "text_config": {
            "hidden_size": text_width,
            "intermediate_size": 2048 if small else 8192,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "num_hidden_layers": 28 if small else 24,
            "vocab_size": 133800,
        },
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
    }
    with torch.device("meta"):
        model = StandaloneGraniteDocling(config)
    shapes, projections = _source_shapes(model)
    assert shapes["lm_head.weight"] == shapes[model.tied_embedding_key]
    if small:
        del shapes["lm_head.weight"]
    assert (len(shapes), len(projections)) == ((504, 196) if small else (682, 168))
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # Both digests describe the canonical runtime keys and shapes outside the auxiliary MTP heads.
    assert digest == (
        "2365db5e73ae2f04a842055bfa7c690bcc8bdc19ef8400a98ab03082f87774f2" if small
        else "4fa13fb92f0509562659a2839d2034bfacc3f3c8d7a7396120eb83b5e6781d21"
    )


@torch.inference_mode()
def test_docling_fine_route_threshold_and_zero_tile_match_oracle(docling_checkpoint):
    from gptqmodel_torch import load_checkpoint

    packed, oracle, has_fine = docling_checkpoint
    if not has_fine:
        pytest.skip("checkpoint has no fine route")
    model = load_checkpoint(packed, device="cpu")
    model.config["density_router_threshold"] = 0.5
    oracle.config.density_router_threshold = 0.5
    for linear in (model.model.density_router.fc2, oracle.model.density_router.fc2):
        linear.weight.zero_()
        linear.bias.zero_()
    pixels = torch.randn(2, 2, 3, 8, 8)
    mask = torch.tensor([[True, True], [False, False]])
    expected = oracle.model.predict_fine_route(pixels, mask)
    actual = model.predict_fine_route(pixels, mask)
    assert torch.equal(actual, expected)
    assert actual.tolist() == [True, True]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_docling_packed_features_prefill_and_private_paging(docling_checkpoint, device):
    from gptqmodel_torch import load_checkpoint

    packed, oracle, has_fine = docling_checkpoint
    model = load_checkpoint(packed, device=device)
    oracle.to(device)
    assert model.lm_head.weight is model.get_input_embeddings().weight
    pixels = torch.randn(2, 2, 3, 8, 8, generator=torch.Generator().manual_seed(18)).to(device)
    tiles = torch.tensor([[True, True], [True, False]], device=device)
    media = {"pixel_values": pixels, "pixel_attention_mask": tiles}
    if has_fine:
        expected = oracle.model.predict_fine_route(pixels, tiles)
        assert torch.equal(model.predict_fine_route(pixels, tiles), expected)
    else:
        with pytest.raises(ValueError, match="no fine"):
            model.get_image_features(**media, tile_fine_mask=tiles[:, 0])
    for fine in (False, True) if has_fine else (False,):
        side = 4 if fine else 2
        count = side**2
        actual_media = {**media, "tile_fine_mask": tiles[:, 0]} if fine else media
        ids = torch.tensor([[1] + [97] * (2 * count) + [3, 4], [0] * count + [1] + [97] * count + [3, 4]], device=device)
        mask = ids.ne(0)
        staged, intermediate, lengths = model.get_image_features(**actual_media)
        features = oracle.model.get_image_features(**actual_media)
        assert lengths == [2 * count, count]
        torch.testing.assert_close(staged, torch.cat(features.pooler_output), atol=2e-5, rtol=1e-5)
        for have, expect in zip(intermediate, features.deepstack_features, strict=True):
            torch.testing.assert_close(have, torch.cat(expect), atol=2e-5, rtol=1e-5)
        actual = model(ids, attention_mask=mask, use_cache=True, **actual_media)
        expected = oracle(ids, attention_mask=mask, use_cache=True, **actual_media)
        torch.testing.assert_close(actual.logits[mask], expected.logits[mask], atol=2e-5, rtol=1e-5)
        with pytest.raises(ValueError, match="only be supplied during prefill"):
            model(ids, cache=actual.cache, **actual_media)
        tail = {"input_ids": ids[:, -1:], "attention_mask": torch.cat((mask, mask[:, -1:]), dim=1)}
        torch.testing.assert_close(model(**tail, cache=actual.cache).logits,
                                   oracle(**tail, cache=expected.cache).logits, atol=2e-5, rtol=1e-5)
        # A globally correct placeholder total cannot move tiles between rows.
        wrong = ids.clone()
        wrong[0, 1], wrong[1, 0] = 3, 97
        with pytest.raises(ValueError, match="Every row"):
            model(wrong, **actual_media)

    prompt = torch.tensor([[1, 97, 97, 97, 97, 5, 7]], device=device)
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    engine.submit("text", prompt[0].tolist(), max_new_tokens=3)
    engine.step()
    engine.step()
    radix_pages = tuple(engine._prefix.values())
    assert radix_pages
    prepared = {name: {"pixel_values": pixels[i:i+1, :1], "pixel_attention_mask": tiles[i:i+1, :1]}
                for i, name in enumerate(("first", "second"))}
    want = {name: media_trace(model, prompt, args) for name, args in prepared.items()}
    assert not torch.allclose(want["first"], want["second"])
    captures = defaultdict(list)
    step = engine.conditional.forward_step

    def observe(**kwargs):
        out = step(**kwargs)
        captures[id(kwargs["context"])].append(out)
        return out

    engine.conditional.forward_step = observe
    for name, args in prepared.items():
        engine.submit(name, prompt[0].tolist(), max_new_tokens=3, processor_inputs=args)
    pixels.zero_()
    events = engine.step()
    requests = {name: engine._active[name] for name in prepared}
    assert requests["first"].pages[0] is not requests["second"].pages[0]
    for state in requests.values():
        assert all(all(page is not shared for shared in radix_pages) for page in state.pages)
    events += engine.step() + engine.step()
    for name, expected in want.items():
        actual = torch.stack(captures[id(requests[name].context)], dim=1)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
        assert [token for req, token, _ in events if req == name] == expected[0].argmax(dim=-1).tolist()
