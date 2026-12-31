# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LocateAnything checkpoint ownership and AR, fast, and hybrid decoding parity."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


_FIXTURES = Path(__file__).parent / "fixtures" / "cleanroom" / "locateanything"
_VARIANTS = ("qwen2_gqa", "qwen2_mqa_tied", "qwen3_bias", "qwen2_sliding")
_MODES = ("slow", "fast", "hybrid")


def _media(fixture, device="cpu"):
    return {key: fixture[f"in.{key}"].to(device) for key in ("pixel_values", "image_grid_hws")}


def _ids(string):
    return [int(token) for token in string.split(",") if token]


@pytest.mark.parametrize("variant", _VARIANTS)
@torch.inference_mode()
def test_locateanything_dense_golden(variant, monkeypatch):
    from safetensors.torch import load_file

    from gptqmodel_torch import locateanything as port
    from tests.test_locateanything_cleanroom_fixtures import _rig, expected

    for decoder in port._DECODERS.values():
        monkeypatch.setattr(decoder, "dense_projections", True)
    source = _FIXTURES / variant
    from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map

    model = port.StandaloneLocateAnything(json.loads((source / "config.json").read_text()))
    weights = load_file(source / "model.safetensors")
    key_map = runtime_checkpoint_key_map(model, weights)
    missing, unexpected = model.load_state_dict({key_map[key]: value for key, value in weights.items()}, strict=False)
    assert not unexpected and set(missing) <= {"language_model.lm_head.weight"}
    fixture = expected(variant)
    media = _media(fixture)
    ids = fixture["in.mm_ids"]
    torch.testing.assert_close(model(ids, **media).logits, fixture["sdpa.mm_logits"], atol=1e-5, rtol=1e-5)
    proposal = model(fixture["in.mtp_gen_ids"], position_ids=fixture["in.mtp_gen_pos"], use_cache=True)
    torch.testing.assert_close(proposal.logits, fixture["sdpa.mtp_gen_logits"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(model.get_visual_features(**media), fixture["sdpa.mlp1_out"], atol=1e-5, rtol=1e-5)

    golden = json.loads((source / "expected_meta.json").read_text())["localization_generate"]
    prompt = torch.tensor([[1, 4, 6]])
    for mode in _MODES:
        for kind, tokens, payload in (("text", prompt, {}), ("image", ids, media)):
            actual = model.generate_tokens(tokens, max_new_tokens=12, generation_mode=mode, **payload)
            assert actual[0].tolist() == _ids(golden[f"{kind}_{mode}"]["response"])

    _rig(model)
    rounds = []

    def inspect_commit(_module, inputs, result):
        cache = result.cache
        seen = cache.get_seq_length()
        assert all(key.size(-2) == seen and value.size(-2) == seen for key, value in cache.prefix.layers.values())
        rounds.append([inputs[0].size(1), seen + cache.proposal_length])

    hook = model.register_forward_hook(inspect_commit)
    try:
        for mode in _MODES:
            rounds.clear()
            actual = model.generate_tokens(prompt, max_new_tokens=8, generation_mode=mode)
            assert actual[0].tolist() == _ids(golden[f"rigged_{mode}"]["response"])
            assert rounds == golden[f"rigged_{mode}"]["forward_calls_[input_len,cache_len_after_forward]"]
    finally:
        hook.remove()


@torch.inference_mode()
def _packed_worker(source, destination, format, device):
    from safetensors.torch import load_file, save_file

    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    quantize_checkpoint(source, destination, group_size=16, checkpoint_format=format)
    assert (destination / "chat_template.json").read_bytes() == (source / "chat_template.json").read_bytes()
    packed = {name for name, _ in checkpoint_tensors(destination) if name.endswith(".qweight")}
    assert len(packed) == 14 and all(name.startswith("language_model.model.layers.") for name in packed)
    model = load_checkpoint(destination, dtype=torch.float32, device=device)
    fixture = load_file(source / "expected.safetensors")
    prompt = fixture["in.mm_ids"].to(device)
    media = _media(fixture, device)
    projected = model.get_visual_features(**media)
    result = model(prompt, **media, use_cache=True)
    first_token = result.logits[:, -1:].argmax(-1)
    continued = model(first_token, cache=result.cache, use_cache=True).logits
    tensors = {"prefill": result.logits.cpu(), "continuation": continued.cpu(), "projected": projected.cpu()}
    for mode in _MODES:
        tokens = model.generate_tokens(prompt, generation_mode=mode, max_new_tokens=8, **media)
        assert torch.equal(tokens, model.generate_tokens(prompt, generation_mode=mode, max_new_tokens=8, visual_features=projected))
        tensors[mode] = tokens.cpu()

    inverted = {**media, "pixel_values": -media["pixel_values"]}
    identities = {"image": media, "projected": {"visual_features": projected}, "other": inverted}
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    wanted = {}
    for request_id, payload in identities.items():
        direct = model.generate_tokens(prompt, generation_mode="slow", max_new_tokens=4, **payload)
        engine.submit(request_id, prompt[0].tolist(), processor_inputs=payload, max_new_tokens=direct.numel())
        wanted[request_id] = direct[0].tolist()
    observed = {name: [] for name in identities}
    for index in range(max(map(len, wanted.values()))):
        for request_id, token, finished in engine.step():
            observed[request_id].append(token)
            assert finished == (index + 1 == len(wanted[request_id]))
        if index == 0 and len(engine._active) == 3:
            assert len({id(request.pages[0]) for request in engine._active.values()}) == 3
    assert wanted == observed and not engine._prefix
    save_file(tensors, destination.parent / "standalone.safetensors")


@pytest.mark.parametrize("format", ("gemm", "gptq_v2"))
@pytest.mark.parametrize("device", ("cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)))
@torch.inference_mode()
def test_locateanything_dependency_blocked_packed_dispatch(tmp_path, format, device):
    from safetensors.torch import load_file

    from gptqmodel.models.ports.locateanything.configuration_locateanything import LocateAnythingConfig
    from gptqmodel.models.ports.locateanything.modeling_locateanything import LocateAnythingForConditionalGeneration
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_locateanything_cleanroom_fixtures import StubTokenizer
    from tests.test_standalone_beam import unpack_weights

    source, destination = tmp_path / "source", tmp_path / "packed"
    shutil.copytree(_FIXTURES / "qwen2_gqa", source)
    (source / "chat_template.json").write_text('{"chat_template":"{{ messages[0].content }}"}\n')
    subprocess.run([sys.executable, "-m", __name__, str(source), str(destination), format, device], check=True, timeout=180)
    config = LocateAnythingConfig.load(source, attn_implementation="eager")
    oracle = LocateAnythingForConditionalGeneration(config).to(device).eval()
    oracle.load_state_dict(unpack_weights(dict(checkpoint_tensors(destination)), format, 16, torch.float32), strict=True)
    fixture = load_file(source / "expected.safetensors")
    prompt = fixture["in.mm_ids"].to(device)
    media = _media(fixture, device)
    actual = load_file(tmp_path / "standalone.safetensors")
    prefill = oracle(input_ids=prompt, **media, use_cache=True)
    token = prefill.logits[:, -1:].argmax(-1)
    continued = oracle(input_ids=token, cache=prefill.cache, use_cache=True).logits
    features = oracle.mlp1(torch.cat(oracle.extract_feature(*media.values())))
    for name, values in (("prefill", prefill.logits), ("continuation", continued), ("projected", features)):
        torch.testing.assert_close(actual[name], values.cpu(), atol=1e-5, rtol=1e-5)
    for mode in _MODES:
        wanted = oracle.generate(input_ids=prompt, tokenizer=StubTokenizer(), max_new_tokens=8,
                                 generation_mode=mode, use_cache=True, **media)
        assert actual[mode][0].tolist() == _ids(wanted)


def test_locateanything_published_runtime_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.locateanything import StandaloneLocateAnything

    path = Path(__file__).parent / "fixtures" / "ports" / "locateanything" / "checkpoint_config.json"
    config = json.loads(path.read_text())
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True}
    with torch.device("meta"):
        shapes, targets = _source_shapes(StandaloneLocateAnything(config))
    assert len(shapes) == 770 and len(targets) == 252
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "c2070784d5b5965fe2a48f76c13d00d02b39753c6ce202c7e7df4376272967d4"


if __name__ == "__main__":
    _packed_worker(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
