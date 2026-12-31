# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OpenVLA packed ownership, action tokens and expanded-prompt dispatch."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


_ACTION_IDS = [1, 512, 29901, 1724, 2188, 3744, 29901]
_KNOWN_ACTION = [31999, 31872, 31745]


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    from safetensors.torch import save_file

    from tests.test_openvla_local_port import _model

    source = tmp_path_factory.mktemp("openvla")
    model = _model(text_config={"vocab_size": 32064})
    with torch.no_grad():
        head = model.get_output_embeddings().weight
        head[:31745].zero_()
        head[32000:].zero_()
    model.config.architectures = ["OpenVLAForActionPrediction"]
    model.config.save(source)
    save_file(model.state_dict(), source / "model.safetensors")
    (source / "processor_config.json").write_text('{"processor_class":"PrismaticProcessor"}\n')
    (source / "generation_config.json").write_text('{"eos_token_id":null}\n')
    return source


def _pixels(device):
    pixels = torch.linspace(-1.4, 2.1, 6 * 28 * 28).reshape(1, 6, 28, 28)
    return pixels.to(device)


def _action_ids(device, leading_pad=False):
    return torch.tensor([[0, *_ACTION_IDS] if leading_pad else _ACTION_IDS], device=device)


@torch.inference_mode()
def _worker(source, packed, fmt, device):
    from safetensors.torch import save_file

    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=fmt)
    for name in ("processor_config.json", "generation_config.json"):
        assert (packed / name).read_bytes() == (source / name).read_bytes()
    weights = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in weights) == 14
    assert all(name.startswith("language_model.model.layers.") for name in weights if name.endswith(".qweight"))
    assert len([key for key in weights if key.startswith("vision_backbone.fused_featurizer.attn_pool.")]) == 13
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    pixels = _pixels(device)
    assert model.action_eos_token_ids == ()
    ids = _action_ids(device)
    raw = model(ids, pixel_values=pixels, use_cache=True)
    assert raw.logits.size(1) == ids.size(1) + 4
    assert raw.cache.get_seq_length() == ids.size(1) + 4
    following = raw.logits[:, -1:].argmax(-1)
    cached = model(following, cache=raw.cache, attention_mask=torch.ones((1, ids.size(1) + 1), device=device)).logits
    full = model(torch.cat((ids, following), dim=1), pixel_values=pixels).logits[:, -1:]
    torch.testing.assert_close(cached, full, atol=4e-6, rtol=4e-5)
    data = {"prefill": raw.logits.cpu(), "cached": cached.cpu(), "features": model.get_image_features(pixels).cpu()}
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    targets = {}
    for name, media, padding in (("first", pixels, False), ("second", -pixels, False), ("pad", pixels, True)):
        original_ids = _action_ids(device, leading_pad=padding)
        mask = original_ids.ne(0).long()
        tokens = model.predict_action_tokens(original_ids, pixel_values=media, attention_mask=mask)
        data[f"{name}.tokens"] = tokens.cpu()
        data[f"{name}.action"] = model.predict_action(original_ids, pixel_values=media, attention_mask=mask)
        targets[name] = tokens.tolist()
        prepared, prepared_mask = model.prepare_action_prompt(original_ids, mask)
        engine.submit(
            name, prepared[0].tolist(), max_new_tokens=model.get_action_dim(),
            processor_inputs={"pixel_values": media.clone(), "attention_mask": prepared_mask},
        )
    observed = {name: [] for name in targets}
    for name, token, done in engine.step():
        assert not done
        observed[name].append(token)
    a, b = (engine._active[name].pages[0] for name in ("first", "second"))
    assert a is not b
    for _ in range(2):
        for name, token, done in engine.step():
            observed[name].append(token)
            assert done == (len(observed[name]) == 3)
    assert observed == targets
    data["known"] = model.decode_action_tokens(torch.tensor(_KNOWN_ACTION))
    with pytest.raises(ValueError, match="BCHW|processor pixels"):
        model(ids, pixel_values=pixels[:, :3])
    with pytest.raises(ValueError, match="Unknown unnorm_key"):
        model.decode_action_tokens(torch.tensor(_KNOWN_ACTION), "missing")
    save_file(data, packed.parent / "standalone.safetensors")


@pytest.mark.parametrize("fmt", ["gemm", "gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
@torch.inference_mode()
def test_openvla_packed_action_and_dispatch(source, tmp_path, fmt, device):
    import numpy as np
    from safetensors.torch import load_file

    from gptqmodel.models.ports.openvla.configuration_prismatic import OpenVLAConfig
    from gptqmodel.models.ports.openvla.modeling_prismatic import OpenVLAForActionPrediction
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_standalone_beam import unpack_weights

    packed = tmp_path / "packed"
    subprocess.run([sys.executable, "-m", __name__, str(source), str(packed), fmt, device], check=True, timeout=180)
    cfg = OpenVLAConfig.load(source, attn_implementation="eager")
    model = OpenVLAForActionPrediction(cfg).eval()
    model.load_state_dict(unpack_weights(dict(checkpoint_tensors(packed)), fmt, 16, torch.float32), strict=True)
    model.to(device)
    pixels = _pixels(device)
    ids = _action_ids(device)
    raw = model(ids, pixel_values=pixels, use_cache=True, output_projector_features=True)
    following = raw.logits[:, -1:].argmax(-1)
    cached = model(following, cache=raw.cache, attention_mask=torch.ones((1, ids.size(1) + 1), device=device)).logits
    expected = {"prefill": raw.logits.cpu(), "cached": cached.cpu(), "features": raw.projector_features.cpu()}
    actual = load_file(tmp_path / "standalone.safetensors")
    for name, values in expected.items():
        torch.testing.assert_close(actual[name], values, atol=4e-6, rtol=4e-5)
    for name, media, padding in (("first", pixels, False), ("second", -pixels, False), ("pad", pixels, True)):
        original_ids = _action_ids(device, leading_pad=padding)
        mask = original_ids.ne(0).long()
        prepared = torch.cat((original_ids, original_ids.new_tensor([[29871]])), dim=1)
        prepared_mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
        tokens = model.generate(
            prepared, pixel_values=media, attention_mask=prepared_mask, do_sample=False, max_new_tokens=3,
        )[0, -3:].cpu()
        assert torch.equal(actual[f"{name}.tokens"], tokens)
        action = model.predict_action(original_ids, pixel_values=media, attention_mask=mask, do_sample=False)
        assert torch.equal(actual[f"{name}.action"], torch.from_numpy(action))
    edges = np.linspace(-1, 1, 256)
    action = ((edges[:-1] + edges[1:]) / 2)[[0, 127, 254]]
    expected = np.where([True, True, False], (action + 1) * np.array([6., 4., 4.]) / 2 + [-2, 1, 9], action)
    assert torch.equal(actual["known"], torch.from_numpy(expected))


def test_openvla_published_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.openvla import StandaloneOpenVLA

    config = {
        "model_type": "openvla", "llm_backbone_id": "llama2-7b-pure",
        "vision_backbone_id": "dinosiglip-vit-so-224px", "text_config": {"vocab_size": 32064},
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneOpenVLA(config)
        shapes, packed = _source_shapes(model)
    assert len(shapes) == 969 and len(packed) == 224
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "4839558ef4668c4d77bb4011f8d8447e50ed0f342650b712937943b3c04e4bdd"


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
