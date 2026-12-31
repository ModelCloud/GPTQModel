# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed byte generation and whole-batch versus request-private patch geometry."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


_FIRST = [7, 9, 2, 11, 4, 19, 22, 5]
_SECOND = [7, 2, 4, 11, 18, 19, 24, 8]


def _model_config():
    from tests.test_blt_local_port import tiny

    return tiny() | {"model_type": "blt", "tie_word_embeddings": False}


def _load_reference_state(model, reference):
    def mapped(key):
        return (
            key.replace(".q_proj.", ".q.")
            .replace(".k_proj.", ".k.")
            .replace(".v_proj.", ".v.")
            .replace(".o_proj.", ".out.")
            .replace(".gate_proj.", ".gate.")
            .replace(".up_proj.", ".up.")
            .replace(".down_proj.", ".down.")
            .replace(".post_attention_layernorm.", ".post_attn_layernorm.")
            .replace(".embed_tokens.", ".token_embedding.")
        )

    model.load_state_dict({mapped(key): value for key, value in reference.state_dict().items()}, strict=True)


def _with_dropout(config, dropout):
    config = dict(config)
    for name in ("encoder_config", "decoder_config", "global_config", "patcher_config"):
        config[name] = config[name] | {"dropout": dropout}
    return config


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    from safetensors.torch import save_file

    from gptqmodel_torch.blt import StandaloneBlt

    config = _model_config()
    torch.manual_seed(31)
    model = StandaloneBlt(config, dense=True)
    with torch.no_grad():
        model.model.patcher.lm_head.weight.mul_(3)
    path = tmp_path_factory.mktemp("blt-source")
    (path / "config.json").write_text(json.dumps(config))
    save_file(model.state_dict(), path / "model.safetensors")
    (path / "tokenizer.json").write_text("{}\n")
    return path


@torch.inference_mode()
def _packed_worker(source, output, fmt, device):
    from safetensors.torch import save_file

    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    quantize_checkpoint(source, output, group_size=16, checkpoint_format=fmt)
    assert (source / "tokenizer.json").read_bytes() == (output / "tokenizer.json").read_bytes()
    targets = [name for name, _ in checkpoint_tensors(output) if name.endswith(".qweight")]
    assert len(targets) == 14 and all(name.startswith("model.global_transformer.layers.") for name in targets)
    model = load_checkpoint(output, device=device, dtype=torch.float32)
    ids = torch.tensor([_FIRST, _SECOND], device=device)
    fixed = torch.tensor([[1, 3, 2, 2], [1, 7, 0, 0]], device=device)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0, 0]], device=device)
    entropy = model(ids, use_cache=True)
    assert entropy.cache is None
    with pytest.raises(ValueError, match="replay the complete byte prefix"):
        model(ids, cache=object())
    logits = {"entropy": entropy.logits.cpu(), "fixed": model(ids, patch_lengths=fixed, attention_mask=mask).logits.cpu()}
    expected = {name: model.generate_tokens(ids[i:i+1], max_new_tokens=3)[0].tolist()
                for i, name in enumerate(("first", "second"))}
    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    dispatch.submit("first", _FIRST, max_new_tokens=3)
    dispatch.submit("second", _SECOND, max_new_tokens=3)
    got = {name: [] for name in expected}
    for _ in range(3):
        for name, token, done in dispatch.step():
            got[name].append(token)
            assert done == (len(got[name]) == 3)
        assert not dispatch._prefix and all(not request.pages for request in dispatch._active.values())
    assert got == expected
    logits["generated"] = torch.tensor([got["first"], got["second"]])
    save_file(logits, output.parent / "standalone.safetensors")


@pytest.mark.parametrize("fmt", ("gemm", "gptq_v2"))
@pytest.mark.parametrize("device", ("cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)))
@torch.inference_mode()
def test_blt_weight_only_generation_without_transformers(source, tmp_path, fmt, device):
    from safetensors.torch import load_file

    from gptqmodel.models.ports.blt import BltConfig, BltForCausalLM
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_standalone_beam import unpack_weights

    output = tmp_path / "packed"
    subprocess.run([sys.executable, "-m", __name__, str(source), str(output), fmt, device], check=True, timeout=180)
    config = BltConfig.load(source, attn_implementation="eager")
    dense = BltForCausalLM(config).to(device).eval()
    dense.load_state_dict(unpack_weights(dict(checkpoint_tensors(output)), fmt, 16, torch.float32), strict=True)
    ids = torch.tensor([_FIRST, _SECOND], device=device)
    fixed = torch.tensor([[1, 3, 2, 2], [1, 7, 0, 0]], device=device)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0, 0]], device=device)
    actual = load_file(tmp_path / "standalone.safetensors")
    torch.testing.assert_close(actual["entropy"], dense(ids, use_cache=False).logits.cpu(), atol=2e-5, rtol=2e-5)
    expected = dense(ids, patch_lengths=fixed, attention_mask=mask, use_cache=False).logits.cpu()
    torch.testing.assert_close(actual["fixed"], expected, atol=2e-5, rtol=2e-5)
    generated = torch.cat([dense.generate(row, max_new_tokens=3, do_sample=False)[:, -3:] for row in ids.split(1)])
    assert torch.equal(actual["generated"], generated.cpu())


@torch.inference_mode()
def test_blt_replay_keeps_entropy_patch_cohorts_independent():
    from gptqmodel.models.definitions.blt import BltQModel
    from gptqmodel.models.ports.blt import BltConfig, BltForCausalLM
    from gptqmodel_torch.blt import StandaloneBlt
    from gptqmodel_torch.blt_ops import entropy_patches

    config = _model_config() | {"patching_threshold": 4.6}
    torch.manual_seed(1)
    standalone = StandaloneBlt(config, dense=True)
    standalone.model.patcher.lm_head.weight.mul_(3)
    integrated = BltForCausalLM(BltConfig(**config)).eval()
    integrated.load_state_dict(standalone.state_dict(), strict=True)
    ids = torch.tensor([_FIRST, _SECOND])
    patches = entropy_patches(integrated.model.patcher, ids, 1, 4, 4.6, None)
    assert patches.tolist() == [[1, 7, 0], [1, 4, 3]]
    batched = integrated(ids, use_cache=False).logits[:, -1].argmax(-1).tolist()
    singleton = [integrated(row, use_cache=False).logits[:, -1].argmax(-1).item() for row in ids.split(1)]
    assert batched == [149, 158] and singleton == [16, 158]
    for model in (standalone, BltQModel(model=integrated, quantized=False, quantize_config=None)):
        dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        dispatch.submit("first", _FIRST, max_new_tokens=1)
        dispatch.submit("second", _SECOND, max_new_tokens=1)
        assert dispatch.step() == [("first", 16, True), ("second", 158, True)]


def test_blt_published_checkpoint_inventory():
    from gptqmodel_torch.blt import StandaloneBlt
    from gptqmodel_torch.checkpoint import _source_shapes, runtime_checkpoint_key_map
    from tests.test_blt_local_port import Reference, ReferenceConfig

    config = {"model_type": "blt", "encoder_config": {"intermediate_size": 2816},
              "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True}}
    with torch.device("meta"):
        model = StandaloneBlt(config)
        reference = Reference(ReferenceConfig(encoder_config={"intermediate_size": 2816}))
        shapes, targets = _source_shapes(model)
    assert (len(shapes), len(targets)) == (510, 175)
    released_shapes = {name: tuple(weight.shape) for name, weight in reference.state_dict().items()}
    inventory = sorted((name, list(shape)) for name, shape in released_shapes.items())
    assert hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest() == (
        "dcf11022a57166fc51e7f364d2e6a077c1a96c84c47172e8516b3f79d122c507"
    )
    key_map = runtime_checkpoint_key_map(model, released_shapes)
    assert len(set(key_map.values())) == len(released_shapes)
    assert shapes == {runtime: released_shapes[released] for released, runtime in key_map.items()}


@pytest.mark.parametrize("implementation", ("eager", "sdpa", None))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_blt_standalone_attention_backend_matches_reference(implementation, dtype):
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers import BltConfig as ReferenceConfig
    from transformers import BltForCausalLM as Reference

    from gptqmodel_torch.blt import StandaloneBlt

    config = _model_config()
    for name in ("encoder_config", "decoder_config", "global_config", "patcher_config"):
        config[name] = config[name] | {"num_key_value_heads": 2}
    if implementation is None:
        config.pop("attn_implementation")
    else:
        config["attn_implementation"] = implementation
    reference = Reference(ReferenceConfig(**config)).to(dtype).eval()
    standalone = StandaloneBlt(config, dense=True).to(dtype).eval()
    _load_reference_state(standalone, reference)
    ids = torch.tensor([[7, 9, 2, 11, 4, 19, 22, 5], [3, 8, 1, 15, 6, 12, 4, 9]])
    patches = torch.tensor([[1, 3, 2, 2], [1, 4, 3, 0]])
    with torch.inference_mode():
        expected = reference(ids, patch_lengths=patches, use_cache=False).logits
        actual = standalone(ids, patch_lengths=patches, use_cache=False).logits
    atol = 3e-2 if dtype == torch.bfloat16 else 2e-5
    torch.testing.assert_close(actual.float(), expected, atol=atol, rtol=0)


def test_blt_standalone_training_dropout_matches_reference():
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers import BltConfig as ReferenceConfig
    from transformers import BltForCausalLM as Reference

    from gptqmodel_torch.blt import StandaloneBlt

    config = _with_dropout(_model_config(), 0.5)
    reference = Reference(ReferenceConfig(**config)).eval()
    standalone = StandaloneBlt(config, dense=True).eval()
    _load_reference_state(standalone, reference)
    reference.train()
    standalone.train()
    ids = torch.tensor([[7, 9, 2, 11, 4, 19, 22, 5]])
    patches = torch.tensor([[1, 3, 2, 2]])
    with torch.no_grad():
        torch.manual_seed(1234)
        expected = reference(ids, patch_lengths=patches, use_cache=False).logits
        torch.manual_seed(1234)
        actual = standalone(ids, patch_lengths=patches, use_cache=False).logits
        torch.manual_seed(5678)
        expected_other = reference(ids, patch_lengths=patches, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
    assert (expected - expected_other).abs().max().item() > 0.1


if __name__ == "__main__":
    _packed_worker(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
