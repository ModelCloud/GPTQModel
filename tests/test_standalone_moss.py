# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MOSS Moon-003 packed inference, released checkpoint shapes and mixed-dtype KV."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"], ids=["awq", "gptq-v2"])
def packed_moss(request, tmp_path_factory):
    from gptqmodel.models.ports.moss.configuration_moss import MossConfig
    from gptqmodel.models.ports.moss.modeling_moss import MossForCausalLM
    from tests.test_moss_local_port import _write_tokenizer

    root = tmp_path_factory.mktemp("moss")
    source = root / "dense"
    config = MossConfig(
        vocab_size=320, n_layer=2, n_embd=64, n_head=8, n_inner=128, n_positions=96, rotary_dim=4,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    torch.manual_seed(13309)
    model = MossForCausalLM(config).eval().half()
    with torch.no_grad():
        for block in model.transformer.h:
            block.self_attn.causal_mask = block.self_attn.causal_mask.to(torch.uint8)
            block.input_layernorm.weight.copy_(torch.linspace(0.7, 1.3, config.n_embd))
            block.input_layernorm.bias.copy_(torch.linspace(-0.16, 0.16, config.n_embd))
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="40KB")))
    _write_tokenizer(source)
    checkpoint = root / "packed"
    _worker(request.param, source, "cpu", checkpoint)
    return checkpoint


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
@torch.inference_mode()
def test_moss_packed_cached_prefill_and_dispatch(packed_moss, device, tmp_path):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_standalone_llama import _NEW_TOKENS, _PROMPTS

    packed = dict(checkpoint_tensors(packed_moss))
    masks = [tensor for name, tensor in packed.items() if name.endswith(".causal_mask")]
    assert len(masks) == 2 and all(mask.dtype == torch.uint8 for mask in masks)
    assert sum(name.endswith(".qweight") for name in packed) == 8
    reference = GPTQModel.load(
        str(packed_moss), dtypes=DtypeConfig(compute=torch.float16), placement=PlacementConfig(device=device), backend=BACKEND.TORCH, attn=EagerAttn(),
    ).model.eval()

    output_path = tmp_path / "standalone"
    _worker("standalone", packed_moss, device, output_path)
    outputs = load_file(output_path.with_suffix(".safetensors"))
    ids = torch.tensor([[1] + [(7 * i + 13) % 95 for i in range(37)]], device=device)
    expected = reference(ids, use_cache=False).logits.cpu()
    for observed in outputs.values():
        torch.testing.assert_close(observed, expected, atol=2e-3, rtol=3e-3)
    response = json.loads(output_path.read_text())
    for name, prompt in _PROMPTS.items():
        ids = torch.tensor([prompt], device=device)
        tokens = []
        for _ in range(_NEW_TOKENS):
            token = reference(ids, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(token.item())
            ids = torch.cat((ids, token), dim=1)
        assert response[name] == tokens

    standalone = load_checkpoint(packed_moss, device=device, dtype=torch.float16)
    ids = torch.tensor([[3, 7, 5, 9, 11], [4, 6, 3, 9, 10]], device=device)
    positions = torch.tensor([[89, 90, 91, 92, 93], [91, 92, 93, 94, 95]], device=device)
    padding = torch.tensor([[1, 1, 0, 1, 1], [0, 1, 1, 1, 1]], device=device)
    standalone_cache, reference_cache = None, None
    for start, stop in [(0, 1), (1, 4), (4, 5)]:
        inputs = {"position_ids": positions[:, start:stop], "attention_mask": padding[:, :stop], "use_cache": True}
        actual = standalone(ids[:, start:stop], cache=standalone_cache, **inputs)
        expected = reference(ids[:, start:stop], cache=reference_cache, **inputs)
        torch.testing.assert_close(actual.logits, expected.logits, atol=2e-3, rtol=3e-3)
        standalone_cache = actual.cache
        reference_cache = expected.cache
        for index, (key, value) in standalone_cache.layers.items():
            assert key.dtype == torch.float32 and value.dtype == torch.float16
            native = reference_cache.layers[index]
            torch.testing.assert_close(key, native.keys, atol=2e-3, rtol=3e-3)
            torch.testing.assert_close(value, native.values, atol=2e-3, rtol=3e-3)
    with pytest.raises(ValueError, match="exceed n_positions"):
        standalone(ids[:, :1], position_ids=positions[:, -1:] + 3, cache=standalone_cache, use_cache=True)
    assert standalone_cache.get_seq_length() == 5


def test_moss_moon_003_release_manifest():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    fixture = Path(__file__).parent / "fixtures/ports/moss/released_config.json"
    config = json.loads(fixture.read_text())
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128}
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    masks = dict.fromkeys(model.auxiliary_tensor_keys, (1, 1, 2048, 2048))
    shapes.update(masks)
    assert len(projections) == 136 and len(masks) == 34 and len(shapes) == 311
    # Compare the native inventory against the published Moon-003 index.
    released_names = {
        "token_embedding": "wte", "final_layernorm": "ln_f", "input_layernorm": "ln_1",
        "self_attn": "attn", "fused_qkv": "qkv_proj", "out": "out_proj",
    }
    released = {
        ".".join(released_names.get(part, part) for part in name.split(".")): shape
        for name, shape in shapes.items()
    }
    digest = hashlib.sha256(json.dumps(released, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "df9d713196ad34f589b789894a2629a102de5d4ffceeb676f55286891106dc35"
