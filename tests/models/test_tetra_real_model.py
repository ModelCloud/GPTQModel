# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tetra quantize, save and reload coverage on tiny and pretrained models.

The tiny codec and kernel tests cover the contract without external files.
This test pins the same contract on a pretrained Qwen2.5 checkpoint: every
projection is packed, the saved artifact reloads as ``TetraConfig`` with a
bit-identical packed payload, and the restored checkpoint generates.

The pretrained test runs when a checkpoint is available locally through
``GPTQMODEL_TETRA_REAL_MODEL``, the repository model cache, or the Hugging
Face cache, so it never adds a download to CI.
"""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from gptqmodel import (
    BACKEND,
    CalibrationConfig,
    CodeBookSearchConfig,
    DtypeConfig,
    GPTQModel,
    HubConfig,
    LLVQConfig,
    OffloadConfig,
    PlacementConfig,
    SinkTokenPolicy,
)
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.quantization.config import FORMAT, METHOD, TetraConfig
from tests.tiny_tokenizer import write_tiny_tokenizer


LOCAL_MODEL = Path("/monster/data/model/Qwen2.5-0.5B-Instruct")
HF_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_ENV = "GPTQMODEL_TETRA_REAL_MODEL"

CALIBRATION = [
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Quantization reduces the memory footprint of large language models.",
    "A short calibration sentence about the moon and the stars at night.",
    "The capital of France is Paris and the capital of Japan is Tokyo.",
    "Machine learning models learn patterns from large amounts of data.",
    "She walked through the forest and listened to the birds singing.",
    "The stock market rose sharply after the central bank announcement.",
    "A recipe for chocolate cake needs flour, sugar, eggs and cocoa.",
]


def _cached(model_id: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:  # pragma: no cover - dependency guard
        return False
    return all(
        isinstance(try_to_load_from_cache(model_id, name), str)
        for name in ("config.json", "model.safetensors")
    )


def _resolve_model() -> str:
    override = os.environ.get(MODEL_ENV)
    if override:
        return override
    if LOCAL_MODEL.is_dir():
        return str(LOCAL_MODEL)
    if _cached(HF_MODEL_ID):
        return HF_MODEL_ID
    raise pytest.skip.Exception(f"set {MODEL_ENV}, provide {LOCAL_MODEL}, or cache {HF_MODEL_ID}")


def _packed_modules(model):
    return [
        (name, module)
        for name, module in model.model.named_modules()
        if isinstance(module, TetraLinear)
    ]


def _packed_state(model):
    return {
        name: {
            key: tensor.detach().cpu()
            for key, tensor in module.state_dict().items()
            if key
            in (
                "codes",
                "shell_codes",
                "row_scales",
                "gain_centroids",
                "tail",
                "rotation_signs",
                "rotation_small",
                "bias",
            )
        }
        for name, module in _packed_modules(model)
    }


@pytest.mark.parametrize(("method", "buffer"), [("tetra", "tail"), ("tetra", "bias"), ("llvq", "shell_codes")])
def test_tiny_qwen_tetra_checkpoint_requires_payload(tmp_path, method, buffer):
    from gptqmodel.models.ports.native.qwen2.configuration_qwen2 import Qwen2Config
    from gptqmodel.models.ports.native.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    torch.manual_seed(6604)
    source = tmp_path / "source"
    config = Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=40, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        bos_token_id=2, eos_token_id=2, pad_token_id=0,
    )
    dense = Qwen2ForCausalLM(config)
    dense.model.layers[0].self_attn.q.bias.data.copy_(torch.linspace(-0.25, 0.25, 32))
    dense.save(source)
    write_tiny_tokenizer(source, vocab_size=config.vocab_size)
    if method == "llvq":
        # This fixture's Qwen config shares BOS and EOS id 2.
        tokenizer_config = source / "tokenizer_config.json"
        payload = json.loads(tokenizer_config.read_text())
        payload["bos_token"] = payload["eos_token"]
        tokenizer_config.write_text(json.dumps(payload))

    options = {"percdamp": 0.05, "placement": PlacementConfig(device="cpu"), "offload": OffloadConfig(enabled=False)}
    if method == "llvq":
        qcfg = LLVQConfig(codebook_search=CodeBookSearchConfig(preset="fast"), **options)
    else:
        qcfg = TetraConfig(search_effort="fast", **options)
    load_kwargs = {'placement': PlacementConfig(device='cpu'), 'dtypes': DtypeConfig(compute=torch.bfloat16)}
    model = GPTQModel.load(str(source), quantization=qcfg, dtypes=load_kwargs["dtypes"])
    ids = torch.randint(3, config.vocab_size, (4, 32), generator=torch.Generator().manual_seed(7))
    exclude_sinks = method == "llvq"
    if exclude_sinks:
        ids[:, 0] = model.tokenizer.bos_token_id
        ids[0, 12] = model.tokenizer.bos_token_id
    model.quantize(CalibrationConfig(
        dataset=[{"input_ids": row} for row in ids],
        min_length=1,
        attention_sink=[SinkTokenPolicy(exclude=exclude_sinks)],
    ))

    before = _packed_state(model)
    assert len(before) == 7
    projection = "model.layers.0.self_attn.q"
    assert ("shell_codes" if method == "llvq" else "codes") in before[projection]
    assert before[projection]["tail"].shape == (32, 8)
    assert before[projection]["bias"].dtype == torch.float32
    inputs = torch.randint(3, config.vocab_size, (1, 5), generator=torch.Generator().manual_seed(11))
    with torch.inference_mode():
        expected = model.model(input_ids=inputs, use_cache=False).logits
        if method == "llvq":
            expected_tokens = model.model.generate(input_ids=inputs, max_new_tokens=3, do_sample=False)
    assert torch.isfinite(expected).all()
    saved = tmp_path / method
    model.save(str(saved))
    descriptor = json.loads((saved / "config.json").read_text())["quantization_config"]
    assert descriptor["quant_method"] == descriptor["checkpoint_format"] == method
    if exclude_sinks:
        assert descriptor["meta"]["calibration_exclude_attention_sinks"] is True
    restored = GPTQModel.load(str(saved), **load_kwargs)
    assert type(restored.quantize_config) is (LLVQConfig if method == "llvq" else TetraConfig)
    assert restored.quantize_config.format.value == method
    assert {m.QUANT_TYPE for _, m in _packed_modules(restored)} == {method}
    torch.testing.assert_close(_packed_state(restored), before, rtol=0, atol=0)
    with torch.inference_mode():
        actual = restored.model(input_ids=inputs, use_cache=False).logits
        if method == "llvq":
            assert expected_tokens.shape[1] > inputs.shape[1]
            assert torch.equal(restored.model.generate(input_ids=inputs, max_new_tokens=3, do_sample=False), expected_tokens)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    resaved = tmp_path / "resaved"
    restored.save(str(resaved))
    reloaded = GPTQModel.load(str(resaved), **load_kwargs)
    torch.testing.assert_close(_packed_state(reloaded), before, rtol=0, atol=0)
    with torch.inference_mode():
        torch.testing.assert_close(reloaded.model(input_ids=inputs, use_cache=False).logits, expected, rtol=0, atol=0)

    checkpoint = saved / "model.safetensors"
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    state = load_file(str(checkpoint))
    del state[f"{projection}.{buffer}"]
    save_file(state, str(checkpoint), metadata=metadata)
    with pytest.raises(ValueError, match=rf"Missing required quantized weights.*self_attn\.q\.{buffer}"):
        GPTQModel.load(str(saved), **load_kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real-checkpoint Tetra round trip needs an accelerator")
def test_qwen_tetra_real_model_roundtrip(tmp_path):
    model_id = _resolve_model()
    load_kwargs = {"hub": HubConfig(offline=True)} if model_id == HF_MODEL_ID else {}
    qcfg = TetraConfig(search_effort="fast", percdamp=0.01, offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(
        model_id,
        quantization=qcfg,
        placement=PlacementConfig(device="cuda"),
        dtypes=DtypeConfig(compute=torch.bfloat16),
        **load_kwargs,
    )
    model.quantize(
        CalibrationConfig(dataset=CALIBRATION, batch_size=1, concat_size=128),
        backend=BACKEND.AUTO,
    )

    assert model.quantize_config.method is METHOD.TETRA
    assert model.quantize_config.format is FORMAT.TETRA
    packed = _packed_modules(model)
    assert packed, "Tetra quantization packed no projection"
    for name, module in packed:
        assert module.codes.dtype == torch.uint8
        assert module.codes.shape[1] == module.in_features // 24
        assert module.codes.shape[2] == 6

    before = _packed_state(model)
    saved = tmp_path / "tetra"
    model.save(str(saved))
    del model
    torch.cuda.empty_cache()

    restored = GPTQModel.load(str(saved), backend=BACKEND.TETRA_TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
    assert restored.quantize_config.method is METHOD.TETRA
    after = _packed_state(restored)
    assert set(before) == set(after)
    for name in before:
        for key in before[name]:
            assert torch.equal(before[name][key], after[name][key]), f"{name}.{key}"

    tokenizer = restored.tokenizer
    inputs = tokenizer("The capital of France is", return_tensors="pt").to("cuda")
    with torch.inference_mode():
        generated = restored.model.generate(
            **inputs, max_new_tokens=4, do_sample=False, use_cache=True
        )
    assert generated.shape[1] > inputs["input_ids"].shape[1]
