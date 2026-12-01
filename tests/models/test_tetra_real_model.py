# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real-checkpoint Tetra quantize -> save -> reload round trip.

The tiny codec and kernel tests cover the contract without external files.
This test pins the same contract on a pretrained Qwen2.5 checkpoint: every
projection is packed, the saved artifact reloads as ``TetraConfig`` with a
bit-identical packed payload, and the restored checkpoint generates.

It runs only when a checkpoint is already available locally, through
``GPTQMODEL_TETRA_REAL_MODEL``, the repository model cache, or the Hugging
Face cache, so it never adds a download to CI.
"""

import os
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.quantization.config import FORMAT, METHOD, TetraConfig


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

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="real-checkpoint Tetra round trip needs a GPU",
)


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
                "row_scales",
                "gain_centroids",
                "tail",
                "rotation_signs",
                "rotation_small",
            )
        }
        for name, module in _packed_modules(model)
    }


def test_qwen_tetra_real_model_roundtrip(tmp_path):
    model_id = _resolve_model()
    load_kwargs = {"local_files_only": True} if model_id == HF_MODEL_ID else {}
    qcfg = TetraConfig(search_effort="fast", percdamp=0.01, offload_to_disk=False)
    model = GPTQModel.load(
        model_id,
        qcfg,
        device="cuda",
        dtype=torch.bfloat16,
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

    restored = GPTQModel.load(str(saved), backend=BACKEND.TETRA_TORCH, dtype=torch.bfloat16)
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
