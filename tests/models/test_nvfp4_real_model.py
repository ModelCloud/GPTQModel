# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real-checkpoint NVFP4 Schur Replay quality and round-trip regression.

The tiny NVFP4 tests pin the codec, solver, kernel and checkpoint layout
without external files. This test pins the production path on a pretrained
Qwen2.5 checkpoint: the same calibration windows are quantized with the
max-scaled baseline and with Schur Replay, both checkpoints are saved and
reloaded through ``GPTQModel.load``, Schur Replay must lower WikiText-2
perplexity, and the reloaded packed payload and forward logits must match the
in-session model.

It runs only when a checkpoint is already available locally, through
``GPTQMODEL_NVFP4_REAL_MODEL``, the repository model cache, or the Hugging
Face cache, so it never adds a download to CI.
"""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, HubConfig, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear.nvfp4 import NVFP4Linear
from gptqmodel.quantization.config import METHOD, NVFP4Config


LOCAL_MODEL = Path("/monster/data/model/Qwen2.5-0.5B-Instruct")
HF_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_ENV = "GPTQMODEL_NVFP4_REAL_MODEL"
EXPECTED_PACKED_MODULES = 168

CALIBRATION_ROWS = 24
EVAL_ROWS = 16
SEQ_LEN = 2048
DTYPE = torch.float16

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="real-checkpoint NVFP4 regression needs an accelerator",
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


def _wikitext_windows(tokenizer, split: str, rows: int, seq_len: int) -> torch.Tensor:
    from gptqmodel.utils.dataset_loader import load_dataset
    try:
        dataset = load_dataset(
            "Salesforce/wikitext",
            "wikitext-2-raw-v1",
            split=split,
            local_only=False,
        )
    except Exception as exc:  # pragma: no cover - offline cache guard
        pytest.skip(f"WikiText-2 is not available locally: {exc}")
    text = "\n\n".join(row["text"] for row in dataset)
    tokens = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=rows * seq_len,
    ).input_ids
    usable = (tokens.shape[1] // seq_len) * seq_len
    assert usable >= seq_len
    return tokens[:, :usable]


@torch.inference_mode()
def _perplexity(model, tokens: torch.Tensor, device: torch.device, seq_len: int) -> float:
    tokens = tokens.to(device)
    total_nll = 0.0
    total_tokens = 0
    for start in range(0, tokens.shape[1] - 1, seq_len):
        batch = tokens[:, start : start + seq_len]
        if batch.shape[1] < 2:
            continue
        logits = model(batch, use_cache=False).logits[:, :-1].float()
        labels = batch[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum"
        )
        total_nll += float(loss)
        total_tokens += labels.numel()
    return math.exp(total_nll / total_tokens)


def _packed_modules(model):
    return [
        (name, module)
        for name, module in model.model.named_modules()
        if isinstance(module, NVFP4Linear)
    ]


def _packed_state(model):
    keys = ("weight", "weight_scale", "weight_scale_2", "bias")
    return {
        name: {
            key: tensor.detach().cpu()
            for key, tensor in module.state_dict().items()
            if key in keys
        }
        for name, module in _packed_modules(model)
    }


def _quantize_and_save(model_id, load_kwargs, qcfg, calibration, input_ids, saved):
    model = GPTQModel.load(
        model_id,
        quantization=qcfg,
        placement=PlacementConfig(device="cuda"),
        dtypes=DtypeConfig(compute=DTYPE),
        backend=BACKEND.NVFP4_TORCH,
        **load_kwargs,
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1),
        backend=BACKEND.NVFP4_TORCH,
    )

    assert model.quantize_config.method is METHOD.NVFP4
    packed = _packed_modules(model)
    if model_id == str(LOCAL_MODEL) or model_id == HF_MODEL_ID:
        assert len(packed) == EXPECTED_PACKED_MODULES
    else:
        assert packed
    for _, module in packed:
        assert module.weight.dtype == torch.uint8
        assert module.weight_scale.dtype == torch.uint8
        assert module.weight_scale_2.numel() == 1

    model.model.to("cuda").eval()
    before = _packed_state(model)
    device = next(model.model.parameters()).device
    with torch.inference_mode():
        logits = model.model(input_ids.to(device), use_cache=False).logits.float().cpu()
    assert torch.isfinite(logits).all()

    model.save(str(saved))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return before, logits


def _load_checkpoint(saved: Path, selector: str):
    loaded = GPTQModel.load(
        str(saved),
        backend=BACKEND.NVFP4_TORCH,
        placement=PlacementConfig(device="cuda"),
        dtypes=DtypeConfig(compute=DTYPE),
    )
    assert isinstance(loaded.quantize_config, NVFP4Config)
    assert loaded.quantize_config.method is METHOD.NVFP4
    assert loaded.quantize_config.scale_selector == selector
    return loaded


def test_qwen_nvfp4_schur_replay_real_model(tmp_path):
    """The real-model quality claim and the checkpoint round trip.

    Both selectors see the same calibration windows, tokenizer and evaluation
    tokens, and both are scored after ``save``/``GPTQModel.load``. The selector
    must change the stored block scales, Schur Replay must lower perplexity,
    and the reloaded packed payload and a fixed forward must match the
    in-session model.
    """

    model_id = _resolve_model()
    load_kwargs = {"hub": HubConfig(offline=True)} if model_id == HF_MODEL_ID else {}

    from gptqmodel import Tokenizer

    tokenizer = Tokenizer.load(src=model_id, **load_kwargs)
    calibration_ids = _wikitext_windows(tokenizer, "train", CALIBRATION_ROWS, SEQ_LEN)
    calibration = [
        tokenizer.decode(row.tolist())
        for row in calibration_ids.reshape(-1, SEQ_LEN)
    ]
    eval_tokens = _wikitext_windows(tokenizer, "test", EVAL_ROWS, SEQ_LEN)
    input_ids = tokenizer("The quick brown fox", return_tensors="pt").input_ids

    common = {
        "bits": 4,
        "group_size": 16,
        "sym": True,
        "desc_act": False,
        "offload": OffloadConfig(enabled=False),
    }

    max_path = tmp_path / "nvfp4-max"
    max_before, _ = _quantize_and_save(
        model_id,
        load_kwargs,
        NVFP4Config(scale_selector="max", **common),
        calibration,
        input_ids,
        max_path,
    )
    schur_path = tmp_path / "nvfp4-schur"
    schur_before, schur_logits = _quantize_and_save(
        model_id,
        load_kwargs,
        NVFP4Config(scale_selector="schur_replay", **common),
        calibration,
        input_ids,
        schur_path,
    )

    # Prove the selector ran: the max baseline and Schur Replay must not store
    # the same block-scale bytes.
    changed = [
        name
        for name in max_before
        if not torch.equal(
            max_before[name]["weight_scale"], schur_before[name]["weight_scale"]
        )
    ]
    assert changed, "Schur Replay produced the same block scales as the max baseline"

    max_model = _load_checkpoint(max_path, "max")
    max_ppl = _perplexity(
        max_model.model,
        eval_tokens,
        next(max_model.model.parameters()).device,
        SEQ_LEN,
    )
    del max_model
    gc.collect()
    torch.cuda.empty_cache()

    schur_model = _load_checkpoint(schur_path, "schur_replay")
    schur_ppl = _perplexity(
        schur_model.model,
        eval_tokens,
        next(schur_model.model.parameters()).device,
        SEQ_LEN,
    )

    # The checkpoint contract is the packed payload. Compare every persistent
    # tensor before and after the save/reload transition.
    after = _packed_state(schur_model)
    assert set(after) == set(schur_before)
    for name, state in schur_before.items():
        assert set(after[name]) == set(state)
        for key, tensor in state.items():
            torch.testing.assert_close(after[name][key], tensor, rtol=0, atol=0)

    loaded_device = next(schur_model.model.parameters()).device
    with torch.inference_mode():
        reloaded_logits = (
            schur_model.model(input_ids.to(loaded_device), use_cache=False)
            .logits.float()
            .cpu()
        )
    torch.testing.assert_close(reloaded_logits, schur_logits, rtol=2e-3, atol=2e-3)

    print(
        {
            "max_ppl": max_ppl,
            "schur_ppl": schur_ppl,
            "changed_modules": len(changed),
        }
    )
    assert schur_ppl < max_ppl, (
        f"Schur Replay perplexity {schur_ppl:.4f} must be below the max baseline "
        f"{max_ppl:.4f} on identical calibration and evaluation windows"
    )
