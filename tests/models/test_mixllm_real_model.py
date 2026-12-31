# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real-checkpoint MixLLM quality regression.

Quantizes the same calibration windows with uniform 4-bit rows and with the
global 10% 8-bit row allocation, then compares WikiText-2 perplexity on the packed models. The mixed-precision allocation must lower perplexity.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.quantization.config import MixLLMConfig


LOCAL_MODEL = Path("/monster/data/model/Qwen2.5-0.5B-Instruct")
HF_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_ENV = "GPTQMODEL_MIXLLM_REAL_MODEL"
CALIBRATION_ROWS = 8
EVAL_ROWS = 4
SEQ_LEN = 512
DTYPE = torch.bfloat16

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="real-checkpoint MixLLM regression needs an accelerator",
)


def _resolve_model() -> str:
    override = os.environ.get(MODEL_ENV)
    if override:
        return override
    if LOCAL_MODEL.is_dir():
        return str(LOCAL_MODEL)
    raise pytest.skip.Exception(
        f"set {MODEL_ENV}, or provide the local checkpoint {LOCAL_MODEL}"
    )


def _wikitext_windows(tokenizer, split: str, rows: int, seq_len: int) -> torch.Tensor:
    from gptqmodel.utils.dataset_loader import load_dataset

    try:
        dataset = load_dataset(
            "Salesforce/wikitext", "wikitext-2-raw-v1", split=split, local_only=False
        )
    except Exception as exc:  # pragma: no cover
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
def _perplexity(model, tokens: torch.Tensor, device: torch.device) -> float:
    total_nll = 0.0
    total_tokens = 0
    tokens = tokens.to(device)
    for start in range(0, tokens.shape[1] - 1, SEQ_LEN):
        batch = tokens[:, start : start + SEQ_LEN]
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


def _dense_score(model_id, eval_tokens):
    model = GPTQModel.load(model_id, placement=PlacementConfig(device="cuda"), dtypes=DtypeConfig(compute=DTYPE))
    model.model.to("cuda").eval()
    return _perplexity(model.model, eval_tokens, torch.device("cuda"))


def _score(model_id, calibration, eval_tokens, high_percent):
    qcfg = MixLLMConfig(
        bits=4,
        high_bits=8,
        high_percent=high_percent,
        group_size=128,
        use_clip=True,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cuda"),
    )
    model = GPTQModel.load(model_id, quantization=qcfg, dtypes=DtypeConfig(compute=DTYPE))
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=2),
        backend=BACKEND.MIXLLM_TORCH,
    )
    model.model.to("cuda").eval()
    return _perplexity(model.model, eval_tokens, torch.device("cuda"))


def test_mixllm_global_allocation_lowers_perplexity():
    model_id = _resolve_model()
    from gptqmodel import Tokenizer

    tokenizer = Tokenizer.load(src=model_id)
    calibration_ids = _wikitext_windows(tokenizer, "train", CALIBRATION_ROWS, SEQ_LEN)
    calibration = [
        tokenizer.decode(row.tolist())
        for row in calibration_ids.reshape(-1, SEQ_LEN)
    ]
    eval_tokens = _wikitext_windows(tokenizer, "test", EVAL_ROWS, SEQ_LEN)

    dense_ppl = _dense_score(model_id, eval_tokens)
    uniform_ppl = _score(model_id, calibration, eval_tokens, 0.0)
    mixed_ppl = _score(model_id, calibration, eval_tokens, 10.0)
    print({
        "dense_ppl": dense_ppl,
        "uniform_w4_ppl": uniform_ppl,
        "mixllm_w4_8_ppl": mixed_ppl,
    })
    assert mixed_ppl < uniform_ppl, (
        f"MixLLM 10% W8 perplexity {mixed_ppl:.4f} must be below uniform W4 "
        f"{uniform_ppl:.4f} on identical calibration and evaluation windows"
    )
