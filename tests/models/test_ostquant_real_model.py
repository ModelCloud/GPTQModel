# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real-checkpoint OSTQuant quality regression.

The tiny-Llama tests cover the OSTQuant contract without external files.
This test pins the method's quality claim on a pretrained Qwen2.5 checkpoint:
at the paper's per-channel weight setting (``group_size=-1``), OSTQuant must
produce a lower WikiText-2 perplexity than plain GPTQ on identical calibration
and evaluation windows, so a regression that silently drops the transformation
gain fails here.

It runs only when a checkpoint is already available locally, through
``GPTQMODEL_OSTQUANT_REAL_MODEL``, the repository model cache, or the Hugging
Face cache, so it never adds a download to CI.
"""

import math
import os
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, HubConfig, OffloadConfig, PlacementConfig
from gptqmodel.quantization.config import METHOD, OstQuantConfig, QuantizeConfig


LOCAL_MODEL = Path("/monster/data/model/Qwen2.5-0.5B-Instruct")
HF_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_ENV = "GPTQMODEL_OSTQUANT_REAL_MODEL"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="real-checkpoint OSTQuant quality regression needs a GPU",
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
            "Salesforce/wikitext", "wikitext-2-raw-v1", local_only=False, split=split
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
def _perplexity(model, tokens: torch.Tensor, seq_len: int) -> float:
    total_nll = 0.0
    total_tokens = 0
    for start in range(0, tokens.shape[1] - 1, seq_len):
        batch = tokens[:, start : start + seq_len].to("cuda")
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


def _quantized_perplexity(model_id, load_kwargs, qcfg, calibration, eval_tokens, seq_len):
    model = GPTQModel.load(
        model_id,
        quantization=qcfg,
        placement=PlacementConfig(device="cuda"),
        dtypes=DtypeConfig(compute=torch.bfloat16),
        **load_kwargs,
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1),
        backend=BACKEND.GPTQ_TORCH,
    )
    if qcfg.method is METHOD.OSTQUANT:
        # The quality comparison is only meaningful if the transform stage ran.
        assert model.ostquant_stats["steps"] == qcfg.ost_steps
    model.model.to("cuda").eval()
    ppl = _perplexity(model.model, eval_tokens, seq_len)
    del model
    torch.cuda.empty_cache()
    return ppl


def test_ostquant_perplexity_beats_gptq_on_real_model():
    """WikiText-2 perplexity: the fused transforms must beat the plain GPTQ grid.

    Both methods see the same calibration windows, the same tokenizer and the
    same evaluation tokens, so only the weight transformation differs.
    """

    model_id = _resolve_model()
    load_kwargs = {"hub": HubConfig(offline=True)} if model_id == HF_MODEL_ID else {}
    calibration_rows = 64
    eval_rows = 16
    seq_len = 2048

    from gptqmodel import Tokenizer

    tokenizer = Tokenizer.load(src=model_id, **load_kwargs)
    calibration_ids = _wikitext_windows(tokenizer, "train", calibration_rows, seq_len)
    calibration = [
        tokenizer.decode(row.tolist()) for row in calibration_ids.reshape(-1, seq_len)
    ]
    eval_tokens = _wikitext_windows(tokenizer, "test", eval_rows, seq_len)

    # Per-channel weights (``group_size=-1``) are the paper's W4A16 setting and
    # the one this method claims to improve; grouped weights can match GPTQ.
    common = {
        "bits": 4,
        "group_size": -1,
        "sym": True,
        "desc_act": False,
        "offload": OffloadConfig(enabled=False),
    }
    gptq_ppl = _quantized_perplexity(
        model_id,
        load_kwargs,
        QuantizeConfig(method=METHOD.GPTQ, **common),
        calibration,
        eval_tokens,
        seq_len,
    )
    ostquant_ppl = _quantized_perplexity(
        model_id,
        load_kwargs,
        OstQuantConfig(**common),
        calibration,
        eval_tokens,
        seq_len,
    )

    print({"gptq_ppl": gptq_ppl, "ostquant_ppl": ostquant_ppl})
    assert ostquant_ppl < gptq_ppl, (
        f"OSTQuant perplexity {ostquant_ppl:.4f} must be below GPTQ {gptq_ppl:.4f} "
        "on identical per-channel calibration and evaluation windows"
    )
