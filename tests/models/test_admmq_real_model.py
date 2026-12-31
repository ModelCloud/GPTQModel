# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real-checkpoint ADMM-Q quantize -> save -> reload round trip.

The tiny-Llama test covers the checkpoint contract without external files.
This test pins the same contract on a pretrained Qwen2.5 checkpoint: the whole
model is packed, the saved artifact reloads as ``ADMMQConfig`` with a
bit-identical packed payload, and the restored checkpoint generates.

It runs only when a checkpoint is already available locally, through
``GPTQMODEL_ADMMQ_REAL_MODEL``, the repository model cache, or the Hugging Face
cache, so it never adds a download to CI.
"""

import math
import os
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, HubConfig, OffloadConfig, PlacementConfig
from gptqmodel.quantization.config import METHOD, ADMMQConfig, QuantizeConfig


LOCAL_MODEL = Path("/monster/data/model/Qwen2.5-0.5B-Instruct")
HF_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_ENV = "GPTQMODEL_ADMMQ_REAL_MODEL"
EXPECTED_PACKED_MODULES = 168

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
    reason="real-checkpoint ADMM-Q round trip needs a GPU",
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
        if hasattr(module, "qweight")
    ]


def _packed_state(model):
    return {
        name: {
            key: tensor.detach().cpu()
            for key, tensor in module.state_dict().items()
            if key in ("qweight", "qzeros", "scales", "g_idx")
        }
        for name, module in _packed_modules(model)
    }


def test_qwen_admmq_real_model_roundtrip(tmp_path):
    model_id = _resolve_model()
    load_kwargs = {"hub": HubConfig(offline=True)} if model_id == HF_MODEL_ID else {}
    qcfg = ADMMQConfig(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        max_iter=60,
        update_iter=3,
        switch_iter=10,
        early_stop_tol=1e-7,
        pairswap_rounds=2,
        pairswap_pairs=32,
        pairswap_batch=16,
        offload=OffloadConfig(enabled=False),
    )
    model = GPTQModel.load(
        model_id,
        quantization=qcfg,
        placement=PlacementConfig(device="cuda"),
        dtypes=DtypeConfig(compute=torch.bfloat16),
        **load_kwargs,
    )
    model.quantize(
        CalibrationConfig(dataset=CALIBRATION, batch_size=1),
        backend=BACKEND.GPTQ_TORCH,
    )

    assert model.quantize_config.method is METHOD.ADMMQ
    packed = _packed_modules(model)
    if model_id == str(LOCAL_MODEL) or model_id == HF_MODEL_ID:
        assert len(packed) == EXPECTED_PACKED_MODULES
    else:
        assert packed
    assert all(type(module).__name__ == "TorchLinear" for _, module in packed)
    before = _packed_state(model)

    tokenizer = model.tokenizer
    input_ids = tokenizer("The quick brown fox", return_tensors="pt").input_ids.to("cuda")
    with torch.inference_mode():
        first = model.model.generate(input_ids, max_new_tokens=16, do_sample=False)
    assert first.shape[1] > input_ids.shape[1]

    saved = tmp_path / "qwen-admmq"
    model.save(str(saved))
    loaded = GPTQModel.load(
        str(saved),
        backend=BACKEND.GPTQ_TORCH,
        placement=PlacementConfig(device="cuda"),
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )

    assert isinstance(loaded.quantize_config, ADMMQConfig)
    assert loaded.quantize_config.method is METHOD.ADMMQ
    assert loaded.quantize_config.max_iter == 60
    assert loaded.quantize_config.pairswap_pairs == 32

    # The checkpoint contract is the packed payload, not the runtime path.
    after = _packed_state(loaded)
    assert set(after) == set(before)
    for name, state in before.items():
        for key, tensor in state.items():
            torch.testing.assert_close(after[name][key], tensor, rtol=0, atol=0)

    with torch.inference_mode():
        second = loaded.model.generate(input_ids, max_new_tokens=16, do_sample=False)
    assert second.shape[1] > input_ids.shape[1]
    # The checkpoint contract is the packed payload and the restored config,
    # both checked above. Decode numerics are not: the in-session model can
    # run with CPU-offload hooks while a reloaded checkpoint is materialized
    # on the device, so the continuation is only a smoke check.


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
    model.model.to("cuda").eval()
    ppl = _perplexity(model.model, eval_tokens, seq_len)
    del model
    torch.cuda.empty_cache()
    return ppl


def test_admmq_perplexity_beats_gptq_on_real_model():
    """WikiText-2 perplexity: the ADMM solve must beat the greedy sweep.

    Both methods see the same calibration windows, the same tokenizer and the
    same evaluation tokens, so only the weight solver differs.
    """

    model_id = _resolve_model()
    load_kwargs = {"hub": HubConfig(offline=True)} if model_id == HF_MODEL_ID else {}
    calibration_rows = 24
    seq_len = 2048

    from gptqmodel import Tokenizer

    tokenizer = Tokenizer.load(src=model_id, **load_kwargs)
    calibration_ids = _wikitext_windows(tokenizer, "train", calibration_rows, seq_len)
    calibration = [
        tokenizer.decode(row.tolist())
        for row in calibration_ids.reshape(-1, seq_len)
    ]
    eval_tokens = _wikitext_windows(tokenizer, "test", 16, seq_len)

    common = {
        "bits": 4,
        "group_size": 128,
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
    admmq_ppl = _quantized_perplexity(
        model_id, load_kwargs, ADMMQConfig(**common), calibration, eval_tokens, seq_len
    )

    print({"gptq_ppl": gptq_ppl, "admmq_ppl": admmq_ppl})
    assert admmq_ppl < gptq_ppl, (
        f"ADMM-Q perplexity {admmq_ppl:.4f} must be below GPTQ {gptq_ppl:.4f} "
        "on identical calibration and evaluation windows"
    )
