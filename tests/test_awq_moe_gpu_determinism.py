# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=1

"""AWQ on a routed MoE must quantize to the same tensors on every CUDA run.

Under ``ExpertsRoutingOverride`` every expert's ``down_proj`` input has the same
shape, so the plan path's sampled-row cache keyed each host copy by its
address. An expert's host copy dies when the next expert's copy replaces it in
the host cache, and the host allocator can hand that address to a later
expert. The pointer key then matched and the later ``down_proj`` was scaled
and clipped on another expert's activations. Whether the address was recycled
depended on allocation timing, so the saved ``qweight``/``scales`` changed
between identical runs on CUDA (``tests/test_checkpoint_method_compatibility.py``
``test_awq_checkpoint_recovery[*-qwen3_moe]`` failed intermittently).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer

from gptqmodel import BACKEND, GPTQModel
from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.quantization.config import (
    AWQConfig,
    CalibrationConfig,
    ExpertsRoutingOverride,
    MoEConfig,
)
from gptqmodel.utils.load_policy import PlacementConfig


pytestmark = [pytest.mark.cuda]

_NUM_EXPERTS = 8
_RUNS = 2


def _build_tiny_fixture(model_dir: Path) -> None:
    torch.manual_seed(1234)
    config = Qwen3MoeConfig(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=_NUM_EXPERTS,
        num_experts_per_tok=2,
        vocab_size=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    Qwen3MoeForCausalLM(config).half().save(model_dir)

    words = [f"w{index}" for index in range(64)]
    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.train_from_iterator(
        [" ".join(words)],
        trainer=WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]),
    )
    TokenizersBackend(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    ).save(dst=model_dir)


def _quantize(model_dir: Path, output_dir: Path) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(6789)
    calibration = [
        {
            "input_ids": torch.randint(3, 100, (1, 32), generator=generator),
            "attention_mask": torch.ones(1, 32, dtype=torch.long),
        }
        for _ in range(8)
    ]
    quantize_config = AWQConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        method=METHOD.AWQ,
        format=FORMAT.GEMM,
        placement=PlacementConfig(device="cuda:0"),
        moe=MoEConfig(routing=ExpertsRoutingOverride()),
    )
    model = GPTQModel.load(
        str(model_dir), quantization=quantize_config, backend=BACKEND.TORCH
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    model.save(str(output_dir))
    del model
    torch.cuda.empty_cache()
    return load_file(str(output_dir / "model.safetensors"))


def test_awq_moe_quantization_is_bit_identical_across_cuda_runs(tmp_path: Path):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    model_dir = tmp_path / "native"
    _build_tiny_fixture(model_dir)

    reference = _quantize(model_dir, tmp_path / "run-0")
    expert_down = [
        name for name in reference if ".mlp.experts." in name and "down.qweight" in name
    ]
    assert len(expert_down) == 2 * _NUM_EXPERTS

    for run in range(1, _RUNS):
        tensors = _quantize(model_dir, tmp_path / f"run-{run}")
        assert tensors.keys() == reference.keys()
        changed = sorted(
            name
            for name, tensor in reference.items()
            if not torch.equal(
                tensor.contiguous().reshape(-1).view(torch.uint8),
                tensors[name].contiguous().reshape(-1).view(torch.uint8),
            )
        )
        assert changed == [], (
            f"run {run} quantized {len(changed)} tensors differently from run 0, "
            f"e.g. {changed[:6]}"
        )
