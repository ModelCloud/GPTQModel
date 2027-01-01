# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn

from gptqmodel import BACKEND, DtypeConfig, GPTQModel
from gptqmodel.models.ports.native.mpt.configuration_mpt import MptConfig
from gptqmodel.models.ports.native.mpt.modeling_mpt import MptForCausalLM
from gptqmodel.quantization.config import CalibrationConfig, GPTQConfig
from gptqmodel.utils.load_policy import PlacementConfig
from tests.test_llama_local_port import save_tokenizer


@pytest.mark.parametrize("ratio", [2, 4])
def test_native_mpt_expansion_ratio_loads_and_calibrates_checkpoint(tmp_path, ratio):
    torch.manual_seed(42)
    config = MptConfig(d_model=32, n_heads=4, n_layers=1, vocab_size=96, max_seq_len=32,
                       expansion_ratio=ratio, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    source = tmp_path / "source"
    reference = MptForCausalLM(config).eval()
    # Build the checkpoint's FFN width independently of the native constructor.
    mlp = reference.transformer.blocks[0].mlp
    mlp.up = nn.Linear(32, 32 * ratio, bias=False)
    mlp.down = nn.Linear(32 * ratio, 32, bias=False)
    reference.save(source)
    save_tokenizer(source)
    wrapper = GPTQModel.load(str(source), quantization=GPTQConfig(bits=4, group_size=32, placement=PlacementConfig(device="cpu")),
                             backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float32))
    candidate = wrapper.model.transformer.blocks[0].mlp
    assert candidate.up.weight.shape == (32 * ratio, 32)
    assert candidate.down.weight.shape == (32, 32 * ratio)
    ids = torch.tensor([[1, 4, 6, 7, 9]])
    row = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    wrapper.quantize(CalibrationConfig(dataset=[row] * 3, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    with torch.inference_mode():
        logits = wrapper.model(**row, use_cache=False).logits
    assert logits.shape == (1, 5, config.vocab_size)
    assert torch.isfinite(logits).all()
