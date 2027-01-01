# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from test_llama_local_port import save_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.pytorch_utils import Conv1D

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig


@pytest.mark.parametrize("family", [
    "moshi", "biogpt", "cpmant", "ctrl", "gpt_neox_japanese", "jais2", "modernbert-decoder", "nanochat", "openai-gpt", "persimmon",
])
@pytest.mark.parametrize("recipe", [AWQConfig, GPTQConfig])
def test_public_dense_quantize_pack_reload(family, recipe, tmp_path):
    dimensions = {"moshi": {"ffn_dim": 64}, "cpmant": {"dim_head": 8, "dim_ff": 64, "prompt_length": 3}, "ctrl": {"dff": 64}, "modernbert-decoder": {"cls_token_id": 0, "sep_token_id": 2}}
    config = AutoConfig.for_model(
        family, vocab_size=64, hidden_size=32, intermediate_size=64, num_attention_heads=4,
        num_key_value_heads=4, num_hidden_layers=2, bos_token_id=0, eos_token_id=2, pad_token_id=1,
        **dimensions.get(family, {}),
    )
    torch.manual_seed(893)
    original = AutoModelForCausalLM.from_config(config).eval()
    src = tmp_path / "source"
    original.save_pretrained(src)
    save_tokenizer(src)
    targets = {n for n, m in original.named_modules()
               if (".layers." in n or ".h." in n) and isinstance(m, (torch.nn.Linear, Conv1D))}
    wrapper = GPTQModel.load(
        str(src), quantization=recipe(placement=PlacementConfig(device="cpu"), bits=4, group_size=16,
                                            offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload'))),
        backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn(),
    )
    assert type(wrapper) is MODEL_MAP[family]
    # The saved checkpoint uses the released spellings; resolve them through
    # the same boundary the loader uses so the comparison is on runtime names.
    from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map

    definition = MODEL_MAP[family]
    convert = getattr(definition, "checkpoint_key_for_load", None)
    released = [f"{target}.weight" for target in targets]
    if convert is not None:
        released = [convert(name) for name in released]
    targets = {name.removesuffix(".weight") for name in runtime_checkpoint_key_map(wrapper.model, released).values()}
    ids = torch.tensor([[3, 10, 21, 7, 17, 2, 11, 6]])
    samples = [{"input_ids": tokens, "attention_mask": torch.ones_like(tokens)} for tokens in (ids, ids.flip(-1))]
    wrapper.quantize(CalibrationConfig(dataset=samples, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = {n for n, m in wrapper.model.named_modules() if isinstance(m, BaseQuantLinear)}
    assert packed == targets
    with torch.inference_mode():
        before = wrapper.model(ids, use_cache=False).logits
    assert torch.isfinite(before).all()
    wrapper.save(str(tmp_path / "packed"))
    restored = GPTQModel.load(str(tmp_path / "packed"), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"),
                              dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn())
    with torch.inference_mode():
        after = restored.model(ids, use_cache=False).logits
    torch.testing.assert_close(after, before, atol=0, rtol=0)
