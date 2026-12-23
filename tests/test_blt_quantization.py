# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from test_blt_local_port import Reference, ReferenceConfig, tiny
from test_llama_local_port import save_tokenizer

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig


@pytest.mark.parametrize("recipe", [AWQConfig, GPTQConfig])
def test_calibrate_patch_backbone_save_reload(tmp_path, recipe):
    src = tmp_path / "source"
    torch.manual_seed(17)
    model = Reference(ReferenceConfig(**tiny()))
    model.save_pretrained(src)
    save_tokenizer(src)
    wrapper = GPTQModel.load(
        str(src),
        quantize_config=recipe(bits=4, group_size=16, device="cpu", fallback=None),
        backend=BACKEND.TORCH,
        dtype=torch.float16,
        attn_implementation="eager",
    )
    targets = {
        n
        for n, m in wrapper.model.named_modules()
        if n.startswith("model.global_transformer.layers.") and isinstance(m, torch.nn.Linear)
    }
    assert targets
    ids = torch.tensor([[7, 9, 2, 11, 4, 19, 22, 5]])
    patches = torch.tensor([[1, 3, 2, 2]])
    rows = [{"input_ids": ids, "patch_lengths": patches}, {"input_ids": ids.flip(-1)}]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    meta_params = [n for n, p in wrapper.model.named_parameters() if p.is_meta]
    meta_buffers = [n for n, b in wrapper.model.named_buffers() if b.is_meta]
    assert not meta_params and not meta_buffers, f"meta tensors remain: {meta_params + meta_buffers}"
    assert {n for n, m in wrapper.model.named_modules() if isinstance(m, BaseQuantLinear)} == targets
    with torch.inference_mode():
        logits = wrapper.model(ids, patch_lengths=patches, use_cache=False).logits
    assert logits.isfinite().all()
    wrapper.save(str(tmp_path / "packed"))
    restored = GPTQModel.load(
        str(tmp_path / "packed"),
        backend=BACKEND.AWQ_TORCH if recipe is AWQConfig else BACKEND.TORCH,
        device="cpu",
        dtype=torch.float16,
        attn_implementation="eager",
    )
    assert {n for n, m in restored.model.named_modules() if isinstance(m, BaseQuantLinear)} == targets
    with torch.inference_mode():
        torch.testing.assert_close(
            restored.model(ids, patch_lengths=patches, use_cache=False).logits, logits, atol=0, rtol=0
        )
