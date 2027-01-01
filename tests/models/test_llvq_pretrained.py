# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""End-to-end LLVQ quality test on a pretrained TinyStories language model."""

import math
import os

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, LLVQConfig, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear.llvq_torch import LLVQLinear


MODEL = "Maykeye/TinyLLama-v0"
REVISION = "298338802ab94432b917bcce11382aa151aee50f"
CALIBRATION = [
    "Once upon a time, a bird built a little nest in the tree. She filled it with soft leaves.",
    "Ben and Anna went to the park together. Anna brought her red ball and Ben brought a kite.",
    "The little mouse was hungry. It found a piece of cheese under the table and ate it all.",
    "Dad put on his boots and went out into the rain. His daughter ran behind him with her umbrella.",
    "A girl named Lily planted a tiny seed. Every morning she gave it water and watched it grow.",
    "There was a big blue boat on the lake. A boy sat in the boat and looked for fish.",
    "The puppy lost his new toy. He looked under the bed, but he found an old sock instead.",
    "On a sunny morning, two friends packed their bags and set off to visit the farm.",
]
HELD_OUT = [
    "One day a little girl saw a frog by the pond. She sat down very quietly. The frog jumped into the water.",
    "Tom wanted to bake a cake for his sister. He asked his mom for help. Together they mixed the eggs and flour.",
    "A sleepy bear lived in a cave near a river. When the sun came up he walked outside to look for breakfast.",
    "The cat was stuck in a tall tree. A kind man climbed up a ladder and carried her safely to the ground.",
]


@torch.inference_mode()
def _mean_token_loss(model, sequences):
    total = 0.
    count = 0
    for ids in sequences:
        logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
        total += F.cross_entropy(logits, ids[0, 1:], reduction="sum").item()
        count += ids.numel() - 1
    return total / count


@pytest.mark.integration
@pytest.mark.model
def test_pretrained_llvq_perplexity_and_generation(tmp_path, record_property):
    source = os.environ.get("GPTQMODEL_LLVQ_TEST_MODEL")
    if source is None:
        from huggingface_hub.errors import LocalEntryNotFoundError

        try:
            source = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
        except LocalEntryNotFoundError:
            pytest.skip(f"cache {MODEL}@{REVISION} or set GPTQMODEL_LLVQ_TEST_MODEL")

    config = LLVQConfig(placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    wrapper = GPTQModel.load(source, quantization=config, dtypes=DtypeConfig(compute=torch.float32))
    sequences = [wrapper.tokenizer(text, return_tensors="pt").input_ids for text in HELD_OUT]
    dense_loss = _mean_token_loss(wrapper.model.eval(), sequences)
    wrapper.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=1, min_length=1))
    count = sum(isinstance(m, LLVQLinear) for m in wrapper.model.modules())
    assert count == 7 * wrapper.model.config.num_hidden_layers

    prompt = sequences[0][:, :8]
    kwargs = {"input_ids": prompt, "max_new_tokens": 5, "do_sample": False, "eos_token_id": None}
    with torch.inference_mode():
        expected = wrapper.model.generate(**kwargs)
    assert expected.shape[1] > prompt.shape[1]
    packed_loss = _mean_token_loss(wrapper.model.eval(), sequences)
    wrapper.save(str(tmp_path / "packed"))
    restored = GPTQModel.load(str(tmp_path / "packed"), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    assert sum(isinstance(m, LLVQLinear) for m in restored.model.modules()) == count
    with torch.inference_mode():
        torch.testing.assert_close(restored.model.generate(**kwargs), expected, rtol=0, atol=0)
    restored_loss = _mean_token_loss(restored.model.eval(), sequences)
    assert restored_loss == pytest.approx(packed_loss, abs=1e-6)
    record_property("held_out_predictions", sum(ids.numel() - 1 for ids in sequences))
    record_property("dense_perplexity", math.exp(dense_loss))
    record_property("llvq_perplexity", math.exp(restored_loss))
    # Limit regression to one nat per predicted token on this fixed smoke corpus.
    assert restored_loss < dense_loss + 1
