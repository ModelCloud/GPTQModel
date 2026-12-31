# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""An explicit ``device`` must place a dense load, not an automatic policy (#5373).

``GPTQModel.load(dense, device="cpu")`` used the resolved device for dtype
selection and then placed the model with an automatic policy whenever the caller
omitted a placement. On a CUDA host that filled the first visible GPU, so the
returned model lived on ``cuda:0`` although the caller asked for CPU. The dense
path turns an explicit device into a whole-model placement.
"""

from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from gptqmodel import GPTQModel, PlacementConfig
from gptqmodel.models._const import DEVICE
from gptqmodel.models.loader import _dense_placement
from gptqmodel.weight_loader import Placement
from tests.tiny_remote_models import build_wordlevel_tokenizer


pytestmark = [pytest.mark.cpu]


def _tiny_dense(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(directory)
    build_wordlevel_tokenizer().save(directory)
    return directory


def test_dense_placement_is_accel_auto_when_nothing_is_requested():
    assert _dense_placement(None, None, None) == Placement.single("accel:auto")


def test_dense_placement_turns_an_explicit_device_into_a_whole_model_placement():
    assert _dense_placement("cpu", None, torch.device("cpu")) == Placement.single("cpu")
    assert _dense_placement(torch.device("cpu"), None, torch.device("cpu")) == Placement.single("cpu")
    assert _dense_placement("cuda:0", None, torch.device("cuda", 0)) == Placement.single("cuda:0")
    # The DEVICE enum resolution drops the ordinal, so the family target is the
    # accelerator's default device.
    assert _dense_placement(DEVICE.CPU, None, torch.device("cpu")) == Placement.single("cpu")


def test_dense_placement_lets_an_explicit_placement_win():
    explicit = Placement({"": "cuda:0"})

    assert _dense_placement("cpu", explicit, torch.device("cpu")) is explicit
    assert _dense_placement("cpu", "accel", torch.device("cpu")) == Placement.single("accel")
    assert _dense_placement("cpu", {"": "cuda:1"}, torch.device("cpu")) == Placement({"": "cuda:1"})


def test_dense_placement_leaves_a_device_pool_to_the_layer_split():
    pool = (torch.device("cuda", 0), torch.device("cuda", 1))

    assert _dense_placement(["cuda:0", "cuda:1"], None, pool) is None


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="reproducing the auto placement needs a visible CUDA accelerator",
)
def test_dense_load_honors_device_cpu_on_a_cuda_host(tmp_path):
    checkpoint = _tiny_dense(tmp_path / "dense")

    model = GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cpu"))
    devices = {str(parameter.device) for parameter in model.model.parameters()}

    assert devices == {"cpu"}, f"device='cpu' must not load onto the visible GPU: {devices}"


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="reproducing the auto placement needs a visible CUDA accelerator",
)
def test_dense_load_honors_an_explicit_cuda_ordinal(tmp_path):
    checkpoint = _tiny_dense(tmp_path / "dense")

    model = GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cuda:0"))
    devices = {str(parameter.device) for parameter in model.model.parameters()}

    assert devices == {"cuda:0"}, devices
