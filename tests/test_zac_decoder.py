# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ZAC-1 code-to-waveform inference and checkpoint geometry."""

import json
from pathlib import Path

import pytest
import torch

from gptqmodel.models.ports.zac.modeling import ZacDecoder
from gptqmodel.utils.safe import safetensors_save_file


def config():
    return json.loads((Path(__file__).parent / "fixtures/ports/zac/decoder_config.json").read_text())


def tiny():
    cfg = config()
    cfg.update(latent_size=16, semantic_hidden_size=16, semantic_head_num_layers=1,
               semantic_head_intermediate_size=32, codebook_size=32)
    decoder = cfg["decoder_config"]
    decoder.pop("per_layer_config")
    decoder.update(hidden_sizes=[16] * 5, depths=[1] * 5, head_dim=4, latent_size=16,
                   head_num_layers=1, head_intermediate_size=32, sliding_windows=[8] * 5)
    return cfg


def test_release_geometry():
    import hashlib

    with torch.device("meta"):
        model = ZacDecoder(config())
    state = {k: list(v.shape) for k, v in model.state_dict().items()}
    assert len(state) == 264
    assert hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest() == "89bb036474484c5f5b52ae9e811c01847820da7578b1e8187a4ce1bae4feac0b"


@torch.no_grad()
def test_local_decode(tmp_path):
    cfg = tiny()
    model = ZacDecoder(cfg)
    state = model.state_dict()
    key = "decoder.stages.0.layers.0.self_attn.q_proj.weight"
    state[key] = state.pop(model.checkpoint_key(key))
    state["encoder.unused"] = torch.zeros(1)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    safetensors_save_file(state, str(tmp_path / "model.safetensors"))
    loaded = ZacDecoder.from_pretrained(tmp_path)
    codes = torch.randint(32, (2, 10, 3))
    values = loaded(codes)
    assert values.shape == (2, 8820)
    torch.testing.assert_close(values, model(codes))
    with pytest.raises(ValueError):
        loaded(codes[:, :-1])
    with pytest.raises(ValueError):
        loaded(codes[:, :, :0])


@torch.no_grad()
def test_reference_decode():
    pytest.importorskip("torchaudio")
    ref = pytest.importorskip("transformers.models.zac")
    cfg = tiny()
    with torch.device("meta"):
        oracle = ref.ZacModel(ref.ZacConfig(encoder_config={"latent_size": 16, "semantic_hidden_size": 16}, **cfg))
    oracle.decoder = type(oracle.decoder)(oracle.config.decoder_config)
    oracle.quantizer.to_empty(device="cpu")
    for module in (oracle.decoder, oracle.quantizer):
        for parameter in module.parameters():
            parameter.uniform_(-0.2, 0.2)
    # Exercise the spectral cap reached by the released second iSTFT branch.
    oracle.decoder.head.branches[1].linear.bias[1] = 6.0
    local = ZacDecoder(cfg)
    local.load_state_dict({local.checkpoint_key(k): v for k, v in oracle.state_dict().items()
                           if k.startswith(("decoder.", "quantizer.")) and ".in_proj." not in k})
    codes = torch.randint(32, (1, 10, 4))
    torch.testing.assert_close(local(codes), oracle.eval().decode(codes).audio_values)
