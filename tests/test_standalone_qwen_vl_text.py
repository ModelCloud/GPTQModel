# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel import OffloadConfig
from gptqmodel.utils.load_policy import PlacementConfig


@pytest.fixture(
    scope="module",
    params=[
        ("qwen2_vl_text", "gptq_v2"),
        ("qwen2_5_vl_text", "awq"),
        ("qwen2_vl_text", "calibrated"),
        ("qwen2_5_vl_text", "calibrated"),
    ],
    ids=lambda case: "-".join(case),
)
def packed(tmp_path_factory, request):
    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, SaveConfig, ShardConfig
    from gptqmodel.models.ports.native.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLTextConfig
    from gptqmodel.models.ports.native.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel
    from gptqmodel.models.ports.native.qwen2_vl.configuration_qwen2_vl import Qwen2VLTextConfig
    from gptqmodel.models.ports.native.qwen2_vl.modeling_qwen2_vl import Qwen2VLTextModel
    from gptqmodel.quantization import AWQConfig
    from tests.test_qwen2_5_vl_local_port import save_tokenizer
    from tests.test_standalone_llama import _CALIBRATION_IDS, _worker, convert_sharded

    family, mode = request.param

    options = json.loads(
        (Path(__file__).parent / "fixtures/ports/qwen2_5_vl/fixtures/published_headless_config.json").read_text()
    )
    for key in ("architectures", "model_type"):
        options.pop(key)
    options.update(vocab_size=96, hidden_size=32, intermediate_size=64, pad_token_id=0, eos_token_id=2)
    if family == "qwen2_5_vl_text":
        options.update(
            layer_types=["full_attention", "sliding_attention"],
            use_sliding_window=True,
            sliding_window=3,
            max_window_layers=1,
        )
    root = tmp_path_factory.mktemp(family)
    config, cls = (
        (Qwen2VLTextConfig, Qwen2VLTextModel)
        if family == "qwen2_vl_text"
        else (Qwen2_5_VLTextConfig, Qwen2_5_VLTextModel)
    )
    torch.manual_seed(45)
    if mode == "calibrated":
        # Hold the head dimension constant while exercising multiple activation-order groups.
        options.update(hidden_size=64, num_attention_heads=8, num_key_value_heads=4)
    model = cls(config(**options)).half().eval()
    model.save(root / "source", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="24KB")))
    save_tokenizer(root / "source")
    if mode == "calibrated":
        from gptqmodel_torch.checkpoint import checkpoint_tensors

        packed = convert_sharded(root / "source", root / "packed", "calibrate_gptq_v2")
        # Compute the activation-order groups from the actual native Q projection inputs.
        activations = []
        hook = model.layers[0].self_attn.q.register_forward_pre_hook(
            lambda module, args: activations.append(args[0].detach().reshape(-1, options["hidden_size"]))
        )
        try:
            with torch.inference_mode():
                for sequence in _CALIBRATION_IDS:
                    model(input_ids=torch.tensor([sequence]), use_cache=False)
        finally:
            hook.remove()
        channels = torch.cat(activations).float().square().sum(0).argsort(descending=True, stable=True)
        expected = torch.empty_like(channels, dtype=torch.int32)
        unpermuted_groups = torch.arange(channels.numel(), dtype=torch.int32) // 32
        expected[channels] = unpermuted_groups
        assert not torch.equal(expected, unpermuted_groups)
        state = dict(checkpoint_tensors(packed))
        for name in ("q", "k", "v"):
            assert torch.equal(state[f"layers.0.self_attn.{name}.g_idx"], expected)
    elif mode == "gptq_v2":
        _worker("convert_gptq_v2", root / "source", "cpu", root / "packed")
    else:
        quant = AWQConfig(placement=PlacementConfig(device="cpu"), bits=4, group_size=32, sym=False, offload=OffloadConfig(enabled=False), fallback=None)
        native = GPTQModel.load(
            str(root / "source"),
            quantization=quant,
            backend=BACKEND.TORCH,
            dtypes=DtypeConfig(compute=torch.float16),
            attn=EagerAttn(),
        )
        ids = torch.randint(3, 96, (4, 24))
        native.quantize(
            CalibrationConfig(dataset=[{"input_ids": row.tolist()} for row in ids], min_length=1),
            backend=BACKEND.AWQ_TORCH,
        )
        native.save(str(root / "packed"))
    return root / "packed"


@torch.inference_mode()
def run(mode, checkpoint, device, destination):
    if mode == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint

        model = load_checkpoint(checkpoint, device=device).eval()
        assert not hasattr(model, "lm_head")
        with pytest.raises(NotImplementedError, match="trained LM head"):
            model.continuous_dispatch()
    else:
        from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig

        model = GPTQModel.load(
            str(checkpoint), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
        ).model.eval()
    tokens = torch.tensor([[3, 9, 4, 7, 10, 11, 6]], device=device)
    pos = torch.arange(tokens.size(-1), device=device)[None]
    axes = torch.stack((pos, pos // 2, pos % 3))
    packed_positions = torch.cat((torch.tensor([[[0, 1, 2, 0, 1, 2, 3]]], device=device), axes))
    features = {}
    for name, positions in (("text", pos), ("axes", axes), ("packed", packed_positions)):
        features[name] = model(input_ids=tokens, position_ids=positions, use_cache=False).last_hidden_state
    paired = torch.cat((tokens, tokens.flip(-1)))
    features["broadcast_axes"] = model(input_ids=paired, position_ids=axes, use_cache=False).last_hidden_state
    pad_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1]], device=device)
    padded = model(
        inputs_embeds=model.token_embedding(tokens), attention_mask=pad_mask, position_ids=axes, use_cache=False
    )
    features["padding"] = padded.last_hidden_state[:, 2:]
    if mode == "standalone":
        assert padded.last_hidden_state is padded[0] is padded["last_hidden_state"]
        assert list(padded) == ["last_hidden_state"]
        assert model(input_ids=tokens).cache is not None
    caches = [None, None]
    inputs = [tokens, tokens.flip(-1)]
    for i, (row, start, end) in enumerate(((0, 0, 3), (1, 0, 4), (0, 3, 6), (1, 4, 7), (0, 6, 7))):
        result = model(
            input_ids=inputs[row][:, start:end], position_ids=axes[:, :, start:end], cache=caches[row], use_cache=True
        )
        caches[row] = result.cache
        features[f"stream_{i}"] = result.last_hidden_state
    save_file({name: tensor.float().cpu().contiguous() for name, tensor in features.items()}, destination)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_headless_production_features(packed, device, tmp_path):
    for mode in ("reference", "standalone"):
        subprocess.run([sys.executable, "-m", __name__, mode, str(packed), device, str(tmp_path / mode)], check=True)
    predicted = load_file(tmp_path / "standalone")
    for name, value in load_file(tmp_path / "reference").items():
        torch.testing.assert_close(predicted[name], value, rtol=2e-3, atol=2e-3)


if __name__ == "__main__":
    run(*sys.argv[1:])
