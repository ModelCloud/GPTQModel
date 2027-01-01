# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""End-to-end GPTQ quantization smoke test for the Phi-3-small port."""

import base64
import json
import shutil
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel import BACKEND, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, RuntimeConfig
from gptqmodel.models.ports.phi3small import (
    SUPPRESSED_TOKEN_IDS,
    Phi3SmallConfig,
    Phi3SmallForCausalLM,
    Phi3SmallTokenizer,
)
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import CalibrationConfig, QuantizeConfig


@pytest.fixture
def work_dir():
    root = Path(__file__).resolve().parents[1]
    path = Path(tempfile.mkdtemp(prefix=".phi3small-gptq-", dir=root))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_tiny_gptq_pack_save_reload_generate(work_dir):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    try:
        source = work_dir / "source"
        source.mkdir()
        config = Phi3SmallConfig(
            vocab_size=100352,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            ff_intermediate_size=24,
            gegelu_pad_to_256=False,
            blocksparse_block_size=4,
            blocksparse_num_local_blocks=1,
            blocksparse_vert_stride=3,
            dense_attention_every_n_layers=2,
            dummy_token_indices=[100255],
            embedding_dropout_prob=0.0,
            attention_dropout_prob=0.0,
            ffn_dropout_prob=0.0,
            pad_token_id=100257,
            bos_token_id=100257,
            eos_token_id=100257,
            mup_embedding_multiplier=1.0,
            mup_width_multiplier=1.0,
            mup_use_scaling=True,
        )
        model = Phi3SmallForCausalLM(config).eval()
        model.save(source)
        vocab_path = source / "cl100k_base.tiktoken"
        vocab_path.write_bytes(
            b"".join(
                base64.b64encode(bytes([value])) + b" " + str(value).encode() + b"\n"
                for value in range(256)
            )
        )
        tokenizer = Phi3SmallTokenizer(
            vocab_file=str(vocab_path),
            pad_token="<|endoftext|>",
            bos_token="<|endoftext|>",
            eos_token="<|endoftext|>",
        )
        tokenizer.save(source)

        quantize_config = QuantizeConfig(
            bits=4,
            group_size=16,
            desc_act=False,
            runtime=RuntimeConfig(torch_compile=False),
            offload=OffloadConfig(enabled=False),
            placement=PlacementConfig(device="cpu"),
        )
        wrapper = GPTQModel.load(
            str(source),
            quantization=quantize_config,
            backend=BACKEND.TORCH,
            dtypes=DtypeConfig(compute=torch.float32),
        )
        calibration = CalibrationConfig(
            dataset=[[3, 4, 5, 6, 7, 8, 9, 10] for _ in range(4)],
            batch_size=2,
            min_length=1,
        )
        prompt = torch.tensor([[100257, 3, 4, 5]], dtype=torch.long)
        with torch.no_grad():
            dense_logits = wrapper.model(input_ids=prompt, use_cache=False).logits.float()

        wrapper.quantize(calibration=calibration, backend=BACKEND.TORCH)
        assert wrapper.quantized is True
        assert len(
            [module for module in wrapper.model.modules() if isinstance(module, TorchLinear)]
        ) == 8

        saved = work_dir / "quantized"
        wrapper.save(str(saved))
        config_path = saved / "quantize_config.json"
        quantize_config_data = json.loads(config_path.read_text())
        quantize_config_data["compile"] = False
        config_path.write_text(json.dumps(quantize_config_data))
        for filename in (
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "quantize_config.json",
            "tokenizer_config.json",
            "cl100k_base.tiktoken",
        ):
            assert (saved / filename).is_file(), filename
        saved_keys = set(load_file(saved / "model.safetensors"))
        assert "model.token_embedding.weight" in saved_keys
        assert "model.embed_tokens.weight" not in saved_keys
        assert "model.layers.0.self_attn.query_key_value.weight" not in saved_keys

        reloaded = GPTQModel.load(
            str(saved),
            backend=BACKEND.TORCH,
            placement=PlacementConfig(device="cpu"),
            dtypes=DtypeConfig(compute=torch.float16),
        )
        assert reloaded.quantized is True
        assert isinstance(reloaded.model, Phi3SmallForCausalLM)
        assert reloaded.model.generation_config.eos_token_id == [100257, 100266]
        assert list(reloaded.model.generation_config.suppress_tokens) == list(
            SUPPRESSED_TOKEN_IDS
        )
        assert len(
            [
                module
                for module in reloaded.model.modules()
                if isinstance(module, TorchLinear)
            ]
        ) == 8

        with torch.no_grad():
            quantized_logits = reloaded.model(
                input_ids=prompt, use_cache=False
            ).logits.float()
        kept = torch.ones(config.vocab, dtype=torch.bool)
        kept[config.dummy_token_indices] = False
        dense_kept = dense_logits[..., kept]
        quantized_kept = quantized_logits[..., kept]
        delta = quantized_kept - dense_kept
        metrics = {
            "mse": delta.square().mean().item(),
            "max_abs": delta.abs().max().item(),
            "relative_l2": (delta.norm() / dense_kept.norm()).item(),
            "cosine_similarity": torch.nn.functional.cosine_similarity(
                dense_kept.flatten(), quantized_kept.flatten(), dim=0
            ).item(),
        }
        assert torch.isfinite(quantized_logits).all()
        assert metrics["relative_l2"] < 0.2
        assert metrics["cosine_similarity"] > 0.9

        generated = reloaded.generate(
            input_ids=prompt,
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
        )
        assert generated.shape == (1, 6)
        assert generated.dtype == torch.int64
        assert torch.equal(generated[:, :4], prompt)
        assert int(generated.min()) >= 0
        assert int(generated.max()) < config.vocab
        assert all(
            int(token) not in SUPPRESSED_TOKEN_IDS
            for token in generated[:, 4:].flatten().tolist()
        )

        uncached_generated = reloaded.generate(
            input_ids=prompt, max_new_tokens=2, do_sample=False, use_cache=False
        )
        assert torch.equal(generated, uncached_generated)
    finally:
        torch.set_num_threads(previous_threads)
