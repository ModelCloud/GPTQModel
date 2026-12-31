# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Construction-time fp32 parameters in the Hunyuan-MoE, Zamba and Omni ports.

Those ports allocate one parameter in fp32 exactly as upstream Transformers
does: Hunyuan-MoE's router ``mlp.router.wg`` and Zamba's ``mamba.A_log``. A bf16
checkpoint therefore loads with those parameters still fp32. Since #4620 the
post-load guard only exempts ``_keep_in_fp32_modules(_strict)`` declarations, so
both dense loads (and Hunyuan's quantize load with ``offload_to_disk=False``)
raised "floating parameters have mixed dtypes" even though the values were not
corrupted.

The same failure recurred for Qwen2.5-Omni (#6199): upstream's
``enable_talker()`` builds the ``token2wav`` DiT/vocoder and calls
``self.token2wav.float()`` on purpose, so a bf16 Omni checkpoint legitimately
holds that whole module in fp32. Its dense load and its quantize load with
``offload_to_disk=False`` hit the guard.

The ports now declare those modules in ``_keep_in_fp32_modules_strict``. The
guard must still reject a genuinely mixed load: each negative control casts an
undeclared bf16 parameter to fp32 and expects the same error.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from gptqmodel import DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.definitions.qwen2_5_omni import Qwen2_5_OmniGPTQ
from gptqmodel.models.ports.native.hunyuan_v1_moe.configuration_hunyuan_v1_moe import HunYuanMoEV1Config
from gptqmodel.models.ports.native.hunyuan_v1_moe.modeling_hunyuan_v1_moe import HunYuanMoEV1ForCausalLM
from gptqmodel.models.ports.native.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniConfig
from gptqmodel.models.ports.native.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniForConditionalGeneration
from gptqmodel.models.ports.native.zamba.configuration_zamba import ZambaConfig
from gptqmodel.models.ports.native.zamba.modeling_zamba import ZambaForCausalLM
from gptqmodel.quantization import QuantizeConfig
from gptqmodel.utils.loading import _compile_keep_in_fp32_matcher, assert_loaded_model_state


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ports"


def _tiny_tokenizer(path: Path, vocab_size: int = 99) -> None:
    tokens = ["<pad>", "<s>", "</s>", "<unk>"] + [f"t{i}" for i in range(vocab_size - 4)]
    backend = Tokenizer(WordLevel(dict(zip(tokens, range(len(tokens)))), unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    ).save_pretrained(path)


def _tiny_hunyuan_config() -> HunYuanMoEV1Config:
    """The released Hunyuan-A13B config, shrunk to two layers and eight experts."""

    payload = json.loads((FIXTURES / "hunyuan_v1_moe" / "released_config.json").read_text())
    payload.update(
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        attention_head_dim=16,
        num_experts=8,
        moe_topk=2,
        moe_intermediate_size=[64, 64],
        num_shared_expert=[1, 1],
        vocab_size=99,
        tie_word_embeddings=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        eod_token_id=3,
        sep_token_id=4,
        dtype="bfloat16",
        torch_dtype="bfloat16",
    )
    payload.pop("auto_map", None)
    return HunYuanMoEV1Config(**payload)


def _tiny_zamba_config() -> ZambaConfig:
    """The released Zamba-7B-v1 config, shrunk to four layers."""

    payload = json.loads((FIXTURES / "zamba" / "released_config.json").read_text())
    payload.update(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        attention_head_dim=32,
        attention_hidden_size=128,
        n_mamba_heads=2,
        mamba_d_state=16,
        mamba_dt_rank=32,
        mamba_expand=2,
        layers_block_type=["mamba", "hybrid", "mamba", "hybrid"],
        vocab_size=99,
        tie_word_embeddings=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        max_position_embeddings=128,
        use_mamba_kernels=False,
        dtype="bfloat16",
        torch_dtype="bfloat16",
    )
    return ZambaConfig(**payload)


def _tiny_qwen2_5_omni_config() -> Qwen2_5OmniConfig:
    """A released-shape Qwen2.5-Omni config shrunk to one layer per tower.

    ``enable_audio_output=True`` is essential: it builds the talker and the
    ``token2wav`` DiT/vocoder that upstream keeps in fp32.
    """

    return Qwen2_5OmniConfig(
        enable_audio_output=True,
        thinker_config={
            "vision_start_token_id": 120, "vision_end_token_id": 121,
            "audio_start_token_id": 122, "audio_end_token_id": 123,
            "image_token_index": 124, "audio_token_index": 125, "video_token_index": 126,
            "user_token_id": 127,
            "text_config": {
                "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1,
                "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 128,
                "tie_word_embeddings": False, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
                "rope_parameters": {"rope_type": "default", "mrope_section": [2, 3, 3]},
            },
            "vision_config": {
                "depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
                "out_hidden_size": 64, "fullatt_block_indexes": [0],
            },
            "audio_config": {
                "d_model": 16, "encoder_layers": 1, "encoder_attention_heads": 2,
                "encoder_ffn_dim": 32, "num_mel_bins": 8, "output_dim": 64,
            },
        },
        talker_config={
            "vocab_size": 256, "embedding_size": 64, "hidden_size": 64,
            "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16, "max_position_embeddings": 128,
            "tie_word_embeddings": False, "pad_token_id": 0,
            "tts_text_start_token_id": 128, "tts_text_end_token_id": 129,
            "tts_text_pad_token_id": 130, "tts_codec_start_token_id": 131,
            "tts_codec_end_token_id": 132, "tts_codec_pad_token_id": 133,
            "tts_codec_mask_token_id": 134, "vision_start_token_id": 135,
            "vision_end_token_id": 136, "audio_start_token_id": 137,
            "audio_end_token_id": 138, "audio_token_index": 139,
            "image_token_index": 140, "video_token_index": 141,
            "rope_parameters": {"rope_type": "default", "mrope_section": [2, 3, 3]},
        },
        token2wav_config={
            "dit_config": {
                "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
                "ff_mult": 2, "emb_dim": 32, "head_dim": 16, "block_size": 4,
                "look_ahead_layers": [0], "look_backward_layers": [0], "repeats": 1,
                "num_embeds": 64, "mel_dim": 8, "dropout": 0.0, "enc_emb_dim": 8,
                "enc_dim": 8, "enc_channels": [8, 8, 8, 8, 8],
                "enc_kernel_sizes": [5, 3, 3, 3, 1], "enc_dilations": [1, 2, 3, 4, 1],
                "enc_attention_channels": 8, "enc_res2net_scale": 2, "enc_se_channels": 8,
            },
            "bigvgan_config": {
                "mel_dim": 8, "upsample_initial_channel": 16,
                "resblock_kernel_sizes": [3], "resblock_dilation_sizes": [[1, 3, 5]],
                "upsample_rates": [2], "upsample_kernel_sizes": [4],
            },
        },
    )


def _write_hunyuan_checkpoint(path: Path) -> None:
    torch.manual_seed(0)
    model = HunYuanMoEV1ForCausalLM(_tiny_hunyuan_config()).eval()
    model.to(torch.bfloat16)
    # The hub checkpoint stores the router weight as F32.
    for layer in model.model.layers:
        layer.mlp.router.wg.to(torch.float32)
    model.save(path)
    _tiny_tokenizer(path)


def _write_zamba_checkpoint(path: Path) -> None:
    torch.manual_seed(0)
    ZambaForCausalLM(_tiny_zamba_config()).eval().to(torch.bfloat16).save(path)
    _tiny_tokenizer(path)


def _write_qwen2_5_omni_checkpoint(path: Path) -> None:
    """Write the released dtype layout: bf16 towers plus an fp32 ``token2wav``."""

    torch.manual_seed(0)
    model = Qwen2_5OmniForConditionalGeneration(_tiny_qwen2_5_omni_config()).eval()
    for name, parameter in model.named_parameters():
        if not name.startswith("token2wav."):
            parameter.data = parameter.data.to(torch.bfloat16)
    model.config.dtype = torch.bfloat16
    model.save(path)
    _tiny_tokenizer(path, vocab_size=256)
    torch.save({"Chelsie": {}}, path / "spk_dict.pt")


def _skip_qwen2_5_omni_optional_load_requirements(monkeypatch) -> None:
    """These load-only checks need no audio/video packages or processor."""

    monkeypatch.setattr(Qwen2_5_OmniGPTQ, "require_load_processor", False)
    monkeypatch.setattr(Qwen2_5_OmniGPTQ, "require_pkgs", [])


def test_hunyuan_and_zamba_declare_their_construction_fp32_modules():
    """The declarations must cover the exact runtime parameter names."""

    hunyuan = HunYuanMoEV1ForCausalLM(_tiny_hunyuan_config())
    for name, parameter in hunyuan.named_parameters():
        if not name.endswith("mlp.router.wg.weight"):
            parameter.data = parameter.data.to(torch.bfloat16)
    matcher = _compile_keep_in_fp32_matcher(hunyuan)
    assert matcher is not None
    hunyuan_fp32 = {
        name for name, parameter in hunyuan.named_parameters() if parameter.dtype is torch.float32
    }
    assert hunyuan_fp32 == {
        "model.layers.0.mlp.router.wg.weight",
        "model.layers.1.mlp.router.wg.weight",
    }
    assert all(matcher(name) for name in hunyuan_fp32)

    zamba = ZambaForCausalLM(_tiny_zamba_config())
    for name, parameter in zamba.named_parameters():
        if not name.endswith("A_log"):
            parameter.data = parameter.data.to(torch.bfloat16)
    matcher = _compile_keep_in_fp32_matcher(zamba)
    assert matcher is not None
    zamba_fp32 = {
        name for name, parameter in zamba.named_parameters() if parameter.dtype is torch.float32
    }
    assert zamba_fp32 == {
        "model.layers.0.mamba.A_log",
        "model.layers.1.mamba_decoder.mamba.A_log",
        "model.layers.2.mamba.A_log",
        "model.layers.3.mamba_decoder.mamba.A_log",
    }
    assert all(matcher(name) for name in zamba_fp32)


def test_qwen2_5_omni_declares_token2wav_as_fp32():
    """The declaration must cover exactly the upstream fp32 ``token2wav`` module."""

    model = Qwen2_5OmniForConditionalGeneration(_tiny_qwen2_5_omni_config())
    for name, parameter in model.named_parameters():
        if not name.startswith("token2wav."):
            parameter.data = parameter.data.to(torch.bfloat16)
    matcher = _compile_keep_in_fp32_matcher(model)
    assert matcher is not None
    fp32_names = {
        name for name, parameter in model.named_parameters() if parameter.dtype is torch.float32
    }
    assert fp32_names
    assert all(name.startswith("token2wav.") for name in fp32_names)
    assert all(matcher(name) for name in fp32_names)
    assert not matcher("thinker.model.language_model.token_embedding.weight")


def test_hunyuan_a13b_bf16_checkpoint_loads_with_the_router_in_fp32(tmp_path):
    _write_hunyuan_checkpoint(tmp_path)

    loaded = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"))

    assert isinstance(loaded.model, HunYuanMoEV1ForCausalLM)
    router = loaded.model.model.layers[0].mlp.router.wg.weight
    assert router.dtype is torch.float32
    assert loaded.model.model.layers[0].self_attn.q.weight.dtype is torch.bfloat16


def test_hunyuan_a13b_quantize_load_without_disk_offload(tmp_path):
    _write_hunyuan_checkpoint(tmp_path)

    loaded = GPTQModel.load(
        str(tmp_path),
        quantization=QuantizeConfig(
            bits=4,
            group_size=128,
            offload=OffloadConfig(enabled=False),
            placement=PlacementConfig(device="cpu"),
        ),
    )

    assert isinstance(loaded.model, HunYuanMoEV1ForCausalLM)
    assert loaded.model.model.layers[0].mlp.router.wg.weight.dtype is torch.float32


def test_zamba_7b_v1_bf16_checkpoint_loads_with_a_log_in_fp32(tmp_path):
    _write_zamba_checkpoint(tmp_path)

    loaded = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"))

    assert isinstance(loaded.model, ZambaForCausalLM)
    assert loaded.model.model.layers[0].mamba.A_log.dtype is torch.float32
    assert loaded.model.model.layers[1].mamba_decoder.mamba.A_log.dtype is torch.float32
    assert loaded.model.model.token_embedding.weight.dtype is torch.bfloat16


@pytest.mark.parametrize("dtype", [None, torch.bfloat16], ids=["auto", "bf16"])
def test_qwen2_5_omni_bf16_checkpoint_loads_with_token2wav_in_fp32(tmp_path, monkeypatch, dtype):
    """#6199: the dense load accepts the intentionally fp32 DiT/vocoder."""

    _skip_qwen2_5_omni_optional_load_requirements(monkeypatch)
    _write_qwen2_5_omni_checkpoint(tmp_path)

    load_kwargs = {} if dtype is None else {'dtypes': DtypeConfig(compute=dtype)}
    loaded = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), **load_kwargs)

    assert isinstance(loaded.model, Qwen2_5OmniForConditionalGeneration)
    token2wav = {
        name: parameter
        for name, parameter in loaded.model.named_parameters()
        if name.startswith("token2wav.")
    }
    assert token2wav
    assert all(parameter.dtype is torch.float32 for parameter in token2wav.values())
    embed = loaded.model.thinker.model.language_model.token_embedding.weight
    assert embed.dtype is torch.bfloat16


def test_qwen2_5_omni_quantize_load_without_disk_offload(tmp_path, monkeypatch):
    """#6199: the materialized quantize path accepts the same dtype layout."""

    _skip_qwen2_5_omni_optional_load_requirements(monkeypatch)
    _write_qwen2_5_omni_checkpoint(tmp_path)

    loaded = GPTQModel.load(
        str(tmp_path),
        quantization=QuantizeConfig(
            bits=4,
            group_size=32,
            offload=OffloadConfig(enabled=False),
            placement=PlacementConfig(device="cpu"),
        ),
    )

    assert isinstance(loaded.model, Qwen2_5OmniForConditionalGeneration)
    assert all(
        parameter.dtype is torch.float32
        for name, parameter in loaded.model.named_parameters()
        if name.startswith("token2wav.")
    )
    assert loaded.model.thinker.model.language_model.token_embedding.weight.dtype is torch.bfloat16


def test_qwen2_5_omni_mixed_load_control_still_rejects_a_corrupted_parameter():
    """The declaration exempts ``token2wav`` only, never other corruption."""

    model = Qwen2_5OmniForConditionalGeneration(_tiny_qwen2_5_omni_config())
    for name, parameter in model.named_parameters():
        if not name.startswith("token2wav."):
            parameter.data = parameter.data.to(torch.bfloat16)
    embed = model.thinker.model.language_model.token_embedding.weight
    embed.data = embed.data.float()

    with pytest.raises(RuntimeError, match="mixed dtypes"):
        assert_loaded_model_state(
            model,
            api_name="test.load",
            require_uniform_dtype=True,
        )


def test_mixed_load_control_still_rejects_a_corrupted_bf16_parameter(tmp_path):
    """The declaration exempts only the declared fp32 pin, never other corruption."""

    _write_zamba_checkpoint(tmp_path)
    loaded = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"))
    loaded.model.model.token_embedding.weight.data = loaded.model.model.token_embedding.weight.data.float()

    with pytest.raises(RuntimeError, match="mixed dtypes"):
        assert_loaded_model_state(
            loaded.model,
            api_name="test.load",
            require_uniform_dtype=True,
        )


@pytest.mark.parametrize("stop", [None, 43])
def test_qwen25_omni_talker_uses_checkpoint_markers_and_stop_override(monkeypatch, stop):
    from types import SimpleNamespace

    cfg = _tiny_qwen2_5_omni_config()
    cfg.talker_config.speech_tokens = {"text_end": 10, "text_pad": 11}
    tokens = cfg.talker_config.speech_tokens
    saved = cfg.to_dict()["talker_config"]
    assert "speech_tokens" not in saved and saved["tts_text_end_token_id"] == 10
    assert Qwen2_5OmniConfig.from_dict(cfg.to_dict()).talker_config.speech_tokens == tokens
    model = Qwen2_5OmniForConditionalGeneration(cfg).eval()
    model.speaker_map["Chelsie"] = {"bos_token": 9, "cond": torch.zeros(1), "ref_mel": torch.zeros(1)}
    ids = torch.tensor([[3, 4]])
    hidden = [torch.zeros(1, 2, 64), torch.zeros(1, 1, 64)]
    result = SimpleNamespace(sequences=torch.tensor([[3, 4, 5]]), hidden_states=[(x, x) for x in hidden])
    monkeypatch.setattr(model.thinker, "generate", lambda **kwargs: result)

    def generate_codes(input_ids, **kwargs):
        assert input_ids.tolist() == [[134, 134, 133, 131]]
        assert kwargs["pad_token_id"] == 133
        assert kwargs["eos_token_id"] == ((133, 132) if stop is None else stop)
        return torch.cat((input_ids, torch.tensor([[42, 132 if stop is None else stop]])), dim=1)

    monkeypatch.setattr(model.talker, "generate", generate_codes)
    monkeypatch.setattr(model.token2wav, "forward", lambda codes, **kwargs: codes)
    _, codes = model.generate(ids, talker_eos_token_id=stop)
    assert codes.tolist() == [[42]]
