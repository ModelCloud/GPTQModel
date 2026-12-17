# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned MTP layers and candidate-generator tests."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
from gptqmodel.models.ports.runtime import (
    GenerationConfig,
    MtpCache,
    MtpLayer,
    MtpLayerHC,
    MtpModel,
)
from gptqmodel.models.ports.runtime.generation_candidate import MTPCandidateGenerator


_RUNTIME = Path(__file__).resolve().parents[1] / "gptqmodel" / "models" / "ports" / "runtime"
_MTP_RENAMES = (
    ("model.token_embedding.", "model.embed_tokens."),
    (".self_attn.q.", ".self_attn.q_proj."),
    (".self_attn.k.", ".self_attn.k_proj."),
    (".self_attn.v.", ".self_attn.v_proj."),
    (".self_attn.out.", ".self_attn.o_proj."),
    (".mlp.gate.", ".mlp.gate_proj."),
    (".mlp.up.", ".mlp.up_proj."),
    (".mlp.down.", ".mlp.down_proj."),
)


def _transformers_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transformers"):
            modules.append(node.module)
        elif isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names if alias.name.startswith("transformers"))
    return modules


def _tiny_llama_kwargs(num_mtp_layers: int = 1) -> dict:
    return {
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "num_mtp_layers": num_mtp_layers,
    }


def _map_mtp_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    mapped = {}
    for key, value in state_dict.items():
        new_key = key
        for old, new in _MTP_RENAMES:
            new_key = new_key.replace(old, new)
        mapped[new_key] = value
    return mapped


def _write_mtp_checkpoint(main_model: LlamaForCausalLM, mtp_model: MtpModel, directory: Path) -> None:
    from safetensors.torch import save_file

    checkpoint = {key: value.clone() for key, value in main_model.state_dict().items()}
    num_hidden_layers = main_model.config.num_hidden_layers
    for key, value in mtp_model.state_dict().items():
        if key.startswith("layers.0."):
            rest = key[len("layers.0.") :]
            if rest.startswith("mtp_block."):
                rest = rest[len("mtp_block.") :]
            checkpoint[f"model.layers.{num_hidden_layers}.{rest}"] = value.clone()
        elif key == "embed_tokens.weight":
            checkpoint["model.embed_tokens.weight"] = value.clone()
    save_file(checkpoint, str(directory / "model.safetensors"))


def _prepare_mtp_checkpoint(tmp_path: Path, num_mtp_layers: int = 1):
    kwargs = _tiny_llama_kwargs(num_mtp_layers=num_mtp_layers)
    torch.manual_seed(0)
    main_model = LlamaForCausalLM(LlamaConfig(**kwargs)).eval()
    snapshot = {key: value.clone() for key, value in main_model.state_dict().items()}
    torch.manual_seed(1)
    reference = MtpModel(main_model, num_mtp_layers).eval()
    main_model.load_state_dict(snapshot)
    reference.tie_with_main_model(main_model)
    _write_mtp_checkpoint(main_model, reference, tmp_path)
    main_model.config.name_or_path = str(tmp_path)
    main_model._keys_to_ignore_on_load_unexpected = [r"model\.layers\.2\..*"]
    main_model._keys_shared_with_mtp = []
    return main_model, reference


def test_mtp_modules_do_not_import_framework_modeling_layers():
    for name in ("mtp_layers.py", "generation_candidate.py"):
        assert _transformers_imports(_RUNTIME / name) == []


class _TinyNorm(nn.Module):
    def __init__(self, size, eps=1e-5, group_size=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps
        self.group_size = group_size

    def forward(self, hidden_states):
        return hidden_states * self.weight


class _TinyDecoder(nn.Module):
    def __init__(self, config, layer_idx, dim=None):
        super().__init__()
        dim = config.hidden_size if dim is None else dim
        self.proj = nn.Linear(dim, dim)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_embeddings=None,
        position_ids=None,
        cache=None,
        **kwargs,
    ):
        return self.proj(hidden_states)


class _TinyHCDecoder(_TinyDecoder):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx, dim=config.hidden_size * config.hc_count)


class _TinyMixer(nn.Module):
    def __init__(self, config, use_combine=False):
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.use_combine = use_combine

    def forward(self, hidden_states):
        return self.proj(hidden_states)


class _TinyHCMixer(nn.Module):
    def __init__(self, config, use_combine=False):
        super().__init__()
        self.proj = nn.Linear(config.hidden_size * config.hc_count, config.hidden_size)
        self.use_combine = use_combine

    def forward(self, hidden_states):
        return self.proj(hidden_states)


def test_mtp_layers_match_framework():
    from transformers.modeling_layers import MtpLayer as FrameworkMtpLayer
    from transformers.modeling_layers import MtpLayerHC as FrameworkMtpLayerHC

    config = SimpleNamespace(
        hidden_size=8,
        rms_norm_eps=1e-5,
        hc_count=2,
        mtp_hidden_states_first=True,
    )
    torch.manual_seed(0)
    ours = MtpLayer(config, _TinyDecoder, _TinyNorm, layer_idx=0, use_post_norm=True).eval()
    torch.manual_seed(0)
    theirs = FrameworkMtpLayer(config, _TinyDecoder, _TinyNorm, layer_idx=0, use_post_norm=True).eval()
    theirs.load_state_dict(ours.state_dict(), strict=True)

    torch.manual_seed(1)
    ours_hc = MtpLayerHC(config, _TinyHCDecoder, _TinyNorm, _TinyHCMixer, layer_idx=0).eval()
    torch.manual_seed(1)
    theirs_hc = FrameworkMtpLayerHC(config, _TinyHCDecoder, _TinyNorm, _TinyHCMixer, layer_idx=0).eval()
    theirs_hc.load_state_dict(ours_hc.state_dict(), strict=True)

    inputs_embeds = torch.randn(2, 4, 8)
    previous_hidden_state = torch.randn(2, 4, 8)
    previous_hc_state = torch.randn(2, 4, 16)
    position_embeddings = (torch.randn(2, 4, 4), torch.randn(2, 4, 4))

    with torch.no_grad():
        assert torch.allclose(
            ours(inputs_embeds, previous_hidden_state, position_embeddings, None, None, None),
            theirs(inputs_embeds, previous_hidden_state, position_embeddings, None, None, None),
            atol=1e-6,
        )
        assert torch.allclose(
            ours_hc(inputs_embeds, previous_hc_state, position_embeddings, None, None, None),
            theirs_hc(inputs_embeds, previous_hc_state, position_embeddings, None, None, None),
            atol=1e-6,
        )


def test_mtp_model_matches_framework_llama_decode():
    from transformers import LlamaConfig as FrameworkLlamaConfig
    from transformers import LlamaForCausalLM as FrameworkLlamaForCausalLM
    from transformers.cache_utils import MtpCache as FrameworkMtpCache
    from transformers.modeling_layers import MtpModel as FrameworkMtpModel

    kwargs = _tiny_llama_kwargs(num_mtp_layers=2)
    torch.manual_seed(0)
    package_main = LlamaForCausalLM(LlamaConfig(**kwargs)).eval()
    torch.manual_seed(
        0
    )
    framework_main = FrameworkLlamaForCausalLM(FrameworkLlamaConfig(**kwargs)).eval()

    torch.manual_seed(
        1
    )
    package_mtp = MtpModel(package_main, 2).eval()
    torch.manual_seed(
        1
    )
    framework_mtp = FrameworkMtpModel(framework_main, 2).eval()
    framework_mtp.load_state_dict(
        _map_mtp_state_dict(package_mtp.state_dict()),
        strict=True,
    )

    package_cache = MtpCache(config=package_main.config.get_mtp_config())
    framework_cache = FrameworkMtpCache(config=framework_main.config.get_mtp_config())
    inputs = torch.tensor([[1, 3, 4, 5]])
    position_ids = torch.tensor([[0, 1, 2, 3]])
    last_hidden_states = torch.randn(1, 4, 16)

    with torch.no_grad():
        package_out = package_mtp(
            input_ids=inputs,
            last_hidden_states=last_hidden_states,
            attention_mask=None,
            position_ids=position_ids,
            mtp_cache=package_cache,
        )
        framework_out = framework_mtp(
            input_ids=inputs,
            last_hidden_states=last_hidden_states,
            attention_mask=None,
            position_ids=position_ids,
            mtp_cache=framework_cache,
        )
    assert torch.equal(package_out[0], framework_out[0])
    assert torch.allclose(package_out[1], framework_out[1], atol=1e-6)
    assert package_cache.get_seq_length() == framework_cache.get_seq_length() == 4


def test_mtp_model_from_pretrained_loads_mtp_weights_and_ties_shared_modules(tmp_path):
    main_model, reference = _prepare_mtp_checkpoint(tmp_path)
    loaded = MtpModel.from_pretrained(main_model, device_map={"": torch.device("cpu")})

    for key, value in reference.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key

    assert loaded.embed_tokens is main_model.get_input_embeddings()
    assert loaded.shared_head is main_model.lm_head
    assert loaded.rotary_emb is main_model.get_decoder().rotary_emb

    inputs = torch.tensor([[1, 3, 4, 5]])
    position_ids = torch.tensor([[0, 1, 2, 3]])
    with torch.no_grad():
        _, _, loss = loaded(
            input_ids=inputs,
            last_hidden_states=torch.randn(1, 4, 16),
            attention_mask=None,
            position_ids=position_ids,
            mtp_cache=MtpCache(config=main_model.config.get_mtp_config()),
            labels=torch.tensor([[3, 4, 5, 6]]),
        )
    assert loss is not None and loss.ndim == 0 and torch.isfinite(loss)


def test_mtp_candidate_generator_constructs_without_framework_modeling_layers(
    tmp_path, monkeypatch
):
    main_model, _ = _prepare_mtp_checkpoint(tmp_path)
    monkeypatch.setitem(sys.modules, "transformers.modeling_layers", None)

    generator = MTPCandidateGenerator(
        main_model,
        GenerationConfig(use_mtp=True, do_sample=False),
        {},
    )

    assert isinstance(generator.mtp_model, MtpModel)
    assert isinstance(generator.mtp_cache, MtpCache)
    assert generator.num_mtp_layers == 1
    assert generator.num_drafting_tokens == 1
    assert generator.model_kwargs_overrides == {"output_hidden_states": -1}

    input_ids = torch.tensor([[1, 3, 4]])
    ids, logits = generator.get_candidates(input_ids, {}, None, is_first_iteration=True, n_last_matches=0)
    assert ids is input_ids
    assert logits is None
