# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.definitions.deepseek_ocr2 import DeepSeekOCR2QModel
from gptqmodel.models.definitions.deepseek_v4 import DeepSeekV4QModel
from gptqmodel.models.definitions.gemma3 import Gemma3ForConditionalGenerationGPTQ
from gptqmodel.models.definitions.mixtral import MixtralQModel
from gptqmodel.models.definitions.ovis import OvisQModel
from gptqmodel.models.definitions.qwen2_5_vl import Qwen2_5_VLQModel
from gptqmodel.models.definitions.qwen2_audio import Qwen2AudioGPTQ
from gptqmodel.models.definitions.qwen2_vl import Qwen2VLQModel
from gptqmodel.models.definitions.qwen3_5_moe_text import Qwen3_5_MoeTextQModel
from gptqmodel.models.definitions.qwen4_exp import Qwen4ExpQModel, Qwen4ExpTextQModel
from gptqmodel.weight_loader import plan
from gptqmodel.weight_loader import translate as translate_module
from gptqmodel.weight_loader.source import CheckpointSource
from gptqmodel.weight_loader.translate import CheckpointTranslator
from tests.test_ovis_local_port import tiny_config as tiny_ovis_config


def _write_checkpoint_index(path: Path, shard_name: str, state_dict: dict[str, torch.Tensor]) -> None:
    weight_map = dict.fromkeys(state_dict, shard_name)
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}),
        encoding="utf-8",
    )


def _build_lazy_turtle(
    tmp_path: Path,
    checkpoint_tensors: dict[str, torch.Tensor],
    *,
    config=None,
    module_tree=None,
    checkpoint_map=None,
    target_model: nn.Module | None = None,
    definition: type | None = None,
) -> CheckpointSource:
    model_dir = tmp_path / "source_model"
    model_dir.mkdir()
    shard_name = "model.safetensors"
    save_file(checkpoint_tensors, str(model_dir / shard_name))
    _write_checkpoint_index(model_dir, shard_name, checkpoint_tensors)
    turtle = CheckpointSource.load(
        src=str(model_dir),
        config=config or SimpleNamespace(_experts_implementation=None),
        module_tree=module_tree,
        checkpoint_map=checkpoint_map,
        target_model=target_model,
        checkpoint_aliases=getattr(definition, "lazy_checkpoint_aliases", ()),
        zero_pad_row_suffixes=getattr(definition, "lazy_zero_pad_row_suffixes", ()),
    )
    assert turtle is not None
    return turtle


class _Gemma3DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="gemma3")


class _LegacyGemma3DummyModel(nn.Module):
    _checkpoint_conversion_mapping = {
        "^language_model.model": "model.language_model",
        "^vision_tower": "model.vision_tower",
        "^multi_modal_projector": "model.multi_modal_projector",
        "^language_model.lm_head": "lm_head",
    }

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="gemma3")


class _Qwen2VLDummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen2_vl")


class _Qwen2_5_VLDummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen2_5_vl")


class _Qwen2AudioDummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen2_audio")


class _Qwen3_5_MoeTextDummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3_5_moe_text")


class _DeepseekV4DummyModel(nn.Module):
    base_model_prefix = "model"

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="deepseek_v4")


class _DeepseekOCR2DirectParamShell(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="deepseek_ocr2")
        self.model = nn.Module()
        self.model.view_separator = nn.Parameter(torch.empty(4, device="meta", dtype=torch.bfloat16))


class _DeepseekOCR2VisionProjectorShell(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="deepseek_ocr2")
        self.model = nn.Module()
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.sam_encoder = nn.Module()
        self.model.vision_tower.sam_encoder.patch_embed = nn.Module()
        self.model.vision_tower.sam_encoder.patch_embed.projection = nn.Linear(2, 2, device="meta")
        self.model.multi_modal_projector = nn.Linear(2, 2, device="meta")


class _ExpertParamShell(nn.Module):
    def __init__(self, num_experts: int = 2, hidden_dim: int = 4, intermediate_dim: int = 3):
        super().__init__()
        self.gate_up_proj = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_dim, hidden_dim, device="meta"),
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            torch.empty(num_experts, hidden_dim, intermediate_dim, device="meta"),
            requires_grad=False,
        )


class _MlpShell(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = _ExpertParamShell()


class _LayerShell(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _MlpShell()


class _FusedDenseMlpShell(nn.Module):
    def __init__(self, hidden_dim: int = 4, intermediate_dim: int = 3):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_dim, 2 * intermediate_dim, bias=False, device="meta")


class _FusedDenseLayerShell(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _FusedDenseMlpShell()


class _MiniMaxM3Shell(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="minimax_m3_vl")
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([_FusedDenseLayerShell()])


class _Qwen4NgramShell(nn.Module):
    _no_placement_params = ["ple.ple_embedding.ngram_embedding.weight"]

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="qwen4_exp",
            text_config=SimpleNamespace(split_ngram_parts=3),
        )
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        layer = nn.Module()
        layer.ple = nn.Module()
        layer.ple.ple_embedding = nn.Module()
        layer.ple.ple_embedding.ngram_embedding = nn.Embedding(6, 2, device="meta")
        self.model.language_model.layers = nn.ModuleList([layer])


class _Qwen4TextNgramShell(nn.Module):
    """Small shell with the same layer-local PLE layout as Qwen4 text models."""

    _no_placement_params = ["ple.ple_embedding.ngram_embedding.weight"]

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="qwen4_exp_text",
            split_ngram_parts=2,
        )
        self.model = nn.Module()
        layer = nn.Module()
        layer.ple = nn.Module()
        layer.ple.ple_embedding = nn.Module()
        layer.ple.ple_embedding.ngram_embedding = nn.Embedding(8, 2, device="meta")
        layer.ple.ple_embedding.register_buffer(
            "ngram_heads_offsets",
            torch.empty(2, dtype=torch.long, device="meta"),
        )
        layer.ple.ple_embedding.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.empty(2, dtype=torch.long, device="meta"),
        )
        self.model.layers = nn.ModuleList([nn.Module(), layer])


class _MiniMaxM3SharedExpertsMlpShell(nn.Module):
    def __init__(self, hidden_dim: int = 4, intermediate_dim: int = 3):
        super().__init__()
        self.shared_experts = nn.Module()
        self.shared_experts.gate_up_proj = nn.Linear(hidden_dim, 2 * intermediate_dim, bias=False, device="meta")


class _MiniMaxM3SharedExpertsLayerShell(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _MiniMaxM3SharedExpertsMlpShell()


class _MiniMaxM3SharedExpertsShell(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="minimax_m3_vl")
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([nn.Identity() for _ in range(4)])
        self.model.language_model.layers.append(_MiniMaxM3SharedExpertsLayerShell())


class _DeepseekV4Shell(nn.Module):
    base_model_prefix = "model"

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="deepseek_v4")
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_LayerShell()])


class _DefusedExpertLeaf(nn.Module):
    def __init__(self, hidden_dim: int = 4, intermediate_dim: int = 3):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, device="meta")
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, device="meta")
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False, device="meta")


class _DefusedMlpShell(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList([_DefusedExpertLeaf()])


class _DefusedLayerShell(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _DefusedMlpShell()


class _DeepseekV4DefusedShell(nn.Module):
    base_model_prefix = "model"

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="deepseek_v4")
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DefusedLayerShell()])


class _WeightRenamingStub:
    def __init__(self, source_pattern: str, target_pattern: str):
        self.source_patterns = [source_pattern]
        self.target_patterns = [target_pattern]
        self.operations = []


# Minimal operation stubs: CheckpointSource only inspects operation names and small
# attributes, so tests do not need to import Transformers internals.
class Transpose:
    def __init__(self, dim0: int = 0, dim1: int = 1):
        self.dim0 = dim0
        self.dim1 = dim1


class Chunk:
    def __init__(self, dim: int = 0):
        self.dim = dim


class MergeModulelist:
    def __init__(self, dim: int = 0):
        self.dim = dim


class Concatenate:
    def __init__(self, dim: int = 0, num_shards_attribute: str | None = None):
        self.dim = dim
        self.num_shards_attribute = num_shards_attribute


class ErnieFuseAndSplitTextVisionExperts:
    def __init__(self, stack_dim: int = 0, concat_dim: int = 1):
        self.stack_dim = stack_dim
        self.concat_dim = concat_dim


class FuseGateUp:
    pass


class _WeightConverterStub:
    def __init__(self, source_patterns: str | list[str], target_patterns: str | list[str], operations: list[object]):
        self.source_patterns = [source_patterns] if isinstance(source_patterns, str) else source_patterns
        self.target_patterns = [target_patterns] if isinstance(target_patterns, str) else target_patterns
        self.operations = operations


class _ConvertibleCheckpointModel(nn.Module):
    from_pretrained_calls = []
    save_pretrained_calls = []

    def __init__(self, checkpoint_tensors: dict[str, torch.Tensor] | None = None):
        super().__init__()
        self.config = SimpleNamespace(model_type="dummy")
        self._checkpoint_tensors = {
            name: tensor.clone()
            for name, tensor in (checkpoint_tensors or {}).items()
        }

    @classmethod
    def reset_tracking(cls) -> None:
        cls.from_pretrained_calls = []
        cls.save_pretrained_calls = []

    @classmethod
    def load(cls, model_local_path: str, config=None, **kwargs):
        cls.from_pretrained_calls.append(
            {
                "model_local_path": str(model_local_path),
                "config": config,
                "kwargs": dict(kwargs),
            }
        )
        model_dir = Path(model_local_path)
        for filename in (
            "model.bin",
            "pytorch_model.bin",
            "model.pt",
            "pytorch_model.pt",
            "model.pth",
            "pytorch_model.pth",
            "model.ckpt",
            "pytorch_model.ckpt",
        ):
            checkpoint_path = model_dir / filename
            if not checkpoint_path.is_file():
                continue
            payload = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(payload, dict) and "state_dict" in payload:
                payload = payload["state_dict"]
            model = cls(payload)
            if config is not None:
                model.config = config
            return model
        raise FileNotFoundError(f"No supported checkpoint file found in {model_local_path}")

    def save(self, save_dir: str, safe_serialization: bool = False, **kwargs) -> None:
        type(self).save_pretrained_calls.append(
            {
                "save_dir": str(save_dir),
                "safe_serialization": safe_serialization,
                "kwargs": dict(kwargs),
            }
        )
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        shard_name = "model.safetensors"
        save_file(self._checkpoint_tensors, str(save_path / shard_name))
        _write_checkpoint_index(save_path, shard_name, self._checkpoint_tensors)


class _FailingConvertibleCheckpointModel(_ConvertibleCheckpointModel):
    @classmethod
    def load(cls, model_local_path: str, config=None, **kwargs):
        cls.from_pretrained_calls.append(
            {
                "model_local_path": str(model_local_path),
                "config": config,
                "kwargs": dict(kwargs),
            }
        )
        raise RuntimeError("full model reload is unavailable in this test")


def _gemma3_weight_renamings():
    return [
        _WeightRenamingStub(r"^language_model.model", "model.language_model"),
        _WeightRenamingStub(r"^language_model.lm_head", "lm_head"),
        _WeightRenamingStub(r"^vision_tower", "model.vision_tower"),
        _WeightRenamingStub(r"^multi_modal_projector", "model.multi_modal_projector"),
    ]


def _qwen2_vl_weight_renamings():
    return [
        _WeightRenamingStub(
            r"(?<!_)model(?!\.(language_model|visual))",
            "model.language_model",
        ),
        _WeightRenamingStub(r"^visual", "model.visual"),
    ]


def _qwen2_audio_weight_renamings():
    return [
        _WeightRenamingStub(r"^language_model.model", "model.language_model"),
        _WeightRenamingStub(r"^language_model.lm_head", "lm_head"),
        _WeightRenamingStub(r"^audio_tower", "model.audio_tower"),
        _WeightRenamingStub(r"^multi_modal_projector", "model.multi_modal_projector"),
    ]


def _renaming_pairs(renamings) -> list[tuple[str, str]]:
    assert renamings is not None
    return [(entry.source_patterns[0], entry.target_patterns[0]) for entry in renamings]


def _assert_gemma3_alias_resolution(turtle: CheckpointSource) -> None:
    assert turtle.translator._resolve_checkpoint_module_path("model.language_model") == "language_model.model"
    assert turtle.translator._resolve_checkpoint_module_path("model.vision_tower") == "vision_tower"
    assert turtle.translator._resolve_checkpoint_module_path("model.multi_modal_projector") == "multi_modal_projector"
    assert turtle.translator._resolve_checkpoint_module_path("lm_head") == "language_model.lm_head"

    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.language_model.layers.0.mlp",
            "gate_proj.weight",
        )
        == "language_model.model.layers.0.mlp.gate_proj.weight"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "wrapper.model.language_model.layers.0.mlp",
            "gate_proj.weight",
        )
        == "language_model.model.layers.0.mlp.gate_proj.weight"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.vision_tower.vision_model.head",
            "weight",
        )
        == "vision_tower.vision_model.head.weight"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.multi_modal_projector",
            "mm_input_projection_weight",
        )
        == "multi_modal_projector.mm_input_projection_weight"
    )
    assert turtle.translator._resolve_checkpoint_tensor_name("lm_head", "weight") == "language_model.lm_head.weight"


def _assert_gemma3_shell_vision_alias_resolution(turtle: CheckpointSource) -> None:
    assert (
        turtle.translator._resolve_checkpoint_module_path("model.vision_tower.embeddings")
        == "vision_tower.vision_model.embeddings"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.vision_tower.embeddings",
            "patch_embedding.weight",
        )
        == "vision_tower.vision_model.embeddings.patch_embedding.weight"
    )


def _assert_qwen2_vl_alias_resolution(turtle: CheckpointSource) -> None:
    assert turtle.translator._resolve_checkpoint_module_path("model.language_model") == "model"
    assert turtle.translator._resolve_checkpoint_module_path("model.visual") == "visual"

    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.language_model.layers.0.mlp",
            "gate_proj.weight",
        )
        == "model.layers.0.mlp.gate_proj.weight"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "wrapper.model.language_model.layers.0.mlp",
            "gate_proj.weight",
        )
        == "model.layers.0.mlp.gate_proj.weight"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.visual.blocks.0.attn",
            "weight",
        )
        == "visual.blocks.0.attn.weight"
    )


def _assert_qwen2_audio_alias_resolution(turtle: CheckpointSource) -> None:
    assert turtle.translator._resolve_checkpoint_module_path("model.language_model") == "language_model.model"
    assert turtle.translator._resolve_checkpoint_module_path("model.audio_tower") == "audio_tower"
    assert turtle.translator._resolve_checkpoint_module_path("model.multi_modal_projector") == "multi_modal_projector"
    assert turtle.translator._resolve_checkpoint_module_path("lm_head") == "language_model.lm_head"

    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.language_model.layers.0.self_attn",
            "q_proj.weight",
        )
        == "language_model.model.layers.0.self_attn.q_proj.weight"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.audio_tower.layers.0",
            "fc1.weight",
        )
        == "audio_tower.layers.0.fc1.weight"
    )


def test_lazy_turtle_reverses_transformers_weight_renaming_list():
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(_gemma3_weight_renamings())

    assert _renaming_pairs(reversed_map) == [
        ("model.language_model", r"^language_model.model"),
        ("lm_head", r"^language_model.lm_head"),
        ("model.vision_tower", r"^vision_tower"),
        ("model.multi_modal_projector", r"^multi_modal_projector"),
    ]


def test_lazy_turtle_runtime_to_checkpoint_alias_candidates_do_not_expand_infinitely(tmp_path):
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        {
            "language_model.model": "language_model",
            "language_model.lm_head": "lm_head",
        }
    )

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "language_model.model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2),
        },
        checkpoint_map=reversed_map,
    )

    assert turtle.translator._runtime_to_checkpoint_alias_candidates("language_model.layers.0") == [
        "language_model.layers.0",
        "language_model.model.layers.0",
    ]


def test_lazy_turtle_declared_alias_chain_does_not_reapply_renaming(tmp_path):
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        {
            "language_model.model": "language_model",
            "language_model.lm_head": "lm_head",
        }
    )
    definition = SimpleNamespace(lazy_checkpoint_aliases=((r"\.mlp\.", ".block_sparse_moe."),))

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "dummy.weight": torch.zeros(2, 2),
        },
        checkpoint_map=reversed_map,
        definition=definition,
    )

    candidates = turtle.translator._runtime_to_checkpoint_alias_candidates(
        "language_model.layers.0.mlp.experts.weight"
    )
    assert "language_model.layers.0.mlp.experts.weight" in candidates
    assert "language_model.model.layers.0.mlp.experts.weight" in candidates
    assert "language_model.layers.0.block_sparse_moe.experts.weight" in candidates
    assert "language_model.model.layers.0.block_sparse_moe.experts.weight" in candidates
    assert not any(".model.model." in candidate for candidate in candidates)


def test_lazy_turtle_applies_reversed_weight_renamings_with_capturing_groups(tmp_path):
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [_WeightRenamingStub(r"(.+)", r"timm_model.\1")]
    )

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "backbone.conv.weight": torch.zeros(2, 2),
        },
        checkpoint_map=reversed_map,
    )

    assert turtle.translator._resolve_checkpoint_tensor_name("timm_model.backbone.conv", "weight") == "backbone.conv.weight"


def test_inkling2_loop_reverse_map_resolves_message_gates_and_packed_experts(tmp_path):
    from gptqmodel.models.ports.inkling2_loop import Inkling2LoopForConditionalGeneration

    checkpoint_tensors = {
        "model.llm.embed_norm.weight": torch.zeros(2),
        "model.llm.attn_res.attn_queries.5": torch.zeros(2),
        "model.llm.attn_res.mlp_queries.6": torch.zeros(2),
        "model.llm.layers.6.controllers.attn.down_weight": torch.zeros(2),
        "model.llm.layers.6.controllers.k.down_weight": torch.zeros(2),
        "model.llm.layers.6.controllers.v.down_weight": torch.zeros(2),
        "model.llm.layers.6.controllers.mlp.down_weight": torch.zeros(2),
        "model.llm.layers.6.controllers.attn.gain_weight": torch.zeros(2),
        "model.llm.layers.6.attn.wq_du.weight": torch.zeros(2),
        "model.llm.layers.6.attn_sconv.weight": torch.zeros(2),
        "model.llm.layers.6.attn.rel_l2_clip.scale": torch.zeros(2),
        "model.llm.layers.6.mlp.experts.w13_weight": torch.zeros(2),
        "model.visual.backbone.layers.0.ln_1.weight": torch.zeros(2),
        "model.visual.proj_out.weight": torch.zeros(2),
    }
    turtle = _build_lazy_turtle(
        tmp_path,
        checkpoint_tensors,
        config=SimpleNamespace(model_type="inkling2_loop"),
        checkpoint_map=CheckpointTranslator.infer_checkpoint_map(
            target_model=SimpleNamespace(
                _checkpoint_conversion_mapping=Inkling2LoopForConditionalGeneration._checkpoint_conversion_mapping,
            ),
            model_type="inkling2_loop",
        ),
    )

    def resolve(runtime_name):
        candidates = turtle.translator._all_runtime_to_checkpoint_candidates(runtime_name)
        return next((candidate for candidate in candidates if candidate in checkpoint_tensors), None)

    # Message-gate `down_weight` leaves need their own reverse rules: an
    # alternation group is dropped when the target is processed for reverse
    # lookup, which used to leave these gates on the meta device.
    assert resolve("model.language_model.layers.6.q_message_gate.down.weight") == (
        "model.llm.layers.6.controllers.attn.down_weight"
    )
    assert resolve("model.language_model.layers.6.mlp_message_gate.down.weight") == (
        "model.llm.layers.6.controllers.mlp.down_weight"
    )
    assert resolve("model.language_model.layers.6.q_message_gate.message_gate_proj.weight") == (
        "model.llm.layers.6.controllers.attn.gain_weight"
    )
    # Attention-residual queries are offset by one layer in the checkpoint.
    assert resolve("model.language_model.layers.6.attention_input.query") == (
        "model.llm.attn_res.attn_queries.5"
    )
    assert resolve("model.language_model.layers.6.mlp_input.query") == "model.llm.attn_res.mlp_queries.6"
    # Vision leaves must be renamed before the `vision_tower.layers` prefix.
    assert resolve("model.vision_tower.layers.0.layernorm_before.weight") == (
        "model.visual.backbone.layers.0.ln_1.weight"
    )
    # `rel_l2_clip` must win over the generic relative-position-bias rule.
    assert resolve("model.language_model.layers.6.self_attn.relative_position_bias.norm.scale") == (
        "model.llm.layers.6.attn.rel_l2_clip.scale"
    )
    assert resolve("model.language_model.token_embedding.embed_norm.weight") == "model.llm.embed_norm.weight"
    assert resolve("model.language_model.layers.6.post_attention_convolution.conv1d.weight") == (
        "model.llm.layers.6.attn_sconv.weight"
    )
    assert resolve("model.language_model.layers.6.mlp.experts.gate_up_weight") == (
        "model.llm.layers.6.mlp.experts.w13_weight"
    )


def test_lazy_turtle_applies_reversed_weight_renamings_inside_module_relative_name(tmp_path):
    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "model.resampler_model.spatial_linear.3.weight": torch.zeros(2),
        },
        checkpoint_map=[
            SimpleNamespace(
                source_patterns=["spatial_linear.ln"],
                target_patterns=["spatial_linear.3"],
                operations=[],
            )
        ],
    )

    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.resampler_model",
            "spatial_linear.ln.weight",
        )
        == "model.resampler_model.spatial_linear.3.weight"
    )


def test_lazy_turtle_applies_one_to_one_weight_converter_aliases(tmp_path):
    # Transpose converters still need a runtime->checkpoint key alias; shape
    # handling is verified later during tensor materialization.
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightConverterStub(
                source_patterns="mlp.gate.weight",
                target_patterns="mlp.text_moe.gate.weight",
                operations=[Transpose(dim0=0, dim1=1)],
            )
        ]
    )

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "model.layers.0.mlp.gate.weight": torch.zeros(4, 2),
        },
        checkpoint_map=reversed_map,
    )

    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.layers.0.mlp.text_moe.gate",
            "weight",
        )
        == "model.layers.0.mlp.gate.weight"
    )


@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("canonical", [False, True])
def test_square_transpose_conversion_uses_selected_checkpoint_spelling(tmp_path, conditional, canonical):
    from transformers.core_model_loading import Transpose as MatrixTranspose

    from gptqmodel.weight_loader.plan import execute

    source = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    runtime_key = "decoder.block.shared.weight"
    checkpoint_key = runtime_key if canonical else "backbone.block.expert_weight"
    turtle = _build_lazy_turtle(
        tmp_path, {checkpoint_key: source},
        checkpoint_map=[
            SimpleNamespace(source_patterns=[r"^decoder\."], target_patterns=["backbone."], operations=[]),
            _WeightConverterStub(source_patterns=r"shared\.weight", target_patterns="expert_weight",
                                 operations=[MatrixTranspose(-1, -2, check_dims=conditional)]),
        ],
    )
    plan = turtle.translator.plan_tensor("decoder.block.shared", "weight", phase="test", kind="param",
                                         target_shape=(4, 4))
    expected = source if canonical or conditional else source.T
    torch.testing.assert_close(execute(plan, turtle.session), expected, atol=0, rtol=0)


def test_lazy_turtle_keeps_split_gate_leaf_name_before_resolving_fused_converter_source(tmp_path):
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightConverterStub(
                source_patterns=[
                    "mlp.gate_proj.weight",
                    "mlp.up_proj.weight",
                ],
                target_patterns="mlp.gate_up_proj.weight",
                operations=[FuseGateUp()],
            )
        ]
    )

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "model.layers.0.mlp.gate_up_proj.weight": torch.zeros(4, 2),
        },
        checkpoint_map=reversed_map,
    )

    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.layers.0.mlp",
            "gate_proj.weight",
        )
        == "model.layers.0.mlp.gate_proj.weight"
    )
    assert turtle.translator._resolve_checkpoint_tensor_source(
        "model.layers.0.mlp",
        "gate_proj.weight",
    ) == (
        "model.layers.0.mlp.gate_up_proj.weight",
        None,
        0,
        0,
    )
    assert turtle.translator._resolve_checkpoint_tensor_source(
        "model.layers.0.mlp",
        "up_proj.weight",
    ) == (
        "model.layers.0.mlp.gate_up_proj.weight",
        None,
        1,
        0,
    )


def test_lazy_turtle_preserves_chunk_weight_converter_split_info(tmp_path):
    # Chunk maps multiple runtime tensors to slices of the same checkpoint key.
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightConverterStub(
                source_patterns="mlp.moe_statics.e_score_correction_bias",
                target_patterns=[
                    "mlp.text_moe.gate.moe_statics.e_score_correction_bias",
                    "mlp.vision_moe.gate.moe_statics.e_score_correction_bias",
                ],
                operations=[Chunk(dim=0)],
            )
        ]
    )

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "model.layers.0.mlp.moe_statics.e_score_correction_bias": torch.zeros(2, 4),
        },
        checkpoint_map=reversed_map,
    )

    assert turtle.translator._resolve_checkpoint_tensor_source(
        "model.layers.0.mlp.vision_moe.gate.moe_statics",
        "e_score_correction_bias",
    ) == (
        "model.layers.0.mlp.moe_statics.e_score_correction_bias",
        None,
        1,
        0,
    )


@pytest.mark.parametrize("query", ["q_proj", "q"])
def test_lazy_turtle_materializes_four_way_chunk_converter_slice(tmp_path, query):
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightConverterStub(
                source_patterns="attn.gqkv_proj.weight",
                target_patterns=[
                    "self_attn.gate_proj.weight",
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ],
                operations=[Chunk(dim=0)],
            )
        ]
    )

    checkpoint_tensor = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "model.layers.0.attn.gqkv_proj.weight": checkpoint_tensor,
        },
        checkpoint_map=reversed_map,
    )

    query_plan = turtle.translator.plan_tensor(
        "model.layers.0.self_attn",
        f"{query}.weight",
        phase="test",
        kind="param",
        target_shape=(2, 3),
    )
    assert query_plan is not None
    materialized = plan.execute(query_plan, turtle.session)
    torch.testing.assert_close(materialized, checkpoint_tensor[2:4], rtol=0, atol=0)


def test_lazy_turtle_resolves_ernie_text_vision_defused_experts_from_converter(tmp_path):
    # ERNIE VL stores experts as one checkpoint list; runtime exposes separate
    # text and vision expert lists.
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightConverterStub(
                source_patterns=[
                    "experts.*.gate_proj.weight",
                    "experts.*.up_proj.weight",
                ],
                target_patterns=[
                    "text_moe.experts.gate_up_proj",
                    "vision_moe.experts.gate_up_proj",
                ],
                operations=[ErnieFuseAndSplitTextVisionExperts(stack_dim=0, concat_dim=1)],
            )
        ]
    )

    checkpoint_tensors = {}
    for index in range(4):
        checkpoint_tensors[f"model.layers.0.mlp.experts.{index}.gate_proj.weight"] = torch.zeros(2, 2)
        checkpoint_tensors[f"model.layers.0.mlp.experts.{index}.up_proj.weight"] = torch.zeros(2, 2)

    turtle = _build_lazy_turtle(
        tmp_path,
        checkpoint_tensors,
        checkpoint_map=reversed_map,
    )

    assert (
        turtle.translator._resolve_checkpoint_tensor_source(
            "model.layers.0.mlp.text_moe.experts.1.gate_proj",
            "weight",
        )[0]
        == "model.layers.0.mlp.experts.1.gate_proj.weight"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_source(
            "model.layers.0.mlp.vision_moe.experts.1.up_proj",
            "weight",
        )[0]
        == "model.layers.0.mlp.experts.3.up_proj.weight"
    )


def test_lazy_turtle_uses_transformers_checkpoint_conversion_mapping_for_gemma3(tmp_path, monkeypatch):
    conversion_mapping_module = SimpleNamespace(
        get_checkpoint_conversion_mapping=lambda model_type: _gemma3_weight_renamings()
        if model_type == "gemma3"
        else None
    )
    monkeypatch.setattr(translate_module, "import_module", lambda name: conversion_mapping_module)

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "language_model.model.layers.0.mlp.gate_proj.weight": torch.zeros(2, 2),
            "vision_tower.vision_model.head.weight": torch.zeros(2, 2),
            "multi_modal_projector.mm_input_projection_weight": torch.zeros(2, 2),
            "language_model.lm_head.weight": torch.zeros(2, 2),
        },
        target_model=_Gemma3DummyModel(),
    )

    _assert_gemma3_alias_resolution(turtle)


def test_lazy_turtle_uses_transformers_checkpoint_conversion_mapping_for_qwen2_vl(tmp_path, monkeypatch):
    conversion_mapping_module = SimpleNamespace(
        get_checkpoint_conversion_mapping=lambda model_type: _qwen2_vl_weight_renamings()
        if model_type == "qwen2_vl"
        else None
    )
    monkeypatch.setattr(translate_module, "import_module", lambda name: conversion_mapping_module)

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "model.layers.0.mlp.gate_proj.weight": torch.zeros(2, 2),
            "visual.blocks.0.attn.weight": torch.zeros(2, 2),
        },
        module_tree=Qwen2VLQModel.module_tree,
        target_model=_Qwen2VLDummyModel(),
    )

    _assert_qwen2_vl_alias_resolution(turtle)


def test_lazy_turtle_uses_transformers_checkpoint_conversion_mapping_for_qwen2_5_vl(tmp_path, monkeypatch):
    observed_model_types: list[str] = []

    def _get_checkpoint_conversion_mapping(model_type: str):
        observed_model_types.append(model_type)
        if model_type == "qwen2_5_vl":
            return _qwen2_vl_weight_renamings()
        return None

    conversion_mapping_module = SimpleNamespace(get_checkpoint_conversion_mapping=_get_checkpoint_conversion_mapping)
    monkeypatch.setattr(translate_module, "import_module", lambda name: conversion_mapping_module)

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "model.layers.0.mlp.gate_proj.weight": torch.zeros(2, 2),
            "visual.blocks.0.attn.weight": torch.zeros(2, 2),
        },
        module_tree=Qwen2_5_VLQModel.module_tree,
        target_model=_Qwen2_5_VLDummyModel(),
    )

    assert observed_model_types == ["qwen2_5_vl"]
    _assert_qwen2_vl_alias_resolution(turtle)


def test_lazy_turtle_uses_transformers_checkpoint_conversion_mapping_for_qwen2_audio(tmp_path, monkeypatch):
    observed_model_types: list[str] = []

    def _get_checkpoint_conversion_mapping(model_type: str):
        observed_model_types.append(model_type)
        if model_type == "qwen2_audio":
            return _qwen2_audio_weight_renamings()
        return None

    conversion_mapping_module = SimpleNamespace(get_checkpoint_conversion_mapping=_get_checkpoint_conversion_mapping)
    monkeypatch.setattr(translate_module, "import_module", lambda name: conversion_mapping_module)

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "language_model.model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2),
            "audio_tower.layers.0.fc1.weight": torch.zeros(2, 2),
            "multi_modal_projector.linear.weight": torch.zeros(2, 2),
            "language_model.lm_head.weight": torch.zeros(2, 2),
        },
        module_tree=Qwen2AudioGPTQ.module_tree,
        target_model=_Qwen2AudioDummyModel(),
    )

    assert observed_model_types == ["qwen2_audio"]
    _assert_qwen2_audio_alias_resolution(turtle)


def test_lfm3_vl_sub_config_model_type_renames_resolve_checkpoint_tensors(tmp_path):
    """Renames registered under a nested sub-config ``model_type`` reach CheckpointSource.

    Transformers registers the LFM3-VL checkpoint conversions under the text and
    vision sub-configs (``lfm3`` and ``lfm3_vl_vision``), not under the root
    ``lfm3_vl`` model type. CheckpointSource must scope those maps to the owning
    submodule; otherwise ``g_proj``/``patch_embed``/``q_norm`` stay on meta.
    """

    from gptqmodel.models.ports.lfm3_vl.native import Lfm3VlConfig, Lfm3VlForConditionalGeneration
    from gptqmodel.models.ports.native.lfm3.configuration_lfm3 import Lfm3Config
    from gptqmodel.models.ports.native.lfm3_vl.configuration_lfm3_vl import Lfm3VlVisionConfig

    text_config = Lfm3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["conv", "full_attention"],
        sliding_window=4,
        conv_L_cache=3,
        use_attention_gate=True,
        use_sandwich_norm=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    vision_config = Lfm3VlVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["full_attention"],
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
    )
    config = Lfm3VlConfig(
        text_config=text_config,
        vision_config=vision_config,
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
        projector_hidden_size=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with torch.device("meta"):
        model = Lfm3VlForConditionalGeneration.build(config, attn_implementation="eager")

    # The maps are keyed by the nested config types, not by the root type.
    assert model.config.model_type == "lfm3_vl"
    assert model.model.language_model.config.model_type == "lfm3"
    assert model.model.vision_tower.config.model_type == "lfm3_vl_vision"

    checkpoint_tensors = {
        # Released LFM3-VL checkpoints keep these pre-conversion spellings.
        "model.language_model.layers.1.self_attn.gate_proj.weight": torch.zeros(16, 32),
        "model.vision_tower.patchifier.weight": torch.zeros(32, 24),
        "model.vision_tower.layers.0.self_attn.q_layernorm.weight": torch.zeros(8),
        "model.vision_tower.layers.0.self_attn.k_layernorm.weight": torch.zeros(8),
        # The text decoder keeps its real q_norm; the vision map must not leak.
        "model.language_model.layers.1.self_attn.q_norm.weight": torch.zeros(8),
    }
    turtle = _build_lazy_turtle(
        tmp_path,
        checkpoint_tensors,
        config=config,
        target_model=model,
    )

    def resolve(module_path: str, rel_name: str) -> str:
        return turtle.translator._resolve_checkpoint_tensor_source(module_path, rel_name)[0]

    assert resolve("model.language_model.layers.1.self_attn", "g_proj.weight") == (
        "model.language_model.layers.1.self_attn.gate_proj.weight"
    )
    assert resolve("model.vision_tower", "patch_embed.weight") == "model.vision_tower.patchifier.weight"
    assert resolve("model.vision_tower.layers.0.self_attn", "q_norm.weight") == (
        "model.vision_tower.layers.0.self_attn.q_layernorm.weight"
    )
    assert resolve("model.vision_tower.layers.0.self_attn", "k_norm.weight") == (
        "model.vision_tower.layers.0.self_attn.k_layernorm.weight"
    )
    assert resolve("model.language_model.layers.1.self_attn", "q_norm.weight") == (
        "model.language_model.layers.1.self_attn.q_norm.weight"
    )


def test_lazy_turtle_matches_bare_deepseek_v4_rules_with_model_prefix_shell_paths(tmp_path):
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightRenamingStub(
                r"^layers\.(\d+)\.self_attn\.attn_sink$",
                r"layers.\1.self_attn.sinks",
            )
        ]
    )
    assert reversed_map is not None

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "model.layers.0.self_attn.attn_sink": torch.zeros(128),
        },
        checkpoint_map=reversed_map,
        target_model=_DeepseekV4DummyModel(),
        definition=DeepSeekV4QModel,
    )

    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.layers.0.self_attn",
            "sinks",
        )
        == "model.layers.0.self_attn.attn_sink"
    )


def test_lazy_turtle_handles_deepseek_v4_composed_renaming_order_for_attn_sinks(tmp_path):
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightRenamingStub(
                r"^layers\.(\d+)\.attn\.",
                r"layers.\1.self_attn.",
            ),
            _WeightRenamingStub(
                r"^layers\.(\d+)\.self_attn\.attn_sink$",
                r"layers.\1.self_attn.sinks",
            ),
        ]
    )
    assert reversed_map is not None

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            # Real DeepSeek-V4 checkpoints can land here after composed
            # conversion rules: attn -> self_attn, then attn_sink -> sinks.
            "model.layers.0.attn.attn_sink": torch.zeros(128),
        },
        checkpoint_map=reversed_map,
        target_model=_DeepseekV4DummyModel(),
        definition=DeepSeekV4QModel,
    )

    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.layers.0.self_attn",
            "sinks",
        )
        == "model.layers.0.attn.attn_sink"
    )


def test_lazy_turtle_resolves_deepseek_v4_compressor_indexer_projection_aliases(tmp_path):
    checkpoint_tensors = {
        "model.layers.0.self_attn.compressor.wkv.weight": torch.zeros(4, 4),
        "model.layers.0.self_attn.compressor.wgate.weight": torch.zeros(4, 4),
        "model.layers.0.self_attn.indexer.compressor.wkv.weight": torch.zeros(4, 4),
        "model.layers.0.self_attn.indexer.compressor.wgate.weight": torch.zeros(4, 4),
        "model.layers.0.self_attn.indexer.wq_b.weight": torch.zeros(4, 4),
        "model.layers.0.self_attn.indexer.compressor.norm.weight": torch.zeros(4),
        "model.layers.0.self_attn.indexer.compressor.ape": torch.zeros(4),
    }

    turtle = _build_lazy_turtle(
        tmp_path,
        checkpoint_tensors,
        target_model=_DeepseekV4DummyModel(),
        definition=DeepSeekV4QModel,
    )

    module_path = "model.layers.0.self_attn"
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(module_path, "compressor.kv_proj.weight")
        == "model.layers.0.self_attn.compressor.wkv.weight"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(module_path, "compressor.gate.weight")
        == "model.layers.0.self_attn.compressor.wgate.weight"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(module_path, "compressor.indexer.kv_proj.weight")
        == "model.layers.0.self_attn.indexer.compressor.wkv.weight"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(module_path, "compressor.indexer.gate.weight")
        == "model.layers.0.self_attn.indexer.compressor.wgate.weight"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(module_path, "compressor.indexer.q_b_proj.weight")
        == "model.layers.0.self_attn.indexer.wq_b.weight"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(module_path, "compressor.indexer.kv_norm.weight")
        == "model.layers.0.self_attn.indexer.compressor.norm.weight"
    )
    assert (
        turtle.translator._resolve_checkpoint_tensor_name(module_path, "compressor.indexer.position_bias")
        == "model.layers.0.self_attn.indexer.compressor.ape"
    )


def test_lazy_turtle_materializes_deepseek_v4_fused_expert_params_from_w123_checkpoint(tmp_path):
    # Keep coverage for the generic fused-expert converter path. Current
    # DeepSeek-V4 runtime shells are defused by Defuser and are covered by the
    # test below, but CheckpointSource still needs to support legacy fused shells and
    # checkpoints when an explicit converter mapping is supplied.
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightConverterStub(
                source_patterns=["experts.*.w1.weight", "experts.*.w3.weight"],
                target_patterns=["experts.gate_up_proj"],
                operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
            ),
            _WeightConverterStub(
                source_patterns=["experts.*.w2.weight"],
                target_patterns=["experts.down_proj"],
                operations=[MergeModulelist(dim=0)],
            ),
        ]
    )
    assert reversed_map is not None

    checkpoint_tensors = {
        "model.layers.0.mlp.experts.0.w1.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "model.layers.0.mlp.experts.0.w3.weight": torch.arange(12, 24, dtype=torch.float32).reshape(3, 4),
        "model.layers.0.mlp.experts.1.w1.weight": torch.arange(24, 36, dtype=torch.float32).reshape(3, 4),
        "model.layers.0.mlp.experts.1.w3.weight": torch.arange(36, 48, dtype=torch.float32).reshape(3, 4),
        "model.layers.0.mlp.experts.0.w2.weight": torch.arange(12, dtype=torch.float32).reshape(4, 3),
        "model.layers.0.mlp.experts.1.w2.weight": torch.arange(12, 24, dtype=torch.float32).reshape(4, 3),
    }
    turtle = _build_lazy_turtle(
        tmp_path,
        checkpoint_tensors,
        checkpoint_map=reversed_map,
        target_model=_DeepseekV4DummyModel(),
        definition=DeepSeekV4QModel,
    )

    shell = _DeepseekV4Shell()
    target_submodule = shell.model.layers[0].mlp
    turtle._copy_checkpoint_tensors_into_submodule(
        target_model=shell,
        target_submodule=target_submodule,
        module_path="model.layers.0.mlp",
        device=torch.device("cpu"),
        recurse=True,
        non_blocking=False,
    )

    gate_up = target_submodule.experts.gate_up_proj
    down = target_submodule.experts.down_proj
    assert gate_up.device.type != "meta"
    assert down.device.type != "meta"
    assert tuple(gate_up.shape) == (2, 6, 4)
    assert tuple(down.shape) == (2, 4, 3)
    assert torch.equal(gate_up[0, :3], checkpoint_tensors["model.layers.0.mlp.experts.0.w1.weight"])
    assert torch.equal(gate_up[0, 3:], checkpoint_tensors["model.layers.0.mlp.experts.0.w3.weight"])
    assert torch.equal(gate_up[1, :3], checkpoint_tensors["model.layers.0.mlp.experts.1.w1.weight"])
    assert torch.equal(gate_up[1, 3:], checkpoint_tensors["model.layers.0.mlp.experts.1.w3.weight"])
    assert torch.equal(down[0], checkpoint_tensors["model.layers.0.mlp.experts.0.w2.weight"])
    assert torch.equal(down[1], checkpoint_tensors["model.layers.0.mlp.experts.1.w2.weight"])


def test_lazy_turtle_materializes_defused_deepseek_v4_expert_linears_from_w123_aliases(tmp_path):
    checkpoint_tensors = {
        "model.layers.0.mlp.experts.0.w1.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "model.layers.0.mlp.experts.0.w3.weight": torch.arange(12, 24, dtype=torch.float32).reshape(3, 4),
        "model.layers.0.mlp.experts.0.w2.weight": torch.arange(12, dtype=torch.float32).reshape(4, 3),
    }
    turtle = _build_lazy_turtle(
        tmp_path,
        checkpoint_tensors,
        module_tree=DeepSeekV4QModel.module_tree,
        target_model=_DeepseekV4DummyModel(),
        definition=DeepSeekV4QModel,
    )

    shell = _DeepseekV4DefusedShell()
    target_submodule = shell.model.layers[0].mlp
    turtle._copy_checkpoint_tensors_into_submodule(
        target_model=shell,
        target_submodule=target_submodule,
        module_path="model.layers.0.mlp",
        device=torch.device("cpu"),
        recurse=True,
        non_blocking=False,
    )

    expert = target_submodule.experts[0]
    assert expert.gate_proj.weight.device.type != "meta"
    assert expert.up_proj.weight.device.type != "meta"
    assert expert.down_proj.weight.device.type != "meta"
    assert torch.equal(expert.gate_proj.weight, checkpoint_tensors["model.layers.0.mlp.experts.0.w1.weight"])
    assert torch.equal(expert.up_proj.weight, checkpoint_tensors["model.layers.0.mlp.experts.0.w3.weight"])
    assert torch.equal(expert.down_proj.weight, checkpoint_tensors["model.layers.0.mlp.experts.0.w2.weight"])


@pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason="E8M0 dtype not available")
def test_lazy_turtle_loads_deepseek_v4_packed_expert_weight_and_scale_by_alias(tmp_path):
    packed = torch.tensor([[0x10, 0x32], [0x54, 0x76], [0x98, 0xBA]], dtype=torch.uint8).view(torch.int8)
    scale = torch.tensor([[127], [128], [126]], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    checkpoint_tensors = {
        "layers.0.ffn.experts.0.w1.weight": packed,
        "layers.0.ffn.experts.0.w1.scale": scale,
    }
    turtle = _build_lazy_turtle(
        tmp_path,
        checkpoint_tensors,
        module_tree=DeepSeekV4QModel.module_tree,
        target_model=_DeepseekV4DummyModel(),
        definition=DeepSeekV4QModel,
    )

    shell = _DeepseekV4DefusedShell()
    gate_proj = shell.model.layers[0].mlp.experts[0].gate_proj
    tensors = turtle.checkpoint_tensors_for_submodule(
        target_model=shell,
        target_submodule=gate_proj,
        recurse=False,
    )

    assert torch.equal(tensors["weight"], packed)
    assert torch.equal(tensors["scale"].view(torch.uint8), scale.view(torch.uint8))
    assert tensors["weight_scale"] is tensors["scale"]


def test_lazy_turtle_materializes_fused_dense_mlp_from_split_gate_up_checkpoint(tmp_path):
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightRenamingStub(
                r"^language_model\.model\.",
                r"model.language_model.",
            ),
            _WeightConverterStub(
                source_patterns=[
                    "mlp.gate_proj.weight",
                    "mlp.up_proj.weight",
                ],
                target_patterns="mlp.gate_up_proj.weight",
                operations=[Concatenate(dim=0)],
            ),
        ]
    )
    assert reversed_map is not None

    gate = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    up = torch.arange(12, 24, dtype=torch.float32).reshape(3, 4)
    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "language_model.model.layers.0.mlp.gate_proj.weight": gate,
            "language_model.model.layers.0.mlp.up_proj.weight": up,
        },
        checkpoint_map=reversed_map,
    )

    shell = _MiniMaxM3Shell()
    target_submodule = shell.model.language_model.layers[0]
    turtle._copy_checkpoint_tensors_into_submodule(
        target_model=shell,
        target_submodule=target_submodule,
        module_path="model.language_model.layers.0",
        device=torch.device("cpu"),
        recurse=True,
        non_blocking=False,
    )

    weight = target_submodule.mlp.gate_up_proj.weight
    assert weight.device.type != "meta"
    assert torch.equal(weight, torch.cat([gate, up], dim=0))


def test_lazy_turtle_materializes_config_counted_shards_on_cpu_for_no_placement_param(tmp_path):
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightConverterStub(
                source_patterns="ngram_embedding.shard_*.weight",
                target_patterns="ngram_embedding.weight",
                operations=[Concatenate(dim=0, num_shards_attribute="split_ngram_parts")],
            ),
        ]
    )
    assert reversed_map is not None

    shards = [
        torch.arange(0, 4, dtype=torch.float32).reshape(2, 2),
        torch.arange(4, 6, dtype=torch.float32).reshape(1, 2),
        torch.arange(6, 12, dtype=torch.float32).reshape(3, 2),
    ]
    checkpoint_tensors = {
        f"model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_{index}.weight": shard
        for index, shard in enumerate(shards)
    }
    shell = _Qwen4NgramShell()
    turtle = _build_lazy_turtle(
        tmp_path,
        checkpoint_tensors,
        config=shell.config,
        checkpoint_map=reversed_map,
        target_model=shell,
        definition=Qwen4ExpQModel,
    )

    ngram_embedding = shell.model.language_model.layers[0].ple.ple_embedding.ngram_embedding
    turtle.materialize_submodule(
        target_model=shell,
        target_submodule=ngram_embedding,
        device=torch.device("cuda:0"),
        module_path="model.language_model.layers.0.ple.ple_embedding.ngram_embedding",
        show_progress=False,
    )

    assert ngram_embedding.weight.device.type == "cpu"
    assert torch.equal(ngram_embedding.weight, torch.cat(shards, dim=0))

    qmodel = BaseQModel.__new__(BaseQModel)
    nn.Module.__init__(qmodel)
    qmodel.model = shell
    qmodel.checkpoint_source = turtle
    assert qmodel.has_forward_device_overrides() is True
    assert qmodel.forward_device_for_module(ngram_embedding, torch.device("cuda:0")) == torch.device("cpu")


_QWEN4_ROOT_ALIASES = {
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":
        "model.language_model.ngram_embedding.shard_0.weight",
    "model.layers.1.ple.ple_embedding.ngram_embedding": "model.ngram_embedding",
    "layers.3.ple.ple_embedding.ngram_heads_offsets": "ple_embedding.ngram_heads_offsets",
    "model.layers.1.ple.ple_embedding.ngram_embeddingX.weight": "model.ple_embedding.ngram_embeddingX.weight",
    # Only the first `layers.N.ple.ple_embedding` segment is rewritten.
    "x.layers.0.ple.ple_embedding.w.layers.1.ple.ple_embedding.ngram_embedding.weight":
        "x.ple_embedding.w.layers.1.ple.ple_embedding.ngram_embedding.weight",
}
# Hand-written expected rewrites per MODEL_MAP key; every other key rewrites nothing.
_VISION_BLOCK_ATTENTION_ALIAS = {
    "model.visual.blocks.2.self_attn.fused_qkv.weight": "model.visual.blocks.2.attn.fused_qkv.weight",
}
_DECODER_FC_ALIAS = {
    "model.layers.1.up.weight": "model.layers.1.fc1.weight",
    "model.layers.1.mlp.up.weight": "model.layers.1.mlp.fc1.weight",
}
_MOSHI_ALIAS = {
    "model.layers.1.mlp.fused_gate_up.weight": "model.layers.1.mlp.fc1.weight",
}
_ENCODER_CROSS_ATTENTION_ALIAS = {
    **_DECODER_FC_ALIAS,
    "model.decoder.layers.1.cross_attn.q.weight": "model.decoder.layers.1.encoder_attn.q.weight",
}
_GRANITE_MOE_ALIASES = {
    "model.layers.1.mlp.router.weight": "model.layers.1.block_sparse_moe.router.weight",
    "model.layers.1.mlp.experts.0.gate.weight": "model.layers.1.block_sparse_moe.experts.0.gate.weight",
    "model.layers.1.mlp.shared_experts.weight": "model.layers.1.block_sparse_moe.shared_experts.weight",
    "model.layers.1.mlp.routed_expert_gate.weight": "model.layers.1.block_sparse_moe.routed_expert_gate.weight",
    "model.layers.1.shared_experts.weight": "model.layers.1.shared_mlp.weight",
}
_GRINMOE_ALIASES = {
    "model.layers.1.mlp.router.weight": "model.layers.1.block_sparse_moe.router.weight",
    "model.layers.1.mlp.experts.0.gate.weight": "model.layers.1.block_sparse_moe.experts.0.gate.weight",
    "model.layers.1.mlp.shared_experts.weight": "model.layers.1.block_sparse_moe.shared_experts.weight",
    "model.layers.1.mlp.routed_expert_gate.weight": "model.layers.1.block_sparse_moe.routed_expert_gate.weight",
}
_KIMI_MOE_ALIASES = {
    "model.layers.1.mlp.router.weight": "model.layers.1.block_sparse_moe.gate.weight",
    "model.layers.1.mlp.experts.0.gate.weight": "model.layers.1.block_sparse_moe.experts.0.gate.weight",
    "model.layers.1.mlp.shared_experts.weight": "model.layers.1.block_sparse_moe.shared_experts.weight",
    "model.layers.1.mlp.routed_expert_gate.weight": "model.layers.1.block_sparse_moe.routed_expert_gate.weight",
}


_DECLARED_LAZY_ALIASES = {
    "hy_v4_vl": {
        "model.language_model.layers.2.attn_hc.fn": "model.layers.2.hc_attn_layer.hc_pre.hc_fn",
        "model.language_model.layers.2.ffn_hc.scale": "model.layers.2.hc_mlp_layer.hc_pre.hc_scale",
        "model.language_model.hc_head.hc_base": "model.hc_head.hc_head_base",
    },
    # Fuyu's declared root rewrites only fire through the base-prefix variant of
    # the `language_model` namespace; the probes below pin that.
    "fuyu": {
        "model.language_model.layers.2.attn_hc.fn": "language_model.model.layers.2.attn_hc.fn",
        "model.language_model.layers.2.ffn_hc.scale": "language_model.model.layers.2.ffn_hc.scale",
        "model.language_model.hc_head.hc_base": "language_model.model.hc_head.hc_base",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
    },
    "deepseek_v4": {
        "model.layers.0.self_attn.compressor.indexer.q_b_proj.weight":
            "model.layers.0.self_attn.indexer.compressor.wq_b.weight",
    },
    "qwen4_exp": _QWEN4_ROOT_ALIASES,
    "qwen4_exp_text": _QWEN4_ROOT_ALIASES,
    **dict.fromkeys((
        "exaone4_5", "glm_ocr", "llava_onevision1_5", "mage_vl", "qwen2_5_omni",
        "qwen2_5_vl", "qwen2_5_vl_text", "qwen2_vl", "qwen2_vl_text",
        "qwen3_5_moe", "qwen3_vl", "qwen3_vl_moe",
    ), _VISION_BLOCK_ATTENTION_ALIAS),
    **dict.fromkeys((
        "bart", "bigbird_pegasus", "blenderbot", "blenderbot-small", "marian", "mbart",
        "musicgen", "musicgen_melody", "musicgen_decoder", "musicgen_melody_decoder", "mvp", "pegasus", "plbart",
        "prophetnet", "trocr", "whisper", "xglm",
    ), _ENCODER_CROSS_ATTENTION_ALIAS),
    **dict.fromkeys(("biogpt", "opt"), _DECODER_FC_ALIAS),
    "moshi": _MOSHI_ALIAS,
    **dict.fromkeys(
        ("granitemoe", "granitemoe_swa", "granitemoehybrid", "granitemoeshared"),
        _GRANITE_MOE_ALIASES,
    ),
    "grinmoe": _GRINMOE_ALIASES,
    **dict.fromkeys(("kimi_k3", "kimi_linear"), _KIMI_MOE_ALIASES),
    "chatglm": {
        "transformer.encoder.layers.1.mlp.fused_gate_up.weight":
            "transformer.encoder.layers.1.mlp.dense_h_to_4h.weight",
    },
    "cpmant": {
        "model.layers.1.self_attn.attention.weight": "model.layers.1.self_att.self_attention.weight",
    },
    "mistral3": {
        "model.transformer.layers.1.self_attn.q.weight": "model.transformer.layers.1.attention.q.weight",
    },
    "mpt": {"model.layers.1.self_attn.fused_qkv.weight": "model.layers.1.attn.Wqkv.weight"},
    "nanochat": {"model.layers.1.mlp.up.weight": "model.layers.1.mlp.fc1.weight"},
    "reformer": {"lm_head.decoder.bias": "lm_head.bias"},
    "iquestloopcoder": {
        "model.layers.1.self_attn.query_gate.weight":
            "model.gate_projections.1.weight",
    },
    "gigachat4": {
        "model.layers.1.self_attn.indexer.q.weight":
            "model.layers.1.self_attn.indexer.wq_b.weight",
        "model.layers.1.self_attn.indexer.k.weight":
            "model.layers.1.self_attn.indexer.wk.weight",
        "indexer.q.weight": "indexer.wq_b.weight",
        "indexer.k.weight": "indexer.wk.weight",
        "model.layers.1.shared_head.lm_head.weight":
            "model.layers.1.shared_head.head.weight",
        "shared_head.lm_head.weight": "shared_head.head.weight",
    },
}
# Definitions whose declared rewrites target released spellings the probe list
# does not contain (the BERT-family attention/FFN leaves, GIT, Spark
# and the Moss audio tower). They still count as reviewed: the rewrites are the
# `MODELING_VOCABULARY.md` checkpoint spellings, and the probe list below only
# needs to include the entries whose output the test can assert.
_DECLARED_ALIAS_ONLY_MODELS = frozenset({
    "longt5",
    "mt5",
    "t5",
    "umt5",
    "bert",
    "bert-generation",
    "big_bird",
    "camembert",
    "data2vec-text",
    "electra",
    "ernie",
    "git",
    "hy_v4",
    "megatron-bert",
    "moss_transcribe_diarize",
    "rembert",
    "roberta",
    "roberta-prelayernorm",
    "roc_bert",
    "roformer",
    "spark2_5",
    "xlm-roberta",
    "xlm-roberta-xl",
    "xmod",
})
_UNALIASED_PROBES = (
    "model.layers.1.ple.ple_embedding",
    "model.layers.x.ple.ple_embedding.w",
    "model.xlayers.1.ple.ple_embedding.w",
    "model.layers.0.self_attn.indexer.q_b_proj.weight",
    "model.layers.1.self_attn.indexer.q.weight",
    "model.layers.1.self_attn.indexer.k.weight",
    "indexer.q.weight",
    "indexer.k.weight",
    "model.layers.1.shared_head.lm_head.weight",
    "shared_head.lm_head.weight",
    "model.layers.1.self_attn.query_gate.weight",
)


_EMBEDDING_ALIASES = {
    **dict.fromkeys(("blip-2", "instructblip", "instructblipvideo"), ("language_model.encoder.token_embedding", "language_model.encoder.embed_tokens")),
    **dict.fromkeys(("seamless_m4t", "seamless_m4t_v2"), ("model.decoder.token_embedding", "text_decoder.embed_tokens")),
    "udop": ("encoder.token_embedding", "encoder.embed_tokens"),
    "m2m_100": ("model.decoder.token_embedding", "model.encoder.token_embedding"),
}


@pytest.mark.parametrize("family", _EMBEDDING_ALIASES)
def test_embedding_checkpoint_alias(tmp_path, family):
    runtime, checkpoint = _EMBEDDING_ALIASES[family]
    source = _build_lazy_turtle(tmp_path, {checkpoint + ".weight": torch.ones(2, 3)}, definition=MODEL_MAP[family])
    assert checkpoint in source.translator._runtime_to_checkpoint_alias_candidates(runtime)


def test_lazy_checkpoint_aliases_have_declared_test_coverage():
    declaring = {key for key, d in MODEL_MAP.items() if d.lazy_checkpoint_aliases or d.lazy_zero_pad_row_suffixes}
    assert declaring == set(_DECLARED_LAZY_ALIASES) | _DECLARED_ALIAS_ONLY_MODELS | set(_EMBEDDING_ALIASES)


def test_lazy_turtle_applies_only_the_declared_checkpoint_aliases_of_each_definition(tmp_path):
    expected_targets = {name: set() for name in _UNALIASED_PROBES}
    for aliases in _DECLARED_LAZY_ALIASES.values():
        for source, target in aliases.items():
            expected_targets.setdefault(source, set()).add(target)
    for model_type, definition in sorted(MODEL_MAP.items()):
        (tmp_path / model_type).mkdir()
        turtle = _build_lazy_turtle(tmp_path / model_type, {"dummy.weight": torch.zeros(1)}, definition=definition)
        expected = _DECLARED_LAZY_ALIASES.get(model_type, {})
        for name, targets in expected_targets.items():
            declared = {
                pattern.sub(replacement, name, count=1)
                for pattern, replacement in turtle.translator._checkpoint_aliases
            } - {name}
            # Other generic or architecture-specific spellings can coexist:
            # a probe must exercise only the declared owners of its known target.
            isolated = declared & targets
            assert isolated == ({expected[name]} if name in expected else set()), (model_type, name)
            if ".ple." in name and not targets:
                assert not declared, (model_type, name)
            candidates = turtle.translator._runtime_to_checkpoint_alias_candidates(name)
            assert candidates[0] == name
            assert isolated.issubset(candidates), (model_type, name)

        # Only Qwen4Exp zero-fills the rows a shorter n-gram table lacks.
        parts = [torch.ones(3, 2), torch.ones(2, 2)]
        plan.append_zero_pad_rows(module_path="model.layers.1.ple.ple_embedding.ngram_embedding",
                                  rel_name="weight", parts=parts, target_shape=(8, 2), concat_dim=0,
                                  zero_pad_row_suffixes=turtle.translator._zero_pad_row_suffixes)
        padded = (
            [(3, 2), (2, 2), (3, 2)]
            if turtle.translator._zero_pad_row_suffixes
            else [(3, 2), (2, 2)]
        )
        assert [tuple(part.shape) for part in parts] == padded, model_type
        assert torch.count_nonzero(torch.cat(parts)[5:]) == 0


def test_lazy_turtle_pads_qwen4_text_root_ngram_shards_to_shell_shape(tmp_path):
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightConverterStub(
                source_patterns="ngram_embedding.shard_*.weight",
                target_patterns="ngram_embedding.weight",
                operations=[Concatenate(dim=0, num_shards_attribute="split_ngram_parts")],
            ),
        ]
    )
    assert reversed_map is not None

    shards = [
        torch.arange(0, 6, dtype=torch.float32).reshape(3, 2),
        torch.arange(6, 12, dtype=torch.float32).reshape(3, 2),
    ]
    metadata = {
        "model.ple_embedding.ngram_heads_offsets": torch.tensor([0, 3], dtype=torch.long),
        "model.ple_embedding.ngram_heads_vocab_sizes": torch.tensor([3, 3], dtype=torch.long),
    }
    shell = _Qwen4TextNgramShell()
    turtle = _build_lazy_turtle(
        tmp_path,
        {
            f"model.ngram_embedding.shard_{index}.weight": shard
            for index, shard in enumerate(shards)
        }
        | metadata,
        config=shell.config,
        checkpoint_map=reversed_map,
        target_model=shell,
        definition=Qwen4ExpTextQModel,
    )
    shell_embedding = shell.model.layers[1].ple.ple_embedding.ngram_embedding
    assert shell_embedding.weight.is_meta
    assert tuple(shell_embedding.weight.shape) == (8, 2)

    # The direct path is used when an individual meta module is requested.
    turtle.materialize_direct_meta_tensors(
        target_model=shell,
        target_submodule=shell_embedding,
        device=torch.device("cpu"),
    )
    assert tuple(shell_embedding.weight.shape) == (8, 2)
    assert torch.equal(shell_embedding.weight[:6], torch.cat(shards, dim=0))
    assert torch.count_nonzero(shell_embedding.weight[6:]) == 0

    # The recursive path is used when CheckpointSource materializes a decoder layer.
    layer = shell.model.layers[1]
    turtle.materialize_submodule(
        target_model=shell,
        target_submodule=layer,
        device=torch.device("cpu"),
        module_path="model.layers.1",
        show_progress=False,
    )

    ngram_embedding = layer.ple.ple_embedding.ngram_embedding
    assert ngram_embedding.weight.device.type == "cpu"
    assert tuple(ngram_embedding.weight.shape) == (8, 2)
    assert ngram_embedding.num_embeddings == 8
    assert torch.equal(ngram_embedding.weight[:6], torch.cat(shards, dim=0))
    assert torch.count_nonzero(ngram_embedding.weight[6:]) == 0
    assert torch.equal(
        layer.ple.ple_embedding.ngram_heads_offsets,
        metadata["model.ple_embedding.ngram_heads_offsets"],
    )
    assert torch.equal(
        layer.ple.ple_embedding.ngram_heads_vocab_sizes,
        metadata["model.ple_embedding.ngram_heads_vocab_sizes"],
    )


def test_lazy_turtle_sync_all_meta_materializes_fused_dense_mlp_from_split_gate_up_checkpoint(tmp_path):
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightRenamingStub(
                r"^language_model\.model\.",
                r"model.language_model.",
            ),
            _WeightConverterStub(
                source_patterns=[
                    "mlp.gate_proj.weight",
                    "mlp.up_proj.weight",
                ],
                target_patterns="mlp.gate_up_proj.weight",
                operations=[Concatenate(dim=0)],
            ),
        ]
    )
    assert reversed_map is not None

    gate = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    up = torch.arange(12, 24, dtype=torch.float32).reshape(3, 4)
    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "language_model.model.layers.0.mlp.gate_proj.weight": gate,
            "language_model.model.layers.0.mlp.up_proj.weight": up,
        },
        checkpoint_map=reversed_map,
    )

    shell = _MiniMaxM3Shell()
    materialized = turtle.sync_all_meta(shell_model=shell, tie_after=False)

    weight = shell.model.language_model.layers[0].mlp.gate_up_proj.weight
    assert materialized == 1
    assert weight.device.type != "meta"
    assert torch.equal(weight, torch.cat([gate, up], dim=0))


class _SplitShardGateUpShell(nn.Module):
    """Fused gate/up param and buffer plus one direct param, all on meta in bf16."""

    def __init__(self, gate_up_rows: int = 6, down_rows: int = 4):
        super().__init__()
        self.model = nn.Module()
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.gate_up_proj = nn.Linear(4, gate_up_rows, bias=False, device="meta", dtype=torch.bfloat16)
        layer.mlp.down_proj = nn.Linear(3, down_rows, bias=False, device="meta", dtype=torch.bfloat16)
        layer.mlp.register_buffer("gate_up_scale", torch.empty(6, device="meta", dtype=torch.bfloat16))
        self.model.layers = nn.ModuleList([layer])


def _split_shard_gate_up_turtle(tmp_path, shell):
    """Write gate and up halves to different shard files so one target reads two shards."""

    generator = torch.Generator().manual_seed(7)
    prefix = "model.layers.0.mlp."
    shards = {
        "model-00001-of-00002.safetensors": {
            f"{prefix}gate_proj.weight": torch.randn(3, 4, generator=generator),
            f"{prefix}gate_scale": torch.randn(3, generator=generator),
            f"{prefix}down_proj.weight": torch.randn(4, 3, generator=generator),
        },
        "model-00002-of-00002.safetensors": {
            f"{prefix}up_proj.weight": torch.randn(3, 4, generator=generator),
            f"{prefix}up_scale": torch.randn(3, generator=generator),
        },
    }
    model_dir = tmp_path / "source_model"
    model_dir.mkdir()
    weight_map = {}
    for shard_name, tensors in shards.items():
        save_file(tensors, str(model_dir / shard_name))
        weight_map.update(dict.fromkeys(tensors, shard_name))
    (model_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightConverterStub(["mlp.gate_proj.weight", "mlp.up_proj.weight"], "mlp.gate_up_proj.weight",
                                 [Concatenate(dim=0)]),
            _WeightConverterStub(["mlp.gate_scale", "mlp.up_scale"], "mlp.gate_up_scale", [Concatenate(dim=0)]),
        ]
    )
    turtle = CheckpointSource.load(
        src=str(model_dir),
        config=SimpleNamespace(_experts_implementation=None),
        checkpoint_map=reversed_map,
        target_model=shell,
    )
    assert turtle is not None
    first, second = shards.values()
    expected = {
        "model.layers.0.mlp.gate_up_proj.weight": torch.cat(
            [first[f"{prefix}gate_proj.weight"], second[f"{prefix}up_proj.weight"]]),
        "model.layers.0.mlp.gate_up_scale": torch.cat([first[f"{prefix}gate_scale"], second[f"{prefix}up_scale"]]),
        "model.layers.0.mlp.down_proj.weight": first[f"{prefix}down_proj.weight"],
    }
    return turtle, {name: value.to(torch.bfloat16) for name, value in expected.items()}


def _materialize_split_shard_shell(turtle, shell, path):
    layer = shell.model.layers[0]
    if path == "submodule":
        turtle.materialize_submodule(target_model=shell, target_submodule=layer, module_path="model.layers.0",
                                     device=torch.device("cpu"), show_progress=False)
    elif path == "leaves":
        for name, module in layer.named_modules():
            turtle.materialize_submodule(target_model=shell, target_submodule=module,
                                         module_path="model.layers.0" + (f".{name}" if name else ""),
                                         device=torch.device("cpu"), recurse=False, show_progress=False)
    elif path == "direct":
        for name, module in layer.named_modules():
            turtle.materialize_direct_meta_tensors(target_model=shell, target_submodule=module,
                                                   module_path="model.layers.0" + (f".{name}" if name else ""),
                                                   device=torch.device("cpu"))
    else:
        turtle.sync_all_meta(shell_model=shell, tie_after=False)


@pytest.mark.parametrize("path", ["submodule", "leaves", "direct", "sync_all_meta"])
def test_lazy_turtle_every_path_reads_concat_and_direct_sources_across_shards_identically(tmp_path, path):
    # The fused param and buffer each read their halves from two shard files and
    # the direct param from one; every materialization path must produce the
    # same bf16 values, in the shell dtype, with buffer persistence unchanged.
    shell = _SplitShardGateUpShell()
    turtle, expected = _split_shard_gate_up_turtle(tmp_path, shell)

    _materialize_split_shard_shell(turtle, shell, path)

    state = shell.state_dict()
    for name, value in expected.items():
        assert state[name].dtype == torch.bfloat16, name
        assert state[name].device.type == "cpu", name
        assert torch.equal(state[name], value), name
    assert "gate_up_scale" not in shell.model.layers[0].mlp._non_persistent_buffers_set


@pytest.mark.parametrize("path", ["submodule", "direct"])
@pytest.mark.parametrize("broken", ["concat", "direct"])
def test_lazy_turtle_source_shape_errors_name_the_phase_and_checkpoint(tmp_path, path, broken):
    shell = _SplitShardGateUpShell(gate_up_rows=7 if broken == "concat" else 6,
                                   down_rows=5 if broken == "direct" else 4)
    turtle, _ = _split_shard_gate_up_turtle(tmp_path, shell)
    prefix = "model.layers.0.mlp"
    if path == "submodule":
        where = f"submodule materialization param `mlp.{'gate_up_proj' if broken == 'concat' else 'down_proj'}.weight` " \
                "under `model.layers.0`"
    else:
        where = f"direct-meta sync param `weight` under `{prefix}.{'gate_up_proj' if broken == 'concat' else 'down_proj'}`"
    if broken == "concat":
        detail = ("concatenated checkpoint tensor shape does not match target tensor "
                  f"(checkpoint={prefix}.gate_proj.weight, {prefix}.up_proj.weight, "
                  "source_shape=(6, 4), target_shape=(7, 4))")
    else:
        detail = ("checkpoint tensor could not be reshaped into the target layout "
                  f"(checkpoint={prefix}.down_proj.weight, source_shape=(4, 3), target_shape=(5, 3))")

    with pytest.raises(RuntimeError) as excinfo:
        _materialize_split_shard_shell(turtle, shell, path)

    assert str(excinfo.value) == f"CheckpointSource: {where}: {detail}"


def test_lazy_turtle_direct_meta_sync_materializes_minimax_m3_shared_expert_gate_up(tmp_path):
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [
            _WeightRenamingStub(
                r"^language_model\.model\.",
                r"model.language_model.",
            ),
            _WeightRenamingStub(
                r"\.block_sparse_moe\.shared_experts\.",
                r".mlp.shared_experts.",
            ),
            _WeightConverterStub(
                source_patterns=[
                    "mlp.shared_experts.gate_proj.weight",
                    "mlp.shared_experts.up_proj.weight",
                ],
                target_patterns="mlp.shared_experts.gate_up_proj.weight",
                operations=[Concatenate(dim=0)],
            ),
        ]
    )
    assert reversed_map is not None

    gate = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    up = torch.arange(12, 24, dtype=torch.float32).reshape(3, 4)
    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "language_model.model.layers.4.block_sparse_moe.shared_experts.gate_proj.weight": gate,
            "language_model.model.layers.4.block_sparse_moe.shared_experts.up_proj.weight": up,
        },
        checkpoint_map=reversed_map,
    )

    shell = _MiniMaxM3SharedExpertsShell()
    leaf = shell.model.language_model.layers[4].mlp.shared_experts.gate_up_proj
    turtle.materialize_direct_meta_tensors(
        target_model=shell,
        target_submodule=leaf,
        device=torch.device("cpu"),
    )

    assert leaf.weight.device.type != "meta"
    assert torch.equal(leaf.weight, torch.cat([gate, up], dim=0))


def test_lazy_turtle_falls_back_to_legacy_checkpoint_conversion_mapping(tmp_path, monkeypatch):
    def _raise_import_error(_name: str):
        raise ImportError("transformers.conversion_mapping is unavailable")

    monkeypatch.setattr(translate_module, "import_module", _raise_import_error)

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "language_model.model.layers.0.mlp.gate_proj.weight": torch.zeros(2, 2),
            "vision_tower.vision_model.head.weight": torch.zeros(2, 2),
            "multi_modal_projector.mm_input_projection_weight": torch.zeros(2, 2),
            "language_model.lm_head.weight": torch.zeros(2, 2),
        },
        target_model=_LegacyGemma3DummyModel(),
    )

    _assert_gemma3_alias_resolution(turtle)


def test_base_qmodel_prefers_manual_checkpoint_map(tmp_path, monkeypatch):
    manual_renamings = CheckpointTranslator.reverse_checkpoint_map(_gemma3_weight_renamings())
    assert manual_renamings is not None
    monkeypatch.setattr(
        Gemma3ForConditionalGenerationGPTQ,
        "CHECKPOINT_MAP",
        manual_renamings,
        raising=False,
    )

    def _unexpected_import(_name: str):
        raise AssertionError("manual CHECKPOINT_MAP should bypass inferred transformers mappings")

    monkeypatch.setattr(translate_module, "import_module", _unexpected_import)

    resolved = Gemma3ForConditionalGenerationGPTQ.resolve_checkpoint_map(target_model=_Gemma3DummyModel())
    assert _renaming_pairs(resolved) == _renaming_pairs(manual_renamings)

    resolved[0].source_patterns[0] = "mutated.runtime"
    resolved_again = Gemma3ForConditionalGenerationGPTQ.resolve_checkpoint_map(
        target_model=_Gemma3DummyModel()
    )
    assert _renaming_pairs(resolved_again) == _renaming_pairs(manual_renamings)

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "language_model.model.layers.0.mlp.gate_proj.weight": torch.zeros(2, 2),
            "vision_tower.vision_model.head.weight": torch.zeros(2, 2),
            "multi_modal_projector.mm_input_projection_weight": torch.zeros(2, 2),
            "language_model.lm_head.weight": torch.zeros(2, 2),
        },
        module_tree=Gemma3ForConditionalGenerationGPTQ.module_tree,
        checkpoint_map=resolved_again,
    )

    _assert_gemma3_alias_resolution(turtle)


def test_deepseek_ocr2_direct_meta_view_separator_uses_checkpoint_misspelling(tmp_path):
    source = torch.arange(4, dtype=torch.bfloat16)
    shell = _DeepseekOCR2DirectParamShell()
    turtle = _build_lazy_turtle(
        tmp_path,
        {"model.view_seperator": source},
        checkpoint_map=DeepSeekOCR2QModel.resolve_checkpoint_map(target_model=shell),
        target_model=shell,
    )

    turtle.materialize_direct_meta_tensors(
        target_model=shell,
        target_submodule=shell.model,
        device=torch.device("cpu"),
    )

    assert shell.model.view_separator.device.type == "cpu"
    assert torch.equal(shell.model.view_separator, source)


def test_direct_meta_materialization_forwards_target_device(tmp_path, monkeypatch):
    shell = _DeepseekOCR2DirectParamShell()
    turtle = _build_lazy_turtle(
        tmp_path,
        {"model.view_seperator": torch.arange(4, dtype=torch.bfloat16)},
        checkpoint_map=DeepSeekOCR2QModel.resolve_checkpoint_map(target_model=shell),
        target_model=shell,
    )
    captured = {}

    def _capture_materialization(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(turtle, "_materialize_direct_meta_tensors", _capture_materialization)

    turtle.materialize_direct_meta_tensors(
        target_model=shell,
        target_submodule=shell.model,
        device=torch.device("cpu"),
    )

    assert captured["device"] == torch.device("cpu")


def test_deepseek_ocr2_materializes_vision_tower_from_legacy_checkpoint_paths(tmp_path):
    vision_weight = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    vision_bias = torch.arange(2, dtype=torch.float32)
    projector_weight = torch.arange(4, 8, dtype=torch.float32).reshape(2, 2)
    projector_bias = torch.arange(2, 4, dtype=torch.float32)
    shell = _DeepseekOCR2VisionProjectorShell()
    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "model.sam_model.patch_embed.proj.weight": vision_weight,
            "model.sam_model.patch_embed.proj.bias": vision_bias,
            "model.projector.layers.weight": projector_weight,
            "model.projector.layers.bias": projector_bias,
        },
        checkpoint_map=DeepSeekOCR2QModel.resolve_checkpoint_map(target_model=shell),
        target_model=shell,
    )

    turtle.materialize_submodule(
        target_model=shell,
        target_submodule=shell.model.vision_tower,
        device=torch.device("cpu"),
    )
    turtle.materialize_submodule(
        target_model=shell,
        target_submodule=shell.model.multi_modal_projector,
        device=torch.device("cpu"),
    )

    projection = shell.model.vision_tower.sam_encoder.patch_embed.projection
    assert projection.weight.device.type == "cpu"
    assert torch.equal(projection.weight, vision_weight)
    assert torch.equal(projection.bias, vision_bias)
    assert shell.model.multi_modal_projector.weight.device.type == "cpu"
    assert torch.equal(shell.model.multi_modal_projector.weight, projector_weight)
    assert torch.equal(shell.model.multi_modal_projector.bias, projector_bias)


def test_gemma3_definition_checkpoint_map_fixes_shell_vision_paths(tmp_path):
    resolved_hf = Gemma3ForConditionalGenerationGPTQ.resolve_checkpoint_map(
        target_model=_Gemma3DummyModel()
    )

    assert resolved_hf is not None

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "vision_tower.vision_model.embeddings.patch_embedding.weight": torch.zeros(2, 2),
        },
        module_tree=Gemma3ForConditionalGenerationGPTQ.module_tree,
        checkpoint_map=resolved_hf,
        target_model=_Gemma3DummyModel(),
    )

    _assert_gemma3_shell_vision_alias_resolution(turtle)

    resolved_hf[0].source_patterns[0] = r"^mutated\.runtime\.(.+)$"
    resolved_hf_again = Gemma3ForConditionalGenerationGPTQ.resolve_checkpoint_map(
        target_model=_Gemma3DummyModel()
    )
    assert resolved_hf_again is not None
    assert resolved_hf_again[0].source_patterns[0] == r"^model\.vision_tower\.(?!vision_model\.)(.+)$"


def test_ovis_owned_vision_shell_materializes_original_checkpoint_keys(tmp_path):
    with torch.device("meta"):
        shell = OvisQModel.loader.build(tiny_ovis_config("partition-llama"))
    module_path = "visual_tokenizer.backbone.vision_model.embeddings.patch_embedding"
    projection = shell.get_submodule(module_path)
    tensors = {
        f"{module_path}.{name}": torch.arange(parameter.numel(), dtype=torch.float32).reshape(parameter.shape)
        for name, parameter in projection.named_parameters()
    }
    assert projection.weight.is_meta
    turtle = _build_lazy_turtle(
        tmp_path,
        tensors,
        config=shell.config,
        checkpoint_map=OvisQModel.resolve_checkpoint_map(target_model=shell),
        target_model=shell,
    )

    turtle.materialize_submodule(
        target_model=shell, target_submodule=projection, device=torch.device("cpu"), module_path=module_path,
    )
    for name, parameter in projection.named_parameters():
        torch.testing.assert_close(parameter, tensors[f"{module_path}.{name}"], rtol=0, atol=0)


def test_lazy_turtle_keeps_module_tree_alias_resolution_for_mixtral(tmp_path):
    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "model.layers.0.block_sparse_moe.experts.0.w1.weight": torch.zeros(2, 2),
        },
        module_tree=MixtralQModel.module_tree,
    )

    assert (
        turtle.translator._resolve_checkpoint_tensor_name(
            "model.layers.0.mlp.experts.0",
            "gate.weight",
        )
        == "model.layers.0.block_sparse_moe.experts.0.w1.weight"
    )


class _CanonicalShell(nn.Module):
    """Minimal canonical runtime tree used to pin released checkpoint spellings."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.token_embedding = nn.Embedding(4, 2)
        self.model.layers = nn.ModuleList([nn.Module()])
        layer = self.model.layers[0]
        layer.self_attn = nn.Module()
        layer.self_attn.q = nn.Linear(2, 2, bias=False)
        layer.self_attn.out = nn.Linear(2, 2, bias=False)
        layer.mlp = nn.Module()
        layer.mlp.router = nn.Linear(2, 4, bias=False)
        layer.mlp.experts = nn.Module()
        layer.mlp.experts.add_module("0", nn.Module())
        expert = layer.mlp.experts.get_submodule("0")
        expert.gate = nn.Linear(2, 2, bias=False)
        expert.up = nn.Linear(2, 2, bias=False)
        expert.down = nn.Linear(2, 2, bias=False)


def test_lazy_turtle_resolves_canonical_leaves_through_released_spellings(tmp_path):
    """The modeling contract is canonical; the checkpoint may still be released-named."""

    shell = _CanonicalShell()
    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "model.embed_tokens.weight": torch.zeros(4, 2),
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2),
            "model.layers.0.self_attn.o_proj.weight": torch.zeros(2, 2),
            "model.layers.0.mlp.gate.weight": torch.zeros(4, 2),
            "model.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros(2, 2),
            "model.layers.0.mlp.experts.0.up_proj.weight": torch.zeros(2, 2),
            "model.layers.0.mlp.experts.0.down_proj.weight": torch.zeros(2, 2),
        },
        target_model=shell,
    )

    expected = {
        ("model", "token_embedding.weight"): "model.embed_tokens.weight",
        ("model.layers.0.self_attn", "q.weight"): "model.layers.0.self_attn.q_proj.weight",
        ("model.layers.0.self_attn", "out.weight"): "model.layers.0.self_attn.o_proj.weight",
        ("model.layers.0.mlp", "router.weight"): "model.layers.0.mlp.gate.weight",
        ("model.layers.0.mlp.experts.0", "gate.weight"): "model.layers.0.mlp.experts.0.gate_proj.weight",
        ("model.layers.0.mlp.experts.0", "up.weight"): "model.layers.0.mlp.experts.0.up_proj.weight",
    }
    for (module_path, rel_name), source in expected.items():
        assert turtle.translator._resolve_checkpoint_tensor_name(module_path, rel_name) == source


def test_lazy_turtle_resolves_fused_qwen3_5_moe_text_experts_through_language_model_prefix(tmp_path):
    reversed_map = CheckpointTranslator.reverse_checkpoint_map({"model.language_model": "model"})
    assert reversed_map is not None

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.zeros(2, 4, 2),
            "model.language_model.layers.0.mlp.experts.down_proj": torch.zeros(2, 2, 2),
        },
        module_tree=Qwen3_5_MoeTextQModel.module_tree,
        checkpoint_map=reversed_map,
        target_model=_Qwen3_5_MoeTextDummyModel(),
    )

    assert turtle.translator._resolve_checkpoint_tensor_source(
        "model.layers.0.mlp.experts.0.gate_proj",
        "weight",
    ) == ("model.language_model.layers.0.mlp.experts.gate_up_proj", 0, 0, 1)
    assert turtle.translator._resolve_checkpoint_tensor_source(
        "model.layers.0.mlp.experts.1.up_proj",
        "weight",
    ) == ("model.language_model.layers.0.mlp.experts.gate_up_proj", 1, 1, 1)
    assert turtle.translator._resolve_checkpoint_tensor_source(
        "model.layers.0.mlp.experts.1.down_proj",
        "weight",
    ) == ("model.language_model.layers.0.mlp.experts.down_proj", 1, None, None)


def test_lazy_turtle_applies_conversion_after_container_alias(tmp_path):
    from gptqmodel.models.ports.nemotron_omni.checkpoint import reversed_mapping

    source_key = "vision_model.radio_model.model.blocks.0.attn.proj.weight"
    turtle = _build_lazy_turtle(
        tmp_path,
        {source_key: torch.zeros(2, 2)},
        checkpoint_map=reversed_mapping(),
    )

    assert turtle.translator._resolve_checkpoint_tensor_source(
        "vision_model",
        "encoder.layer.0.self_attn.out.weight",
    ) == (source_key, None, None, None)


@pytest.mark.parametrize(
    "converted_container,stored_container",
    [("released.projection", "released.projection"), ("released.mlp", "released.ffn")],
)
def test_lazy_turtle_preserves_declared_conversion_before_container_fallback(
    tmp_path, converted_container, stored_container
):
    definition = SimpleNamespace(lazy_checkpoint_aliases=((r"^block\.mlp\.", "block.block_sparse_moe."),))
    reversed_map = CheckpointTranslator.reverse_checkpoint_map(
        [_WeightRenamingStub(f"^{converted_container}", "^block.block_sparse_moe")]
    )
    shell = nn.Module()
    shell.block = nn.Module()
    shell.block.mlp = nn.Linear(2, 2, bias=False, device="meta")
    expected = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    tensors = {f"{stored_container}.weight": expected}
    if converted_container == stored_container:
        tensors["block.ffn.weight"] = expected.neg()
    turtle = _build_lazy_turtle(
        tmp_path, tensors, checkpoint_map=reversed_map, target_model=shell, definition=definition
    )

    turtle.materialize_submodule(target_model=shell, target_submodule=shell.block.mlp, device=torch.device("cpu"))

    torch.testing.assert_close(shell.block.mlp.weight, expected, rtol=0, atol=0)


@pytest.mark.parametrize("projection", ["gate", "up", "down"])
def test_lazy_turtle_resolves_canonical_fused_expert_bank(tmp_path, projection):
    shell = nn.Module()
    shell.mlp = nn.Module()
    shell.mlp.experts = nn.ModuleList([nn.Module(), nn.Module()])
    in_features, out_features = (3, 4) if projection == "down" else (4, 3)
    leaf = nn.Linear(in_features, out_features, device="meta")
    setattr(shell.mlp.experts[1], projection, leaf)
    weights = torch.arange(24, dtype=torch.float32).reshape(2, out_features, in_features)
    biases = torch.arange(2 * out_features, dtype=torch.float32).reshape(2, out_features)
    turtle = _build_lazy_turtle(
        tmp_path,
        {f"mlp.experts.{projection}": weights, f"mlp.experts.{projection}_bias": biases},
        target_model=shell,
    )

    turtle.materialize_submodule(target_model=shell, target_submodule=leaf, device=torch.device("cpu"))

    torch.testing.assert_close(leaf.weight, weights[1], rtol=0, atol=0)
    torch.testing.assert_close(leaf.bias, biases[1], rtol=0, atol=0)


@pytest.mark.parametrize("namespace", ["model.language_model.layers", "mtp.layers"])
@pytest.mark.parametrize("projection", ["gate_proj", "up_proj", "down_proj"])
def test_qwen_fused_expert_quant_source_reload(tmp_path, namespace, projection):
    shell = nn.Module()
    shell.config = SimpleNamespace(model_type="qwen4_exp")
    parent = shell
    for component in namespace.split("."):
        child = nn.Module()
        parent.add_module(component, child)
        parent = child
    layer = _DefusedLayerShell()
    layer.mlp.experts.append(_DefusedExpertLeaf())
    parent.add_module("0", layer)
    gate_up = torch.arange(48, dtype=torch.bfloat16).reshape(2, 6, 4)
    down = torch.arange(24, dtype=torch.bfloat16).reshape(2, 4, 3)
    turtle = _build_lazy_turtle(
        tmp_path,
        {
            f"{namespace}.0.mlp.experts.gate_up_proj": gate_up,
            f"{namespace}.0.mlp.experts.down_proj": down,
        },
        target_model=shell,
    )
    leaf = getattr(layer.mlp.experts[1], projection)
    tensors = turtle.checkpoint_tensors_for_submodule(
        target_model=shell, target_submodule=leaf
    )
    expected = {
        "gate_proj": gate_up[1, :3],
        "up_proj": gate_up[1, 3:],
        "down_proj": down[1],
    }[projection]
    assert torch.equal(tensors["weight"], expected)
    assert leaf.weight.is_meta
    adapter = object.__new__(BaseQModel)
    restored = adapter._build_decoder_quant_source_module(
        leaf, checkpoint_tensors=tensors, target_dtype=torch.bfloat16
    )
    assert torch.equal(restored.weight, expected)


def test_quant_source_rejects_missing_meta_checkpoint_weight():
    adapter = object.__new__(BaseQModel)
    leaf = nn.Linear(4, 3, bias=False, device="meta")
    with pytest.raises(RuntimeError, match="missing checkpoint tensors.*weight"):
        adapter._build_decoder_quant_source_module(
            leaf, checkpoint_tensors={}, target_dtype=torch.bfloat16
        )


def test_class_keyed_checkpoint_mapping_is_discovered():
    """Transformers registers some renames under the model class name only."""

    class GPTNeoXForCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="not_a_registered_model_type", architectures=None)

    resolved = CheckpointTranslator.infer_checkpoint_map(target_model=GPTNeoXForCausalLM())

    assert _renaming_pairs(resolved) == [("lm_head.", r"^embed_out\.")]
    assert CheckpointTranslator.convert_checkpoint_key("lm_head.weight", resolved) == "embed_out.weight"


def test_config_architectures_checkpoint_mapping_is_discovered():
    class Shell(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                model_type="not_a_registered_model_type",
                architectures=["GPTNeoXForCausalLM"],
            )

    resolved = CheckpointTranslator.infer_checkpoint_map(target_model=Shell())

    assert _renaming_pairs(resolved) == [("lm_head.", r"^embed_out\.")]


def test_gpt_neox_definition_resolves_lm_head_through_class_keyed_mapping(tmp_path):
    from transformers.models.gpt_neox.configuration_gpt_neox import GPTNeoXConfig
    from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXForCausalLM

    from gptqmodel.models.definitions.gpt_neox import GPTNeoXQModel

    config = GPTNeoXConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        max_position_embeddings=128,
        rotary_pct=0.25,
    )
    model = GPTNeoXForCausalLM(config)

    assert GPTNeoXQModel.lm_head == "lm_head"
    resolved = GPTNeoXQModel.resolve_checkpoint_map(target_model=model)
    assert _renaming_pairs(resolved) == [("lm_head.", r"^embed_out\.")]

    turtle = _build_lazy_turtle(
        tmp_path,
        {
            "gpt_neox.embed_in.weight": torch.zeros(128, 64),
            "embed_out.weight": torch.zeros(128, 64),
        },
        module_tree=GPTNeoXQModel.module_tree,
        target_model=model,
    )
    assert turtle.translator._resolve_checkpoint_tensor_name("lm_head", "weight") == "embed_out.weight"


def test_checkpoint_source_load_surfaces_construction_error(tmp_path, monkeypatch):
    """Issue #4093 item 8: a swallowed cause hid the real .bin conversion error."""

    def _boom(self, **kwargs):
        del self, kwargs
        raise AttributeError("'list' object has no attribute 'keys'")

    monkeypatch.setattr(CheckpointSource, "__init__", _boom)
    save_file({"w": torch.zeros(1)}, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})

    with pytest.raises(RuntimeError, match="cannot open") as excinfo:
        CheckpointSource.load(
            src=str(tmp_path),
            config=SimpleNamespace(),
        )

    assert isinstance(excinfo.value.__cause__, AttributeError)
    assert "'list' object has no attribute 'keys'" in str(excinfo.value)


def _tiny_fallback_family_shells() -> dict:
    """Tiny runtime shells for definitions that infer the HF conversion map.

    These definitions declare no ``checkpoint_key_for_load``, so the loader
    derives a source-layout map from the live model. The shells are built from
    the vendored Transformers 5.23 configs because the guard compares a converted name
    against the shell's own parameter and buffer names.
    """

    from gptqmodel.models.definitions.gpt_neox import GPTNeoXQModel
    from gptqmodel.models.definitions.qwen3_moe import Qwen3MoeQModel
    from gptqmodel.models.ports.native.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
    from gptqmodel.models.ports.native.deepseek_v4.modeling_deepseek_v4 import DeepseekV4ForCausalLM
    from gptqmodel.models.ports.native.gpt_neox.configuration_gpt_neox import GPTNeoXConfig
    from gptqmodel.models.ports.native.gpt_neox.modeling_gpt_neox import GPTNeoXForCausalLM
    from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
    from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

    torch.manual_seed(0)
    return {
        "deepseek_v4": (
            DeepSeekV4QModel,
            DeepseekV4ForCausalLM(
                DeepseekV4Config(
                    vocab_size=128,
                    hidden_size=32,
                    intermediate_size=32,
                    moe_intermediate_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=8,
                    q_lora_rank=8,
                    o_lora_rank=8,
                    o_groups=2,
                    n_routed_experts=2,
                    num_experts_per_tok=1,
                    hc_mult=1,
                    layer_types=["sliding_attention"],
                    mlp_layer_types=["moe"],
                )
            ),
        ),
        "qwen3_moe": (
            Qwen3MoeQModel,
            Qwen3MoeForCausalLM(
                Qwen3MoeConfig(
                    vocab_size=128,
                    hidden_size=32,
                    intermediate_size=32,
                    moe_intermediate_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    num_experts=2,
                    num_experts_per_tok=1,
                    decoder_sparse_step=1,
                )
            ),
        ),
        "gpt_neox": (
            GPTNeoXQModel,
            GPTNeoXForCausalLM(
                GPTNeoXConfig(
                    vocab_size=128,
                    hidden_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    intermediate_size=32,
                )
            ),
        ),
    }


def _shell_tensor_names(model) -> set[str]:
    names = {name for name, _ in model.named_parameters(remove_duplicate=False)}
    names.update(name for name, _ in model.named_buffers(remove_duplicate=False))
    return names


@pytest.mark.parametrize("family", ["deepseek_v4", "qwen3_moe", "gpt_neox"])
def test_fallback_conversion_map_is_idempotent_on_runtime_names(family):
    """#5131: a runtime name must survive the source-layout conversion map.

    GPT-QModel writers store runtime keys. The inferred Transformers map is a
    *source* layout mapping and some of its patterns are wide enough to also
    match runtime names, so the loader must treat the shell's own names as a
    fixed point.
    """

    from gptqmodel.models.loader import _checkpoint_key_converter

    definition, model = _tiny_fallback_family_shells()[family]
    assert not callable(getattr(definition, "checkpoint_key_for_load", None)), (
        "an explicit checkpoint_key_for_load bypasses the fallback this test covers"
    )

    converter = _checkpoint_key_converter(definition, model, to_runtime=True)
    assert converter is not None, f"{family} resolves no conversion map"

    runtime_names = _shell_tensor_names(model)
    assert runtime_names
    renamed = [(name, converter(name)) for name in sorted(runtime_names) if converter(name) != name]
    assert renamed == [], f"{family} renames its own runtime keys: {renamed}"


def test_deepseek_v4_source_map_would_rename_the_runtime_final_norm():
    """The #5131 trigger stays visible: the raw map hits `model.norm.weight`.

    The idempotence guard is what keeps this rename from firing. If the
    Transformers map ever stops matching the runtime name this assertion fails
    first, and the loader guard can be revisited instead of silently rotting.
    """

    definition, model = _tiny_fallback_family_shells()["deepseek_v4"]
    mapping = definition.resolve_checkpoint_map(target_model=model)
    assert mapping is not None

    assert CheckpointTranslator.convert_checkpoint_key(
        "model.norm.weight", mapping, to_runtime=True
    ) == "model.kv_norm.weight"
    assert "model.kv_norm.weight" not in _shell_tensor_names(model)


def test_bulk_meta_sync_reuses_only_the_same_source_layout(tmp_path, monkeypatch):
    expected = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    save_file({"original.weight": expected}, str(tmp_path / "model.safetensors"))

    shell = nn.Module()
    shell.a = nn.Linear(3, 2, bias=False, device="meta")
    shell.b = nn.Linear(2, 3, bias=False, device="meta")
    shell.c = nn.Linear(3, 2, bias=False, device="meta")
    source = CheckpointSource.load(
        src=str(tmp_path),
        config=SimpleNamespace(),
        target_model=shell,
        checkpoint_aliases=((r"^[abc]\.", "original."),),
    )
    assert source is not None
    reads = []
    read_one = source.session.read_one

    def track(name, **kwargs):
        reads.append(name)
        return read_one(name, **kwargs)

    monkeypatch.setattr(source.session, "read_one", track)
    assert source.sync_all_meta(shell_model=shell, tie_after=False) == 3
    torch.testing.assert_close(shell.a.weight, expected, rtol=0, atol=0)
    torch.testing.assert_close(shell.b.weight, expected.T, rtol=0, atol=0)
    with torch.inference_mode():
        torch.testing.assert_close(shell.b(torch.ones(1, 2)), torch.tensor([[3.0, 5.0, 7.0]]), rtol=0, atol=0)
    assert shell.a.weight is shell.c.weight
    assert shell.a.weight is not shell.b.weight
    assert reads == ["original.weight"] * 2
