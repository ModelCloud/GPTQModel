# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from types import MethodType

import torch

from ...utils.device import get_device
from ...utils.model import get_module_by_name_prefix, move_to, nested_move_to
from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from . import LlamaQModel
from ._kv_shared_replay import (
    rebuild_kv_shared_replay_states,
    retarget_kv_shared_attention_groups,
)


_GEMMA4_ALL_PER_LAYER_INPUTS = "__gptqmodel_gemma4_all_per_layer_inputs"

_GEMMA4_PROCESSOR_AUXILIARY_FILES = (
    "preprocessor_config.json",
    "processor_config.json",
)


def _copy_gemma4_processor_auxiliary_files(model_def, save_dir: str) -> None:
    """Copy the source checkpoint's processor configuration into the quantized output.

    Gemma 4 composite checkpoints declare their image/audio preprocessors in
    ``processor_config.json``. The writer only persists a processor it loaded,
    and these definitions load none, so the source file is the declared
    auxiliary set that must survive quantization.
    """

    import os
    import shutil

    from ...utils.checkpoint_paths import assert_auxiliary_copy_allowed

    source_root = model_def.model_local_path
    for filename in _GEMMA4_PROCESSOR_AUXILIARY_FILES:
        source = os.path.join(source_root, filename)
        if not os.path.isfile(source):
            continue
        assert_auxiliary_copy_allowed(source_root, source, kind="processor auxiliary file")
        shutil.copy2(source, os.path.join(save_dir, filename))


def _gemma4_decoder_block():
    """Return the Gemma 4 decoder block with optional attention and per-layer input modules."""

    return {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": (
            "q_norm:!",
            "q_proj:0:in=x",
            "k_norm:!",
            "k_proj:0:in=x",
            "v_norm:!",
            # MHA configs pass v through a scale-free `v_norm`, so v_proj's
            # output is not o_proj's input.
            "v_proj:0:in=x:nosrc",
            "o_proj:1",
        ),
        "post_attention_layernorm": ("post_attention_layernorm:!",),
        "pre_feedforward_layernorm": ("pre_feedforward_layernorm:!",),
        "mlp": ("gate_proj:0:in=x", "up_proj:0:in=x", "down_proj:1"),
        # Both norms sit on a residual branch: `post_feedforward_layernorm`
        # is added to the residual before the per-layer input block, and
        # `post_per_layer_input_norm(per_layer_projection(...))` is added to
        # that block's residual. The per-layer input gate reads the
        # post-residual hidden state, and its output passes through GELU and
        # a multiply, so neither norm may absorb a consumer's input scale.
        "post_feedforward_layernorm": ("post_feedforward_layernorm:!:postnorm",),
        "per_layer_input_gate": ("per_layer_input_gate:0",),
        # Applied to `per_layer_projection`'s output before that block's
        # residual add, so it is a post-norm too.
        "post_per_layer_input_norm": ("post_per_layer_input_norm:!:postnorm",),
        "per_layer_projection": ("per_layer_projection:1",),
        # `enable_moe_block=True` adds a routed expert branch beside the
        # dense MLP. The experts read this norm, not
        # `pre_feedforward_layernorm`; declaring it after the expert block
        # let the tracker anchor the routed gate/up group on the dense
        # norm and merge both branches into one non-neutral fold.
        "pre_feedforward_layernorm_2": ("pre_feedforward_layernorm_2:!",),
        # `enable_moe_block=True` adds a routed expert branch beside the
        # dense MLP. The router is a tiny gate and keeps its dtype; it
        # reads the pre-norm residual, not the norm that feeds the experts,
        # so it is not a scale consumer of that fold source.
        "router": {
            "proj": ("proj:!:noconsumer",),
            "scale": ("scale:!",),
            "per_expert_scale": ("per_expert_scale:!",),
        },
        "experts:moe": {
            "#": ("gate_proj:0:in=x", "up_proj:0:in=x", "down_proj:1"),
        },
        # MoE-only norms. They are checkpoint-owned and never quantized.
        "post_feedforward_layernorm_1": ("post_feedforward_layernorm_1:!:postnorm",),
        "post_feedforward_layernorm_2": ("post_feedforward_layernorm_2:!:postnorm",),
    }


def _gemma4_module_tree():
    """Return the Gemma 4 decoder traversal with optional attention and per-layer input modules."""

    return ["model", "layers", "#", _gemma4_decoder_block()]


def _retarget_attention_output_folds(layer, nodes):
    """Keep an attention fold on the projections that read the input norm.

    A KV-shared consumer owns only ``q_proj`` and ``o_proj``; an
    ``attention_k_eq_v`` full-attention layer owns ``q_proj``/``k_proj`` but no
    ``v_proj``. In both layouts the tree tracker has no ``v_proj`` to anchor
    ``o_proj``, so it falls back to the input norm and
    ``_merge_shared_source_nodes`` merges ``o_proj`` into the norm-fed group.
    ``o_proj`` reads the attention output, not the norm, so folding that scale
    is not output-preserving (measured ~1e-1 relative change). Retarget the
    group to the norm-fed projections only; ``o_proj`` is left on plain
    quantization because it has no foldable source of its own.

    A single surviving member is scored on itself: a KV-shared consumer's
    attention replay needs cross-layer ``shared_kv_states``, and the Hymba
    single-member precedent (#5098) makes the projection its own boundary.
    """

    from ...quantization.awq.utils.module import get_op_name

    retargeted = []
    for node in nodes:
        members = list(node.get("layers") or [])
        kept = []
        removed = False
        for member in members:
            name = get_op_name(layer, member)
            parent_name, _, leaf = name.rpartition(".")
            parent = layer.get_submodule(parent_name) if parent_name else layer
            if leaf == "o_proj" and getattr(parent, "q_proj", None) is not None:
                removed = True
                continue
            kept.append(member)
        if not removed:
            retargeted.append(node)
            continue
        if not kept:
            # The layer owns no norm-fed projection; quantize it plainly.
            continue
        retargeted_node = dict(node)
        retargeted_node["layers"] = kept
        if len(kept) == 1:
            retargeted_node["module2inspect"] = kept[0]
        retargeted.append(retargeted_node)
    return retargeted


def _capture_gemma4_positional_inputs(model_def, args, kwargs, batch_device):
    """Preserve Gemma 4 per-layer adapter inputs that flow through decoder layers positionally."""

    layer_input = super(type(model_def), model_def).capture_first_layer_positional_inputs(args, kwargs, batch_device)
    per_layer_input = args[1] if len(args) > 1 else kwargs.get("per_layer_input")
    if per_layer_input is not None:
        layer_input.append(move_to(per_layer_input, device=batch_device))
    return layer_input


def _prepare_gemma4_replay_kwargs(model_def, layer, layer_input, additional_inputs, target_device):
    """Refresh Gemma 4 rotary kwargs per layer so replay follows sliding/full attention boundaries."""

    rotary_path = getattr(model_def, "rotary_embedding", None)
    if not rotary_path or not layer_input:
        return additional_inputs

    rotary, _ = get_module_by_name_prefix(model_def.model, [rotary_path])
    if rotary is None:
        return additional_inputs

    layer_type = getattr(getattr(layer, "self_attn", None), "layer_type", None)
    if layer_type is None:
        return additional_inputs

    hidden_states = layer_input[0]
    # Gemma 4 replay keeps the standard decoder layout [batch, seq, hidden], so
    # batch/sequence can be read from the leading dimensions directly. This is
    # intentionally simpler than Gemma 3n, whose AltUp path can replay 4D
    # hidden states.
    seq_len = hidden_states.shape[1] if hidden_states.dim() >= 2 else hidden_states.shape[0]
    batch_dim = hidden_states.shape[0] if hidden_states.dim() >= 2 else 1

    position_ids = additional_inputs.get("position_ids")
    if position_ids is None or position_ids.shape[-1] != seq_len:
        position_ids = torch.arange(seq_len, device=target_device, dtype=torch.long).unsqueeze(0).expand(batch_dim, -1)
        additional_inputs["position_ids"] = position_ids

    try:
        rotary_device = get_device(rotary)
    except Exception:
        rotary_device = position_ids.device

    rotary_position_ids = move_to(position_ids, device=rotary_device)
    rotary_input = torch.empty(1, device=rotary_device, dtype=hidden_states.dtype)
    additional_inputs["position_embeddings"] = nested_move_to(
        rotary(rotary_input, rotary_position_ids, layer_type),
        device=target_device,
    )

    # Gemma 4 replay usually only caches hidden_states positionally. In that
    # case we reconstruct the layer-local per_layer_input from the cached
    # projected tensor; if replay already preserved a positional per_layer_input,
    # leave it alone.
    if len(layer_input) == 1:
        all_per_layer_inputs = additional_inputs.pop(_GEMMA4_ALL_PER_LAYER_INPUTS, None)
        layer_index = getattr(getattr(layer, "self_attn", None), "layer_idx", None)
        if all_per_layer_inputs is not None and layer_index is not None:
            additional_inputs["per_layer_input"] = move_to(
                all_per_layer_inputs[:, :, layer_index, :],
                device=target_device,
            )
    else:
        additional_inputs.pop(_GEMMA4_ALL_PER_LAYER_INPUTS, None)

    return additional_inputs


def _resolve_gemma4_language_model(model_def):
    """Return the Gemma 4 text stack that owns per-layer input projection state."""

    if hasattr(model_def.model, "model") and hasattr(model_def.model.model, "language_model"):
        return model_def.model.model.language_model
    return model_def.model.model


def _gemma4_awq_replay_inputs(model_def, module, x, module_kwargs):
    """Supply the producer's K/V when AWQ replays a KV-shared consumer attention."""

    shared_kv_states = rebuild_kv_shared_replay_states(
        model_def,
        module,
        x,
        module_kwargs,
        resolve_language_model=_resolve_gemma4_language_model,
    )
    if shared_kv_states is None:
        return x, module_kwargs
    module_kwargs = dict(module_kwargs)
    module_kwargs["shared_kv_states"] = shared_kv_states
    return x, module_kwargs


def _disable_unused_gemma4_full_length_kv_store(model_def):
    """Stop Gemma 4 from stashing full-length K/V that no layer will ever read.

    Gemma 4 marks the last layer of each attention type before the KV-shared tail
    with ``store_full_length_kv`` so shared layers can reuse its K/V through the
    ``shared_kv_states`` dict. With ``num_kv_shared_layers == 0`` there is no shared
    tail, yet Transformers 5.22 still sets the flag on the last sliding and last
    full attention layer. Cached replay keeps one captured ``shared_kv_states``
    dict per calibration batch, so every batch retains a full-length K/V copy of
    those layers on the GPU: roughly ``calibration tokens * 2 * kv_dim * dtype
    bytes`` (~18 GiB for 1.2M tokens on gemma-4-31B-it), which OOMs the
    second-to-last layer. Nothing consumes the stored K/V here, so disabling the
    store does not change any computation. Variants with KV-shared layers are
    left untouched because their shared layers read the stored K/V during replay.

    Transformers 5.23 derives the flag from ``kv_sharing_modes``, which is all
    ``None`` without a shared tail, so this is a no-op for the vendored model.
    The guard stays because the flag is model state, not a Transformers version
    check: a 5.22-style config still needs it.
    """

    text_config = model_def.model.config.get_text_config()
    if getattr(text_config, "num_kv_shared_layers", 0):
        return

    language_model = _resolve_gemma4_language_model(model_def)
    for layer in getattr(language_model, "layers", ()):
        self_attn = getattr(layer, "self_attn", None)
        if getattr(self_attn, "store_full_length_kv", False):
            self_attn.store_full_length_kv = False


def _patch_gemma4_per_layer_input_capture(model_def):
    """Capture projected per-layer inputs during calibration so later decoder replays can slice them by layer."""

    language_model = _resolve_gemma4_language_model(model_def)
    if getattr(language_model, "_gptqmodel_project_per_layer_inputs_patched", False):
        return

    original = language_model.project_per_layer_inputs

    def patched(self, inputs_embeds, per_layer_inputs=None):
        result = original(inputs_embeds, per_layer_inputs)
        setattr(self, "_gptqmodel_cached_all_per_layer_inputs", result)
        return result

    language_model._gptqmodel_original_project_per_layer_inputs = original
    language_model.project_per_layer_inputs = MethodType(patched, language_model)
    language_model._gptqmodel_project_per_layer_inputs_patched = True


def _restore_gemma4_per_layer_input_capture(model_def):
    """Restore Gemma 4 per-layer input helpers after calibration capture completes."""

    language_model = _resolve_gemma4_language_model(model_def)
    original = getattr(language_model, "_gptqmodel_original_project_per_layer_inputs", None)
    if original is not None:
        language_model.project_per_layer_inputs = original
        delattr(language_model, "_gptqmodel_original_project_per_layer_inputs")
    if hasattr(language_model, "_gptqmodel_project_per_layer_inputs_patched"):
        delattr(language_model, "_gptqmodel_project_per_layer_inputs_patched")
    if hasattr(language_model, "_gptqmodel_cached_all_per_layer_inputs"):
        delattr(language_model, "_gptqmodel_cached_all_per_layer_inputs")


def _restore_gemma4_audio_positional_encoding(model):
    """Rebuild the audio tower's constructor-owned relative position buffer.

    Defuser's generic experts pass treats every 3-D registered tensor as a
    fused expert projection. ``Gemma4AudioRelPositionalEncoding.inv_timescales``
    is a non-persistent ``[1, 1, hidden_size // 2]`` buffer, so the pass
    replaces it with a ``meta`` ``_ExpertContainer`` and the constructor-owned
    value is lost. A lazy meta shell also starts with that buffer on ``meta``.
    Rebuild the module from the audio config so both load paths match a native
    load and the base-module materialization sees a complete audio tower
    (#6184).
    """

    core = getattr(model, "model", None)
    audio_tower = getattr(core, "audio_tower", None)
    rel_pos_enc = getattr(audio_tower, "rel_pos_enc", None)
    audio_config = getattr(audio_tower, "config", None)
    if rel_pos_enc is None or audio_config is None:
        return

    buffer = getattr(rel_pos_enc, "inv_timescales", None)
    if (
        not list(rel_pos_enc.children())
        and isinstance(buffer, torch.Tensor)
        and not buffer.is_meta
    ):
        return

    from ..ports.native.gemma4.modeling_gemma4 import Gemma4AudioRelPositionalEncoding

    audio_tower.rel_pos_enc = Gemma4AudioRelPositionalEncoding(audio_config)


class Gemma4TextQModel(LlamaQModel):
    """Quantization definition for text-only Gemma 4 checkpoints."""
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    fusable = FusableConfig("gemma4_text").merge(LlamaFusableConfig(), profiles=("gate_up",))

    # q/k/v share the post-norm hidden state and gate/up share the MLP input.
    # Verified against a real (tiny, CPU) forward in
    # tests/module_tree/test_shared_input_cpu_forward.py.
    shared_input_verified_model_types = frozenset({"gemma4_text"})


    # Native Gemma 4 MoE keeps routed experts as 3-D
    # `Gemma4TextExperts.gate_up_proj`/`down_proj` parameters and Defuser has no
    # `gemma4` registry entry, so run its generic experts pass explicitly.
    defuser_generic_experts = True
    dynamic_expert_index = "num_experts"
    # Gemma 4 mixes optional KV projections and per-layer residual adapters across variants.
    layer_modules_strict = False
    # Gemma 4 input preparation uses per-layer embeddings, so batch quantization stays conservative.
    support_batch_quantize = False
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    module_tree = _gemma4_module_tree()

    def awq_module_replay_inputs(self, module, x, module_kwargs):
        """Supply the producer's K/V when AWQ replays a KV-shared consumer attention."""

        x, module_kwargs = super().awq_module_replay_inputs(module, x, module_kwargs)
        return _gemma4_awq_replay_inputs(self, module, x, module_kwargs)

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        """Keep a KV-shared consumer's fold on the projection that reads the norm."""

        nodes = super().awq_get_modules_for_scaling(module, input_feat, module_kwargs)
        # Main's KV-shared retarget covers shared consumers; the extra pass
        # also covers `attention_k_eq_v` layers that own q_proj but no v_proj.
        return _retarget_attention_output_folds(
            module, retarget_kv_shared_attention_groups(nodes)
        )

    @classmethod
    def get_num_experts(cls, model_config):
        # Dense variants expose `num_experts=None`; treat that as zero so the
        # expert placeholders are not emitted for a model with no MoE layers.
        return super().get_num_experts(model_config) or 0

    def capture_first_layer_positional_inputs(self, args, kwargs, batch_device):
        """Keep Gemma 4 per-layer adapter inputs when decoder layers are replayed in isolation."""

        return _capture_gemma4_positional_inputs(self, args, kwargs, batch_device)

    def capture_first_layer_input_kwargs(self, args, kwargs, batch_device, layer_input_kwargs):
        """Persist Gemma 4 per-layer adapter tensors for later decoder replays."""

        layer_input_kwargs = super().capture_first_layer_input_kwargs(args, kwargs, batch_device, layer_input_kwargs)
        language_model = _resolve_gemma4_language_model(self)
        all_per_layer_inputs = getattr(language_model, "_gptqmodel_cached_all_per_layer_inputs", None)
        if all_per_layer_inputs is not None:
            layer_input_kwargs[_GEMMA4_ALL_PER_LAYER_INPUTS] = move_to(all_per_layer_inputs, device=batch_device)
        return layer_input_kwargs

    def prepare_layer_replay_kwargs(self, layer, layer_input, additional_inputs, target_device):
        """Refresh Gemma 4 layer kwargs during cached replay."""

        additional_inputs = super().prepare_layer_replay_kwargs(
            layer, layer_input, additional_inputs, target_device
        )
        return _prepare_gemma4_replay_kwargs(self, layer, layer_input, additional_inputs, target_device)

    def pre_quantize_generate_hook_start(self):
        _disable_unused_gemma4_full_length_kv_store(self)
        _patch_gemma4_per_layer_input_capture(self)

    def pre_quantize_generate_hook_end(self):
        _restore_gemma4_per_layer_input_capture(self)
        super().pre_quantize_generate_hook_end()


class Gemma4ForConditionalGenerationGPTQ(BaseQModel):
    """Quantization definition for composite Gemma 4 checkpoints."""
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    fusable = FusableConfig("gemma4").merge(Gemma4TextQModel.fusable)


    defuser_generic_experts = True
    dynamic_expert_index = "num_experts"
    # Gemma 4 composite checkpoints share the same decoder quirks as the text-only model.
    layer_modules_strict = False
    support_batch_quantize = False
    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"

    @classmethod
    def get_num_experts(cls, model_config):
        return super().get_num_experts(model_config) or 0

    @classmethod
    def after_defuser_conversion(cls, model):
        # Runs before the checkpoint's unmaterialized-parameter guard, so the
        # repaired audio tower is what a quantized load validates (#6184).
        _restore_gemma4_audio_positional_encoding(model)

    def copy_checkpoint_auxiliary_files_for_save(self, save_dir: str) -> None:
        """Keep the source processor configuration for image and audio inputs."""

        _copy_gemma4_processor_auxiliary_files(self, save_dir)

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        _gemma4_decoder_block(),
    ]

    def awq_module_replay_inputs(self, module, x, module_kwargs):
        """Supply the producer's K/V when AWQ replays a KV-shared consumer attention."""

        x, module_kwargs = super().awq_module_replay_inputs(module, x, module_kwargs)
        return _gemma4_awq_replay_inputs(self, module, x, module_kwargs)

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        """Keep a KV-shared consumer's fold on the projection that reads the norm."""

        nodes = super().awq_get_modules_for_scaling(module, input_feat, module_kwargs)
        # Main's KV-shared retarget covers shared consumers; the extra pass
        # also covers `attention_k_eq_v` layers that own q_proj but no v_proj.
        return _retarget_attention_output_folds(
            module, retarget_kv_shared_attention_groups(nodes)
        )

    def capture_first_layer_positional_inputs(self, args, kwargs, batch_device):
        """Keep Gemma 4 per-layer adapter inputs when decoder layers are replayed in isolation."""

        return _capture_gemma4_positional_inputs(self, args, kwargs, batch_device)

    def capture_first_layer_input_kwargs(self, args, kwargs, batch_device, layer_input_kwargs):
        """Persist Gemma 4 per-layer adapter tensors for later decoder replays."""

        layer_input_kwargs = super().capture_first_layer_input_kwargs(args, kwargs, batch_device, layer_input_kwargs)
        language_model = _resolve_gemma4_language_model(self)
        all_per_layer_inputs = getattr(language_model, "_gptqmodel_cached_all_per_layer_inputs", None)
        if all_per_layer_inputs is not None:
            layer_input_kwargs[_GEMMA4_ALL_PER_LAYER_INPUTS] = move_to(all_per_layer_inputs, device=batch_device)
        return layer_input_kwargs

    def prepare_layer_replay_kwargs(self, layer, layer_input, additional_inputs, target_device):
        """Refresh Gemma 4 layer kwargs during cached replay."""

        additional_inputs = super().prepare_layer_replay_kwargs(
            layer, layer_input, additional_inputs, target_device
        )
        return _prepare_gemma4_replay_kwargs(self, layer, layer_input, additional_inputs, target_device)

    def pre_quantize_generate_hook_start(self):
        _disable_unused_gemma4_full_length_kv_store(self)
        _patch_gemma4_per_layer_input_capture(self)

    def pre_quantize_generate_hook_end(self):
        _restore_gemma4_per_layer_input_capture(self)
        super().pre_quantize_generate_hook_end()
