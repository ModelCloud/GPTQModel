# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy
import inspect
import json
import os

import torch
from torch import nn

from gptqmodel.models.moe_lifecycle import GateUpDownMoELifecycleHooks

from ...utils.device import get_device
from ...utils.mimo import is_mimo_mixed_source
from ...utils.model import nested_move_to
from ...utils.torch import CPU
from ...weight_loader import safe_open  # targeted mmaps, never a whole shard
from ..base import BaseQModel
from ..local import LocalModelLoader


_REPLAY_INPUTS_KEY = "_mimo_v2_replay_inputs"
_CAPTURE_ATTENTION_MASK_ATTR = "_mimo_v2_capture_attention_mask"


def _replay_positions_match(position_ids, seq_len: int) -> bool:
    return (
        torch.is_tensor(position_ids)
        and position_ids.ndim == 2
        and int(position_ids.shape[-1]) == seq_len
    )


class MimoV2QModel(BaseQModel):
    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.mimo_v2.configuration_mimo_v2.MiMoV2Config",
        model_class="gptqmodel.models.ports.mimo_v2.modeling_mimo_v2.MiMoV2ForCausalLM",
        processor_class="gptqmodel.models.ports.mimo_v2.processing_mimo_v2.MiMoV2Processor",
    )
    require_trust_remote_code = False
    require_load_processor = True

    dynamic_expert_index = "n_routed_experts"

    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"

    # MiMo alternates full-attention and sliding-window layers, and each kind
    # reads a different rotary module (`rotary_emb` vs `swa_rotary_emb`, with
    # `swa_rope_theta`/`swa_head_dim`). AWQ's generic replay rebuilds
    # `position_embeddings` from the declared root rotary (the full-attention
    # variant), so the definition supplies the per-layer variant itself.
    awq_preserve_explicit_position_embeddings = True

    awq_scale_optimize_shape_dependent_modules = ["self_attn.o_proj"]

    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    # The remote base model does not instantiate these auxiliary predictors.
    out_of_model_tensors = {"prefixes": ["model.mtp"]}

    # MiMo V2 supports both split q/k/v and fused qkv checkpoints, and individual
    # layers can be dense MLP or routed MoE according to config.moe_layer_freq.
    layer_modules_strict = False

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("qkv_proj:0", "q_proj:0", "k_proj:0", "v_proj:0", "o_proj:1", "attention_sink_bias:!"),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp:moe:?": {
                "": ("gate_proj:0", "up_proj:0", "down_proj:1"),
                "gate": ("gate:!",),
                "experts": {
                    "#": ("gate_proj:0", "up_proj:0", "down_proj:1"),
                },
            },
        },
    ]

    @staticmethod
    def _checkpoint_has_tensor(model_local_path: str, tensor_name: str) -> bool:
        if not model_local_path:
            return True

        index_path = os.path.join(model_local_path, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as fp:
                weight_map = json.load(fp).get("weight_map", {})
            return tensor_name in weight_map

        tensor_file = os.path.join(model_local_path, "model.safetensors")
        if os.path.isfile(tensor_file):
            with safe_open(tensor_file, framework="pt", device="cpu") as handler:
                return tensor_name in handler.keys()

        return True

    @staticmethod
    def _drop_visual_merger_biases_if_checkpoint_omits_them(model, model_local_path: str) -> None:
        visual = getattr(model, "visual", None)
        merger = getattr(visual, "merger", None)
        if not isinstance(merger, nn.Module):
            return

        for module_name, module in merger.named_modules():
            if getattr(module, "bias", None) is None:
                continue

            prefix = "visual.merger"
            if module_name:
                prefix = f"{prefix}.{module_name}"
            weight_name = f"{prefix}.weight"
            bias_name = f"{prefix}.bias"
            if MimoV2QModel._checkpoint_has_tensor(model_local_path, bias_name):
                continue
            if not MimoV2QModel._checkpoint_has_tensor(model_local_path, weight_name):
                continue

            # MiMo V2.5 Base visual merger checkpoints include weights but omit
            # default biases; align the shell so offload-backed save skips them.
            module.register_parameter("bias", None)

    @staticmethod
    def _drop_parameter_if_checkpoint_omits_it(model, model_local_path: str, tensor_name: str) -> None:
        if MimoV2QModel._checkpoint_has_tensor(model_local_path, tensor_name):
            return

        module_path, _, leaf = tensor_name.rpartition(".")
        module = model
        for part in module_path.split("."):
            module = getattr(module, part, None)
            if module is None:
                return

        if not isinstance(module, nn.Module) or leaf not in module._parameters:
            return

        module.register_parameter(leaf, None)

    @staticmethod
    def _drop_checkpoint_omitted_audio_tensors(model, model_local_path: str) -> None:
        # Remote MiMo marks this input embedding as load-missing-ignored and
        # feeds the local transformer via inputs_embeds, so no trained weight exists.
        MimoV2QModel._drop_parameter_if_checkpoint_omits_it(
            model,
            model_local_path,
            "audio_encoder.input_local_transformer.embed_tokens.weight",
        )

    def after_model_load(self, model, load_quantized_model=False):
        model = super().after_model_load(model, load_quantized_model=load_quantized_model)
        if is_mimo_mixed_source(model.config):
            model.config.mimo_mtp_source_quantization_config = copy.deepcopy(
                model.config.quantization_config
            )
        self._drop_visual_merger_biases_if_checkpoint_omits_them(model, self.model_local_path)
        self._drop_checkpoint_omitted_audio_tensors(model, self.model_local_path)
        return model

    def pre_quantize_generate_hook_start(self):
        model = self.model.model
        rotary_emb_cls = type(model.rotary_emb)
        assert "MiMoV2RotaryEmbedding" in rotary_emb_cls.__name__
        config = model.rotary_emb.config
        # MiMoV2RotaryEmbedding cannot be correctly reconstructed via `_build_nonpersistent_buffer_template()`.
        # Since it takes three arguments, `_build_nonpersistent_buffer_template()` is unable to infer the `is_swa` parameter.
        # Therefore, MiMoV2RotaryEmbedding is manually reconstructed here.
        model.rotary_emb = rotary_emb_cls(config=config, is_swa=False, device=CPU)
        model.swa_rotary_emb = rotary_emb_cls(config=config, is_swa=True, device=CPU)

    def run_input_capture(self, example, use_cache: bool, data_device):
        """Keep the raw attention mask so each attention type can rebuild its own replay mask."""

        previous_mask = self.__dict__.get(_CAPTURE_ATTENTION_MASK_ATTR)
        setattr(self, _CAPTURE_ATTENTION_MASK_ATTR, example.get("attention_mask"))
        try:
            return super().run_input_capture(example, use_cache=use_cache, data_device=data_device)
        finally:
            setattr(self, _CAPTURE_ATTENTION_MASK_ATTR, previous_mask)

    def capture_first_layer_input_kwargs(self, args, kwargs, batch_device, layer_input_kwargs):
        """Cache the raw mask and both rotary variants before the base modules are offloaded."""

        captured = dict(super().capture_first_layer_input_kwargs(args, kwargs, batch_device, layer_input_kwargs))
        hidden_states = kwargs.get("hidden_states")
        if hidden_states is None:
            hidden_states = args[0]
        position_ids = kwargs["position_ids"]
        model = self.model.model
        captured[_REPLAY_INPUTS_KEY] = nested_move_to({
            "attention_mask": self.__dict__.get(_CAPTURE_ATTENTION_MASK_ATTR),
            "position_embeddings": {
                "full_attention": model.rotary_emb(hidden_states, position_ids),
                "sliding_window_attention": model.swa_rotary_emb(hidden_states, position_ids),
            },
        }, device=batch_device)
        return captured

    def prepare_layer_replay_kwargs(self, layer, layer_input, additional_inputs, target_device):
        """Select the mask and rotary inputs for each full or sliding attention layer."""

        prepared = dict(super().prepare_layer_replay_kwargs(layer, layer_input, additional_inputs, target_device))
        replay = prepared.pop(_REPLAY_INPUTS_KEY, None)
        attention_type = getattr(layer, "attention_type", None)
        if attention_type is None or not layer_input:
            return prepared
        if replay is None:
            raise ValueError("MiMo layer replay is missing captured attention and rotary inputs")
        if attention_type not in ("full_attention", "sliding_window_attention"):
            raise ValueError(f"Unsupported MiMo replay attention type: {attention_type}")

        raw_mask = replay["attention_mask"]
        if isinstance(raw_mask, dict):
            attention_mask = raw_mask[attention_type]
        else:
            from ..ports.mimo_v2 import modeling_mimo_v2 as modeling
            mask_builder = (
                modeling.create_sliding_window_causal_mask
                if attention_type == "sliding_window_attention"
                else modeling.create_causal_mask
            )
            attention_mask = mask_builder(
                config=modeling.mimo_mask_config(self.model.config),
                inputs_embeds=layer_input[0],
                attention_mask=nested_move_to(raw_mask, device=target_device),
                past_key_values=None,
                position_ids=prepared.get("position_ids"),
            )
        prepared["attention_mask"] = nested_move_to(attention_mask, device=target_device)
        prepared["position_embeddings"] = nested_move_to(
            replay["position_embeddings"][attention_type], device=target_device,
        )
        return prepared

    @staticmethod
    def _replay_attention_is_swa(module):
        """Whether a replayed module consumes the sliding-window rotary variant."""

        is_swa = getattr(module, "is_swa", None)
        if isinstance(is_swa, bool):
            return is_swa
        attention = getattr(module, "self_attn", None)
        is_swa = getattr(attention, "is_swa", None)
        if isinstance(is_swa, bool):
            return is_swa
        for candidate in (module, attention):
            if candidate is None:
                continue
            attention_type = getattr(candidate, "attention_type", None)
            if attention_type == "sliding_window_attention":
                return True
            if attention_type == "full_attention":
                return False
        return None

    def awq_module_replay_inputs(self, module, x, module_kwargs):
        """Rebuild the rotary variant that belongs to the replayed attention layer.

        MiMo-V2's full-attention and sliding-window layers use different rotary
        modules. The GPTQ replay path selects the variant per
        `layer.attention_type` in `prepare_layer_replay_kwargs`; the generic AWQ
        path instead rebuilds `position_embeddings` from the model-root rotary,
        which is the full-attention variant. Replaying a sliding-window layer
        with those cos/sin is silent: no shape error, just wrong activations and
        a miscalibrated scale. Select the same per-layer variant here.
        """

        x, module_kwargs = super().awq_module_replay_inputs(module, x, module_kwargs)
        is_swa = self._replay_attention_is_swa(module)
        if is_swa is None:
            return x, module_kwargs
        try:
            parameters = inspect.signature(module.forward).parameters
        except (TypeError, ValueError):
            return x, module_kwargs
        if "position_embeddings" not in parameters:
            return x, module_kwargs

        if x.dim() >= 3:
            seq_len = int(x.shape[-2])
        elif x.dim() == 2:
            seq_len = int(x.shape[0])
        else:
            return x, module_kwargs

        core = getattr(self.model, "model", None)
        rotary = getattr(core, "swa_rotary_emb" if is_swa else "rotary_emb", None)
        if rotary is None:
            return x, module_kwargs

        # AWQ keeps the packed rows' real positions under a private key because
        # attention modules that take `position_embeddings` normally do not
        # accept `position_ids`; MiMo's does, so prefer the ordinary key first.
        from ...looper.awq_processor import _AWQ_ROTARY_POSITION_IDS

        position_ids = module_kwargs.get("position_ids")
        if not _replay_positions_match(position_ids, seq_len):
            position_ids = module_kwargs.get(_AWQ_ROTARY_POSITION_IDS)
        if not _replay_positions_match(position_ids, seq_len):
            position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)

        rotary_device = get_device(rotary)
        probe = torch.empty(1, device=rotary_device, dtype=x.dtype)
        cos, sin = rotary(probe, position_ids.to(device=rotary_device, dtype=torch.long))

        module_kwargs = dict(module_kwargs)
        module_kwargs["position_embeddings"] = (cos, sin)
        return x, module_kwargs
