# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Main codec-token decoder and autoregressive residual-code predictor."""

from dataclasses import dataclass

import torch
from torch import nn
from gptqmodel_torch.activations import ACT2FN
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast, MoeCausalLMOutputWithPast
from transformers.utils.generic import can_return_tuple

from .._qwen_hybrid import HybridMoE
from ..qwen3.modeling_qwen3 import Qwen3Model
from ..qwen3_moe.modeling_qwen3_moe import load_balancing_loss_func
from ..qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextDecoderLayer
from .configuration_qwen3_omni_moe import (
    Qwen3OmniMoeTalkerCodePredictorConfig,
    Qwen3OmniMoeTalkerConfig,
    Qwen3OmniMoeTalkerTextConfig,
)
from .base import Qwen3OmniMoePreTrainedModel, Qwen3OmniMoeThinkerTextPreTrainedModel
from .thinker import Qwen3OmniMoeThinkerTextModel


@dataclass
class Qwen3OmniMoeTalkerCodePredictorOutputWithPast(CausalLMOutputWithPast):
    generation_steps: int | None = None


@dataclass
class Qwen3OmniMoeTalkerOutputWithPast(MoeCausalLMOutputWithPast):
    generation_step: int | None = None


class Qwen3OmniMoeTalkerCodePredictorModel(Qwen3Model, Qwen3OmniMoePreTrainedModel):
    config_class = Qwen3OmniMoeTalkerCodePredictorConfig

    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    def __init__(self, config):
        super().__init__(config)
        del self.embed_tokens
        self.codec_embedding = nn.ModuleList(
            nn.Embedding(config.vocab_size, config.hidden_size) for _ in range(config.num_code_groups - 1)
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.codec_embedding


class Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration(Qwen3OmniMoePreTrainedModel, GenerationMixin):
    config_class = Qwen3OmniMoeTalkerCodePredictorConfig
    _tied_weights_keys = {}

    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3OmniMoeTalkerCodePredictorModel(config)
        self.lm_head = nn.ModuleList(
            nn.Linear(config.hidden_size, config.vocab_size, bias=False) for _ in range(config.num_code_groups - 1)
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.model.codec_embedding

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        generation_steps=None,
        **kwargs,
    ):
        if inputs_embeds is not None and inputs_embeds.size(1) > 1:
            generation_steps = inputs_embeds.size(1) - 2
        else:
            inputs_embeds = self.model.codec_embedding[generation_steps - 1](input_ids)
        output = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        logits = self.lm_head[generation_steps](output.last_hidden_state)
        loss = self.loss_function(logits, labels, self.config.vocab_size) if labels is not None else None
        return Qwen3OmniMoeTalkerCodePredictorOutputWithPast(
            loss=loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
            generation_steps=generation_steps + 1,
        )

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, **kwargs):
        result = super()._update_model_kwargs_for_generation(outputs, model_kwargs, **kwargs)
        result["generation_steps"] = outputs.generation_steps
        return result


class Qwen3OmniMoeTalkerResizeMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        text = config.text_config
        self.linear_fc1 = nn.Linear(config.thinker_hidden_size, text.intermediate_size)
        self.linear_fc2 = nn.Linear(text.intermediate_size, text.hidden_size)
        self.act_fn = ACT2FN[text.hidden_act]

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen3OmniMoeTalkerDecoderLayer(Qwen3VLMoeTextDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        if hasattr(self.mlp, "experts"):
            self.mlp = HybridMoE(config)


class Qwen3OmniMoeTalkerModel(Qwen3OmniMoeThinkerTextModel):
    config_class = Qwen3OmniMoeTalkerTextConfig
    layer_class = Qwen3OmniMoeTalkerDecoderLayer

    def __init__(self, config):
        super().__init__(config)
        self.codec_embedding = self.embed_tokens
        del self.embed_tokens

    def get_input_embeddings(self):
        return self.codec_embedding

    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        if inputs_embeds is None:
            inputs_embeds = self.codec_embedding(input_ids)
        return super().forward(inputs_embeds=inputs_embeds, **kwargs)


class Qwen3OmniMoeTalkerForConditionalGeneration(Qwen3OmniMoeThinkerTextPreTrainedModel, GenerationMixin):
    config_class = Qwen3OmniMoeTalkerConfig
    _tied_weights_keys = {}

    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3OmniMoeTalkerModel(config.text_config)
        self.text_projection = Qwen3OmniMoeTalkerResizeMLP(config)
        self.hidden_projection = Qwen3OmniMoeTalkerResizeMLP(config)
        self.codec_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.code_predictor = Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration(
            config.code_predictor_config
        )
        self.rope_deltas = None
        self.post_init()

    def get_input_embeddings(self):
        return self.model.codec_embedding

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_router_logits=None,
        residual_codes=None,
        generation_step=None,
        talker_input_ids=None,
        trailing_text_hidden=None,
        tts_pad_embed=None,
        use_audio_in_video=False,
        audio_feature_lengths=None,
        video_second_per_grid=None,
        image_grid_thw=None,
        video_grid_thw=None,
        **kwargs,
    ):
        prefill = inputs_embeds.size(1) > 1
        output = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            return_dict=True,
            **kwargs,
        )
        logits = self.codec_head(output.last_hidden_state)
        text = self.config.text_config
        loss = self.loss_function(logits, labels, text.vocab_size) if labels is not None else None
        aux = None
        if output.router_logits is not None:
            aux = load_balancing_loss_func(
                output.router_logits, text.num_experts, text.num_experts_per_tok, attention_mask
            )
            if loss is not None:
                loss = loss + text.router_aux_loss_coef * aux.to(loss.device)
        return Qwen3OmniMoeTalkerOutputWithPast(
            loss=loss,
            aux_loss=aux,
            logits=logits,
            cache=output.cache,
            hidden_states=(output.hidden_states, residual_codes),
            attentions=output.attentions,
            router_logits=output.router_logits,
            generation_step=0 if prefill else (generation_step or 0) + 1,
        )

    def _prepare_generation_config(self, generation_config, **kwargs):
        config, model_kwargs = super()._prepare_generation_config(generation_config, **kwargs)
        model_kwargs["sample_code_groups"] = config.do_sample
        return config, model_kwargs

    def prepare_inputs_for_generation(
        self,
        input_ids,
        cache=None,
        attention_mask=None,
        inputs_embeds=None,
        is_first_iteration=False,
        sample_code_groups=False,
        **kwargs,
    ):
        previous = kwargs.pop("hidden_states", None)
        prepared = super().prepare_inputs_for_generation(
            input_ids,
            cache=cache,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )
        if previous is not None:
            head_ids = prepared["input_ids"][:, -1:]
            head = self.model.codec_embedding(head_ids)
            seed = torch.cat((previous[0][-1][:, -1:], head), dim=1)
            codes = self.code_predictor.generate(
                inputs_embeds=seed,
                max_new_tokens=self.config.num_code_groups - 1,
                do_sample=sample_code_groups,
                **({"top_k": 50, "top_p": 0.8} if sample_code_groups else {}),
                output_hidden_states=True,
                return_dict_in_generate=True,
            ).sequences
            code_embeddings = [
                head,
                *(table(codes[:, i : i + 1]) for i, table in enumerate(self.code_predictor.model.codec_embedding)),
            ]
            step = prepared["generation_step"]
            text = prepared["trailing_text_hidden"]
            condition = text[:, step : step + 1] if step < text.size(1) else prepared["tts_pad_embed"]
            prepared["inputs_embeds"] = torch.stack(code_embeddings).sum(0) + condition
            prepared["residual_codes"] = torch.cat((head_ids, codes), dim=1)
        return prepared

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, **kwargs):
        updated = super()._update_model_kwargs_for_generation(outputs, model_kwargs, **kwargs)
        updated.update(hidden_states=outputs.hidden_states, generation_step=outputs.generation_step)
        return updated
