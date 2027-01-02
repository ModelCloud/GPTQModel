# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native packed Nemotron-Labs Diffusion text inference."""

import math

import torch

from .checkpoint import rename_checkpoint_prefixes
from .diffusion_dispatch import DiffusionDispatch
from .diffusion_traits import DiffusionTraits, Sampling
from .dispatch import ContinuousBatcher, _BatchCache, _Page, _Request
from .ministral3 import StandaloneMinistral3
from .model_config import _positive_int
from .outputs import DecoderOutput


_NAMES = (("encoder.", "model."), ("diffusion_head.", "lm_head."))


class _History(_BatchCache):
    def __init__(self, batch, pages, layers):
        super().__init__([_Request([], 0, frozenset()) for _ in range(batch)], pages, layers)

    def allocate(self, new_tokens):
        end = self.get_seq_length() + new_tokens
        count = (end + self.page_size - 1) // self.page_size
        for row in self.requests:
            row.pages.extend(_Page() for _ in range(count - len(row.pages)))
        return end

    def advance(self, end):
        for row in self.requests:
            row.position = end


class _DraftKV:
    def __init__(self, history):
        self.history = history

    def get_seq_length(self):
        return self.history.get_seq_length()

    def update(self, keys, values, layer):
        return self.history.preview(keys, values, layer)


def _next_id(logits, temperature):
    if temperature:
        return torch.multinomial((logits / temperature).softmax(-1), 1)
    return logits.argmax(-1, keepdim=True)


def _select_draft_tokens(logits, missing, scheduled, threshold, temperature):
    scores = logits
    if temperature:
        logits64 = logits.to(torch.float64)
        arrival = -torch.rand_like(logits64).log()
        scores = logits64.exp() / arrival.pow(temperature)
    proposals = scores.argmax(-1)
    confidence = logits.softmax(-1).gather(-1, proposals[..., None]).squeeze(-1)
    confidence = confidence.masked_fill(~missing, -torch.inf)
    chosen = torch.zeros_like(missing)
    counts = scheduled if threshold is None else missing.sum(-1)
    for chosen_row, conf, count in zip(chosen, confidence, counts, strict=True):
        values, positions = conf.topk(int(count))
        if threshold is not None and positions.numel():
            keep = values >= threshold
            keep[0] = True
            positions = positions[keep]
        chosen_row[positions] = True
    return proposals, chosen


class StandaloneNemotronLabsDiffusion(StandaloneMinistral3):
    diffusion_traits = DiffusionTraits(Sampling.BLOCK, incremental=True)

    family = "nemotron_labs_diffusion"
    auxiliary_files = ("linear_spec_lora/adapter_config.json", "linear_spec_lora/adapter_model.safetensors")
    diffusion_processor_inputs = frozenset()
    seed_causal_blocks = True
    count_block_commits = True
    truncate_at_eos = True

    def __init__(self, config):
        if config.get("sliding_window") is not None or (
            config.get("vision_config") is not None and not self.diffusion_processor_inputs
        ):
            raise ValueError("Nemotron-Labs Diffusion requires the full-attention text checkpoint")
        self.default_diffusion = config.get("dlm_paradigm", "bidirectional") != "autoregressive"
        self.block_size = _positive_int(config.get("block_size", 32), "block_size")
        self.mask_token_id = config.get("mask_token_id", 100)
        if type(self.mask_token_id) is not int or not 0 <= self.mask_token_id < config.get("vocab", 131072):
            raise ValueError("Nemotron-Labs Diffusion requires a valid mask_token_id")
        rope = {
            "rope_type": "default", "rope_theta": config.get("rope_theta", 1_000_000.0),
            **(config.get("rope_parameters") or config.get("rope_scaling") or {}),
        }
        super().__init__({
            **config, "attention_bias": False, "rope_parameters": rope,
        })
        self.config = self.config | config

    @staticmethod
    def normalize_checkpoint_index(index):
        return rename_checkpoint_prefixes(index, _NAMES, "Nemotron-Labs Diffusion")

    @staticmethod
    def checkpoint_export_key(name):
        for stored, runtime in _NAMES:
            if name.startswith(runtime):
                return stored + name[len(runtime):]
        return name

    @property
    def encoder(self):
        return self.text_backbone

    @property
    def diffusion_head(self):
        return self.lm_head

    def _new_cache(self, batch, page_size):
        return _History(batch, _positive_int(page_size, "page_size"), self.config["layers_hidden"])

    @staticmethod
    def _bidirectional_mask(values, key_length):
        return torch.ones((1, 1, 1, key_length), device=values.device, dtype=torch.bool)

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, use_cache=False,
        *, inputs_embeds=None, diffusion_lm=None, use_causal_mask=False,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        values = input_ids if input_ids is not None else inputs_embeds
        if not isinstance(values, torch.Tensor) or values.ndim != (2 if input_ids is not None else 3) or not values.size(1):
            raise ValueError("Input IDs or embeddings must include a nonempty batch and sequence")
        if cache is not None and (not isinstance(cache, _History) or len(cache.requests) != values.size(0)):
            raise ValueError("Nemotron-Labs Diffusion requires its own full-attention cache matching the batch")
        history = cache if cache is not None or not use_cache else self._new_cache(values.size(0), 16)
        causal = use_causal_mask or not (self.default_diffusion if diffusion_lm is None else diffusion_lm)
        prefix = history.get_seq_length() if history is not None else 0
        width = values.size(1)
        if attention_mask is None and not causal:
            attention_mask = self._bidirectional_mask(values, prefix + width)
        elif attention_mask is not None:
            if attention_mask.ndim == 2 and not causal:
                if attention_mask.shape != (values.size(0), prefix + width):
                    raise ValueError("The padding mask must cover the prompt and queries")
                attention_mask = attention_mask[:, None, None, :].bool()
            elif attention_mask.ndim == 4 and causal:
                keep = torch.ones((width, prefix + width), device=values.device, dtype=torch.bool).tril(prefix)
                if attention_mask.dtype == torch.bool:
                    attention_mask = attention_mask & keep
                else:
                    attention_mask = attention_mask.masked_fill(~keep, -torch.inf)
        active = history
        if history is not None:
            if use_cache:
                end = history.allocate(width)
            else:
                active = _DraftKV(history)
        result = super().forward(
            input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            position_ids=position_ids, cache=active,
        )
        if use_cache:
            history.advance(end)
        return DecoderOutput(result.logits, history if use_cache else None)

    def _decode_options(self, prompt, max_new_tokens, temperature, eos_token_id):
        if not isinstance(prompt, torch.Tensor) or prompt.ndim != 2 or not prompt.numel() or prompt.dtype not in (
            torch.int32, torch.int64,
        ):
            raise ValueError("Nemotron-Labs Diffusion requires a nonempty matrix of token IDs")
        _positive_int(max_new_tokens, "max_new_tokens")
        if prompt.size(1) + max_new_tokens > self.config["max_position_embeddings"]:
            raise ValueError("Nemotron-Labs Diffusion exceeds max_position_embeddings")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Nemotron-Labs Diffusion temperature must be finite and nonnegative")
        return self.config.get("eos_token_id") if eos_token_id is None else eos_token_id

    @staticmethod
    def _thinking_rows(generated, end_token):
        return ~(generated == end_token).any(-1)

    def _prefill(self, prompt, history, diffusion, capture_logits, prefix_index, prompt_key, processor_inputs):
        if processor_inputs:
            prefix_index = None
        key = diffusion, capture_logits, prompt_key
        if prefix_index is not None:
            matched, last_logits = prefix_index.restore(key, history)
            if matched:
                return last_logits
        logits = self(prompt, cache=history, use_cache=True, diffusion_lm=diffusion, **processor_inputs).logits
        last_logits = logits[:, -1] if capture_logits else None
        if prefix_index is not None:
            prefix_index.publish(key, history, last_logits)
        return last_logits

    def _processor_inputs(self, pixel_values, image_sizes):
        if pixel_values is None and image_sizes is None:
            return {}
        if not self.diffusion_processor_inputs or pixel_values is None or image_sizes is None:
            raise ValueError("Prepared vision input requires the VLM checkpoint, pixel_values and image_sizes")
        return {"pixel_values": pixel_values, "image_sizes": image_sizes}

    def _generate_blocks(
        self, prompt_ids=None, max_new_tokens=128, block_length=32, threshold=None, causal_context=True,
        temperature=0.0, eos_token_id=None, max_thinking_tokens=None, end_think_token_id=None,
        *, input_ids=None, inputs=None, attention_mask=None, page_size=16, eos_token_ids=None,
        prefix_index=None, prompt_key=None, pixel_values=None, image_sizes=None, steps=None, shift_logits=False,
    ):
        supplied = [item for item in (prompt_ids, input_ids, inputs) if item is not None]
        if len(supplied) != 1:
            raise ValueError("Specify exactly one of prompt_ids, input_ids or inputs")
        prompt = supplied[0]
        eos = self._decode_options(prompt, max_new_tokens, temperature, eos_token_id)
        eos = list(eos_token_ids) if eos_token_ids is not None else [] if eos is None else [eos]
        terminal_ids = torch.as_tensor(eos, dtype=prompt.dtype, device=prompt.device)
        if max_new_tokens % _positive_int(block_length, "block_length"):
            raise ValueError("max_new_tokens must be divisible by block_length")
        if steps is None:
            passes_per_block = block_length
        else:
            count = max_new_tokens // block_length
            passes_per_block, remainder = divmod(_positive_int(steps, "steps"), count)
            if remainder:
                raise ValueError("steps must be divisible by the number of generated blocks")
        if attention_mask is not None and (attention_mask.shape != prompt.shape or not attention_mask.bool().all()):
            raise ValueError("Diffusion generation requires unpadded prompts")
        history = self._new_cache(prompt.size(0), page_size)
        diffuse = causal_context or self.default_diffusion
        sample_seed = causal_context and self.seed_causal_blocks
        media = self._processor_inputs(pixel_values, image_sizes)
        last_logits = self._prefill(
            prompt, history, diffuse and not causal_context, sample_seed or shift_logits, prefix_index, prompt_key, media,
        )
        seed = _next_id(last_logits, temperature) if sample_seed else None
        context_logits = last_logits.clone() if shift_logits else None
        del last_logits
        output = prompt.new_empty(prompt.size(0), max_new_tokens)
        nfe = 0
        yield None
        for start in range(0, max_new_tokens, block_length):
            block = output[:, start : start + block_length]
            block.fill_(self.mask_token_id)
            if seed is not None:
                block[:, :1] = seed
            if end_think_token_id is not None and max_thinking_tokens is not None and start + block_length > max_thinking_tokens:
                rows = self._thinking_rows(output[:, :start], end_think_token_id)
                block[rows, max(0, max_thinking_tokens - start)] = end_think_token_id
            masked = block == self.mask_token_id
            total = masked.sum(-1)
            floor, extra = total.div(passes_per_block, rounding_mode="floor"), total.remainder(passes_per_block)
            for step in range(passes_per_block):
                missing = block == self.mask_token_id
                if not missing.any():
                    break
                logits = self(block, cache=history, diffusion_lm=diffuse).logits
                if shift_logits:
                    logits = torch.cat((context_logits[:, None], logits[:, :-1]), dim=1)
                proposed, accepted = _select_draft_tokens(logits, missing, floor + (step < extra), threshold, temperature)
                block[accepted] = proposed[accepted]
                nfe += 1
                yield None
                if eos:
                    terminal = torch.isin(block, terminal_ids)
                    before = ~terminal.cumsum(-1).bool()
                    # Only stop once every row is resolved: no masks before its
                    # first EOS (or anywhere, for rows that have not emitted EOS).
                    if not ((block == self.mask_token_id) & before).any():
                        break
            logits = self(block, cache=history, use_cache=True, diffusion_lm=diffuse and not causal_context).logits
            nfe += self.count_block_commits
            if sample_seed:
                seed = _next_id(logits[:, -1], temperature)
            if shift_logits:
                context_logits = logits[:, -1].clone()
            yield block
            if eos:
                visible = output[:, : start + block_length]
                terminal = torch.isin(visible, terminal_ids)
                if terminal.any(-1).all():
                    if self.truncate_at_eos:
                        length = terminal.long().argmax(-1).max().item() + 1
                        visible = visible[:, :length]
                    return torch.cat((prompt, visible), -1), nfe
        return torch.cat((prompt, output), -1), nfe

    @torch.inference_mode()
    def generate(self, prompt_ids=None, max_new_tokens=128, block_length=32, threshold=None, causal_context=True,
                 temperature=0.0, eos_token_id=None, max_thinking_tokens=None, end_think_token_id=None, *,
                 input_ids=None, inputs=None, attention_mask=None, pad_token_id=None, page_size=16,
                 pixel_values=None, image_sizes=None, steps=None, shift_logits=False):
        sampler = self._generate_blocks(
            prompt_ids, max_new_tokens, block_length, threshold, causal_context, temperature, eos_token_id,
            max_thinking_tokens, end_think_token_id, input_ids=input_ids, inputs=inputs,
            attention_mask=attention_mask, page_size=page_size, pixel_values=pixel_values, image_sizes=image_sizes,
            steps=steps, shift_logits=shift_logits,
        )
        while True:
            try:
                next(sampler)
            except StopIteration as done:
                return done.value

    @torch.inference_mode()
    def ar_generate(self, prompt_ids, max_new_tokens=128, temperature=0.0, eos_token_id=None,
                    max_thinking_tokens=None, end_think_token_id=None, *, page_size=16, pixel_values=None, image_sizes=None):
        eos = self._decode_options(prompt_ids, max_new_tokens, temperature, eos_token_id)
        history = self._new_cache(prompt_ids.size(0), page_size)
        result = prompt_ids.new_empty(prompt_ids.size(0), max_new_tokens)
        current = prompt_ids
        media = self._processor_inputs(pixel_values, image_sizes)
        finished = torch.zeros(prompt_ids.size(0), dtype=torch.bool, device=prompt_ids.device)
        pad_token_id = self.config.get("pad_token_id")
        if pad_token_id is None:
            pad_token_id = eos
        for step in range(max_new_tokens):
            logits = self(current, use_cache=True, cache=history, diffusion_lm=False, **media).logits
            media = {}
            current = _next_id(logits[:, -1], temperature)
            if eos is not None:
                current = torch.where(
                    finished[:, None], torch.full_like(current, pad_token_id), current
                )
            if end_think_token_id is not None and max_thinking_tokens is not None and step >= max_thinking_tokens:
                rows = self._thinking_rows(result[:, :step], end_think_token_id) & ~finished
                current[rows] = end_think_token_id
            result[:, step : step + 1] = current
            if eos is not None:
                finished |= (current == eos).squeeze(1)
                if finished.all():
                    break
        return torch.cat((prompt_ids, result[:, : step + 1]), -1), step + 1

    def continuous_dispatch(self, *, page_size=16, batching=None, max_prefix_pages=256, generation_kwargs=None):
        if self.training or self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Nemotron-Labs Diffusion dispatch requires an evaluation-mode CPU or CUDA model")
        return DiffusionDispatch(
            self, page_size=page_size, batching=batching, max_prefix_pages=max_prefix_pages,
            generation_kwargs=generation_kwargs,
        )

    def continuous_batcher(self, **kwargs):
        return ContinuousBatcher(self.continuous_dispatch(**kwargs))
