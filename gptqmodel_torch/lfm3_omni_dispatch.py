# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LFM3-Omni text and speech generation over the shared paged dispatcher."""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from operator import index

import torch

from .dispatch import ContinuousDispatch
from .llava import _ModalPrefill, _ModalRequest


@dataclass(frozen=True)
class OmniAudioFrame:
    """A speech slot and its codebook IDs in checkpoint order."""

    token_id: int
    codes: tuple[int, ...]
    is_eos: bool = False


@dataclass(frozen=True)
class _Choice:
    token_id: int
    event: int | OmniAudioFrame
    stop: bool = False


@dataclass(frozen=True)
class _SpeechOptions:
    seed: int | None = None
    temperature: float = 0.0
    top_k: int | None = None
    repetition_penalty: float = 1.0
    repetition_window: int = 64

    def __post_init__(self):
        if not isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("audio_temperature must be finite and nonnegative")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError("audio_top_k must be positive")
        if not isfinite(self.repetition_penalty) or self.repetition_penalty <= 0:
            raise ValueError("audio_repetition_penalty must be finite and positive")
        if self.repetition_window < 0:
            raise ValueError("audio_repetition_window must be nonnegative")


@dataclass
class _OmniContext(_ModalRequest):
    mode: str = "text"
    text_only: bool = True
    generator: torch.Generator | None = None
    speaking: bool = False
    text_done: bool = False
    slots: int = 0
    next_codes: torch.Tensor | None = None
    speech: _SpeechOptions = _SpeechOptions()
    history: deque | None = None


class _OmniPrefill(_ModalPrefill):
    context_class = _OmniContext

    def new_context(self, values):
        inputs = dict(values)
        mode, speech = inputs.pop("_omni_options", ("text", _SpeechOptions()))
        context = super().new_context(inputs)
        context.mode = mode
        context.text_only = mode == "text"
        context.speech = speech
        if speech.seed is not None or speech.temperature:
            context.generator = torch.Generator(device=self.model.device)
            if speech.seed is None:
                context.generator.seed()
            else:
                context.generator.manual_seed(speech.seed)
        if speech.repetition_penalty != 1.0 and speech.repetition_window:
            context.history = deque(maxlen=speech.repetition_window)
        return context

    def prepare_prompt(self, tokens, context):
        config = self.model.config
        audio_start = config["audio_start_token_id"]
        audio_out = config["audio_out_token_id"]
        mixed_start = config["mixed_start_token_id"]
        last = tokens[-1]
        mask = None
        if "attention_mask" in context.inputs:
            mask = torch.as_tensor(context.inputs["attention_mask"], device=self.model.device)
            if mask.shape != (1, len(tokens)):
                raise ValueError("The processor attention_mask must match the prompt")
            valid = mask.bool()
            falls = (valid[:, :-1] & ~valid[:, 1:]).any()
            if not ((mask == valid).all() & valid[0, -1] & ~falls):
                raise ValueError("Omni attention_mask must describe a contiguous left-padded prompt")
        if context.mode == "auto":
            if last == mixed_start:
                context.mode = "interleaved"
            elif last in (audio_start, audio_out):
                context.mode = "audio"
                codes = context.inputs.get("audio_out_codes")
                if last == audio_out and torch.is_tensor(codes) and codes.ndim == 2 and len(codes):
                    if config["audio_eos_code"] in codes[-1].tolist():
                        context.mode = "text"
            else:
                context.mode = "text"
        additions = {"audio": (audio_start, audio_out), "interleaved": (mixed_start,)}.get(context.mode)
        if additions is not None and last not in additions:
            marker = additions[0]
            tokens.append(marker)
            if "input_ids" in context.inputs:
                supplied = torch.as_tensor(context.inputs["input_ids"], device=self.model.device).reshape(1, -1)
                context.inputs["input_ids"] = torch.cat((supplied, supplied.new_full((1, 1), marker)), dim=1)
            if mask is not None:
                context.inputs["attention_mask"] = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
            if context.ready is not None:
                context.ready.record(torch.cuda.current_stream(self.model.device))
        context.slots = config["interleaved_n_text"]
        return tokens

    def continuation_inputs(self, context):
        codes, context.next_codes = context.next_codes, None
        return {} if codes is None else {"audio_out_codes": codes}

    def decode_step(self, input_ids, cache, context, values):
        mask = context.attention_mask
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)[:, -input_ids.size(1) :]
        return self.model(input_ids, attention_mask=mask, position_ids=positions, cache=cache, use_cache=True, **values)


class Lfm3OmniDispatch(ContinuousDispatch):
    """Interleave greedy text, media-conditioned text, and speech requests.

    Pass ``generation_mode="audio"``, ``"interleaved"`` or ``"auto"`` to opt in
    to speech. Text events carry integer token IDs and speech events carry
    ``OmniAudioFrame``. Terminal speech frames carry the normalized EOS codes
    and consume one generation slot. Text decoding can resume after that slot.
    """

    def __init__(self, model, **kwargs):
        if model.training:
            raise ValueError("Continuous dispatch requires evaluation mode")
        super().__init__(model._text_forward, **model._text_dispatch_settings(**kwargs))
        self.model = model
        self.conditional = _OmniPrefill(model)
        config = model.config
        self.placeholders = tuple(config[name] for name in (
            "audio_token_id", "audio_out_token_id", "image_token_id", "video_token_id",
        ))
        self.speech_markers = (config["audio_start_token_id"], config["mixed_start_token_id"])

    def submit(
        self, request_id, input_ids, *, max_new_tokens, eos_token_ids=(), processor_inputs=None,
        generation_mode="text", audio_seed=None, audio_temperature=0.0, audio_top_k=None,
        audio_repetition_penalty=1.0, audio_repetition_window=64,
    ):
        if generation_mode not in ("text", "audio", "interleaved", "auto"):
            raise ValueError("generation_mode must be text, audio, interleaved or auto")
        speech = _SpeechOptions(
            None if audio_seed is None else index(audio_seed), audio_temperature,
            None if audio_top_k is None else index(audio_top_k), audio_repetition_penalty,
            index(audio_repetition_window),
        )
        if generation_mode == "text" and speech != _SpeechOptions():
            raise ValueError("Audio sampling options require a speech-capable generation mode")
        tokens = tuple(map(index, input_ids))
        if processor_inputs is None and any(token in self.placeholders[:2] for token in tokens):
            raise ValueError("Omni speech placeholders require processor_inputs with speech features or codes")
        if processor_inputs is not None or generation_mode != "text":
            processor_inputs = dict(processor_inputs or {})
            processor_inputs["_omni_options"] = (generation_mode, speech)
        eos = (*eos_token_ids, self.model.config["text_end_token_id"])
        return super().submit(request_id, tokens, max_new_tokens=max_new_tokens, eos_token_ids=eos,
                              processor_inputs=processor_inputs)

    def _text_choices(self, logits):
        return self._select_text(logits, text_only=True).tolist()

    def _select_text(self, logits, *, text_only):
        suppressed = self.placeholders + self.speech_markers if text_only else self.placeholders
        logits[..., list(suppressed)] = -torch.inf
        return logits.argmax(-1)

    def _conditioned_choices(self, request, ids, mask, cache):
        context = request.context
        output = self.conditional.forward_step(
            input_ids=ids, attention_mask=mask, cache=cache, context=context, position=request.position,
        )
        interleaved = context.mode == "interleaved"
        speech = context.mode == "audio" or (interleaved and context.speaking)
        if speech:
            choice = self._speech_choice(context, output.last_hidden_state[0, -1])
        else:
            token = int(self._select_text(output.logits[0, -1], text_only=context.text_only))
            choice = self._text_choice(request, token, interleaved)
        if interleaved and context.mode == "interleaved" and not context.text_done:
            context.slots -= 1
            if context.slots == 0:
                context.speaking = not context.speaking
                config = self.model.config
                context.slots = config["interleaved_n_audio"] if context.speaking else config["interleaved_n_text"]
        return [choice]

    def _text_choice(self, request, token, interleaved):
        context = request.context
        if interleaved and token == self.model.config["text_end_token_id"]:
            context.text_done, context.speaking = True, True
            return _Choice(token, token)
        if token in request.eos:
            return _Choice(token, token, stop=True)
        if not interleaved:
            if token == self.speech_markers[0]:
                context.mode = "audio"
            elif token == self.speech_markers[1]:
                context.mode = "interleaved"
                context.slots = self.model.config["interleaved_n_text"]
                context.speaking, context.text_done = False, False
        return _Choice(token, token)

    def _speech_choice(self, context, hidden):
        speech = context.speech
        history = torch.stack(tuple(context.history)) if context.history else None
        codes = self.model.sample_audio_frame(
            hidden, generator=context.generator, temperature=speech.temperature, top_k=speech.top_k,
            repetition_penalty=speech.repetition_penalty, history=history,
        )
        values = tuple(codes.tolist())
        eos_code = self.model.config["audio_eos_code"]
        is_eos = eos_code in values
        if is_eos:
            context.mode = "text"
            codes = torch.full_like(codes, eos_code)
            values = (eos_code,) * len(values)
        elif context.history is not None:
            context.history.append(codes)
        context.next_codes = codes[None]
        token = self.model.config["audio_out_token_id"]
        return _Choice(token, OmniAudioFrame(token, values, is_eos))

    def _unpack_choice(self, request, choice):
        if isinstance(choice, _Choice):
            return choice.token_id, choice.event, choice.stop
        return super()._unpack_choice(request, choice)
