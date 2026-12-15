# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned decision-model helpers used by the JEV port.

Adapted from ``transformers.decision`` (Apache-2.0). Decision models answer a
question in a single forward pass by reading an answer at a known position of
the prompt.
"""

from __future__ import annotations

import functools
import json
import string
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

import pcre
import torch
from huggingface_hub.dataclasses import strict
from huggingface_hub.errors import StrictDataclassError

from .chat_templates import _get_template_variables, compile_jinja_template
from .configuration import PreTrainedConfig
from .image_utils import load_image
from .tokenization import AddedToken


MARK, SPLIT = "<|mark|>", "<|split|>"
DECISION_CONFIG_NAME, DECISION_TEMPLATE_NAME = "decision.json", "decision_template.jinja"

Content = str | dict | list


@strict
@dataclass
class DecisionConfig:
    """Settings of a decision model, saved as ``decision.json``."""

    labels: dict[str, list[str]] = field(default_factory=dict)
    temperature: dict[str, float | int] = field(default_factory=dict)
    chat_template: str | None = None
    noul_options: list[str] = field(default_factory=lambda: ["true", "false"])
    sanitize_control_tokens: bool = True
    adapter: str | None = None

    def validate_noul_options(self):
        if sorted(self.noul_options) != ["false", "true"]:
            raise ValueError(f"noul_options must order 'true' and 'false', got {self.noul_options!r}.")

    def get_logits_processor(self, question_type: str):
        from .generation import LogitsProcessorList, TemperatureLogitsWarper

        return LogitsProcessorList([TemperatureLogitsWarper(float(self.temperature.get(question_type, 1.0)))])

    @property
    def logits_processors(self) -> dict:
        if "_logits_processors" not in self.__dict__:
            self._logits_processors = {kind: self.get_logits_processor(kind) for kind in Question.questions_types}
        return self._logits_processors

    def prepare_inputs(self, request, processor) -> list[tuple[dict, list]]:
        return prepare_inputs(self, request, processor)

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> DecisionConfig:
        config = {} if path is None else json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{key: value for key, value in config.items() if key in {f.name for f in fields(cls)}})

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str | Path, config_name: str = DECISION_CONFIG_NAME, **kwargs
    ) -> DecisionConfig:
        if not pretrained_model_name_or_path:
            return cls()
        from gptqmodel.utils.hub import cached_file

        kwargs["_raise_exceptions_for_missing_entries"] = False
        config = cls.from_file(cached_file(pretrained_model_name_or_path, config_name, **kwargs))
        if (template := cached_file(pretrained_model_name_or_path, DECISION_TEMPLATE_NAME, **kwargs)) is not None:
            config.chat_template = Path(template).read_text(encoding="utf-8")
        return config

    def save_pretrained(self, save_directory: str | Path):
        path, config = Path(save_directory), asdict(self)
        path.mkdir(parents=True, exist_ok=True)
        if (template := config.pop("chat_template")) is not None:
            (path / DECISION_TEMPLATE_NAME).write_text(template, encoding="utf-8")
        (path / DECISION_CONFIG_NAME).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


@strict
@dataclass
class NoulQuestion:
    type: Literal["noul"] = "noul"
    instructions: Content | None = None
    criteria: dict[Literal["true", "false"], Content | None] | None = None


@strict
@dataclass
class ChoiceQuestion:
    criteria: dict[str, Content | None]
    type: Literal["choice"] = "choice"
    instructions: Content | None = None


@strict
@dataclass
class ScoreQuestion:
    criteria: list[Content]
    type: Literal["score"] = "score"
    instructions: Content | None = None


DECISION_PROMPT = """
{%- macro text(x) %}{{ "" if x is none else x if x is string else x|tojson }}{% endmacro -%}
{%- set ns = namespace(lines=[text(question.instructions)]) -%}
{%- for option in question.options -%}
    {%- set label, answer = question.labels[loop.index0], text(question.descriptions[loop.index0]) -%}
    {%- if question.type == "noul" -%}
        {%- set answer = answer or (option if question.labels != ["Yes", "No"] else "") -%}
        {%- set ns.lines = ns.lines + ([label ~ ": " ~ answer] if answer else []) -%}
    {%- else -%}
        {%- set answer = (option ~ ": " ~ answer if answer else option) if question.type == "choice" else answer -%}
        {%- set ns.lines = ns.lines + [label ~ ". " ~ answer] -%}
    {%- endif -%}
{%- endfor -%}
{{- text(state) ~ "\\n\\n" ~ ns.lines|select|join("\\n") ~ "\\n" -}}
{%- if question.type == "noul" -%}
    {{- "Answer " ~ question.labels[0] ~ " or " ~ question.labels[1] ~ " only." -}}
{%- else -%}
    {%- set kind = "letter" if question.labels == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: question.labels|length]|list else "label" -%}
    {{- "Answer with the " ~ kind ~ " of the " ~ ("option" if question.type == "choice" else "level") -}}
    {{- " that fits best (" ~ question.labels[0] ~ " to " ~ question.labels[-1] ~ ") only." -}}
{%- endif -%}
"""


@dataclass
class Question:
    """One System One question, with its options in template order."""

    name: str
    type: Literal["noul", "choice", "score"]
    instructions: Any
    options: list[str]
    labels: list[str]
    descriptions: list[Any]
    questions_schemes = {"noul": NoulQuestion, "choice": ChoiceQuestion, "score": ScoreQuestion}
    questions_types = tuple(questions_schemes)

    @classmethod
    def from_request(cls, name: str, question: dict[str, Any], config: DecisionConfig) -> Question:
        kind = question.get("type") if isinstance(question, dict) else None
        if kind not in cls.questions_schemes:
            got = kind if isinstance(question, dict) else question
            raise ValueError(
                f"Question {name!r}: `type` must be one of {', '.join(cls.questions_types)}, got {got!r}."
            )

        schema = cls.questions_schemes[kind]
        try:
            question = asdict(schema(**question))
        except (TypeError, StrictDataclassError) as error:
            raise ValueError(f"Question {name!r}: {error} (a {kind} question looks like {schema.__doc__})") from error

        criteria = question["criteria"]
        if kind != "noul" and not criteria:
            raise ValueError(f"Question {name!r}: a {kind} question needs `criteria` with its options.")
        if kind == "noul":
            criteria = {option: (criteria or {}).get(option) for option in config.noul_options}
        elif kind == "score":
            criteria = {str(index): level for index, level in enumerate(criteria)}

        labels = config.labels.get(kind) or (["Yes", "No"] if kind == "noul" else list(string.ascii_uppercase))
        if len(labels) < len(criteria):
            raise ValueError(
                f"Question {name!r}: this model reads at most {len(labels)} options for a {kind} question, got "
                f"{len(criteria)} (`labels.{kind}` in its decision config)."
            )
        options, descriptions = list(criteria), list(criteria.values())
        return cls(name, kind, question.get("instructions"), options, labels[: len(options)], descriptions)

    def answer(self, probabilities: list[float]) -> dict[str, Any]:
        """The System One answer, from the probabilities of the options."""
        by_option, n_options = dict(zip(self.options, probabilities)), len(probabilities)
        if self.type == "noul":
            return {"type": "noul", "noul": by_option["true"]}

        best = max(by_option, key=by_option.get)
        if self.type == "choice":
            confidence = 1.0 if n_options == 1 else max(0.0, (by_option[best] - 1 / n_options) / (1 - 1 / n_options))
            return {"type": "choice", "choice": best, "confidence": confidence, "probabilities": by_option}

        distance = sum(probability * abs(level - int(best)) for level, probability in enumerate(probabilities))
        uniform_distance = sum(abs(level - (n_options - 1) / 2) for level in range(n_options)) / n_options
        confidence = 1.0 if n_options == 1 else max(0.0, 1 - distance / uniform_distance)
        score = sum(level * probability for level, probability in enumerate(probabilities))
        return {
            "type": "score",
            "score": score,
            "legend": dict(zip(self.options, self.descriptions)),
            "confidence": confidence,
            "probabilities": by_option,
        }


def label_token_ids(tokenizer, labels: tuple[str, ...]) -> list[int]:
    ids = tokenizer(list(labels), add_special_tokens=False)["input_ids"]
    label_ids = [token_ids[0] for token_ids in ids if len(token_ids) == 1 and token_ids[0] != tokenizer.unk_token_id]
    if len(set(label_ids)) != len(ids):
        raise ValueError(f"The labels {list(labels)} are not distinct single tokens for this model.")
    return label_ids


def parse_questions(questions: dict[str, Any], config: DecisionConfig) -> list[Question]:
    if not isinstance(questions, dict) or not questions:
        raise ValueError(f"`questions` maps names to questions, with at least one question; got {questions!r}.")
    parsed, errors = [], []
    for name, question in questions.items():
        try:
            parsed.append(Question.from_request(name, question, config))
        except ValueError as error:
            errors.append(str(error))
    if errors:
        raise ValueError("\n".join(errors))
    return parsed


def _split_at_placeholders(text: str, assets: dict[str, Any], load) -> list[dict[str, Any]]:
    if not assets:
        return [{"type": "text", "text": text}]
    pattern = pcre.compile("|".join(pcre.escape(name) for name in sorted(assets, key=len, reverse=True)))
    content, last = [], 0
    for match in pattern.finditer(text):
        content += [{"type": "text", "text": text[last : match.start()]}, {"type": "image", "image": load(match[0])}]
        last = match.end()
    content.append({"type": "text", "text": text[last:]})
    return [block for block in content if block.get("text") != ""]


def _insert_images(template_inputs: dict[str, Any], assets: dict[str, Any], load) -> tuple[dict[str, Any], list]:
    images = []

    def insert(value):
        if isinstance(value, dict):
            return {key: insert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [insert(item) for item in value]
        if isinstance(value, str):
            parts = _split_at_placeholders(value, assets, load)
            found = [part["image"] for part in parts if part["type"] == "image"]
            images.extend(found)
            return parts if found else value
        return value

    return insert(template_inputs), images


def read_marks(inputs: dict[str, Any], sentinel_ids: list[int]) -> tuple[dict[str, Any], Any]:
    mark, split = sentinel_ids
    input_ids = inputs["input_ids"][0]
    keep = (input_ids != mark) & (input_ids != split)
    marks = keep.cumsum(0)[input_ids == mark]
    inputs = {
        key: value[:, keep] if torch.is_tensor(value) and value.shape[-1:] == input_ids.shape else value
        for key, value in inputs.items()
        if key != "attention_mask"
    }
    return inputs, marks if len(marks) else keep.sum(0, keepdim=True)


def prepare_inputs(
    config: DecisionConfig, request: dict[str, Any] | str, processor
) -> list[tuple[dict[str, Any], list[Question]]]:
    tokenizer = getattr(processor, "tokenizer", processor)
    if MARK not in tokenizer.get_vocab():
        tokenizer.add_tokens([AddedToken(token, special=True, normalized=False) for token in (MARK, SPLIT)])
    sentinel_ids = tokenizer.convert_tokens_to_ids([MARK, SPLIT])

    if isinstance(request, str):
        request = json.loads(request)
    if not isinstance(request, dict) or "questions" not in request or "state" not in request:
        raise ValueError('A request is {"state": ..., "questions": {name: question, ...}}, as a dict or its JSON.')
    if not config.sanitize_control_tokens:
        assets = request.get("assets")
        request = {key: value for key, value in request.items() if key != "assets"}
        request = json.loads(json.dumps(request, ensure_ascii=False).replace(MARK, "").replace(SPLIT, ""))
        request["assets"] = assets
    questions, state, assets = parse_questions(request["questions"], config), request["state"], request.get("assets")
    has_images = getattr(processor, "image_processor", None) is not None
    if assets and not has_images:
        raise ValueError("Images need a model whose processor handles them.")

    template_input_names = _get_template_variables(config.chat_template or DECISION_PROMPT)
    chat_kwargs = {"enable_thinking": False}
    if has_images and "enable_thinking" not in _get_template_variables(processor.chat_template):
        chat_kwargs = {}
    load = functools.cache(lambda name: load_image(a["data_base64"] if isinstance(a := assets[name], dict) else a))
    prompts = []
    groups = [questions] if "questions" in template_input_names else [[question] for question in questions]
    for group in groups:
        kwargs = {"add_generation_prompt": True, "sanitize_control_tokens": config.sanitize_control_tokens}
        if config.chat_template is None:
            text = compile_jinja_template(DECISION_PROMPT).render(state=state, question=group[0])
            content = _split_at_placeholders(text, assets, load) if has_images else text
        else:
            template_inputs = {"state": state, "question": asdict(group[0]), "questions": [asdict(q) for q in group]}
            template_inputs = {name: value for name, value in template_inputs.items() if name in template_input_names}
            if assets:
                template_inputs, images = _insert_images(template_inputs, assets, load)
                kwargs["processor_kwargs"] = {"images": images} if images else {}
            content = ""
            kwargs |= {"chat_template": config.chat_template, **template_inputs}
        conversation = [{"role": "user", "content": content}]
        inputs = processor.apply_chat_template(
            conversation, **chat_kwargs, **kwargs, tokenize=True, return_dict=True, return_tensors="pt"
        )
        inputs, marks = read_marks(dict(inputs), sentinel_ids)
        prompts.append(({**inputs, "marks": marks}, group))
    return prompts


def process_scores(decision_config, input_ids, marks, questions, scores) -> list[torch.Tensor]:
    """The logits processors of the decision config on the option scores of each question of a prompt."""
    tail = input_ids[0, int(marks[-1]) :]
    return [decision_config.logits_processors[q.type](tail, s.float()) for q, s in zip(questions, scores)]


def _hub_kwargs(kwargs: dict) -> dict:
    return {key: kwargs[key] for key in ("cache_dir", "local_files_only", "revision", "token") if key in kwargs}


class DecisionMixin:
    """The ``decide`` of the ``XxxForDecision`` models, with their ``decision_config``."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, config=None, decision_config=None, **kwargs):
        if not isinstance(config, cls.config_class):
            head_config, decision_config = cls.checkpoint_config(pretrained_model_name_or_path, **kwargs)
            if head_config is None and config is not None:
                raise ValueError(f"{pretrained_model_name_or_path} has no {cls.__name__} head next to its weights.")
            config = head_config or config
        model = super().from_pretrained(pretrained_model_name_or_path, *args, config=config, **kwargs)
        if decision_config is None:
            decision_config = DecisionConfig.from_pretrained(pretrained_model_name_or_path, **_hub_kwargs(kwargs))
        model.decision_config = decision_config
        return model

    @classmethod
    def checkpoint_config(
        cls, pretrained_model_name_or_path, **kwargs
    ) -> tuple[PreTrainedConfig, DecisionConfig] | tuple[None, None]:
        from gptqmodel.utils.hub import cached_file

        hub_kwargs = _hub_kwargs(kwargs)
        head_configs = {}
        for filename in cls.config_class.extra_config_files:
            path = cached_file(
                pretrained_model_name_or_path, filename, _raise_exceptions_for_missing_entries=False, **hub_kwargs
            )
            if path is not None:
                head_configs[Path(filename).stem] = json.loads(Path(path).read_text(encoding="utf-8"))
        if not head_configs:
            return None, None
        text_config, _ = PreTrainedConfig.get_config_dict(pretrained_model_name_or_path, **hub_kwargs)
        decision_config = cls.config_class.decision_config(head_configs, text_config)
        if decision_config is None or text_config.get("model_type") == cls.config_class.model_type:
            return None, None
        return cls.config_class(text_config=text_config, **head_configs), decision_config

    def post_init(self):
        super().post_init()
        self.decision_config = DecisionConfig()

    def save_pretrained(self, save_directory, *args, **kwargs):
        super().save_pretrained(save_directory, *args, **kwargs)
        if kwargs.get("is_main_process", True):
            self.decision_config.save_pretrained(save_directory)

    @torch.no_grad()
    def decide(
        self,
        input_ids: torch.LongTensor,
        marks: torch.LongTensor,
        decision_questions: list[Question],
        decision_config: DecisionConfig | None = None,
        **kwargs,
    ) -> list[torch.Tensor]:
        decision_config = decision_config or self.decision_config
        kwargs["return_dict"] = True
        inputs = {"input_ids": input_ids, **kwargs}
        num_options = torch.tensor([[len(question.options) for question in decision_questions]])
        question_types = [Question.questions_types.index(question.type) for question in decision_questions]
        scores = self(
            marks=marks[None].to(self.device),
            num_options=num_options.to(self.device),
            question_type_ids=torch.tensor([question_types], device=self.device),
            **{key: value.to(self.device) if isinstance(value, torch.Tensor) else value for key, value in inputs.items()},
        ).logits
        return process_scores(
            decision_config, inputs["input_ids"], marks, decision_questions, scores.split(num_options[0].tolist())
        )


__all__ = [
    "DECISION_PROMPT",
    "DecisionConfig",
    "DecisionMixin",
    "Question",
    "label_token_ids",
    "parse_questions",
    "prepare_inputs",
    "read_marks",
]
