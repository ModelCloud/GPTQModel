# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Deterministic GSM8K evaluation for native-format Tenstorrent checkpoints.

Five-shot prompting, greedy decoding, and strict answer extraction from the
``#### N`` marker, so a score is reproducible rather than sampled. The primary
metric is exact match on the marked final numeric answer -- the standard GSM8K
``strict-match`` metric. For continuity with earlier runs the flexible metric
(last number in the text, marker or not) is also reported separately; it never
contributes to ``accuracy``.

Usage::

    python scripts/gsm8k_eval.py <model-id-or-path> [limit] [--native CHECKPOINT]

``--chat-template`` wraps each prompt as a single user turn. Only instruction
tuned tokenizers have a template; base models (for example the non-Instruct
Llama-3.2-1B) do not, and the run reports that rather than silently ignoring it.

``--native`` loads a ``tt-blockfloat`` checkpoint produced by
:func:`gptqmodel.utils.tt_blockfloat_quant.save_blockfloat_checkpoint`, so the
same harness scores the dense and the quantized model on identical prompts.

This module is importable: :func:`build_prompt`, :func:`extract`, :func:`gold`
and :func:`run_eval` are used directly by the test suite.
"""

from __future__ import annotations

import json
import os
import sys
import time

import pcre


NUM = pcre.compile(r"-?\$?\d[\d,]*\.?\d*")
MARKER = pcre.compile(r"####\s*(-?\$?\d[\d,]*\.?\d*)")


def load_rows(path: str | None = None) -> list:
    """Read the GSM8K test split as JSONL.

    Defaults to ``$GSM8K_TEST_JSONL`` or ``gsm8k_test.jsonl`` beside the CWD.
    """

    path = path or os.environ.get("GSM8K_TEST_JSONL", "gsm8k_test.jsonl")
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def gold(answer: str) -> str:
    """Extract the reference numeric answer from a GSM8K answer field."""

    return answer.split("####")[-1].strip().replace(",", "")


def build_prompt(rows: list, index: int, tok, *, shots: list | None = None) -> str:
    """Build a five-shot prompt whose last line asks the question under test.

    Deterministic: the shots are always the five rows immediately preceding
    ``index``, so every run scores the same prompt. Pass ``shots`` to use a fixed
    set of exemplars instead -- the usual choice when the evaluation split is
    disjoint from the split the shots come from.
    """

    parts = []
    exemplars = shots if shots is not None else rows[max(0, index - 5):index]
    for row in exemplars:
        parts.append(f"Question: {row['question']}\nAnswer: {row['answer']}\n\n")
    parts.append(f"Question: {rows[index]['question']}\nAnswer:")
    return "".join(parts)


def apply_chat_template_to_prompt(tok, prompt: str, *, enabled: bool) -> tuple[str, bool]:
    """Wrap a prompt as a single user turn when the tokenizer has a template.

    Returns ``(rendered, applied)``. The ``applied`` flag matters: the existing
    harness in ``tests/eval.py`` silently returns the raw prompt when a tokenizer
    has no template, which makes a mis-specified run look identical to a
    correctly templated one. This reports the truth so a caller can assert it.
    """

    if not enabled:
        return prompt, False
    template = getattr(tok, "chat_template", None)
    if not template or not hasattr(tok, "apply_chat_template"):
        return prompt, False
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not isinstance(rendered, str) or not rendered.strip():
        return prompt, False
    return rendered, True


def read_checkpoint_source_model(checkpoint_dir: str) -> str | None:
    """Return the model id a native checkpoint was quantized from, if recorded.

    Reading only ``blockfloat.json`` keeps this cheap; the payload can be hundreds
    of megabytes and this is a provenance check, not a load.
    """

    path = os.path.join(checkpoint_dir, "blockfloat.json")
    try:
        with open(path) as handle:
            meta = json.load(handle)
    except (OSError, ValueError):
        return None
    source = meta.get("source_model")
    return source if isinstance(source, str) else None


def extract(text: str) -> str | None:
    """Pull a predicted numeric answer out of generated text (flexible).

    The answer is the *last* ``#### N`` marker, not the first. Models slip and emit
    a marker mid-reasoning -- observed: ``#### 16 x 3 = $<<16*3=48>>48 ... #### 26``
    -- and scoring the first one measures the slip instead of the answer.

    When no marker is present this falls back to the last number in the text.
    That fallback is the historical ``flexible-extract`` metric; use
    :func:`strict_extract` for the documented ``strict-match`` metric.
    """

    markers = MARKER.findall(text)
    if markers:
        return markers[-1].replace(",", "").replace("$", "").rstrip(".")
    found = NUM.findall(text)
    if not found:
        return None
    return found[-1].replace(",", "").replace("$", "").rstrip(".")


def strict_extract(text: str) -> str | None:
    """Return the last ``#### N`` marker, or ``None`` when there is no marker.

    This is the documented GSM8K ``strict-match`` contract: an unmarked guess is
    not an answer, even when its final number happens to match the reference
    (#7880).
    """

    markers = MARKER.findall(text)
    if not markers:
        return None
    return markers[-1].replace(",", "").replace("$", "").rstrip(".")


def run_eval(
    model_id: str,
    limit: int = 200,
    *,
    native: str | None = None,
    max_new_tokens: int = 256,
    max_prompt_tokens: int = 4096,
    rows_path: str | None = None,
    shots_path: str | None = None,
    verbose: bool = True,
    chat_template: bool = False,
) -> dict:
    """Score ``model_id`` on GSM8K and return ``{"accuracy", "n", "correct", ...}``.

    ``accuracy``/``correct`` are the strict ``#### N`` marker metric described in
    the module docstring. ``flexible_accuracy``/``flexible_correct`` report the
    historical last-number fallback alongside it for comparison (#7880).

    A prompt longer than ``max_prompt_tokens`` is truncated from the *front*:
    the demonstrations go, the question under test and its ``Answer:`` prefix
    stay. The count of truncated prompts is returned and warned about, so a run
    cannot silently score a prompt whose question was cut away (#5403).
    """

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.environ.setdefault("USE_TORCH_XLA", "0")

    import torch

    from gptqmodel import DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel_torch.tokenization._framework import load_tokenizer

    tok = load_tokenizer(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = GPTQModel.load(model_id, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig.from_compute(torch.float32)).model

    restored = 0
    checkpoint_source = None
    if native:
        from gptqmodel.utils.tt_blockfloat_quant import load_blockfloat_into_model

        # Weights and tokenizer must come from the same model. A checkpoint scored
        # against a different tokenizer is a silent mis-measurement, so say so
        # before spending an hour generating.
        checkpoint_source = read_checkpoint_source_model(native)
        if checkpoint_source and checkpoint_source != model_id:
            print(
                f"[E] WARNING: {native} was quantized from {checkpoint_source!r} but "
                f"is being scored with {model_id!r}; weights and tokenizer differ.",
                flush=True,
            )
        restored = len(load_blockfloat_into_model(model, src=native))
        if verbose:
            print(f"[E] loaded {restored} layers from {native}", flush=True)
    model.eval()

    # A chat template only makes sense for an instruction-tuned tokenizer; base
    # models have none. Record whether it was actually applied so a run cannot
    # silently claim to be templated when it is not.
    templated = bool(getattr(tok, "chat_template", None))
    if chat_template and not templated:
        print(
            f"[E] WARNING: --chat-template requested but {model_id} has no chat "
            "template; prompts are sent untemplated.",
            flush=True,
        )

    rows = load_rows(rows_path)
    shots = load_rows(shots_path)[:5] if shots_path else None
    n = min(limit, len(rows))
    correct = 0
    flexible_correct = 0
    truncated = 0
    started = time.time()
    with torch.no_grad():
        for i in range(n):
            prompt = build_prompt(rows, i, tok, shots=shots)
            prompt, _applied = apply_chat_template_to_prompt(
                tok, prompt, enabled=chat_template
            )
            # transformers truncates on the right by default, which removes the
            # question under test from a few-shot prompt and grades the model on
            # demonstrations alone (#5403). Keep the tail instead, and keep a
            # leading BOS when the tokenizer has one.
            ids = tok(prompt, return_tensors="pt", truncation=False).input_ids
            if ids.shape[1] > max_prompt_tokens:
                keep = max(1, int(max_prompt_tokens))
                head = 0
                bos = getattr(tok, "bos_token_id", None)
                if keep > 1 and bos is not None and int(ids[0, 0]) == int(bos):
                    head = 1
                ids = torch.cat([ids[:, :head], ids[:, -(keep - head):]], dim=1)
                truncated += 1
            out = model.generate(
                ids, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
            reference = gold(rows[i]["answer"])
            predicted = strict_extract(text)
            if predicted is not None and predicted == reference:
                correct += 1
            flexible = extract(text)
            if flexible is not None and flexible == reference:
                flexible_correct += 1
            if verbose and (i + 1) % 25 == 0:
                print(
                    f"[E] {i+1}/{n} acc={correct/(i+1):.3f} "
                    f"({time.time()-started:.0f}s)",
                    flush=True,
                )

    accuracy = correct / n if n else 0.0
    flexible_accuracy = flexible_correct / n if n else 0.0
    if truncated:
        print(
            f"[E] WARNING: truncated {truncated}/{n} prompt(s) from the front to fit "
            f"--max-prompt-tokens={max_prompt_tokens}; the question under test is kept.",
            flush=True,
        )
    result = {
        "model": model_id,
        "native": native,
        "restored_layers": restored,
        "n": n,
        "correct": correct,
        "accuracy": accuracy,
        "metric": "strict-match",
        "flexible_correct": flexible_correct,
        "flexible_accuracy": flexible_accuracy,
        "truncated_prompts": truncated,
        "max_prompt_tokens": max_prompt_tokens,
        "seconds": round(time.time() - started, 1),
        "chat_template": chat_template,
        "tokenizer_has_template": templated,
        "checkpoint_source_model": checkpoint_source,
        "rows_path": rows_path or os.environ.get("GSM8K_TEST_JSONL", "gsm8k_test.jsonl"),
        "shots_path": shots_path,
    }
    if verbose:
        print(f"[E] RESULT {result}", flush=True)
    return result


def main(argv: list) -> int:
    if not argv:
        print(__doc__)
        return 2
    model_id = argv[0]
    limit = 200
    native = None
    rest = argv[1:]
    if rest and not rest[0].startswith("--"):
        limit = int(rest[0])
    if "--native" in argv:
        native = argv[argv.index("--native") + 1]
    rows_path = argv[argv.index("--rows") + 1] if "--rows" in argv else None
    shots_path = argv[argv.index("--shots") + 1] if "--shots" in argv else None
    max_prompt_tokens = (
        int(argv[argv.index("--max-prompt-tokens") + 1])
        if "--max-prompt-tokens" in argv
        else 4096
    )
    run_eval(
        model_id,
        limit,
        native=native,
        rows_path=rows_path,
        shots_path=shots_path,
        max_prompt_tokens=max_prompt_tokens,
        chat_template="--chat-template" in argv,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
