# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Score a fixed text sample and time batch-one cached decode for one engram width."""

import argparse
import json
import math
import statistics
import time

import torch
from torch.nn import functional as F

from gptqmodel import DtypeConfig, EngramConfig, GPTQModel, PlacementConfig


TEXTS = (
    "The Moon orbits Earth roughly once every twenty-seven days. From the ground we see different portions "
    "of its sunlit half as it moves along its orbit.",
    "After the storm passed, the librarian unlocked the front door and carried the returned books inside. "
    "She set the damp ones near the window to dry.",
    "A binary search repeatedly halves a sorted list. If the middle value is smaller than the target, "
    "the next comparison takes place in the upper half.",
    "Le train a quitté la gare à huit heures. Les voyageurs regardaient les champs défiler derrière la vitre.",
    "水在标准大气压下加热到一百摄氏度时会沸腾。温度降低后，水蒸气可以凝结成液态水。",
)


@torch.inference_mode()
def benchmark(checkpoint, bits, device, decode_steps):
    wrapper = GPTQModel.load(checkpoint, placement=PlacementConfig(device=device), dtypes=DtypeConfig.from_compute(torch.bfloat16),
                             engram=EngramConfig(bits=bits) if bits else None)
    model = wrapper.model.eval()
    tokenizer = wrapper.tokenizer
    nll = 0.0
    predictions = []
    elapsed = []
    samples = []
    for text in TEXTS:
        ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
        if ids.size(1) < 2:
            raise ValueError("benchmark passages require at least two tokens each")
        mask = torch.ones_like(ids)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1].float()
        nll += F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(), reduction="sum").item()
        predictions.extend(logits.argmax(-1).flatten().tolist())
    prompt = tokenizer("The capital of France is", return_tensors="pt").input_ids.to(device)
    for rep in range(4):
        mask = torch.ones_like(prompt)
        output = model(input_ids=prompt, attention_mask=mask, use_cache=True)
        current = output.logits[:, -1].argmax(-1, keepdim=True)
        tokens = [current]
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(decode_steps):
            mask = torch.cat([mask, torch.ones_like(current)], dim=-1)
            output = model(input_ids=current, attention_mask=mask, cache=output.cache, use_cache=True)
            current = output.logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(current)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        duration = time.perf_counter() - start
        if rep:
            elapsed.append(duration)
        samples.append(tokenizer.decode(torch.cat(tokens, dim=1)[0].tolist()))
    return {"bits": bits or "bf16", "device": device, "scored_tokens": len(predictions), "predictions": predictions,
            "sample_ppl": math.exp(nll / len(predictions)), "decode_steps": decode_steps,
            "decode_seconds": elapsed, "median_decode_tok_s": decode_steps / statistics.median(elapsed),
            "greedy_continuation": samples[-1], "repeatable": len(set(samples)) == 1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--bits", type=int, choices=[0, 2, 3, 4], default=0, help="0 uses dense BF16")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--decode-steps", default=8, type=int)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.checkpoint, args.bits, args.device, args.decode_steps), allow_nan=False))
