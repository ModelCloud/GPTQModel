import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx

from gptqmodel.utils.turboquant import TurboQuantConfig
from gptqmodel.utils.turboquant_mlx import TurboQuantMlxCache


CONFIG = TurboQuantConfig(key_bits=4, value_bits=4, use_qjl=True)
HEAD_DIM = 128


def update(cache, key, value):
    output = cache.update_and_fetch(key, value)
    if not hasattr(cache, "_stage_append"):
        mx.eval(*output)
    return output


def make_cache():
    return TurboQuantMlxCache(CONFIG, HEAD_DIM, dtype=mx.float16)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    mx.set_default_device(mx.gpu)
    prefix = mx.random.normal((1, 2, 128, HEAD_DIM), dtype=mx.float16)
    prefill = mx.random.normal((1, 2, 400, HEAD_DIM), dtype=mx.float16)
    token = mx.random.normal((1, 2, 1, HEAD_DIM), dtype=mx.float16)
    mx.eval(prefix, prefill, token)

    update(make_cache(), prefix, prefix)

    prefill_ms = []
    for _ in range(9):
        cache = make_cache()
        update(cache, prefix, prefix)
        start = time.perf_counter()
        update(cache, prefill, prefill)
        prefill_ms.append((time.perf_counter() - start) * 1000.0)

    decode_ms = []
    for _ in range(7):
        cache = make_cache()
        update(cache, prefix, prefix)
        update(cache, prefill, prefill)
        start = time.perf_counter()
        for _ in range(128):
            update(cache, token, token)
        decode_ms.append((time.perf_counter() - start) * 1000.0)

    result = {
        "prefill_400_median_ms": statistics.median(prefill_ms),
        "prefill_400_samples_ms": prefill_ms,
        "decode_128_median_ms": statistics.median(decode_ms),
        "decode_128_samples_ms": decode_ms,
    }
    Path(args.output).write_text(json.dumps(result))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
