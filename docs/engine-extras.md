<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Engine extras: vLLM and SGLang pins

An inference engine installed as a GPT-QModel extra shares the same Torch
version as the core package. An extra is installable when the engine release's
published Torch pin intersects `requirements.txt`. Transformers is a test-only
dependency (`requirements/test.txt`), not a runtime dependency, so an engine's
published Transformers pin does not constrain the core install.

## Core floors

| Interpreter | Torch |
| --- | --- |
| Python 3.11 and later | `>=2.15.0` |

## Published engine pins

| Engine | Release | Torch | Transformers | Intersects core |
| --- | --- | --- | --- | --- |
| vLLM | `0.30.0` | `==2.13.0` | `>=5.10.4` | no (Torch floor) |
| vLLM | `0.31.0` | `==2.13.0` | `>=5.10.4,<5.18.0` | no (Torch floor) |
| vLLM | `0.32.0` | `==2.13.0` | `>=5.16.1,<5.20.0` | no (Torch floor) |
| vLLM | `0.33.0` | `==2.14.0` | `>=5.16.1,<5.21.0` | no (Torch floor) |
| vLLM | `0.34.0` | `==2.14.0` | `>=5.16.1,<5.23.0` | no (Torch floor) |
| SGLang | `0.5.20`–`0.5.21` | `==2.13.0` | `==5.12.1` | no (Torch floor) |
| SGLang | `0.5.22`–`0.5.23` | `==2.14.1` | `==5.19.0` | no (Torch floor) |

## Advertised extras

The `vllm` and `sglang` extras are unavailable. A compatible engine release
must support Torch 2.15 or newer on Python 3.11 or newer.

## Checking a combination

`scripts/check_engine_extras.py` runs the same compilation for every
advertised extra and representative interpreter, and reports the selected
Torch and Transformers per lane.

```bash
python3 scripts/check_engine_extras.py
```

Run the script with a proposed extra declaration to verify its pins before
publishing it.
