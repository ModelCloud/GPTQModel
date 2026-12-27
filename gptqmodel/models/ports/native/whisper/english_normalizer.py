# Vendored from huggingface/transformers v5.26.0 (Apache-2.0) by GPT-QModel.
# Do not edit by hand except to keep it on the 5.26 ABI; see docs/transformers5-model-ports.md.
# Compatibility import for the tokenizer provider in Tokenicer.

import sys
from importlib import import_module


sys.modules[__name__] = import_module("tokenicer.compat.native.whisper_english_normalizer")
