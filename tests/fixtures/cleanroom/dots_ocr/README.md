# Frozen CPU cases

dots-studio/dots.ocr c0111ce6bc07803dbc267932ffef0ae3a51dc951. Python 3.11.18, Torch 2.6.0+cpu, torchvision 0.21.0+cpu, Transformers 4.51.0, tokenizers 0.21.4, safetensors 0.8.0, numpy 2.4.6, Pillow 13.0.0. Seed 37, deterministic algorithms, one thread, eval, eager FP32. Synthetic weights strictly reloaded. Independent processes reproduced all four files byte for byte.

Use config.json and weights.safetensors. Group inputs.safetensors by text. and image. prefixes. Compare expected.safetensors embedding (decoder input), prefill (all logits), before0K through before1V (layer number then key/value, batch × KV heads × length × head width). Append the last-logit argmax per row with one valid mask column, ordinary forward positions, compare decode logits and after caches. Compare generateTrue and generateFalse independently as complete sequences after three greedy tokens, pad 0, no early stopping. Text uses release generate. Direct forward includes the left pad in position numbering. Generation counts valid tokens.

vision is the packed tower output. The publisher wrapper forces BF16 pixels and fails against FP32 convolution bias. FP32 image expectations use its public tower with bf16=False and merged embeddings in the publisher decoder, greedy cached steps or full recomputation. Direct publisher generate with a separate BF16 tower and FP32 decoder confirmed both image sequences. Support native FP32 without reproducing the mismatch.

rgb is HWC uint8. Process one image with literal A<|imgpad|>B and release processor settings, comparing processor.* separately from tiny vocabulary tests. Expect six image tokens.

Exact shapes, integer values, token sequences and masks. FP32 absolute and relative tolerances both 1e-6 for processor pixels (normalization rounding), 1e-5 for vision and embeddings (projection and normalization order), 2e-5 for all logits and KV (accumulated attention and reduction differences). No nonfinite values.
