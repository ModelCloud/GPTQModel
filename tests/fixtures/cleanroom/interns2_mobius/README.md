# Intern-S2-Mobius CPU reference

Frozen from internlm/Intern-S2-Mobius 1b23c974ac860b182c61732299ae4fc432a8cf54 on CPython 3.14.7, Torch 2.14.1+cu130 CPU only, Transformers 5.2.0, torchvision 0.29.1+cu130 and safetensors 0.8.0. One intra/inter-op thread, deterministic algorithms, seed 145, evaluation and inference mode, FP32 eager attention and experts, Torch delta rule. Random normal matrices and higher ranks (standard deviation 0.08), initialized vectors. A second process loaded weights strictly and reproduced every data file byte for byte. SHA256SUMS covers this guide and all data files.

Use tiny.json with weights.safetensors in released names. Each named tensor in inputs.safetensors other than grid and pixels is an ID batch. Compare expected.safetensors as follows.

* text, image and video are all uncached logits. Both media cases use pixels and grid for their respective modality. They bypass preprocessing.
* 0 is the first four text tokens with a fresh cache. 1 is the fifth token using that cache. Compare logits and every state by layer after each call. Lengths are 4 and 5.
* generateFalse and generateTrue are separate full sequences from text, all ones mask, greedy generation, three new tokens, pad 0, with cache disabled and enabled respectively.
* padding.safetensors pairs ids and mask with uncached last_two logits using logits_to_keep of 2.
* tokens.json uses the release tokenizer with special insertion disabled and ordinary decode. The final prompt renders one user message Hello with generation prompt enabled.
* processor.safetensors uses the release processor on “Hi é中 123 <|vision_start|><|image_pad|><|vision_end|>” and one constant 256 by 256 uint8 RGB image (255,128,0). video.safetensors uses “<|vision_start|><|video_pad|><|vision_end|>” and two identical 64 by 64 frames of that color without sampling or supplied FPS. Request tensor outputs and multimodal type IDs for both. These real token IDs are outside the synthetic vocabulary.

Compare names after documented boundary translation, shapes, dtypes, strings, integer values and greedy sequences exactly. Require finite floats. Use absolute and relative tolerances respectively of 1e-6 and 0 for normalized pixels (rescaling), 1e-5 and 1e-5 for convolution, recurrent and KV states (FP32 reduction and chunk order), 3e-5 and 2e-5 for all logits including padding (five residual layers and vision accumulation). These are prospective FP32 allowances. Never widen to accommodate divergent routing.
