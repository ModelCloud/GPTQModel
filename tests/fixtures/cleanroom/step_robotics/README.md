# Step3-VL-10B reference replay

Publisher 5026053b0c2f5dfaa08fc2d149384162c3c8bca1, Python 3.14.7, Transformers 4.57.0, Torch 2.14.1+cu130, CPU FP32 eval without gradients, one thread, deterministic algorithms, seed 108. Synthetic matrices and convolution weights sampled normal with standard deviation 0.035. Use saved parameters strictly. Two independent model loads produced bitwise identical finite tensors. FP32 is a diagnostic deviation from the publisher's BF16 deployment.

Use config.json with Qwen3 defaults. In weights.safetensors translate model.language_model to released model, remove the outer model prefix on vision_model and vit_large_projector, retain lm_head. Compare inputs.safetensors against expected.safetensors as follows.

* text uses text alone. mixed uses ids plus pixel_values, patch_pixel_values and num_patches. Base names denote all prompt logits. Pass an empty dynamic cache. Suffixes k0 and v0 denote layer zero keys and values at prefill. Append token 5 without pixels. Compare next logits and k1 and v1 after append.
* True and False suffixes denote independent greedy generation from scratch with caching enabled and disabled, all valid mask, pad 0, three new tokens. Compare entire ID sequences exactly.
* processor.json rows give black RGB input size in width-height order, global size before normalization, crop count and newline mask or null. Compare exactly.
* Require exact shape and dtype, finite values and elementwise absolute error at most 2e-5 plus 2e-5 times reference magnitude for each logit tensor, 1e-5 plus 1e-5 times magnitude for each key or value. These allow FP32 reduction order differences with more accumulation through the final projection. Integer and boolean data are exact.
