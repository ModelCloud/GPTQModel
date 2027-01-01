<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Calibrating speech recognition models

Choose the checkpoint first. Two models that accept the same waveform can
pack different parts of the network and return different kinds of IDs.
The five examples below support GPTQ and plain AWQ on the indicated targets.

| Checkpoint | Mono input | What gets packed | How to decode |
| --- | --- | --- | --- |
| [Audio Flamingo 3](supported-models.md#audio-flamingo-3) | 16 kHz | 196 Qwen2 decoder projections | Use one recording per prompt. Remove the prompt IDs and batch-decode the generated tokens. |
| [VibeVoice ASR](supported-models.md#vibevoice-asr) | 24 kHz | 196 attention and MLP projections in the Qwen2 decoder | Remove the input prompt and request parsed segments for speakers and timestamps. |
| [Kyutai STT 2.6B English](supported-models.md#kyutai-speech-to-text) | 24 kHz | 288 temporal decoder projections | Remove the initial token and batch-decode the remaining IDs. |
| [Voxtral Mini 4B Realtime](supported-models.md#voxtral-realtime) | 16 kHz | Language decoder | Slice off the input prompt before batch decoding. |
| [Granite Speech 5.0 470M TurboCTC](supported-models.md#granite-speech-50-turboctc) | 16 kHz | Eight projections per acoustic block | Pass frame IDs directly to the processor's CTC decoder. |

## Prepare calibration rows

1. Load the dense checkpoint with `GPTQModel.load(src=source, quantization=recipe)`.
   Start with `GPTQConfig(bits=4)` or a plain `AWQConfig(bits=4)`. Use the
   processor from this model so the audio features and token positions agree.
2. Resample recordings to the rate above before passing them to the processor.
   Changing the `sampling_rate` argument alone leaves the samples unchanged.
   Include the range of clip lengths, speakers and background noise you expect.
3. Build one processor batch per clip. For VibeVoice, use
   `model.processor.apply_transcription_request(clip, sampling_rate=24000)`.
   Keep all returned tensors together, including the audio and padding masks.
   For Audio Flamingo 3, use the same request method with `sampling_rate=16000`.
   Its processor handles 30-second windows and retains up to 600 seconds per prompt.
   A text transcript alone cannot exercise the audio path.
4. Put those batches into a list called `rows`. Start with
   `model.quantize(CalibrationConfig(dataset=rows, batch_size=1))`.
   For very short test fixtures, check the [minimum length](calibration-config.md)
   if rows are filtered. Save to a fresh directory and reload the checkpoint.

## Verify a saved model

Use the same held-out clips and generation settings for the dense and packed
models. Compare the transcript before scoring speaker labels or timestamps.
For VibeVoice, pass `sample=False` to make the acoustic latent deterministic.
Slice the generated tensor at `batch.input_ids.shape[-1]` before asking the
processor for `return_format="parsed"`.

A 4-bit decoder still needs memory for the dense components. VibeVoice keeps
both audio encoders, their projectors, the embedding and transcript head dense.
Kyutai keeps the Mimi codec dense. Granite TurboCTC keeps its tied CTC head
and convolutional branches dense. Measure the entire model at your expected
clip length and batch size.

[Model-specific examples](supported-models.md) · [Quantization guide](quantization-guide.md) · [VibeVoice round-trip tests](../tests/module_tree/test_vibevoice_asr_port.py)
