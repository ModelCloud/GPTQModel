# Architecture capabilities

Generated with `python -m scripts.model_capabilities`. See [attention selection](attention-support.md).
Y means a declared port route for the selected architecture.
A dash means no declaration. These are architecture defaults, not hardware test results.

| Model type | Declared traits | Eager | SDPA | FA2 | FA3 | FA4 | Flex | Rotation | OST | Omni |
|---|---|---|---|---|---|---|---|---|---|---|
| Emu3 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| afmoe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| agnes | vision | Y | Y | Y | Y | Y | - | - | - | - |
| albert | text | Y | Y | - | - | - | - | - | - | - |
| altclip | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| altclip_text_model | text | Y | Y | - | - | - | - | - | - | - |
| altclip_vision_model | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| apertus | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| apertus1p5 | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| apertus1p5_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| arcee | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| aria | moe, vision | Y | Y | Y | Y | Y | - | - | - | - |
| aria_text | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| audio-spectrogram-transformer | audio | Y | Y | - | - | - | - | - | - | - |
| audioflamingo3 | audio | Y | Y | - | - | - | - | - | - | - |
| axk1 | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| axk2 | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| baichuan | causal | Y | - | - | - | - | - | - | - | - |
| bailing_hybrid | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| bailing_moe | causal, moe | Y | Y | - | - | - | - | - | - | - |
| bamba | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| bart | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| beam | causal, moe | Y | Y | - | - | - | - | - | - | - |
| beit | vision | Y | Y | - | - | - | - | - | - | - |
| bert | text | Y | Y | - | - | - | - | - | - | - |
| bert-generation | text | Y | Y | - | - | - | - | - | - | - |
| big_bird | causal | Y | Y | - | - | - | - | - | - | - |
| bigbird_pegasus | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| biogpt | causal | Y | Y | - | - | - | - | - | - | - |
| bitnet | causal | Y | Y | - | - | - | - | - | - | - |
| blenderbot | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| blenderbot-small | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| blip | vision | Y | - | - | - | - | - | - | - | - |
| blip-2 | vision | Y | Y | - | - | - | - | - | - | - |
| blip_text_model | text | Y | - | - | - | - | - | - | - | - |
| blip_vision_model | vision | Y | - | - | - | - | - | - | - | - |
| bloom | causal | Y | - | - | - | - | - | - | - | - |
| blt | causal | Y | Y | - | - | - | - | - | - | - |
| bridgetower | vision | Y | Y | - | - | - | - | - | - | - |
| brumby | causal | Y | - | - | - | - | - | - | - | - |
| camembert | causal | Y | Y | - | - | - | - | - | - | - |
| canary | audio | Y | Y | - | - | - | - | - | - | - |
| chatglm | causal | Y | Y | - | - | - | - | - | - | - |
| chinese_clip | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| chinese_clip_text_model | text | Y | Y | - | - | - | - | - | - | - |
| chinese_clip_vision_model | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| clap | audio | Y | - | - | - | - | - | - | - | - |
| clap_audio_model | audio | Y | - | - | - | - | - | - | - | - |
| clap_text_model | text | Y | - | - | - | - | - | - | - | - |
| clip | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| clip_text_model | text | Y | Y | Y | Y | Y | Y | - | - | - |
| clip_vision_model | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| clipseg | vision | Y | Y | - | - | - | - | - | - | - |
| clipseg_text_model | text | Y | Y | - | - | - | - | - | - | - |
| clipseg_vision_model | vision | Y | Y | - | - | - | - | - | - | - |
| clover_moe | moe | Y | Y | - | - | - | - | - | - | - |
| codegen | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| cohere | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| cohere2 | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| cohere2_moe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| cohere_asr_v2 | audio | Y | - | - | - | - | - | - | - | - |
| cohere_compass | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| cohere_compass_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| conditional_detr | vision | Y | Y | - | - | - | - | - | - | - |
| convbert | text | Y | Y | - | - | - | - | - | - | - |
| convnext | vision | - | - | - | - | - | - | - | - | - |
| convnextv2 | vision | - | - | - | - | - | - | - | - | - |
| cpmant | causal | Y | - | - | - | - | - | - | - | - |
| ctrl | causal | Y | Y | Y | Y | Y | - | - | - | - |
| cvt | vision | Y | Y | - | - | - | - | - | - | - |
| cwm | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| d_fine | vision | Y | Y | - | - | - | - | - | - | - |
| dab-detr | vision | Y | - | - | - | - | - | - | - | - |
| data2vec-audio | audio | Y | Y | - | - | - | - | - | - | - |
| data2vec-text | causal | Y | Y | - | - | - | - | - | - | - |
| data2vec-vision | vision | Y | Y | - | - | - | - | - | - | - |
| dbrx | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| deberta | text | Y | - | - | - | - | - | - | - | - |
| deberta-v2 | text | Y | - | - | - | - | - | - | - | - |
| deci | causal | Y | Y | - | - | - | - | - | - | - |
| decision_transformer | causal | Y | Y | - | - | - | - | - | - | - |
| deepseek_ocr2 | moe, vision | Y | Y | - | - | - | - | - | - | - |
| deepseek_v2 | causal, mla, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| deepseek_v3 | causal, mla, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| deepseek_v32 | causal, mla, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| deepseek_v4 | causal, moe | Y | - | - | - | - | - | - | - | - |
| deepseek_v41 | causal, vision | Y | - | - | - | - | - | - | - | - |
| deepseek_vl | vision | Y | Y | Y | Y | Y | - | - | - | - |
| deepseek_vl_hybrid | vision | Y | Y | - | - | - | - | - | - | - |
| deepseek_vl_v2 | causal, moe, vision | Y | Y | - | - | - | - | - | - | - |
| deformable_detr | vision | Y | Y | - | - | - | - | - | - | - |
| deimv2 | vision | Y | Y | - | - | - | - | - | - | - |
| deit | vision | Y | Y | - | - | - | - | - | - | - |
| depth_anything | vision | Y | Y | - | - | - | - | - | - | - |
| detr | vision | Y | Y | - | - | - | - | - | - | - |
| diffllama | causal | Y | Y | - | - | - | - | - | - | - |
| diffusion_gemma | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| dinov2 | vision | Y | Y | - | - | - | - | - | - | - |
| dinov2_with_registers | vision | Y | Y | - | - | - | - | - | - | - |
| dinov3_convnext | vision | Y | - | - | - | - | - | - | - | - |
| dinov3_vit | vision | Y | Y | - | - | - | - | - | - | - |
| distilbert | text | Y | Y | - | - | - | - | - | - | - |
| doge | causal | Y | Y | - | - | - | Y | - | - | - |
| donut | vision | Y | Y | - | - | - | - | - | - | - |
| dory | causal | Y | Y | - | - | - | - | - | - | - |
| dots1 | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| dots3_note | causal, moe | Y | Y | - | - | - | - | - | - | - |
| dots3_note_text | causal, moe | Y | Y | - | - | - | - | - | - | - |
| dots_ocr | causal, vision | Y | Y | - | - | - | - | - | - | - |
| dpt | vision | Y | Y | - | - | - | - | - | - | - |
| dream | diffusion | Y | Y | - | - | - | - | - | - | - |
| electra | causal | Y | Y | - | - | - | - | - | - | - |
| emu3_text_model | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| ergo | causal | Y | Y | - | - | - | - | - | - | - |
| ernie | causal | Y | Y | - | - | - | - | - | - | - |
| ernie4_5 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| ernie4_5_moe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| ernie4_5_moe_vl | moe, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| ernie4_5_vl_moe | moe, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| ernie5_5_moe | causal, moe | Y | - | - | - | - | - | - | - | - |
| exaone | causal | Y | Y | - | - | - | - | - | - | - |
| exaone4 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| exaone4_5 | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| exaone4_5_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| exaone_moe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| falcon | causal | Y | Y | - | - | - | - | - | - | - |
| falcon_h1 | causal | Y | Y | - | - | - | - | - | - | - |
| falcon_mamba | causal, ssm | - | - | - | - | - | - | - | - | - |
| fast_vlm | vision | Y | Y | Y | Y | Y | - | - | - | - |
| flava | vision | Y | - | - | - | - | - | - | - | - |
| flava_image_model | vision | Y | - | - | - | - | - | - | - | - |
| flava_multimodal_model | text, vision | Y | - | - | - | - | - | - | - | - |
| flava_text_model | text | Y | - | - | - | - | - | - | - | - |
| flex_olmo | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| flint | causal, moe | Y | - | Y | Y | Y | Y | - | - | - |
| florence2 | vision | Y | Y | - | - | - | - | - | - | - |
| fnet | text | - | - | - | - | - | - | - | - | - |
| focalnet | vision | - | - | - | - | - | - | - | - | - |
| fsmt | encoder_decoder | Y | Y | - | - | - | Y | - | - | - |
| fun_asr_nano | audio | Y | Y | - | - | - | - | - | - | - |
| fuyu | causal, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma2 | causal, dense, rope | Y | - | Y | Y | Y | Y | - | - | - |
| gemma3 | vision | Y | Y | - | - | - | Y | - | - | - |
| gemma3_text | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma3n | audio, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma3n_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma4 | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma4_assistant | causal | Y | - | - | - | - | - | - | - | - |
| gemma4_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma4_unified | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma4_unified_assistant | causal | Y | - | - | - | - | - | - | - | - |
| gemma4_unified_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| gigachat3_5 | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| gigachat4 | causal, moe | Y | Y | - | - | - | Y | - | - | - |
| git | causal, vision | Y | Y | - | - | - | - | - | - | - |
| glm | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| glm4 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| glm4_moe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| glm4_moe_lite | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| glm4v | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| glm4v_moe | moe | Y | Y | Y | Y | Y | Y | - | - | - |
| glm4v_moe_text | moe | Y | Y | Y | Y | Y | Y | - | - | - |
| glm5_next | moe | Y | Y | - | - | - | - | - | - | - |
| glm_moe_dsa | causal, moe | Y | Y | - | - | - | - | - | - | - |
| glm_ocr | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| glmasr | audio | Y | Y | Y | Y | Y | - | - | - | - |
| glpn | vision | Y | Y | - | - | - | - | - | - | - |
| got_ocr2 | vision | Y | Y | Y | Y | Y | - | - | - | - |
| gpt-sw3 | causal | Y | Y | Y | Y | Y | - | - | - | - |
| gpt2 | causal | Y | Y | Y | Y | Y | - | - | - | - |
| gpt_bigcode | causal | Y | Y | Y | Y | Y | - | - | - | - |
| gpt_neo | causal | Y | - | Y | - | - | - | - | - | - |
| gpt_neox | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| gpt_neox_japanese | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| gpt_oss | causal | Y | - | Y | Y | Y | Y | - | - | - |
| gpt_pangu | causal | Y | - | - | - | - | - | - | - | - |
| gptj | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| granite | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| granite4_vision | vision | Y | Y | - | - | - | - | - | - | - |
| granite_docling | vision | Y | Y | - | - | - | - | - | - | - |
| granite_speech | audio | Y | Y | - | - | - | - | - | - | - |
| granite_speech5_ctc | audio | Y | Y | - | - | - | - | - | - | - |
| granite_speech_plus | audio | Y | Y | - | - | - | - | - | - | - |
| granite_swa | causal | Y | - | Y | Y | Y | Y | - | - | - |
| granitemoe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| granitemoe_swa | causal, moe | Y | - | Y | Y | Y | Y | - | - | - |
| granitemoehybrid | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| granitemoeshared | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| grinmoe | causal, moe | Y | Y | - | - | - | - | - | - | - |
| grounding-dino | vision | Y | - | - | - | - | - | - | - | - |
| groupvit | vision | Y | - | - | - | - | - | - | - | - |
| groupvit_text_model | text | Y | - | - | - | - | - | - | - | - |
| groupvit_vision_model | vision | Y | - | - | - | - | - | - | - | - |
| helium | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| hiera | vision | Y | - | - | - | - | - | - | - | - |
| hrm_text | causal | Y | Y | - | - | - | Y | - | - | - |
| hubert | audio | Y | Y | - | - | - | - | - | - | - |
| hunyuan_v1_dense | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| hunyuan_v1_moe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| hunyuan_vl | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| hy_v3 | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| hy_v4 | causal, moe | Y | - | - | - | - | - | - | - | - |
| hy_v4_vl | moe, vision | Y | - | - | - | - | - | - | - | - |
| hymba | causal, moe | Y | Y | - | - | - | - | - | - | - |
| hyperclovax | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| hyperclovax_vision_v2 | video, vision | Y | Y | - | - | - | - | - | - | - |
| idefics | vision | Y | Y | - | - | - | - | - | - | - |
| idefics2 | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| idefics3 | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| ijepa | vision | Y | Y | - | - | - | - | - | - | - |
| inkling2 | moe | Y | - | - | - | - | - | - | - | - |
| inkling2_loop | moe, vision | Y | - | - | - | - | - | - | - | - |
| inkling2_loop_text | causal, moe | Y | - | - | - | - | - | - | - | - |
| inkling2_text | causal, moe | Y | - | - | - | - | - | - | - | - |
| inkling_mm_model | moe, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| inkling_text | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| instella | causal | Y | Y | - | - | - | - | - | - | - |
| instructblip | vision | Y | Y | - | - | - | - | - | - | - |
| instructblipvideo | video, vision | Y | Y | - | - | - | - | - | - | - |
| intern_s2_preview | moe, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| internlm | causal | Y | Y | - | - | - | - | - | - | - |
| internlm2 | causal | Y | Y | - | - | - | - | - | - | - |
| internlm3 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| interns1 | moe, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| interns2_mobius | video, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| internvl | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| internvl_chat | vision | Y | - | - | - | - | - | - | - | - |
| iquest_q1 | causal, moe | Y | - | - | - | - | - | - | - | - |
| iquestcoder | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| iquestloopcoder | causal | Y | Y | - | - | - | - | - | - | - |
| jais2 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| jamba | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| janus | vision | Y | Y | Y | Y | Y | - | - | - | - |
| jet_nemotron | causal | Y | Y | Y | Y | Y | - | - | - | - |
| jetmoe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| jev | text | Y | Y | - | - | - | - | - | - | - |
| k2_horizon | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| kimi_k2 | causal, mla, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| kimi_k25 | moe | Y | Y | - | - | - | - | - | - | - |
| kimi_k3 | moe, vision | Y | - | - | - | - | - | - | - | - |
| kimi_linear | causal, moe | Y | Y | - | - | - | - | - | - | - |
| kimi_vl | moe, vision | Y | Y | - | - | - | - | - | - | - |
| klear | causal, moe | Y | Y | - | - | - | - | - | - | - |
| kolibri1 | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| kolibri1_1 | causal, moe | Y | Y | - | - | - | - | - | - | - |
| kosmos-2 | vision | Y | Y | - | - | - | - | - | - | - |
| kosmos-2.5 | vision | Y | Y | - | - | - | - | - | - | - |
| kyutai_speech_to_text | audio | Y | Y | Y | Y | Y | Y | - | - | - |
| laguna | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| lara_mini | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| lasr_ctc | audio | Y | Y | - | - | - | - | - | - | - |
| layoutlm | text | Y | Y | - | - | - | - | - | - | - |
| layoutlmv3 | vision | Y | Y | - | - | - | - | - | - | - |
| led | encoder_decoder | Y | Y | - | - | - | - | - | - | - |
| levit | vision | Y | - | - | - | - | - | - | - | - |
| lfm2 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| lfm2_moe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| lfm2_vl | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| lfm3 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| lfm3_omni | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| lfm3_vl | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| lightglue | vision | Y | Y | - | - | - | - | - | - | - |
| lighton_ocr | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| llada2_moe | moe | Y | Y | - | - | - | - | - | - | - |
| llama | causal, dense, rope | Y | Y | Y | Y | Y | Y | Y | Y | Y |
| llama4 | moe, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| llama4_text | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| llava | vision | Y | Y | Y | Y | Y | - | - | - | - |
| llava_next | vision | Y | Y | Y | Y | Y | - | - | - | - |
| llava_next_video | video, vision | Y | Y | Y | Y | Y | - | - | - | - |
| llava_onevision | video, vision | Y | Y | Y | Y | Y | - | - | - | - |
| llava_onevision1_5 | vision | Y | Y | - | - | - | - | - | - | - |
| llava_qwen2 | causal, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| locateanything | vision | Y | Y | - | - | - | - | - | - | - |
| longcat_flash | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| longformer | text | Y | - | - | - | - | - | - | - | - |
| longllama | causal, dense, rope | Y | - | - | - | - | - | - | - | - |
| longt5 | encoder_decoder | Y | Y | - | - | - | - | - | - | - |
| luke | text | Y | Y | - | - | - | - | - | - | - |
| lw_detr | vision | Y | Y | - | - | - | - | - | - | - |
| lxmert | vision | Y | Y | - | - | - | - | - | - | - |
| m2m_100 | encoder_decoder | Y | Y | - | - | - | - | - | - | - |
| mage_vl | vision | Y | Y | Y | Y | Y | - | - | - | - |
| mamba | causal, ssm | - | - | - | - | - | - | - | - | - |
| mamba2 | causal, ssm | - | - | - | - | - | - | - | - | - |
| marian | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| marin | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| mask2former | vision | Y | Y | - | - | - | - | - | - | - |
| maskformer | vision | Y | - | - | - | - | - | - | - | - |
| mbart | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| megatron-bert | causal | Y | Y | - | - | - | - | - | - | - |
| mellum | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| mimo | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| mimo_v2 | causal, moe | Y | Y | - | - | - | - | - | - | - |
| mimo_v2_flash | causal, moe | Y | - | Y | Y | Y | Y | - | - | - |
| minicpm | causal | Y | Y | - | - | - | - | - | - | - |
| minicpm3 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| minicpm5_moe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| minicpm_ocr | vision | Y | Y | - | - | - | - | - | - | - |
| minicpm_sala | causal | Y | Y | - | - | - | - | - | - | - |
| minicpmo | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| minicpmv | vision | Y | Y | - | - | - | - | - | - | - |
| minicpmv4_6 | vision | Y | Y | - | - | - | - | - | - | - |
| minicpmv4_7 | video, vision | Y | Y | - | - | - | - | - | - | - |
| minimax | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| minimax_m2 | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| minimax_m3_vl | moe, vision | Y | Y | Y | Y | Y | - | - | - | - |
| minimax_m3_vl_text | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| ministral | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| ministral3 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| mistral | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| mistral3 | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| mistral_large4 | moe, vision | Y | Y | - | - | - | - | - | - | - |
| mixtral | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| mllama | vision | Y | Y | - | - | - | Y | - | - | - |
| mllama_text_model | causal | Y | Y | - | - | - | Y | - | - | - |
| mobilebert | text | Y | Y | - | - | - | - | - | - | - |
| mobilellm | causal | Y | Y | - | - | - | - | - | - | - |
| mobilevit | vision | Y | Y | - | - | - | - | - | - | - |
| modernbert | text | Y | Y | - | - | - | - | - | - | - |
| modernbert-decoder | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| molmo2 | video, vision | Y | Y | - | - | - | - | - | - | - |
| molmo3 | vision | Y | Y | - | - | - | - | - | - | - |
| moonshine | audio | Y | Y | - | - | - | - | - | - | - |
| moonshine_streaming | audio | Y | Y | - | - | - | - | - | - | - |
| moshi | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| moss | causal | Y | - | - | - | - | - | - | - | - |
| moss_transcribe_diarize | audio | Y | Y | - | - | - | - | - | - | - |
| mpnet | text | Y | Y | - | - | - | - | - | - | - |
| mpt | causal | Y | - | - | - | - | - | - | - | - |
| mt5 | encoder_decoder | Y | Y | - | - | - | - | - | - | - |
| muse_glimmer | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| musicflamingo | audio | Y | Y | - | - | - | - | - | - | - |
| musicgen | audio | Y | Y | - | - | - | - | - | - | - |
| musicgen_decoder | causal | Y | Y | - | - | - | - | - | - | - |
| musicgen_melody | audio | Y | Y | - | - | - | - | - | - | - |
| musicgen_melody_decoder | causal | Y | Y | - | - | - | - | - | - | - |
| mvp | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| nanbeige | causal | Y | Y | - | - | - | - | - | - | - |
| nanochat | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| nemotron | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| nemotron-nas | causal | Y | Y | - | - | - | - | - | - | - |
| nemotron_asr_streaming | audio | Y | Y | - | - | - | - | - | - | - |
| nemotron_h | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| nemotron_h_puzzle | causal | Y | Y | - | - | - | - | - | - | - |
| nemotron_labs_diffusion | diffusion | Y | Y | - | - | - | - | - | - | - |
| nemotron_parse | vision | Y | Y | - | - | - | - | - | - | - |
| nemotronh_nano_omni_reasoning_v3 | vision | Y | Y | Y | Y | Y | - | - | - | - |
| nystromformer | text | Y | - | - | - | - | - | - | - | - |
| olmo | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| olmo2 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| olmo3 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| olmo_hybrid | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| olmoe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| omniasr | audio | Y | Y | - | - | - | - | - | - | - |
| omniasr_ctc | audio | Y | Y | - | - | - | - | - | - | - |
| openai-gpt | causal | Y | - | - | - | - | - | - | - | - |
| openvla | vision | Y | Y | - | - | - | - | - | - | - |
| opt | causal | Y | Y | - | - | - | - | - | - | - |
| ouro | causal | Y | Y | - | - | - | - | - | - | - |
| ovis | vision | Y | Y | - | - | - | - | - | - | - |
| ovis2 | vision | Y | Y | Y | Y | Y | - | - | - | - |
| ovis2_5 | vision | Y | Y | - | - | - | - | - | - | - |
| ovis2_6_moe | causal, moe | Y | Y | - | - | - | - | - | - | - |
| ovis2_6_next | causal, moe | Y | Y | - | - | - | - | - | - | - |
| owlv2 | vision | Y | Y | - | - | - | - | - | - | - |
| owlv2_text_model | text | Y | Y | - | - | - | - | - | - | - |
| owlv2_vision_model | vision | Y | Y | - | - | - | - | - | - | - |
| owlvit | vision | Y | Y | - | - | - | - | - | - | - |
| owlvit_text_model | text | Y | Y | - | - | - | - | - | - | - |
| owlvit_vision_model | vision | Y | Y | - | - | - | - | - | - | - |
| paddleocr_vl | vision | Y | Y | - | - | - | - | - | - | - |
| paligemma | vision | Y | Y | - | - | - | - | - | - | - |
| parakeet_ctc | audio | Y | Y | - | - | - | - | - | - | - |
| parakeet_rnnt | audio | Y | Y | - | - | - | - | - | - | - |
| parakeet_tdt | audio | Y | Y | - | - | - | - | - | - | - |
| param2moe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| pegasus | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| pegasus_x | encoder_decoder | Y | Y | - | - | - | - | - | - | - |
| persimmon | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| phi | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| phi3 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| phi3_v | causal, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| phi3small | causal | Y | Y | - | - | - | - | - | - | - |
| phi4_multimodal | audio, causal, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| phi4mm | audio, causal, vision | Y | Y | - | - | - | - | - | - | - |
| phimoe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| pix2struct | vision | Y | Y | - | - | - | - | - | - | - |
| plamo3 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| plbart | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| pp_chart2table | vision | Y | Y | Y | Y | Y | - | - | - | - |
| pp_doclayout_v2 | vision | Y | Y | - | - | - | - | - | - | - |
| pp_doclayout_v3 | vision | Y | Y | - | - | - | - | - | - | - |
| pp_doclayout_v4 | vision | Y | Y | - | - | - | - | - | - | - |
| pp_formulanet | vision | Y | Y | - | - | - | - | - | - | - |
| pp_ocrv5_mobile_rec | vision | Y | Y | - | - | - | - | - | - | - |
| pp_ocrv5_server_rec | vision | Y | Y | - | - | - | - | - | - | - |
| pp_ocrv6_small_rec | vision | Y | Y | - | - | - | - | - | - | - |
| pp_ocrv6_tiny_rec | vision | Y | - | - | - | - | - | - | - | - |
| prophetnet | causal | Y | - | - | - | - | - | - | - | - |
| pvt | vision | Y | Y | - | - | - | - | - | - | - |
| pvt_v2 | vision | Y | - | - | - | - | - | - | - | - |
| qianfan_ocr | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen | causal | Y | Y | - | - | - | - | - | - | - |
| qwen2 | causal, dense, rope | Y | Y | Y | Y | Y | Y | Y | Y | Y |
| qwen2_5_omni | audio, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen2_5_vl | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen2_5_vl_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen2_audio | audio | Y | Y | - | - | - | - | - | - | - |
| qwen2_moe | causal, moe, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen2_vl | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen2_vl_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen3 | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen3_5 | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen3_5_moe | moe | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen3_5_moe_text | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen3_5_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen3_asr | audio | Y | Y | - | - | - | - | - | - | - |
| qwen3_moe | causal, moe, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen3_next | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen3_omni_moe | moe, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen3_vl | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen3_vl_moe | moe, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4 | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4_dense | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4_dense_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4_exp | moe | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4_exp_text | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4_moe | moe | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4_moe_text | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4dense | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4moe | moe | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen_drive | vision | Y | Y | Y | Y | Y | - | - | - | - |
| raon1_mini | causal, moe | Y | Y | - | - | - | - | - | - | - |
| recurrent_gemma | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| refinedWeb | causal | Y | Y | - | - | - | - | - | - | - |
| refinedWebModel | causal | Y | Y | - | - | - | - | - | - | - |
| reformer | text | Y | - | - | - | - | - | - | - | - |
| rembert | causal | Y | Y | - | - | - | - | - | - | - |
| rf_detr | vision | Y | Y | - | - | - | - | - | - | - |
| ricursive | causal | Y | Y | - | - | - | - | - | - | - |
| roberta | causal | Y | Y | - | - | - | - | - | - | - |
| roberta-prelayernorm | causal | Y | Y | - | - | - | - | - | - | - |
| roc_bert | causal | Y | Y | - | - | - | - | - | - | - |
| roformer | causal | Y | Y | - | - | - | - | - | - | - |
| rt_detr | vision | Y | Y | - | - | - | - | - | - | - |
| rt_detr_v2 | vision | Y | Y | - | - | - | - | - | - | - |
| rwkv | causal | - | - | - | - | - | - | - | - | - |
| sam | vision | Y | Y | - | - | - | - | - | - | - |
| sam2_video | vision | Y | Y | - | - | - | - | - | - | - |
| sam2_vision_model | vision | Y | Y | - | - | - | - | - | - | - |
| sam_hq | vision | Y | Y | - | - | - | - | - | - | - |
| sam_hq_vision_model | vision | Y | Y | - | - | - | - | - | - | - |
| sam_vision_model | vision | Y | Y | - | - | - | - | - | - | - |
| sarvam_mla | causal, mla, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| sarvam_moe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| sdar | causal | Y | Y | - | - | - | - | - | - | - |
| seamless_m4t | audio | Y | Y | - | - | - | - | - | - | - |
| seamless_m4t_v2 | audio | Y | Y | - | - | - | - | - | - | - |
| seed_oss | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| segformer | vision | Y | Y | - | - | - | - | - | - | - |
| seggpt | vision | Y | - | - | - | - | - | - | - | - |
| sensenova_loop | text, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| sew | audio | Y | Y | - | - | - | - | - | - | - |
| sew-d | audio | Y | - | - | - | - | - | - | - | - |
| siglip | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| siglip2 | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| siglip2_text_model | dense, text | Y | Y | Y | Y | Y | Y | - | - | - |
| siglip2_vision_model | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| siglip_text_model | dense, text | Y | Y | Y | Y | Y | Y | - | - | - |
| siglip_vision_model | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| smollm3 | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| smolvlm | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| solar_open | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| solar_open2 | causal, moe | Y | Y | - | - | - | - | - | - | - |
| spark2_5 | causal | Y | Y | - | - | - | - | - | - | - |
| speech_to_text | audio | Y | Y | - | - | - | - | - | - | - |
| speecht5 | audio | Y | - | - | - | - | - | - | - | - |
| squeezebert | text | Y | Y | - | - | - | - | - | - | - |
| stablelm | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| stablelm_epoch | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| starcoder2 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| step3p5 | causal, moe | Y | Y | - | - | - | Y | - | - | - |
| step3p7 | moe, vision | Y | - | - | - | - | - | - | - | - |
| step5 | causal, moe | Y | - | - | - | - | - | - | - | - |
| step5_vl | moe, vision | Y | - | - | - | - | - | - | - | - |
| step_robotics | causal, vision | Y | - | - | - | - | - | - | - | - |
| superglue | vision | Y | - | - | - | - | - | - | - | - |
| swiftformer | vision | Y | - | - | - | - | - | - | - | - |
| swin | vision | Y | Y | - | - | - | - | - | - | - |
| swin2sr | vision | Y | - | - | - | - | - | - | - | - |
| swinv2 | vision | Y | - | - | - | - | - | - | - | - |
| switch_transformers | encoder_decoder, moe | Y | Y | - | - | - | - | - | - | - |
| t5 | encoder_decoder | Y | Y | - | - | - | - | - | - | - |
| table-transformer | vision | Y | Y | - | - | - | - | - | - | - |
| telechat | causal | Y | Y | - | - | - | - | - | - | - |
| timesformer | video, vision | Y | Y | - | - | - | - | - | - | - |
| trocr | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| trocr_vision | vision | Y | Y | - | - | - | - | - | - | - |
| udop | vision | Y | Y | - | - | - | - | - | - | - |
| umt5 | encoder_decoder | Y | Y | - | - | - | - | - | - | - |
| unispeech | audio | Y | Y | - | - | - | - | - | - | - |
| unispeech-sat | audio | Y | Y | - | - | - | - | - | - | - |
| unlimited-ocr | moe, vision | Y | Y | - | - | - | - | - | - | - |
| unlimited_ocr | moe, vision | Y | Y | - | - | - | - | - | - | - |
| upernet | vision | Y | - | - | - | - | - | - | - | - |
| vaultgemma | causal | Y | - | Y | Y | Y | Y | - | - | - |
| vibevoice_asr | audio | Y | Y | - | - | - | - | - | - | - |
| video_llama_3 | video, vision | Y | Y | - | - | - | - | - | - | - |
| video_llava | video, vision | Y | Y | Y | Y | Y | - | - | - | - |
| videomae | video, vision | Y | Y | - | - | - | - | - | - | - |
| vilt | vision | Y | - | - | - | - | - | - | - | - |
| vipllava | vision | Y | Y | Y | Y | Y | - | - | - | - |
| visual_bert | vision | Y | Y | - | - | - | - | - | - | - |
| vit | vision | Y | Y | - | - | - | - | - | - | - |
| vit-hybrid | vision | Y | Y | - | - | - | - | - | - | - |
| vit_mae | vision | Y | Y | - | - | - | - | - | - | - |
| vit_msn | vision | Y | Y | - | - | - | - | - | - | - |
| vitmatte | vision | Y | - | - | - | - | - | - | - | - |
| vitpose | vision | Y | Y | - | - | - | - | - | - | - |
| vitpose_backbone | vision | Y | Y | - | - | - | - | - | - | - |
| vits | audio | Y | - | - | - | - | - | - | - | - |
| vivit | video, vision | Y | Y | - | - | - | - | - | - | - |
| vjepa2 | video, vision | Y | Y | - | - | - | - | - | - | - |
| voxtral | audio | Y | Y | Y | Y | Y | - | - | - | - |
| voxtral_realtime | audio | Y | Y | - | - | - | - | - | - | - |
| wav2vec2 | audio | Y | Y | - | - | - | - | - | - | - |
| wav2vec2-bert | audio | Y | Y | - | - | - | - | - | - | - |
| wav2vec2-conformer | audio | Y | Y | - | - | - | - | - | - | - |
| wavlm | audio | Y | - | - | - | - | - | - | - | - |
| whisper | audio, causal | Y | Y | Y | Y | Y | Y | - | - | - |
| xclip | video, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| xclip_text_model | text | Y | Y | - | - | - | - | - | - | - |
| xclip_vision_model | video, vision | Y | Y | - | - | - | - | - | - | - |
| xglm | causal | Y | Y | - | - | - | - | - | - | - |
| xing4_0 | causal, moe | Y | Y | - | - | - | - | - | - | - |
| xlm | text | Y | - | - | - | - | - | - | - | - |
| xlm-roberta | causal | Y | Y | - | - | - | - | - | - | - |
| xlm-roberta-xl | causal | Y | Y | - | - | - | - | - | - | - |
| xlnet | text | Y | - | - | - | - | - | - | - | - |
| xlstm | causal | - | - | - | - | - | - | - | - | - |
| xmod | causal | Y | Y | - | - | - | - | - | - | - |
| xverse | causal | Y | Y | - | - | - | - | - | - | - |
| yi | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| yolos | vision | Y | Y | - | - | - | - | - | - | - |
| youtu | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| zamba | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| zamba2 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| zaya | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| zdtaichu5_0 | video, vision | Y | Y | - | - | - | - | - | - | - |
| zoedepth | vision | Y | Y | - | - | - | - | - | - | - |
