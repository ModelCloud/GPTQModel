# Architecture capabilities

Generated with `python -m scripts.model_capabilities`. See [attention selection](attention-support.md).
Y means a declared port route. ? means the port advertises Flash without a generation guarantee.
A dash means no declaration. These are architecture defaults, not hardware test results.

| Model type | Declared traits | Eager | SDPA | FA2 | FA3 | FA4 | Flex | Rotation | OST | Omni |
|---|---|---|---|---|---|---|---|---|---|---|
| Emu3 | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| afmoe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| agnes | - | Y | Y | ? | ? | ? | - | - | - | - |
| altclip | - | Y | Y | ? | ? | ? | Y | - | - | - |
| apertus | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| apertus1p5 | - | Y | Y | ? | ? | ? | Y | - | - | - |
| apertus1p5_text | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| arcee | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| aria | moe | Y | Y | ? | ? | ? | - | - | - | - |
| aria_text | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| audio-spectrogram-transformer | audio | Y | Y | - | - | - | - | - | - | - |
| audioflamingo3 | audio | Y | Y | - | - | - | - | - | - | - |
| axk1 | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| axk2 | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| baichuan | causal | Y | - | - | - | - | - | - | - | - |
| bailing_hybrid | causal, moe | Y | Y | - | - | - | - | - | - | - |
| bailing_moe | causal, moe | Y | Y | - | - | - | - | - | - | - |
| bamba | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| bart | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| beam | causal, moe | Y | Y | - | - | - | - | - | - | - |
| beit | vision | Y | Y | - | - | - | - | - | - | - |
| bert | - | Y | Y | - | - | - | - | - | - | - |
| bert-generation | - | Y | Y | - | - | - | - | - | - | - |
| big_bird | causal | Y | Y | - | - | - | - | - | - | - |
| bigbird_pegasus | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| biogpt | causal | Y | Y | - | - | - | - | - | - | - |
| bitnet | causal | Y | Y | - | - | - | - | - | - | - |
| blenderbot | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| blenderbot-small | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| blip | - | Y | - | - | - | - | - | - | - | - |
| blip-2 | - | Y | Y | - | - | - | - | - | - | - |
| bloom | causal | Y | - | - | - | - | - | - | - | - |
| blt | causal | Y | Y | - | - | - | - | - | - | - |
| bridgetower | vision | Y | Y | - | - | - | - | - | - | - |
| brumby | causal | Y | - | - | - | - | - | - | - | - |
| camembert | causal | Y | Y | - | - | - | - | - | - | - |
| canary | - | Y | Y | - | - | - | - | - | - | - |
| chatglm | - | Y | Y | - | - | - | - | - | - | - |
| chinese_clip | - | Y | Y | ? | ? | ? | Y | - | - | - |
| clap | - | Y | - | - | - | - | - | - | - | - |
| clip | - | Y | Y | Y | Y | Y | Y | - | - | - |
| clip_vision_model | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| clipseg | vision | Y | Y | - | - | - | - | - | - | - |
| clover_moe | moe | Y | Y | - | - | - | - | - | - | - |
| codegen | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| cohere | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| cohere2 | causal, dense, rope | Y | Y | ? | ? | ? | Y | - | - | - |
| cohere2_moe | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| cohere_asr_v2 | - | Y | - | - | - | - | - | - | - | - |
| cohere_compass | - | Y | Y | Y | Y | Y | Y | - | - | - |
| cohere_compass_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| conditional_detr | vision | Y | Y | - | - | - | - | - | - | - |
| convnext | vision | - | - | - | - | - | - | - | - | - |
| convnextv2 | vision | - | - | - | - | - | - | - | - | - |
| cpmant | causal | Y | - | - | - | - | - | - | - | - |
| ctrl | - | Y | Y | Y | Y | Y | - | - | - | - |
| cvt | vision | Y | Y | - | - | - | - | - | - | - |
| cwm | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| d_fine | vision | Y | Y | - | - | - | - | - | - | - |
| dab-detr | vision | Y | - | - | - | - | - | - | - | - |
| data2vec-audio | audio | Y | Y | - | - | - | - | - | - | - |
| data2vec-text | causal | Y | Y | - | - | - | - | - | - | - |
| data2vec-vision | vision | Y | Y | - | - | - | - | - | - | - |
| dbrx | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| deci | causal | Y | Y | - | - | - | - | - | - | - |
| decision_transformer | - | Y | Y | - | - | - | - | - | - | - |
| deepseek_ocr2 | moe | Y | Y | - | - | - | - | - | - | - |
| deepseek_v2 | causal, mla, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| deepseek_v3 | causal, mla, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| deepseek_v32 | causal, mla, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| deepseek_v4 | causal, moe | Y | - | - | - | - | - | - | - | - |
| deepseek_v41 | causal | Y | - | - | - | - | - | - | - | - |
| deepseek_vl | vision | Y | Y | ? | ? | ? | - | - | - | - |
| deepseek_vl_hybrid | - | Y | Y | - | - | - | - | - | - | - |
| deepseek_vl_v2 | causal, moe | Y | Y | - | - | - | - | - | - | - |
| deformable_detr | vision | Y | Y | - | - | - | - | - | - | - |
| deimv2 | vision | Y | Y | - | - | - | - | - | - | - |
| deit | vision | Y | Y | - | - | - | - | - | - | - |
| depth_anything | - | Y | Y | - | - | - | - | - | - | - |
| detr | vision | Y | Y | - | - | - | - | - | - | - |
| diffllama | causal | Y | Y | - | - | - | - | - | - | - |
| diffusion_gemma | - | Y | Y | Y | Y | Y | Y | - | - | - |
| dinov2 | - | Y | Y | - | - | - | - | - | - | - |
| dinov2_with_registers | - | Y | Y | - | - | - | - | - | - | - |
| dinov3_convnext | - | Y | - | - | - | - | - | - | - | - |
| dinov3_vit | - | Y | Y | - | - | - | - | - | - | - |
| doge | causal | Y | Y | - | - | - | Y | - | - | - |
| donut | - | Y | Y | - | - | - | - | - | - | - |
| dory | causal | Y | Y | - | - | - | - | - | - | - |
| dots1 | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| dots3_note | causal, moe | Y | Y | - | - | - | - | - | - | - |
| dots3_note_text | causal, moe | Y | Y | - | - | - | - | - | - | - |
| dots_ocr | causal | Y | Y | - | - | - | - | - | - | - |
| dpt | - | Y | Y | - | - | - | - | - | - | - |
| dream | - | Y | Y | - | - | - | - | - | - | - |
| electra | causal | Y | Y | - | - | - | - | - | - | - |
| emu3_text_model | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| ergo | causal | Y | Y | - | - | - | - | - | - | - |
| ernie | causal | Y | Y | - | - | - | - | - | - | - |
| ernie4_5 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| ernie4_5_moe | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| ernie4_5_moe_vl | moe, vision | Y | Y | ? | ? | ? | Y | - | - | - |
| ernie4_5_vl_moe | moe, vision | Y | Y | ? | ? | ? | Y | - | - | - |
| ernie5_5_moe | causal, moe | Y | - | - | - | - | - | - | - | - |
| exaone | causal | Y | Y | - | - | - | - | - | - | - |
| exaone4 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| exaone4_5 | - | Y | Y | Y | Y | Y | Y | - | - | - |
| exaone4_5_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| exaone_moe | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| falcon | causal | Y | Y | - | - | - | - | - | - | - |
| falcon_h1 | causal | Y | Y | - | - | - | - | - | - | - |
| falcon_mamba | causal, ssm | - | - | - | - | - | - | - | - | - |
| fast_vlm | - | Y | Y | ? | ? | ? | - | - | - | - |
| flava | - | Y | - | - | - | - | - | - | - | - |
| flex_olmo | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| flint | causal, moe | Y | - | Y | Y | Y | Y | - | - | - |
| florence2 | - | Y | Y | - | - | - | - | - | - | - |
| focalnet | vision | - | - | - | - | - | - | - | - | - |
| fsmt | - | Y | Y | - | - | - | Y | - | - | - |
| fun_asr_nano | - | Y | Y | - | - | - | - | - | - | - |
| fuyu | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| gemma | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma2 | causal, dense, rope | Y | - | Y | Y | Y | Y | - | - | - |
| gemma3 | vision | Y | Y | - | - | - | Y | - | - | - |
| gemma3_text | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma3n | - | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma3n_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma4 | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma4_assistant | causal | Y | - | - | - | - | - | - | - | - |
| gemma4_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma4_unified | - | Y | Y | Y | Y | Y | Y | - | - | - |
| gemma4_unified_assistant | causal | Y | - | - | - | - | - | - | - | - |
| gemma4_unified_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| gigachat3_5 | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| gigachat4 | causal, moe | Y | Y | - | - | - | Y | - | - | - |
| git | causal | Y | Y | - | - | - | - | - | - | - |
| glm | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| glm4 | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| glm4_moe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| glm4_moe_lite | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| glm4v | - | Y | Y | ? | ? | ? | Y | - | - | - |
| glm4v_moe | moe | Y | Y | ? | ? | ? | Y | - | - | - |
| glm4v_moe_text | moe | Y | Y | ? | ? | ? | Y | - | - | - |
| glm5_next | moe | Y | Y | - | - | - | - | - | - | - |
| glm_moe_dsa | causal, moe | Y | Y | - | - | - | - | - | - | - |
| glm_ocr | - | Y | Y | ? | ? | ? | Y | - | - | - |
| glmasr | - | Y | Y | Y | Y | Y | - | - | - | - |
| glpn | - | Y | Y | - | - | - | - | - | - | - |
| got_ocr2 | - | Y | Y | ? | ? | ? | - | - | - | - |
| gpt-sw3 | - | Y | Y | Y | Y | Y | - | - | - | - |
| gpt2 | - | Y | Y | Y | Y | Y | - | - | - | - |
| gpt_bigcode | causal | Y | Y | Y | Y | Y | - | - | - | - |
| gpt_neo | causal | Y | - | Y | Y | Y | - | - | - | - |
| gpt_neox | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| gpt_neox_japanese | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| gpt_oss | causal | Y | - | Y | Y | Y | Y | - | - | - |
| gpt_pangu | causal | Y | - | - | - | - | - | - | - | - |
| gptj | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| granite | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| granite4_vision | - | Y | Y | - | - | - | - | - | - | - |
| granite_docling | - | Y | Y | - | - | - | - | - | - | - |
| granite_speech | audio | Y | Y | - | - | - | - | - | - | - |
| granite_speech5_ctc | audio | Y | Y | - | - | - | - | - | - | - |
| granite_speech_plus | audio | Y | Y | - | - | - | - | - | - | - |
| granite_swa | causal | Y | - | ? | ? | ? | Y | - | - | - |
| granitemoe | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| granitemoe_swa | causal, moe | Y | - | ? | ? | ? | Y | - | - | - |
| granitemoehybrid | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| granitemoeshared | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| grinmoe | causal, moe | Y | Y | - | - | - | - | - | - | - |
| grounding-dino | vision | Y | - | - | - | - | - | - | - | - |
| groupvit | - | Y | - | - | - | - | - | - | - | - |
| helium | causal, dense, rope | Y | Y | ? | ? | ? | Y | - | - | - |
| hiera | vision | Y | - | - | - | - | - | - | - | - |
| hrm_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| hubert | audio | Y | Y | - | - | - | - | - | - | - |
| hunyuan_v1_dense | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| hunyuan_v1_moe | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| hunyuan_vl | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| hy_v3 | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| hy_v4 | causal, moe | Y | - | ? | ? | ? | Y | - | - | - |
| hy_v4_vl | moe, vision | Y | - | - | - | - | - | - | - | - |
| hymba | causal, moe | Y | Y | - | - | - | - | - | - | - |
| hyperclovax | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| hyperclovax_vision_v2 | - | Y | Y | - | - | - | - | - | - | - |
| idefics | - | Y | Y | - | - | - | - | - | - | - |
| idefics2 | - | Y | Y | Y | Y | Y | Y | - | - | - |
| idefics3 | - | Y | Y | ? | ? | ? | Y | - | - | - |
| ijepa | - | Y | Y | - | - | - | - | - | - | - |
| inkling2 | moe | Y | - | - | - | - | - | - | - | - |
| inkling2_loop | moe | Y | - | - | - | - | - | - | - | - |
| inkling2_loop_text | causal, moe | Y | - | - | - | - | - | - | - | - |
| inkling2_text | causal, moe | Y | - | - | - | - | - | - | - | - |
| inkling_mm_model | moe | Y | Y | Y | Y | Y | Y | - | - | - |
| inkling_text | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| instella | causal | Y | Y | - | - | - | - | - | - | - |
| instructblip | - | Y | Y | - | - | - | - | - | - | - |
| instructblipvideo | - | Y | Y | - | - | - | - | - | - | - |
| intern_s2_preview | moe | Y | Y | Y | Y | Y | Y | - | - | - |
| internlm | causal | Y | Y | - | - | - | - | - | - | - |
| internlm2 | causal | Y | Y | - | - | - | - | - | - | - |
| internlm3 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| interns1 | moe | Y | Y | Y | Y | Y | Y | - | - | - |
| interns2_mobius | - | Y | Y | Y | Y | Y | Y | - | - | - |
| internvl | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| internvl_chat | - | Y | - | - | - | - | - | - | - | - |
| iquest_q1 | causal, moe | Y | - | - | - | - | - | - | - | - |
| iquestcoder | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| iquestloopcoder | causal | Y | Y | - | - | - | - | - | - | - |
| jais2 | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| jamba | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| janus | - | Y | Y | ? | ? | ? | - | - | - | - |
| jet_nemotron | causal | Y | Y | Y | Y | Y | - | - | - | - |
| jetmoe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| jev | - | Y | Y | - | - | - | - | - | - | - |
| k2_horizon | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| kimi_k2 | causal, mla, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| kimi_k25 | moe | Y | Y | - | - | - | - | - | - | - |
| kimi_k3 | moe, vision | Y | - | - | - | - | - | - | - | - |
| kimi_linear | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| kimi_vl | moe, vision | Y | Y | - | - | - | - | - | - | - |
| klear | causal, moe | Y | Y | - | - | - | - | - | - | - |
| kolibri1 | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| kolibri1_1 | causal, moe | Y | Y | - | - | - | - | - | - | - |
| kosmos-2 | - | Y | Y | - | - | - | - | - | - | - |
| kosmos-2.5 | - | Y | Y | - | - | - | - | - | - | - |
| kyutai_speech_to_text | audio | Y | Y | ? | ? | ? | Y | - | - | - |
| laguna | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| lara_mini | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| lasr_ctc | - | Y | Y | - | - | - | - | - | - | - |
| layoutlm | - | Y | Y | - | - | - | - | - | - | - |
| layoutlmv3 | - | Y | Y | - | - | - | - | - | - | - |
| led | - | Y | Y | - | - | - | - | - | - | - |
| levit | vision | Y | - | - | - | - | - | - | - | - |
| lfm2 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| lfm2_moe | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| lfm2_vl | vision | Y | Y | ? | ? | ? | Y | - | - | - |
| lfm3 | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| lfm3_omni | - | Y | Y | ? | ? | ? | Y | - | - | - |
| lfm3_vl | vision | Y | Y | Y | Y | Y | Y | - | - | - |
| lightglue | - | Y | Y | - | - | - | - | - | - | - |
| lighton_ocr | - | Y | Y | ? | ? | ? | Y | - | - | - |
| llada2_moe | moe | Y | Y | - | - | - | - | - | - | - |
| llama | causal, dense, rope | Y | Y | Y | Y | Y | Y | Y | Y | Y |
| llama4 | moe, vision | Y | Y | Y | Y | Y | Y | - | - | - |
| llama4_text | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| llava | vision | Y | Y | ? | ? | ? | - | - | - | - |
| llava_next | vision | Y | Y | ? | ? | ? | - | - | - | - |
| llava_next_video | vision | Y | Y | ? | ? | ? | - | - | - | - |
| llava_onevision | - | Y | Y | ? | ? | ? | - | - | - | - |
| llava_onevision1_5 | - | Y | Y | - | - | - | - | - | - | - |
| llava_qwen2 | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| locateanything | - | Y | Y | - | - | - | - | - | - | - |
| longcat_flash | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| longllama | causal, dense, rope | Y | - | - | - | - | - | - | - | - |
| longt5 | - | Y | Y | - | - | - | - | - | - | - |
| lw_detr | vision | Y | Y | - | - | - | - | - | - | - |
| lxmert | - | Y | Y | - | - | - | - | - | - | - |
| m2m_100 | - | Y | Y | - | - | - | - | - | - | - |
| mage_vl | vision | Y | Y | Y | Y | Y | - | - | - | - |
| mamba | causal, ssm | - | - | - | - | - | - | - | - | - |
| mamba2 | causal, ssm | - | - | - | - | - | - | - | - | - |
| marian | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| marin | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| mask2former | - | Y | Y | - | - | - | - | - | - | - |
| maskformer | - | Y | - | - | - | - | - | - | - | - |
| mbart | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| megatron-bert | causal | Y | Y | - | - | - | - | - | - | - |
| mellum | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| mimo | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| mimo_v2 | causal, moe | Y | Y | - | - | - | - | - | - | - |
| mimo_v2_flash | causal, moe | Y | - | Y | Y | Y | Y | - | - | - |
| minicpm | causal | Y | Y | - | - | - | - | - | - | - |
| minicpm3 | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| minicpm5_moe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| minicpm_ocr | - | Y | Y | - | - | - | - | - | - | - |
| minicpm_sala | causal | Y | Y | - | - | - | - | - | - | - |
| minicpmo | - | Y | Y | ? | ? | ? | Y | - | - | - |
| minicpmv | - | Y | Y | - | - | - | - | - | - | - |
| minicpmv4_6 | - | Y | Y | - | - | - | - | - | - | - |
| minicpmv4_7 | - | Y | Y | - | - | - | - | - | - | - |
| minimax | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| minimax_m2 | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| minimax_m3_vl | moe, vision | Y | Y | Y | Y | Y | - | - | - | - |
| minimax_m3_vl_text | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| ministral | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| ministral3 | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| mistral | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| mistral3 | - | Y | Y | ? | ? | ? | Y | - | - | - |
| mistral_large4 | moe | Y | Y | - | - | - | - | - | - | - |
| mixtral | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| mllama | vision | Y | Y | - | - | - | Y | - | - | - |
| mllama_text_model | causal | Y | Y | - | - | - | Y | - | - | - |
| mobilellm | causal | Y | Y | - | - | - | - | - | - | - |
| mobilevit | vision | Y | Y | - | - | - | - | - | - | - |
| modernbert-decoder | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| molmo2 | - | Y | Y | - | - | - | - | - | - | - |
| molmo3 | - | Y | Y | - | - | - | - | - | - | - |
| moonshine | - | Y | Y | - | - | - | - | - | - | - |
| moonshine_streaming | - | Y | Y | - | - | - | - | - | - | - |
| moshi | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| moss | causal | Y | - | - | - | - | - | - | - | - |
| moss_transcribe_diarize | - | Y | Y | - | - | - | - | - | - | - |
| mpt | causal | Y | - | - | - | - | - | - | - | - |
| mt5 | - | Y | Y | - | - | - | - | - | - | - |
| muse_glimmer | - | Y | Y | Y | Y | Y | Y | - | - | - |
| musicflamingo | - | Y | Y | - | - | - | - | - | - | - |
| musicgen | - | Y | Y | - | - | - | - | - | - | - |
| musicgen_decoder | causal | Y | Y | - | - | - | - | - | - | - |
| musicgen_melody | - | Y | Y | - | - | - | - | - | - | - |
| musicgen_melody_decoder | causal | Y | Y | - | - | - | - | - | - | - |
| mvp | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| nanbeige | causal | Y | Y | - | - | - | - | - | - | - |
| nanochat | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| nemotron | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| nemotron-nas | causal | Y | Y | - | - | - | - | - | - | - |
| nemotron_asr_streaming | - | Y | Y | - | - | - | - | - | - | - |
| nemotron_h | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| nemotron_h_puzzle | causal | Y | Y | - | - | - | - | - | - | - |
| nemotron_labs_diffusion | - | Y | Y | - | - | - | - | - | - | - |
| nemotron_parse | - | Y | Y | - | - | - | - | - | - | - |
| nemotronh_nano_omni_reasoning_v3 | - | Y | Y | ? | ? | ? | - | - | - | - |
| olmo | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| olmo2 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| olmo3 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| olmo_hybrid | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| olmoe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| omniasr | - | Y | Y | - | - | - | - | - | - | - |
| omniasr_ctc | - | Y | Y | - | - | - | - | - | - | - |
| openai-gpt | - | Y | - | - | - | - | - | - | - | - |
| openvla | - | Y | Y | - | - | - | - | - | - | - |
| opt | causal | Y | Y | - | - | - | - | - | - | - |
| ouro | causal | Y | Y | - | - | - | - | - | - | - |
| ovis | - | Y | Y | - | - | - | - | - | - | - |
| ovis2 | - | Y | Y | Y | Y | Y | - | - | - | - |
| ovis2_5 | - | Y | Y | - | - | - | - | - | - | - |
| ovis2_6_moe | causal, moe | Y | Y | - | - | - | - | - | - | - |
| ovis2_6_next | causal, moe | Y | Y | - | - | - | - | - | - | - |
| owlv2 | vision | Y | Y | - | - | - | - | - | - | - |
| owlvit | vision | Y | Y | - | - | - | - | - | - | - |
| paddleocr_vl | vision | Y | Y | - | - | - | - | - | - | - |
| paligemma | - | Y | Y | - | - | - | - | - | - | - |
| parakeet_ctc | - | Y | Y | - | - | - | - | - | - | - |
| parakeet_rnnt | - | Y | Y | - | - | - | - | - | - | - |
| parakeet_tdt | - | Y | Y | - | - | - | - | - | - | - |
| param2moe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| pegasus | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| pegasus_x | - | Y | Y | - | - | - | - | - | - | - |
| persimmon | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| phi | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| phi3 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| phi3_v | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| phi3small | causal | Y | Y | - | - | - | - | - | - | - |
| phi4_multimodal | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| phi4mm | causal | Y | Y | - | - | - | - | - | - | - |
| phimoe | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| pix2struct | - | Y | Y | - | - | - | - | - | - | - |
| plamo3 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| plbart | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| pp_chart2table | - | Y | Y | ? | ? | ? | - | - | - | - |
| pp_doclayout_v2 | vision | Y | Y | - | - | - | - | - | - | - |
| pp_doclayout_v3 | vision | Y | Y | - | - | - | - | - | - | - |
| pp_doclayout_v4 | vision | Y | Y | - | - | - | - | - | - | - |
| pp_formulanet | - | Y | Y | - | - | - | - | - | - | - |
| pp_ocrv5_mobile_rec | - | Y | Y | - | - | - | - | - | - | - |
| pp_ocrv5_server_rec | - | Y | Y | - | - | - | - | - | - | - |
| pp_ocrv6_small_rec | - | Y | Y | - | - | - | - | - | - | - |
| pp_ocrv6_tiny_rec | - | Y | - | - | - | - | - | - | - | - |
| prophetnet | causal | Y | - | - | - | - | - | - | - | - |
| pvt | vision | Y | Y | - | - | - | - | - | - | - |
| pvt_v2 | vision | Y | - | - | - | - | - | - | - | - |
| qianfan_ocr | - | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen | - | Y | Y | - | - | - | - | - | - | - |
| qwen2 | causal, dense, rope | Y | Y | Y | Y | Y | Y | Y | Y | Y |
| qwen2_5_omni | - | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen2_5_vl | vision | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen2_5_vl_text | - | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen2_audio | audio | Y | Y | - | - | - | - | - | - | - |
| qwen2_moe | causal, moe, rope | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen2_vl | vision | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen2_vl_text | - | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen3 | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen3_5 | - | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen3_5_moe | moe | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen3_5_moe_text | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen3_5_text | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen3_asr | - | Y | Y | - | - | - | - | - | - | - |
| qwen3_moe | causal, moe, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen3_next | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen3_omni_moe | moe | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen3_vl | vision | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen3_vl_moe | moe, vision | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen4 | - | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4_dense | - | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4_dense_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4_exp | moe | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen4_exp_text | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen4_moe | moe | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen4_moe_text | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen4_text | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4dense | - | Y | Y | Y | Y | Y | Y | - | - | - |
| qwen4moe | moe | Y | Y | ? | ? | ? | Y | - | - | - |
| qwen_drive | - | Y | Y | ? | ? | ? | - | - | - | - |
| raon1_mini | causal, moe | Y | Y | - | - | - | - | - | - | - |
| recurrent_gemma | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| refinedWeb | causal | Y | Y | - | - | - | - | - | - | - |
| refinedWebModel | causal | Y | Y | - | - | - | - | - | - | - |
| reformer | - | Y | - | - | - | - | - | - | - | - |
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
| sam | - | Y | Y | - | - | - | - | - | - | - |
| sam2_video | - | Y | Y | - | - | - | - | - | - | - |
| sam_hq | - | Y | Y | - | - | - | - | - | - | - |
| sarvam_mla | causal, mla, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| sarvam_moe | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| sdar | causal | Y | Y | - | - | - | - | - | - | - |
| seamless_m4t | audio | Y | Y | - | - | - | - | - | - | - |
| seamless_m4t_v2 | audio | Y | Y | - | - | - | - | - | - | - |
| seed_oss | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| segformer | vision | Y | Y | - | - | - | - | - | - | - |
| seggpt | vision | Y | - | - | - | - | - | - | - | - |
| sensenova_loop | - | Y | Y | ? | ? | ? | Y | - | - | - |
| sew | - | Y | Y | - | - | - | - | - | - | - |
| sew-d | - | Y | - | - | - | - | - | - | - | - |
| siglip | - | Y | Y | ? | ? | ? | Y | - | - | - |
| siglip2 | - | Y | Y | ? | ? | ? | Y | - | - | - |
| smollm3 | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| smolvlm | - | Y | Y | ? | ? | ? | Y | - | - | - |
| solar_open | causal, moe | Y | Y | ? | ? | ? | Y | - | - | - |
| solar_open2 | causal, moe | Y | Y | - | - | - | - | - | - | - |
| spark2_5 | causal | Y | Y | - | - | - | - | - | - | - |
| speech_to_text | audio | Y | Y | - | - | - | - | - | - | - |
| speecht5 | audio | Y | - | - | - | - | - | - | - | - |
| stablelm | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| stablelm_epoch | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| starcoder2 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| step3p5 | causal, moe | Y | Y | - | - | - | Y | - | - | - |
| step3p7 | moe | Y | - | - | - | - | - | - | - | - |
| step5 | causal, moe | Y | - | - | - | - | - | - | - | - |
| step5_vl | moe, vision | Y | - | - | - | - | - | - | - | - |
| step_robotics | causal | Y | - | - | - | - | - | - | - | - |
| superglue | - | Y | - | - | - | - | - | - | - | - |
| swiftformer | vision | Y | - | - | - | - | - | - | - | - |
| swin | vision | Y | Y | - | - | - | - | - | - | - |
| swin2sr | vision | Y | - | - | - | - | - | - | - | - |
| swinv2 | vision | Y | - | - | - | - | - | - | - | - |
| switch_transformers | - | Y | Y | - | - | - | - | - | - | - |
| t5 | - | Y | Y | - | - | - | - | - | - | - |
| table-transformer | vision | Y | Y | - | - | - | - | - | - | - |
| telechat | causal | Y | Y | - | - | - | - | - | - | - |
| timesformer | - | Y | Y | - | - | - | - | - | - | - |
| trocr | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| trocr_vision | - | Y | Y | - | - | - | - | - | - | - |
| udop | - | Y | Y | - | - | - | - | - | - | - |
| umt5 | - | Y | Y | - | - | - | - | - | - | - |
| unispeech | audio | Y | Y | - | - | - | - | - | - | - |
| unispeech-sat | audio | Y | Y | - | - | - | - | - | - | - |
| unlimited-ocr | moe | Y | Y | - | - | - | - | - | - | - |
| unlimited_ocr | moe | Y | Y | - | - | - | - | - | - | - |
| upernet | vision | Y | - | - | - | - | - | - | - | - |
| vaultgemma | causal | Y | - | ? | ? | ? | Y | - | - | - |
| vibevoice_asr | - | Y | Y | - | - | - | - | - | - | - |
| video_llama_3 | - | Y | Y | - | - | - | - | - | - | - |
| video_llava | - | Y | Y | ? | ? | ? | - | - | - | - |
| videomae | - | Y | Y | - | - | - | - | - | - | - |
| vilt | - | Y | - | - | - | - | - | - | - | - |
| vipllava | - | Y | Y | ? | ? | ? | - | - | - | - |
| visual_bert | - | Y | Y | - | - | - | - | - | - | - |
| vit | vision | Y | Y | - | - | - | - | - | - | - |
| vit-hybrid | vision | Y | Y | - | - | - | - | - | - | - |
| vit_mae | - | Y | Y | - | - | - | - | - | - | - |
| vit_msn | - | Y | Y | - | - | - | - | - | - | - |
| vitmatte | vision | Y | - | - | - | - | - | - | - | - |
| vitpose | - | Y | Y | - | - | - | - | - | - | - |
| vits | - | Y | - | - | - | - | - | - | - | - |
| vivit | - | Y | Y | - | - | - | - | - | - | - |
| vjepa2 | - | Y | Y | - | - | - | - | - | - | - |
| voxtral | audio | Y | Y | ? | ? | ? | - | - | - | - |
| voxtral_realtime | - | Y | Y | - | - | - | - | - | - | - |
| wav2vec2 | audio | Y | Y | - | - | - | - | - | - | - |
| wav2vec2-bert | - | Y | Y | - | - | - | - | - | - | - |
| wav2vec2-conformer | - | Y | Y | - | - | - | - | - | - | - |
| wavlm | audio | Y | - | - | - | - | - | - | - | - |
| whisper | audio, causal | Y | Y | ? | ? | ? | Y | - | - | - |
| xclip | - | Y | Y | ? | ? | ? | Y | - | - | - |
| xglm | causal | Y | Y | - | - | - | - | - | - | - |
| xing4_0 | causal, moe | Y | Y | - | - | - | - | - | - | - |
| xlm | - | Y | - | - | - | - | - | - | - | - |
| xlm-roberta | causal | Y | Y | - | - | - | - | - | - | - |
| xlm-roberta-xl | causal | Y | Y | - | - | - | - | - | - | - |
| xlnet | - | Y | - | - | - | - | - | - | - | - |
| xlstm | causal | - | - | - | - | - | - | - | - | - |
| xmod | causal | Y | Y | - | - | - | - | - | - | - |
| xverse | causal | Y | Y | - | - | - | - | - | - | - |
| yi | causal, dense, rope | Y | Y | Y | Y | Y | Y | - | - | - |
| yolos | vision | Y | Y | - | - | - | - | - | - | - |
| youtu | causal | Y | Y | ? | ? | ? | Y | - | - | - |
| zamba | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| zamba2 | causal | Y | Y | Y | Y | Y | Y | - | - | - |
| zaya | causal, moe | Y | Y | Y | Y | Y | Y | - | - | - |
| zdtaichu5_0 | - | Y | Y | - | - | - | - | - | - | - |
| zoedepth | - | Y | Y | - | - | - | - | - | - | - |
