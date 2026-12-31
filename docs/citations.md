# Attributions and citations

[Project overview](../README.md)

## Attributions

* GPTQ: IST-DASLab, main-author: Elias Frantar, arXiv:2210.17323
* AWQ: main-authors: Lin, Ji and Tang, Jiaming and Tang, Haotian and Yang, Shang and Dang, Xingyu and Han, Song
* ParoQuant: Z-Lab, main-authors: Yesheng Liang, Haisheng Chen, Song Han, and Zhijian Liu. [Official implementation](https://github.com/z-lab/paroquant), [Paper](https://openreview.net/forum?id=1USeVjsKau)
* EoRA: Nvidia, main-author: Shih-Yang Liu, arXiv preprint arXiv:2410.21271.
* GAR: Intel, main-author: T Gafni, A Karnieli, Y Hanani, [Paper](https://openaccess.thecvf.com/content/CVPR2025W/eLVM/html/Gafni_Dual_Precision_Quantization_for_Efficient_and_Accurate_Deep_Neural_Networks_CVPRW_2025_paper.html)
* GPTAQ: Yale Intelligent Computing Lab, main-author: Yuhang Li, arXiv:2504.02692.
* Fast Hadamard Transform: [Dao-AILab/fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform), by Tri Dao, vendored into `gptqmodel_ext/hadamard/` under the BSD-3-Clause license. A copy of the license is included in `gptqmodel_ext/hadamard/LICENSE`.
* Swordfish Kernel: Blackwell (`>= sm100`) GPTQ/AWQ kernel from [AlpinDale](https://x.com/AlpinDale). [Paper](https://blog.alpindale.net/posts/swordfish/)
* NF12 / NyoomFloat12: [Together AI](https://www.together.ai/), from *"NyoomFloat12: Accelerating LLM Inference via Lossless 12-bit Weight Compression"* by Liberman, Fang, Zhang, Dao, and Fu (2026): the lossless 12-bit BF16 format, its escape coding, and the reference codec. NF12 inference kernels and the reference implementation are by [AlpinDale](https://x.com/AlpinDale) at [dphnAI/nf12](https://github.com/dphnAI/nf12), vendored into `gptqmodel_ext/nf12/` under the Apache-2.0 license with the original attribution headers. The AMD RDNA4 port in `gptqmodel_ext/nf12_hip/` is a GPT-QModel contribution that decodes the identical byte stream on gfx1200/gfx1201/gfx1250.
* QQQ: Meituan, main-author Ying Zhang, arXiv:2406.09904
* VPTQ: Microsoft, main-authors Yifei Liu et al., arXiv:2409.17066. [Official implementation](https://github.com/microsoft/VPTQ)
* **LLVQ** by Tycho F. A. van der Ouderaa, Mart van Baalen, Paul Whatmough and Markus Nagel introduced shape–gain quantization over Leech lattice shells for LLM weights. GPT-QModel uses native shell indexing and an approximate angular search. [Paper](https://arxiv.org/abs/2603.11021) · [LLVQ guide](llvq.md)
* **Tetra** by Pier-Jean Malandrino (Scub) introduced the 24-weight, 48-bit Leech-lattice codebook built from three Golay octads and a 64-state trellis, with a shared rank table and two gain levels. GPT-QModel implements the codec, rotation and GPTQ-style block pass clean-room from the paper in `gptqmodel/quantization/tetra_codec.py` and `gptqmodel/quantization/tetra.py`; no code was copied from the reference implementation. [Paper](https://arxiv.org/abs/2609.35465) · [Tetra guide](tetra.md)
* **FITQ** (Fewest-Instruction Trellis Quantization) by Morrowmake defines the weight format, its seven integer-only trellis code types and the normative decoder ([specification](https://github.com/Morrowmake/fitq), CC BY 4.0; reference decoder Apache-2.0). GPT-QModel implements the decoder from `FORMAT.md` and its own encoder, since the format's converter is unpublished.
* **CDQuant** by Pranav Ajit Nair and Arun Sai Suggala introduced greedy coordinate descent for low-bit LLM weight quantization. GPT-QModel independently implements the method from the published research. [Paper](https://arxiv.org/abs/2406.17542) · [GPT-QModel guide](cdquant.md)
* **RPTQ** by Zhihang Yuan, Lin Niu, Jiawei Liu, Wenyu Liu, Xinggang Wang, Yuzhang Shang, Guangyu Sun, Qiang Wu, Jiaxiang Wu, and Bingzhe Wu introduced channel reordering and per-cluster affine activation/weight quantization. GPT-QModel independently implements the linear-level method and its own `rptq-cluster-v1` storage layout; no code was copied from the authors' repository. [Paper](https://arxiv.org/abs/2304.01089v4) · [Reference implementation](https://github.com/hahnyuan/RPTQ4LLM) · [GPT-QModel guide](rptq.md)

* **AQLM** by Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko, and Dan Alistarh introduced additive vector quantization for extreme LLM compression. GPT-QModel implements the method clean-room from the paper and the published Hugging Face container layout. [Paper](https://arxiv.org/abs/2401.06118v4) · [Reference implementation](https://github.com/Vahe1994/AQLM) · [AQLM guide](aqlm.md)
* **KronQ** by Donghyun Lee, Yuhang Li, Ruokai Yin, and Priyadarshini Panda introduced bidirectional incoherence processing over Kronecker-factored activation and output-gradient Hessians. GPT-QModel implements the method clean-room from the published research; no code was copied from the reference repository. [Paper](https://arxiv.org/abs/2607.07964) · [Reference implementation](https://github.com/Intelligent-Computing-Lab-Panda/KronQ) · [GPT-QModel guide](kronq.md)
* **OWQ** by Changhun Lee, Jungyu Jin, Taesu Kim, Hyungjun Kim, and Eunhyeok Park introduced outlier-aware mixed-precision weight quantization with high-precision weak columns and GPTQ-style compensation. GPT-QModel independently implements the post-training method and its own `owq-v1` storage layout; no reference code or checkpoint layout was copied. [Paper](https://arxiv.org/abs/2306.02272v4) · [Reference implementation](https://github.com/xvyaward/owq) · [OWQ guide](owq.md)
* **MixLLM** by Zhen Zheng, Xiaonan Song, and Chuanjie Liu introduced global bit allocation across output channels based on their importance. GPT-QModel independently implements the selection method from §3.2 with weight-only W4/W8 quantization and its own `mixllm-v1` layout. [Paper](https://arxiv.org/abs/2412.14590v2) · [Reference implementation](https://github.com/microsoft/MixLLM) · [MixLLM guide](mixllm.md)
* **QUIK** by Saleh Ashkboos, Ilia Markov, Elias Frantar, Tingxuan Zhong, Xincheng Wang, Jie Ren, Torsten Hoefler, and Dan Alistarh introduced mixed-precision weight quantization with full-precision activation-sensitive columns, GPTQ-style error feedback, and static row-sum correction for 4-bit activations. GPT-QModel independently implements the method from the paper and defines its own `quik-v1` storage layout; no reference code or checkpoint layout was copied. [Paper](https://arxiv.org/abs/2310.09259v2) · [Reference implementation](https://github.com/IST-DASLab/QUIK) · [QUIK guide](quik.md)
* **SqueezeLLM** by Sehoon Kim, Coleman Hooper, Amir Gholami, Zhen Dong, Xiuyu Li, Sheng Shen, Michael W. Mahoney, and Kurt Keutzer introduced sensitivity-weighted non-uniform quantization with a dense-and-sparse weight representation. GPT-QModel independently implements the method from the paper. [Paper](https://arxiv.org/abs/2306.07629v4) · [Reference implementation](https://github.com/SqueezeAILab/SqueezeLLM) · [SqueezeLLM guide](squeezellm.md)
* **SliM-LLM** by Wei Huang, Haotong Qin, Yangdong Liu, Yawei Li, Qinshuo Liu, Xianglong Liu, Luca Benini, Michele Magno, Shiming Zhang, and Xiaojuan Qi introduced salience-determined bit allocation (SBA) and salience-weighted quantizer calibration (SQC) for mixed-precision LLM quantization. GPT-QModel independently implements the method and defines its own `slim-llm-v1` checkpoint layout. [Paper](https://arxiv.org/abs/2405.14917v2) · [Reference implementation](https://github.com/Aaronhuang-778/SliM-LLM) · [SliM-LLM guide](slim-llm.md)
* **SpQR** by Tim Dettmers, Ruslan Svirschevski, Vage Egiazarian, Denis Kuznedelev, Elias Frantar, Saleh Ashkboos, Alexander Borzunov, Torsten Hoefler, and Dan Alistarh introduced a sparse-quantized representation for near-lossless LLM weight compression. GPT-QModel independently implements the method and defines its own `spqr-v1` checkpoint layout. [Paper](https://arxiv.org/abs/2306.03078) · [Reference implementation](https://github.com/Vahe1994/SpQR) · [SpQR guide](spqr.md)
* **ReCast** by Zi Yang, Naigang Wang, and Penghang Yin introduced error-compensating weight shaping with prefix rescaling for ultra-low-bit weight-only quantization. GPT-QModel independently implements the published algorithm and its own `recast-uniform-v1` storage layout; no reference code was copied. [Paper](https://arxiv.org/abs/2612.19368) · [GPT-QModel guide](recast.md)
* **AAAC** by Beshr IslamBouli and David Jin introduced activation-aware adaptive codebook quantization with two shared codebooks selected per weight group. GPT-QModel independently implements the published algorithm and defines its own `aaac-v1` checkpoint layout. [Paper](https://arxiv.org/abs/2605.08692v2) · [GPT-QModel guide](aaac.md)
* **AffineQuant** by Yuexiao Ma, Huixia Li, Xiawu Zheng, Feng Ling, Xuefeng Xiao, Rui Wang, Shilei Wen, Fei Chao, and Rongrong Ji introduced equivalent affine transformation quantization with a gradual mask for invertible transforms. GPT-QModel independently implements the published algorithm and its own `affinequant-v1` storage layout; no reference code was copied. [Paper](https://arxiv.org/abs/2403.12544v1) · [Reference implementation](https://github.com/bytedance/AffineQuant) · [GPT-QModel guide](affinequant.md)
* **FlatQuant** by Yuxuan Sun, Ruikang Liu, Haoli Bai, Han Bao, Kang Zhao, Yuening Li, Jiaxin Hu, Xianzhi Yu, Lu Hou, Chun Yuan, Xin Jiang, Wulong Liu, and Jun Yao introduced learnable Kronecker-factored affine transformations and clipping for block-wise weight and activation quantization. GPT-QModel independently implements the published algorithm and its own `flatquant-v1` storage layout; no reference code was copied. [Paper](https://arxiv.org/abs/2410.09426v4) · [Reference implementation](https://github.com/ruikangliu/FlatQuant) · [GPT-QModel guide](flatquant.md)
* **DuQuant** by Haokun Lin, Haobo Xu, Yichen Wu, Jingzhi Cui, Yingtao Zhang, Linzhan Mou, Linqi Song, Zhenan Sun, and Ying Wei introduced dual rotation and permutation transformations for 4-bit weight-activation quantization. GPT-QModel independently implements the published algorithm and defines its own `duquant-v1` storage layout; no reference code was copied. [Paper](https://arxiv.org/abs/2406.01721v3) · [Reference implementation](https://github.com/Hsu1023/DuQuant) · [GPT-QModel guide](duquant.md)
* **GPTVQ** by Mart van Baalen, Andrey Kuzmin, Ivan Koryakovskiy, Markus Nagel, Peter Couperus, Cedric Bastoul, Eric Mahurin, Tijmen Blankevoort, and Paul Whatmough introduced an extension of GPTQ to vector quantization of LLM weights. GPT-QModel independently implements the two-dimensional variant and defines its own `gptvq-d2-v1` checkpoint layout. [Paper](https://arxiv.org/abs/2402.15319v2) · [Reference implementation](https://github.com/Qualcomm-AI-research/gptvq) · [GPT-QModel guide](gptvq.md)
* **FTQ** (Flexible Trellis Quantization) by Feiteng Li defines the fractional-rate split trellis and FTQ v1 interchange format. GPT-QModel implements its own encoder and decoder from the published format. [Project](https://github.com/lifeiteng/FTQ) · [Author citation](https://github.com/lifeiteng/FTQ/blob/main/CITATION.cff) · [FTQ guide](ftq.md)
* MACaQ: Huawei CSL, main-authors Lorenz K. Muller, Philippe Bich, Chiara Boretti, Hyun-Min Chang, Jiawei Zhuang, and Lukas Cavigelli. [Official implementation](https://github.com/huawei-csl/MACaQ), [Paper](https://arxiv.org/abs/2611.10649)
* **SINQ** by Lorenz K. Muller, Philippe Bich, Jiawei Zhuang, Ahmet Celik, Luca Benfenati, and Lukas Cavigelli introduced the Sinkhorn-normalized calibration-free weight quantization used by GPT-QModel's `gptqmodel/quantization/sinq.py`. The implementation is clean-room from the paper; no code was copied from the authors' Apache-2.0 reference repository. The optional NF4 codebook is the NormalFloat4 table from **QLoRA** (Dettmers et al., [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)); the optional NF3 codebook is the 3-bit asymmetric floating-point table from **AFPQ** (Guo et al., [arXiv:2311.01792](https://arxiv.org/abs/2311.01792)). [Paper](https://arxiv.org/abs/2509.22944) · [Reference implementation](https://github.com/huawei-csl/SINQ) · [SINQ guide](sinq.md)
* **QTIP** by Albert Tseng, Qingyao Sun, David Hou, and Christopher De Sa introduced the bitshift trellis that underlies EXL3. CPTC uses QTIP's tail-biting construction. [Paper](https://arxiv.org/abs/2406.11235) · [Reference implementation](https://github.com/Cornell-RelaxML/qtip) · [ExLlamaV3 quantization](https://github.com/turboderp-org/exllamav3#exl3-quantization)
* **CPTC** by Muhammed Fatih Balın introduced the computed permutation decoder and small codebook used by GPT-QModel's CPTC implementation. [Paper](https://arxiv.org/abs/2611.22019) · [CPTC guide](cptc.md)
* **YAQA** by Albert Tseng, Zhaofeng Sun, and Christopher De Sa introduced the Hessian sketches and two-sided adaptive rounding used in GPT-QModel's calibrated CPTC path. [Paper](https://arxiv.org/abs/2505.22988) · [Reference implementation](https://github.com/Cornell-RelaxML/yaqa-quantization) · [CPTC calibration](cptc.md#yaqa-calibration)
* Norm Tweaking: Liang Li, Qingyuan Li, Bo Zhang, and Xiangxiang Chu, [paper](https://arxiv.org/abs/2309.02784)
* FOEM: Zheng, Xingyu and Qin, Haotong and Li, Yuye and Chu, Haoran and Wang, Jiakai and Guo, Jinyang and Magno, Michele and Liu, Xianglong [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/40123)
* **Iterative-GPTQ** by Junhao Zhang introduced alternating GPTQ code updates and joint group-scale fitting with independent acceptance for each output row. [Paper](https://doi.org/10.5281/zenodo.25743846) · [Code](https://github.com/bryanzhang/Iterative-GPTQ) · [Usage](iterative-gptq.md)
* **JointQ** by Keiji Kimura and Yuma Ichikawa (Fujitsu Limited) introduced the coupled group-scale and integer refinement used by GPT-QModel's `gptqmodel/quantization/jointq.py`. The implementation is clean-room from the paper; no code was copied from the authors' MIT-licensed OneComp library. [Paper](https://arxiv.org/abs/2611.20384) · [Reference implementation](https://github.com/FujitsuResearch/OneCompression) · [JointQ guide](jointq.md)
* **Qronos** by Shihao Zhang, Haoyu Zhang, Ian Colbert, and Rayan Saab introduced the first-code and damped-tail rounding solver used by GPT-QModel's `gptqmodel/quantization/qronos.py`. The implementation is clean-room from the paper; no code was copied from the authors' BSD-3-Clause Brevitas implementation. [Paper](https://arxiv.org/abs/2505.11695v3) · [Reference implementation](https://github.com/i-colbert/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/qronos.py) · [Qronos guide](qronos.md)
* **QESC / EAC-MoE** by Yuanteng Chen, Yuantian Shao, Peisong Wang, and Jian Cheng introduced Quantization with Expert-Selection Calibration for MoE models. GPT-QModel independently implements the Top-K MSE objective in `gptqmodel/quantization/qesc.py` with a frozen teacher and uses standard GPTQ packing for experts. [Paper](https://arxiv.org/abs/2508.01625v1) · [ACL 2025](https://aclanthology.org/2025.acl-long.633/) · [QESC guide](qesc.md)
* **DRQ** by Yanlong Zhao, Xiaoyuan Cheng, Huihang Liu, Baihua He, Xinyu Zhang, Harrison Bo Hua Zhu, Wenlong Chen, Li Zeng, and Zhuo Sun introduced distributionally robust integer-code refinement for low-bit LLM quantization. GPT-QModel implements the method from the paper in `gptqmodel/quantization/drq.py`; no author reference code was located, so the reference revision, license, and byte parity are UNKNOWN. [Paper](https://arxiv.org/abs/2610.11226v1) · [DRQ guide](drq.md)
* **OSAQ** by Zhikai Li, Zhen Dong, Xuewen Liu, Jing Zhang, and Qingyi Gu introduced low-curvature outlier self-absorption before weight quantization. GPT-QModel implements the published algorithm clean-room in `gptqmodel/quantization/osaq.py`; no author reference code was located, so the reference revision, license, and byte parity are UNKNOWN. [Paper](https://arxiv.org/abs/2605.04738v2) · [ICML 2026](https://proceedings.mlr.press/v306/li26aj.html) · [OSAQ guide](osaq.md)
* **SignRound** by Wenhua Cheng, Weiwei Zhang, Haihao Shen, Yiyang Cai, Xin He, Kaokao Lv, and Yi Liu introduced sign-based rounding and clipping optimization. GPT-QModel independently implements the solver in `gptqmodel/quantization/signround.py` for individual linear layers and uses GPTQ checkpoint packing. [Paper](https://arxiv.org/abs/2309.05516v5) · [Reference implementation](https://github.com/intel/auto-round) · [SignRound guide](signround.md)
* **QuantEase** by Kayhan Behdin, Ayan Acharya, Aman Gupta, Qingquan Song, Siyu Zhu, Sathiya Keerthi, and Rahul Mazumder introduced cyclic coordinate descent for layer-wise weight quantization. GPT-QModel independently implements the plain solver in `gptqmodel/quantization/quantease.py` and uses GPTQ checkpoint packing. [Paper](https://arxiv.org/abs/2309.01885v2) · [Reference implementation](https://github.com/linkedin/QuantEase) · [QuantEase guide](quantease.md)
* **TSGO** by Junhan Kim, Gukryeol Lee, Seungwoo Son, Jeewook Kim, and Yongkweon Jeon introduced the two-stage grid optimization used by GPT-QModel's `gptqmodel/quantization/tsgo.py`. The implementation is clean-room from the paper; no official or third-party code was copied. [Paper](https://arxiv.org/abs/2602.02126) · [ICASSP 2026](https://doi.org/10.1109/ICASSP55912.2026.11464464) · [TSGO guide](tsgo.md)
* **MagR** by Aozhong Zhang, Naigang Wang, Yanxia Deng, Xin Li, Zi Yang, and Penghang Yin introduced the calibration-Hessian weight-magnitude preprocessing used by GPT-QModel's `gptqmodel/quantization/magr.py` before GPTQ or RTN grid fitting. The implementation is clean-room from the paper; no code was copied from the authors' MIT-licensed repository. [Paper](https://arxiv.org/abs/2406.00800v2) · [NeurIPS 2024](https://doi.org/10.52202/079017-2702) · [Reference implementation](https://github.com/AozhongZhang/MagR) · [MagR guide](magr.md)
* **Astro** by Xi Chen, Ming Li, Junxi Li, Changsheng Li, Peisong Wang, Lizhong Ding, Ye Yuan, and Guoren Wang introduced activation-guided group l-infinity regularization for outlier-robust LLM post-training quantization. GPT-QModel implements the solver independently in `gptqmodel/quantization/astro.py` before GPTQ or RTN grid fitting. [Paper](https://arxiv.org/abs/2602.07596v1) · [Astro guide](astro.md)
* **TesseraQ** by Yuhang Li and Priyadarshini Panda introduced block-level reconstruction with progressive adaptive rounding and learned dequantization scales. GPT-QModel implements the method clean-room from the paper and records the reference behaviour differences in its guide; no reference code was copied. [Paper](https://arxiv.org/abs/2410.19103v1) · [Reference implementation](https://github.com/Intelligent-Computing-Lab-Panda/TesseraQ) · [TesseraQ guide](tesseraq.md)
* **VQRound** by Yuli Zhou, Qingxuan Chen, Luca Benini, Guolei Sun, and Yawei Li introduced vectorized reparameterization of adaptive rounding for LLM quantization. GPT-QModel independently implements the paper's initialization and hardening stages in `gptqmodel/quantization/vqround.py` and exports standard GPTQ checkpoints. [Paper](https://arxiv.org/abs/2602.02151v1) · [Reference implementation](https://github.com/zhoustan/VQRound) · [VQRound guide](vqround.md)
* **QEP** by Yamato Arai and Yuma Ichikawa (NeurIPS 2025) introduced layer-wise quantization error propagation. [Paper](https://arxiv.org/abs/2504.09629) · [OneCompression documentation](https://fujitsuresearch.github.io/OneCompression/algorithms/qep/)
* **LPCD** by Yuma Ichikawa, Yudai Fujimoto, and Akira Sakai introduced relaxed submodule optimization followed by layer-wise quantization. [Paper](https://arxiv.org/abs/2512.01546) · [OneCompression documentation](https://fujitsuresearch.github.io/OneCompression/algorithms/lpcd/)
* **MDBF** by Yuma Ichikawa, Yoshihiko Fujisawa, Yudai Fujimoto, Akira Sakai, and Katsuki Fujisawa introduced multi-envelope double-binary factors. GPT-QModel independently implements these three methods from the published research. [Paper](https://arxiv.org/abs/2512.24545) · [GPT-QModel guide](onecompression-ptq.md)
* **MoEQuant** by Zhixuan Chen, Xing Hu, Dawei Yang, Zukang Xu, Xu Chen, Zhihang Yuan, Sifan Zhou, and Jiangyong Yu introduced Expert-Balanced Self-Sampling (EBSS) and Affinity-Guided Quantization (AGQ). GPT-QModel implements the paper's EBSS search (Algorithm 1, Eqs. 3-4 and 13) and AGQ (Eqs. 18-19) clean-room in `gptqmodel/utils/ebss.py` and `gptqmodel/utils/moe_affinity.py`. [Paper](https://arxiv.org/abs/2505.03804) · [PMLR](https://proceedings.mlr.press/v267/chen25aa.html) · [Official implementation](https://github.com/chenzx921020/MoEQuant) · [Later release](https://github.com/Strandding/MoEQuant) (behaviour reference only; no code copied) · [MoEQuant guide](moequant.md)
* GSQ: [IST-DASLab's GSQ paper](https://arxiv.org/abs/2604.18556) and [reference implementation](https://github.com/IST-DASLab/GSQ), by Alireza Dadgarnia, Soroush Tabesh, Mahdi Nikdan, Michael Helcig, Eldar Kurtić, Max Kleinegger, and Dan Alistarh. The optional local refinement and staged Llama training in GPT-QModel are adaptations of this work.
* RCO: [IST-DASLab's RCO paper](https://arxiv.org/abs/2605.00649) and [reference implementation](https://github.com/IST-DASLab/RCO), by Michael Helcig and Dan Alistarh. `gptqmodel/quantization/rco.py` and the `scripts/gsq_paper/rco_*.py` drivers are a port of this work.
* **LeapQuant** by Yi Pan, Haocheng Xi, Kan Zhu, Xingyang Li, Yibo Wu, Mayank Mishra, Hongtao Zhang, William X. Zheng, Baris Kasikci, Song Han, Kurt Keutzer, Rishabh Iyer, and Ion Stoica introduced per-window recurrent-state quantization and Compensator Tokens used by GPT-QModel's `gptqmodel/utils/leapquant.py`. [Paper](https://arxiv.org/abs/2609.38166) · [Official implementation](https://github.com/leapquant/LeapQuant) · [LeapQuant guide](leapquant.md)
* **TurboQuant** by Amir Zandieh, Majid Daliri, Majid Hadian and Vahab Mirrokni introduced the rotated Lloyd-Max and one-bit QJL residual constructions used by GPT-QModel's `gptqmodel/utils/turboquant.py`. The implementation is clean-room from the paper; no code was copied from public implementations. [Paper](https://arxiv.org/abs/2504.19874) · [TurboQuant guide](turboquant.md)
* **G²PTQ** by Ruikang Liu, Haoli Bai, Yuxuan Sun, Qian Zhang, Wenzheng Cai, Yanqi Hao, Feiyu Wang, Weidong Zhong, Zhuang Wang, Tong Yang, and Xiangsheng Zhou introduced the block-refresh first-order gradient compensation with a per-row trust region used by GPT-QModel's `gptqmodel/quantization/g2ptq.py`. The implementation is clean-room from the paper. [Paper](https://arxiv.org/abs/2609.31009) · [G²PTQ guide](g2ptq.md)
* **TWLA** by Zhixiong Zhao, Zukang Xu, Zhixuan Chen, Xing Hu, Zhe Jiang, and Dawei Yang introduced E2M-ATQ, KOTMS, and ILA-AMP, implemented clean-room in `gptqmodel/quantization/twla.py`, `gptqmodel/nn_modules/qlinear/twla.py`, and `gptqmodel/looper/twla_processor.py`. No code was copied from the authors' reference repository. [Paper](https://arxiv.org/abs/2606.13054) · [Reference implementation](https://github.com/Kishon-zzx/TWLA) · [TWLA guide](twla.md)
* **ResComp** by Shuaiting Li, Juncan Deng, Kedong Xu, Rongtao Deng, Hong Gu, Minghan Jiang, Haibin Shen, and Kejie Huang introduced the compensation-aware error objective used by GPT-QModel's `gptqmodel/quantization/rescomp.py`. The implementation is clean-room from the paper; no code was copied from the authors' reference repository. [Paper](https://arxiv.org/abs/2604.07955) · [Reference implementation](https://github.com/list0830/ResComp) · [ResComp guide](rescomp.md)
* **OmniQuant** by Wenqi Shao, Mengzhao Chen, Zhaoyang Zhang, Peng Xu, Lirui Zhao, Zhiqian Li, Kaipeng Zhang, Peng Gao, Yu Qiao, and Ping Luo introduced learnable weight clipping and equivalent linear transformations for block-wise calibration. GPT-QModel implements the method clean-room from the paper; no reference code was copied. [Paper](https://arxiv.org/abs/2308.13137v3) · [Reference implementation](https://github.com/OpenGVLab/OmniQuant) · [OmniQuant guide](omniquant.md)
* **FEED** by Houji Wen, Jiangyong Yu, Yuan Cheng, Zukang Xu, Zhixuan Chen, Xing Hu, Jian Yang, Jun Li, and Dawei Yang introduced router-derived synthetic calibration for MoE quantization. GPT-QModel independently implements the paper’s vector construction, RMSNorm transform, router verification, and thresholded calibration augmentation in `gptqmodel/quantization/feed.py` and `gptqmodel/looper/feed_runtime.py`. [Paper](https://arxiv.org/abs/2612.29854v1) · [FEED guide](feed.md)

## Citations

```bibtex
# GPT-QModel
@misc{qubitium2024gptqmodel,
  author = {ModelCloud.ai and qubitium@modelcloud.ai},
  title = {GPT-QModel},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/modelcloud/gptqmodel}},
  note = {Contact: qubitium@modelcloud.ai},
  year = {2024},
}

# CDQuant
@inproceedings{nair2024cdquant,
  title={{CDQuant}: Greedy Coordinate Descent for Accurate {LLM} Quantization},
  author={Nair, Pranav Ajit and Suggala, Arun Sai},
  booktitle={NeurIPS 2024 Workshops: Compression},
  year={2024},
  url={https://arxiv.org/abs/2406.17542}
}

# RPTQ
@article{yuan2023rptq,
  title={{RPTQ}: Reorder-based Post-training Quantization for Large Language Models},
  author={Yuan, Zhihang and Niu, Lin and Liu, Jiawei and Liu, Wenyu and Wang, Xinggang and Shang, Yuzhang and Sun, Guangyu and Wu, Qiang and Wu, Jiaxiang and Wu, Bingzhe},
  journal={arXiv preprint arXiv:2304.01089},
  year={2023},
  url={https://arxiv.org/abs/2304.01089v4}
}

# AQLM
@inproceedings{egiazarian2024aqlm,
  title={Extreme Compression of Large Language Models via Additive Quantization},
  author={Egiazarian, Vage and Panferov, Andrei and Kuznedelev, Denis and Frantar, Elias and Babenko, Artem and Alistarh, Dan},
  booktitle={Proceedings of the 41st International Conference on Machine Learning},
  series={Proceedings of Machine Learning Research},
  volume={235},
  pages={12284--12303},
  publisher={PMLR},
  year={2024},
  url={https://proceedings.mlr.press/v235/egiazarian24a.html}
}

# KronQ
@article{lee2026kronq,
  title={{KronQ}: {LLM} Quantization via Kronecker-Factored Hessian},
  author={Lee, Donghyun and Li, Yuhang and Yin, Ruokai and Panda, Priyadarshini},
  journal={arXiv preprint arXiv:2607.07964},
  year={2026}
}

# OWQ
@inproceedings{lee2024owq,
  title={{OWQ}: Outlier-Aware Weight Quantization for Efficient Fine-Tuning and Inference of Large Language Models},
  author={Lee, Changhun and Jin, Jungyu and Kim, Taesu and Kim, Hyungjun and Park, Eunhyeok},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2024},
  url={https://arxiv.org/abs/2306.02272}
}

# MixLLM
@inproceedings{zheng2026mixllm,
  title={{MixLLM}: {LLM} Quantization with Global Mixed-precision between Output-features and Highly-efficient System Design},
  author={Zheng, Zhen and Song, Xiaonan and Liu, Chuanjie},
  booktitle={Proceedings of Machine Learning and Systems},
  year={2026},
  url={https://arxiv.org/abs/2412.14590v2}
}

# QUIK
@article{ashkboos2023quik,
  title={{QUIK}: Towards End-to-End 4-Bit Inference on Generative Large Language Models},
  author={Ashkboos, Saleh and Markov, Ilia and Frantar, Elias and Zhong, Tingxuan and Wang, Xincheng and Ren, Jie and Hoefler, Torsten and Alistarh, Dan},
  journal={arXiv preprint arXiv:2310.09259},
  year={2023},
  url={https://arxiv.org/abs/2310.09259v2}
}

# SqueezeLLM
@inproceedings{kim2024squeezellm,
  title={{SqueezeLLM}: {Dense-and-Sparse} Quantization},
  author={Kim, Sehoon and Hooper, Coleman Richard Charles and Gholami, Amir and Dong, Zhen and Li, Xiuyu and Shen, Sheng and Mahoney, Michael W. and Keutzer, Kurt},
  booktitle={Proceedings of the 41st International Conference on Machine Learning},
  pages={23901--23923},
  year={2024},
  url={https://proceedings.mlr.press/v235/kim24f.html}
}

# SliM-LLM
@inproceedings{huang2025slimllm,
  title={{SliM-LLM}: Salience-Driven Mixed-Precision Quantization for Large Language Models},
  author={Huang, Wei and Qin, Haotong and Liu, Yangdong and Li, Yawei and Liu, Qinshuo and Liu, Xianglong and Benini, Luca and Magno, Michele and Zhang, Shiming and Qi, Xiaojuan},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning},
  pages={25672--25692},
  year={2025},
  url={https://proceedings.mlr.press/v267/huang25aa.html}
}

# SpQR
@misc{dettmers2023spqr,
  title         = {{SpQR}: A Sparse-Quantized Representation for Near-Lossless {LLM} Weight Compression},
  author        = {Dettmers, Tim and Svirschevski, Ruslan and Egiazarian, Vage and Kuznedelev, Denis and Frantar, Elias and Ashkboos, Saleh and Borzunov, Alexander and Hoefler, Torsten and Alistarh, Dan},
  year          = {2023},
  eprint        = {2306.03078},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2306.03078}
}

# ReCast
@misc{yang2026recast,
  title         = {{ReCast}: Error-Compensating Weight Shaping for Ultra-Low-Bit Quantization},
  author        = {Yang, Zi and Wang, Naigang and Yin, Penghang},
  year          = {2026},
  eprint        = {2612.19368},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.19368}
}

# AAAC
@misc{islambouli2026aaac,
  title         = {{AAAC}: Activation-Aware Adaptive Codebooks for 4-bit {LLM} Weight Quantization},
  author        = {IslamBouli, Beshr and Jin, David},
  year          = {2026},
  eprint        = {2605.08692},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2605.08692v2}
}

# AffineQuant
@inproceedings{ma2024affinequant,
  title={{AffineQuant}: Affine Transformation Quantization for Large Language Models},
  author={Ma, Yuexiao and Li, Huixia and Zheng, Xiawu and Ling, Feng and Xiao, Xuefeng and Wang, Rui and Wen, Shilei and Chao, Fei and Ji, Rongrong},
  booktitle={The Twelfth International Conference on Learning Representations},
  year={2024},
  url={https://arxiv.org/abs/2403.12544v1}
}

# FlatQuant
@inproceedings{sun2025flatquant,
  title={{FlatQuant}: Flatness Matters for {LLM} Quantization},
  author={Sun, Yuxuan and Liu, Ruikang and Bai, Haoli and Bao, Han and Zhao, Kang and Li, Yuening and Hu, Jiaxin and Yu, Xianzhi and Hou, Lu and Yuan, Chun and Jiang, Xin and Liu, Wulong and Yao, Jun},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning},
  series={Proceedings of Machine Learning Research},
  volume={267},
  pages={57587--57613},
  year={2025},
  url={https://proceedings.mlr.press/v267/sun25l.html}
}

# DuQuant
@inproceedings{lin2024duquant,
  title={{DuQuant}: Distributing Outliers via Dual Transformation Makes Stronger Quantized {LLMs}},
  author={Lin, Haokun and Xu, Haobo and Wu, Yichen and Cui, Jingzhi and Zhang, Yingtao and Mou, Linzhan and Song, Linqi and Sun, Zhenan and Wei, Ying},
  booktitle={Advances in Neural Information Processing Systems},
  year={2024},
  url={https://arxiv.org/abs/2406.01721v3}
}

# GPTVQ
@misc{vanbaalen2024gptvq,
  title        = {{GPTVQ}: The Blessing of Dimensionality for {LLM} Quantization},
  author       = {van Baalen, Mart and Kuzmin, Andrey and Koryakovskiy, Ivan and Nagel, Markus and Couperus, Peter and Bastoul, Cedric and Mahurin, Eric and Blankevoort, Tijmen and Whatmough, Paul},
  year         = {2024},
  eprint       = {2402.15319},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url          = {https://arxiv.org/abs/2402.15319v2}
}

# FTQ
@misc{li2026ftq,
  author = {Li, Feiteng},
  title = {{FTQ}: Flexible Trellis Quantization},
  year = {2026},
  note = {Version 1.0.0},
  url = {https://github.com/lifeiteng/FTQ}
}

# GPTQ
@article{frantar-gptq,
  title={{GPTQ}: Accurate Post-training Compression for Generative Pretrained Transformers},
  author={Elias Frantar and Saleh Ashkboos and Torsten Hoefler and Dan Alistarh},
  journal={arXiv preprint arXiv:2210.17323},
  year={2022}

}

# MACaQ
@misc{muller2026macaq,
  title         = {{MACaQ}: Fast, Model Agnostic Calibrated Quantization for Low-Precision Weights and Activations},
  author        = {Muller, Lorenz K. and Bich, Philippe and Boretti, Chiara and Chang, Hyun-Min and Zhuang, Jiawei and Cavigelli, Lukas},
  year          = {2026},
  eprint        = {2611.10649},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.10649}
}

# SINQ
@misc{muller2025sinq,
  title         = {{SINQ}: Sinkhorn-Normalized Quantization for Calibration-Free Low-Precision LLM Weights},
  author        = {Muller, Lorenz K. and Bich, Philippe and Zhuang, Jiawei and Celik, Ahmet and Benfenati, Luca and Cavigelli, Lukas},
  year          = {2025},
  eprint        = {2509.22944},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2509.22944}
}

# GSQ
@article{dadgarnia2026gsq,
  title={GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling},
  author={Dadgarnia, Alireza and Tabesh, Soroush and Nikdan, Mahdi and Helcig, Michael and Kurti{\'c}, Eldar and Kleinegger, Max and Alistarh, Dan},
  journal={arXiv preprint arXiv:2604.18556},
  year={2026}
}

# RCO
@misc{helcig2026rco,
  title={Model Compression with Exact Budget Constraints via Riemannian Manifolds},
  author={Helcig, Michael and Alistarh, Dan},
  journal={arXiv preprint arXiv:2605.00649},
  year={2026}
}

# LeapQuant
@article{pan2026leapquant,
  title   = {LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization},
  author  = {Pan, Yi and Xi, Haocheng and Zhu, Kan and Li, Xingyang and Wu, Yibo and Mishra, Mayank and
             Zhang, Hongtao and Zheng, William X. and Kasikci, Baris and Han, Song and Keutzer, Kurt and
             Iyer, Rishabh and Stoica, Ion},
  journal = {arXiv preprint arXiv:2609.38166},
  year    = {2026}
}

# SealKV
@article{yang2026sealkv,
  title   = {SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference},
  author  = {Yang, Lijie and Dao, Tri and Netravali, Ravi and Saha, Rajarshi and Balın, Muhammed Fatih},
  journal = {arXiv preprint arXiv:2612.02036},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.02036}
}

# TurboQuant
@inproceedings{zandieh2026turboquant,
  title     = {TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate},
  author    = {Zandieh, Amir and Daliri, Majid and Hadian, Majid and Mirrokni, Vahab},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  eprint    = {2504.19874},
  archivePrefix = {arXiv}
}

# G2PTQ
@article{liu2026g2ptq,
  title   = {{G$^2$PTQ}: Improving {LLM} Post-Training Quantization with Generalized Gradient Compensation},
  author  = {Liu, Ruikang and Bai, Haoli and Sun, Yuxuan and Zhang, Qian and Cai, Wenzheng and
             Hao, Yanqi and Wang, Feiyu and Zhong, Weidong and Wang, Zhuang and Yang, Tong and
             Zhou, Xiangsheng},
  journal = {arXiv preprint arXiv:2609.31009},
  year    = {2026}
}

# AWQ
@article{lin2023awq,
  title={AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration},
  author={Lin, Ji and Tang, Jiaming and Tang, Haotian and Yang, Shang and Dang, Xingyu and Han, Song},
  journal={arXiv},
  year={2023}
}

# Paro
@inproceedings{liang2026paroquant,
  title     = {{ParoQuant: Pairwise Rotation Quantization for Efficient Reasoning LLM Inference}},
  author    = {Liang, Yesheng and Chen, Haisheng and Han, Song and Liu, Zhijian},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026}
}

# GGUF / llama.cpp
@misc{ggerganov2023gguf,
  author = {Georgi Gerganov and ggml-org contributors},
  title = {llama.cpp and the GGUF model format},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/ggml-org/llama.cpp}},
  note = {Canonical GGUF implementation and format reference; see also \url{https://github.com/ggml-org/llama.cpp/wiki/dev-notes}},
  year = {2023}
}

# EoRA
@article{liu2024eora,
  title={EoRA: Training-free Compensation for Compressed LLM with Eigenspace Low-Rank Approximation},
  author={Liu, Shih-Yang and Yang, Huck and Wang, Chien-Yi and Fung, Nai Chit and Yin, Hongxu and Sakr, Charbel and Muralidharan, Saurav and Cheng, Kwang-Ting and Kautz, Jan and Wang, Yu-Chiang Frank and others},
  journal={arXiv preprint arXiv:2410.21271},
  year={2024}
}

# GPTAQ
@article{li2025gptaq,
  title={GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration},
  author={Yuhang Li and Ruokai Yin and Donghyun Lee and Shiting Xiao and Priyadarshini Panda},
  journal={arXiv preprint arXiv:2504.02692},
  year={2025}
}

# FOEM
@inproceedings{zheng2026first,
  title={First-order error matters: Accurate compensation for quantized large language models},
  author={Zheng, Xingyu and Qin, Haotong and Li, Yuye and Chu, Haoran and Wang, Jiakai and Guo, Jinyang and Magno, Michele and Liu, Xianglong},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={34},
  pages={28883--28891},
  year={2026}
}

# SignRound
@misc{cheng2024signround,
  title={Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs},
  author={Cheng, Wenhua and Zhang, Weiwei and Shen, Haihao and Cai, Yiyang and He, Xin and Lv, Kaokao and Liu, Yi},
  year={2024},
  eprint={2309.05516},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2309.05516v5}
}

# QuantEase
@misc{behdin2023quantease,
  title={{QuantEase}: Optimization-based Quantization for Language Models},
  author={Behdin, Kayhan and Acharya, Ayan and Gupta, Aman and Song, Qingquan and Zhu, Siyu and Keerthi, Sathiya and Mazumder, Rahul},
  year={2023},
  eprint={2309.01885},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2309.01885v2}
}

# QEP
@inproceedings{arai2025qep,
  title={Quantization Error Propagation: Revisiting Layer-Wise Post-Training Quantization},
  author={Arai, Yamato and Ichikawa, Yuma},
  booktitle={Advances in Neural Information Processing Systems},
  year={2025},
  url={https://arxiv.org/abs/2504.09629}
}

# LPCD
@misc{ichikawa2025lpcd,
  title={{LPCD}: Unified Framework from Layer-Wise to Submodule Quantization},
  author={Ichikawa, Yuma and Fujimoto, Yudai and Sakai, Akira},
  year={2025},
  eprint={2512.01546},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2512.01546}
}

# MDBF
@misc{ichikawa2025mdbf,
  title={More Than Bits: Multi-Envelope Double Binary Factorization for Extreme Quantization},
  author={Ichikawa, Yuma and Fujisawa, Yoshihiko and Fujimoto, Yudai and Sakai, Akira and Fujisawa, Katsuki},
  year={2025},
  eprint={2512.24545},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2512.24545}
}

# Iterative-GPTQ
@misc{zhang2026iterativegptq,
  title={{Iterative-GPTQ}: Alternating Refinement of Integer Codes and Group Scales for Large Language Model Quantization},
  author={Zhang, Junhao},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.25743846},
  url={https://doi.org/10.5281/zenodo.25743846}
}

# JointQ
@article{kimura2026jointq,
  title={JointQ: Joint Scale-and-Integer Quantization for Large Language Models},
  author={Kimura, Keiji and Ichikawa, Yuma},
  journal={arXiv preprint arXiv:2611.20384},
  year={2026}
}

# Qronos
@inproceedings{zhang2026qronos,
  title={Qronos: Correcting the Past by Shaping the Future... in Post-Training Quantization},
  author={Zhang, Shihao and Zhang, Haoyu and Colbert, Ian and Saab, Rayan},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://arxiv.org/abs/2505.11695v3}
}

# QESC / EAC-MoE
@inproceedings{chen-etal-2025-eac,
  title={{EAC-MoE}: Expert-Selection Aware Compressor for Mixture-of-Experts Large Language Models},
  author={Chen, Yuanteng and Shao, Yuantian and Wang, Peisong and Cheng, Jian},
  booktitle={Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year={2025},
  pages={12942--12963},
  doi={10.18653/v1/2025.acl-long.633},
  url={https://aclanthology.org/2025.acl-long.633/}
}

# DRQ
@misc{zhao2026drq,
  title={{When Lower Reconstruction Loss Hurts}: Distributionally Robust Refinement for Low-Bit {LLM} Quantization},
  author={Zhao, Yanlong and Cheng, Xiaoyuan and Liu, Huihang and He, Baihua and Zhang, Xinyu and Zhu, Harrison Bo Hua and Chen, Wenlong and Zeng, Li and Sun, Zhuo},
  year={2026},
  eprint={2610.11226},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2610.11226v1}
}

# OSAQ
@inproceedings{li2026osaq,
  title={{OSAQ}: Outlier Self-Absorption for Accurate Low-bit {LLM} Quantization},
  author={Li, Zhikai and Dong, Zhen and Liu, Xuewen and Zhang, Jing and Gu, Qingyi},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning},
  year={2026},
  series={Proceedings of Machine Learning Research},
  volume={306},
  pages={66721--66735},
  publisher={PMLR},
  url={https://proceedings.mlr.press/v306/li26aj.html}
}

# TSGO
@inproceedings{kim2026tsgo,
  title={Two-Stage Grid Optimization for Group-wise Quantization of {LLMs}},
  author={Kim, Junhan and Lee, Gukryeol and Son, Seungwoo and Kim, Jeewook and Jeon, Yongkweon},
  booktitle={ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={19352--19356},
  year={2026},
  publisher={IEEE},
  doi={10.1109/ICASSP55912.2026.11464464},
  eprint={2602.02126},
  archivePrefix={arXiv},
  url={https://doi.org/10.1109/ICASSP55912.2026.11464464}
}

# OmniQuant
@inproceedings{shao2024omniquant,
  title={{OmniQuant}: Omnidirectionally Calibrated Quantization for Large Language Models},
  author={Shao, Wenqi and Chen, Mengzhao and Zhang, Zhaoyang and Xu, Peng and Zhao, Lirui and Li, Zhiqian and Zhang, Kaipeng and Gao, Peng and Qiao, Yu and Luo, Ping},
  booktitle={The Twelfth International Conference on Learning Representations},
  year={2024},
  url={https://arxiv.org/abs/2308.13137v3}
}

# MagR
@inproceedings{zhang2024magr,
  title={{MagR}: Weight Magnitude Reduction for Enhancing Post-Training Quantization},
  author={Zhang, Aozhong and Wang, Naigang and Deng, Yanxia and Li, Xin and Yang, Zi and Yin, Penghang},
  booktitle={Advances in Neural Information Processing Systems},
  volume={37},
  doi={10.52202/079017-2702},
  eprint={2406.00800v2},
  archivePrefix={arXiv},
  url={https://proceedings.neurips.cc/paper_files/paper/2024/hash/9a987c98a7f36cc83f9065df3ca4f9e0-Abstract-Conference.html},
  year={2024}
}

# Astro
@misc{chen2026astro,
  title={{Astro}: Activation-guided Structured Regularization for Outlier-Robust {LLM} Post-Training Quantization},
  author={Chen, Xi and Li, Ming and Li, Junxi and Li, Changsheng and Wang, Peisong and Ding, Lizhong and Yuan, Ye and Wang, Guoren},
  year={2026},
  eprint={2602.07596},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2602.07596v1}
}

# MoEQuant
@InProceedings{pmlr-v267-chen25aa,
  title     = {{M}o{EQ}uant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance},
  author    = {Chen, Zhixuan and Hu, Xing and Yang, Dawei and Xu, Zukang and Chen, Xu and Yuan, Zhihang and Zhou, Sifan and Yu, Jiangyong},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  pages     = {8245--8260},
  year      = {2025},
  volume    = {267},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v267/chen25aa.html}
}

# TesseraQ
@misc{li2024tesseraq,
  title={TesseraQ: Ultra Low-Bit {LLM} Post-Training Quantization with Block Reconstruction},
  author={Li, Yuhang and Panda, Priyadarshini},
  year={2024},
  eprint={2410.19103},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2410.19103v1}
}

# VQRound
@misc{zhou2026vqround,
  title={Revisiting Adaptive Rounding with Vectorized Reparameterization for {LLM} Quantization},
  author={Zhou, Yuli and Chen, Qingxuan and Benini, Luca and Sun, Guolei and Li, Yawei},
  year={2026},
  eprint={2602.02151},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2602.02151v1}
}

# QQQ
@article{zhang2024qqq,
      title={QQQ: Quality Quattuor-Bit Quantization for Large Language Models},
      author={Ying Zhang and Peng Zhang and Mincong Huang and Jingyang Xiang and Yujie Wang and Chao Wang and Yineng Zhang and Lei Yu and Chuan Liu and Wei Lin},
      journal={arXiv preprint arXiv:2406.09904},
      year={2024}
}

# VPTQ
@inproceedings{liu2024vptq,
  title={{VPTQ}: Extreme Low-bit Vector Post-Training Quantization for Large Language Models},
  author={Liu, Yifei and Wen, Jicheng and Wang, Yang and Ye, Shengyu and Zhang, Li Lyna and Cao, Ting and Li, Cheng and Yang, Mao},
  booktitle={Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year={2024}
}

# Norm Tweaking
@misc{li2023normtweakinghighperformancelowbit,
  title={Norm Tweaking: High-performance Low-bit Quantization of Large Language Models},
  author={Liang Li and Qingyuan Li and Bo Zhang and Xiangxiang Chu},
  year={2023},
  eprint={2309.02784},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2309.02784}
}

# LLVQ
@misc{vanderouderaa2026llvq,
  title         = {Leech Lattice Vector Quantization for Efficient {LLM} Compression},
  author        = {van der Ouderaa, Tycho F. A. and van Baalen, Mart and Whatmough, Paul and Nagel, Markus},
  year          = {2026},
  eprint        = {2603.11021},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2603.11021}
}

# QTIP
@misc{tseng2024qtip,
  title = {{QTIP}: Quantization with Trellises and Incoherence Processing},
  author = {Tseng, Albert and Sun, Qingyao and Hou, David and De Sa, Christopher},
  year = {2024},
  eprint = {2406.11235},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2406.11235}
}

# CPTC
@misc{balin2026cptc,
  title = {Computed Permutation Trellis Coding: Near-Optimal Quantization from Two Multiplications and a 64-Byte Table},
  author = {Bal{\i}n, Muhammed Fatih},
  year = {2026},
  eprint = {2611.22019},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2611.22019}
}

# YAQA
@misc{tseng2025yaqa,
  title = {Model-Preserving Adaptive Rounding},
  author = {Tseng, Albert and Sun, Zhaofeng and De Sa, Christopher},
  year = {2025},
  eprint = {2505.22988},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2505.22988}
}

# ExLlama V3 / EXL3
@misc{turboderp2026exllamav3,
  author = {turboderp and exllamav3 contributors},
  title = {ExLlamaV3 and the EXL3 quantization format},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/turboderp-org/exllamav3}},
  note = {Project repository and EXL3 format documentation: \url{https://github.com/turboderp-org/exllamav3/blob/master/doc/exl3.md}},
  year = {2026}
}

# Group Aware Reordering (GAR)
@article{gar,
  title={Dual Precision Quantization for Efficient and Accurate Deep Neural Networks Inference, CVPRW 2025.},
  author={T. Gafni, A. Karnieli, Y. Hanani},
  journal={arXiv preprint arXiv:2505.14638},
  year={2025}
}

# Marlin Kernel
@article{frantar2024marlin,
  title={MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models},
  author={Frantar, Elias and Castro, Roberto L and Chen, Jiale and Hoefler, Torsten and Alistarh, Dan},
  journal={arXiv preprint arXiv:2408.11743},
  year={2024}
}

# Swordfish Kernel
@misc{alpindale2026swordfish,
  author = {AlpinDale},
  title = {Swordfish: A Weight-Quantized {GEMM} Family for {NVIDIA} Blackwell},
  howpublished = {\url{https://blog.alpindale.net/posts/swordfish/}},
  year = {2026}
}

# NF12 / NyoomFloat12
@article{liberman2026nyoomfloat12,
  title   = {NyoomFloat12: Accelerating LLM Inference via Lossless 12-bit Weight Compression},
  author  = {Liberman and Fang and Zhang and Dao and Fu},
  year    = {2026},
  note    = {Together AI}
}

@misc{alpindale2026nf12,
  author = {AlpinDale},
  title = {{NF12}: Lossless 12-bit {BF16} weight compression},
  howpublished = {\url{https://github.com/dphnAI/nf12}},
  year = {2026}
}

# Machete Kernel
@misc{vllm2024machete,
  author = {vLLM contributors},
  title = {Machete: Hopper-optimized mixed-precision {GEMM} kernels},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/vllm-project/vllm/tree/main/csrc/quantization/machete}},
  note = {CUTLASS-based mixed-precision kernel implementation},
  year = {2024}
}

# ResComp
@inproceedings{li2026rescomp,
  title={Rethinking Residual Errors in Compensation-based LLM Quantization},
  author={Li, Shuaiting and Deng, Juncan and Xu, Kedong and Deng, Rongtao and Gu, Hong and Jiang, Minghan and Shen, Haibin and Huang, Kejie},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://arxiv.org/abs/2604.07955}
}

# FEED
@misc{wen2026feed,
  title={{No Expert Left Behind}: Calibrating {MoE} Quantization from the Router Itself},
  author={Wen, Houji and Yu, Jiangyong and Cheng, Yuan and Xu, Zukang and Chen, Zhixuan and Hu, Xing and Yang, Jian and Li, Jun and Yang, Dawei},
  year={2026},
  eprint={2612.29854},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2612.29854v1}
}

```
