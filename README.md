<div align="center">
  <h1 align="center">Reconstruct and Verify: One-Step Diffusion for High-Fidelity Makeup Transfer</h1>

  <p align="center">
    Bo Wei<sup> 1*</sup>&emsp;
    <a href="https://scholar.google.com/citations?user=wLTXeNwAAAAJ&hl=en&oi=ao" target="_blank">Xianhui Lin</a><sup> 2†</sup>&emsp;
    Yi Dong<sup> 2</sup>&emsp;
    Xing Liu<sup> 2</sup>&emsp;
    Hong Gu<sup> 2</sup>
    <br>
    <a href="https://scholar.google.com/citations?hl=en&user=tmT_voUAAAAJ" target="_blank">Xiaoming Li</a><sup> 3</sup>&emsp;
    <a href="https://scholar.google.com/citations?hl=en&user=x3X-qysAAAAJ" target="_blank">Xiaopeng Hong</a><sup> 1</sup>&emsp;
    <a href="https://scholar.google.com/citations?hl=en&user=rUOpCEYAAAAJ" target="_blank">Wangmeng Zuo</a><sup> 1✉</sup>
  </p>

  <p align="center">
    <sup>1 </sup>Harbin Institute of Technology&emsp;
    <sup>2 </sup>vivo BlueImage Lab&emsp;
    <sup>3 </sup>Nanjing University
  </p>

  <p align="center">
    <small><sup>*</sup> Work done during an internship at vivo BlueImage Lab.</small>&emsp;
    <small><sup>†</sup> Project lead</small>&emsp;
    <small><sup>✉</sup> Corresponding author</small>
  </p>

  <p align="center">
    <a href="#"><img src="https://img.shields.io/badge/arXiv-Coming%20Soon-red?style=flat-square" alt="arXiv (Coming Soon)"></a>&nbsp;
    <a href="https://csbowei.github.io/RnV/" target="_blank"><img src="https://img.shields.io/badge/Project-Homepage-green?style=flat-square" alt="Project Homepage"></a>&nbsp;
    <a href="https://huggingface.co/csbowei/RnV" target="_blank"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Models-blue?style=flat-square" alt="HF Models"></a>&nbsp;
    <a href="https://huggingface.co/spaces/csbowei/RnV-Makeup-Transfer" target="_blank"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Space-orange?style=flat-square" alt="HF Space"></a>&nbsp;
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey?style=flat-square" alt="License: CC BY-NC-SA 4.0"></a>
  </p>
</div>

## ✨ Highlights

⚡ **One-Step Makeup Transfer.** RnV generates the transferred portrait in **one step** and supervises this final output directly, eliminating synthetic paired targets and training-inference gaps while enabling online source-reference pairing.

🪞 **Reconstruct and Verify Training.** RnV combines **real-reference reconstruction**, which recovers the reference portrait from its de-makeup version to capture fine colors, textures, and local patterns, with a **Selective De-Makeup Identity (SDI)** constraint that verifies identity in bare-face space only below a tolerance threshold to prevent identity drift without suppressing bold cosmetics.

🏆 **State-of-the-Art Fidelity & Speed.** Across four benchmarks and a user study, RnV achieves state-of-the-art makeup fidelity and visual quality in **0.63 s** at `512×512` (**8.6~18.1× faster** than same-resolution diffusion baselines), scaling smoothly across `512~2048` resolutions with a single unified LoRA.

---

## 🧠 Method Overview

<p align="center">
  <img src="./assets/pipeline.png" width="100%" alt="Overview of RnV">
</p>

**Figure 1.** Overview of RnV.

---

## 🗓️ Plan & Updates

**Plan:**

- [x] Inference code
- [x] Pretrained weights
- [x] Interactive Gradio demo
- [x] Hugging Face Space demo
- [ ] Training code

**Updates:**

- **`2026/12/04`**: We launched the [Hugging Face Space demo](https://huggingface.co/spaces/csbowei/RnV-Makeup-Transfer). Try RnV online!
- **`2026/12/04`**: We released the interactive Gradio demo.
- **`2026/12/04`**: We released the [pretrained weights](https://huggingface.co/csbowei/RnV).
- **`2026/12/04`**: We released the inference code. Continuous updates, stay tuned!

---

## 🚀 Getting Started

### 🛠️ 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/csbowei/RnV.git
cd RnV

# Create and activate conda environment
conda create -n rnv python=3.12 -y
conda activate rnv

# Install dependencies
pip install -r ./requirements.txt
```

### 📦 2. Model Preparation

Download the pretrained RnV checkpoints into `./checkpoints/`:

```bash
# pip install -U "huggingface_hub[cli]"
hf download csbowei/RnV --local-dir ./checkpoints
```

| Model | Link | Description |
| :--- | :--- | :--- |
| **Qwen-Image-2.1** | [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | Base diffusion Transformer backbone |
| **RnV** | [csbowei/RnV](https://huggingface.co/csbowei/RnV) | One-step makeup transfer & removal LoRA weights |
| **Face Alignment** | [csbowei/RnV](https://huggingface.co/csbowei/RnV) | `det_10g.onnx` & `2d106det.onnx` for 106-landmark alignment in Gradio demo |

After downloading, `./checkpoints/` should be organized as follows:

```text
checkpoints/
├── transfer/
│   ├── transfer_tau0p7.safetensors   # Vivid (default, τ = 0.7)
│   ├── transfer_tau0p8.safetensors   # Balanced (τ = 0.8)
│   └── transfer_tau0p9.safetensors   # Faithful (τ = 0.9)
├── demakeup/
│   └── demakeup.safetensors          # Makeup removal
└── align/
    ├── det_10g.onnx                  # SCRFD-10G face detector
    └── 2d106det.onnx                 # 106-point landmark detector
```

### ▶️ 3. Usage

**Makeup Transfer (`--task transfer`):**

```bash
python infer.py \
    --task        transfer \
    --mode        vivid \
    --input       ./examples/source/src_01.jpg \
    --ref         ./examples/reference/ref_01.jpg \
    --model_path  Qwen/Qwen-Image-2.1 \
    --resolution  1024 \
    --output_dir  ./outputs/infer \
    --save_concat
```

**Makeup Removal (`--task demakeup`):**

```bash
python infer.py \
    --task        demakeup \
    --input       ./examples/reference/ref_01.jpg \
    --model_path  Qwen/Qwen-Image-2.1 \
    --resolution  1024 \
    --output_dir  ./outputs/infer \
    --save_concat
```

> `--mode` switches makeup transfer strength (corresponding to different `τ` values in the paper):
> - **Vivid** (`τ = 0.7`, default): Reproduces the full makeup look, including foundation and base coverage.
> - **Balanced** (`τ = 0.8`): Balances rich makeup reproduction with natural skin-tone blending.
> - **Faithful** (`τ = 0.9`): Preserves original skin tone and natural complexion, focusing on eye, lip, and cheek makeup.

### 🖥️ 4. Interactive Gradio Demo

You can try RnV online on our **[Hugging Face Space](https://huggingface.co/spaces/csbowei/RnV-Makeup-Transfer)**, or launch the interactive Gradio demo locally:

```bash
python app.py --port 7860
```

<p align="center">
  <img src="./assets/RnV_demo_preview.png" width="100%" alt="RnV Interactive Studio">
</p>

**Figure 2.** Interactive Gradio demo of RnV.

---

## 🙏 Acknowledgements

We thank the authors of [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), [Diffusers](https://github.com/huggingface/diffusers), [PEFT](https://github.com/huggingface/peft), and [InsightFace](https://github.com/deepinsight/insightface) for their foundational models and toolkits. We are also grateful to prior makeup transfer works and benchmarks, including [ART](https://csbowei.github.io/ART/), [MagicMakeup](https://github.com/vivoCameraResearch/Magic-Makeup), [FRAM](https://github.com/zaczgao/Facial_Region-Aware_Makeup), [FLUX-Makeup](https://github.com/360CVGroup/FLUX-Makeup), [StableMakeup](https://github.com/Xiaojiu-z/Stable-Makeup), [MAD](https://basiclab.github.io/MAD/), [SHMT](https://github.com/Snowfallingplum/SHMT), [CSD-MT](https://github.com/Snowfallingplum/CSD-MT), [EleGANt](https://github.com/chenyu-yang-2000/elegant), [PSGAN](https://github.com/wtjiang98/PSGAN), [LADN](https://github.com/wangguanzhi/LADN), and BeautyGAN, for their valuable contributions and open-source resources.

---

## 📜 Citation

Coming soon.
