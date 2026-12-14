# CrispMask

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of:

> **CrispMask: Real-time tea shoot instance segmentation with morphological fidelity learning, reference-anchored basis adaptation, and geometric confidence coupling**
>
> Zhiyuan Yang<sup>a</sup>, Jiae Yang<sup>b</sup>, Haobin Guo<sup>a</sup>, Mingxin Hou<sup>a,*</sup>, Zhaojun Niu<sup>c</sup>, Yujia Wang<sup>c,d</sup>, Yichen Yao<sup>a</sup>
>
> <sup>a</sup> School of Mechanical Engineering, Guangdong Ocean University, Zhanjiang, 524088, Guangdong, China
> <sup>b</sup> School of Vehicle and Mobility, Tsinghua University, Beijing, 100084, China
> <sup>c</sup> Institute of Agricultural Machinery Research, Chinese Academy of Tropical Agricultural Sciences, Zhanjiang, 524013, Guangdong, China
> <sup>d</sup> School of Software, Northwestern Polytechnical University, Xi'an, 710129, Shaanxi, China
>
> *Submitted to Biosystems Engineering (Elsevier)* | Corresponding author: Mingxin Hou (`houmx@gdou.edu.cn`)

<p align="center">
  <img src="assets/overview.png" width="94%" alt="CrispMask architecture overview"/>
</p>

---

## Abstract

Selective robotic plucking of premium tea requires each tender shoot to be outlined precisely because the plucking point lies on a stem only a few pixels wide. Computer vision for tea shoots has been developed mainly for detection, and real-time segmentation models are limited in two aspects: masks are scored by box confidences nearly uncorrelated with mask quality, and they are linear combinations of a few low-resolution shared prototypes that blur thin stems; shoots are thus detected reliably but seldom outlined precisely. To overcome both limitations, three methods were proposed and integrated into YOLO26s-seg to form **CrispMask**: with **geometric confidence coupling (GCC)**, each shoot's confidence is tied to its mask quality, and with **morphological fidelity learning (MFL)** and **reference-anchored basis adaptation (RABA)**, the prototypes are refined so that buds, young leaves, and thin stems are outlined sharply. On a public tea shoot dataset, the confidence of CrispMask closely tracked mask quality, and average precision at a strict intersection-over-union threshold of 0.90 increased by 20.67 percentage points over YOLO26s-seg (22.91% to 43.58%) with a 0.25% parameter increase; CrispMask also surpassed eight representative models in average precision, skeleton agreement, and plucking-point localization, remained effective on field images, and ran in real time on embedded devices. These results indicate that robotic vision can advance from locating shoots to outlining them precisely and deriving stem plucking points via mask skeletons, providing a perception basis for autonomous harvesting of premium tea.

---

## Method Overview

CrispMask addresses confidence miscalibration and coarse shared-basis geometry through three coupled components added to YOLO26s-seg (+28,193 parameters, **+0.25%**):

1. **Morphological Fidelity Learning (MFL, Stage A):** Replaces the 160 × 160 prototype output with a lightweight 320 × 320 high-resolution output stage (+11,104 parameters; 2 × 2 input pixels per prototype cell) and supervises mask learning with contour weights $w(x) = 1 + 3(1 - |2\overline{y}(x) - 1|)$ computed over a 9 × 9 local window.
2. **Reference-Anchored Basis Adaptation (RABA, Stage B):** Freezes the backbone, neck, detection heads, mask coefficients, quality head, and all BatchNorm statistics, adapting the 10,848 HR prototype-output weights using contour-weighted BCE + instance Dice loss anchored to the frozen Stage A prototype reference via an MSE term ($\lambda_{\text{T}} = 1$). Adds zero inference parameters or operators.
3. **Geometric Confidence Coupling (GCC):**
   - *Learned Quality Head* (+17,089 parameters): Concatenates 16-channel projected anchor features with 32 mask coefficients into a 48 → 32 → 32 → 1 MLP predicting mask IoU $q_i$ for NMS scoring ($p_i \cdot q_i$).
   - *Analytic Quality Index (AQI)* (training-free): Evaluates each retained binary mask $M_i(x) = \mathbf{1}[z_i(x) > 0]$ against its temperature-scaled foreground probability field $\pi_i(x) = \sigma(z_i(x)/\tau)$ ($\tau = 1.5$) over the box ROI:
     $$\hat{q}_i = \frac{I_i}{U_i} = \frac{I_i}{A_i} \cdot \frac{A_i}{A_i + E_i}, \qquad s_i = p_i \hat{q}_i$$
     combining interior confidence ($I_i / A_i$) with an exterior factor ($A_i / (A_i + E_i)$) that penalizes response mass $E_i$ spilling past the predicted contour.

<p align="center">
  <img src="assets/aqi_mechanism.png" width="90%" alt="Geometric confidence coupling and Analytic Quality Index (AQI)"/>
</p>

---

## Main Results

All public-benchmark metrics are reported on the source-grouped test split (`TEST`: 2,012 images, 2,510 shoots, 700 disjoint source groups; mean ± sample SD over three paired runs).

### 1. Cumulative Ablation (Table 2)

| Model | TEST AP (%) | ΔAP (pp) | TEST AP₅₀ (%) | TEST AP₇₅ (%) | TEST AP₉₀ (%) | ΔAP₉₀ (pp) | DEV AP (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO26s-seg (BASE) | 66.95 ± 0.06 | – | **92.25 ± 0.16** | 80.40 ± 0.21 | 22.91 ± 1.02 | – | 67.91 ± 0.15 |
| + GCC (AQI) | 70.93 ± 0.10 | +3.98 | 91.83 ± 0.11 | 82.29 ± 0.13 | 38.38 ± 0.55 | +15.47 | 71.37 ± 0.18 |
| + MFL (Stage A) | 72.22 ± 0.40 | +5.27 | 92.01 ± 0.58 | 84.14 ± 0.52 | 40.50 ± 0.38 | +17.59 | 72.36 ± 0.25 |
| **+ RABA = CrispMask** | **73.67 ± 0.35** | **+6.72** | 92.22 ± 0.50 | **85.15 ± 0.54** | **43.58 ± 0.45** | **+20.67** | **73.84 ± 0.18** |

### 2. Comparison with Eight Representative Instance Segmentation Models (Tables 5 & 8)

| Method | Backbone | Params (M) | AP (%) | AP₅₀ (%) | AP₇₅ (%) | AP₉₀ (%) | Thin-Shoot 3-px Success (%) | Thin-Shoot Seg. Error (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mask R-CNN | R50-FPN | 43.97 | 45.29 ± 0.34 | 87.04 ± 0.04 | 42.44 ± 1.14 | 0.77 ± 0.45 | 65.75 ± 3.68 | 9.94 ± 0.66 |
| YOLACT | R50-FPN | 34.73 | 44.88 ± 0.50 | 80.14 ± 0.95 | 43.68 ± 0.69 | 8.38 ± 0.60 | 30.37 ± 0.93 | 17.05 ± 0.22 |
| SOLOv2 | R50-FPN | 46.23 | 64.60 ± 0.62 | 88.26 ± 0.48 | 72.53 ± 0.17 | 31.81 ± 0.94 | 81.24 ± 0.54 | 4.17 ± 0.08 |
| Mask2Former | Swin-T | 47.40 | 63.98 ± 0.42 | 86.10 ± 2.27 | 71.54 ± 0.18 | 34.57 ± 1.63 | 87.80 ± 6.81 | 2.81 ± 1.23 |
| YOLOv8s-seg | CSPDarknet-s | 11.79 | 64.92 ± 0.16 | 89.93 ± 0.31 | 76.45 ± 0.39 | 23.49 ± 0.53 | 92.03 ± 0.72 | 1.94 ± 0.07 |
| YOLO11s-seg | C3k2-s | 10.08 | 65.81 ± 0.27 | 90.98 ± 0.26 | 77.51 ± 0.87 | 24.23 ± 0.17 | 92.38 ± 1.31 | 1.97 ± 0.36 |
| YOLO26s-seg | YOLO26-s | 11.43 | 66.95 ± 0.06 | **92.25 ± 0.16** | 80.40 ± 0.21 | 22.91 ± 1.02 | 91.68 ± 0.61 | 2.08 ± 0.17 |
| YOLOv8-TEA | YOLOv8-m | 30.06 | 67.36 ± 0.24 | 91.49 ± 0.17 | 79.84 ± 0.59 | 26.59 ± 0.32 | 91.92 ± 0.15 | 1.95 ± 0.07 |
| **CrispMask (proposed)** | **YOLO26-s** | **11.46** | **73.67 ± 0.35** | 92.22 ± 0.50 | **85.15 ± 0.54** | **43.58 ± 0.45** | **96.17 ± 0.47** | **1.22 ± 0.15** |

### 3. Cross-YOLO Transfer (Table 6) & Edge Deployment (Table 7)

- **Cross-generation transfer (TEST AP / AP₉₀):**
  - `YOLOv8s-seg`: 64.92% → **67.66%** (+2.74 pp AP / +11.65 pp AP₉₀, training-free AQI) → **70.64%** (+5.72 pp AP / +15.66 pp AP₉₀, full CrispMask)
  - `YOLO11s-seg`: 65.81% → **69.51%** (+3.70 pp AP / +11.60 pp AP₉₀, training-free AQI) → **72.40%** (+6.59 pp AP / +17.11 pp AP₉₀, full CrispMask)
  - `YOLO26s-seg`: 66.95% → **70.93%** (+3.98 pp AP / +15.47 pp AP₉₀, training-free AQI) → **73.67%** (+6.72 pp AP / +20.67 pp AP₉₀, full CrispMask)
- **Confidence calibration & selective execution:** Spearman rank correlation with true mask IoU increases from *ρ* = **0.136** to **0.802** on BASE masks; strict-overlap selective risk (AURC, IoU < 0.90) drops from **50.38%** to **21.58%**.
- **Embedded TensorRT 10.3 FP16 latency (batch 1, 640 × 640):**
  - **Jetson AGX Orin:** **9.79 ms** mean / **12.19 ms** p95 (**102.2 FPS**; max 16.65 ms across 8,149 frames, within a 60 FPS frame budget).
  - **Jetson Orin NX 16 GB:** **37.35 ms** mean / **41.99 ms** p95 (**26.8 FPS**).

---

## Repository Structure

```text
CrispMask/
├── assets/
│   ├── overview.png                         # Architecture overview (Fig. 2)
│   └── aqi_mechanism.png                    # GCC / AQI mechanism (Fig. 5)
├── manifests/
│   ├── public_split_70_15_15_manifest.json  # Frozen 70/15/15 source-grouped split of public benchmark
│   └── stageb_train1916_manifest.json       # Fixed 1,916-image Stage B pool manifest with SHA-256 hashes
├── configs/
│   └── yolo26s-seghr.yaml                   # YOLO26s-seg with 320×320 HR prototype head
├── crispmask/                               # Core method (MFL, RABA, GCC)
│   ├── hiresproto26.py                      #   320×320 HR prototype output stage (11,104 params)
│   ├── bwloss.py                            #   Contour-weighted mask BCE loss (Eq. 2)
│   ├── maskscore26.py                       #   GCC learned mask-quality head (17,089 params)
│   ├── train_stage_a.py                     #   Stage A joint training & continuation controls
│   └── stageb_raba.py                       #   Stage B Reference-Anchored Basis Adaptation (Eqs. 3–4)
├── evaluation/                              # Quality scoring, plucking-zone & robustness evaluation
│   ├── eval_aqi.py                          #   Analytic Quality Index (AQI, Eq. 5) & COCOeval
│   ├── eval_plucking_zone.py                #   Skeleton stem/plucking-point (Eqs. 6–7) & AURC (Eq. 8)
│   ├── tau_sweep.py                         #   AQI temperature sensitivity sweep (Fig. S1)
│   └── strata_counts.py                     #   Contrast / luminance scene stratification (Table 9)
├── transfer/                                # Cross-generation YOLO transfer (YOLOv8s / YOLO11s)
├── deployment/                              # Jetson AGX Orin / Orin NX TensorRT FP16 pipeline
└── baselines/                               # Faithful YOLOv8-TEA reimplementation
```

---

## Installation

```bash
git clone https://github.com/yizhiyu648/CrispMask.git
cd CrispMask
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## Dataset & Availability

> **Note:** No dataset images, annotations, or model weights are distributed in this repository.

1. **Public tea shoot benchmark:** Download version 16 of the public *tea* dataset (CC BY 4.0) from [Roboflow Universe](https://universe.roboflow.com/tea-uim6p/tea-1jise/dataset/16). Use `manifests/public_split_70_15_15_manifest.json` to reproduce the exact source-grouped 70 / 15 / 15 (`train` / `DEV` / `TEST`) partition without source leakage across splits, and `manifests/stageb_train1916_manifest.json` for Stage B (RABA).
2. **Trained weights & field dataset (`MaojianField`):** Trained model weights are available from the corresponding author upon reasonable request. The field images collected by the authors (`MaojianField`) are not publicly available because they are being used in ongoing research.

---

## Quick Start

```bash
# 1. Stage A training (MFL + GCC quality head)
python crispmask/train_stage_a.py --help

# 2. Stage B Reference-Anchored Basis Adaptation (RABA)
python crispmask/stageb_raba.py --help

# 3. Training-free AQI evaluation & COCO mask AP
python evaluation/eval_aqi.py --help

# 4. Plucking-zone localization & selective execution / robustness evaluation
python evaluation/eval_plucking_zone.py --help

# 5. Jetson TensorRT 10.3 FP16 engine build & benchmark
bash deployment/build_trt_engine.sh
python deployment/bench_jetson_fp16.py --help
```

---

## Citation

If you find CrispMask useful in your research, please consider citing:

```bibtex
@article{yang2026crispmask,
  title   = {CrispMask: Real-time tea shoot instance segmentation with morphological fidelity learning, reference-anchored basis adaptation, and geometric confidence coupling},
  author  = {Yang, Zhiyuan and Yang, Jiae and Guo, Haobin and Hou, Mingxin and Niu, Zhaojun and Wang, Yujia and Yao, Yichen},
  journal = {Biosystems Engineering},
  year    = {2026},
  note    = {Submitted}
}
```

## License

This project is released under the [MIT License](LICENSE).
