# CrispMask

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of:

> **CrispMask: Real-time tea shoot instance segmentation with boundary-weighted prototype learning, anchored refinement, and mask-quality scoring**
>
> Zhiyuan Yang<sup>1</sup>, Haobin Guo<sup>1</sup>, Mingxin Hou<sup>1,*</sup>, Zhaojun Niu<sup>2</sup>, Yichen Yao<sup>1</sup>
>
> <sup>1</sup> School of Mechanical Engineering, Guangdong Ocean University, Zhanjiang, 524088, Guangdong, China
> <sup>2</sup> Institute of Agricultural Machinery Research, Chinese Academy of Tropical Agricultural Sciences, Zhanjiang, 524013, Guangdong, China
>
> *Submitted to Precision Agriculture (Springer)* | Corresponding author: Mingxin Hou (`houmx@gdou.edu.cn`)

<p align="center">
  <img src="assets/overview.png" width="94%" alt="CrispMask architecture overview"/>
</p>

---

## Abstract

**Purpose:** Selective robotic plucking of premium tea (*Camellia sinensis*) requires accurate shoot contours because cutting points lie on stems a few pixels wide. Yet real-time models use coarse shared prototypes and box confidences weakly related to mask quality. This study aimed to determine whether quality-aware confidence and refined prototypes improve strict-overlap segmentation, mask selection, and plucking-point localisation.

**Methods:** CrispMask extended YOLO26s-seg: mask-quality scoring paired an analytic quality index with a lightweight head, while boundary-weighted prototype learning added a contour-weighted fine-scale prototype head. Anchored prototype refinement then adjusted prototype outputs under fixed features, boxes, and coefficients. Evaluation covered 13,389 source-grouped public images across three runs, eight comparators, two earlier YOLO generations, 333 field images, skeleton-derived plucking zones, and Jetson devices.

**Results:** Over YOLO26s-seg, CrispMask increased test mask average precision from 66.95% to 73.67%, and from 22.91% to 43.58% at 0.90 intersection-over-union, adding 0.25% more parameters. The analytic quality index increased baseline confidence–overlap rank correlation from 0.14 to 0.80, and CrispMask lowered risk–coverage curve area during mask selection from 50.38% to 21.58%. It surpassed eight comparators and increased pooled field average precision from 48.59% to 55.02%. On the thinnest third of shoots, 96.17% of plucking points fell within 3 pixels of the reference segment, while segmentation ran at 102.2 frames per second on Jetson AGX Orin.

**Conclusion:** Aligning confidence with mask quality and refining shared prototypes enable accurate real-time contours and reliable mask selection, supporting autonomous selective tea harvesting.

---

## Method Overview

CrispMask addresses confidence miscalibration and coarse shared-prototype geometry through three complementary components added to YOLO26s-seg (+28,193 parameters, **+0.25%**):

1. **Boundary-Weighted Prototype Learning (BPL, Stage A):** Replaces the 160 × 160 prototype output with a lightweight 320 × 320 fine-scale prototype head (+11,104 parameters; 2 × 2 input pixels per prototype cell) and supervises mask learning with contour weights $w(x) = 1 + 3(1 - |2\overline{y}(x) - 1|)$ computed over a 9 × 9 local window.
2. **Anchored Prototype Refinement (APR, Stage B):** Freezes the backbone, neck, detection heads, mask coefficients, quality head, and all BatchNorm statistics, updating only the 10,848 convolutional weights of the fine-scale prototype head using contour-weighted BCE + instance Dice loss anchored to the frozen Stage A prototype reference via an MSE term ($\lambda_{\text{T}} = 1$). Adds zero inference parameters or operators.
3. **Mask-Quality Scoring (MQS):**
   - *Learned Quality Head* (+17,089 parameters): Concatenates 16-channel projected anchor features with 32 mask coefficients into a 48 → 32 → 32 → 1 MLP predicting mask IoU $q_i$ for NMS scoring ($p_i \cdot q_i$).
   - *Analytic Quality Index (AQI)* (training-free): Evaluates each retained binary mask $M_i(x) = \mathbf{1}[z_i(x) > 0]$ against its temperature-scaled foreground probability field $\pi_i(x) = \sigma(z_i(x)/\tau)$ ($\tau = 1.5$) over the box ROI:
     $$\hat{q}_i = \frac{I_i}{U_i} = \frac{I_i}{A_i} \cdot \frac{A_i}{A_i + E_i}, \qquad s_i = p_i \hat{q}_i$$
     combining interior confidence ($I_i / A_i$) with an exterior factor ($A_i / (A_i + E_i)$) that penalises response mass $E_i$ extending past the predicted contour.

<p align="center">
  <img src="assets/aqi_mechanism.png" width="90%" alt="Mask-quality scoring (MQS) and Analytic Quality Index (AQI)"/>
</p>

---

## Main Results

All public-benchmark metrics are reported on the source-grouped test split (`TEST`: 2,012 images, 2,510 shoots, 700 disjoint source groups; mean ± sample SD over three paired runs).

### 1. Cumulative Ablation (Table 2)

| Model | TEST AP (%) | ΔAP (pp) | TEST AP₅₀ (%) | TEST AP₇₅ (%) | TEST AP₉₀ (%) | ΔAP₉₀ (pp) | DEV AP (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO26s-seg (BASE) | 66.95 ± 0.06 | – | **92.25 ± 0.16** | 80.40 ± 0.21 | 22.91 ± 1.02 | – | 67.91 ± 0.15 |
| + MQS (AQI) | 70.93 ± 0.10 | +3.98 | 91.83 ± 0.11 | 82.29 ± 0.13 | 38.38 ± 0.55 | +15.47 | 71.37 ± 0.18 |
| + BPL (Stage A) | 72.22 ± 0.40 | +5.27 | 92.01 ± 0.58 | 84.14 ± 0.52 | 40.50 ± 0.38 | +17.59 | 72.36 ± 0.25 |
| **+ APR = CrispMask** | **73.67 ± 0.35** | **+6.72** | 92.22 ± 0.50 | **85.15 ± 0.54** | **43.58 ± 0.45** | **+20.67** | **73.84 ± 0.18** |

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
│   └── aqi_mechanism.png                    # MQS / AQI mechanism (Fig. 5)
├── manifests/
│   ├── public_split_70_15_15_manifest.json  # Frozen 70/15/15 source-grouped split of public benchmark
│   └── stageb_train1916_manifest.json       # Fixed 1,916-image Stage B pool manifest with SHA-256 hashes
├── configs/
│   └── yolo26s-seghr.yaml                   # YOLO26s-seg with 320×320 fine-scale prototype head
├── crispmask/                               # Core method (BPL, APR, MQS)
│   ├── hiresproto26.py                      #   320×320 fine-scale prototype head (11,104 params)
│   ├── bwloss.py                            #   Contour-weighted mask BCE loss (Eq. 2)
│   ├── maskscore26.py                       #   MQS learned mask-quality head (17,089 params)
│   ├── train_stage_a.py                     #   Stage A joint training & continuation controls
│   └── stageb_raba.py                       #   Stage B Anchored Prototype Refinement (APR; Eqs. 3–4)
├── evaluation/                              # Quality scoring, plucking-zone & robustness evaluation
│   ├── eval_aqi.py                          #   Analytic Quality Index (AQI, Eq. 5) & COCOeval
│   ├── eval_plucking_zone.py                #   Skeleton stem/plucking-point (Eqs. 6–7) & AURC (Eq. 8)
│   ├── tau_sweep.py                         #   AQI temperature sensitivity sweep (Fig. S1)
│   └── strata_counts.py                     #   Contrast / luminance scene stratification (Table 9)
├── transfer/                                # Cross-generation YOLO transfer (YOLOv8s / YOLO11s)
├── deployment/                              # Jetson AGX Orin / Orin NX TensorRT FP16 pipeline
└── baselines/                               # Faithful YOLOv8-TEA reimplementation
```

> **Note on file names:** Original module and config file names (`hiresproto26.py`, `yolo26s-seghr.yaml`, `stageb_raba.py`) are preserved verbatim for backward compatibility and reproducibility; they implement the 320 × 320 fine-scale prototype head (BPL) and Stage B anchored prototype refinement (APR) described in the manuscript.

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

1. **Public tea shoot benchmark:** Download version 16 of the public *tea* dataset (CC BY 4.0) from [Roboflow Universe](https://universe.roboflow.com/tea-uim6p/tea-1jise/dataset/16). Use `manifests/public_split_70_15_15_manifest.json` to reproduce the exact source-grouped 70 / 15 / 15 (`train` / `DEV` / `TEST`) partition without source leakage across splits, and `manifests/stageb_train1916_manifest.json` for Stage B (APR).
2. **Trained model weights:** Trained model weights are available from the corresponding author upon reasonable request.

---

## Quick Start

```bash
# 1. Stage A training (BPL + MQS quality head)
python crispmask/train_stage_a.py --help

# 2. Stage B Anchored Prototype Refinement (APR)
python crispmask/stageb_raba.py --help

# 3. Training-free AQI evaluation & COCO mask AP
python evaluation/eval_aqi.py --help

# 4. Plucking-zone localisation & selective execution / robustness evaluation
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
  title   = {CrispMask: Real-time tea shoot instance segmentation with boundary-weighted prototype learning, anchored refinement, and mask-quality scoring},
  author  = {Yang, Zhiyuan and Guo, Haobin and Hou, Mingxin and Niu, Zhaojun and Yao, Yichen},
  journal = {Precision Agriculture},
  year    = {2026},
  note    = {Submitted}
}
```

## License

This project is released under the [MIT License](LICENSE).
