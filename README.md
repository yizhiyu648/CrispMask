# CrispMask

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of:

> **CrispMask: Real-time tea shoot instance segmentation with morphological fidelity learning, reference-anchored basis adaptation, and geometric confidence coupling**
>
> Zhiyuan Yang, Jiae Yang, Haobin Guo, Mingxin Hou*, Zhaojun Niu, Yujia Wang, Yichen Yao
> *Submitted to Biosystems Engineering (Elsevier)*

<p align="center">
  <img src="assets/overview.png" width="92%" alt="CrispMask architecture overview"/>
</p>

## Highlights

- **Geometric Confidence Coupling (GCC / AQI):** Ties instance confidence directly to mask quality via a training-free Analytic Quality Index (AQI) and a lightweight quality head, reducing strict-overlap selective risk (AURC) from **50.38%** to **21.58%** (−28.80 pp).
- **Morphological Fidelity Learning (MFL) & Reference-Anchored Basis Adaptation (RABA):** Upgrades the shared prototype basis to 320 × 320 with contour-weighted supervision and frozen-feature basis adaptation, adding only **0.25%** more parameters (**11.43 M → 11.46 M**).
- **Strict-Overlap & Plucking-Zone Gains:** Increases mask **AP₉₀** by **20.67 pp** (**22.91% → 43.58%**) on a source-grouped tea shoot benchmark, placing **96.17%** of plucking points on the thinnest shoots within 3 px of the reference cutting segment.
- **Training-Free Transfer & Edge Real-Time Speed:** AQI transfers directly without retraining across YOLOv8s-seg, YOLO11s-seg, YOLO26s-seg, and YOLOv8-TEA; the TensorRT FP16 segmentation and AQI pipeline runs at **102.2 FPS** (9.79 ms/frame) on a Jetson AGX Orin.

## Main Results

Results on the source-grouped public tea shoot test split (`TEST`, 3-seed mean ± SD):

| Method | Params (M) | AP (%) | AP₅₀ (%) | AP₇₅ (%) | AP₉₀ (%) | Thin-shoot 3-px Success (%) |
|---|---:|---:|---:|---:|---:|---:|
| Mask R-CNN (R50-FPN) | 43.97 | 45.29 ± 0.34 | 87.04 ± 0.04 | 42.44 ± 1.14 | 0.77 ± 0.45 | 65.75 ± 3.68 |
| SOLOv2 (R50-FPN) | 46.23 | 64.60 ± 0.62 | 88.26 ± 0.48 | 72.53 ± 0.17 | 31.81 ± 0.94 | 81.24 ± 0.54 |
| Mask2Former (Swin-T) | 47.40 | 63.98 ± 0.42 | 86.10 ± 2.27 | 71.54 ± 0.18 | 34.57 ± 1.63 | 87.80 ± 6.81 |
| YOLOv8s-seg | 11.79 | 64.92 ± 0.16 | 89.93 ± 0.31 | 76.45 ± 0.39 | 23.49 ± 0.53 | 92.03 ± 0.72 |
| YOLO11s-seg | 10.08 | 65.81 ± 0.27 | 90.98 ± 0.26 | 77.51 ± 0.87 | 24.23 ± 0.17 | 92.38 ± 1.31 |
| YOLO26s-seg (BASE) | 11.43 | 66.95 ± 0.06 | **92.25 ± 0.16** | 80.40 ± 0.21 | 22.91 ± 1.02 | 91.68 ± 0.61 |
| YOLOv8-TEA | 30.06 | 67.36 ± 0.24 | 91.49 ± 0.17 | 79.84 ± 0.59 | 26.59 ± 0.32 | 91.92 ± 0.15 |
| **CrispMask (ours)** | **11.46** | **73.67 ± 0.35** | 92.22 ± 0.50 | **85.15 ± 0.54** | **43.58 ± 0.45** | **96.17 ± 0.47** |

## Repository Structure

```text
CrispMask/
├── assets/overview.png                  # Architecture diagram
├── configs/yolo26s-seghr.yaml           # YOLO26s-seg with 320×320 HR prototype head
├── crispmask/                           # Core method (MFL, RABA, GCC)
│   ├── hiresproto26.py                  #   320×320 HR prototype output stage
│   ├── bwloss.py                        #   Contour-weighted mask BCE loss (Eq. 2)
│   ├── maskscore26.py                   #   GCC learned mask-quality head
│   ├── train_stage_a.py                 #   Stage A joint training
│   └── stageb_raba.py                   #   Stage B Reference-Anchored Basis Adaptation (Eqs. 3–4)
├── evaluation/                          # Quality scoring, plucking-zone & robustness evaluation
│   ├── eval_aqi.py                      #   Analytic Quality Index (AQI, Eq. 5) & COCOeval
│   ├── eval_plucking_zone.py            #   Skeleton stem/plucking-point (Eqs. 6–7) & AURC (Eq. 8)
│   ├── tau_sweep.py                     #   AQI temperature sensitivity analysis
│   └── strata_counts.py                 #   Contrast / luminance scene stratification
├── transfer/                            # Cross-generation YOLO transfer (YOLOv8s / YOLO11s)
├── deployment/                          # Jetson AGX Orin / Orin NX TensorRT FP16 pipeline
└── baselines/                           # Faithful YOLOv8-TEA reimplementation
```

## Installation

```bash
git clone https://github.com/yizhiyu648/CrispMask.git
cd CrispMask
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Preparation

> **Note:** No dataset images or annotations are distributed in this repository.

1. **Public tea shoot benchmark:** Download version 16 of the public *tea* dataset (CC BY 4.0) from [Roboflow Universe](https://universe.roboflow.com/tea-uim6p/tea-1jise/dataset/16). Group augmented copies and frames from the same capture source before splitting 70 / 15 / 15 into `train`, `val` (`DEV`), and `test` (`TEST`), and place YOLO-format labels under `./data/` with a standard `tea.yaml`.
2. **Pretrained weights, split manifests & field dataset (`MaojianField`):** Frozen source-grouped split manifests, trained weights, and the `MaojianField` evaluation images will be archived publicly via GitHub Releases / Zenodo upon manuscript acceptance.

## Quick Start

### 1. Stage A Training (MFL + GCC Quality Head)

```bash
python crispmask/train_stage_a.py --help
```

### 2. Stage B Reference-Anchored Basis Adaptation (RABA)

```bash
python crispmask/stageb_raba.py --help
```

### 3. Training-Free AQI Evaluation

```bash
python evaluation/eval_aqi.py --help
```

### 4. Plucking-Zone Localization & Operational Robustness

```bash
python evaluation/eval_plucking_zone.py --help
```

### 5. Jetson TensorRT FP16 Deployment

```bash
bash deployment/build_trt_engine.sh
python deployment/bench_jetson_fp16.py --help
```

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
