# NLA-VAD
Official PyTorch implementation of NLA-VAD: Normality Learning and Semantic Alignment for Weakly Supervised Video Anomaly Detection (ICVGIP 2026).
# NLA-VAD
### Normality Learning and Semantic Alignment for Weakly Supervised Video Anomaly Detection

> Official PyTorch implementation of **NLA-VAD**, a unified framework for Weakly Supervised Video Anomaly Detection (WS-VAD) that combines frozen CLIP representations, learnable normality prompts, temporal modeling, semantic alignment, and optional lightweight Test-Time Adaptation (TTA). The paper describes this overall framework, its optimization objectives, and its reported evaluation on UCF-Crime. :contentReference[oaicite:0]{index=0} :contentReference[oaicite:1]{index=1}

---

## 🚀 Highlights

- ✅ Frozen CLIP visual backbone
- ✅ Learnable Normality Prompts
- ✅ MLP-based Feature Calibration
- ✅ Temporal Transformer Encoder
- ✅ Graph Refinement Module
- ✅ Dual-Branch Learning
  - Classification Branch
  - Vision-Language Alignment Branch
- ✅ Adaptive Fusion Module
- ✅ Multiple Instance Learning (MIL)
- ✅ Contrastive Semantic Alignment
- ✅ Sparsity & Smoothness Regularization
- ✅ Diversity Regularization
- ✅ Optional Lightweight Test-Time Adaptation (TTA)

---

# Overall Architecture

```
                Input Video
                     │
                     ▼
        Frozen CLIP Visual Encoder
                     │
                     ▼
        MLP Feature Calibration
                     │
                     ▼
     Temporal Transformer Encoder
                     │
             Graph Refinement
                     │
      ┌──────────────┴──────────────┐
      ▼                             ▼
Classification Branch       Alignment Branch
      │                      Learnable Prompt
      │                             │
      ▼                             ▼
 Classification Score      Semantic Similarity
      └──────────────┬──────────────┘
                     ▼
             Adaptive Fusion
                     │
             Frame-level Scores
                     │
        Optional Test-Time Adaptation
                     │
                     ▼
            Final Anomaly Prediction
```

---

# Features

- Frozen CLIP visual representation
- Learnable semantic normality representation
- Temporal transformer modeling
- Graph refinement
- Adaptive feature calibration
- Vision-language semantic alignment
- MIL optimization
- Lightweight online Test-Time Adaptation
- Frame-level anomaly localization

---

# Repository Structure

```
NLA-VAD
│
├── configs/
│   └── base_config.yaml
│
├── dataset/
│
├── evaluation/
│
├── losses/
│   ├── mil_loss.py
│   └── calibration_loss.py
│
├── models/
│   ├── backbones.py
│   ├── projection.py
│   └── ttna_model.py
│
├── trainer/
│   ├── base_trainer.py
│   └── tta_engine.py
│
├── utils/
│   ├── config_manager.py
│   ├── logger.py
│   ├── seed.py
│   └── ucf_gt.py
│
├── visualization/
│   ├── curves.py
│   └── feature_viz.py
│
├── train.py
├── test.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

# Installation

```bash
git clone https://github.com/<username>/NLA-VAD.git

cd NLA-VAD

conda create -n nlavad python=3.10

conda activate nlavad

pip install -r requirements.txt
```

---

# Dataset

Current implementation supports

- UCF-Crime

Dataset structure

```
dataset/

    train/

    test/

    annotations/

    clip_features/
```

---

# Training

```bash
python train.py \
    --config configs/base_config.yaml
```

---

# Testing

```bash
python test.py \
    --config configs/base_config.yaml \
    --weights checkpoints/best_model.pth
```

---

# Test-Time Adaptation

Enable TTA

```bash
python test.py \
    --config configs/base_config.yaml \
    --weights checkpoints/best_model.pth \
    --tta_enabled true
```

---

# Loss Functions

The framework jointly optimizes

- Multiple Instance Ranking Loss
- Semantic Alignment Loss
- Sparsity Loss
- Temporal Smoothness Loss
- Diversity Loss

An additional calibration objective is used during optional Test-Time Adaptation. :contentReference[oaicite:2]{index=2} :contentReference[oaicite:3]{index=3}

---

# Experimental Results

| Method | Feature | Frame AUC (%) |
|----------|----------|--------------:|
| Sultani et al. | I3D | 74.92 |
| RTFM | I3D | 84.30 |
| MGFN | I3D | 86.98 |
| VadCLIP | CLIP | 88.02 |
| LAS-VAD | CLIP | 91.05 |
| **NLA-VAD (Ours)** | CLIP | **91.71** |
| **NLA-VAD + Optional TTA** | CLIP | **92.90** |

These values are reported in the submitted manuscript. :contentReference[oaicite:4]{index=4}

---

# Visualizations

The repository supports generating

- ROC Curve
- Precision-Recall Curve
- Temporal Score Curve
- Confusion Matrix
- t-SNE Visualization
- Feature Distribution
- Grad-CAM Visualization

The visualization modules are intended to produce publication-quality plots for these analyses. :contentReference[oaicite:5]{index=5} :contentReference[oaicite:6]{index=6}

---

# Citation

```bibtex
@inproceedings{nlavad2026,
  title={Normality Learning and Semantic Alignment for Weakly Supervised Video Anomaly Detection},
  author={Anonymous},
  booktitle={Proceedings of the Indian Conference on Computer Vision, Graphics and Image Processing (ICVGIP)},
  year={2026}
}
```

---

# Acknowledgements

This work builds upon recent advances in

- CLIP
- Weakly Supervised Video Anomaly Detection
- Vision-Language Models
- Multiple Instance Learning
- Test-Time Adaptation

---

# License

MIT License

---

## ⭐ If you find this repository useful, please consider giving it a star.
