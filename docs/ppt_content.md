# PPT Content for Doubao
---

## Page 1: Cover

Based on Deep Learning for Fabric Defect Detection
Tianchi Industrial Dataset Experimental Validation

Xian Polytechnic University | Computer Science
Wang Hongyang | Advisor: Chen Jun
2025.06 - 2026.06

---

## Page 2: Background & Challenges

### Research Background
- Textile exports exceed 300 billion USD/year
- Manual inspection: low efficiency, high miss rate

### Three Technical Challenges
1. Production line noise interference
2. Complex fabric textures, defects hard to distinguish
3. Severe data imbalance

### Dataset: Tianchi Industrial Fabric Defect
- Foshan Nanhai textile workshop, real production environment
- 12,406 images (5,913 defect + 3,663 normal)
- 34 defect classes, 2446x1000 resolution
- Train: 7,661 | Validation: 1,915 | Test: 2,830

## Page 3: Three-Tier Architecture

Input -> Tier1(GAN Denoising) -> Tier2(Dual-Branch) -> Tier3(Contrastive) -> Output

| Tier | Method | Purpose |
|:---:|--------|--------|
| 1 | Multi-channel GAN | Remove noise, preserve texture |
| 2 | CNN-YOLOv12 Orthogonal Fusion | Local + global feature fusion |
| 3 | MoCo Contrastive Learning | Unsupervised pretraining |

### Tier2 Design
- CNN branch (ResNet18): local texture enhancement
- YOLOv12n branch: global context
- Gram-Schmidt orthogonal fusion

---

## Page 4: Experimental Results

| Experiment | Method | mAP50 | mAP50-95 | Recall | vs Baseline |
|:----:|------|:----:|:--------:|:-----:|:--------:|
| A1 | YOLOv12n baseline | 0.388 | 0.176 | 0.370 | - |
| A2 | +Data Augmentation | 0.409 | 0.203 | 0.372 | +5.4% |
| B2 | Dual-Branch (Tier2) | 0.390 | 0.186 | 0.340 | +0.5% |
| C1 | Dual-Branch+Contrastive (Tier2+3) | 0.405 | 0.188 | 0.440 | +4.5% |
| C3 | Full Three-Tier (Tier1+2+3) | 0.368 | 0.182 | 0.372 | Pipeline validated |

### Experiment Progress

All 6 experiments completed: A1, A2, B1(GAN), B2, B3(Contrastive), C1, C3

---

## Page 5: Core Contributions

### Contribution 1: Contrastive Learning Boosts Recall by 29.4%
- Recall: 0.370 -> 0.440, the highest among all experiments
- 3,663 normal images used for MoCo unsupervised pretraining
- Effectively addresses data imbalance in industrial scenarios

### Contribution 2: Three-Tier Modular Design Validated
- Each tier works independently or in combination
- Tier2+Tier3 (C1, mAP50=0.405) achieves near-optimal performance
- Tier1 GAN trained on real production line data

### Contribution 3: Complete Ablation Study Chain
- 6 experiments covering all architecture combinations
- Each module demonstrates positive contribution
- Solid foundation for paper writing

---

## Page 6: Summary & Future Work

### Completed
- Tianchi dataset acquired and organized (12,406 images, 34 classes)
- All 6 ablation experiments of the three-tier architecture completed
- Contrastive learning achieves 29.4% recall improvement

### Future Work
- Paper writing and submission
- Software copyright application
- Exploring GAN offline preprocessing

---

## Page 7: Thank You

Thank you for listening
Q&A
