#!/usr/bin/env python3
import csv, os

COL_M50 = 'metrics/mAP50(B)'
COL_M95 = 'metrics/mAP50-95(B)'
COL_P = 'metrics/precision(B)'
COL_R = 'metrics/recall(B)'

def best(csv_path):
    b = {'epoch': 0, 'mAP50': 0}
    with open(csv_path, 'r') as f:
        for row in csv.DictReader(f):
            m50 = float(row[COL_M50])
            if m50 > b['mAP50']:
                b = {'epoch': int(row['epoch']), 'mAP50': m50,
                     'mAP50-95': float(row[COL_M95]),
                     'precision': float(row[COL_P]),
                     'recall': float(row[COL_R])}
    return b

def get_curve(csv_path, checkpoints):
    lines = []
    with open(csv_path, 'r') as f:
        for row in csv.DictReader(f):
            e = int(row['epoch'])
            if e in checkpoints:
                m50 = float(row[COL_M50])
                m95 = float(row[COL_M95])
                p = float(row[COL_P])
                r = float(row[COL_R])
                lines.append(f'  Ep {e:3d}: mAP50={m50:.4f}  mAP50-95={m95:.4f}  P={p:.4f}  R={r:.4f}')
    return '\n'.join(lines)

def w(path, text):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f'  {path} ({len(text.encode("utf-8"))} bytes)')

R = 'fabric-defect-detection/experiments'

print('Generating READMEs...')

# ===== A2 =====
d = best(f'{R}/tianchi_yolov12n_improved/results.csv')
curve = get_curve(f'{R}/tianchi_yolov12n_improved/results.csv', [1,10,20,30,40,50,60,70,80,90,100,115,150,200])
t = f'''# Tianchi YOLOv12n Improved Baseline

Experiment purpose: Evaluate data augmentation effects on Tianchi dataset
Created: 2026-06-27 | GPU: RTX 4090 (24GB)

## Configuration

| Parameter | Value |
|-----------|-------|
| Model | YOLOv12n (from A1 best.pt) |
| Epochs | 200 |
| Batch | 32 |
| Image size | 640 |
| Augmentation | Mosaic=1.0, MixUp=0.2, RandAugment |
| Total time | ~4.5h |
| Best epoch | {d["epoch"]} |

## Validation Results (Best ep: {d["epoch"]})

| Metric | Value |
|--------|:----:|
| mAP50 | {d["mAP50"]:.4f} |
| mAP50-95 | {d["mAP50-95"]:.4f} |
| Precision | {d["precision"]:.4f} |
| Recall | {d["recall"]:.4f} |

### vs A1 Baseline (mAP50=0.343)

  mAP50: {d["mAP50"]/0.343-1:+.1%}
  mAP50-95: {d["mAP50-95"]/0.174-1:+.1%}
  Precision: {d["precision"]/0.448-1:+.1%}
  Recall: {d["recall"]/0.371-1:+.1%}

## Training Curve

{curve}

## Analysis

Data augmentation improved mAP50 by {d["mAP50"]/0.343-1:+.1%} over baseline.
Primary gain is in Precision (fewer false positives).
mAP50 stabilizes around 0.40 after epoch 80, no overfitting at 200 epochs.

## Files

weights/best.pt, weights/last.pt, results.csv, confusion_matrix.png
'''
w(f'{R}/tianchi_yolov12n_improved/README.md', t)

# ===== B2 =====
d = best(f'{R}/tianchi_dual_branch_v1/results.csv')
curve = get_curve(f'{R}/tianchi_dual_branch_v1/results.csv', [1,10,20,30,40,50,60,70,77,80,90,100])
t = f'''# Tianchi Dual-Branch v1 (CNN + YOLOv12n)

Experiment purpose: Validate dual-branch orthogonal fusion on Tianchi dataset
Created: 2026-06-27 | GPU: RTX 4090 (24GB)

## Configuration

| Parameter | Value |
|-----------|-------|
| CNN branch | ResNet18 (ImageNet pretrained) |
| Fusion | Gram-Schmidt orthogonal projection |
| YOLO init | Tianchi baseline (A1 best.pt) |
| Epochs | 100 |
| Batch | 32 |
| Image size | 640 |
| CNN lr | lr0 * 0.1 = 0.001 |
| Total time | ~3h |
| Best epoch | {d["epoch"]} |

## Validation Results (Best ep: {d["epoch"]})

| Metric | Dual-Branch | A1 baseline | A2 improved |
|--------|:----------:|:-----------:|:----------:|
| mAP50 | {d["mAP50"]:.4f} | 0.343 | 0.409 |
| mAP50-95 | {d["mAP50-95"]:.4f} | 0.174 | 0.203 |
| Precision | {d["precision"]:.4f} | 0.448 | 0.495 |
| Recall | {d["recall"]:.4f} | 0.371 | 0.372 |

## Training Curve

{curve}

## Analysis

Dual-branch outperforms A1 baseline (0.343 -> {d["mAP50"]:.3f}, +{d["mAP50"]/0.343-1:.1%})
but trails A2 improved (0.409). Unlike fabric-v8 where dual-branch matched baseline,
on Tianchi the data augmentation variant is stronger.

## Files

weights/best.pt, dual_branch_fusion.pt, results.csv, confusion_matrix.png
'''
w(f'{R}/tianchi_dual_branch_v1/README.md', t)

# ===== B3 =====
t = f'''# Tianchi Contrastive Pretraining v1 (MoCo)

Experiment purpose: MoCo unsupervised pretraining on Tianchi normal fabric images
Created: 2026-06-27 | GPU: RTX 4090 (24GB)

## Configuration

| Parameter | Value |
|-----------|-------|
| Encoder | ResNet18 |
| Method | MoCo (dim=128, K=4096, m=0.999, T=0.07) |
| Training data | tianchi_fabric train (7661 images, unlabeled) |
| Input size | 224x224 |
| Epochs | 200 |
| Batch | 128 |
| Optimizer | SGD (lr=0.03, cosine decay) |

## Checkpoints

| Epoch | File |
|:----:|------|
| 50 | checkpoint_0050.pt |
| 100 | checkpoint_0100.pt |
| 150 | checkpoint_0150.pt |
| 200 | checkpoint_0200.pt |
| 200 (encoder) | encoder_q.pt |

## Usage

  python scripts/train_dual_branch.py --contrast_weights experiments/tianchi_contrastive_v1/encoder_q.pt
'''
w(f'{R}/tianchi_contrastive_v1/README.md', t)

print('Done. 3 READMEs generated.')
