
import sys, os, csv
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'yolov12'))

import cv2, numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ultralytics import YOLO

# LEGACY: 该脚本面向已删除的 4 类 fabric-v8 数据。天池 34 类分析需先重构。
MODEL_PATH = ROOT / 'experiments' / 'yolov12n_baseline' / 'weights' / 'best.pt'
DATA_YAML  = str(ROOT / 'data' / 'fabric-v8' / 'data.yaml')
OUT_DIR    = ROOT / 'experiments' / 'yolov12n_baseline' / 'error_analysis'
CONF       = 0.001
CLASS_NAMES = ['Cassure', 'Tache', 'defaut', 'fil tire ou gros']
COLORS     = ['#4ECDC4', '#FF6B6B', '#FFE66D', '#95E1D3']
OUT_DIR.mkdir(parents=True, exist_ok=True)

print('[1/7] Loading model...')
model = YOLO(MODEL_PATH)

val_img_dir = ROOT / 'data' / 'fabric-v8' / 'valid' / 'images'
val_lbl_dir = ROOT / 'data' / 'fabric-v8' / 'valid' / 'labels'
img_paths = sorted(list(val_img_dir.glob('*.jpg')) + list(val_img_dir.glob('*.png')))
print(f'     Validation images: {len(img_paths)}')

print('[2/7] Reading ground truth...')
gt_boxes = {}
for p in img_paths:
    lbl_file = val_lbl_dir / (p.stem + '.txt')
    boxes = []
    if lbl_file.exists():
        with open(lbl_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    boxes.append([int(parts[0])] + [float(x) for x in parts[1:5]])
    gt_boxes[p.name] = boxes

print(f'[3/7] Running inference (conf={CONF})...')
results = model(img_paths, conf=CONF, iou=0.5, device=0, verbose=False)

print('[4/7] Computing per-class metrics...')
def compute_metrics(gt_list, pred_list, num_classes=4, iou_thresh=0.5):
    stats = {c: {'tp': 0, 'fp': 0, 'fn': 0, 'total_gt': 0, 'ious': []} for c in range(num_classes)}
    for gt, pred in zip(gt_list, pred_list):
        gt_cls = [g[0] for g in gt]
        gt_boxes_norm = [g[1:5] for g in gt]
        for c in gt_cls:
            stats[c]['total_gt'] += 1
        pred_boxes_norm = []; pred_cls = []; pred_conf = []
        if pred is not None and len(pred.boxes) > 0:
            pred_boxes_norm = pred.boxes.xywhn.tolist()
            pred_cls = pred.boxes.cls.int().tolist()
            pred_conf = pred.boxes.conf.tolist()
        matched_gt = set(); matched_pred = set()
        for c in range(num_classes):
            c_gt_indices = [i for i, cls in enumerate(gt_cls) if cls == c]
            c_pred_indices = [i for i, cls in enumerate(pred_cls) if cls == c]
            for gi in c_gt_indices:
                best_iou = 0; best_pi = -1
                gx, gy, gw, gh = gt_boxes_norm[gi]
                for pi in c_pred_indices:
                    px, py, pw, ph = pred_boxes_norm[pi]
                    x1 = max(gx - gw/2, px - pw/2); y1 = max(gy - gh/2, py - ph/2)
                    x2 = min(gx + gw/2, px + pw/2); y2 = min(gy + gh/2, py + ph/2)
                    inter = max(0, x2 - x1) * max(0, y2 - y1)
                    union = gw*gh + pw*ph - inter
                    iou = inter / union if union > 0 else 0
                    if iou > best_iou:
                        best_iou = iou; best_pi = pi
                if best_iou >= iou_thresh and best_pi not in matched_pred:
                    stats[c]['tp'] += 1
                    stats[c]['ious'].append(best_iou)
                    matched_gt.add(gi); matched_pred.add(best_pi)
                else:
                    stats[c]['fn'] += 1
        for pi, c in enumerate(pred_cls):
            if pi not in matched_pred:
                stats[c]['fp'] += 1
    results_dict = {}
    for c in range(num_classes):
        s = stats[c]; total = s['total_gt']
        p = s['tp'] / (s['tp'] + s['fp']) if (s['tp'] + s['fp']) > 0 else 0
        r = s['tp'] / (s['tp'] + s['fn']) if (s['tp'] + s['fn']) > 0 else 0
        avg_iou = np.mean(s['ious']) if s['ious'] else 0
        results_dict[c] = {'tp': s['tp'], 'fp': s['fp'], 'fn': s['fn'], 'total_gt': total,
                           'precision': p, 'recall': r, 'detection_rate': s['tp']/total if total else 0,
                           'avg_iou': avg_iou}
    return results_dict, stats

gt_list = [gt_boxes[p.name] for p in img_paths]
metrics, raw_stats = compute_metrics(gt_list, results)

# Table formatting helper - avoids f-string format spec issues
def fmt_table():
    lines = []
    lines.append('=' * 60)
    lines.append('  Per-Class Detection Metrics (IoU=0.5)')
    lines.append('=' * 60)
    lines.append('')
    header = '{:<20} {:>6} {:>6} {:>6} {:>6} {:>8} {:>8} {:>8} {:>8}'.format(
        'Class', 'Total', 'TP', 'FP', 'FN', 'Prec', 'Rec', 'DetRate', 'AvgIoU')
    lines.append(header)
    lines.append('-' * 80)
    for c in range(4):
        m = metrics[c]
        line = '{:<20} {:>6} {:>6} {:>6} {:>6} {:>8.4f} {:>8.4f} {:>8.4f} {:>8.4f}'.format(
            CLASS_NAMES[c], m['total_gt'], m['tp'], m['fp'], m['fn'],
            m['precision'], m['recall'], m['detection_rate'], m['avg_iou'])
        lines.append(line)
    lines.append('-' * 80)
    lines.append('')
    d = metrics[2]
    lines.append('defaut class detailed analysis:')
    lines.append('  Total GT: {}'.format(d['total_gt']))
    lines.append('  TP (correct): {}'.format(d['tp']))
    lines.append('  FN (missed): {}'.format(d['fn']))
    lines.append('  FP (false alarm): {}'.format(d['fp']))
    lines.append('  Detection Rate: {:.1%}'.format(d['detection_rate']))
    lines.append('  Avg IoU: {:.4f}'.format(d['avg_iou']))
    return '\n'.join(lines)

with open(OUT_DIR / '01_class_metrics.txt', 'w') as f:
    f.write(fmt_table())

print('     -> 01_class_metrics.txt')
for c in range(4):
    m = metrics[c]
    print('     {}: total={}, TP={}, FP={}, FN={}, DetRate={:.1%}, AvgIoU={:.3f}'.format(
        CLASS_NAMES[c], m['total_gt'], m['tp'], m['fp'], m['fn'], m['detection_rate'], m['avg_iou']))

print('[5/7] Generating visualizations...')
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(4); width = 0.35
det_rates = [metrics[c]['detection_rate'] for c in range(4)]
avg_ious  = [metrics[c]['avg_iou'] for c in range(4)]
bars1 = ax.bar(x - width/2, det_rates, width, label='Detection Rate', color=COLORS, alpha=0.85)
bars2 = ax.bar(x + width/2, avg_ious, width, label='Avg IoU', color=COLORS, alpha=0.4, hatch='//')
for bar in bars1:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.02, '{:.2f}'.format(h), ha='center', fontsize=10)
for bar in bars2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.02, '{:.2f}'.format(h), ha='center', fontsize=10)
ax.add_patch(Rectangle((2 - width - 0.5, 0), width*2 + 1, 1.05, fill=False, edgecolor='red', linewidth=3, linestyle='--'))
ax.set_ylim(0, 1.1); ax.set_xticks(x)
ax.set_xticklabels(CLASS_NAMES, fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Per-Class Detection Rate ' + chr(38) + ' Average IoU (IoU=0.5)', fontsize=14)
ax.legend(fontsize=11); ax.grid(axis='y', alpha=0.3)
plt.tight_layout(); plt.savefig(OUT_DIR / '03_mAP50_comparison.png', dpi=150); plt.close()

print('[6/7] Collecting defaut error cases...')
defaut_info = {'missed': [], 'false_pos': [], 'detected': []}
for img_path, result, gt in zip(img_paths, results, gt_list):
    img = cv2.imread(str(img_path)); img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    gt_defaut = [g for g in gt if g[0] == 2]
    pred_defaut = []
    if result is not None and len(result.boxes) > 0:
        for box, cls, conf in zip(result.boxes.xywhn, result.boxes.cls, result.boxes.conf):
            if int(cls) == 2:
                xc, yc, bw, bh = box.tolist()
                pred_defaut.append({'bbox': [xc, yc, bw, bh], 'conf': float(conf)})
    for g in gt_defaut:
        _, gx, gy, gw, gh = g; best_iou = 0; best_pred = None
        for p in pred_defaut:
            px, py, pw, ph = p['bbox']
            x1 = max(gx - gw/2, px - pw/2); y1 = max(gy - gh/2, py - ph/2)
            x2 = min(gx + gw/2, px + pw/2); y2 = min(gy + gh/2, py + ph/2)
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            union = gw*gh + pw*ph - inter
            iou = inter / union if union > 0 else 0
            if iou > best_iou: best_iou = iou; best_pred = p
        size = 'small' if gw*gh < 0.01 else ('medium' if gw*gh < 0.05 else 'large')
        info = {'img_path': str(img_path), 'gt_bbox': [gx*w, gy*h, gw*w, gh*h],
                'gt_bbox_norm': [gx, gy, gw, gh], 'size': size, 'area_ratio': gw*gh}
        if best_iou >= 0.5 and best_pred:
            info['iou'] = best_iou; info['conf'] = best_pred['conf']; info['status'] = 'detected'
            defaut_info['detected'].append(info)
        else:
            info['best_iou'] = best_iou; info['best_conf'] = best_pred['conf'] if best_pred else 0
            info['status'] = 'missed'; defaut_info['missed'].append(info)
    matched_pred_indices = set()
    for g in gt_defaut:
        _, gx, gy, gw, gh = g
        for pi, p in enumerate(pred_defaut):
            px, py, pw, ph = p['bbox']
            x1 = max(gx - gw/2, px - pw/2); y1 = max(gy - gh/2, py - ph/2)
            x2 = min(gx + gw/2, px + pw/2); y2 = min(gy + gh/2, py + ph/2)
            inter = max(0, x2 - x1) * max(0, y2 - y1); union = gw*gh + pw*ph - inter
            iou = inter / union if union > 0 else 0
            if iou >= 0.5: matched_pred_indices.add(pi)
    for pi, p in enumerate(pred_defaut):
        if pi not in matched_pred_indices:
            px, py, pw, ph = p['bbox']
            defaut_info['false_pos'].append({'img_path': str(img_path), 'pred_bbox': [px*w, py*h, pw*w, ph*h], 'conf': p['conf']})

print('     defaut: detected={}, missed={}, false_pos={}'.format(
    len(defaut_info['detected']), len(defaut_info['missed']), len(defaut_info['false_pos'])))

def draw_grid(items, key, title, filename, max_items=24):
    if not items: return
    n = min(len(items), max_items); cols = min(6, n); rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3.5, rows*3.5))
    axes = axes.flatten() if rows*cols > 1 else [axes]
    for i in range(rows*cols):
        if i < n:
            item = items[i]
            img = cv2.imread(item['img_path']); img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[i].imshow(img)
            if key == 'missed':
                x, y, w, h = item['gt_bbox']; rect = Rectangle((x - w/2, y - h/2), w, h, linewidth=2, edgecolor='red', facecolor='none'); axes[i].add_patch(rect)
                axes[i].set_title('Missed | size={} area={:.3f}'.format(item['size'], item['area_ratio']), fontsize=8, color='red')
            elif key == 'false_pos':
                x, y, w, h = item['pred_bbox']; rect = Rectangle((x - w/2, y - h/2), w, h, linewidth=2, edgecolor='orange', facecolor='none'); axes[i].add_patch(rect)
                axes[i].set_title('FP | conf={:.2f}'.format(item['conf']), fontsize=8, color='orange')
            else:
                x, y, w, h = item['gt_bbox']; rect = Rectangle((x - w/2, y - h/2), w, h, linewidth=2, edgecolor='lime', facecolor='none'); axes[i].add_patch(rect)
                axes[i].set_title('TP | IoU={:.2f} conf={:.2f}'.format(item['iou'], item['conf']), fontsize=8, color='green')
            axes[i].axis('off')
        else:
            axes[i].axis('off')
    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout(); plt.savefig(OUT_DIR / filename, dpi=150, bbox_inches='tight'); plt.close()

draw_grid(defaut_info['missed'], 'missed', 'defaut - Missed Detections (False Negatives)', '04_missed_defaut_grid.png')
draw_grid(defaut_info['false_pos'], 'false_pos', 'defaut - False Positives', '05_fp_defaut_grid.png')
draw_grid(defaut_info['detected'], 'detected', 'defaut - Correct Detections (True Positives)', '08_tp_defaut_grid.png')

print('[7/7] Generating distribution plots...')
ious_detected = [d['iou'] for d in defaut_info['detected']]
confs_detected = [d['conf'] for d in defaut_info['detected']]
confs_fp = [d['conf'] for d in defaut_info['false_pos']]
detected_areas = [d['area_ratio'] for d in defaut_info['detected']]
missed_areas = [d['area_ratio'] for d in defaut_info['missed']]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
if ious_detected:
    axes[0].hist(ious_detected, bins=15, color='#4ECDC4', edgecolor='white', alpha=0.8)
    axes[0].axvline(np.mean(ious_detected), color='red', linestyle='--', label='Mean={:.3f}'.format(np.mean(ious_detected)))
    axes[0].set_xlabel('IoU'); axes[0].set_ylabel('Count')
    axes[0].set_title('defaut TP IoU Distribution (n={})'.format(len(ious_detected))); axes[0].legend()
if detected_areas and missed_areas:
    bins = np.linspace(0, max(max(detected_areas), max(missed_areas))*1.1, 15)
    axes[1].hist(detected_areas, bins=bins, alpha=0.7, color='#4ECDC4', label='Detected (n={})'.format(len(detected_areas)))
    axes[1].hist(missed_areas, bins=bins, alpha=0.7, color='#FF6B6B', label='Missed (n={})'.format(len(missed_areas)))
    axes[1].set_xlabel('Area Ratio'); axes[1].set_ylabel('Count')
    axes[1].set_title('defaut: Detected vs Missed by Size'); axes[1].legend()
if confs_detected and confs_fp:
    bins = np.linspace(0, 1, 20)
    axes[2].hist(confs_detected, bins=bins, alpha=0.7, color='#4ECDC4', label='TP conf (n={})'.format(len(confs_detected)))
    axes[2].hist(confs_fp, bins=bins, alpha=0.7, color='#FF6B6B', label='FP conf (n={})'.format(len(confs_fp)))
    axes[2].set_xlabel('Confidence'); axes[2].set_ylabel('Count')
    axes[2].set_title('defaut: TP vs FP Confidence'); axes[2].legend()
plt.tight_layout(); plt.savefig(OUT_DIR / '06_iou_distribution.png', dpi=150); plt.close()

# Summary report
with open(OUT_DIR / '07_error_analysis_summary.md', 'w') as f:
    f.write('# YOLOv12n - defaut Error Analysis Report\n\n')
    f.write('Model: {}\n\n'.format(MODEL_PATH))
    f.write('## 1. Per-Class Metrics\n\n')
    f.write('| Class | Total | TP | FP | FN | DetRate | AvgIoU |\n')
    f.write('|------|:---:|:--:|:--:|:--:|:-----:|:-------:|\n')
    for c in range(4):
        m = metrics[c]
        f.write('| {} | {} | {} | {} | {} | {:.1%} | {:.3f} |\n'.format(
            CLASS_NAMES[c], m['total_gt'], m['tp'], m['fp'], m['fn'], m['detection_rate'], m['avg_iou']))
    f.write('\n## 2. defaut Key Findings\n\n')
    d = metrics[2]
    f.write('- Correct (TP): {} ({:.1%})\n'.format(d['tp'], d['detection_rate']))
    f.write('- Missed (FN): {} ({:.1%})\n'.format(d['fn'], 1-d['detection_rate']))
    f.write('- False Positives (FP): {}\n'.format(d['fp']))
    f.write('- Avg IoU: {:.3f}\n'.format(d['avg_iou']))
    missed = defaut_info['missed']
    if missed:
        size_dist = defaultdict(int)
        for item in missed: size_dist[item['size']] += 1
        f.write('\n### Missed Size Distribution\n')
        for s in ['small', 'medium', 'large']:
            if s in size_dist: f.write('- {}: {}\n'.format(s, size_dist[s]))
        small_missed = sum(1 for d_ in missed if d_['size'] == 'small')
        if small_missed > len(missed) * 0.5:
            f.write('\nConclusion: Missed detections are mainly small targets.\n')
        else:
            f.write('\nConclusion: Missed detections distributed across sizes.\n')
    fp = defaut_info['false_pos']
    if fp:
        high_conf_fp = sum(1 for d_ in fp if d_['conf'] > 0.5)
        f.write('\n### False Positive Analysis\n')
        f.write('- High-conf FP (conf>0.5): {}\n'.format(high_conf_fp))
        if high_conf_fp > 0:
            f.write('- Check if these are unlabeled ground truths.\n')
    f.write('\n## 3. Improvement Suggestions\n\n')
    fn_ratio = d['fn'] / d['total_gt'] if d['total_gt'] > 0 else 0
    if fn_ratio > 0.5:
        f.write('- Miss rate exceeds 50%:\n')
        f.write('  1. Add more defaut training samples\n')
        f.write('  2. Increase Mosaic/MixUp augmentation\n')
        f.write('  3. Consider Focal Loss or class-balanced sampling\n')
    else:
        f.write('- Miss rate is acceptable but can improve:\n')
        f.write('  1. Hard Example Mining on missed samples\n')
        f.write('  2. Targeted augmentation for defaut class\n')
    if d['avg_iou'] < 0.6:
        f.write('- Avg IoU ({:.3f}) is low:\n'.format(d['avg_iou']))
        f.write('  1. Tune regression loss weights\n')
        f.write('  2. Try CIoU / DIoU loss\n')

print()
print('=' * 60)
print('  Error analysis complete!')
print('  Output: {}'.format(OUT_DIR))
print('=' * 60)
