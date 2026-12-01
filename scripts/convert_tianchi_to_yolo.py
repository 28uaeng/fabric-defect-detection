#!/usr/bin/env python3
"""Convert Tianchi fabric defect dataset to YOLO format."""
import zipfile, json, os, random
from pathlib import Path

ZIP_DIR = Path('D:/大创/data_fabric')
OUT_DIR = Path('fabric-defect-detection/data/tianchi_fabric')
IMG_W, IMG_H = 2446, 1000
VAL_SPLIT = 0.2

TRAIN_ZIPS = {
    'smartdiagnosisofclothflaw_round1train1_datasets_partA.zip': 'partA',
    'smartdiagnosisofclothflaw_round1train1_datasets_partB.zip': 'partB',
    'smartdiagnosisofclothflaw_round1train2_datasets.zip': 'guangdong1_round1_train2_20190828',
}


def main():
    random.seed(42)

    # Step 1: Build annotation DB
    print('=== Step 1: Building annotation database ===')
    all_annos = {}
    classes_set = set()

    for zip_name, root_dir in TRAIN_ZIPS.items():
        zip_path = ZIP_DIR / zip_name
        anno_path = root_dir + '/Annotations/anno_train.json'
        with zipfile.ZipFile(str(zip_path), 'r') as z:
            if anno_path not in z.namelist():
                continue
            annos = json.loads(z.read(anno_path).decode('utf-8'))
            msg = '  {}: {} annotations'.format(zip_name, len(annos))
            print(msg)
            for a in annos:
                fname = a['name']
                classes_set.add(a['defect_name'])
                all_annos.setdefault(fname, []).append({
                    'defect_name': a['defect_name'],
                    'bbox': a['bbox'],
                })

    classes = sorted(classes_set)
    class_map = {c: i for i, c in enumerate(classes)}
    print('  Total annotated images: {}'.format(len(all_annos)))
    print('  Total defect classes: {}'.format(len(classes)))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / 'classes.json', 'w', encoding='utf-8') as f:
        json.dump({i: c for i, c in enumerate(classes)}, f, ensure_ascii=False, indent=2)

    # Step 2: Scan all images
    print('')
    print('=== Step 2: Scanning all images ===')
    all_images = []
    for zip_name, root_dir in TRAIN_ZIPS.items():
        zip_path = ZIP_DIR / zip_name
        with zipfile.ZipFile(str(zip_path), 'r') as z:
            for name in z.namelist():
                if name.startswith('__MACOSX') or not name.endswith('.jpg'):
                    continue
                parts = name.replace('\\', '/').split('/')
                is_defect = 'defect_Images' in name
                is_normal = 'normal_Images' in name
                if not (is_defect or is_normal):
                    continue
                all_images.append({
                    'filename': parts[-1],
                    'is_defect': is_defect,
                    'zip_name': zip_name,
                    'inner_path': name,
                })

    ndef_total = sum(1 for i in all_images if i['is_defect'])
    nnor_total = len(all_images) - ndef_total
    msg = '  Total: {} images ({} defect + {} normal)'.format(len(all_images), ndef_total, nnor_total)
    print(msg)

    # Step 3: Split train/val
    print('')
    print('=== Step 3: Splitting train/val ===')
    random.shuffle(all_images)
    val_count = int(len(all_images) * VAL_SPLIT)
    val_images = all_images[:val_count]
    train_images = all_images[val_count:]
    print('  Train: {} images'.format(len(train_images)))
    print('  Val:   {} images'.format(len(val_images)))

    # Step 4: Extract and label
    print('')
    print('=== Step 4: Extracting images and writing labels ===')

    for split_name, split_imgs in [('train', train_images), ('val', val_images)]:
        img_dir = OUT_DIR / split_name / 'images'
        lbl_dir = OUT_DIR / split_name / 'labels'
        by_zip = {}
        for img in split_imgs:
            by_zip.setdefault(img['zip_name'], []).append(img)

        for zip_name, imgs in by_zip.items():
            zip_path = ZIP_DIR / zip_name
            with zipfile.ZipFile(str(zip_path), 'r') as z:
                for img in imgs:
                    fname = img['filename']
                    # Extract image
                    img_dir.mkdir(parents=True, exist_ok=True)
                    data = z.read(img['inner_path'])
                    with open(img_dir / fname, 'wb') as f:
                        f.write(data)
                    # Write label
                    if img['is_defect'] and fname in all_annos:
                        lbl_dir.mkdir(parents=True, exist_ok=True)
                        label_base = fname.rsplit('.', 1)[0] + '.txt'
                        with open(lbl_dir / label_base, 'w') as f:
                            for a in all_annos[fname]:
                                x1, y1, x2, y2 = a['bbox']
                                cx = ((x1 + x2) / 2) / IMG_W
                                cy = ((y1 + y2) / 2) / IMG_H
                                bw = (x2 - x1) / IMG_W
                                bh = (y2 - y1) / IMG_H
                                cls_id = class_map[a['defect_name']]
                                f.write('{} {:.6f} {:.6f} {:.6f} {:.6f}\n'.format(cls_id, cx, cy, bw, bh))

        msg = '  [{}] Extracted {} images from {}'.format(split_name, len(imgs), zip_name)
        print(msg)

    # Step 5: Create data.yaml
    print('')
    print('=== Step 5: Creating data.yaml ===')

    yaml_lines = []
    yaml_lines.append('# Tianchi Fabric Defect Dataset (YOLO format)\n')
    yaml_lines.append('# Source: Guangdong Smart Diagnosis of Cloth Flaw\n')
    yaml_lines.append('# Classes: ' + str(len(classes)) + ' defect types\n')
    yaml_lines.append('train: ' + str(OUT_DIR / 'train' / 'images') + '\n')
    yaml_lines.append('val: ' + str(OUT_DIR / 'val' / 'images') + '\n')
    yaml_lines.append('nc: ' + str(len(classes)) + '\n')
    yaml_lines.append('names:\n')
    for i, c in enumerate(classes):
        yaml_lines.append('  {}: "{}"\n'.format(i, c))

    with open(OUT_DIR / 'data.yaml', 'w', encoding='utf-8') as f:
        f.writelines(yaml_lines)

    # Summary
    print('')
    print('=' * 50)
    print('CONVERSION COMPLETE')
    print('=' * 50)
    for split_name in ['train', 'val']:
        img_dir = OUT_DIR / split_name / 'images'
        lbl_dir = OUT_DIR / split_name / 'labels'
        n_imgs = len(list(img_dir.glob('*.jpg'))) if img_dir.exists() else 0
        n_lbls = len(list(lbl_dir.glob('*.txt'))) if lbl_dir.exists() else 0
        msg = '  {}: {} images, {} labels'.format(split_name, n_imgs, n_lbls)
        print(msg)


if __name__ == '__main__':
    main()
