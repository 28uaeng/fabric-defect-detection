# exp010_tianchi_yolov12n_cls_balanced_1280

实验名称：tianchi_yolov12n_cls_balanced_1280

实验目的：仅将 YOLOv12 分类 BCE 改为逆频率平方根正样本加权，验证能否降低类别混淆和尾部漏检

状态：running（2026-12-23 10:20 +08:00 启动）

依赖实验：`exp001_tianchi_yolov12n_baseline_1280`

唯一对照：`exp002_tianchi_yolov12n_aug_1280`

最佳指标：

待训练完成后填写。

## 单一变量

- 保留 `exp002` 的 YOLOv12n 结构、1280 分辨率、200 epochs、batch、随机种子、
  Mosaic/MixUp/CopyPaste/RandAugment、早停和 Mosaic 关闭策略。
- 只把分类 BCE 改为类别加权版本，权重公式为：
  `clip((N / (34 * n_c)) ** 0.5, 0.5, 3.0)`。
- 权重只作用于 BCE 的正样本项，不放大少数类的背景负样本；定位损失和 DFL 不变。
- 不进行图像重复采样，不修改 neck，也不修改 NMS。

训练前会生成 `class_weights.json`，记录每个类别的训练框数、原始权重和裁剪后权重。
该文件已归档在实验目录中。

## 运行

```bash
python scripts/run_experiment.py exp010_tianchi_yolov12n_cls_balanced_1280
```

## 配置

见 `config.yaml`。

## 预先确定的验收标准

至少满足一项，且收益不能只由验证集只有 4–5 个框的类别驱动：

- `mAP50-95` 相对 `exp002` 提升至少 `0.005`；
- 固定 `conf=0.25, IoU=0.5` 的 F1 提升至少 `0.01`。

同时必须检查高置信度类别混淆、head/mid/tail 分组和剔除极少数类别后的变化。

## 结果

待填写。
