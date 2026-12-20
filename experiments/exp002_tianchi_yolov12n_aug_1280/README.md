# exp002_tianchi_yolov12n_aug_1280

实验名称：tianchi_yolov12n_aug_1280

实验目的：在 `exp001` 基线权重上验证数据增强，并修正训练阶段 `rect=false`。

状态：completed

依赖实验：`exp001_tianchi_yolov12n_baseline_1280`

最佳指标：

- mAP50：0.3941
- mAP50-95：0.1887
- Precision：0.4933
- Recall：0.3958
- 最佳 epoch：200

## 运行

```bash
python scripts/run_experiment.py exp002_tianchi_yolov12n_aug_1280
```

## 结果记录

相对 `exp001`，mAP50 提升 0.1407，mAP50-95 提升 0.0771，Recall 提升 0.0960。

分组 AP50：

- head：0.5354
- mid：0.3837
- tail：0.3696

这是目前三项实验中整体效果最好的一组。

