# exp003_tianchi_yolov12n_1536_baseline

实验名称：tianchi_yolov12n_1536_baseline

实验目的：在 1536 输入分辨率下继续微调 `exp001` 权重，验证高分辨率能否改善小目标和尾部类别。

状态：completed

依赖实验：`exp001_tianchi_yolov12n_baseline_1280`

最佳指标：

- mAP50：0.3721
- mAP50-95：0.1508
- Precision：0.3930
- Recall：0.4147
- 最佳 epoch：139

## 运行

```bash
python scripts/run_experiment.py exp003_tianchi_yolov12n_1536_baseline
```

## 结果记录

相对 `exp001`，mAP50 提升 0.1188，Recall 提升 0.1149。

相对 `exp002`，mAP50 低 0.0220，mAP50-95 低 0.0380，Precision 低 0.1004，
但 Recall 高 0.0189。

分组 AP50：

- head：0.5551
- mid：0.3620
- tail：0.3381

结论：1536 高分辨率提高了 Recall，但整体 mAP、精确率和尾部类别 AP50 仍未超过 exp002。
