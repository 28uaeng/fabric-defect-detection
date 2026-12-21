# exp007_tianchi_yolov12n_1536_aug_lowlr

实验名称：tianchi_yolov12n_1536_aug_lowlr

实验目的：在 `exp003` 的 1536 最佳权重上做保守微调，验证低学习率、Warmup、余弦退火和较弱增强能否避免 exp004 的退化。

状态：ready

依赖实验：`exp003_tianchi_yolov12n_1536_baseline`

最佳指标：待填写

## 运行

```bash
python scripts/run_experiment.py exp007_tianchi_yolov12n_1536_aug_lowlr
```

## 关键设置

- `optimizer: SGD`
- `lr0: 0.001`
- `cos_lr: true`
- `warmup_epochs: 3`
- `mixup: 0.0`
- `copy_paste: 0.05`
- `close_mosaic: 10`
