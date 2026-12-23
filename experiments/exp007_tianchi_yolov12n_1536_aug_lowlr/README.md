# exp007_tianchi_yolov12n_1536_aug_lowlr

实验名称：tianchi_yolov12n_1536_aug_lowlr

实验目的：在 `exp003` 的 1536 最佳权重上做保守微调，验证低学习率、Warmup、余弦退火和较弱增强能否避免 exp004 的退化。

状态：stopped（无有效增益）

依赖实验：`exp003_tianchi_yolov12n_1536_baseline`

最佳指标：epoch 2，`mAP50=0.37094`，`mAP50-95=0.15043`

停止记录：

- 训练到第 15 轮手动停止，未写入 `.complete`。
- 第 2 轮后指标未再提升，`lr0=0.001` 在 Warmup 结束进入第 3 轮后立即出现下降。
- `mosaic=1.0` 要到训练末段才关闭，而 `patience=30` 会在关闭 Mosaic 前触发早停，无法回答预设问题。
- 日志、结果和停止标记均保留，详见服务器实验目录中的 `.stopped`。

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

## 结论

该实验不再作为后续依赖，也不作为“低学习率微调无效”的有效证据。后续转向结构级多尺度颈部实验 `exp008`。
