# exp004_tianchi_yolov12n_1536_aug

实验名称：tianchi_yolov12n_1536_aug

实验目的：在 1536 高分辨率基线基础上加入数据增强，观察增强策略与高分辨率是否互补。

状态：ready

依赖实验：`exp003_tianchi_yolov12n_1536_baseline`

最佳指标：待填写

## 运行

```bash
python scripts/run_experiment.py exp004_tianchi_yolov12n_1536_aug
```

## 结果记录

重点比较逐类 AP、尾部类别 Recall，以及相对 `exp001`、`exp002`、`exp003` 的变化。
