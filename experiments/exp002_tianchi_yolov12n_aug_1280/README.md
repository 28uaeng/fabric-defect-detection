# exp002_tianchi_yolov12n_aug_1280

实验名称：tianchi_yolov12n_aug_1280

实验目的：在 `exp001` 基线权重上验证数据增强和尾部类别增强策略，数据使用 `data_v2.yaml`。

状态：ready

依赖实验：`exp001_tianchi_yolov12n_baseline_1280`

最佳指标：待填写

## 运行

```bash
python scripts/run_experiment.py exp002_tianchi_yolov12n_aug_1280
```

## 结果记录

重点比较逐类 AP、尾部类别 Recall，以及相对 `exp001` 的变化。逐类结果见 `evaluation_report.json` 和 `evaluation_per_class.csv`。

