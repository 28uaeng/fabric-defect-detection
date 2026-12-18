# exp003_tianchi_yolov12n_1536_baseline

实验名称：tianchi_yolov12n_1536_baseline

实验目的：在 1536 输入分辨率下继续微调 `exp001` 权重，验证高分辨率能否改善小目标和尾部类别。

状态：ready

依赖实验：`exp001_tianchi_yolov12n_baseline_1280`

最佳指标：待填写

## 运行

```bash
python scripts/run_experiment.py exp003_tianchi_yolov12n_1536_baseline
```

## 结果记录

重点比较逐类 AP、分组 mAP、尾部类别 Recall，以及相对 `exp001` 和 `exp002` 的变化。
