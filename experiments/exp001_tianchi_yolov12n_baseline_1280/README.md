# exp001_tianchi_yolov12n_baseline_1280

实验名称：tianchi_yolov12n_baseline_1280

实验目的：在 `imgsz=1280`、`rect=true` 和 `data_v2.yaml` 下建立新的 YOLOv12n 基线，重点观察逐类 AP 和尾部类别 Recall。

状态：ready

依赖实验：无

最佳指标：待填写

## 运行

```bash
python scripts/run_experiment.py exp001_tianchi_yolov12n_baseline_1280
```

## 结果记录

跑完后将逐类 AP、分组 mAP 和 Recall 记录到这里，并在 `manifest.yaml` 中更新状态。逐类结果同时保存在 `evaluation_report.json` 和 `evaluation_per_class.csv`。

