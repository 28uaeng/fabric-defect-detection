# exp001_tianchi_yolov12n_baseline_1280

实验名称：tianchi_yolov12n_baseline_1280

实验目的：在 `imgsz=1280`、`rect=true` 和 `data_v2.yaml` 下建立新的 YOLOv12n 基线，重点观察逐类 AP 和尾部类别 Recall。

状态：completed

依赖实验：无

最佳指标：

- mAP50：0.2533
- mAP50-95：0.1116
- Precision：0.3635
- Recall：0.2998

## 运行

```bash
python scripts/run_experiment.py exp001_tianchi_yolov12n_baseline_1280
```

## 结果记录

逐类结果保存在 `evaluation_report.json` 和 `evaluation_per_class.csv`。

主要问题：

- 整体 mAP 仍然偏低，尾部类别最明显。
- 云织、浪纹档、色差档等类别的验证样本极少且 AP 接近 0。
- 0.25 置信度下召回率几乎为 0，说明模型输出置信度偏低，不能直接用于高阈值部署。
- 训练使用了 `rect=true`，Ultralytics 会设置 `shuffle=false`，后续实验改为 `rect=false`。

