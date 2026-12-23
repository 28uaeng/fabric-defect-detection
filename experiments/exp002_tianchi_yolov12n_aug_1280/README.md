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

## 部署后处理

完整验证集和 5 折交叉验证选择 `conf=0.16`、`iou=0.4`。但原生
`agnostic_nms=True` 会额外压掉 94 个原本匹配正确的跨类别真阳性，因此不能直接用于部署。

更保守的 `guarded_conflict` 规则只在“高置信框 `>=0.50` 抑制高度重叠的弱框 `<=0.25`”
时允许跨类别抑制，其余重叠保留。固定阈值 F1 为 `0.5138`，Precision 为 `0.5469`，
Recall 为 `0.4844`，5 折均选择同一组 `conf` 与 IoU。该规则不是 Ultralytics 原生参数，
仍需接入自定义预测器并在独立测试集上确认。标准 mAP 评估继续使用类别感知 NMS 和低置信度。

候选参数和审计结果记录在 [postprocess_recommendation.json](./postprocess_recommendation.json)，
分析过程见 [错误分析与后处理结论](../../docs/错误分析与后处理结论.md)。

