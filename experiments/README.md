# 实验目录

本目录按 `manifest.yaml` 管理所有实验。

## 快速使用

创建实验：

```bash
python scripts/new_experiment.py exp003_tianchi_dual_branch_v2 \
  --name "Tianchi dual branch v2"
```

运行实验：

```bash
python scripts/run_experiment.py exp001_tianchi_yolov12n_baseline_1280
```

校验训练产物：

```bash
python scripts/validate_experiment.py exp001_tianchi_yolov12n_baseline_1280
```

逐类评估：

```bash
python scripts/evaluate_experiment.py exp001_tianchi_yolov12n_baseline_1280
```

归档实验：

```bash
bash scripts/archive_experiment.sh exp001_tianchi_yolov12n_baseline_1280
```

## 当前计划

| 实验 | 状态 | 说明 |
|------|------|------|
| `exp001_tianchi_yolov12n_baseline_1280` | completed | 高分辨率 YOLOv12n 基线 |
| `exp002_tianchi_yolov12n_aug_1280` | completed | 增强基线，当前最稳健候选 |
| `exp003_tianchi_yolov12n_1536_baseline` | completed | 1536 高分辨率基线 |
| `exp004_tianchi_yolov12n_1536_aug` | completed | 1536 高分辨率增强版，早停负结果 |
| `exp007_tianchi_yolov12n_1536_aug_lowlr` | stopped | 第 15 轮停止，无有效增益 |
| `exp008_tianchi_yolov12n_mspc_neck_1280` | completed | 颈部 MSPC 条带卷积，整体增益不显著 |
| `exp009_tianchi_yolov12n_balclass_1280` | completed | 少数类重复采样，尾部指标上升但稳健性不足 |
| `exp010_tianchi_yolov12n_cls_balanced_1280` | running | 分类 BCE 正样本加权，单一变量对照 `exp002` |
| `exp003_tianchi_dual_branch_v2` | blocked | 双分支代码需先修复 |
| `exp004_tianchi_contrastive_v2` | blocked | 正常图对比学习代码需先修复 |
| `exp005_tianchi_dual_branch_contrastive_v2` | blocked | 依赖 exp003、exp004 |
| `exp006_tianchi_gan_hold` | hold | 等待真实噪声数据 |

详细状态见 [manifest.yaml](./manifest.yaml)。

完整规范见 [docs/实验管理规范.md](../docs/实验管理规范.md)。

