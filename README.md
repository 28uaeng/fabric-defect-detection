# 基于深度学习的纺织品瑕疵检测

大学生创新创业训练计划项目 | 西安工程大学 | 计算机科学学院

## 项目概述

本项目针对织物缺陷检测难题，提出三级技术方案：

1. **多通道GAN降噪** — RGB三通道分离 + U-Net残差生成模块 + 复合感知损失
2. **CNN-YOLO双分支正交融合** — CNN捕捉局部特征 + YOLOv12提取全局信息 + 正交融合
3. **异步对称对比学习** — 动量对比机制处理数据不平衡，自监督检测

## 项目信息

| 项目 | 内容 |
|------|------|
| 项目负责人 | 王红阳 |
| 指导教师 | 陈君（讲师） |
| 实施周期 | 2025.06 - 2026.06 |
| 预期成果 | 论文1篇 / 软著1项 / 研究报告1份 |

## 目录结构

详见 [PROJECT_GUIDE.md](./PROJECT_GUIDE.md) 中的目录结构说明。

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 查看数据集
# data/tianchi_fabric/ — 天池工业织物瑕疵数据集，YOLO格式，34类
# 当前训练配置使用 data/tianchi_fabric/data_v2.yaml

# 3. 运行第一个管理化实验
python scripts/run_experiment.py exp001_tianchi_yolov12n_baseline_1280

# 4. 校验和评估会自动执行；手动补评估时：
python scripts/validate_experiment.py exp001_tianchi_yolov12n_baseline_1280
python scripts/evaluate_experiment.py exp001_tianchi_yolov12n_baseline_1280
```

实验清单见 [experiments/README.md](./experiments/README.md)，管理规范见 [docs/实验管理规范.md](./docs/实验管理规范.md)，命令速查见 [docs/天池实验命令速查.md](./docs/天池实验命令速查.md)。

## 当前进度

- [x] 申报书撰写与立项
- [x] 核心技术调研（GAN去噪 / 双分支融合 / 对比学习）
- [x] 天池工业数据集整理（12406张，34类，YOLO格式）
- [x] 类别感知训练/验证划分与数据质量检查
- [x] 实验管理、自动校验和逐类评估工具
- [x] 天池 YOLOv12n 基线与对照实验（exp001-003、exp008-009）
- [x] 错误分析、NMS 冲突审计与后处理复核
- [ ] 多通道GAN降噪模块重跑
- [ ] CNN-YOLOv12双分支模型重跑
- [ ] 异步对比学习框架重跑
- [ ] 消融实验整理与指标核对
- [ ] 论文撰写与投稿
- [ ] 软件著作权申请
- [ ] 结题报告
