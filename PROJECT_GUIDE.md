# 项目规范手册 Project Guide

## 1. 项目定位

基于深度学习的纺织品瑕疵检测系统研发，创新训练项目。

- **学校**：西安工程大学 · 计算机科学学院
- **负责人**：王红阳（19192112260, 3434783147@qq.com）
- **导师**：陈君（chenjun@xpu.edu.cn）
- **周期**：2025.06 — 2026.06

## 2. 目录结构

```
D:\大创\中期\
├── README.md                  # 项目概览（给新人/评委看）
├── PROJECT_GUIDE.md           # ← 本文件，项目规范
├── requirements.txt           # Python 依赖清单
│
├── data/                      # 【数据集目录】
│   ├── tianchi_fabric/        # 天池工业织物瑕疵数据集（YOLO格式, 34类）
│   │   ├── train_v2/          # 类别感知训练集 images + labels (7661张)
│   │   ├── valid_v2/          # 类别感知验证集 (1915张)
│   │   ├── test/              # 测试集 (2830张)
│   │   ├── data_v2.yaml       # 当前数据集配置文件
│   │   └── split_manifest_v2.csv
│   ├── tianchi_classes.json   # 天池类别映射
│   └── tianchi_fabric.zip     # 原始压缩包（备份，不解压）
│
├── src/                       # 【自定义代码】
│   ├── data/                  # 数据加载和预处理
│   │   ├── dataset.py         # 数据集加载（YOLO格式 / H5格式）
│   │   └── preprocess.py      # 预处理（去噪、增强、分通道）
│   ├── models/                # 模型定义
│   │   ├── baselines/         # 基线模型（YOLOv8/v12 封装）
│   │   ├── gan_denoising/     # 多通道 GAN 降噪模块
│   │   ├── dual_branch/       # CNN-YOLO 双分支正交融合
│   │   └── contrastive/       # 异步对称对比学习（占位）
│   ├── training/              # 训练流程
│   │   ├── trainer.py         # 通用训练器
│   │   └── utils.py           # 训练工具（EarlyStopping 等）
│   ├── evaluation/            # 评估
│   │   ├── metrics.py         # 指标（PSNR, mAP 等）
│   │   └── visualize.py       # 可视化（检测结果、曲线）
│   ├── configs/               # 实验配置（YAML）
│   │   ├── baseline.yaml      # 基线配置
│   │   └── dual_branch.yaml   # 双分支配置
│   └── utils/                 # 全局工具
│       └── helpers.py         # 路径管理、随机种子等
│
├── experiments/               # 【实验结果】
│   └── tianchi_yolov12n_baseline/  # 天池 YOLOv12n 基线实验结果
│       ├── weights/           # 模型权重
│       ├── results.csv        # 训练指标（每轮）
│       ├── results.png        # 指标曲线
│       ├── confusion_matrix.png
│       └── README.md          # 实验说明（含结论)
│
├── notebooks/                 # 【Jupyter Notebook】探索分析
├── scripts/                   # 【批处理脚本】训练/评估/环境
│
├── docs/                      # 【文档】
│   ├── 核心技术调研文档.md       # 项目核心技术调研
│   └── 研究背景与创新点总结.md    # 研究背景总结
│
├── outputs/                   # 【输出物】
│   ├── figures/               # 论文用图
│   └── reports/               # 中期/结题报告
│
├── assets/                    # 【静态资源】框架图、流程图
├── references/                # 【参考文献】论文PDF
│
└── yolov12/                   # 【YOLOv12 官方代码】（第三方，不动）
```

## 3. 编码规范

### 3.1 Python

- 遵循 PEP 8，行宽 100 字符
- 使用 `snake_case` 命名变量和函数
- 使用 `PascalCase` 命名类
- 使用 `UPPER_SNAKE_CASE` 命名常量

### 3.2 导入顺序

按以下分区排列，每组间空一行：

1. Python 标准库（os, sys, pathlib ...）
2. 第三方库（torch, cv2, numpy ...）
3. 本项目模块（src.data, src.models ...）

### 3.3 文档字符串

公共函数和类必须加 docstring，格式：

```python
def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio between two images."""
    ...
```

### 3.4 提交前检查清单

- [ ] 删除调试用的 print
- [ ] 代码无语法错误
- [ ] 有必要的类型注解
- [ ] 函数的意图清晰（命名或注释）

## 4. 实验管理规范

当前统一使用 `experiments/manifest.yaml` 和 `scripts/run_experiment.py` 管理实验，完整流程见 `docs/实验管理规范.md`。

### 4.1 实验命名

格式：`{模型简称}_{核心改动}_{日期}`

示例：

| 命名 | 含义 |
|------|------|
| baseline_yolov8n | 基线 YOLOv8n |
| gan_denoising_v1 | GAN 去噪第一版 |
| dual_branch_cnn18_yolov12n | CNN(ResNet18) + YOLOv12n |
| contrastive_moco_v1 | MoCo 对比学习第一版 |

### 4.2 每次实验必须包含

一个实验完成后，在 `experiments/` 下建立同名文件夹，包含：

1. **README.md** — 实验目的、配置、结果、分析
2. **config.yaml** — 所用配置（直接复制 src/configs/ 中的或 ultralytics 的 args.yaml）
3. **metrics** — 核心指标表（mAP, Precision, Recall 等）
4. **visualizations** — PR曲线、混淆矩阵、训练曲线
5. **weights/** — 最佳权重文件（可选，大文件不上传）

### 4.3 实验结果记录模板

每次实验在 README.md 中按此模板记录：

```markdown
# 实验名称

实验目的：...
创建日期：YYYY-MM-DD
GPU：RTX 4090

## 配置
| 参数 | 值 |
|------|-----|
| 模型 | ... |
| Epochs | ... |

## 验证集结果
| 指标 | 值 |
|------|-----|
| mAP50 | ... |

## 各类别 mAP50
| 类别 | mAP50 |
|------|--------|
| ...  | ...    |

## 分析
- 相比基线的改进点：
- 存在的问题：
- 下一步计划：
```

## 5. 数据集管理

### 5.1 添加新数据集

1. 将原始数据放入 `data/{数据集名称}/`
2. 确保数据格式统一
   - 图像格式：JPG 或 PNG
   - 标注格式：YOLO格式（txt，一行一个目标）
   - 或 HDF5 格式（说明数据shape和结构）
3. 在数据集目录下放置 README.md，说明：
   - 来源
   - 类别与数量
   - 训练/验证/测试划分
   - 使用注意

### 5.2 数据集命名规范

- 数据集目录名：`{场景}-{格式}`，如 `tianchi_fabric`(天池工业织物数据)
- 不移动原始压缩包，保留在数据集目录下作为备份

## 6. 模型命名规范

| 前缀 | 含义 |
|------|------|
| yolo_ | YOLO 系列模型 |
| gan_ | GAN 相关模型 |
| dual_ | 双分支模型 |
| cnn_ | CNN 分支 |
| contrast_ | 对比学习相关 |

变量名示例：
```python
denoised_r, denoised_g, denoised_b = multi_channel_gan(noisy_r, noisy_g, noisy_b)
fused_feat = orthogonal_fusion(local_feat, global_feat)
```

## 7. GPU 租赁说明

本项目计划租赁 RTX 4090 进行训练。

### 7.1 推荐平台

- **AutoDL**（国内首选，学生认证折扣）
- **智星云**（GPU种类多）
- **腾讯云/阿里云**（有学生优惠）

### 7.2 使用建议

- 租用前在本地调试好代码和配置，避免空跑浪费
- 训练前确认 batch size 不超过 24GB 显存（4090: 24GB）
- YOLOv8n/v12n 可在 4090 上 batch=32~64
- 大模型（v12m/v12l）建议 batch=16
- 训练日志和权重及时下载到本地 `experiments/` 目录
- 租用期建议集中完成一组实验，而非零散多次租用

### 7.3 成本控制

预算共 7000 元，其中 GPU 租赁 2000 元，论文版面费 3000 元。
按 4090 约 2.5元/小时 计算，约可租 800 小时。
建议优先在本地用 CPU 完成数据处理、代码调试等非GPU工作。

## 8. 工作流程

单人工位下的推荐工作流：

```
1. 设计阶段（不租GPU）
   └ 在 notebooks/ 中做数据探索和可视化
   └ 在 src/ 中编写/修改模型代码
   └ 本地测试代码能跑通（batch=1, 少量数据）

2. 调参阶段（租GPU）
   └ 租用 4090，运行多组对比实验
   └ 实验结果保存到 experiments/{实验名}/
   └ 记录关键指标和分析

3. 分析阶段（不租GPU）
   └ 在 notebooks/ 中分析实验结果
   └ 更新 docs/ 中的技术文档
   └ 准备论文图表到 outputs/figures/
```

## 9. 文档管理

- **docs/**：技术文档、调研笔记、背景总结（中文）
- **docs/references/**：论文PDF、技术报告
- **notebooks/**：交互式探索和分析（每个notebook以编号开头，如 `01_data_eda.ipynb`）
- **outputs/figures/**：用于论文和答辩的正式图片
- **outputs/reports/**：中期报告、结题报告

文档用 Markdown 书写，数学公式用 LaTeX 语法（$...$）。

## 10. 最终交付物核对清单

结题前确认以下材料齐全：

- [ ] 源代码（README.md 说明运行方式）
- [ ] 实验记录（所有 experiments/ 下的 README）
- [ ] 论文 1篇（可投稿到纺织或计算机相关期刊）
- [ ] 软件著作权 1项（检测系统）
- [ ] 研究工作总报告 1份
- [ ] 论文/答辩用图表（outputs/figures/）
- [ ] 参考文献整理（references/）


## 11. 远程部署与热修复规范

### 11.1 代码分发原则

- 本地代码是唯一可信源，云上代码通过上传同步
- 每次在云上手动修改代码后，必须同步回本地
- 推荐使用一次性脚本（patch_*.py）进行远程代码修改，避免逐行 sed

### 11.2 一次性脚本规范

当需要在远程 GPU 实例上修改代码时，优先写一个自包含的 Python 脚本：

`
patch_功能描述.py
├── 读取目标文件
├── 执行字符串替换 / 行操作
├── 验证语法（py_compile）
├── 打印修改摘要
└── 自动删除自身（os.remove(__file__)）
`

脚本约束：
- 脚本必须是自包含的，不依赖云上未安装的库
- 修改后必须用 py_compile 验证语法
- 修改后自动删除自身，不留垃圾文件
- 本地必须同步做相同修改

### 11.3 热修复工作流

`
本地修改代码
    ↓
写一次性脚本 patch_xxx.py
    ↓
上传到云（scp / JupyterLab 拖拽）
    ↓
在云上执行 python patch_xxx.py
    ↓
确认输出：修改摘要 + Syntax OK
    ↓
运行实验
    ↓
将实验数据下载到本地
    ↓
本地同步修改（与脚本内容一致）
    ↓
提交
`

### 11.4 禁止的做法

- 禁止在云上直接编辑 .py 文件后不回传本地
- 禁止使用复杂 sed 命令逐行修改代码（难以追踪）
- 禁止在云上运行未经本地验证的代码
- 禁止修改云上第三方库（yolov12/ 目录）的源代码
