<div align="center">

# 陶瓷过滤机缺陷扇叶检测

**Ceramic Filter Defect Detection · YOLO11 + Temporal Confirmation**

从三维场景、数据标注到模型训练与视频推理的视觉检测项目。

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLO11](https://img.shields.io/badge/Detector-YOLO11-0F766E)
![License](https://img.shields.io/badge/License-AGPL--3.0-blue)
[![Tests](https://github.com/Nthsecond-JJ/ceramic-filter-defect-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Nthsecond-JJ/ceramic-filter-defect-detection/actions/workflows/tests.yml)

[效果展示](#效果展示) · [快速运行](#快速运行) · [检测原理](docs/PRINCIPLES.md) · [模型与指标](docs/MODEL_CARD.md) · [数据说明](docs/DATASET.md)

</div>

![缺损检测动态演示](assets/images/demo.gif)

## 项目简介

本项目面向陶瓷过滤机扇形滤板的可见缺损，使用 YOLO11 学习缺损区域的外观特征，并结合多帧确认规则处理视频中检测框的短暂波动。围绕同一设备，先探索单个滤板识别，再转向直接检测缺损区域，形成“场景构建 → 数据标注 → 模型训练 → 视频推理 → 结果检查”的实践流程。

“扇叶”在此指设备上的扇形滤板。主任务输出 `missing` 缺损框；前期 `blade` 模型单独保留，便于了解项目演进。当前展示基于**三维模型录屏的仿真场景**，尚未完成真实工业现场验证。

### 项目特点

- **可直接体验：** 仓库包含两套训练权重、输入示例和命令行推理入口。
- **视频时序处理：** 高置信度建立候选，最近 6 帧至少 3 次高分命中后显示，短时低分可延续。
- **不补画旧框：** 当前帧没有检测结果时，不以历史框冒充当前检测。
- **结果可追溯：** 保存训练曲线、原始指标 CSV、权重校验值和展示视频来源清单。
- **明确验证边界：** 区分训练验证集指标、历史演示素材与发布版运行验证。

## 效果展示

下列图片截自已有预测视频。点击图片打开视频文件；若当前 GitHub 页面未显示播放器，可点击视频页的 **View raw / Download** 下载播放。

| 常规外观：缺损定位 | 不同间距与外观：场景 005 |
|---|---|
| [![常规缺损检测](assets/images/missing-standard-2.jpg)](assets/videos/missing-standard.mp4) | [![场景005](assets/images/missing-scene-005-2.jpg)](assets/videos/missing-scene-005.mp4) |

| 背景与视角变化：场景 006 | 前期探索：滤板识别 |
|---|---|
| [![场景006](assets/images/missing-scene-006-2.jpg)](assets/videos/missing-scene-006.mp4) | [![滤板识别](assets/images/blade-detection-2.jpg)](assets/videos/blade-detection.mp4) |

**观察范围：** 这些素材展示不同可见外观下的预测输出，不能单凭截图判定每个框正确，也不构成未见场景的定量性能证明。历史视频没有完整参数记录，详见 [模型说明](docs/MODEL_CARD.md)。

## 快速运行

推荐 Python 3.10 或 3.11。先克隆仓库并安装依赖：

```bash
git clone https://github.com/Nthsecond-JJ/ceramic-filter-defect-detection.git
cd ceramic-filter-defect-detection
python -m venv .venv
```

Windows PowerShell 激活：`.\.venv\Scripts\Activate.ps1`；Linux/macOS 激活：`source .venv/bin/activate`。

```bash
python -m pip install -r requirements.txt
python predict.py --source examples/input.mp4 --device cpu
```

程序默认加载 `weights/missing-best.pt`，每次在 `outputs/时间戳/` 下生成：

```text
prediction.mp4     检测视频（不含音频）
frame_stats.csv    逐帧候选框数与显示框数
run.json           参数、类别、帧数及解码校验信息
```

CPU 可以运行，但速度取决于设备。NVIDIA GPU 用户先按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 安装匹配的版本，然后使用 `--device 0`。本仓库不提供未实测的实时帧率承诺。

### 使用自己的视频 / 比较单帧基线

```bash
python predict.py --source path/to/video.mp4 --device 0
python predict.py --source examples/input.mp4 --no-temporal --device cpu
python predict.py --source examples/input.mp4 --max-frames 30 --device cpu
```

滤板识别模型可用相同入口运行单帧预测：

```bash
python predict.py --weights weights/blade-best.pt --source examples/input.mp4 --no-temporal
```

多帧规则参数位于 [`src/temporal.py`](src/temporal.py)，用途及权衡见 [原理文档](docs/PRINCIPLES.md)。输出 MP4 使用 OpenCV `mp4v`，适合本地播放；上传网页前可另行转为 H.264，本仓库展示视频已完成转换。

### 发布版复现实例

以下视频由本仓库代码、随附权重和 5 秒输入示例重新生成，150 帧输出已逐帧解码验证，另有 [逐帧统计](reports/example-frame-stats.csv)。

[![发布版代码重新运行结果](assets/images/reproduced-example.jpg)](assets/videos/reproduced-example.mp4)

## 方法概览

```mermaid
flowchart LR
    A[三维场景与录屏] --> B[抽帧与缺损标注]
    B --> C[YOLO11l 微调]
    C --> D[逐帧检测与 NMS]
    D --> E[类别与 IoU 跨帧关联]
    E --> F[窗口投票与低分延续]
    F --> G[视频 + CSV + 运行记录]
```

本项目沿用 Ultralytics YOLO11 网络，未提出新的检测骨干。工程重点是围绕具体对象完成数据到结果的流程，并让时序规则可读、可验证、可调整。

## 实验记录

以下数据取自历史训练日志中 **mAP50-95 最高的同一轮**，均为验证集指标，不是独立测试集结果：

| 任务 | 模型 | 选取轮次 | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|
| 缺损检测 `missing` | YOLO11l | 132 | 90.91% | 93.31% | 95.14% | 51.09% |
| 滤板识别 `blade` | YOLO11m | 80 | 83.50% | 96.01% | 89.60% | 53.76% |

**指标限制：** 缺损数据集含 232 张训练图像、111 张验证图像；两集合有 17 个完全相同的图像文件哈希，且未建立独立测试集。指标可能偏乐观，不能表述为“实际检测准确率 95%”。未对多帧处理做带真值的定量对照。缺损训练配置上限为 500 轮，实际日志为 232 轮。

![缺损模型训练曲线](reports/missing/results.png)

<details>
<summary>查看 PR 曲线与混淆矩阵</summary>

![PR曲线](reports/missing/BoxPR_curve.png)
![混淆矩阵](reports/missing/confusion_matrix_normalized.png)

</details>

原始记录：[缺损训练 CSV](reports/missing/results.csv) · [滤板训练 CSV](reports/blade/results.csv) · [模型说明](docs/MODEL_CARD.md) · [数据审计](reports/dataset-audit.json)

## 重新训练

仓库未包含完整训练数据集。请准备有使用权限的数据，按完整视频或独立场景重建 train / val / test 划分，避免相邻帧泄漏。复制 [`configs/dataset.example.yaml`](configs/dataset.example.yaml)，修改数据集路径后运行：

```bash
python train.py --data configs/my_dataset.yaml --epochs 500 --device 0
```

原始训练参数归档在 `reports/*/args.yaml`。发布版训练入口默认关闭内存缓存以降低内存要求；首次训练可能需要下载 YOLO11 预训练权重。详见 [数据集说明](docs/DATASET.md)。

## 仓库结构

```text
├── predict.py              视频推理与逐帧结果保存
├── train.py                训练入口
├── src/temporal.py         多帧确认与低分延续
├── weights/                两套权重与 SHA-256 校验值
├── examples/input.mp4      可直接运行的 5 秒输入示例
├── assets/                 动图、检测截图与完整展示视频
├── reports/                训练记录、数据审计及验证记录
├── configs/                数据集配置示例
├── docs/                   原理、数据与模型说明
└── tests/                  时序规则边界测试
```

## 验证与后续方向

```bash
python -m unittest discover -s tests -v
```

测试覆盖高分确认、低分不能创建目标、低分超时、高分恢复、失联不补旧框、跨位置/类别隔离和超时重确认。发布验证记录见 [`reports/verification.json`](reports/verification.json)。

下一阶段优先重建无泄漏数据划分与独立测试集，再引入真实现场视频，统计事件级漏报、误报与告警延迟。双相机、PLC 告警和现场部署属于后续方向，当前未实现。

## 许可与致谢

采用 [AGPL-3.0](LICENSE)。检测框架来自 [Ultralytics](https://github.com/ultralytics/ultralytics)，视频处理使用 [OpenCV](https://opencv.org/)。上游代码与商标归原作者所有，使用与分发需遵守相应许可，详见 [Ultralytics 许可](https://www.ultralytics.com/license)。

作者：**Soren Lai / Nthsecond-JJ**。
