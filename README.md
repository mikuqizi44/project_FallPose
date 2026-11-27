# FallPose — 基于姿态时空特征的跌倒检测系统

一个基于 MediaPipe Pose + BiLSTM-Attention 的跌倒检测系统，包含从姿态提取、时序特征构建、模型训练对比到 PyQt 实时报警界面的完整链路。本项目为本科毕业设计的开源实现，**仅供学习与研究使用**。

## 系统链路

```text
RGB 摄像头 / 视频
  → MediaPipe Pose（33 个人体关键点）
  → 姿态 + 几何 + 运动时序特征（150 维 / 32 帧窗口）
  → BiLSTM-Attention（时间注意力）
  → 报警状态机（阈值 + 连续窗口 + 姿态门限）
  → PyQt 监控界面 / 声音报警 / 事件日志
```

当前部署模型为**实验一算法对比**中选出的 BiLSTM-Attention（seed 42，验证 F1 0.9642）。三层实验体系的设计与结论见 [`docs/第6步-三层实验设计与模型对比.md`](docs/第6步-三层实验设计与模型对比.md)。

## 快速开始

### 方式一：直接运行便携版（推荐）

到 Releases 下载 `FallPose-Windows-x64-portable.zip`，解压后双击 `FallPose.exe`，无需安装 Python。点击「打开视频」选择本地视频，或点击「摄像头」实时检测。

### 方式二：源码运行

需要 Windows x64 + Python 3.8（其他版本未逐一验证）：

```powershell
pip install -r requirements.txt
python app/realtime_app.py
python app/realtime_app.py --source path/to/video.mp4
```

## 三层实验

| 实验 | 回答的问题 | 对比对象 |
|---|---|---|
| 实验一 算法对比 | 哪种方法整体效果最好 | 几何规则 / 随机森林 / LSTM / BiLSTM / BiLSTM-Attention |
| 实验二 网络结构比较 | 双向结构、注意力机制是否带来提升 | LSTM → BiLSTM → BiLSTM-Attention |
| 实验三 输入特征消融 | 不同特征组合是否有贡献 | 133 姿态 → 142 +几何 → 150 +运动 |

复现（需要原始数据集，见下）：

```powershell
python training/run_experiment_matrix.py --experiment all
python training/compare_all_experiments.py
```

## 关于数据集

**本仓库不包含原始视频数据集。** 实验使用 UR-Fall、GMDCSA24、UP-Fall 三个公开跌倒数据集，请自行从其官方渠道获取并遵守各自的使用协议。数据划分清单在 `dataset_splits/`，预处理与特征构建代码在 `data_pipeline/`。

仓库中仅包含训练后部署的单模型权重 `experiments/main_attention/best_attention_v2.pt`，用于开箱即用推理。

## 目录结构

```text
app/             PyQt 实时界面与推理引擎
inference/       模型加载、报警状态机、姿态判定
models/          序列模型定义（LSTM/BiLSTM/Attention 及可配置变体）
data_pipeline/   姿态提取、特征与时序窗口构建
training/        训练、评估、三层实验、完整性审计
configs/         模型与特征配置
deployment/      部署模型选择与报警阈值
docs/            技术文档（第1~8步 + 使用手册）
release_kit/     便携版封装 + GitHub 导出工具
reports/         实验报告与图表
```

## 封装与发布

- 便携版：`python release_kit/build_release.py`（生成 `releases/FallPose` 与 ZIP）
- 开源导出：`python release_kit/export_github.py`（生成隐私安全的 `github_export/FallPose`）

详见 [`release_kit/README.md`](release_kit/README.md)。

## 许可与声明

代码采用 MIT 许可，见 [LICENSE](LICENSE)。第三方运行时依赖（PyQt5、MediaPipe、PyTorch、OpenCV 等）各有其许可，见发布包中的 `dependency_notices.json`。

> 注意：训练模型与所使用视频数据集的再分发需要单独确认权利；本项目不包含任何论文草稿、答辩材料或个人身份信息。
