# 第 2 步：MediaPipe 单视频姿态可视化

## 目标

把一个 RGB 视频转换为三种结果：

1. 带人体骨架的 MP4，确认关键点跟随人体；
2. 首帧 JPG，方便快速查看；
3. 每帧 33 个关键点的 CSV，供后续特征和时序窗口使用。

## 在 PyCharm 中运行

打开 `output/data_pipeline/visualize_pose.py`，确认项目解释器仍为：

```text
D:\毕设-跌倒姿势数据集\output\.venv\Scripts\python.exe
```

在代码编辑区右键选择“运行 visualize_pose”。默认处理：

```text
data/UR-Fall/adl-01-cam0.mp4
```

UR-Fall 的 cam0 视频左右拼接了深度画面和 RGB 画面，脚本会自动只取右半部分 RGB 图像进行姿态提取。若需要检查原始拼接画面，可加 `--full-frame`。

也可以在 PyCharm Terminal 运行：

```powershell
python output/data_pipeline/visualize_pose.py
```

为了先快速调试 60 帧：

```powershell
python output/data_pipeline/visualize_pose.py --max-frames 60
```

指定一个跌倒视频：

```powershell
python output/data_pipeline/visualize_pose.py --input data/UR-Fall/fall-01-cam0.mp4
```

一次完整的调试命令是：

```powershell
python output/data_pipeline/visualize_pose.py --input data/UR-Fall/fall-01-cam0.mp4 --max-frames 90 --output-dir output/pose_demo/fall-01
```

输出目录：

```text
output/pose_demo/
```

## 如何理解 CSV

每一行是一帧。`pose_detected=1` 表示 MediaPipe 找到人体；每个 `landmark_XX` 有 `x/y/z/visibility` 四个值。`x`、`y` 是相对于图像宽高的归一化坐标，`z` 是相对深度，`visibility` 是关键点可见度。

`valid_pose_ratio` 是当前视频成功检测到人体的帧比例。它只是姿态提取质量指标，不是模型准确率。

UR-Fall 的部分 ADL 开头是空房间，因此前几帧出现 `pose=False` 正常；跌倒视频 `fall-01-cam0.mp4` 的 90 帧调试结果有效姿态比例为 1.0。

## 调试练习

在 `run()` 中给以下变量设置断点：

```python
frame_index
results.pose_landmarks
detected_frames
```

用 Debug 逐帧执行，观察没有检测到姿态时 CSV 如何写入空关键点，以及检测成功时 33 个关键点如何写入。后续质量控制会根据 `visibility` 和 `valid_pose_ratio` 处理这些情况。
