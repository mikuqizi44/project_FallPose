# 第 8 步：PyQt 实时系统

## 运行方式

在 PyCharm Terminal 中运行：

```powershell
python output/app/realtime_app.py
```

点击“打开视频”选择 MP4，或点击“摄像头”使用默认摄像头。也可以直接指定回放视频：

```powershell
python output/app/realtime_app.py --source data/UR-Fall/fall-01-cam0.mp4
```

## 界面职责

- 显示带姿态骨架的视频；
- 显示当前状态和跌倒概率；
- 确认报警时播放系统提示音；
- 将事件截图和 CSV 日志写入 `output/events/`。

模型、特征、状态机和离线推理使用同一套代码。界面不参与训练，也不能改变测试集结果。

## 论文验收路径

1. 用正常 ADL 视频回放，确认没有 `CONFIRMED`；
2. 用跌倒视频回放，确认产生一个事件ID和一张截图；
3. 用摄像头测试运行稳定性、FPS和报警延迟；
4. 将 `output/events/realtime_events.csv` 作为演示日志，不把无标签实时视频冒充测试集指标。
