# 第 5 步：LSTM 基线训练

## 训练目标

LSTM 接收形状为 `[batch, 32, 150]` 的时序特征，输出 `normal` 和 `fall` 两个类别的 logits。MediaPipe 不在此阶段重新训练，真正学习本项目数据的是 LSTM。

## 关键原则

1. 均值和标准差只用训练集计算；
2. 训练集类别不平衡，因此使用加权交叉熵；
3. 每个 Epoch 后只用验证集计算 Recall 和 F1；
4. 验证集 F1 连续 10 轮不提升则早停；
5. 测试集不参与训练、早停或模型选择，只在冻结模型后评估一次。

默认配置：2 层 LSTM、hidden size 64、dropout 0.3、batch size 32、AdamW、学习率 0.001，最多 80 个 Epoch。

## 先做 3 轮调试训练

```powershell
python output/training/train_lstm.py --max-epochs 3 --run-name lstm_smoke
```

调试运行用于确认形状、反向传播和模型保存，不用于论文结果。

## 正式训练

```powershell
python output/training/train_lstm.py
```

训练输出位于 `output/experiments/lstm_baseline/`：

- `best_lstm.pt`：验证集 F1 最优模型；
- `standardizer.npz`：训练集标准化参数；
- `history.csv`：每轮损失和指标；
- `training_curves.png`：训练曲线；
- `training_summary.json`：最佳轮次和配置。

## 冻结后测试

正式训练完成后只运行一次：

```powershell
python output/training/evaluate_lstm.py
```

输出总体和分数据集 Accuracy、Precision、Recall、F1、混淆矩阵，同时保存每个测试窗口的跌倒概率。

## PyCharm 断点观察

在 `run_epoch()` 内观察：

```python
inputs.shape
labels.shape
logits.shape
loss
```

对应形状应为 `[batch, 32, 150]`、`[batch]` 和 `[batch, 2]`。`loss.backward()` 负责计算梯度，`optimizer.step()` 根据梯度更新 LSTM 参数，这就是模型学习发生的位置。
