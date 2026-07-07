import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import os

# 创建输出文件夹
if not os.path.exists("../output"):
    os.mkdir("../output")
if not os.path.exists("../model"):
    os.mkdir("../model")

# 1. 读取csv数据集
df = pd.read_csv("../data/flow_data.csv")
print("原始数据前5行：")
print(df.head())

# 2. 数据归一化
scaler = MinMaxScaler(feature_range=(0, 1))
scale_data = scaler.fit_transform(df)

# 3. 构造时序样本（滑动窗口）
def create_dataset(dataset, look_back=5):
    X, Y = [], []
    for i in range(look_back, len(dataset)):
        X.append(dataset[i-look_back:i, :])
        Y.append(dataset[i, -1])
    return np.array(X), np.array(Y)

look_back = 5
X, y = create_dataset(scale_data, look_back)

# 划分训练集、测试集
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]
print(f"训练集形状 X_train:{X_train.shape}, y_train:{y_train.shape}")
print(f"测试集形状 X_test:{X_test.shape}, y_test:{y_test.shape}")

# 4. 搭建LSTM模型
model = Sequential()
model.add(LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dropout(0.2))
model.add(LSTM(32))
model.add(Dropout(0.2))
model.add(Dense(1))
model.compile(loss="mse", optimizer="adam")
model.summary()

# 5. 训练模型
history = model.fit(
    X_train, y_train,
    epochs=60,
    batch_size=8,
    validation_data=(X_test, y_test)
)

# 保存模型
model.save("../model/lstm_model.h5")

# 6. 预测
y_pred = model.predict(X_test)

# 7. 绘图保存至output
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.figure(figsize=(12, 5))

# 损失曲线
plt.subplot(1, 2, 1)
plt.plot(history.history["loss"], label="训练损失")
plt.plot(history.history["val_loss"], label="验证损失")
plt.title("LSTM模型训练损失曲线")
plt.xlabel("迭代轮次 Epoch")
plt.ylabel("MSE损失值")
plt.legend()

# 真实值vs预测值
plt.subplot(1, 2, 2)
plt.plot(y_test, label="真实人流量")
plt.plot(y_pred, label="预测人流量")
plt.title("自习室人流量真实值与预测值对比")
plt.xlabel("测试样本序号")
plt.ylabel("归一化人流量")
plt.legend()

plt.tight_layout()
plt.savefig("../output/predict_chart.png", dpi=300)
plt.show()

# 8. 误差指标
mae = mean_absolute_error(y_test, y_pred)
print(f"\n模型平均绝对误差MAE = {mae:.4f}")
print("训练完成，模型已保存至 ../model/lstm_model.h5")
print("可视化图表已保存至 ../output/predict_chart.png")