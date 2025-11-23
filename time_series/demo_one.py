import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
# @time : 2024/10/22 16:33
# @author : specier

def test_demo():

    # 生成模拟温度时间序列数据（假设温度范围为 10-30 摄氏度）
    np.random.seed(42)
    time_index = pd.date_range('2023-01-01', periods=365, freq='D')
    temperature_data = 20 + 5 * np.sin(np.linspace(0, 3 * np.pi, 365)) + np.random.normal(0, 1, 365)
    temperature_series = pd.Series(temperature_data, index=time_index)

    # 可视化温度时间序列
    plt.figure(figsize=(10, 6))
    plt.plot(temperature_series)
    plt.title('每日温度时间序列数据')
    plt.xlabel('日期')
    plt.ylabel('温度 (摄氏度)')
    plt.show()

    # 拆分数据为训练集和测试集
    train_size = int(len(temperature_series) * 0.8)
    train, test = temperature_series[:train_size], temperature_series[train_size:]

    # 构建ARIMA模型
    model = ARIMA(train, order=(5, 1, 0))  # (p, d, q) 参数
    model_fit = model.fit()

    # 预测
    forecast = model_fit.forecast(steps=len(test))

    # 可视化预测结果与实际结果
    plt.figure(figsize=(10, 6))
    plt.plot(test.index, test, label='真实温度')
    plt.plot(test.index, forecast, label='预测温度', color='red')
    plt.title('ARIMA模型预测每日温度')
    plt.xlabel('日期')
    plt.ylabel('温度 (摄氏度)')
    plt.legend()
    plt.show()

    # 计算预测误差
    error = mean_squared_error(test, forecast)
    print(f'预测均方误差 (MSE): {error}')


