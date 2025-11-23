
# @time : 2025/2/19 18:35
# @author : specier
import numpy as np
import tensorflow as tf
from tensorflow import keras
# 数据加载和预处理
(x_train, _), (x_test, _) = keras.datasets.mnist.load_data()
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# 网络参数
input_dim = 784
encoding_dim = 32
learning_rate = 0.01
epochs = 50
batch_size = 256


# Xavier初始化
def xavier_init(size):
    in_dim, out_dim = size
    return np.random.randn(in_dim, out_dim) * np.sqrt(2.0 / (in_dim + out_dim))


# 参数初始化
W1 = xavier_init((input_dim, encoding_dim))
b1 = np.zeros(encoding_dim)
W2 = xavier_init((encoding_dim, input_dim))
b2 = np.zeros(input_dim)


# ReLU及其导数
def relu(x):
    return np.maximum(0, x)


def relu_deriv(x):
    return (x > 0).astype(float)


# 训练过程
for epoch in range(epochs):
    for i in range(0, x_train.shape[0], batch_size):
        # 获取批量数据
        batch = x_train[i:i + batch_size]

        # 前向传播
        encoded = relu(np.dot(batch, W1) + b1)
        decoded = np.dot(encoded, W2) + b2  # 最后一层不使用激活函数

        # 计算损失（MSE）
        loss = np.mean((decoded - batch) ** 2)

        # 反向传播
        grad_decoded = 2 * (decoded - batch) / batch_size
        grad_W2 = np.dot(encoded.T, grad_decoded)
        grad_b2 = np.sum(grad_decoded, axis=0)

        grad_encoded = np.dot(grad_decoded, W2.T) * relu_deriv(encoded)
        grad_W1 = np.dot(batch.T, grad_encoded)
        grad_b1 = np.sum(grad_encoded, axis=0)

        # 参数更新
        W1 -= learning_rate * grad_W1
        b1 -= learning_rate * grad_b1
        W2 -= learning_rate * grad_W2
        b2 -= learning_rate * grad_b2

    # 每个epoch后评估测试集
    test_encoded = relu(np.dot(x_test, W1) + b1)
    test_decoded = np.dot(test_encoded, W2) + b2
    test_loss = np.mean((test_decoded - x_test) ** 2)
    print(f"Epoch {epoch + 1}/{epochs}, Test Loss: {test_loss:.4f}")

# 示例重建
import matplotlib.pyplot as plt

n = 10  # 显示10个数字
plt.figure(figsize=(20, 4))
for i in range(n):
    # 原始图像
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(x_test[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # 重建图像
    ax = plt.subplot(2, n, i + 1 + n)
    encoded = relu(np.dot(x_test[i], W1) + b1)
    decoded = np.dot(encoded, W2) + b2
    plt.imshow(decoded.reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
plt.show()

