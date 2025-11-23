# @time : 2025/2/10 11:15
# @author : specier
import tensorflow as tf
import numpy as np

# 生成数据
X = np.linspace(-1, 1, 100)
y = 2 * X + 1 + np.random.normal(0, 0.2, 100)
# 定义模型参数
w = tf.Variable(0.0)
b = tf.Variable(0.0)

# 定义优化器
optimizer = tf.keras.optimizers.SGD(learning_rate=0.1)


# 前向传播弱鸡版
def forward(x):
    return w * x + b


# 定义损失函数
def loss_fun(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))


# 训练
for epoch in range(100):
    with tf.GradientTape() as tape:
        y_pred = forward(X)
        loss = loss_fun(y, y_pred)
    # 计算梯度
    gradient = tape.gradient(loss, [w, b])
    # 更新参数
    optimizer.apply_gradients(zip(gradient, [w, b]))
    if (epoch + 1) % 10 == 0:
        print(f"第{epoch + 1}次的损失为：{loss.numpy():.4f}")

print(f"w:{w},b:{b}")
