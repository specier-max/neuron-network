# @time : 2025/2/13 21:42
# @author : specier
import numpy as np

# 定义RNN参数
input_size = 2  # 输入维度（两个二进制数）
hidden_size = 16  # 隐藏层维度
output_size = 1  # 输出维度（二进制和的一位）

# 初始化参数
Wxh = np.random.randn(hidden_size, input_size) * 0.01  # 输入到隐藏层的权重
Whh = np.random.randn(hidden_size, hidden_size) * 0.01  # 隐藏层到隐藏层的权重
Why = np.random.randn(output_size, hidden_size) * 0.01  # 隐藏层到输出的权重
bh = np.zeros((hidden_size, 1))  # 隐藏层偏置
by = np.zeros((output_size, 1))  # 输出层偏置


def update_parameters(grads, learning_rate=0.01):
    global Wxh, Whh, Why, bh, by
    Wxh -= learning_rate * grads['Wxh']
    Whh -= learning_rate * grads['Whh']
    Why -= learning_rate * grads['Why']
    bh -= learning_rate * grads['bh']
    by -= learning_rate * grads['by']


# 前向传播函数
def rnn_forward(xs):
    T = len(xs)  # 序列长度
    hs = {}  # 保存各时间步的隐藏状态
    ys = {}  # 保存各时间步的输出

    # 初始化初始隐藏状态h0
    hs[-1] = np.zeros((hidden_size, 1))

    for t in range(T):
        # 输入x_t (形状: input_size x 1)
        x = xs[t].reshape(input_size, 1)

        # 计算隐藏状态h_t
        hs[t] = np.tanh(Wxh @ x + Whh @ hs[t - 1] + bh)
        # 计算输出y_t
        ys[t] = Why @ hs[t] + by
    return hs, ys


def compute_loss(ys, targets):
    loss = 0
    T = len(targets)
    for t in range(T):
        # 计算每个时间步的损失
        loss += 0.5 * np.sum((ys[t] - targets[t]) ** 2)
    return loss / T  # 平均损失


def rnn_backward(xs, hs, ys, targets):
    T = len(targets)
    grads = {
        'Wxh': np.zeros_like(Wxh),
        'Whh': np.zeros_like(Whh),
        'Why': np.zeros_like(Why),
        'bh': np.zeros_like(bh),
        'by': np.zeros_like(by)
    }

    # 初始化后续时间步的梯度
    dh_next = np.zeros_like(hs[0])

    for t in reversed(range(T)):
        # 当前时间步的输出误差
        dy = (ys[t] - targets[t]).reshape(output_size, 1)

        # 计算Why和by的梯度
        grads['Why'] += dy @ hs[t].T
        grads['by'] += dy

        # 反向传播到隐藏状态h_t
        dh = Why.T @ dy + dh_next  # 来自当前输出和下一个时间步的梯度

        # 因为h_t = tanh(z)，所以梯度需要乘tanh的导数 (1 - h_t^2)
        dh_raw = dh * (1 - hs[t] ** 2)

        # 计算Wxh, Whh, bh的梯度
        x = xs[t].reshape(input_size, 1)
        grads['Wxh'] += dh_raw @ x.T
        grads['Whh'] += dh_raw @ hs[t - 1].T
        grads['bh'] += dh_raw

        # 将梯度传递到前一个时间步
        dh_next = Whh.T @ dh_raw

    # 对梯度进行裁剪（防止梯度爆炸）
    for grad in grads.values():
        np.clip(grad, -5, 5, out=grad)

    return grads


# 示例输入输出（单样本）
xs = [
    np.array([1, 1]),  # 时间步0：1+1
    np.array([0, 1]),  # 时间步1：0+1
    np.array([1, 1]),  # 时间步2：1+1
    np.array([0, 0])  # 时间步3：填充输入（触发进位输出）
]
targets = [
    np.array([0]),  # 时间步0的和位
    np.array([0]),  # 时间步1的和位
    np.array([1]),  # 时间步2的和位
    np.array([1])  # 时间步3的最终进位
]

xs_test = [
    np.array([1, 1]),  # 时间步0：1+1
    np.array([1, 1]),  # 时间步1：1+1
    np.array([1, 1]),  # 时间步2：1+1
    np.array([0, 0])  # 时间步3：填充输入（触发进位输出）
    # 结果应为：[0, 1, 1, 1] [array([[1.11022302e-16]]), array([[0.84665391]]), array([[0.31215241]]), array([[1.42279023]])]
]
xs_test1 = [
    np.array([0, 1]),  # 时间步0：1+1
    np.array([0, 1]),  # 时间步1：1+1
    np.array([0, 1]),  # 时间步2：1+1
    np.array([0, 0])  # 时间步3：填充输入（触发进位输出）
    # 结果应为：[1, 1, 1, 0] [array([[-0.75373348]]), array([[1.45076896]]), array([[-0.80772538]]), array([[2.19331926]])]
]
for epoch in range(1000):
    # 前向传播
    hs, ys = rnn_forward(xs)

    # 计算损失
    loss = compute_loss(ys, targets)

    # 反向传播
    grads = rnn_backward(xs, hs, ys, targets)

    # 参数更新
    update_parameters(grads, learning_rate=0.1)

    if epoch % 100 == 0:
        _, ys_test = rnn_forward(xs_test1)
        print(f"Epoch {epoch}, Loss: {loss:.4f},测试结果：{list(ys_test.values())}")
        #