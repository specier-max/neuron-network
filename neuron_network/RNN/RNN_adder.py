# @time : 2025/2/15 10:40
# @author : specier
import numpy as np
import copy


class RNN:
    """
    rnn加法模拟器
    """
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01, epoch=90):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.epoch = epoch
        # 存放神经网络各层
        self.neuron_list = []
        self.data_size = 0

    def init(self):
        basis = NeuronRNN(self.input_size, self.hidden_size, self.output_size)
        for i in range(self.data_size):
            neuron = copy.deepcopy(basis)
            self.neuron_list.append(neuron)

    def train(self, inputs, targets):
        self.data_size = len(inputs[0])
        self.init()
        for epoch in range(self.epoch):
            for index in range(len(targets)):
                result = self.forward(inputs[index])
                print(result)
                self.backward(targets[index])
                loss = self.compute_loss(result, targets[index])
                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch + 1}: Loss = {loss}")

    def compute_loss(self, result, targets):
        """
        计算损失
        :param result:
        :param targets:
        :return:
        """
        loss = 0
        for t in range(len(targets)):
            loss += self.cross_entropy_loss(targets[t], result[t])
        return (loss / len(targets)).item()

    def cross_entropy_loss(self, y_true, y_pred):
        return -(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    def sigmoid(self, x):
        """
        计算sigmoid函数
        :param x:
        :return:
        """
        return 1 / (1 + np.exp(-x))

    def forward(self, inputs):
        middle_hidden_state = np.zeros((self.hidden_size, 1))
        result = []
        for i in range(len(self.neuron_list)):
            neuron = self.neuron_list[i]
            # 当前时刻的输入
            input = inputs[i].reshape(self.input_size, 1)
            neuron.inputs = input
            # 隐藏状态
            hidden_state = np.tanh(
                neuron.input_weights @ input + neuron.hidden_weights @ middle_hidden_state + neuron.hidden_bias)
            neuron.hidden_state = hidden_state
            neuron.output = neuron.output_weights @ hidden_state + neuron.output_bias
            neuron.output_activation = self.sigmoid(neuron.output)
            middle_hidden_state = hidden_state
            # 当前的输出
            result.append(neuron.output_activation)
            self.neuron_list[i] = neuron
        # result = [(data > 0.5).astype(int) for data in result]
        return result

    def backward(self, targets):
        middle_hidden_state = np.zeros((self.hidden_size, 1))
        delta_next = np.zeros((self.hidden_size, 1))
        gradient_output_weights = np.zeros((self.output_size, self.hidden_size))
        gradient_output_bias = np.zeros((self.output_size, 1))
        gradient_input_weights = np.zeros((self.hidden_size, self.input_size))
        gradient_hidden_weights = np.zeros((self.hidden_size, self.hidden_size))
        gradient_hidden_bias = np.zeros((self.hidden_size, 1))
        for i in reversed(range(len(targets))):
            neuron = self.neuron_list[i]
            delta = (neuron.output_activation - targets[i]) / (
                    neuron.output_activation * (1 - neuron.output_activation))
            delta = delta.reshape(self.output_size, 1)
            # 计算输出的梯度
            gradient_output_weights += delta @ neuron.hidden_state.T
            gradient_output_bias += delta
            # 计算隐藏状态的梯度
            delta_hidden = neuron.output_weights.T @ delta + delta_next
            delta_hidden = delta_hidden * (1 - neuron.hidden_state ** 2)
            # 计算输入的梯度
            gradient_input_weights += delta_hidden @ neuron.inputs.T
            # 计算隐藏状态的梯度
            gradient_hidden_weights += delta_hidden @ self.neuron_list[
                i - 1].hidden_state.T if i != 0 else middle_hidden_state.T
            # 计算隐藏状态的偏置梯度
            gradient_hidden_bias += delta_hidden
            # 将当前隐藏梯度传递到前一个时间步
            delta_next = neuron.hidden_weights.T @ delta_hidden
        # 进行梯度裁剪
        for grad in [gradient_input_weights, gradient_hidden_weights, gradient_hidden_bias, gradient_output_weights,
                     gradient_output_bias]:
            np.clip(grad, -10, 10, out=grad)
        # 更新各参数
        for i in range(len(self.neuron_list)):
            neuron = self.neuron_list[i]
            neuron.input_weights -= self.learning_rate * gradient_input_weights
            neuron.hidden_weights -= self.learning_rate * gradient_hidden_weights
            neuron.hidden_bias -= self.learning_rate * gradient_hidden_bias
            neuron.output_weights -= self.learning_rate * gradient_output_weights
            neuron.output_bias -= self.learning_rate * gradient_output_bias
            self.neuron_list[i] = neuron

    def predict(self, inputs, targets):
        true_num = 0
        for index, value in enumerate(inputs):
            prediction = self.forward(value)
            prediction = list(reversed(prediction))
            true_target = list(reversed(targets[index]))
            prediction_num = int(''.join(str(arr.item()) for arr in prediction), 2)
            true_value = int("".join(str(arr.item()) for arr in true_target), 2)
            true_num = true_num + 1 if prediction_num == true_value else true_num
            print(f"prediction: {prediction_num}, true: {true_value}")
        print(f"accuracy is {true_num / len(inputs) * 100:.2f}%")


class NeuronRNN:
    def __init__(self, input_size, hidden_size, output_size):
        """
        初始化神经网络的权重。

        本构造函数根据输入层、隐藏层和输出层的大小随机初始化权重矩阵，
        以连接神经网络的各层。

        参数:
        input_size (int): 输入层的节点数量。
        hidden_size (int): 隐藏层的节点数量。
        output_size (int): 输出层的节点数量。
        """
        # 随机初始化输入层到隐藏层的权重矩阵
        self.input_weights = np.random.randn(hidden_size, input_size)
        # 随机初始化隐藏层到隐藏层的权重矩阵，用于循环或递归连接
        self.hidden_weights = np.random.randn(hidden_size, hidden_size)
        # 随机初始化隐藏层到输出层的权重矩阵
        self.output_weights = np.random.randn(output_size, hidden_size)
        # 隐藏层偏置
        self.hidden_bias = np.zeros((hidden_size, 1))
        # 输出偏置
        self.output_bias = np.zeros((output_size, 1))
        # 隐藏状态
        self.hidden_state = np.zeros((hidden_size, 1))
        # 当前时刻输入
        self.inputs = None
        # 当前时刻输出
        self.output = None
        self.output_activation = None
        # 来自下一时刻的误差
        self.delta_next = None


def generate_data(max_size=100, length=7):
    rand_plus_one = np.random.randint(0, 101, 100)
    rand_plus_two = np.random.randint(0, 101, 100)
    targets_data = rand_plus_one + rand_plus_two
    targets_data = [np.array(list(reversed(bin(data)[2:].zfill(length + 1))), dtype=int).reshape(length + 1, 1) for data
                    in
                    targets_data]
    rand_plus_one = [np.array(list(reversed(bin(data)[2:].zfill(length + 1))), dtype=int).reshape(length + 1, 1) for
                     data in
                     rand_plus_one]
    rand_plus_two = [np.array(list(reversed(bin(data)[2:].zfill(length + 1))), dtype=int).reshape(length + 1, 1) for
                     data in
                     rand_plus_two]
    # 调整两个加数的格式
    final_inputs = []
    for index, value in enumerate(rand_plus_one):
        temp_input_list = []
        two_element = rand_plus_two[index]
        for j in range(value.shape[0]):
            temp_input_list.append(np.array([two_element[j].item(), value[j].item()]))
        final_inputs.append(temp_input_list)
    final_targets = []
    # 调整加法结果的格式
    for index, value in enumerate(targets_data):
        temp_target_list = []
        for j in range(value.shape[0]):
            temp_target_list.append(np.array(value[j].item()))
        final_targets.append(temp_target_list)
    return final_inputs, final_targets


def test_rnn():
    inputs = [[
        np.array([1, 1]),  # 时间步0：1+1
        np.array([0, 1]),  # 时间步1：0+1
        np.array([1, 1]),  # 时间步2：1+1
        np.array([0, 0])  # 时间步3：填充输入（触发进位输出）
    ]]
    targets = [[
        np.array([0]),  # 时间步0的和位
        np.array([0]),  # 时间步1的和位
        np.array([1]),  # 时间步2的和位
        np.array([1])  # 时间步3的最终进位
    ]]
    # inputs, targets = generate_data()
    # inputs_test, targets_test = generate_data()
    rnn = RNN(input_size=2, hidden_size=16, output_size=1)
    rnn.train(inputs, targets)
    # rnn.predict(inputs, targets)
