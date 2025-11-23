# @time : 2025/1/8 10:53
# @author : specier
import math
import numpy as np
import pandas as pd
import datetime
import pickle
import copy

from sklearn.model_selection import KFold, StratifiedKFold
from PIL import Image
from scipy.ndimage import rotate, shift


class MultipleLayerPerceptionTool:
    def __init__(self, mlp):
        self.mlp = mlp

    def cross_validation(self, n_splits=5):
        accuracies = []
        mnist_train_data = pd.read_csv("./mnist/mnist_train.csv", header=None)
        data = mnist_train_data
        labels = data.iloc[:, 0].values.reshape(-1, 1)
        data = data.iloc[:, 1:].values
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        final_model = None
        for train_index, validation_index in skf.split(data, labels):
            # 划分数据集
            train_data, validation_data = data[train_index], data[validation_index]
            train_label, validation_label = labels[train_index], labels[validation_index]
            # 重新深拷贝对象
            trained_model = copy.deepcopy(self.mlp)
            # 进行训练
            trained_model.train_shuffle(train_data, train_label)
            # 预测验证集得结果
            pred_result = trained_model.predict(validation_data).flatten()
            # 得出准确率
            accuracy = np.sum(pred_result == validation_label.flatten()) / validation_data.shape[0]
            accuracies.append(accuracy)
            final_model = trained_model
        print()
        print(
            f"{n_splits}折交叉验证，准确率为：{[str(acc * 100) + '%' for acc in accuracies]},"
            f"平均准确率为：{np.mean(np.array(accuracies)) * 100}%")
        with open("mlp_plus_shuffle_relu_cv.pkl", "wb") as file:
            pickle.dump(final_model, file)


class MultipleLayerPerception:
    def __init__(self, num_feature, num_hidden_neuron, num_output_neuron,
                 activation_function="relu",
                 decay_step=10, decay_rate=0.5,
                 batch_size=10, learning_rate=0.001,
                 epoch=100,
                 num_hidden_layers=1):
        """
        :param num_feature: 特征数目
        :param num_hidden_neuron: 隐藏层神经元个数
        :param num_output_neuron: 输出层神经元个数
        :param activation_function: 激活函数
        :param decay_step: 衰减步长
        :param decay_rate: 衰减系数 0.1或0.5
        :param batch_size: 训练批次大小 20 30
        :param learning_rate: 学习率
        :param beta1: 一阶动量衰减率
        :param beta2: 二阶动量衰减率
        :param epsilon: 数值稳定性常数
        :param epoch: 迭代次数
        :param num_hidden_layers: 隐藏层的层数
        """
        self.data = None
        self.labels_one_hot = None
        self.std_list = []
        self.num_feature = num_feature
        self.num_hidden_neuron = num_hidden_neuron
        self.num_output_neuron = num_output_neuron
        self.activation_function = activation_function
        self.decay_step = decay_step
        self.decay_rate = decay_rate
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epoch = epoch
        self.num_hidden_layers = num_hidden_layers
        self.hidden_layers = self.init_hidden_layer()
        self.output_layer = self.init_output_layer()
        # adam
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.t = 0  # 时间步计数器

    def init_hidden_layer(self):
        """
        初始化隐藏层
        :return:
        """
        hidden_layers = []
        for layer_index in range(self.num_hidden_layers):
            if layer_index == 0:
                # 第一个隐藏层的神经元特殊处理
                hidden_layer = Layer(self.num_hidden_neuron, self.num_feature, self.batch_size)
            else:
                hidden_layer = Layer(self.num_hidden_neuron, self.num_hidden_neuron, self.batch_size)
            hidden_layers.append(hidden_layer)
        return hidden_layers

    def init_output_layer(self):
        """
        初始化输出层
        :return:
        """
        output_layer = Layer(self.num_output_neuron, self.num_hidden_neuron, self.batch_size)
        return output_layer

    def train(self, data, labels):
        """
        顺序训练神经网络
        :param data:
        :param labels:
        :param is_one_hot:
        :return:
        """
        iteration = math.ceil(data.shape[0] / self.batch_size)
        self.data_precessing(data, labels)
        loss_list = []
        for epoch_index in range(self.epoch):
            # 每结束一个epoch将数据索引置为0
            init_index = 0
            loss_sum = 0
            for index in range(iteration):
                batch_data = self.data[init_index:self.batch_size + init_index, :]
                # 数据增强
                batch_data = self.augment(batch_data).T
                batch_labels = self.labels_one_hot[init_index:self.batch_size + init_index, :].T
                # 前向传播
                result = self.forward_propagation(batch_data)
                loss = self.cross_entropy_loss(result, batch_labels)
                loss_sum += loss
                # 反向传播
                self.back_propagation(batch_labels)

                # 更新数据索引
                init_index += self.batch_size
            if (epoch_index + 1) % self.decay_step == 0:
                self.learning_rate *= self.decay_rate
                print(f"第{epoch_index + 1}轮的学习率为：{self.learning_rate}")
            avg_loss = loss_sum / iteration
            print(f"第{epoch_index + 1}次的损失为：{avg_loss}")
            loss_list.append(avg_loss)
        return loss_list

    def train_shuffle(self, data, labels):
        """
        每个epoch将数据打乱，来训练神经网络
        :param data:
        :param labels:
        :param is_one_hot:
        :return:
        """
        iteration = math.ceil(data.shape[0] / self.batch_size)
        self.data_precessing(data, labels)
        loss_list = []
        for epoch_index in range(self.epoch):
            loss_sum = 0
            for index in range(iteration):
                indices = np.random.choice(np.arange(self.data.shape[0]), self.batch_size, replace=False)
                batch_data = self.data[indices]
                # 数据增强
                batch_data = self.augment(batch_data).T
                batch_labels = self.labels_one_hot[indices].T
                # 前向传播
                result = self.forward_propagation(batch_data)
                loss = self.cross_entropy_loss(result, batch_labels)
                loss_sum += loss
                # 反向传播
                self.back_propagation(batch_labels)
            # 学习率衰减
            # if (epoch_index + 1) % self.decay_step == 0:
            #     self.learning_rate *= self.decay_rate
            #     print(f"第{epoch_index + 1}轮的学习率为：{self.learning_rate}")
            avg_loss = loss_sum / iteration
            print(f"第{epoch_index}次的损失为：{avg_loss}")
            loss_list.append(avg_loss)
        return loss_list

    def augment(self, data):
        """
        增强数据操作
        :param data:
        :return:
        """
        augmented_data_list = []
        for row in data:
            if np.random.rand() < 0.5:
                augmented_data = self.augment_image(row)
            else:
                augmented_data = row
            augmented_data_list.append(augmented_data)
        return np.array(augmented_data_list)

    def augment_image(self, image, max_rotate=10, max_shift=2):
        """
        增强图片数据
        :param image: 图片数据(一维)
        :param max_rotate: 最大旋转角度
        :param max_shift: 最大平移距离
        :return:
        """
        # 随机旋转（填充边缘为0）
        angle = np.random.uniform(-max_rotate, max_rotate)
        image_2d = image.reshape(28, 28)
        image_rotated = rotate(image_2d, angle, reshape=False, mode='constant', cval=0)

        # 随机平移（填充边缘为0）
        shift_x, shift_y = np.random.randint(-max_shift, max_shift + 1, size=2)
        image_shifted = shift(image_rotated, (shift_x, shift_y), mode='constant', cval=0)

        return image_shifted.flatten()

    def forward_propagation(self, data, training=True):
        """
        矩阵前向传播
        :param training:
        :param data:
        :return:
        """
        # 隐藏层的传播
        hidden_output = None
        for index, layer in enumerate(self.hidden_layers):
            inputs = hidden_output if index != 0 else data
            hidden_output = np.dot(layer.weights, inputs)
            hidden_output += layer.bias
            # 使用batch_norm
            hidden_output = layer.batch_norm.forward(hidden_output, training=training)
            hidden_output_activation = self.activate(hidden_output)
            self.hidden_layers[index].inputs = inputs
            self.hidden_layers[index].outputs = hidden_output
            self.hidden_layers[index].outputs_activation = hidden_output_activation
            hidden_output = hidden_output_activation
        # 输出层的传播
        output_layer_outputs = np.dot(self.output_layer.weights, hidden_output)
        output_layer_outputs += self.output_layer.bias
        output_layer_outputs_activation = self.softmax(output_layer_outputs)
        self.output_layer.inputs = hidden_output
        self.output_layer.outputs = output_layer_outputs
        self.output_layer.outputs_activation = output_layer_outputs_activation
        return output_layer_outputs_activation

    def back_propagation(self, label):
        """
        矩阵反向传播
        :param label:
        :return:
        """
        self.t +=1
        # # 计算输出层差异
        outputs_activation = self.output_layer.outputs_activation
        # # 均方误差的导数
        # mse_pd = outputs_activation - label
        # # sigmoid函数的导数，multiply：将数组对应位置相乘
        # sigmoid_pd = np.multiply(outputs_activation, (1 - outputs_activation))
        # self.output_layer.deltas = np.multiply(mse_pd, sigmoid_pd)
        # ============================================ 修改
        # 将交叉熵损失函数与softmax结合求导的结果
        self.output_layer.deltas = outputs_activation - label

        # 计算各个隐藏层的差异
        last_deltas = self.output_layer.deltas
        # 隐藏层层数
        num_hidden = len(self.hidden_layers)
        for layer_index in reversed(range(num_hidden)):
            hidden_layer = self.hidden_layers[layer_index]
            next_weights = (
                self.output_layer.weights
                if layer_index == num_hidden - 1
                else self.hidden_layers[layer_index + 1].weights
            )
            # 计算差异
            hidden_deltas = np.dot(next_weights.T, last_deltas)
            hidden_derivative = self.derivative(hidden_layer.outputs_activation)
            # d(Loss)/d(Activation_output) * d(Activation_output)/d(BN_output)
            d_bn_out = np.multiply(hidden_deltas, hidden_derivative)
            d_bn_in = hidden_layer.batch_norm.backward(d_bn_out, hidden_layer.outputs)
            hidden_layer.deltas = d_bn_in
            self.hidden_layers[layer_index] = hidden_layer
            last_deltas = d_bn_in
        # 更新输出层权重参数
        output_layer_weights = (1 / self.batch_size) * np.dot(self.output_layer.deltas, self.output_layer.inputs.T)
        output_layer_bias = np.mean(self.output_layer.deltas, axis=1, keepdims=True)
        # Adam 更新
        self.output_layer.m_weights = self.beta1 * self.output_layer.m_weights + (1 - self.beta1) * output_layer_weights
        self.output_layer.v_weights = self.beta2 * self.output_layer.v_weights + (1 - self.beta2) * (output_layer_weights ** 2)
        m_hat = self.output_layer.m_weights / (1 - self.beta1 ** self.t)
        v_hat = self.output_layer.v_weights / (1 - self.beta2 ** self.t)
        self.output_layer.weights -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)

        # 同样地更新 bias
        self.output_layer.m_bias = self.beta1 * self.output_layer.m_bias + (1 - self.beta1) * output_layer_bias
        self.output_layer.v_bias = self.beta2 * self.output_layer.v_bias + (1 - self.beta2) * (output_layer_bias ** 2)
        m_hat_b = self.output_layer.m_bias / (1 - self.beta1 ** self.t)
        v_hat_b = self.output_layer.v_bias / (1 - self.beta2 ** self.t)
        self.output_layer.bias -= self.learning_rate * m_hat_b / (np.sqrt(v_hat_b) + self.epsilon)
        # 更新隐藏层权重参数
        for layer_index in range(len(self.hidden_layers) - 1, -1, -1):
            hidden_layer = self.hidden_layers[layer_index]
            hidden_weights = (1 / self.batch_size) * np.dot(hidden_layer.deltas,
                                                            hidden_layer.inputs.T)
            hidden_bias = np.mean(hidden_layer.deltas, axis=1, keepdims=True)

            # Adam 更新
            hidden_layer.m_weights = self.beta1 * hidden_layer.m_weights + (
                        1 - self.beta1) * hidden_weights
            hidden_layer.v_weights = self.beta2 * hidden_layer.v_weights + (1 - self.beta2) * (
                        hidden_weights ** 2)
            m_hat = hidden_layer.m_weights / (1 - self.beta1 ** self.t)
            v_hat = hidden_layer.v_weights / (1 - self.beta2 ** self.t)
            hidden_layer.weights -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)

            # 同样地更新 bias
            hidden_layer.m_bias = self.beta1 * hidden_layer.m_bias + (1 - self.beta1) * hidden_bias
            hidden_layer.v_bias = self.beta2 * hidden_layer.v_bias + (1 - self.beta2) * (
                        hidden_bias ** 2)
            m_hat_b = hidden_layer.m_bias / (1 - self.beta1 ** self.t)
            v_hat_b = hidden_layer.v_bias / (1 - self.beta2 ** self.t)
            hidden_layer.bias -= self.learning_rate * m_hat_b / (np.sqrt(v_hat_b) + self.epsilon)

            # 获取梯度
            d_gamma = hidden_layer.batch_norm.d_gamma
            d_beta = hidden_layer.batch_norm.d_beta

            # 1.--- 开始对 gamma 进行 Adam 更新 ---
            # 计算一阶动量 m
            hidden_layer.batch_norm.m_gamma = self.beta1 * hidden_layer.batch_norm.m_gamma + (1 - self.beta1) * d_gamma
            # 计算二阶动量 v
            hidden_layer.batch_norm.v_gamma = self.beta2 * hidden_layer.batch_norm.v_gamma + (1 - self.beta2) * (
                        d_gamma ** 2)
            # 偏差修正
            m_hat_gamma = hidden_layer.batch_norm.m_gamma / (1 - self.beta1 ** self.t)
            v_hat_gamma = hidden_layer.batch_norm.v_gamma / (1 - self.beta2 ** self.t)
            # 更新 gamma
            hidden_layer.batch_norm.gamma -= self.learning_rate * m_hat_gamma / (np.sqrt(v_hat_gamma) + self.epsilon)

            # 2.--- 开始对 beta 进行 Adam 更新 ---
            # 计算一阶动量 m
            hidden_layer.batch_norm.m_beta = self.beta1 * hidden_layer.batch_norm.m_beta + (1 - self.beta1) * d_beta
            # 计算二阶动量 v
            hidden_layer.batch_norm.v_beta = self.beta2 * hidden_layer.batch_norm.v_beta + (1 - self.beta2) * (
                        d_beta ** 2)
            # 偏差修正
            m_hat_beta = hidden_layer.batch_norm.m_beta / (1 - self.beta1 ** self.t)
            v_hat_beta = hidden_layer.batch_norm.v_beta / (1 - self.beta2 ** self.t)
            # 更新 beta
            hidden_layer.batch_norm.beta -= self.learning_rate * m_hat_beta / (np.sqrt(v_hat_beta) + self.epsilon)
            self.hidden_layers[layer_index] = hidden_layer

    def cross_entropy_loss(self, inputs, labels):
        loss = np.multiply(labels, np.log(inputs))
        average_loss = np.mean(np.sum(loss, axis=0))
        return -average_loss

    def sigmoid(self, inputs):
        """
        sigmoid激活函数
        :param inputs:
        :return:
        """
        return 1 / (1 + np.exp(-inputs))

    def relu(self, inputs):
        """
        relu激活函数
        :param inputs:
        :return:
        """
        return np.maximum(0, inputs)

    def sigmoid_derivative(self, inputs):
        return np.multiply(inputs, 1 - inputs)

    def relu_derivative(self, inputs):
        return (inputs > 0).astype(np.float32)

    def derivative(self, inputs):
        """
        激活函数导数
        :param inputs:
        :return:
        """
        derivative_result = None
        if self.activation_function == "relu":
            derivative_result = self.relu_derivative(inputs)
        elif self.activation_function == "sigmoid":
            derivative_result = self.sigmoid_derivative(inputs)
        return derivative_result

    def activate(self, inputs):
        """
        激活函数类别
        :param inputs:
        :return:
        """
        activate_result = None
        if self.activation_function == "relu":
            activate_result = self.relu(inputs)
        elif self.activation_function == "sigmoid":
            activate_result = self.sigmoid(inputs)
        return activate_result

    def softmax(self, inputs):
        """
        减去最大值表示维持数值稳定性
        :param inputs:
        :return:
        """
        result = np.exp(inputs - np.max(inputs, axis=0))
        return result / np.sum(result, axis=0)

    def data_precessing(self, data, labels):
        """

        :param data:
        :param labels: 是一个二维数组 [[1],[3]]
        :param is_one_hot:
        :return:
        """
        # 制作one-hot标签 data.shape[0]:60000,num_output_neuron:10
        self.labels_one_hot = np.zeros((data.shape[0], self.num_output_neuron))
        for index in range(self.labels_one_hot.shape[0]):
            self.labels_one_hot[index][labels[index][0]] = 1
        self.data = data.astype("float32") / 255

    def predict(self, data):
        data = data.astype("float32") / 255
        iteration = math.ceil(data.shape[0] / self.batch_size)
        predictions = np.array([], dtype=int)
        init_index = 0
        for index in range(iteration):
            batch_data = data[init_index:self.batch_size + init_index, :].T
            # 前向传播
            result = self.forward_propagation(batch_data, training=False)
            # 沿列方向拼接
            predictions = np.hstack((predictions, np.argmax(result, axis=0)))
            # 更新数据索引
            init_index += self.batch_size
        return predictions


class Layer:
    def __init__(self, num_neuron, last_num_neuron, batch_size):
        # 当前层的输入
        self.inputs = None
        # 当前层神经元的数量
        self.num_neuron = num_neuron
        # 前一层神经元的数量
        self.last_num_neuron = last_num_neuron
        # 随机初始化权重项，He初始化np.sqrt(2 / last_num_neuron)
        self.weights = np.random.randn(num_neuron, last_num_neuron) * np.sqrt(2 / last_num_neuron)
        # 偏置项
        self.bias = np.zeros((num_neuron, 1))
        # 没有经过激活函数的输出
        self.outputs = None
        # 各层单独维护BatchNorm
        self.batch_norm = BatchNorm(num_neuron)
        # 经过激活函数的输出
        self.outputs_activation = None
        # 每一层的差异
        self.deltas = None
        # adam
        self.m_weights, self.v_weights = 0, 0
        self.m_bias, self.v_bias = 0, 0


class BatchNorm:
    def __init__(self, neuron_number, momentum=0.9):
        # 可学习参数
        self.gamma = np.ones((neuron_number, 1))  # 缩放参数（初始化为1）
        self.beta = np.zeros((neuron_number, 1))  # 偏移参数（初始化为0）
        self.d_gamma = None
        self.d_beta = None
        # 为Adam优化器初始化动量变量
        self.m_gamma, self.v_gamma = 0, 0
        self.m_beta, self.v_beta = 0, 0
        # 动量参数（用于更新全局统计量）
        self.momentum = momentum
        # 全局统计量（推理时使用）
        self.running_mean = np.zeros((neuron_number, 1))
        self.running_var = np.ones((neuron_number, 1))
        # 标准化后的值
        self.outputs_norm = None
        # 数值稳定性
        self.epsilon = 1e-5

    def forward(self, inputs, training=True):
        """
        batch_norm传播
        :param inputs:
        :param training:
        :return:
        """
        if training:
            # 训练模式：计算当前批次的均值和方差
            mean = np.mean(inputs, axis=1, keepdims=True)
            var = np.var(inputs, axis=1, keepdims=True)
            # 更新全局统计量（指数移动平均）
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
        else:
            # 推理模式：使用全局统计量
            mean = self.running_mean
            var = self.running_var
        # 进行标准化，化为均值为0，方差为1的数据形式
        outputs_norm = (inputs - mean) / np.sqrt(var + self.epsilon)
        self.outputs_norm = outputs_norm  # 保存标准化后的值
        # 缩放和平移：y = gamma * x_hat + beta
        return self.gamma * outputs_norm + self.beta

    def backward(self, d_out, inputs):
        """
        BatchNorm的反向传播
        :param d_out: 来自下一层的梯度 (dL/dy)
        :param inputs: 当前层前向传播时的输入 (x)
        :return: 传给前一层的梯度 (dL/dx)
        """
        N, D = inputs.shape[1], inputs.shape[0]  # N是batch_size, D是neuron_number

        # 1. 计算gamma和beta的梯度
        self.d_gamma = np.sum(d_out * self.outputs_norm, axis=1, keepdims=True)
        self.d_beta = np.sum(d_out, axis=1, keepdims=True)

        # 2. 反向传播梯度到 x_norm
        d_x_norm = d_out * self.gamma

        # 3. 反向传播梯度到 var
        mean = np.mean(inputs, axis=1, keepdims=True)
        var = np.var(inputs, axis=1, keepdims=True)
        x_minus_mean = inputs - mean
        std_inv = 1. / np.sqrt(var + self.epsilon)

        d_var = np.sum(d_x_norm * x_minus_mean * (-0.5) * (std_inv ** 3), axis=1, keepdims=True)

        # 4. 反向传播梯度到 mean
        d_mean = np.sum(d_x_norm * -std_inv, axis=1, keepdims=True) + d_var * np.mean(-2. * x_minus_mean, axis=1,
                                                                                      keepdims=True)

        # 5. 反向传播梯度到 x (输入)
        d_x = d_x_norm * std_inv + d_var * (2. * x_minus_mean / N) + d_mean / N

        return d_x


def test_cross_validation():
    time_start = datetime.datetime.now()
    mlp = MultipleLayerPerception(784, 128, 10, batch_size=64, num_hidden_layers=2, epoch=30)
    mlpt = MultipleLayerPerceptionTool(mlp)
    mlpt.cross_validation()
    time_end = datetime.datetime.now()
    print(f"\n训练完成,耗时{(time_end - time_start).total_seconds() / 60}分钟")


def test_model():
    # 60000条数据
    time_start = datetime.datetime.now()
    mnist_train_data = pd.read_csv("./mnist/mnist_train.csv", header=None)
    data = mnist_train_data
    labels = data.iloc[:, 0].values.reshape(-1, 1)
    data = data.iloc[:, 1:].values
    mlp = MultipleLayerPerception(784, 128, 10, batch_size=64, num_hidden_layers=2, epoch=100)
    # mlp.train(data, labels)
    mlp.train_shuffle(data, labels)
    time_end = datetime.datetime.now()
    print(f"\n训练完成,耗时{(time_end - time_start).total_seconds() / 60}分钟")
    with open("mlp_plus_shuffle_relu_128_2025_11_21.pkl", "wb") as file:
        pickle.dump(mlp, file)
    print("----------------")


def test_load_model():
    # mlp_plus_one.pkl(顺序训练) :98.18%
    # mlp_plus_shuffle_relu.pkl :98.31%
    # mlp_plus_shuffle_relu.pkl(batch_norm+数据增强训练)，一个隐藏层(神经元数量为256) :98.98%
    # mlp_plus_shuffle_relu_128.pkl(2个隐藏层，每层128个神经元，参数总量：118282) :98.83%
    # mlp_plus_shuffle_relu_128_2025_11_19.pkl：98.56%
    # mlp_plus_shuffle_relu_256_2025_11_19.pkl：98.55%
    # mlp_plus_shuffle_relu_128_2025_11_20.pkl 预测准确率为：98.68 %
    # mlp_plus_shuffle_relu_128_2025_11_21.pkl 预测准确率为：99.00999999999999%
    with open("mlp_plus_shuffle_relu_128_2025_11_21.pkl", "rb") as file:
        loaded_mlp = pickle.load(file)
        test_data = pd.read_csv("./mnist/mnist_test.csv", header=None)
        test_labels = test_data.iloc[:, 0].values
        pred_data = test_data.iloc[:, 1:].values
        pred = loaded_mlp.predict(pred_data).flatten()
        error_index = np.where((test_labels == pred) == False)[0]
        print()
        print(f"预测值为：{pred[error_index]},数量为：{len(pred[error_index])}")
        print(f"真实值为：{test_labels[error_index]}")
        accuracy = np.sum(test_labels == pred) / pred_data.shape[0]
        print("------------------")
        print(f"预测准确率为：{accuracy * 100}%")


def preprocess_image(image_path):
    img = Image.open(image_path).convert('L')
    img = img.resize((28, 28))
    img_array = np.array(img)
    img_array = 255 - img_array  # 反色是关键！！！
    return img_array.flatten()


def test_custom_digital_picture():
    with open("mlp_plus_shuffle_relu_128_2025_11_21.pkl", "rb") as file:
        mlp = pickle.load(file)
        print(f"epoch：{mlp.epoch}")
        image_data = []
        for index in range(10):
            test_image = preprocess_image("img/" + str(index) + ".jpg")
            # Image.fromarray(test_image).save("./img/processed_digit"+str(index)+".png")
            image_data.append(test_image)
        image_data = np.array(image_data)
        # processed_image = (test_image.reshape(28, 28) * 255).astype("uint8")
        # Image.fromarray(processed_image).save("./img/processed_digit.png")
        pred_result = mlp.predict(image_data).flatten()
        # [0 1 2 3 4 5 6 7 8 9]
        print()
        print(f"预测结果：{pred_result}")
        # StratifiedKFold()
