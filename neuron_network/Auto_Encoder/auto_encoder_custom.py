# @time : 2025/2/19 21:11
# @author : specier
import numpy as np
import pandas as pd
import datetime
import pickle
import matplotlib.pyplot as plt

import math


class AutoEncoder:
    def __init__(self, input_size, hidden_size, output_size, activation_function="relu", num_hidden_layers=1,
                 batch_size=64, learning_rate=0.01, epoch=90):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.activation_function = activation_function
        self.num_hidden_layers = num_hidden_layers
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epoch = epoch
        self.layer_list = []
        self.hidden_layers = self.init_hidden_layer()
        self.output_layer = self.init_output_layer()

    def init_hidden_layer(self):
        """
        初始化隐藏层
        :return:
        """
        hidden_layers = []
        for layer_index in range(self.num_hidden_layers):
            if layer_index == 0:
                # 第一个隐藏层的神经元特殊处理
                hidden_layer = Layer(self.hidden_size, self.input_size)
            else:
                hidden_layer = Layer(self.hidden_size, self.hidden_size)
            hidden_layers.append(hidden_layer)
        return hidden_layers

    def init_output_layer(self):
        """
        初始化输出层
        :return:
        """
        output_layer = Layer(self.output_size, self.hidden_size)
        return output_layer

    def data_precessing(self, data):
        return data.astype(np.float32) / 255

    def train_shuffle(self, data):
        """
        每个epoch将数据打乱，来训练神经网络
        :param data:
        :param labels:
        :param is_one_hot:
        :return:
        """
        iteration = math.ceil(data.shape[0] / self.batch_size)
        data = self.data_precessing(data)
        loss_list = []
        for epoch_index in range(self.epoch):
            loss_sum = 0
            for index in range(iteration):
                indices = np.random.choice(np.arange(data.shape[0]), self.batch_size, replace=False)
                batch_data = data[indices].T
                batch_labels = batch_data
                # 前向传播
                result = self.forward_propagation(batch_data)
                loss = self.mse_loss(result, batch_labels)
                loss_sum += loss
                # 反向传播
                self.back_propagation(batch_labels)
            avg_loss = loss_sum / iteration
            print(f"第{epoch_index}次的损失为：{avg_loss}")
            loss_list.append(avg_loss)
        return loss_list

    def forward_propagation(self, data):
        """
        矩阵前向传播
        :param data:
        :return:
        """
        # 隐藏层的传播
        hidden_output = None
        for index, layer in enumerate(self.hidden_layers):
            inputs = hidden_output if index != 0 else data
            hidden_output = np.dot(layer.weights, inputs)
            hidden_output += layer.bias
            hidden_output_activation = self.activate(hidden_output)
            self.hidden_layers[index].inputs = inputs
            self.hidden_layers[index].outputs = hidden_output
            self.hidden_layers[index].outputs_activation = hidden_output_activation
            hidden_output = hidden_output_activation
        # 输出层的传播
        output_layer_outputs = np.dot(self.output_layer.weights, hidden_output)
        output_layer_outputs += self.output_layer.bias
        self.output_layer.inputs = hidden_output
        self.output_layer.outputs = output_layer_outputs
        return output_layer_outputs

    def back_propagation(self, labels):
        """
        矩阵反向传播
        :param label:
        :return:
        """
        self.output_layer.deltas = self.mse_derivative(self.output_layer.outputs, labels)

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
            hidden_deltas = np.multiply(hidden_deltas, hidden_derivative)
            hidden_layer.deltas = hidden_deltas
            self.hidden_layers[layer_index] = hidden_layer
            last_deltas = hidden_deltas
        # 更新输出层权重参数
        output_layer_weights = (1 / self.batch_size) * np.dot(self.output_layer.deltas, self.output_layer.inputs.T)
        output_layer_bias = np.mean(self.output_layer.deltas, axis=1, keepdims=True)
        self.output_layer.weights -= self.learning_rate * output_layer_weights
        self.output_layer.bias -= self.learning_rate * output_layer_bias
        # 更新隐藏层权重参数
        for layer_index in range(len(self.hidden_layers) - 1, -1, -1):
            hidden_layer = self.hidden_layers[layer_index]
            hidden_weights = (1 / self.batch_size) * np.dot(hidden_layer.deltas,
                                                            hidden_layer.inputs.T)
            hidden_bias = np.mean(hidden_layer.deltas, axis=1, keepdims=True)
            hidden_layer.weights -= self.learning_rate * hidden_weights
            hidden_layer.bias -= self.learning_rate * hidden_bias
            self.hidden_layers[layer_index] = hidden_layer

    def mse_loss(self, inputs, labels):
        return np.mean(np.mean(np.square(inputs - labels), axis=0))

    def mse_derivative(self, outputs, labels):
        """
        均方误差的导数
        :param outputs:
        :param labels:
        :return:
        """
        return (outputs - labels)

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

    def predict(self, inputs):
        inputs = inputs.astype(np.float32) / 255
        inputs = inputs.T
        result = self.forward_propagation(inputs)
        return result


class Layer:
    def __init__(self, neuron_size, last_neuron_size):
        """

        :param neuron_size:
        :param last_neuron_size:
        """
        self.weights = np.random.randn(neuron_size, last_neuron_size) * np.sqrt(1 / last_neuron_size)
        self.bias = np.zeros((neuron_size, 1))
        self.inputs = None
        self.outputs = None
        self.outputs_activation = None
        # 每一层的差异
        self.deltas = None


def test_auto_encoder():
    time_start = datetime.datetime.now()
    mnist_train_data = pd.read_csv("../mnist/mnist_train.csv", header=None)
    data = mnist_train_data.iloc[:, 1:].values
    ae = AutoEncoder(784, 128, 784)
    ae.train_shuffle(data)
    time_end = datetime.datetime.now()
    print(f"\n训练完成,耗时{(time_end - time_start).total_seconds() / 60}分钟")
    with open("auto_encoder.pkl", "wb") as file:
        pickle.dump(ae, file)


def test_load_model():
    with open("auto_encoder.pkl", "rb") as file:
        ae = pickle.load(file)
    data = pd.read_csv("../mnist/mnist_test.csv", header=None)
    data = data.iloc[:, 1:].values
    n = 10  # 显示10个数字
    plt.figure(figsize=(20, 4))
    for i in range(n):
        # 原始图像
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(data[i+n].reshape(28, 28))
        plt.gray()
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        # 重建图像
        ax = plt.subplot(2, n, i + 1 + n)
        result = ae.predict(data[i+n:i+n+1])
        plt.imshow(result.reshape(28, 28))
        plt.gray()
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
    plt.show()
