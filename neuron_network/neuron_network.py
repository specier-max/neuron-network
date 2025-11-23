import random
import numpy as np
import math
import pandas as pd
import pickle
from PIL import Image

# @time : 2024/8/18 9:10
# @author : specier
"""
构建自己的第一个BP神经网络
模型效果：预测准确率在87%-88%之间
不足：训练时间太久，原因是模型中主要用的是循环结构，后面改进可用矩阵形式
"""


class NeuronNetwork:
    def __init__(self, num_feature, num_hidden_neuron, num_output_neuron, learning_rate=0.01, iteration_max=1000,
                 num_hidden_layers=1):
        """

        :param num_feature: 特征个数
        :param num_hidden_neuron: 隐藏层神经元数量
        :param num_output_neuron: 输出层神经元数量
        :param learning_rate: 学习率
        :param iteration_max: 最大训练次数
        :param num_hidden_layers: 隐藏层的层数
        """
        # 数据标准化参数
        self.std_list = []
        self.num_feature = num_feature
        self.num_hidden_neuron = num_hidden_neuron
        self.num_output_neuron = num_output_neuron
        self.learning_rate = learning_rate
        self.iteration_max = iteration_max
        self.num_hidden_layers = num_hidden_layers
        # 初始化隐藏层和输出层神经元，hidden_layer是一个集合
        self.hidden_layer = self.init_hidden_layer(num_hidden_neuron, num_hidden_layers)
        self.output_layer = self.init_output_layer(num_output_neuron)
        # 初始化隐藏层和输出层权重参数
        self.init_hidden_layer_weights()
        self.init_output_layer_weights()

    def init_hidden_layer(self, num_hidden_neuron, num_hidden_layers):
        """
        初始化隐藏层
        :param num_hidden_neuron:
        :param num_hidden_layers:
        :return:
        """
        hidden_layer_list = []
        for layer_index in range(num_hidden_layers):
            hidden_layer = NeuronLayer(num_hidden_neuron, random.random() * 0.05)
            hidden_layer_list.append(hidden_layer)
        return hidden_layer_list

    def init_output_layer(self, num_output_neuron):
        """
        初始化输出层
        :param num_output_neuron:
        :return:
        """
        output_layer = NeuronLayer(num_output_neuron, random.random() * 0.05)
        return output_layer

    def init_hidden_layer_weights(self):
        """
        初始化隐藏层的神经元权值(随机且值尽量小一点)
        :return:
        """
        for layer_index, layer in enumerate(self.hidden_layer):
            weight_iteration = self.num_hidden_neuron if layer_index != 0 else self.num_feature
            for neuron_index in range(len(layer.neurons)):
                for weight_index in range(weight_iteration):
                    self.hidden_layer[layer_index].neurons[neuron_index].weights.append(random.random() * 0.05)

    def init_output_layer_weights(self):
        """
        初始化输出层神经元的权值(随机且值尽量小一点)
        :return:
        """
        for neuron_index in range(len(self.output_layer.neurons)):
            for weight_index in range(self.num_hidden_neuron):
                self.output_layer.neurons[neuron_index].weights.append(random.random() * 0.05)

    def data_precessing(self, data):
        """
        数据预处理
        :return:
        """
        target = []
        # 将标签转为one-hot编码，例如2--》[0 0 1 0 0 0 0 0 0]
        for value in data.values:
            target_one_hot = [0] * self.num_output_neuron
            target_value = value[0]
            target_one_hot[target_value] = 1
            target.append(target_one_hot)
        data = data.drop(data.columns[0], axis=1)
        data = data.values
        mean = data.mean()
        std = data.std()
        self.std_list.append(mean)
        self.std_list.append(std)
        # 进行标准化处理
        data = (data - mean) / std
        return data, target

    def predict(self, data):
        target = []
        for value in data.values:
            target_one_hot = [0] * self.num_output_neuron
            target_value = value[0]
            target_one_hot[target_value] = 1
            target.append(target_one_hot)
        data = data.drop(data.columns[0], axis=1)
        data = data.values
        # 进行标准化处理
        data = (data - self.std_list[0]) / self.std_list[1]
        result = []
        for index, value in enumerate(data):
            loss, pred = self.forward_propagation(value, target[index])
            result.append(pred)
        return result

    def forward_propagation(self, data, labels):
        """
        前向传播
        :param data:
        :param labels:
        :return:
        """
        # 先从隐藏层开始计算
        # 记录神经元输出的结果
        outputs_list = [0] * self.num_hidden_neuron
        for layer_index, layer in enumerate(self.hidden_layer):
            inputs_list = outputs_list if layer_index != 0 else data
            for neuron_index in range(len(layer.neurons)):
                neuron = self.hidden_layer[layer_index].neurons[neuron_index]
                neuron.output = neuron.calculate_output(inputs_list)
                outputs_list[neuron_index] = neuron.output
                self.hidden_layer[layer_index].neurons[neuron_index] = neuron
        # 计算输出层
        loss = 0
        # 预测结果
        pred_list = []
        for neuron_index in range(len(self.output_layer.neurons)):
            neuron = self.output_layer.neurons[neuron_index]
            neuron.output = neuron.calculate_output(outputs_list)
            pred_list.append(neuron.output)
            loss += neuron.loss_function_cross_entropy(labels[neuron_index])
            self.output_layer.neurons[neuron_index] = neuron
        return loss, pred_list

    def train_network(self, data, labels):
        """
        训练神经网络
        :param data:
        :param labels:
        :return:
        """
        total_loss_list = []
        for _ in range(self.iteration_max):
            loss_list = []
            for index, value in enumerate(data):
                loss = self.forward_propagation(value, labels[index])[0]
                loss_list.append(loss)
                self.back_propagation(labels[index])
            total_loss_list.append(sum(loss_list) / (2 * data.shape[0]))
        return total_loss_list

    def back_propagation(self, labels):
        """
        反向传播
        :param label:
        :return:
        """
        output_layer_pd_values = []
        for index, neuron in enumerate(self.output_layer.neurons):
            # out_pd_value = neuron.loss_function_cross_entropy_pd(labels[index]) * neuron.sigmoid_pd()
            out_pd_value = neuron.loss_function_mse_pd(labels[index]) * neuron.sigmoid_pd()
            output_layer_pd_values.append(out_pd_value)

        hidden_layer_pd_values = [0] * self.num_hidden_layers
        prev_index = 0
        for layer_index in range(len(self.hidden_layer) - 1, -1, -1):
            # 记录每一层out
            layer_pd_out_list = []
            for hidden_index in range(len(self.hidden_layer[layer_index].neurons)):
                neuron = self.hidden_layer[layer_index].neurons[hidden_index]
                # 特殊处理最后一层，因为与输出层相连
                if layer_index == len(self.hidden_layer) - 1:
                    out_pd_sum = 0
                    for out_layer_index in range(self.num_output_neuron):
                        out_pd_sum += output_layer_pd_values[out_layer_index] * \
                                      self.output_layer.neurons[out_layer_index].weights[hidden_index]
                    out_pd_sum *= neuron.sigmoid_pd()
                    layer_pd_out_list.append(out_pd_sum)
                else:
                    prev_pd_values = hidden_layer_pd_values[prev_index]
                    hidden_pd_sum = 0
                    for back_neuron_index in range(self.num_hidden_neuron):
                        hidden_pd_sum += prev_pd_values[back_neuron_index] * \
                                         self.hidden_layer[prev_index].neurons[back_neuron_index].weights[hidden_index]
                    hidden_pd_sum *= neuron.sigmoid_pd()
                    layer_pd_out_list.append(hidden_pd_sum)
            hidden_layer_pd_values[layer_index] = layer_pd_out_list
            prev_index = layer_index

        # 更新权值
        # 更新输出层权值
        for ol_neuron_index in range(len(self.output_layer.neurons)):
            neuron = self.output_layer.neurons[ol_neuron_index]
            output_layer_pd = output_layer_pd_values[ol_neuron_index]
            for weight_index in range(len(neuron.weights)):
                weight = neuron.weights[weight_index]
                weight -= self.learning_rate * output_layer_pd * neuron.inputs[weight_index]
                neuron.weights[weight_index] = weight
                neuron.bias -= self.learning_rate * output_layer_pd * 1
                self.output_layer.neurons[ol_neuron_index] = neuron

        # 更新隐藏层权值
        for layer_index in range(len(self.hidden_layer) - 1, -1, -1):
            hidden_layer_pd_list = hidden_layer_pd_values[layer_index]
            for hl_neuron_index in range(len(self.hidden_layer[layer_index].neurons)):
                neuron = self.hidden_layer[layer_index].neurons[hl_neuron_index]
                for weight_index in range(len(neuron.weights)):
                    weight = neuron.weights[weight_index]
                    weight -= self.learning_rate * hidden_layer_pd_list[hl_neuron_index] * neuron.inputs[weight_index]
                    neuron.weights[weight_index] = weight
                    neuron.bias -= self.learning_rate * hidden_layer_pd_list[hl_neuron_index]
                    self.hidden_layer[layer_index].neurons[hl_neuron_index] = neuron


class NeuronLayer:
    def __init__(self, num_neuron, bias):
        self.num_neuron = num_neuron
        self.bias = bias
        self.neurons = []
        self.init_neuron_layer()

    def init_neuron_layer(self):
        for index in range(self.num_neuron):
            self.neurons.append(Neuron(self.bias))


class Neuron:
    def __init__(self, bias):
        self.bias = bias
        self.weights = []
        self.inputs = []
        self.output = None

    def calculate_output(self, inputs):
        """
        计算神经元的输出
        :param inputs:
        :return:
        """
        self.inputs = inputs
        result = 0
        for index in range(len(inputs)):
            result += self.weights[index] * self.inputs[index]
        result += self.bias
        self.output = self.sigmoid(result)
        return self.output

    def sigmoid(self, result):
        return 1 / (1 + math.exp(-result))

    def loss_function(self, target_value):
        """
        计算均方误差
        :param target_value:
        :return:
        """
        return 0.5 * (target_value - self.output) ** 2

    def loss_function_cross_entropy(self, target_value):
        """
        交叉熵损失函数
        :param target_value:
        :return:
        """
        return -(target_value * math.log(self.output) + (1 - target_value) * math.log(1 - self.output))

    def loss_function_cross_entropy_pd(self, target_value):
        """
        交叉熵损失函数求导，对output
        :param target_value:
        :return:
        """
        return (1 - target_value) / (1 - self.output) - (target_value / self.output)

    def loss_function_mse_pd(self, target_value):
        """
        计算损失函数的偏导
        :param target_value:
        :return:
        """
        return -(target_value - self.output)

    def sigmoid_pd(self):
        """
        计算sigmoid函数偏导
        :return:
        """
        return self.output * (1 - self.output)

    def inputs_pd(self, index):
        return self.inputs[index]


def test_mnist():
    mnist_train_data = pd.read_csv("./mnist/mnist_train.csv", header=None)
    nn = NeuronNetwork(784, 25, 10, num_hidden_layers=1, iteration_max=300)
    data, target = nn.data_precessing(mnist_train_data[:1000])
    nn.train_network(data, target)
    print("-------------------")
    with open("network.pkl", "wb") as file:
        pickle.dump(nn, file)


def test_load_model():
    mnist_train_data = pd.read_csv("./mnist/mnist_train.csv", header=None)
    # mnist_train_data = pd.read_csv("./mnist/mnist_test.csv", header=None)
    with open("network.pkl", "rb") as file:
        loaded_model = pickle.load(file)
        # data = mnist_train_data[1500:]
        data = mnist_train_data
        labels = data.iloc[:, 0].values.reshape(-1, 1)
        print("-----------------")
        pred_list = loaded_model.predict(data)
        pred_list = np.array(pred_list)
        prediction_labels = np.argmax(pred_list, axis=1).reshape(-1, 1)
        accuracy = np.sum(labels == prediction_labels) / labels.shape[0]
        print(f"模型预测准确率为：{accuracy * 100}%")


def test_custom_digital():
    image_path = "./img/5.png"
    image_name = [int(char) for char in image_path if char.isnumeric()]
    img = Image.open(image_path).convert('L')
    img_resized = img.resize((28, 28))
    pixels = []
    for y in range(28):
        row = []
        for x in range(28):
            pixel_value = 0 if img_resized.getpixel((x, y)) == 255 else img_resized.getpixel((x, y))

            row.append(pixel_value)
        pixels.append(row)

    img_data = np.array(pixels).flatten()
    insert_data = np.array([image_name[0]])
    img_data = np.concatenate((insert_data,img_data),axis=0)
    img_data = img_data.reshape((1, img_data.shape[0]))

    print("-------------")
    print(img_data)
    with open("network.pkl", "rb") as file:
        loaded_model = pickle.load(file)
        data = img_data
        data = pd.DataFrame(data)
        pred_list = loaded_model.predict(data)
        pred_list = np.array(pred_list)
        print(pred_list)
        prediction_labels = np.argmax(pred_list, axis=1)
        print(f"模型预测结果为：{prediction_labels}")
