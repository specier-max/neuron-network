import numpy as np
import pandas as pd
import pickle
from PIL import Image

# @time : 2024/8/26 8:30
# @author : specier

"""
矩阵升级版MLP
"""


class MultipleLayerPerception:
    def __init__(self, num_feature, num_hidden_neuron, num_output_neuron, learning_rate=0.01, iteration_max=1000,
                 num_hidden_layers=1):
        """

        :param num_feature: 特征数目
        :param num_hidden_neuron: 隐藏层神经元个数
        :param num_output_neuron: 输出层神经元个数
        :param learning_rate: 学习率
        :param iteration_max: 迭代次数
        :param num_hidden_layers: 隐藏层的层数
        """
        self.data = None
        self.labels_one_hot = None
        self.std_list = []
        self.num_feature = num_feature
        self.num_hidden_neuron = num_hidden_neuron
        self.num_output_neuron = num_output_neuron
        self.learning_rate = learning_rate
        self.iteration_max = iteration_max
        self.num_hidden_layers = num_hidden_layers
        self.hidden_layers = self.init_hidden_layer()
        self.output_layer = self.init_output_layer()

    def init_hidden_layer(self):
        """
        初始化隐藏层
        :return:
        """
        hidden_layers = []
        for layer_index in range(self.num_hidden_layers):
            hidden_layer = None
            if layer_index == 0:
                # 第一个隐藏层的神经元特殊处理
                hidden_layer = Layer(self.num_hidden_neuron, self.num_feature)
            else:
                hidden_layer = Layer(self.num_hidden_neuron, self.num_hidden_neuron)
            hidden_layers.append(hidden_layer)
        return hidden_layers

    def init_output_layer(self):
        """
        初始化输出层
        :return:
        """
        output_layer = Layer(self.num_output_neuron, self.num_hidden_neuron)
        return output_layer

    def train(self, data, labels, is_one_hot=True):
        """
        训练神经网络
        :param data:
        :param labels:
        :param is_one_hot:
        :return:
        """
        self.data_precessing(data, labels, is_one_hot)
        loss_list = []
        for iter_index in range(self.iteration_max):
            loss_sum = 0
            for index, value in enumerate(self.data):
                new_value = value.reshape((self.num_feature, 1))
                prediction = self.forward_propagation(new_value)
                new_label = self.labels_one_hot[index].reshape((self.num_output_neuron, 1))
                loss_sum += self.cross_entropy_loss(prediction, new_label)
                self.back_propagation(new_label)
            avg_loss = loss_sum / self.data[0]
            loss_list.append(avg_loss)
            print(f"第{iter_index}次的损失为：{avg_loss}")
        return loss_list

    def forward_propagation(self, data):
        """
        对每一个数据前向传播
        :param data:
        :return:
        """
        # 隐藏层的传播
        hidden_output = None
        for index, layer in enumerate(self.hidden_layers):
            inputs = hidden_output if index != 0 else data
            hidden_output = np.dot(layer.weights, inputs)
            hidden_output += layer.bias
            hidden_output_activation = self.sigmoid(hidden_output)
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
        反向传播
        :param label:
        :return:
        """
        # 计算输出层差异
        outputs_activation = self.output_layer.outputs_activation
        # # 均方误差的导数
        # mse_pd = outputs_activation - label
        # # sigmoid函数的导数，multiply：将数组对应位置相乘
        # sigmoid_pd = np.multiply(outputs_activation, (1 - outputs_activation))
        # self.output_layer.deltas = np.multiply(mse_pd, sigmoid_pd)
        self.output_layer.deltas = outputs_activation - label

        # 计算各个隐藏层的差异
        last_deltas = self.output_layer.deltas
        hidden_layer_weights = None
        for layer_index in range(len(self.hidden_layers) - 1, -1, -1):
            hidden_layer = self.hidden_layers[layer_index]
            if len(self.hidden_layers) == 1:
                hidden_layer_weights = hidden_layer.weights
            # 特殊处理隐藏层最后一层，因为其与输出层相连
            hidden_deltas = np.dot(hidden_layer_weights.T, last_deltas) if layer_index != len(
                self.hidden_layers) - 1 else np.dot(self.output_layer.weights.T, last_deltas)
            hidden_layer_weights = hidden_layer.weights
            hidden_sigmoid_pd = np.multiply(hidden_layer.outputs_activation, (1 - hidden_layer.outputs_activation))
            hidden_deltas = np.multiply(hidden_deltas, hidden_sigmoid_pd)
            hidden_layer.deltas = hidden_deltas
            self.hidden_layers[layer_index] = hidden_layer
            last_deltas = hidden_deltas

        # 更新输出层权重参数
        output_layer_weights = self.output_layer.weights
        output_layer_bias = self.output_layer.bias
        output_layer_weights -= self.learning_rate * np.dot(self.output_layer.deltas,
                                                            self.output_layer.inputs.T)
        output_layer_bias -= self.learning_rate * self.output_layer.deltas
        self.output_layer.bias = output_layer_bias
        self.output_layer.weights = output_layer_weights
        # 更新隐藏层权重参数
        for layer_index in range(len(self.hidden_layers) - 1, -1, -1):
            hidden_layer = self.hidden_layers[layer_index]
            hidden_weights = hidden_layer.weights
            hidden_bias = hidden_layer.bias
            hidden_weights -= self.learning_rate * np.dot(hidden_layer.deltas, hidden_layer.inputs.T)
            hidden_bias -= self.learning_rate * hidden_layer.deltas
            hidden_layer.bias = hidden_bias
            hidden_layer.weights = hidden_weights
            self.hidden_layers[layer_index] = hidden_layer

    def cross_entropy_loss(self, inputs, labels):
        loss = -np.sum(np.multiply(labels, np.log(inputs)), axis=0)
        # item():获取数组中的元素
        return loss.item()

    def sigmoid(self, inputs):
        """
        激活函数
        :param inputs:
        :return:
        """
        return 1 / (1 + np.exp(-inputs))

    def softmax(self, inputs):
        """
        减去最大值表示维持数值稳定性
        :param inputs:
        :return:
        """
        result = np.exp(inputs - np.max(inputs, axis=0))
        return result / np.sum(result, axis=0)

    def data_precessing(self, data, labels, is_one_hot):
        """

        :param data:
        :param labels: 是一个二维数组 [[1],[3]]
        :param is_one_hot:
        :return:
        """
        # 制作one-hot标签
        self.labels_one_hot = np.zeros((data.shape[0], self.num_output_neuron))
        for index in range(self.labels_one_hot.shape[0]):
            self.labels_one_hot[index][labels[index][0]] = 1
        # mean = data.mean()
        # std = data.std()
        # self.std_list.append(mean)
        # self.std_list.append(std)
        # 进行标准化处理
        data = data.astype("float32") / 255
        self.data = data

    def predict(self, data):
        data = data.astype("float32") / 255
        predictions = []
        for value in data:
            new_value = value.reshape((self.num_feature, 1))
            result = self.forward_propagation(new_value)
            predictions.append(np.argmax(result, axis=0))
        return np.array(predictions)


class Layer:
    def __init__(self, num_neuron, last_num_neuron):
        # 当前层的输入
        self.inputs = None
        # 当前层神经元的数量
        self.num_neuron = num_neuron
        # 前一层神经元的数量
        self.last_num_neuron = last_num_neuron
        # 随机初始化权重项
        self.weights = np.random.randn(num_neuron, last_num_neuron) * np.sqrt(2 / last_num_neuron)
        # 偏置项
        self.bias = np.random.randn(num_neuron, 1) * np.sqrt(2 / last_num_neuron)
        # 没有经过激活函数的输出
        self.outputs = None
        # 经过激活函数的输出
        self.outputs_activation = None
        # 每一层的差异
        self.deltas = None


def test_model():
    # 60000条数据
    mnist_train_data = pd.read_csv("./mnist/mnist_train.csv", header=None)
    data = mnist_train_data
    labels = data.iloc[:, 0].values.reshape(-1, 1)
    data = data.iloc[:, 1:].values
    mlp = MultipleLayerPerception(784, 256, 10, num_hidden_layers=1, iteration_max=30)
    mlp.train(data, labels, is_one_hot=True)
    with open("mlp_change.pkl", "wb") as file:
        pickle.dump(mlp, file)
    print("----------------")


def test_load_model():
    with open("mlp_change.pkl", "rb") as file:
        loaded_mlp = pickle.load(file)
        test_data = pd.read_csv("./mnist/mnist_test.csv", header=None)
        test_labels = test_data.iloc[:, 0].values
        pred_data = test_data.iloc[:, 1:].values
        pred = loaded_mlp.predict(pred_data).flatten()
        accuracy = np.sum(test_labels == pred) / pred_data.shape[0]
        print("------------------")
        print(f"预测准确率为：{accuracy * 100}%")


def test_custom_digital():
    # 3=2 4-8 5-3 7-2 8-3 9-5
    image_path = "./img/9.png"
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
    img_data = img_data.reshape((1, img_data.shape[0]))
    with open("mlp.pkl", "rb") as file:
        loaded_mlp = pickle.load(file)
        pred = loaded_mlp.predict(img_data)
        print("---------------")
        print(pred)
