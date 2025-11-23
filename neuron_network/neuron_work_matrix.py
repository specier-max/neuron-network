import numpy as np
import pandas as pd


# @time : 2024/8/23 18:10
# @author : specier


class NeuronWork:
    def __init__(self, data, labels, layers):
        self.std_arg = []
        data = self.data_precessing(data)
        self.data = data
        self.labels = labels
        self.layers = layers
        self.thetas = self.thetas_init(layers)

    def thetas_init(self, layers):
        num_layers = len(layers)
        thetas = {}
        for layer_index in range(num_layers - 1):
            in_count = layers[layer_index]
            out_count = layers[layer_index + 1]
            thetas[layer_index] = np.random.rand(out_count, in_count + 1) * 0.05
        return thetas

    def train(self, max_iterations=1000, alpha=0.1):
        flatten_thetas = self.thetas_flatten(self.thetas)
        (optimized_theta, cost_history) = self.gradient_descent(self.data, self.labels, flatten_thetas, self.layers,
                                                                max_iterations, alpha)
        self.thetas = self.theta_unflatten(optimized_theta, self.layers)

    def gradient_descent(self, data, labels, flatten_thetas, layers, max_iterations, alpha):
        optimized_theta = flatten_thetas
        cost_history = []
        for _ in range(max_iterations):
            cost = self.cost_function(data, labels, self.theta_unflatten(flatten_thetas, layers), layers)
            cost_history.append(cost)
            theta_gradient = self.gradient_step(data, labels, optimized_theta, layers)
            optimized_theta -= alpha * theta_gradient
        return optimized_theta, cost_history

    def gradient_step(self, data, labels, optimized_theta, layers):
        theta = self.theta_unflatten(optimized_theta, layers)
        thetas_unflatten_gradients = self.back_propagation(data, labels, theta, layers)
        thetas_flatten_gradients = self.thetas_flatten(thetas_unflatten_gradients)
        return thetas_flatten_gradients

    def back_propagation(self, data, labels, theta, layers):
        num_layers = len(layers)
        (num_example, num_feature) = data.shape
        num_labels = layers[-1]
        deltas = {}
        for layer_index in range(num_layers - 1):
            in_count = layers[layer_index]
            out_count = layers[layer_index + 1]
            deltas[layer_index] = np.zeros((out_count, in_count + 1))

        for example_index in range(num_example):
            layers_inputs = {}
            layers_activations = {}
            layers_activation = data[example_index, :].reshape((num_feature, 1))
            layers_activations[0] = layers_activation

            for layer_index in range(num_layers - 1):
                layer_theta = theta[layer_index]
                layer_input = np.dot(layer_theta, layers_activation)
                layers_activation = np.vstack((np.array([[1]]), self.sigmoid(layer_input)))
                layers_inputs[layer_index + 1] = layer_input
                layers_activations[layer_index + 1] = layers_activation
            output_layer_activation = layers_activation[1:, :]
            delta = {}
            one_hot_label = np.zeros((num_labels, 1))
            one_hot_label[labels[example_index][0]] = 1
            delta[num_layers - 1] = output_layer_activation - one_hot_label

            for layer_index in range(num_layers - 2, 0, -1):
                layer_theta = theta[layer_index]
                next_delta = delta[layer_index + 1]
                layer_input = layers_inputs[layer_index]
                layer_input = np.vstack((np.array((1)), layer_input))
                delta[layer_index] = np.dot(layer_theta.T, next_delta) * self.sigmoid_gradient(layer_input)
                # 过滤掉偏置参数
                delta[layer_index] = delta[layer_index][1:, :]
            for layer_index in range(num_layers - 1):
                layer_delta = np.dot(delta[layer_index + 1], layers_activations[layer_index].T)
                deltas[layer_index] = deltas[layer_index] + layer_delta
        for layer_index in range(num_layers - 1):
            deltas[layer_index] = deltas[layer_index] * (1 / num_example)
        return deltas

    def theta_unflatten(self, flatten_thetas, layers):
        num_layers = len(layers)
        theta = {}
        unflatten_shift = 0
        for layer_index in range(num_layers - 1):
            in_count = layers[layer_index]
            out_count = layers[layer_index + 1]

            thetas_width = in_count + 1
            thetas_height = out_count
            thetas_volume = thetas_height * thetas_width
            start_index = unflatten_shift
            end_index = unflatten_shift + thetas_volume
            layer_theta_unflatten = flatten_thetas[start_index:end_index]
            theta[layer_index] = layer_theta_unflatten.reshape((thetas_height, thetas_width))
            unflatten_shift += thetas_volume
        return theta

    def thetas_flatten(self, thetas):
        num_layers = len(thetas)
        flatten_thetas = np.array([])
        for theta_layer_index in range(num_layers):
            flatten_thetas = np.hstack((flatten_thetas, thetas[theta_layer_index].flatten()))
        return flatten_thetas

    def cost_function(self, data, labels, thetas, layers):
        num_layers = len(layers)
        num_example = data.shape[0]
        num_labels = layers[-1]
        predictions = self.forward_propagation(data, thetas, layers)
        # 制作标签，转成one-hot编码
        ont_hot_labels = np.zeros((num_example, num_labels))
        for example_index in range(num_example):
            ont_hot_labels[example_index][labels[example_index][0]] = 1
        true_cost = np.sum(np.log(predictions[ont_hot_labels == 1]))
        not_true_cost = np.sum(np.log(1 - predictions[ont_hot_labels == 0]))
        cost = (-1 / num_example) * (true_cost + not_true_cost)
        return cost

    def forward_propagation(self, data, thetas, layers):
        num_layers = len(layers)
        num_example = data.shape[0]
        in_layer_activation = data

        for layer_index in range(num_layers - 1):
            theta = thetas[layer_index]
            out_layer_activation = self.sigmoid(np.dot(in_layer_activation, theta.T))
            out_layer_activation = np.hstack((np.ones((num_example, 1)), out_layer_activation))
            in_layer_activation = out_layer_activation
        return in_layer_activation[:, 1:]

    def sigmoid(self, inputs):
        return 1 / (1 + np.exp(-inputs))

    def sigmoid_gradient(self, inputs):
        return self.sigmoid(inputs) * (1 - self.sigmoid(inputs))

    def data_precessing(self, data):
        """
        数据预处理
        :return:
        """
        data = np.hstack((np.ones((data.shape[0], 1)), data))
        mean = data.mean()
        std = data.std()
        self.std_arg.append(mean)
        self.std_arg.append(std)
        # 进行标准化处理
        data = (data - mean) / std
        return data

    def prediction(self, data, ):
        data = np.hstack((np.ones((data.shape[0], 1)), data))
        data = (data - self.std_arg[0]) / self.std_arg[1]
        return self.forward_propagation(data, self.thetas, self.layers)


def test_mnist():
    data = pd.read_csv("./mnist/mnist_train.csv", header=None)
    mnist_train_data = data[:1700]
    train_labels = mnist_train_data.iloc[:, 0:1].values
    mnist_train_data = mnist_train_data.drop(mnist_train_data.columns[0], axis=1)
    train_data = mnist_train_data.values
    nn = NeuronWork(train_data, train_labels, [2, 3, 3,2])
    nn.train(300, 0.1)

    test_data = data[1700:1701]
    print("-----------------")
    print(test_data)
    test_data=test_data.drop(test_data.columns[0], axis=1)
    pred = nn.prediction(test_data)
    print(pred)
