import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# @time : 2024/7/30 15:45
# @author : specier


class LogisticRegression:
    def __init__(self, data, labels, learning_rate=0.01, num_iterations=1000):
        self.data = data
        self.labels = labels
        # 提取分类类别
        self.unique_labels = np.unique(labels)
        self.theta = np.zeros(1)
        self.std_arg = []
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations

    def data_precessing(self):
        """
        数据预处理
        :return:
        """
        # 添加全为1的列
        self.data = np.hstack((np.ones((self.data.shape[0], 1)), self.data))
        # 所有非空值的平均值
        not_nan_mean_value = np.nanmean(self.data)
        self.data = np.nan_to_num(self.data, nan=not_nan_mean_value)
        mean = self.data.mean()
        std = self.data.std()
        self.std_arg.append(mean)
        self.std_arg.append(std)
        # 进行标准化处理
        self.data = (self.data - mean) / std
        # self.labels = (self.labels - mean) / std
        # theta第一个维度为类别，第二个维度为特征值
        self.theta = np.zeros((self.unique_labels.shape[0], self.data.shape[1]))

    def sigmoid(self, z):
        """
        将数据转压缩到0-1之间
        :param z:
        :return:
        """
        return 1 / (1 + np.exp(-z))

    def train_model(self):
        """
        训练模型
        :return:
        """
        total_cost_list = []
        for index, value in enumerate(self.unique_labels):
            # 提取当前分类类别
            current_labels = (self.labels == value).astype(float)
            # 设置当前分类的权重值
            current_initial_theta = np.copy(self.theta[index].reshape(self.data.shape[1], 1))
            current_theta, cost_list = self.gradient_descent(current_labels, current_initial_theta)
            # 重置所属分类的权重值
            self.theta[index] = current_theta
            total_cost_list.append(cost_list)
        return self.theta, total_cost_list

    def cost_function(self, current_labels, current_initial_theta):
        """
        损失函数
        :param current_labels:
        :param current_initial_theta:
        :return:
        """
        num_samples = self.data.shape[0]
        predictions = self.sigmoid(np.dot(self.data, current_initial_theta))
        y_is_true = np.dot(current_labels[current_labels == 1].T, np.log(predictions[current_labels == 1]))
        y_is_false = np.dot(1 - current_labels[current_labels == 0].T, np.log(1 - predictions[current_labels == 0]))
        cost = (-1 / num_samples) * (y_is_true + y_is_false)
        return cost

    def gradient_descent(self, current_labels, current_initial_theta):
        """
        梯度下降
        :param current_labels:
        :param current_initial_theta:
        :return:
        """
        cost_list = []
        iteration_theta = current_initial_theta
        for _ in range(self.num_iterations):
            cost_list.append(self.cost_function(current_labels, iteration_theta))
            num_samples = self.data.shape[0]
            predictions = self.sigmoid(np.dot(self.data, iteration_theta))
            delta = predictions - current_labels
            iteration_theta = iteration_theta - (1 / num_samples) * self.learning_rate * np.dot(self.data.T, delta)
        return iteration_theta.flatten(), cost_list

    def predict(self, X):
        """
        预测模块
        :param X: 被预测数据
        :return:
        """
        num_samples = X.shape[0]
        X = np.hstack((np.ones((num_samples, 1)), X))
        X = (X - self.std_arg[0]) / self.std_arg[1]
        predictions = self.sigmoid(np.dot(X, self.theta.T))
        # 统计每一行概率最大的值
        class_index = np.argmax(predictions, axis=1)
        # 分类结果
        class_result = np.empty(class_index.shape[0], dtype=object)
        for index, value in enumerate(self.unique_labels):
            class_result[class_index == index] = value
        return class_result.reshape((class_index.shape[0], 1))

def plot_graphy():
    pass

def test_train_logistic_model():
    data_iris = pd.read_csv("iris_dataset.csv")
    x_train = data_iris.iloc[:, 0:4].values
    y_train = data_iris["target"].values.reshape(-1, 1)
    lr = LogisticRegression(x_train, y_train)
    lr.data_precessing()
    theta, total_cost_list = lr.train_model()
    total_cost_list_nd = np.array(total_cost_list)
    print("----------------")
    print(theta)
    print(total_cost_list_nd)

    plt.plot(np.linspace(0, 1, 1000), total_cost_list[0])
    plt.plot(np.linspace(0, 1, 1000), total_cost_list[1])
    plt.plot(np.linspace(0, 1, 1000), total_cost_list[2])
    plt.show()

    predictions = lr.predict(x_train)
    accuracy = np.sum(predictions == y_train) / y_train.shape[0]
    print(accuracy)
