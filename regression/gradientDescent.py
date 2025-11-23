import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.datasets import load_iris, load_boston


def plot_():
    X = np.random.rand(30, 1)
    y = 4 + 3 * X + np.random.randn(30, 1)
    plt.scatter(X, y)
    plt.plot(np.array([[0], [2]]), np.array([[4], [8]]), "r--")
    plt.plot(np.array([[0], [2]]), np.array([[4], [10]]))
    plt.plot(np.array([[0], [2]]), np.array([[4], [12]]))
    plt.title("变化测试")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis([0, 2, 0, 15])
    plt.show()


# @time : 2024/7/25 15:14
# @author : specier
class LinearRegression:

    def __init__(self, data, labels, learning_rate=0.01):
        self.data = data
        self.labels = labels
        self.learning_rate = learning_rate
        self.theta = np.zeros(1)
        self.std_arg = []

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
        self.labels = (self.labels - mean) / std
        # self.theta = np.zeros((self.data.shape[1], 1))
        self.theta = np.zeros(self.data.shape[1])

    def gradient_step(self):
        """
        批量梯度下降的更新方法
        :return:
        """
        num_samples = self.data.shape[0]
        # 计算预测值
        prediction = np.dot(self.data, self.theta)
        # 计算误差
        delta = prediction - self.labels
        theta_temp = self.theta
        # 参数更新
        theta_temp = theta_temp - ((1 / num_samples) * self.learning_rate * np.dot(self.data.T, delta))
        # theta_temp = theta_temp - ((1 / num_samples) * self.learning_rate * np.dot(delta, self.data))
        self.theta = theta_temp
        # 计算损失值
        cost = (1 / 2 * num_samples) * np.dot(delta.T, delta)
        return cost

    def stochastic_gradient_descent(self):
        """
        随机梯度下降
        :return:
        """
        num_sample = self.data.shape[0]
        num_epochs = 1
        for epoch in range(num_epochs):
            for i in range(num_sample):
                # 获取随机索引
                random_index = np.random.randint(num_sample)
                temp_data = self.data[random_index]
                temp_label = self.labels[random_index]
                # 计算预测值
                prediction = np.dot(temp_data, self.theta)
                # 计算误差
                delta = prediction - temp_label
                theta_temp = self.theta
                learning_rate = self.learning_rate_change(num_epochs * num_sample + i)
                theta_temp = theta_temp - learning_rate * np.dot(temp_data.T, delta)
                # theta_temp = theta_temp - learning_rate * np.dot(delta, temp_data)
                self.theta = theta_temp

    def Mini_batch_gradient_descent(self, lambda_alpha):
        """
        小批量梯度下降更新
        :param lambda_alpha: L2正则化惩罚项系数
        :return:
        """
        num_sample = self.data.shape[0]
        # 增加迭代次数
        num_epochs = 8
        mini_batch = 8
        for epoch in range(num_epochs):
            # 打乱后的索引
            random_index = np.random.permutation(num_sample)
            temp_data = self.data[random_index]
            temp_label = self.labels[random_index]
            for i in range(0, num_sample, mini_batch):
                # 获取小批量数据
                temp_data_batch = temp_data[i:i + mini_batch]
                d = temp_data_batch.T
                temp_label_batch = temp_label[i:i + mini_batch]
                # 计算预测值
                prediction = np.dot(temp_data_batch, self.theta)
                # 计算误差
                delta = prediction - temp_label_batch
                # 更新学习率
                learning_rate = self.learning_rate_change(num_epochs * num_sample + i)
                theta_temp = self.theta
                theta_temp = theta_temp - (1 / mini_batch) * learning_rate * np.dot(temp_data_batch.T, delta)
                # theta_temp = theta_temp - (1 / mini_batch) * learning_rate * np.dot(delta, temp_data_batch)
                # theta_temp = theta_temp - ((1 / mini_batch) * learning_rate * np.dot(delta, temp_data_batch)
                #                            + lambda_alpha * theta_temp)
                self.theta = theta_temp

    def learning_rate_change(self, num_arg):
        return 1 / (100 + num_arg)

    def train_model(self, num_iteration=500):
        """
        训练批量梯度下降模型
        :param num_iteration: 训练次数
        :return:
        """
        cost_list = []
        for _ in range(num_iteration):
            cost = self.gradient_step()
            cost_list.append(cost)
        return self.theta, cost_list

    def train_SGD_model(self, num_iteration=500):
        """
        训练随机梯度下降模型
        :param num_iteration: 训练次数
        :return:
        """
        for _ in range(num_iteration):
            self.stochastic_gradient_descent()
        return self.theta

    def train_MBGD_model(self, num_iteration=500, lambda_alpha=1e-6):
        """
        训练小批量梯度下降模型
        :param lambda_alpha: L2正则化惩罚项系数
        :param num_iteration: 训练次数
        :return:
        """
        for _ in range(num_iteration):
            self.Mini_batch_gradient_descent(lambda_alpha)
        return self.theta

    def predict(self, data):
        """
        根据data进行预测
        :param data:
        :return:
        """
        data = np.hstack((np.ones((data.shape[0], 1)), data))
        data = (data - self.std_arg[0]) / self.std_arg[1]
        return np.dot(data, self.theta) * self.std_arg[1] + self.std_arg[0]

    def mean_square_error(self, x):
        """
        计算均方误差
        :param x:
        :return:
        """
        num_sample = x.shape[0]
        return (1 / num_sample) * np.dot(x, x.T)


def model_test():
    X = np.array([[1, 2], [2, 3], [np.nan, 4], [4, 5], [5, 6]])
    y = np.array([3, 5, 7, 9, 11])

    num_iterations = 500
    lr = LinearRegression(X, y)
    lr.data_precessing()

    theta, cost_list = lr.train_model(num_iterations)
    print("----------------")
    print(theta)
    print(cost_list)
    print("----------------")
    # 绘制损失曲线
    plt.plot(range(num_iterations), cost_list)
    plt.xlabel("iter")
    plt.ylabel("cost")
    plt.title("GD")
    plt.show()

    X_predict = np.array([[1, 2], [4, 5], [5, 6], [10, 30]])
    print(lr.predict(X_predict))


def test_boston_house_price_prediction():
    num_iterations = 450000
    boston_data = pd.read_csv("boston_house_price.csv")
    train_data = boston_data[:450]
    # 训练集数据
    x_train = train_data.iloc[:, 0:13].values
    # 训练集目标数据
    y_train = train_data.loc[:, "MEDV_PRICE"].values
    test_data = boston_data.iloc[450:, :]
    # 测试集数据
    x_test = test_data.iloc[:, 0:13].values
    # 测试集目标数据
    y_test = test_data.loc[:, "MEDV_PRICE"].values
    lr = LinearRegression(x_train, y_train)
    # 数据预处理
    lr.data_precessing()
    theta, cost_list = lr.train_model(num_iterations)

    print("----------------")
    print(theta)
    print(cost_list[0], cost_list[-1])
    print("----------------")
    # 绘制损失曲线
    plt.plot(range(num_iterations), cost_list)
    plt.xlabel("iter")
    plt.ylabel("cost")
    plt.title("GD")
    plt.show()
    y_prediction = lr.predict(x_test)
    error = lr.mean_square_error(y_prediction - y_test)
    print(error)


def test_boston_house_price_SGD_prediction():
    num_iterations = 1000
    boston_data = pd.read_csv("boston_house_price.csv")
    train_data = boston_data[:450]
    # 训练集数据
    x_train = train_data.iloc[:, 0:13].values
    y_train = train_data.loc[:, "MEDV_PRICE"].values
    test_data = boston_data.iloc[450:, :]
    # 测试集数据
    x_test = test_data.iloc[:, 0:13].values
    y_test = test_data.loc[:, "MEDV_PRICE"].values
    lr = LinearRegression(x_train, y_train)
    # 数据预处理
    lr.data_precessing()
    theta = lr.train_SGD_model(num_iterations)

    print("----------------")
    print(theta)
    y_prediction = lr.predict(x_test)
    error = lr.mean_square_error(y_prediction - y_test)
    print(error)


def test_boston_house_price_MBGD_prediction():
    num_iterations = 1000
    boston_data = pd.read_csv("boston_house_price.csv")
    train_data = boston_data[:450]
    # 训练集数据
    x_train = train_data.iloc[:, 0:13].values
    y_train = train_data.loc[:, "MEDV_PRICE"].values
    test_data = boston_data.iloc[450:, :]
    # 测试集数据
    x_test = test_data.iloc[:, 0:13].values
    y_test = test_data.loc[:, "MEDV_PRICE"].values
    lr = LinearRegression(x_train, y_train)
    # 数据预处理
    lr.data_precessing()
    theta = lr.train_MBGD_model(num_iterations)

    print("----------------")
    print(theta)
    y_prediction = lr.predict(x_test)
    error = lr.mean_square_error(y_prediction - y_test)
    print(error)

# boston_house_price_prediction()
# boston_house_price_SGD_prediction()
