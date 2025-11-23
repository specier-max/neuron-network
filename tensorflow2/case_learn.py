import tensorflow as tf
import numpy as np
import pandas as pd
from tensorflow import keras
from keras import layers


# @time : 2024/8/13 22:56
# @author : specier

def test_boston_house_price_prediction():
    boston_data = pd.read_csv("./datasets/boston_house_price.csv")
    train_data = boston_data[:400]
    print("----------------")
    print(boston_data)
    train_labels = train_data.iloc[:, -1].values
    train_data = train_data.iloc[:, 0:-1].values
    mean = train_data.mean()
    std = train_data.std()
    train_data = (train_data - mean) / std

    model = keras.models.Sequential()
    # 添加隐藏层
    model.add(layers.Dense(13, input_dim=13))
    model.add(layers.Dense(32))
    model.add(layers.Dense(1))

    model.compile(optimizer=keras.optimizers.SGD(0.001), loss="mean_squared_error")
    model.fit(train_data, train_labels, validation_split=0.25, epochs=50, batch_size=64)
    print(model.summary())
    test_data = boston_data[400:]
    test_data = test_data.iloc[:, 0:-1].values
    test_data = (test_data - mean) / std
    print(model.predict(test_data))


def test_mnist():
    # 60000条数据
    mnist_train_data = pd.read_csv("./mnist/mnist_train.csv", header=None)
    data = mnist_train_data
    train_labels = data.iloc[:, 0].values
    train_data = data.iloc[:, 1:].values
    # 设置层数
    model = keras.models.Sequential()
    model.add(layers.Dense(128, activation="relu", kernel_initializer="random_normal"))
    model.add(layers.Dense(128, activation="relu", kernel_initializer="random_normal"))
    model.add(layers.Dense(10, activation="relu", kernel_initializer="random_normal"))
    #
    model.compile(optimizer=keras.optimizers.Adam(0.01),
                  loss=keras.losses.SparseCategoricalCrossentropy(),
                  metrics=keras.metrics.SparseCategoricalAccuracy())
    # 加载测试数据(10000条)
    mnist_test_data = pd.read_csv("./mnist/mnist_test.csv", header=None)
    test_labels = mnist_test_data.iloc[:, 0].values
    test_data = mnist_test_data.iloc[:, 1:].values
    # 数据标准化处理
    std = Standard()
    train_data = std.standard(train_data)
    test_data = std.standard(test_data)
    # 训练模型
    model.fit(train_data, train_labels, epochs=100,
              batch_size=64, validation_data=(test_data, test_labels))
    # 保存模型(包括权重和网络结构)
    model.save("./saved_model/mnist_model.h5")
    print("-----------------------")
    print(model.summary())


def test_load_mnist_model():
    # 60000条数据
    mnist_train_data = pd.read_csv("./mnist/mnist_train.csv", header=None)
    data = mnist_train_data
    train_data = data.iloc[:, 1:].values

    mnist_test_data = pd.read_csv("./mnist/mnist_test.csv", header=None)
    test_data = mnist_test_data.iloc[:, 1:].values
    test_labels = mnist_test_data.iloc[:, 0].values

    std = Standard()
    std.standard(train_data)
    std.standard(test_data)
    model = keras.models.load_model("./saved_model/mnist_model.h5")
    prediction = model.predict(test_data)
    pred = np.argmax(prediction, axis=1)
    accuracy = np.sum(pred == test_labels) / pred.shape[0]
    print(accuracy)  # accuracy：92.24%


class Standard:
    def __init__(self):
        self.args_std = []

    def standard(self, data):
        if len(self.args_std) == 0:
            mean = data.mean()
            std = data.std()
            self.args_std.append(mean)
            self.args_std.append(std)
            data = (data - mean) / std
            return data
        data = (data - self.args_std[0]) / self.args_std[1]
        return data


def test_tf_data():
    inputs = np.arange(0, 16)
    print("----------")
    print(inputs)
    tensor_data = tf.data.Dataset.from_tensor_slices(inputs)
    # 就是扩充数据
    tensor_data = tensor_data.repeat(2)
    for tensor in tensor_data:
        print(tensor, type(tensor))
