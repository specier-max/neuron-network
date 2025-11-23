import tensorflow as tf
from tensorflow import keras
from keras.datasets import mnist
import pandas as pd


# @time : 2024/9/3 14:40
# @author : specier



def test_mnist_cnn():
    # 加载MNIST数据集
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # 数据预处理
    x_train = x_train.reshape(60000, 28, 28, 1).astype('float32') / 255
    x_test = x_test.reshape(10000, 28, 28, 1).astype('float32') / 255
    model = keras.models.Sequential([
        keras.layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
        keras.layers.MaxPool2D(),
        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.MaxPool2D(),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(10, activation="softmax")
    ])
    model.compile(optimizer=keras.optimizers.Adam(),
                  loss=keras.losses.SparseCategoricalCrossentropy(),
                  metrics=keras.metrics.SparseCategoricalAccuracy())
    # 训练模型
    model.fit(x_train, y_train, epochs=5,
              batch_size=64, validation_data=(x_test, y_test))
    # 保存模型(包括权重和网络结构)
    model.save("./saved_model/mnist_cnn_model.h5")
    print("-----------------------")
    print(model.summary())
