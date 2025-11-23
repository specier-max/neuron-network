import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, silhouette_samples


# @time : 2024/8/5 18:22
# @author : specier

class KMeansLearn(object):
    """
    1.随机k个簇的中心点
    2.计算每个样本离k个簇的距离，选择距离最小的簇进行绑定
    3.重新计算k个簇中心点
    """

    def __init__(self, data, num_clusters):
        self.data = data
        self.num_clusters = num_clusters

    def train_model(self, num_iterations):
        """
        训练模型
        :param num_iterations: 训练次数
        :return: 返回各样本所属类别以及质心点
        """
        # 随机得到num_clusters个质心点
        centroids = self.centroid_init()
        # 得到样本总数
        num_samples = self.data.shape[0]
        closest_centroids = np.zeros((num_samples, 1))
        for _ in range(num_iterations):
            # 得到各个样本所属的簇（类别）
            closest_centroids = self.compute_closest_centroids(centroids)
            # 得到不同簇（类别）的中心点
            centroids = self.compute_centroids(closest_centroids)
        return closest_centroids, centroids

    def centroid_init(self):
        """
        质心初始化
        :return:
        """
        num_samples = self.data.shape[0]
        # 随机选择num_clusters个样本作为簇中心
        random_indexes = np.random.randint(0, num_samples, size=self.num_clusters)
        centroids = self.data[random_indexes]
        return centroids

    def compute_closest_centroids(self, centroids):
        """
        计算每个样本离不同质心点的距离，并将样本与最小距离的质心点进行绑定
        :param centroids:
        :return:
        """
        # 获取样本总数
        num_samples = self.data.shape[0]
        closest_centroids = np.empty(num_samples)
        for data_index in range(num_samples):
            # 获取当前样本
            data_index_value = self.data[data_index]
            # 得到当前样本与不同簇的距离
            distance_diff = np.sum((centroids - data_index_value) ** 2, axis=1)
            # 得到距离最近的簇的索引
            min_index = np.argmin(distance_diff)
            # 当前样本与该簇进行绑定
            closest_centroids[data_index] = min_index
        return closest_centroids.reshape((num_samples, 1))

    def compute_centroids(self, closest_centroids):
        """
        计算质心点
        :param closest_centroids:
        :return:
        """
        centroids = np.zeros((self.num_clusters, self.data.shape[1]))
        for index in range(self.num_clusters):
            current_cluster_ids = (closest_centroids == index).flatten()
            # 同一簇的样本点取平均值
            centroids[index] = np.mean(self.data[current_cluster_ids], axis=0)
        return centroids


def test_kmeans_model():
    data_iris = pd.read_csv("iris_dataset.csv")
    x_train = data_iris.iloc[:, 0:2].values
    y_train = data_iris["target"].values.reshape(-1, 1)

    km = KMeansLearn(x_train, 3)
    closest_centroids, centroids = km.train_model(3000)
    print("--------------")
    print(closest_centroids, centroids)
    accuracy = np.sum((closest_centroids == y_train).flatten()) / y_train.shape[0]
    print(accuracy)


def test_sklearn_kmeans():
    data_iris = pd.read_csv("iris_dataset.csv")
    x_train = data_iris.iloc[:, 0:4].values
    y_train = data_iris["target"].values.reshape(-1, 1)

    km = KMeans(3, random_state=42)
    km.fit(x_train)
    accuracy = np.sum(km.labels_ == y_train) / y_train.shape[0]
    print("--------------")
    print(km.labels_)
    # transform:得到每个样本到不同簇中心的距离
    print(km.transform(x_train).shape)
    # inertia_指标表示，每个样本到不同簇中心距离最小值的平方和
    print(km.inertia_)
    print(accuracy)
    # silhouette_samples():所有样本点的轮廓系数
    print("所有样本点的轮廓系数" + str(silhouette_samples(x_train, km.labels_)))
    # silhouette_score():所有样本点的轮廓系数的平均值
    print("所有样本点的轮廓系数的平均值" + str(silhouette_score(x_train, km.labels_)))

    data_sample = km.cluster_centers_[km.labels_]
    print(data_sample.shape)



