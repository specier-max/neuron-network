import numpy as np
import json
import math


# @time : 2024/8/8 18:56
# @author : specier

class DecisionTree:
    """
    决策树
    步骤：首先计算标签的熵值H_all，之后计算每个特征的熵值与H_all之差，差值最大的特征作为头节点
    再根据头节点的属性个数划分数据。对被划分的数据依次重复前面步骤。

    需要解决的问题
    1.连续值特征的划分
    2.递归停止条件
    """

    def __init__(self):
        self.decision_tree = {}

    def train(self, data):
        self.decision_tree = self.createDecisionTree(data)
        return self.decision_tree

    def entropy(self, labels):
        """
        计算熵值
        :param labels:
        :return:
        """
        entropy = 0
        labels_length = len(labels)
        for label in list(set(labels)):
            # 概率
            prob = labels.count(label) / labels_length
            entropy -= (prob * math.log2(prob))
        return entropy

    def spit_data(self, data, feature):
        """
        根据特征划分数据
        :param data:
        :param feature:
        :return:
        """
        split_data = {}
        for row in data:
            # 获取该特征下的不同属性值，例如性别分为男和女
            feature_label_value = row[feature]
            if feature_label_value not in split_data:
                split_data[feature_label_value] = []
            split_data[feature_label_value].append(row)
        return split_data

    def find_best_split_feature(self, data):
        """
        找到最好的特征
        :param data:
        :return:
        """
        data_labels = [row[-1] for row in data]
        # 计算当前数据集中目标值的熵值
        base_label_entropy = self.entropy(data_labels)
        best_entropy = 0
        best_feature = -1
        best_feature_data = {}
        num_features = len(data[0]) - 1
        for feature in range(num_features):
            # 根据特征划分数据
            split_data = self.spit_data(data, feature)
            # 加权熵值
            weighted_entropy = 0
            # 一个特征可能有几个属性值，例如性别这个特征分为男和女
            for feature_label_value in split_data.values():
                feature_labels = [row[-1] for row in feature_label_value]
                feature_label_entropy = self.entropy(feature_labels)
                weighted_entropy += (len(feature_label_value) / len(data)) * feature_label_entropy
            # 信息增益
            info_gain = base_label_entropy - weighted_entropy
            # 找到信息增益最大的那个特征
            if info_gain > best_entropy:
                best_entropy = info_gain
                best_feature = feature
                best_feature_data = split_data
        return best_feature, best_entropy, best_feature_data

    def createDecisionTree(self, data):
        best_feature, best_entropy, best_feature_data = self.find_best_split_feature(data)
        if best_entropy == 0:
            return [data[0][-1]]

        # best_feature_data = self.spit_data(data, best_feature)

        tree_node = {best_feature: {}}
        for feature_data_key, feature_data_value in best_feature_data.items():
            tree_node[best_feature][feature_data_key] = self.createDecisionTree(feature_data_value)
            print(feature_data_value)
        print("------------------")
        return tree_node


def test_decision_tree():
    data = [[0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 1, 0, 1, 1],
            [0, 1, 1, 0, 1],
            [0, 0, 0, 0, 0],
            [1, 0, 0, 1, 0],
            [1, 0, 0, 1, 0],
            [1, 1, 1, 1, 1],
            [1, 0, 1, 2, 1],
            [1, 0, 1, 2, 1],
            [2, 0, 1, 2, 1],
            [2, 0, 1, 1, 1],
            [2, 1, 0, 1, 1],
            [2, 1, 0, 2, 1],
            [2, 0, 0, 0, 0]]
    dt = DecisionTree()
    decision_tree = dt.train(data)
    print("------------------")
    # print(decision_tree)
    print(json.dumps(decision_tree, indent=4, ensure_ascii=False))
