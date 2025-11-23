import numpy as np
import math
import json
from collections import Counter


# @time : 2024/8/11 20:43
# @author : specier

class DecisionTree:
    def __init__(self):
        pass

    def generate_data(self):
        data = [[0, 0, 0, 0, "no"],
                [0, 0, 0, 1, "no"],
                [0, 1, 0, 1, "yes"],
                [0, 1, 1, 0, "yes"],
                [0, 0, 0, 0, "no"],
                [1, 0, 0, 1, "no"],
                [1, 0, 0, 1, "no"],
                [1, 1, 1, 1, "yes"],
                [1, 0, 1, 2, "yes"],
                [1, 0, 1, 2, "yes"],
                [2, 0, 1, 2, "yes"],
                [2, 0, 1, 1, "yes"],
                [2, 1, 0, 1, "yes"],
                [2, 1, 0, 2, "yes"],
                [2, 0, 0, 0, "no"]]
        feature_labels = ["F1-AGE", "F2-WORK", "F3-HOME", "F4-LOAN"]
        return data, feature_labels

    def createDecisionTree(self, data, feature_labels, feature_order):
        """
        递归创建决策树
        :param data: 数据集
        :param feature_labels: 特征标签，例如，feature_labels = ["F1-AGE", "F2-WORK", "F3-HOME", "F4-LOAN"]
        :param feature_order: 记录特征被放入决策树的顺序
        :return: 决策树
        """
        # 目标类别，例如"yes"or"no"
        class_list = [row[-1] for row in data]
        # 判断类别是否为同一个值
        if class_list.count(class_list[0]) == len(class_list):
            return class_list[0]
        # 判断特征是否被用完
        if len(data[0]) == 1:
            return self.majority_class(class_list)
        # 找到最好的特征
        best_feature_index = self.find_best_split_feature(data)
        # 获取最好特征的名字
        best_feature_name = feature_labels[best_feature_index]
        # 记录特征的先后顺序
        feature_order.append(best_feature_name)
        # 删除已使用的特征
        del feature_labels[best_feature_index]
        # 获取特征的各个属性值，例如性别特征有男和女两个属性值
        unique_feature_attribution = list(set([row[best_feature_index] for row in data]))
        tree_node = {best_feature_name: {}}
        for feature_attribution in unique_feature_attribution:
            sub_labels = feature_labels
            # 根据best_feature_index(不包含)划分数据
            subdata = self.split_subdata(data, best_feature_index, feature_attribution)
            tree_node[best_feature_name][feature_attribution] = self.createDecisionTree(subdata, sub_labels,
                                                                                        feature_order)
        return tree_node

    def majority_class(self, class_list):
        """
        找到出现次数最多的类别
        :param class_list: 目标值类别集合
        :return: 目标值类别
        """
        counter = Counter(class_list)
        return max(counter.items(), key=lambda x: x[1])[0]

    def find_best_split_feature(self, data):
        """
        找到最好的特征
        :param data: 数据集
        :return: 最好特征的索引
        """
        data_labels = [row[-1] for row in data]
        # 计算当前数据集中目标值的熵值
        base_label_entropy = self.entropy(data_labels)
        best_entropy = 0
        best_feature_index = -1
        num_features = len(data[0]) - 1
        for feature_index in range(num_features):
            # 根据特征划分数据
            split_data = self.split_data(data, feature_index)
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
                best_feature_index = feature_index
        return best_feature_index

    def split_data(self, data, feature_index):
        """
        根据特征划分数据
        :param data: 数据集
        :param feature_index: 特征索引
        :return: 划分的数据
        """
        split_data = {}
        for row in data:
            # 获取该特征下的不同属性值，例如性别分为男和女
            feature_label_value = row[feature_index]
            if feature_label_value not in split_data:
                split_data[feature_label_value] = []
            split_data[feature_label_value].append(row)
        return split_data

    def split_subdata(self, data, best_feature_index, feature_attribution):
        """
        根据特征索引划分数据，排除当前best_feature_index
        :param data:
        :param best_feature_index: 特征索引
        :param feature_attribution: 特征属性
        :return: 划分的子数据
        """
        subdata = []
        for row in data:
            if row[best_feature_index] == feature_attribution:
                subrow = row[:best_feature_index] + row[best_feature_index + 1:]
                subdata.append(subrow)
        return subdata

    def entropy(self, labels):
        """
        计算熵值
        :param labels: 目标值标签，例如，"yes"or"no"
        :return: 熵值
        """
        entropy = 0
        labels_length = len(labels)
        for label in list(set(labels)):
            # 概率
            prob = labels.count(label) / labels_length
            entropy -= (prob * math.log2(prob))
        return entropy


def test_decision_tree():
    dt = DecisionTree()
    data, feature_labels = dt.generate_data()
    feature_order = []
    decision_tree = dt.createDecisionTree(data, feature_labels, feature_order)
    print("---------------")
    print(decision_tree)
    print(json.dumps(decision_tree, indent=4, ensure_ascii=False))
