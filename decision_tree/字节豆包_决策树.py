import math


# @time : 2024/8/9 14:30
# @author : specier
class DecisionTree:
    def __init__(self):
        self.tree = {}

    def calculate_entropy(self, labels):
        """
        计算标签的熵
        :param labels: 标签列表
        :return: 熵值
        """
        label_counts = {}
        total_count = len(labels)
        for label in labels:
            if label in label_counts:
                label_counts[label] += 1
            else:
                label_counts[label] = 1
        entropy = 0
        for count in label_counts.values():
            p = count / total_count
            entropy -= p * math.log2(p)
        return entropy

    def split_data(self, data, feature_index):
        """
        根据特征对数据进行分割
        :param data: 数据矩阵
        :param feature_index: 特征索引
        :return: 分割后的数据字典
        """
        split_data_dict = {}
        for row in data:
            feature_value = row[feature_index]
            if feature_value not in split_data_dict:
                split_data_dict[feature_value] = []
            split_data_dict[feature_value].append(row)
        return split_data_dict

    def find_best_split(self, data):
        """
        寻找最佳分割特征
        :param data: 数据矩阵
        :return: 最佳特征索引和对应的信息增益
        """
        num_features = len(data[0]) - 1
        base_entropy = self.calculate_entropy([row[-1] for row in data])
        best_info_gain = 0
        best_feature_index = -1
        for feature_index in range(num_features):
            split_data_dict = self.split_data(data, feature_index)
            new_entropy = 0
            for subset in split_data_dict.values():
                subset_labels = [row[-1] for row in subset]
                subset_entropy = self.calculate_entropy(subset_labels)
                new_entropy += len(subset) / len(data) * subset_entropy
            info_gain = base_entropy - new_entropy
            if info_gain > best_info_gain:
                best_info_gain = info_gain
                best_feature_index = feature_index
        return best_feature_index, best_info_gain

    def build_tree(self, data):
        """
        递归构建决策树
        :param data: 数据矩阵
        :return: 决策树节点
        """
        best_feature_index, best_info_gain = self.find_best_split(data)
        if best_info_gain == 0:
            # 如果信息增益为 0，说明当前节点是叶子节点
            return [data[0][-1]]
        feature_values = set([row[best_feature_index] for row in data])
        tree_node = {best_feature_index: {}}
        split_data_dict = self.split_data(data, best_feature_index)
        for value in feature_values:
            subset = split_data_dict[value]
            tree_node[best_feature_index][value] = self.build_tree(subset)
        return tree_node

    def predict(self, sample, tree):
        """
        对样本进行预测
        :param sample: 样本
        :param tree: 决策树
        :return: 预测结果
        """
        if isinstance(tree, list):
            # 如果是叶子节点，返回叶子节点的值
            return tree[0]
        feature_index = list(tree.keys())[0]
        feature_value = sample[feature_index]
        if feature_value in tree[feature_index]:
            return self.predict(sample, tree[feature_index][feature_value])
        else:
            # 处理未见过的特征值，可根据需求进行处理，这里简单返回多数类
            labels = [self.predict(sample, child) for child in tree[feature_index].values()]
            return max(set(labels), key=labels.count)


# 示例用法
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
tree = dt.build_tree(data)
# {2: {0: {1: {0: [0], 1: [1]}}, 1: [1]}}
# {2: {0: {1: {0: [0], 1: [1]}}, 1: [1]}}
print(tree)
sample = [2, 1, 0, 2]
prediction = dt.predict(sample, tree)
print("预测结果:", prediction)
