import math
import pandas as pd

from collections import Counter
from sklearn.datasets import load_iris

'''
entropy: 输入类标签，输出熵
    传入参数：
        labels: 类标签
    返回：
        熵
'''
def entropy(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    h = 0.0
    for count in counts.values():
        p = count / n
        h -= p * math.log2(p)
    return h

'''
conditional_entropy: 计算经验条件熵
    传入参数：
        feature_values: 特征 A 的值
        labels: 类标签
        threshold: 阈值
    返回：
        经验条件熵
'''
def conditional_entropy(feature_values, labels, threshold):
    left_labels = []
    right_labels = []

    for value, label in zip(feature_values, labels):
        if value <= threshold:
            left_labels.append(label)
        else:
            right_labels.append(label)

    n = len(labels)
    if n == 0:
        return 0.0

    n_left = len(left_labels)
    n_right = len(right_labels)

    return (n_left/n)*entropy(left_labels)+(n_right/n)*entropy(right_labels)

def information_gain(feature_values, labels, threshold):
    return entropy(labels) - conditional_entropy(feature_values, labels, threshold)



if __name__ == "__main__":
    data = load_iris() # 读入鸢尾花数据集，一共 150 条。
    df = pd.DataFrame(data=data.data, columns=data.feature_names) # 把 4 个数值特征做成表
    df["species"] = data.target # 加上类标号列
    df["species_name"] = df["species"].map(
        {i: name for i, name in enumerate(data.target_names)}
    ) # 加一列文字类别名

    labels = df["species"]
    petal_length = df["petal length (cm)"]
    setosa_labels = df.loc[df["species_name"] == "setosa", "species"]

    print("1. 全部样本的熵:", entropy(labels))
    print("2. 仅 setosa 的熵:", entropy(setosa_labels))
    print("3. 花瓣长度按 2.5 划分后的条件熵:",
          conditional_entropy(petal_length, labels, 2.5))
    print("4. 同一次划分的信息增益:",
          information_gain(petal_length, labels, 2.5))