# 实验二 朴素贝叶斯

## 实验步骤一：加载并观察 Iris 数据集

实验二使用 Iris（鸢尾花）数据集。先把数据加载进来，并看清它的结构。后面计算**先验概率**、**条件概率**和**做预测**，都建立在这份数据上。Iris 的 4 个特征都是连续值，因此后续自己实现时使用**高斯朴素贝叶斯**。

### 准备

在 `实验二` 下建立 `code` 目录，并新建 `01_load_iris.py`。

### 代码

```python
from sklearn.datasets import load_iris
import pandas as pd

data = load_iris()

print("属性或方法：", dir(data))
print("\n数据集简介：")
print(data.DESCR)

df = pd.DataFrame(data=data.data, columns=data.feature_names)
df["species"] = data.target
df["species_name"] = df["species"].map(
    {i: name for i, name in enumerate(data.target_names)}
)

print("\n前 5 行：")
print(df.head())
print("\n样本数、特征数：", data.data.shape)
print("类别名称：", data.target_names)
print("各类样本数：")
print(df["species_name"].value_counts())

print("\n各特征的均值和标准差：")
print(df[list(data.feature_names)].agg(["mean", "std"]))
```

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验二\code"
python .\01_load_iris.py
```

### 需要回答的问题

1. 一共有多少条样本、几个特征？
2. 四个特征分别叫什么？它们是连续值还是离散值？
3. 三个类别分别叫什么？每类各有多少条？
4. 标签 `species` 里的 `0、1、2` 分别对应哪一种花？

第 2 题决定后面的实现方式：特征是连续值，所以要用高斯朴素贝叶斯，不能按离散取值去数频率。

### 答案

1. 一共有 **150** 条样本，**4** 个特征。
2. 四个特征分别是 `sepal length (cm)`、`sepal width (cm)`、`petal length (cm)`、`petal width (cm)`。它们都是连续值（单位 cm）。
3. 三个类别分别是 `setosa`、`versicolor`、`virginica`，每类各有 **50** 条。
4. 标签 `species` 中：`0` 对应 `setosa`，`1` 对应 `versicolor`，`2` 对应 `virginica`。
