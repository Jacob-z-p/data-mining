# 实验三 分类器集成

## 实验步骤一：加载并观察 Iris 数据集

> 实验三使用 Iris（鸢尾花）数据集，和实验一、实验二保持一致。先把数据加载进来，并看清它的结构。后面的**特征选择**、**数据清洗**、**划分训练集和测试集**、**训练随机森林**，以及和单棵决策树的比较，都建立在这份数据上。随机森林本质上是许多决策树的集合，因此本实验的基础分类器选用决策树。

### 准备

在 `实验三` 下建立 `code` 目录，并新建 `01_load_iris.py`。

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

print("\n缺失值个数：")
print(df.isnull().sum())
```

最后多打印了缺失值，是为后面的数据清洗做准备：先确认这份数据有没有空值。

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验三\code"
python .\01_load_iris.py
```

### 需要回答的问题

1. 一共有多少条样本、几个特征？
2. 四个特征分别叫什么？它们是连续值还是离散值？
3. 三个类别分别叫什么？每类各有多少条？
4. 标签 `species` 里的 `0、1、2` 分别对应哪一种花？
5. 这份数据有没有缺失值？这对后面的数据清洗意味着什么？

第 2 题决定后面的特征处理方式：四个特征都是连续测量值，决策树和随机森林可以直接按阈值划分，不必先做独热编码。第 5 题决定清洗时要不要填补缺失值。

### 答案

1. 一共有 **150** 条样本，**4** 个特征。
2. 四个特征分别是 `sepal length (cm)`、`sepal width (cm)`、`petal length (cm)`、`petal width (cm)`。它们都是连续值（单位 cm）。
3. 三个类别分别是 `setosa`、`versicolor`、`virginica`，每类各有 **50** 条。三类一样大，因此若按类别比例估计先验，有

$$
P(Y=c)=\frac{50}{150}=\frac{1}{3}
$$

4. 标签 `species` 中：`0` 对应 `setosa`，`1` 对应 `versicolor`，`2` 对应 `virginica`。
5. 四个特征和标签列的缺失值个数都是 **0**。这份数据已经完整，后面清洗时主要检查有没有重复样本、异常值和类别是否均衡，不必做缺失值填补。
