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
