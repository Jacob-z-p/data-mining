from sklearn.datasets import load_iris
import pandas as pd

data = load_iris()

# print("属性或方法：", dir(data))
# print("\n数据集简介：")
# print(data.DESCR)

df = pd.DataFrame(data=data.data, columns=data.feature_names)
print(df)
print(data.target)
df["species"] = data.target
print(df)
df["species_name"] = df["species"].map(
    {i: name for i, name in enumerate(data.target_names)}
) # 对 species 做映射
print(df)

# print("\n前 5 行：")
# print(df.head())
# print("\n样本数、特征数：", data.data.shape)
# print("类别名称：", data.target_names)
# print("各类样本数：")
# print(df["species_name"].value_counts())