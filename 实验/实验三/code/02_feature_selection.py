from sklearn.datasets import load_iris
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import pandas as pd

data = load_iris()
feature_names = list(data.feature_names)

df = pd.DataFrame(data=data.data, columns=feature_names)
df["species"] = data.target
df["species_name"] = df["species"].map(
    {i: name for i, name in enumerate(data.target_names)}
)

print("各类别下各特征的均值：")
print(df.groupby("species_name")[feature_names].mean())

print("\n四个特征之间的相关系数：")
print(df[feature_names].corr())

X = data.data
y = data.target

f_scores, p_values = f_classif(X, y)
print("\n方差分析 F 值：")
for name, score, p_value in zip(feature_names, f_scores, p_values):
    print(f"  {name}: F={score:.4f}, p={p_value:.6e}")

mi_scores = mutual_info_classif(X, y, random_state=42)
print("\n互信息：")
for name, score in zip(feature_names, mi_scores):
    print(f"  {name}: MI={score:.4f}")

selector = SelectKBest(score_func=f_classif, k=2)
selector.fit(X, y)
selected = [
    name for name, keep in zip(feature_names, selector.get_support()) if keep
]
print("\nSelectKBest 选出的 2 个特征：", selected)
