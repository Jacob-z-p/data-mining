from sklearn.datasets import load_iris
import pandas as pd

data = load_iris()
feature_names = list(data.feature_names)

df = pd.DataFrame(data=data.data, columns=feature_names)
df["species"] = data.target
df["species_name"] = df["species"].map(
    {i: name for i, name in enumerate(data.target_names)}
)

print("缺失值个数：")
print(df.isnull().sum())

print("\n数据类型：")
print(df.dtypes)

print("\n各特征最小值：")
print(df[feature_names].min())
print("是否存在小于等于 0 的测量值：", bool((df[feature_names] <= 0).any().any()))
print("类别取值：", sorted(df["species"].unique().tolist()))

print("\n重复样本数（特征和类别都相同，不含首次出现）：", int(df.duplicated().sum()))
print("全部重复样本：")
print(df[df.duplicated(keep=False)])

print("\nIQR 离群点：")
for col in feature_names:
    q1 = df[col].quantile(0.25) # 第一四分位数
    q3 = df[col].quantile(0.75) # 第三四分位数
    iqr = q3 - q1   # IQR
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    mask = (df[col] < low) | (df[col] > high)
    print(
        f"{col}: Q1={q1:.4f}, Q3={q3:.4f}, IQR={iqr:.4f}, "
        f"下界={low:.4f}, 上界={high:.4f}, 离群点数={int(mask.sum())}"
    )
    if mask.any():
        print(df.loc[mask, [col, "species_name"]])

print("\nz 分数离群点（|z| > 3）：")
for col in feature_names:
    mean = df[col].mean()   # 均值
    std = df[col].std()     # 标准差
    z = (df[col] - mean) / std
    mask = z.abs() > 3
    print(f"{col}: 离群点数={int(mask.sum())}, 最大|z|={z.abs().max():.4f}")
    if mask.any():
        out = df.loc[mask, [col, "species_name"]].copy()
        out["z"] = z[mask]
        print(out)

print("\n各类样本数：")
print(df["species_name"].value_counts())

# Iris 中的重复测量和花萼宽度离群点都保留，不删样本
df_clean = df.copy()
print("\n清洗后样本数：", len(df_clean))
print("清洗后各类样本数：")
print(df_clean["species_name"].value_counts())
