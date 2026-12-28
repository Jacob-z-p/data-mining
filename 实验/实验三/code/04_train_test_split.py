from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import pandas as pd

data = load_iris()
X = data.data
y = data.target
target_names = list(data.target_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("训练集样本数:", len(y_train), "测试集样本数:", len(y_test))
print("训练集各类样本数:", pd.Series(y_train).value_counts().sort_index().to_dict())
print("测试集各类样本数:", pd.Series(y_test).value_counts().sort_index().to_dict())
print(
    "训练集各类比例:",
    pd.Series(y_train).value_counts(normalize=True).sort_index().round(4).to_dict(),
)
print(
    "测试集各类比例:",
    pd.Series(y_test).value_counts(normalize=True).sort_index().round(4).to_dict(),
)

train_keys = {tuple(row) + (int(label),) for row, label in zip(X_train, y_train)}
test_keys = {tuple(row) + (int(label),) for row, label in zip(X_test, y_test)}
print("训练集与测试集相同记录数:", len(train_keys & test_keys))

print("\n不分层时的划分：")
_, _, y_train_raw, y_test_raw = train_test_split(
    X, y, test_size=0.3, random_state=42
)
print("训练集各类样本数:", pd.Series(y_train_raw).value_counts().sort_index().to_dict())
print("测试集各类样本数:", pd.Series(y_test_raw).value_counts().sort_index().to_dict())

print("\n类别编号对应：")
for i, name in enumerate(target_names):
    print(f"  {i}: {name}")
