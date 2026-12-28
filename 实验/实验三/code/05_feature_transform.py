from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import numpy as np
import pandas as pd

data = load_iris()
X = data.data
y = data.target
feature_names = list(data.feature_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("训练集原始特征统计：")
print(pd.DataFrame(X_train, columns=feature_names).agg(["min", "max", "mean"]))

std_scaler = StandardScaler()
X_train_std = std_scaler.fit_transform(X_train)
X_test_std = std_scaler.transform(X_test)

print("\nStandardScaler 的 mean_:", np.round(std_scaler.mean_, 4))
print("StandardScaler 的 scale_:", np.round(std_scaler.scale_, 4))
print("标准化后训练集均值:", np.round(X_train_std.mean(axis=0), 6))
print("标准化后训练集标准差:", np.round(X_train_std.std(axis=0), 6))
print("标准化后测试集均值:", np.round(X_test_std.mean(axis=0), 4))
print("训练集第 1 条原始特征:", X_train[0])
print("训练集第 1 条标准化后:", np.round(X_train_std[0], 4))

mm_scaler = MinMaxScaler()
X_train_mm = mm_scaler.fit_transform(X_train)
X_test_mm = mm_scaler.transform(X_test)

print("\nMinMaxScaler 的 data_min_:", np.round(mm_scaler.data_min_, 4))
print("MinMaxScaler 的 data_max_:", np.round(mm_scaler.data_max_, 4))
print("归一化后训练集最小值:", np.round(X_train_mm.min(axis=0), 4))
print("归一化后训练集最大值:", np.round(X_train_mm.max(axis=0), 4))
print("归一化后测试集最小值:", np.round(X_test_mm.min(axis=0), 4))
print("归一化后测试集最大值:", np.round(X_test_mm.max(axis=0), 4))
print("测试集是否出现 [0, 1] 之外的值:", bool(((X_test_mm < 0) | (X_test_mm > 1)).any()))


def compare_tree_models(X_tr, X_te, tag):
    tree = DecisionTreeClassifier(random_state=42)
    forest = RandomForestClassifier(n_estimators=100, random_state=42)
    tree.fit(X_tr, y_train)
    forest.fit(X_tr, y_train)
    print(f"\n{tag}")
    print("决策树测试准确率:", round(tree.score(X_te, y_test), 4))
    print("随机森林测试准确率:", round(forest.score(X_te, y_test), 4))
    return tree.predict(X_te), forest.predict(X_te)


pred_tree_raw, pred_forest_raw = compare_tree_models(X_train, X_test, "原始特征")
pred_tree_std, pred_forest_std = compare_tree_models(X_train_std, X_test_std, "标准化特征")
pred_tree_mm, pred_forest_mm = compare_tree_models(X_train_mm, X_test_mm, "归一化特征")

print("\n决策树：标准化后预测是否与原始特征一致:", np.array_equal(pred_tree_raw, pred_tree_std))
print("决策树：归一化后预测是否与原始特征一致:", np.array_equal(pred_tree_raw, pred_tree_mm))
print("随机森林：标准化后预测是否与原始特征一致:", np.array_equal(pred_forest_raw, pred_forest_std))
print("随机森林：归一化后预测是否与原始特征一致:", np.array_equal(pred_forest_raw, pred_forest_mm))
