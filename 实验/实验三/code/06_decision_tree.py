from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
import numpy as np

# 加载并整理Iris数据集
data = load_iris()
X = data.data
y = data.target
feature_names = list(data.feature_names)
target_names = list(data.target_names)

# 分层划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 决策树分类器
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# 根节点
root_feature = feature_names[clf.tree_.feature[0]]
print("根结点划分特征:", root_feature)
print("根结点划分阈值:", round(float(clf.tree_.threshold[0]), 4))
print("根结点基尼:", round(float(clf.tree_.impurity[0]), 4))
print("树深:", clf.get_depth())
print("叶结点数:", clf.get_n_leaves())

print("\n决策树结构：")
print(export_text(clf, feature_names=feature_names))

print("特征重要性：")
for name, importance in zip(feature_names, clf.feature_importances_):
    print(f"  {name}: {importance:.4f}")

print("\n训练集准确率:", round(clf.score(X_train, y_train), 4))
print("训练集正确条数:", int((clf.predict(X_train) == y_train).sum()), "/", len(y_train))
print("测试集准确率:", round(clf.score(X_test, y_test), 4))
print("测试集正确条数:", int((clf.predict(X_test) == y_test).sum()), "/", len(y_test))

print("\n测试集错分样本：")
y_test_pred = clf.predict(X_test)
for i, (true_label, pred_label) in enumerate(zip(y_test, y_test_pred)):
    if true_label != pred_label:
        print(
            i,
            "真实:", target_names[true_label],
            "预测:", target_names[pred_label],
            "特征:", X_test[i].tolist(),
        )

print("\n测试集第 1 条真实类别:", target_names[y_test[0]])
print("测试集第 1 条预测类别:", target_names[clf.predict(X_test[:1])[0]])
print("测试集第 1 条各类概率:", np.round(clf.predict_proba(X_test[:1])[0], 4))
