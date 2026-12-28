from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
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

# 随机森林分类器
rf = RandomForestClassifier(n_estimators=100, random_state=42, oob_score=True)
rf.fit(X_train, y_train)

print("树的棵数:", len(rf.estimators_))
print("max_features:", rf.max_features)
print("bootstrap:", rf.bootstrap)
print("袋外分数:", round(float(rf.oob_score_), 4))

depths = [tree.get_depth() for tree in rf.estimators_]
leaves = [tree.get_n_leaves() for tree in rf.estimators_]
print("树深 最小/平均/最大:", min(depths), round(float(np.mean(depths)), 2), max(depths))
print("叶结点数 最小/平均/最大:", min(leaves), round(float(np.mean(leaves)), 2), max(leaves))

print("\n前 5 棵树的根结点：")
for i, tree in enumerate(rf.estimators_[:5]):
    feature = feature_names[tree.tree_.feature[0]]
    threshold = round(float(tree.tree_.threshold[0]), 4)
    print(f"  树 {i}: {feature} <= {threshold}, 树深 {tree.get_depth()}")

print("\n特征重要性：")
for name, importance in zip(feature_names, rf.feature_importances_):
    print(f"  {name}: {importance:.4f}")

print("\n训练集准确率:", round(rf.score(X_train, y_train), 4))
print("训练集正确条数:", int((rf.predict(X_train) == y_train).sum()), "/", len(y_train))
print("测试集准确率:", round(rf.score(X_test, y_test), 4))
print("测试集正确条数:", int((rf.predict(X_test) == y_test).sum()), "/", len(y_test))

print("\n测试集错分样本：")
y_test_pred = rf.predict(X_test)
for i, (true_label, pred_label) in enumerate(zip(y_test, y_test_pred)):
    if true_label != pred_label:
        proba = np.round(rf.predict_proba(X_test[i:i + 1])[0], 4)
        print(
            i,
            "真实:", target_names[true_label],
            "预测:", target_names[pred_label],
            "特征:", X_test[i].tolist(),
            "概率:", proba.tolist(),
        )

print("\n测试集第 1 条真实类别:", target_names[y_test[0]])
print("测试集第 1 条预测类别:", target_names[rf.predict(X_test[:1])[0]])
print("测试集第 1 条各类概率:", np.round(rf.predict_proba(X_test[:1])[0], 4))

votes = [int(tree.predict(X_test[:1])[0]) for tree in rf.estimators_]
print("测试集第 1 条 100 棵树的投票数:", np.bincount(votes, minlength=3).tolist())
