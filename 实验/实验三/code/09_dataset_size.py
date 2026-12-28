from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


if __name__ == "__main__":
    data = load_iris()
    X = data.data
    y = data.target
    feature_names = list(data.feature_names)
    target_names = list(data.target_names)

    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    watch_idx = [0, 50, 70, 100]
    X_watch = X[watch_idx]
    y_watch = y[watch_idx]
    print("观察样本真实类别:", [target_names[c] for c in y_watch])

    sizes = [30, 60, 90, 105]
    tree_accs = []
    forest_accs = []
    prev_tree_pred = None
    prev_forest_pred = None

    for n in sizes:
        if n == len(y_pool):
            X_train, y_train = X_pool, y_pool
        else:
            X_train, _, y_train, _ = train_test_split(
                X_pool, y_pool, train_size=n, random_state=42, stratify=y_pool
            )

        tree = DecisionTreeClassifier(random_state=42)
        forest = RandomForestClassifier(n_estimators=100, random_state=42)
        tree.fit(X_train, y_train)
        forest.fit(X_train, y_train)

        tree_pred = tree.predict(X_test)
        forest_pred = forest.predict(X_test)
        tree_acc = tree.score(X_test, y_test)
        forest_acc = forest.score(X_test, y_test)
        tree_accs.append(tree_acc)
        forest_accs.append(forest_acc)

        root_feature = feature_names[tree.tree_.feature[0]]
        print(f"\n训练集大小 n={n}")
        print("各类样本数:", np.bincount(y_train).tolist())
        print(
            "决策树根结点:",
            root_feature,
            "阈值",
            round(float(tree.tree_.threshold[0]), 4),
            "树深",
            tree.get_depth(),
        )
        print("决策树测试准确率:", round(tree_acc, 4))
        print("随机森林测试准确率:", round(forest_acc, 4))
        print("决策树观察样本预测:", [target_names[c] for c in tree.predict(X_watch)])
        print("随机森林观察样本预测:", [target_names[c] for c in forest.predict(X_watch)])

        if prev_tree_pred is not None:
            print("与上一档相比，决策树测试集预测改变条数:", int((tree_pred != prev_tree_pred).sum()))
            print("与上一档相比，随机森林测试集预测改变条数:", int((forest_pred != prev_forest_pred).sum()))
        prev_tree_pred = tree_pred
        prev_forest_pred = forest_pred

    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(sizes, tree_accs, marker="o", label="决策树")
    plt.plot(sizes, forest_accs, marker="s", label="随机森林")
    plt.xlabel("训练集大小")
    plt.ylabel("测试集准确率")
    plt.title("训练集扩大后，测试集准确率的变化")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "dataset_size.png", dpi=150)
    plt.close()
