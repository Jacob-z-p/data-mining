from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def train_models(X_train, y_train):
    tree = DecisionTreeClassifier(random_state=42)
    forest = RandomForestClassifier(n_estimators=100, random_state=42)
    tree.fit(X_train, y_train)
    forest.fit(X_train, y_train)
    return tree, forest


def show_result(title, y_true, y_pred, target_names, save_path):
    print(f"\n{title}")
    print("混淆矩阵（行=真实类别，列=预测类别）：")
    print(confusion_matrix(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4))

    # from_predictions 会直接画出混淆矩阵，cmap 在这里传入即可
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=target_names, cmap="Blues"
    )
    disp.ax_.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    data = load_iris()
    X = data.data
    y = data.target
    target_names = list(data.target_names)
    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)

    # 与步骤四相同的划分，两个模型共用同一份训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    tree, forest = train_models(X_train, y_train)
    y_tree = tree.predict(X_test)
    y_forest = forest.predict(X_test)

    tree_train = tree.score(X_train, y_train)
    tree_test = tree.score(X_test, y_test)
    forest_train = forest.score(X_train, y_train)
    forest_test = forest.score(X_test, y_test)

    print("决策树训练集准确率:", round(tree_train, 4), "测试集准确率:", round(tree_test, 4))
    print("决策树差距 Δ:", round(tree_train - tree_test, 4))
    print("随机森林训练集准确率:", round(forest_train, 4), "测试集准确率:", round(forest_test, 4))
    print("随机森林差距 Δ:", round(forest_train - forest_test, 4))

    show_result(
        "测试集：单棵决策树",
        y_test,
        y_tree,
        target_names,
        fig_dir / "confusion_tree.png",
    )
    show_result(
        "测试集：随机森林",
        y_test,
        y_forest,
        target_names,
        fig_dir / "confusion_forest.png",
    )

    print("两个模型预测是否完全一致:", np.array_equal(y_tree, y_forest))
    print("两个模型都分错的测试序号:", np.where((y_tree != y_test) & (y_forest != y_test))[0].tolist())
    print("只有决策树分错的测试序号:", np.where((y_tree != y_test) & (y_forest == y_test))[0].tolist())
    print("只有随机森林分错的测试序号:", np.where((y_tree == y_test) & (y_forest != y_test))[0].tolist())

    tree_scores = []
    forest_scores = []
    forest_better = tree_better = tie = 0
    for split_state in range(30):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.3, random_state=split_state, stratify=y
        )
        tree_i, forest_i = train_models(X_tr, y_tr)
        tree_score = tree_i.score(X_te, y_te)
        forest_score = forest_i.score(X_te, y_te)
        tree_scores.append(tree_score)
        forest_scores.append(forest_score)
        if forest_score > tree_score:
            forest_better += 1
        elif tree_score > forest_score:
            tree_better += 1
        else:
            tie += 1

    print("\nrandom_state=0..29 的平均测试准确率:")
    print("决策树:", round(float(np.mean(tree_scores)), 4))
    print("随机森林:", round(float(np.mean(forest_scores)), 4))
    print("随机森林更高的次数:", forest_better)
    print("决策树更高的次数:", tree_better)
    print("两者相同的次数:", tie)
