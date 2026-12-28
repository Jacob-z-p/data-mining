from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


if __name__ == "__main__":
    data = load_iris()
    X = data.data
    y = data.target

    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    watch_idx = [0, 50, 70, 100]
    X_watch = X[watch_idx]
    y_watch = y[watch_idx]
    print("观察样本真实类别:", [str(data.target_names[c]) for c in y_watch])

    sizes = [30, 60, 90, 105]
    test_accs = []
    prev_pred = None

    for n in sizes:
        if n == len(y_pool):
            X_train, y_train = X_pool, y_pool
        else:
            X_train, _, y_train, _ = train_test_split(
                X_pool, y_pool, train_size=n, random_state=42, stratify=y_pool
            )

        clf = GaussianNB()
        clf.fit(X_train, y_train)
        y_test_pred = clf.predict(X_test)
        y_watch_pred = clf.predict(X_watch)
        acc = clf.score(X_test, y_test)
        test_accs.append(acc)

        print(f"\n训练集大小 n={n}")
        print("各类样本数:", np.bincount(y_train).tolist())
        print("先验:", np.round(clf.class_prior_, 4).tolist())
        print("setosa 花瓣长度均值:", round(float(clf.theta_[0, 2]), 4))
        print("virginica 花瓣长度均值:", round(float(clf.theta_[2, 2]), 4))
        print("测试集准确率:", round(acc, 4))
        print("观察样本预测:", [str(data.target_names[c]) for c in y_watch_pred])

        if prev_pred is not None:
            changed = int((y_test_pred != prev_pred).sum())
            print("与上一档相比，测试集预测改变条数:", changed)
        prev_pred = y_test_pred

    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(sizes, test_accs, marker="o")
    plt.xlabel("训练集大小")
    plt.ylabel("测试集准确率")
    plt.title("训练集扩大后，测试集准确率的变化")
    plt.tight_layout()
    plt.savefig(fig_dir / "dataset_size.png", dpi=150)
    plt.close()
