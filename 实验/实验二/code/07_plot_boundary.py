from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.naive_bayes import GaussianNB

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def plot_boundary(X, y, xlabel, ylabel, title, save_path):
    """用两个特征训练 GaussianNB，画出分类区域和样本点。"""
    clf = GaussianNB()
    clf.fit(X, y)

    x_min, x_max = X[:, 0].min() - 0.3, X[:, 0].max() + 0.3
    y_min, y_max = X[:, 1].min() - 0.3, X[:, 1].max() + 0.3
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = clf.predict(grid).reshape(xx.shape)

    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, zz, alpha=0.3, levels=[-0.5, 0.5, 1.5, 2.5])
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(handles=scatter.legend_elements()[0], labels=["setosa", "versicolor", "virginica"])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    print(title, "准确率:", clf.score(X, y))
    y_pred = clf.predict(X)
    print("  正确条数:", int((y_pred == y).sum()), "/", len(y))
    print("  错分条数:", int((y_pred != y).sum()))


if __name__ == "__main__":
    data = load_iris()
    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)

    plot_boundary(
        data.data[:, [0, 1]],
        data.target,
        "花萼长度",
        "花萼宽度",
        "GaussianNB：花萼长度 vs 花萼宽度",
        fig_dir / "sepal_boundary.png",
    )
    plot_boundary(
        data.data[:, [2, 3]],
        data.target,
        "花瓣长度",
        "花瓣宽度",
        "GaussianNB：花瓣长度 vs 花瓣宽度",
        fig_dir / "petal_boundary.png",
    )
