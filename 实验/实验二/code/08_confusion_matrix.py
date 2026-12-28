import importlib
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

train_mod = importlib.import_module("02_train_nb")
pred_mod = importlib.import_module("03_predict_one")

prior_prob = train_mod.prior_prob
class_gaussian_stats = train_mod.class_gaussian_stats
predict = pred_mod.predict

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def own_predict_all(X, y, feature_names):
    """只用传入的样本估计参数，再对同一批样本预测。"""
    df = pd.DataFrame(data=X, columns=feature_names)
    df["species"] = y
    priors = prior_prob(df["species"])
    stats = class_gaussian_stats(df, feature_names, "species")
    return [predict(list(x), priors, stats, feature_names) for x in X]


def show_result(title, y_true, y_pred, target_names, save_path):
    print(f"\n{title}")
    print("混淆矩阵（行=真实类别，列=预测类别）：")
    cm = confusion_matrix(y_true, y_pred)
    print(pd.DataFrame(cm, index=target_names, columns=target_names))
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
    feature_names = list(data.feature_names)
    target_names = list(data.target_names)
    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)

    y_pred_all = own_predict_all(X, y, feature_names)
    show_result(
        "全部 150 条：自编高斯朴素贝叶斯",
        y,
        y_pred_all,
        target_names,
        fig_dir / "confusion_all.png",
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    clf = GaussianNB()
    clf.fit(X_train, y_train)
    y_pred_test = clf.predict(X_test)
    show_result(
        "测试集 45 条：GaussianNB",
        y_test,
        y_pred_test,
        target_names,
        fig_dir / "confusion_test.png",
    )
