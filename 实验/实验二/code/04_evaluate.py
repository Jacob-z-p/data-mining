import importlib
import pandas as pd
from sklearn.datasets import load_iris

train_mod = importlib.import_module("02_train_nb")
pred_mod = importlib.import_module("03_predict_one")

prior_prob = train_mod.prior_prob
class_gaussian_stats = train_mod.class_gaussian_stats
predict = pred_mod.predict


def accuracy(y_true, y_pred):
    """返回预测正确的比例。"""
    if len(y_true) == 0:
        raise ValueError("y_true 不能为空")
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    return correct / len(y_true)


if __name__ == "__main__":
    # 加载并整理Iris数据集
    data = load_iris()
    df = pd.DataFrame(data=data.data, columns=data.feature_names)
    df["species"] = data.target
    feature_names = list(data.feature_names)

    priors = prior_prob(df["species"])
    stats = class_gaussian_stats(df, feature_names, "species")

    y_true = df["species"].tolist()
    y_pred = []
    for i in range(len(df)):
        x = df.loc[i, feature_names].tolist()
        y_pred.append(predict(x, priors, stats, feature_names))

    print("后验分类准确率:", accuracy(y_true, y_pred))
    print("正确条数:", sum(t == p for t, p in zip(y_true, y_pred)), "/", len(y_true))

    print("\n预测错误的样本：")
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        if t != p:
            print(
                i,
                "真实:", data.target_names[t],
                "预测:", data.target_names[p],
                "特征:", df.loc[i, feature_names].tolist(),
            )

    # 只看先验：三类一样大，固定猜 setosa
    y_prior = [0] * len(y_true)
    print("\n只看先验、固定猜 setosa 的准确率:", accuracy(y_true, y_prior))
