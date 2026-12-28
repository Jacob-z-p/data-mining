import importlib
import math
import pandas as pd
from sklearn.datasets import load_iris

train_mod = importlib.import_module("02_train_nb")
prior_prob = train_mod.prior_prob
class_gaussian_stats = train_mod.class_gaussian_stats


def gaussian_pdf(x, mean, var):
    """计算一维高斯密度。var 必须大于 0。"""
    if var <= 0:
        raise ValueError("var 必须大于 0")
    coef = 1.0 / math.sqrt(2 * math.pi * var)
    exponent = -((x - mean) ** 2) / (2 * var)
    return coef * math.exp(exponent)


def class_score(x, class_id, priors, stats, feature_names):
    """返回 "先验*四个特征密度" 的乘积, 也可以等效于后验概率。x 是按 feature_names 排列的特征值。"""
    score = priors[class_id]    # 先验概率
    for i, feat in enumerate(feature_names):
        mean = stats[class_id][feat]["mean"]
        var = stats[class_id][feat]["var"]
        score *= gaussian_pdf(x[i], mean, var)
    return score


def predict_proba(x, priors, stats, feature_names):
    """返回 {类别: 后验概率}。"""
    scores = {
        class_id: class_score(x, class_id, priors, stats, feature_names)
        for class_id in priors
    }
    total = sum(scores.values())
    return {class_id: score / total for class_id, score in scores.items()}  # 归一化处理


def predict(x, priors, stats, feature_names):
    """返回后验最大的类别。"""
    proba = predict_proba(x, priors, stats, feature_names)
    return max(proba, key=proba.get)


if __name__ == "__main__":
    # 加载并整理Iris数据集
    data = load_iris()
    df = pd.DataFrame(data=data.data, columns=data.feature_names)
    df["species"] = data.target
    feature_names = list(data.feature_names)

    priors = prior_prob(df["species"])  # 先验概率p(Y=y)
    stats = class_gaussian_stats(df, feature_names, "species")

    # 先核对：特征值等于均值时，密度应等于 1 / sqrt(2 * pi * var)
    mean = stats[0]["petal length (cm)"]["mean"]
    var = stats[0]["petal length (cm)"]["var"]
    print("setosa 花瓣长度在均值处的密度:", gaussian_pdf(mean, mean, var))
    print("理论值:", 1.0 / math.sqrt(2 * math.pi * var))

    samples = [
        ("第 0 条，真实类别 setosa", df.loc[0, feature_names].tolist(), 0),
        ("第 50 条，真实类别 versicolor", df.loc[50, feature_names].tolist(), 1),
        ("第 100 条，真实类别 virginica", df.loc[100, feature_names].tolist(), 2),
    ]

    for title, x, true_label in samples:
        proba = predict_proba(x, priors, stats, feature_names)
        pred = predict(x, priors, stats, feature_names)
        print(f"\n{title}")
        print("特征:", x)
        print("后验:", {str(data.target_names[c]): round(p, 6) for c, p in proba.items()})
        print("预测:", data.target_names[pred], "真实:", data.target_names[true_label])
