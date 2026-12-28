import importlib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.naive_bayes import GaussianNB

train_mod = importlib.import_module("02_train_nb")
pred_mod = importlib.import_module("03_predict_one")
eval_mod = importlib.import_module("04_evaluate")

prior_prob = train_mod.prior_prob
class_gaussian_stats = train_mod.class_gaussian_stats
predict = pred_mod.predict
accuracy = eval_mod.accuracy


if __name__ == "__main__":
    # 加载并整理Iris数据集
    data = load_iris()
    X = data.data
    y = data.target
    feature_names = list(data.feature_names)

    clf = GaussianNB()
    clf.fit(X, y)

    print("sklearn 先验 class_prior_:", clf.class_prior_)
    print("sklearn 均值 theta_:\n", clf.theta_)
    print("sklearn 方差 var_:\n", clf.var_)
    print("sklearn 方差稳定项 epsilon_:", clf.epsilon_)

    y_sklearn = clf.predict(X)
    print("\nsklearn 准确率:", clf.score(X, y))
    print("sklearn 第 0 条后验:", clf.predict_proba(X[:1]))

    print("\nsklearn 预测错误的样本：")
    for i, (t, p) in enumerate(zip(y, y_sklearn)):
        if t != p:
            print(
                i,
                "真实:", data.target_names[t],
                "预测:", data.target_names[p],
            )

    # 自制贝叶斯预测
    df = pd.DataFrame(data=X, columns=feature_names)
    df["species"] = y
    priors = prior_prob(df["species"])
    stats = class_gaussian_stats(df, feature_names, "species")
    y_own = [predict(df.loc[i, feature_names].tolist(), priors, stats, feature_names)
             for i in range(len(df))]

    print("\n自编准确率:", accuracy(y.tolist(), y_own))
    print("两者预测是否完全一致:", list(y_sklearn) == y_own)
