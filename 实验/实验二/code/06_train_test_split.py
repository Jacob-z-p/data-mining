import importlib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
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

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print("训练集样本数:", len(y_train), "测试集样本数:", len(y_test))
    print("训练集各类样本数:", pd.Series(y_train).value_counts().sort_index().to_dict())
    print("测试集各类样本数:", pd.Series(y_test).value_counts().sort_index().to_dict())

    # 自编分类器：只用训练集估计参数
    df_train = pd.DataFrame(data=X_train, columns=feature_names)
    df_train["species"] = y_train
    priors = prior_prob(df_train["species"])
    stats = class_gaussian_stats(df_train, feature_names, "species")

    y_train_own = [
        predict(list(x), priors, stats, feature_names) for x in X_train
    ]
    y_test_own = [
        predict(list(x), priors, stats, feature_names) for x in X_test
    ]
    print("\n自编训练集准确率:", accuracy(y_train.tolist(), y_train_own))
    print("自编测试集准确率:", accuracy(y_test.tolist(), y_test_own))

    print("\n自编测试集错分样本：")
    for i, (t, p) in enumerate(zip(y_test, y_test_own)):
        if t != p:
            print(
                i,
                "真实:", data.target_names[t],
                "预测:", data.target_names[p],
                "特征:", X_test[i].tolist(),
            )

    # sklearn 对照：同样只用训练集 fit
    clf = GaussianNB()
    clf.fit(X_train, y_train)
    y_test_sklearn = clf.predict(X_test)
    print("\nsklearn 训练集准确率:", clf.score(X_train, y_train))
    print("sklearn 测试集准确率:", clf.score(X_test, y_test))
    print("测试集上两者预测是否完全一致:", list(y_test_sklearn) == y_test_own)
