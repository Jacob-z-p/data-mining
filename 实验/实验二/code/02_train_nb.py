from sklearn.datasets import load_iris
import pandas as pd


def prior_prob(labels):
    """返回 {类别: 先验概率}。"""
    n = len(labels)
    counts = labels.value_counts()
    return {int(c): float(counts[c] / n) for c in sorted(counts.index)}


def class_gaussian_stats(df, feature_names, label_col):
    """
    返回嵌套字典：
    {
        类别: {
            特征名: {"mean": 均值, "var": 方差}
        }
    }
    方差分母用该类样本数 n_c，不要用 n_c - 1。
    """
    stats = {}  # 字典
    label_cols = sorted(df[label_col].unique()) # 存放所有标签
    for c in label_cols:    # 遍历标签
        class_df = df[df[label_col] == c]   # 取出所有标签为c的数据集.这是pandas类型的专属语法--pandas 的布尔索引
        stats[int(c)] = {}
        for feat in feature_names:
            values = class_df[feat] # 取出对应特征feature_names的列
            mean = float(values.mean()) # 取均值
            var = float(((values - mean) ** 2).mean())  # 取方差
            stats[int(c)][feat] = {"mean": mean, "var": var}
    return stats


if __name__ == "__main__":
    data = load_iris()
    df = pd.DataFrame(data=data.data, columns=data.feature_names)   # 整理好的iris数据集
    df["species"] = data.target # 存放标签

    feature_names = list(data.feature_names)
    priors = prior_prob(df["species"])
    stats = class_gaussian_stats(df, feature_names, "species")

    print("先验概率：")
    print(priors)

    print("\n各类别下各特征的均值和方差：")
    for c, feat_stats in stats.items(): # 遍历标签
        print(f"\n类别 {c} ({data.target_names[c]}):")
        for feat, mv in feat_stats.items(): # 遍历特征
            print(f"  {feat}: mean={mv['mean']:.4f}, var={mv['var']:.4f}")  # 每个特征的均值和方差
