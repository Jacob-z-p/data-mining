import importlib

entropy_mod = importlib.import_module("02_entropy")
information_gain = entropy_mod.information_gain

def candidate_thresholds(feature_values):
    values = sorted(set(feature_values)) # 对 feature_values 去重排序
    thresholds = []
    for i in range(len(values) - 1):
        mid = (values[i] + values[i + 1]) / 2
        thresholds.append(mid)
    return thresholds

def best_split_for_feature(feature_values, labels):
    best_threshold = None # 最好阈值
    best_gain = -1.0 # 最大增益
    candidate_threshold = candidate_thresholds(feature_values)  # 候选阈值

    for threshold in candidate_threshold:
        gain = information_gain(feature_values, labels, threshold) # 根据阈值 threshold 计算信息增益

        # 更新最大信息增益和最好阈值
        if gain > best_gain:
            best_gain = gain
            best_threshold = threshold

    if best_threshold is None:
        return None, 0.0
    # print("(", best_threshold, ", ", best_gain, ")")
    return best_threshold, best_gain

def best_split(df, feature_names, label_col):
    labels = df[label_col]

    best_feature = None
    best_threshold = None
    best_gain = -1.0

    for feature_name in feature_names:
        # print(feature_name, ": ")
        # 拿到特征 feature_name 的最好阈值和信息增益
        threshold, gain = best_split_for_feature(df[feature_name], labels)
        # 更新最好阈值、信息增益和特征
        if gain > best_gain:
            best_gain = gain
            best_threshold = threshold
            best_feature = feature_name

    if best_feature is None:
        return None, None, 0.0
    return best_feature, best_threshold, best_gain


if __name__ == "__main__":
    import pandas as pd
    from sklearn.datasets import load_iris

    data = load_iris()
    df = pd.DataFrame(data=data.data, columns=data.feature_names)
    df["species"] = data.target

    feature_names = list(data.feature_names)
    print(best_split(df, feature_names, "species"))