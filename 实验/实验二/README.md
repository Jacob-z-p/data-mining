# 实验二 朴素贝叶斯

## 实验步骤一：加载并观察 Iris 数据集

> 实验二使用 Iris（鸢尾花）数据集。先把数据加载进来，并看清它的结构。后面计算**先验概率**、**条件概率**和**做预测**，都建立在这份数据上。Iris 的 4 个特征都是连续值，因此后续自己实现时使用**高斯朴素贝叶斯**。

### 准备

在 `实验二` 下建立 `code` 目录，并新建 `01_load_iris.py`。

### 代码

```python
from sklearn.datasets import load_iris
import pandas as pd

data = load_iris()

print("属性或方法：", dir(data))
print("\n数据集简介：")
print(data.DESCR)

df = pd.DataFrame(data=data.data, columns=data.feature_names)
df["species"] = data.target
df["species_name"] = df["species"].map(
    {i: name for i, name in enumerate(data.target_names)}
)

print("\n前 5 行：")
print(df.head())
print("\n样本数、特征数：", data.data.shape)
print("类别名称：", data.target_names)
print("各类样本数：")
print(df["species_name"].value_counts())

print("\n各特征的均值和标准差：")
print(df[list(data.feature_names)].agg(["mean", "std"]))
```

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验二\code"
python .\01_load_iris.py
```

### 需要回答的问题

1. 一共有多少条样本、几个特征？
2. 四个特征分别叫什么？它们是连续值还是离散值？
3. 三个类别分别叫什么？每类各有多少条？
4. 标签 `species` 里的 `0、1、2` 分别对应哪一种花？

第 2 题决定后面的实现方式：特征是连续值，所以要用高斯朴素贝叶斯，不能按离散取值去数频率。

### 答案

1. 一共有 **150** 条样本，**4** 个特征。
2. 四个特征分别是 `sepal length (cm)`、`sepal width (cm)`、`petal length (cm)`、`petal width (cm)`。它们都是连续值（单位 cm）。
3. 三个类别分别是 `setosa`、`versicolor`、`virginica`，每类各有 **50** 条。
4. 标签 `species` 中：`0` 对应 `setosa`，`1` 对应 `versicolor`，`2` 对应 `virginica`。



## 实验步骤二：估计先验概率与各类高斯参数

> 从训练集估计**先验概率**，以及每个类别下各特征的**均值**和**方差**。这是高斯朴素贝叶斯的训练。后面预测时，先验和条件概率都从这些量算出来。

### 先验概率和后验概率

- **先验** $$P(Y=c)$$：还没看花瓣、花萼之前，样本属于类别 $$c$$ 的概率。Iris 三类各 50 条，所以

$$
P(Y=c)=\frac{50}{150}=\frac{1}{3}
$$

如果只按先验分类，三类一样大，分不出花的种类。

- **后验** $$P(Y=c \mid X=x)$$：已经看到这朵花的 4 个特征值之后，它属于类别 $$c$$ 的概率。分类看的是后验。

贝叶斯公式：

$$
P(Y=c \mid X=x)=\frac{P(X=x \mid Y=c)\,P(Y=c)}{P(X=x)}
$$

朴素贝叶斯假设：给定类别后，4 个特征条件独立，于是

$$
P(X=x \mid Y=c)=\prod_{i=1}^{4} P(X_i=x_i \mid Y=c)
$$

Iris 的特征是连续值，不能按“某个取值出现了几次”去数频率。高斯朴素贝叶斯假定：在类别 $$c$$ 下，特征 $$i$$ 服从正态分布。训练时记下每个类别、每个特征的均值 $$mu_{c,i}$$ 和方差 $$\sigma^2_{c,i}$$：

$$
\mu_{c,i}=\frac{1}{n_c}\sum_{x \in D_c} x_i
\qquad
\sigma^2_{c,i}=\frac{1}{n_c}\sum_{x \in D_c}(x_i-\mu_{c,i})^2
$$

方差用 ($$N_c$$) 做分母，和 sklearn 的 `GaussianNB` 一致。pandas 默认的 `std()` 分母是 $$n_c-1$$，核对时不要混用。

### 准备

新建 `code/02_train_nb.py`，完成三件事：

1. 读入 Iris，做成和第一步一样的 `df`
2. 实现 `prior_prob(labels)`，返回每个类别的先验
3. 实现 `class_gaussian_stats(df, feature_names, label_col)`，返回每个类别下每个特征的均值和方差

### 代码骨架

```python
from sklearn.datasets import load_iris
import pandas as pd


def prior_prob(labels):
    """返回 {类别: 先验概率}。"""
    # 统计每个类别出现次数，再除以总样本数
    ...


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
    ...


if __name__ == "__main__":
    data = load_iris()
    df = pd.DataFrame(data=data.data, columns=data.feature_names)
    df["species"] = data.target

    feature_names = list(data.feature_names)
    priors = prior_prob(df["species"])
    stats = class_gaussian_stats(df, feature_names, "species")

    print("先验概率：")
    print(priors)

    print("\n各类别下各特征的均值和方差：")
    for c, feat_stats in stats.items():
        print(f"\n类别 {c} ({data.target_names[c]}):")
        for feat, mv in feat_stats.items():
            print(f"  {feat}: mean={mv['mean']:.4f}, var={mv['var']:.4f}")
```

方差可以这样算：先取出该类该特征的所有值，算均值，再算 `((values - mean) ** 2).mean()`。NumPy / pandas 的 `.mean()` 默认除以 ($$N_c$$)。

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验二\code"
python .\02_train_nb.py
```

### 核对

先验三个类都应该是 `0.333...`。

`setosa` 的花瓣长度均值大约在 `1.46` 附近，方差很小；`virginica` 的花瓣长度均值大约在 `5.55` 附近。如果这两个数差得很远，说明按类别分开统计是对的。

### 需要回答的问题

1. 三个类别的先验分别是多少？只根据先验，能不能判断一朵花是哪一类？
2. 先验和后验差在哪里？分类时应该看哪一个？
3. 为什么这里要按类别分别算均值和方差，而不是对全部 150 条一起算？

### 答案

1. 三个类别的先验都是 $$1/3 \approx 0.3333$$。只根据先验不能判断一朵花是哪一类，因为三类一样大。
2. 先验是还没看到特征时，样本属于某类的概率 $$P(Y=c)$$；后验是已经看到这朵花的 4 个特征值之后，它属于某类的概率 $$P(Y=c \mid X=x)$$。分类时应看后验。
3. 高斯朴素贝叶斯假定：在每个类别下，各特征服从各自的正态分布。条件概率 $$P(X_i=x_i \mid Y=c)$$ 要用该类自己的均值和方差。若对全部 150 条一起算，就丢掉了“给定类别”这一条件，三类的分布会被混在一起。例如 `setosa` 的花瓣长度均值约为 `1.46`，`virginica` 约为 `5.55`，必须按类别分开统计才能区分。



## 实验步骤三：计算高斯密度、后验概率，并对单条样本预测

> 用步骤二得到的先验、均值和方差，计算高斯密度和后验概率，并对单条样本做预测。这是自己实现朴素贝叶斯的核心。

### 连续特征怎么算条件密度 (课本P142)

步骤二已经得到每个类别、每个特征的 $$\mu_{c,i}$$ 和 $$\sigma^2_{c,i}$$。预测时，把特征值代入高斯密度：

$$
p(x_i \mid Y=c)=\frac{1}{\sqrt{2\pi\sigma^2_{c,i}}}\exp\left(-\frac{(x_i-\mu_{c,i})^2}{2\sigma^2_{c,i}}\right)
$$

这是密度，不是“恰好等于某个离散值”的概率。比较类别时，用法和概率一样。

给定类别后，4 个特征条件独立，所以

$$
p(x \mid Y=c)=\prod_{i=1}^{4} p(x_i \mid Y=c)
$$

再乘上先验，得到未归一化的后验：

$$
\tilde{P}(Y=c \mid x)=P(Y=c)\prod_{i=1}^{4} p(x_i \mid Y=c)
$$

分母 $$P(x)$$ 对三类都一样，所以预测时直接选 $$\tilde{P}$$ 最大的类：

$$
\hat{y}=\arg\max_c \tilde{P}(Y=c \mid x)
$$

如果还要看后验概率，再归一化：

$$
P(Y=c \mid x)=\frac{\tilde{P}(Y=c \mid x)}{\sum_{c'}\tilde{P}(Y=c' \mid x)}
$$

4 个小于 1 的密度连乘，数值可能很小。Iris 只有 4 个特征，一般还能算；如果乘积变成 `0`，就改到对数空间：把乘法换成加法。

### 准备

新建 `code/03_predict_one.py`，实现 4 个函数：

1. `gaussian_pdf(x, mean, var)`：计算一个特征在某个类别下的密度
2. `class_score(x, class_id, priors, stats, feature_names)`：计算该类的 $$\tilde{P}(Y=c \mid x)$$
3. `predict_proba(x, priors, stats, feature_names)`：返回三类归一化后验
4. `predict(x, priors, stats, feature_names)`：返回后验最大的类别

`02_train_nb.py` 的文件名以数字开头，不能直接 `import`。用 `importlib.import_module("02_train_nb")` 加载。

### 代码骨架

```python
import importlib
import math
import pandas as pd
from sklearn.datasets import load_iris

train_mod = importlib.import_module("02_train_nb")
prior_prob = train_mod.prior_prob
class_gaussian_stats = train_mod.class_gaussian_stats


def gaussian_pdf(x, mean, var):
    """计算一维高斯密度。var 必须大于 0。"""
    ...


def class_score(x, class_id, priors, stats, feature_names):
    """返回先验 × 四个特征密度的乘积。x 是按 feature_names 排列的特征值。"""
    ...


def predict_proba(x, priors, stats, feature_names):
    """返回 {类别: 后验概率}。"""
    ...


def predict(x, priors, stats, feature_names):
    """返回后验最大的类别。"""
    ...


if __name__ == "__main__":
    data = load_iris()
    df = pd.DataFrame(data=data.data, columns=data.feature_names)
    df["species"] = data.target
    feature_names = list(data.feature_names)

    priors = prior_prob(df["species"])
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
```

实现时注意：

- `gaussian_pdf` 里用 `math.exp`、`math.sqrt`、`math.pi`
- `class_score` 从 `priors[class_id]` 开始乘，再依次乘 4 个密度
- `predict_proba` 先算出三类的 `class_score`，再除以三者之和
- `predict` 返回后验最大的那个类别编号

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验二\code"
python .\03_predict_one.py
```

### 核对

均值处的密度应和理论值一致，大约是 `2.321`。

三条样本的预测应分别是 `setosa`、`versicolor`、`virginica`，并且真实类别的后验应明显大于另外两类。第 0 条通常几乎就是 `1.0`。

### 需要回答的问题

1. 为什么连续特征要用高斯密度，而不能数“这个精确取值出现了几次”？
2. 预测时为什么可以不先算 $$P(x)$$，只比较三类的 $$\tilde{P}(Y=c \mid x)$$？
3. 第 0 条样本的三类后验分别是多少？它和只看先验的 $$1/3$$ 有什么不同？

### 答案

1. 连续特征可以取无穷多个值。某个精确取值（例如花瓣长度 `1.4`）在训练集里可能只出现很少几次，甚至一次都没有，按频率去数会得到 `0` 或不稳定的估计。高斯朴素贝叶斯改用该类该特征的均值和方差，把取值代入高斯密度，得到 $$p(x_i \mid Y=c)$$。
2. 贝叶斯公式里，分母 $$P(x)$$ 对三类都相同，不影响“哪一类后验最大”。因此预测时只需比较未归一化的 $$\tilde{P}(Y=c \mid x)=P(Y=c)\prod_i p(x_i \mid Y=c)$$。若还要看后验概率本身，再把三类的 $$\tilde{P}$$ 除以它们的和即可。
3. 第 0 条样本（特征 `[5.1, 3.5, 1.4, 0.2]`）的三类后验约为：`setosa` $$1.0$$，`versicolor` $$1.36\times 10^{-18}$$，`virginica` $$7.11\times 10^{-26}$$。只看先验时三类都是 $$1/3$$，分不出种类；看到这 4 个特征值之后，后验几乎全部集中在 `setosa`，因此可以判定这朵花属于 `setosa`。



## 实验步骤四：预测全部样本，并比较先验与后验的效果

> 用自己实现的分类器预测全部 150 条样本，统计准确率，并和“只看先验”的预测做对比。指导书要求对输入数据做预测，并且比较先验和后验的预测效果。

### 这一步在做什么

步骤三只验证了 3 条样本。现在对每一条都调用 `predict`，得到预测类别 $$\hat{y}$$，再和真实类别 $$y$$ 比较。

准确率：

$$
\mathrm{Accuracy}=\frac{\text{预测正确的样本数}}{\text{总样本数}}
$$

只看先验时，三类先验都是 $$1/3$$，分不出种类。可以固定猜其中一类，例如总是猜 `setosa`，准确率应接近 $$1/3$$。后验分类器应明显高于这个基线。

这里是在训练用过的同一批 150 条上评估，得到的是训练集准确率。它能说明分类器会不会用，但会偏乐观。后面若要更严格，再划分训练集和测试集。

### 准备

新建 `code/04_evaluate.py`，完成这些事：

1. 读入 Iris，用 `02_train_nb.py` 估计先验和各类高斯参数
2. 用 `03_predict_one.py` 的 `predict`，对 150 条逐条预测
3. 打印准确率、正确条数
4. 打印预测错误的样本：序号、真实类别、预测类别、4 个特征
5. 再做一个只看先验的基线：三类先验相同，固定预测为 `setosa`（类别 `0`），打印它的准确率

`03_predict_one.py` 同样要用 `importlib` 加载。

### 代码骨架

```python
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
    ...


if __name__ == "__main__":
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
```

`accuracy` 可以写成：正确条数除以总条数。

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验二\code"
python .\04_evaluate.py
```

### 核对

后验分类大约是 **144 / 150 = 0.96**。错分通常集中在 `versicolor` 和 `virginica` 之间，`setosa` 一般不会分错。

只看先验、固定猜 `setosa` 的准确率应是 **50 / 150 ≈ 0.333**。

### 需要回答的问题

1. 自己实现的高斯朴素贝叶斯，在 150 条上的准确率是多少？错了几条？
2. 错分样本主要发生在哪两类之间？为什么 `setosa` 不容易分错？
3. 只看先验和看后验，预测效果差在哪里？这说明分类时应该用哪一个？

### 答案

1. 准确率是 **0.96**，即 **144 / 150**，错了 **6** 条。
2. 6 条错分全部发生在 `versicolor` 和 `virginica` 之间：第 52、70、77 条真实是 `versicolor`，被预测成 `virginica`；第 106、119、133 条真实是 `virginica`，被预测成 `versicolor`。`setosa` 没有分错。原因是 `setosa` 的花瓣明显更短、更窄：花瓣长度均值约 `1.46`，花瓣宽度均值约 `0.25`；而 `versicolor` 分别约 `4.26` 和 `1.33`，`virginica` 分别约 `5.55` 和 `2.03`。后两类的花瓣尺寸更接近，边界附近的样本更容易互相分错。
3. 只看先验、固定猜 `setosa` 时，准确率只有 **50 / 150 ≈ 0.333**，因为三类先验都是 `1/3`，分不出种类。看后验时准确率升到 **0.96**，因为后验用上了这朵花的 4 个特征值。分类时应看后验。



## 实验步骤五：用 sklearn 的 GaussianNB 预测，并和自编结果对照

> 指导书第二项要求：熟悉 sklearn 中的朴素贝叶斯算法，用 sklearn 对输入数据做预测。这一步用 `GaussianNB` 完成同样的训练和预测，再和步骤四的自编结果对照。

### 这一步在做什么

sklearn 的 `GaussianNB` 做的事情和前面四步相同：

1. `fit`：从训练数据估计先验、各类均值和方差
2. `predict`：按后验最大的类给出预测
3. `predict_proba`：给出归一化后验

对应关系：

- `class_prior_`：各类先验 $$P(Y=c)$$
- `theta_`：各类各特征的均值 $$\mu_{c,i}$$
- `var_`：各类各特征的方差 $$\sigma^2_{c,i}$$

`GaussianNB` 默认带有 `var_smoothing=1e-9`，会给方差加上一个很小的稳定项：

$$
\epsilon = \texttt{var\_smoothing} \times \max_i \mathrm{Var}(X_i)
$$

因此 `var_` 会比步骤二自己算的方差略大一点点。Iris 上这个差别通常不会改变预测类别。

### 准备

新建 `code/05_sklearn_nb.py`，完成这些事：

1. 读入 Iris，取出特征矩阵 `X` 和标签 `y`
2. 创建 `GaussianNB()`，调用 `fit(X, y)`
3. 打印 `class_prior_`、`theta_`、`var_`
4. 对全部 150 条调用 `predict` 和 `score`，打印准确率和错分样本
5. 打印第 0 条样本的 `predict_proba`
6. 用步骤四同样的方式，再跑一遍自编分类器，比较两者的准确率、错分序号是否一致

### 代码骨架

```python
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

    df = pd.DataFrame(data=X, columns=feature_names)
    df["species"] = y
    priors = prior_prob(df["species"])
    stats = class_gaussian_stats(df, feature_names, "species")
    y_own = [predict(df.loc[i, feature_names].tolist(), priors, stats, feature_names)
             for i in range(len(df))]

    print("\n自编准确率:", accuracy(y.tolist(), y_own))
    print("两者预测是否完全一致:", list(y_sklearn) == y_own)
```

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验二\code"
python .\05_sklearn_nb.py
```

### 核对

- `class_prior_` 应接近 `[0.333, 0.333, 0.333]`
- `theta_` 应和步骤二打印的各类均值一致，例如 `setosa` 花瓣长度约 `1.462`
- `var_` 应和步骤二的方差几乎相同，只在小数点后很多位有 `var_smoothing` 带来的微小差别
- sklearn 准确率应约为 **0.96**，错分序号应仍是 `52、70、77、106、119、133`
- 第 0 条后验应几乎是 `[1, 0, 0]`
- 自编结果和 sklearn 的预测应完全一致，或最多因方差稳定项出现极少数差别

### 需要回答的问题

1. sklearn 的 `GaussianNB` 在 150 条上的准确率是多少？错分样本和自编结果是否相同？
2. `class_prior_`、`theta_`、`var_` 分别对应自己实现里的哪些量？
3. 为什么 `var_` 和自己算的方差会有极小差别？这个差别有没有改变本次预测？

### 答案

1. sklearn 的 `GaussianNB` 在 150 条上的准确率是 **0.96**，即 **144 / 150**，错了 **6** 条。错分序号仍是 `52、70、77、106、119、133`，和步骤四自编结果完全一致：`52、70、77` 真实是 `versicolor`，被预测成 `virginica`；`106、119、133` 真实是 `virginica`，被预测成 `versicolor`。两者 150 条预测完全相同。
2. `class_prior_` 对应自己实现里 `prior_prob` 得到的各类先验 $$P(Y=c)$$，三类都约为 `0.3333`。`theta_` 对应 `class_gaussian_stats` 里各类各特征的均值 $$\mu_{c,i}$$，例如 `setosa` 花瓣长度约为 `1.462`。`var_` 对应各类各特征的方差 $$\sigma^2_{c,i}$$。
3. `GaussianNB` 默认 `var_smoothing=1e-9`，会给每个方差加上稳定项 $$\epsilon=\texttt{var\_smoothing}\times\max_i\mathrm{Var}(X_i)$$，本次约为 `3.10\times 10^{-9}`。因此 `var_` 比步骤二自己算的方差大约大 `3.10\times 10^{-9}`。这个差别没有改变本次预测：自编分类器和 sklearn 的 150 条预测完全一致。



## 实验步骤六：划分训练集和测试集，再评估预测效果

> 步骤四、五都是在训练用过的同一批 150 条上评估，准确率会偏乐观。这一步把数据分成训练集和测试集：只用训练集估计先验、均值和方差，再对测试集做预测。这也对应思考题：数据集合变化以后，分类结果会不会发生变化。

### 这一步在做什么

把 150 条样本分成两部分：

- **训练集**：用来估计 $$P(Y=c)$$、$$\mu_{c,i}$$、$$\sigma^2_{c,i}$$
- **测试集**：训练时不看这些样本，只用来检查预测对不对

测试集准确率：

$$
\mathrm{Accuracy}_{\text{test}}=\frac{\text{测试集中预测正确的样本数}}{\text{测试集样本数}}
$$

划分时使用：

- `test_size=0.3`：大约 30% 做测试，即 45 条；其余 105 条做训练
- `stratify=y`：按类别分层抽样，训练集和测试集里三类比例仍接近各 $$1/3$$
- `random_state=42`：固定随机种子，每次运行划分结果相同

注意：先验、均值、方差只能从**训练集**估计。如果把测试集也拿去训练，测试准确率就失去意义。

训练集变了，均值和方差也会变，边界附近样本的预测可能跟着变。这就是“数据集合变化以后，分类结果可能变化”的原因。

### 准备

新建 `code/06_train_test_split.py`，完成这些事：

1. 读入 Iris，得到 `X`、`y`
2. 用 `train_test_split` 划分训练集和测试集
3. 打印训练集、测试集的样本数，以及各自三类的样本数
4. **只在训练集上**训练自编分类器，对测试集逐条预测，打印测试准确率和错分样本
5. 用 sklearn 的 `GaussianNB` 做同样的划分、训练和测试，比较两者测试集预测是否一致
6. 同时打印训练集准确率，和测试集准确率对照

### 代码骨架

```python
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
```

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验二\code"
python .\06_train_test_split.py
```

### 核对

- 训练集应为 **105** 条，测试集应为 **45** 条
- 分层抽样后，训练集三类各 **35** 条，测试集三类各 **15** 条
- 训练集准确率通常仍接近 `0.96` 到 `0.98`
- 在 `test_size=0.3`、`random_state=42`、`stratify=y` 时，测试集准确率大约是 **41 / 45 ≈ 0.911**
- 自编分类器和 sklearn 在测试集上的预测应完全一致，或几乎一致

测试集准确率不一定等于步骤四的 `0.96`。测试集更小，而且样本没有参加训练，数字变化是正常的。

### 需要回答的问题

1. 为什么不能把 150 条全部拿来训练，再在这 150 条上报告准确率？
2. 本次训练集准确率和测试集准确率分别是多少？两者为什么可能不同？
3. 如果换一个 `random_state`，或者增减训练集样本数，测试集上的预测会不会变化？这说明了什么？

### 答案

1. 如果 150 条全部用来训练，先验、均值和方差都是从这 150 条估出来的，再在同一批样本上算准确率，分类器已经“见过”这些花，这样得到的是训练集准确率，会偏乐观，不能说明模型对没见过的样本预测得怎么样。测试集必须在训练时不参与参数估计，测试准确率才有意义。
2. 本次训练集准确率是 **103 / 105 ≈ 0.981**，测试集准确率是 **41 / 45 ≈ 0.911**。自编分类器和 sklearn 的 `GaussianNB` 结果相同，测试集上 45 条预测完全一致。两者不同，是因为训练集准确率看的是参加过训练的 105 条，测试集准确率看的是训练时没见过的 45 条。测试集更小，而且边界附近的样本没有参加训练。本次 4 条错分仍发生在 `versicolor` 和 `virginica` 之间：测试集第 2、30、42 条真实是 `virginica`，被预测成 `versicolor`；第 39 条真实是 `versicolor`，被预测成 `virginica`。`setosa` 没有分错。
3. 会变化。本次固定 `test_size=0.3`、`stratify=y`、`random_state=42` 时，测试集准确率是 **41 / 45 ≈ 0.911**。把 `random_state` 改成 `0`、`1` 或 `7`，测试集准确率都变成 **44 / 45 ≈ 0.978**，错分样本也换成了另外一条。把 `test_size` 改成 `0.2`（训练集 120 条、测试集 30 条）时，测试集准确率是 **29 / 30 ≈ 0.967**；改成 `0.4`（训练集 90 条、测试集 60 条）时，测试集准确率是 **56 / 60 ≈ 0.933**。这说明训练集一变，估计出的先验、均值和方差也会变，边界附近样本的预测可能跟着变。数据集合变化以后，分类结果可能发生变化。



## 实验步骤七：画出 GaussianNB 在 Iris 上的分类结果

> 指导书给出了 GaussianNB 对鸢尾花数据的分类结果图。前几步已经能算出预测和准确率，这一步把分类区域画出来，直观看到三类是怎样被分开的。

### 这一步在做什么

完整分类器用了 4 个特征，决策边界在四维空间里，没法直接画在平面上。指导书的做法是每次只取 2 个特征：

1. 花萼长度、花萼宽度
2. 花瓣长度、花瓣宽度

对每一对特征：

1. 只用这两个特征训练 `GaussianNB`
2. 在平面上铺一层网格点
3. 对每个网格点预测类别，用不同底色表示分类区域
4. 再把 150 个真实样本点画上去，颜色表示真实类别

网格点 $$(x_1, x_2)$$ 的预测仍是后验最大的类：

$$
\hat{y}=\arg\max_c P(Y=c)\prod_{i=1}^{2} p(x_i \mid Y=c)
$$

如果某个样本点落在另一种颜色的区域里，说明只看这两个特征时，它被分错了。

只用花萼两个特征时，三类重叠更多，准确率会明显低于用 4 个特征。只用花瓣两个特征时，`setosa` 通常能完全分开，`versicolor` 和 `virginica` 仍可能在边界附近分错。

### 准备

新建 `code/07_plot_boundary.py`，并建立 `实验二/figures` 目录，用来保存图片。完成这些事：

1. 设置中文字体，避免标题和坐标轴变成方框
2. 写一个函数 `plot_boundary(X, y, xlabel, ylabel, title, save_path)`：训练、铺网格、预测、填色、画样本点、保存图片
3. 分别用花萼两个特征、花瓣两个特征各画一张图
4. 打印这两种二维分类器在 150 条上的准确率

网格可以用 `numpy.meshgrid`。底色用 `contourf`，样本点用 `scatter`。也可以用 sklearn 的 `DecisionBoundaryDisplay.from_estimator`。

Windows 上可先设置：

```python
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
```

### 代码骨架

```python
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
```

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验二\code"
python .\07_plot_boundary.py
```

运行后应生成：

- `实验二/figures/sepal_boundary.png`
- `实验二/figures/petal_boundary.png`

### 核对

- 两张图都应出现三种底色区域，以及 150 个样本点
- 花萼图里三类重叠更明显，准确率大约是 **0.78**（约错 33 条）
- 花瓣图里 `setosa` 通常单独聚在左下角，准确率大约是 **0.96**（约错 6 条）
- 花瓣图应和指导书中“花瓣长度 / 花瓣宽度”那张分类结果图大体相似

这里的准确率是二维分类器的结果，不要和步骤四用 4 个特征得到的 `0.96` 直接当成同一个模型。

### 需要回答的问题

1. 为什么不能直接把 4 个特征的分类边界画在一张平面图上？
2. 花萼图和花瓣图，哪一张分得更开？这说明哪两个特征更有区分能力？
3. 图上如果有样本点落在别的颜色区域里，说明了什么？

### 答案

1. 完整分类器用了 4 个特征，决策边界在四维空间里。平面图只有两个坐标轴，只能表示两个特征。要把四维边界画出来，必须先固定另外两个特征，或者像指导书那样每次只取 2 个特征重新训练。
2. 花瓣图分得更开。只用花萼两个特征时，准确率是 **117 / 150 = 0.78**，错了 **33** 条：`setosa` 错 1 条，`versicolor` 错 13 条，`virginica` 错 19 条，三类在图上重叠明显。只用花瓣两个特征时，准确率是 **144 / 150 = 0.96**，错了 **6** 条：`setosa` 全部正确，单独聚在左下角；`versicolor` 和 `virginica` 各错 3 条，错分仍发生在这两类的边界附近。这说明花瓣长度和花瓣宽度比花萼长度和花萼宽度更有区分能力。
3. 样本点的颜色表示真实类别，底色表示分类器根据这两个特征预测的类别。点落在另一种颜色的区域里，说明只看这两个特征时，这朵花被分错了。例如花萼图里，`setosa` 第 41 条落在 `versicolor` 区域；花瓣图里，`versicolor` 第 70、77、83 条被预测成 `virginica`，`virginica` 第 106、119、133 条被预测成 `versicolor`。



## 实验步骤八：用混淆矩阵和分类报告整理测试结果

> 前几步已经得到准确率。准确率只说明总共对了多少条，看不出每一类错到哪里。这一步用混淆矩阵和精确率、召回率、$$F_1$$，把测试结果写清楚，方便后面写实验报告。

### 这一步在做什么

混淆矩阵 $$C$$ 的第 $$i$$ 行、第 $$j$$ 列，表示真实类别是 $$i$$、却被预测成 $$j$$ 的样本数：

$$
C_{ij}=\#\{n \mid y_n=i,\ \hat{y}_n=j\}
$$

对角线上是分对的样本，对角线外是分错的样本。对 Iris 来说，若 $$C$$ 接近

$$
\begin{bmatrix}
50 & 0 & 0 \\
0 & 47 & 3 \\
0 & 3 & 47
\end{bmatrix}
$$

就说明 `setosa` 全部分对，错误只发生在 `versicolor` 和 `virginica` 之间。

对类别 $$c$$：

- $$TP_c$$：真实是 $$c$$，也预测成 $$c$$
- $$FP_c$$：真实不是 $$c$$，却预测成 $$c$$
- $$FN_c$$：真实是 $$c$$，却预测成别的类

精确率、召回率和 $$F_1$$：

$$
\mathrm{Precision}_c=\frac{TP_c}{TP_c+FP_c}
$$

$$
\mathrm{Recall}_c=\frac{TP_c}{TP_c+FN_c}
$$

$$
F_1=\frac{2\cdot\mathrm{Precision}_c\cdot\mathrm{Recall}_c}{\mathrm{Precision}_c+\mathrm{Recall}_c}
$$

精确率回答：预测成这一类的样本里，有多少是真的。召回率回答：这一类真实样本里，有多少被找回来了。

### 准备

新建 `code/08_confusion_matrix.py`，完成这些事：

1. 用 4 个特征、全部 150 条，按步骤四的方式得到自编分类器的预测
2. 打印混淆矩阵，以及 `classification_report`
3. 按步骤六的划分，在测试集 45 条上再做一遍同样的统计
4. 可选：用 `ConfusionMatrixDisplay` 把两张混淆矩阵图画出来，保存到 `figures`

`confusion_matrix` 默认行是真实类别，列是预测类别。打印时标上 `setosa`、`versicolor`、`virginica`。

### 代码骨架

```python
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
    print(confusion_matrix(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4))

    disp = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=target_names
    )
    disp.plot(cmap="Blues")
    plt.title(title)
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
```

`own_predict_all` 在“全部 150 条”这一段里，训练集和预测集是同一批样本。测试集那一段必须先 `fit` 训练集，再只对 `X_test` 预测。

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验二\code"
python .\08_confusion_matrix.py
```

运行后应生成：

- `实验二/figures/confusion_all.png`
- `实验二/figures/confusion_test.png`

### 核对

全部 150 条时，混淆矩阵应接近：

```text
[[50  0  0]
 [ 0 47  3]
 [ 0  3 47]]
```

`setosa` 的精确率、召回率、$$F_1$$ 都应为 `1.0000`。`versicolor` 和 `virginica` 大约都是 `0.9400`。总准确率仍是 `0.9600`。

测试集 45 条、`random_state=42` 时，混淆矩阵应接近：

```text
[[15  0  0]
 [ 0 14  1]
 [ 0  3 12]]
```

`setosa` 仍应全对。`virginica` 的召回率会低于 `versicolor`，因为有 3 条 `virginica` 被预测成了 `versicolor`。

### 需要回答的问题

1. 全部 150 条的混淆矩阵是什么？对角线外的数字说明错分发生在哪两类之间？
2. 为什么只看准确率 `0.96` 还不够，还要看混淆矩阵和每一类的精确率、召回率？
3. 测试集上 `versicolor` 和 `virginica` 的召回率分别是多少？哪一类更容易被漏分？

### 答案

1. 全部 150 条的混淆矩阵是

$$
\begin{bmatrix}
50 & 0 & 0 \\
0 & 47 & 3 \\
0 & 3 & 47
\end{bmatrix}
$$

行、列顺序都是 `setosa`、`versicolor`、`virginica`。对角线外只有两个 `3`：`versicolor` 有 3 条被预测成 `virginica`，`virginica` 有 3 条被预测成 `versicolor`。错分全部发生在这两类之间，`setosa` 的 50 条全部正确。

2. 准确率 `0.96` 只说明 150 条里对了 144 条，看不出错在哪一类，也看不出某一类是被漏掉了，还是被别的类误判进来。混淆矩阵能直接看到错误集中在 `versicolor` 和 `virginica` 之间。再看每一类：`setosa` 的精确率、召回率、$$F_1$$ 都是 `1.0000`；`versicolor` 和 `virginica` 都是 `0.9400`。总准确率高，并不等于每一类都分得一样好。

3. 测试集 45 条、`random_state=42` 时，`versicolor` 的召回率是 **0.9333**（15 条里找回 14 条），`virginica` 的召回率是 **0.8000**（15 条里找回 12 条）。`virginica` 更容易被漏分：有 3 条真实 `virginica` 被预测成了 `versicolor`，而 `versicolor` 只有 1 条被预测成 `virginica`。`setosa` 的召回率仍是 `1.0000`。测试集准确率是 **41 / 45 ≈ 0.9111**。



## 实验步骤九：改变训练集大小，观察分类结果是否变化

> 指导书思考题是：数据集合扩大以后，分类结果会不会发生变化？步骤六已经看到换划分会改变测试准确率。这一步把测试集固定住，只扩大训练集，看参数、准确率和具体样本的预测会不会变。

### 这一步在做什么

朴素贝叶斯的预测依赖训练集估计出来的量：

$$
\hat{y}=\arg\max_c P(Y=c)\prod_{i=1}^{4} p(x_i \mid Y=c)
$$

其中 $$P(Y=c)$$、$$\mu_{c,i}$$、$$\sigma^2_{c,i}$$ 都由训练集决定。训练集扩大以后：

1. 先验、均值、方差通常会变
2. 决策边界可能移动
3. 远离边界的样本往往仍预测成原来的类
4. 靠近边界的样本，预测类别可能改变

所以“分类结果会不会变”要分开看：不是每一朵花都会改判，但至少有一部分样本可能改判。

实验设计：

1. 先固定测试集：`test_size=0.3`、`stratify=y`、`random_state=42`，得到 45 条测试样本。后面始终用这 45 条，不再重划。
2. 剩下 105 条作为训练池。
3. 从训练池里分层抽取 $$n=30,60,90,105$$ 条，分别训练 `GaussianNB`。
4. 每次都在**同一份** 45 条测试集上预测，记录准确率。
5. 再盯住 4 条固定样本，看它们的预测有没有改判：
   - 第 0 条，真实 `setosa`
   - 第 50 条，真实 `versicolor`
   - 第 70 条，真实 `versicolor`，靠近 `virginica`
   - 第 100 条，真实 `virginica`

第 70 条在前面步骤里多次被分错，适合观察边界附近的变化。

### 准备

新建 `code/09_dataset_size.py`，完成这些事：

1. 划分并固定测试集、训练池
2. 对每个训练集大小 $$n$$：分层抽样、训练、打印先验、若干均值、测试准确率、4 条观察样本的预测
3. 打印：和上一个更小的 $$n$$ 相比，测试集上有多少条预测发生了变化
4. 可选：把“训练集大小 vs 测试准确率”画成折线图，保存到 `figures/dataset_size.png`

从训练池再抽样时，继续用 `stratify`，保证三类数量尽量均衡。`n=105` 时直接使用整个训练池。

### 代码骨架

```python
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
    print("观察样本真实类别:", [data.target_names[c] for c in y_watch])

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
        print("观察样本预测:", [data.target_names[c] for c in y_watch_pred])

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
```

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验二\code"
python .\09_dataset_size.py
```

### 核对

在上述固定划分下，常见结果是：

- 各档训练集三类数量均衡，先验都接近 $$1/3$$
- `setosa`、`virginica` 的花瓣长度均值会随 $$n$$ 变化
- $$n=30$$ 时，测试准确率大约是 **0.867**；$$n=60,90,105$$ 时大约是 **0.911**
- 第 0、50、100 条通常一直预测正确
- 第 70 条在 $$n=30$$ 时可能仍被预测成 `versicolor`，训练集扩大后可能改判为 `virginica`
- 从 $$n=30$$ 增到 $$n=60$$ 时，测试集上通常会有少量样本的预测发生改变

具体数字以你自己的运行结果为准。关键是比较：参数变了没有，边界样本的预测变了没有。

### 需要回答的问题

1. 训练集从 30 扩大到 105 以后，先验、均值、测试准确率有没有变化？
2. 4 条观察样本里，哪一条的预测发生了改变？为什么边界附近的样本更容易改判？
3. 数据集合扩大以后，分类结果会不会发生变化？请结合本次实验回答。

### 答案

1. 先验基本没有变化，均值和测试准确率有变化。四档训练集都按类别分层抽取，三类数量始终均衡：$$n=30$$ 时各类 10 条，$$n=60$$ 时各类 20 条，$$n=90$$ 时各类 30 条，$$n=105$$ 时各类 35 条。因此先验都接近 $$1/3 \approx 0.3333$$。均值随训练集扩大而改变：`setosa` 的花瓣长度均值依次是 `1.55`、`1.485`、`1.4833`、`1.4857`；`virginica` 的花瓣长度均值依次是 `5.67`、`5.605`、`5.6533`、`5.6314`。测试集固定为同一份 45 条。$$n=30$$ 时测试准确率是 **39 / 45 ≈ 0.8667**；$$n=60,90,105$$ 时都是 **41 / 45 ≈ 0.9111**。

2. 4 条观察样本里，第 **70** 条的预测发生了改变。它的真实类别是 `versicolor`，特征为 `[5.9, 3.2, 4.8, 1.8]`。$$n=30$$ 时仍预测成 `versicolor`；训练集扩大到 60、90、105 后，改判为 `virginica`。第 0、50、100 条始终预测正确，分别是 `setosa`、`versicolor`、`virginica`。第 70 条的花瓣长度 `4.8`、花瓣宽度 `1.8`，落在 `versicolor` 和 `virginica` 交界附近，两类后验比较接近。训练集扩大后，均值和方差会移动，决策边界跟着移动，后验最大的类就可能翻转。远离边界的样本，正确类的后验通常明显更大，参数小幅变化后仍会保持原来的预测。

3. 会发生变化，但不是每一条样本都会改判。本次先固定 45 条测试集，再把训练集从 30 扩大到 60，测试集上有 **2** 条预测改变：原来的第 127、138 条真实都是 `virginica`，$$n=30$$ 时被预测成 `versicolor`，扩大后改判为 `virginica`，测试准确率因此从 `0.8667` 升到 `0.9111`。继续扩大到 90 和 105，这 45 条测试预测没有再变。与此同时，观察样本第 70 条从 `versicolor` 改判为 `virginica`。原因是朴素贝叶斯的先验、均值和方差都由训练集估计，数据集合扩大以后这些量会变，分类边界可能移动。靠近边界的样本更容易改判，远离边界的样本往往仍预测成原来的类。所以数据集合扩大以后，分类结果可能发生变化。



## 实验步骤十：查阅文献，讨论朴素贝叶斯的应用场景

> 指导书要求查阅文献，讨论朴素贝叶斯算法的应用场景。前九步已经完成算法实现、预测、评估和思考题。这一步不再写新的分类程序，而是阅读教材和论文，整理朴素贝叶斯适合用在哪里、为什么适合、有什么限制。

### 这一步在做什么

朴素贝叶斯用贝叶斯公式，由先验和条件概率得到后验：

$$
P(Y=c \mid X=x)=\frac{P(Y=c)\prod_{i}P(X_i=x_i \mid Y=c)}{P(X=x)}
$$

它训练快、实现简单，对高维稀疏特征比较友好，所以文献里常见于文本分类、垃圾邮件过滤、情感分析和疾病预测。条件独立假设在真实数据里往往并不严格成立，特征强相关时效果可能下降。讨论应用场景时，要把“用在哪里”和“为什么能用、什么时候不好用”一起写清楚。

本实验的 Iris 分类属于连续特征上的高斯朴素贝叶斯。文献中的文本任务更多使用多项式朴素贝叶斯：把词频当作特征。两者都是朴素贝叶斯，只是条件概率的估计方式不同。

### 准备

阅读下面材料，至少精读其中 **4** 篇或 4 份资料，并做笔记。教材优先读自己课程用的《数据挖掘导论》中朴素贝叶斯相关章节。

建议阅读：

1. 课程教材：Tan、Steinbach、Kumar《数据挖掘导论》中贝叶斯分类、朴素贝叶斯分类器相关内容。
2. Vidhya K. A., Aghila G. A Survey of Naïve Bayes Machine Learning approach in Text Document Classification. arXiv:1003.1795, 2010.  
   https://arxiv.org/abs/1003.1795
3. Androutsopoulos I. et al. An evaluation of Naive Bayesian anti-spam filtering. arXiv:cs/0006013, 2000.  
   https://arxiv.org/abs/cs/0006013
4. Metsis V., Androutsopoulos I., Paliouras G. Spam Filtering with Naive Bayes — Which Naive Bayes? CEAS 2006.  
   https://www2.aueb.gr/users/ion/docs/ceas2006_paper.pdf
5. Langarizadeh M., Moghbeli F. Applying Naive Bayesian Networks to Disease Prediction: a Systematic Review. Acta Informatica Medica, 2016.  
   https://pmc.ncbi.nlm.nih.gov/articles/PMC5203736/
6. Wickramasinghe I., Kalutarage H. Naive Bayes: applications, variations and vulnerabilities: a review of literature with code snippets for implementation. Soft Computing, 2021.  
   https://doi.org/10.1007/s00500-020-05297-6

可在中国知网、Google Scholar、arXiv 继续检索，关键词例如：`朴素贝叶斯 应用`、`naive Bayes spam filtering`、`naive Bayes text classification`。

每份资料至少记下：

- 作者、年份、题目
- 应用场景
- 为什么选用朴素贝叶斯
- 作者指出的优点或限制
- 和本实验 Iris 分类有什么相同点、不同点

### 笔记骨架

把阅读笔记补到本节“答案”之前，可按下面格式写：

```markdown
### 阅读笔记

#### 资料 1
- 出处：
- 应用场景：
- 为什么用朴素贝叶斯：
- 优点或限制：
- 和本实验的关系：

#### 资料 2
- 出处：
- 应用场景：
- 为什么用朴素贝叶斯：
- 优点或限制：
- 和本实验的关系：
```

至少写 4 份资料的笔记。不要只抄摘要标题，要用自己的话概括。

### 阅读笔记

#### 资料 1
- 出处：Tan P.-N.、Steinbach M.、Kumar V.《数据挖掘导论》（中文完整版），第 5.3 节“贝叶斯分类器”，印刷页 139–150。
- 应用场景：教材把贝叶斯分类写成一般分类方法。例子包括：根据有房、婚姻状况和年收入预测贷款是否拖欠；按体长区分鳄鱼和美洲鳄；用贝叶斯信念网络根据锻炼、饮食、血压等变量推断是否患心脏病。
- 为什么用朴素贝叶斯：分类要比较各类后验 $$P(Y\mid X)$$。先验 $$P(Y)$$ 用各类训练记录所占比例估计。直接估计联合条件概率 $$P(X\mid Y)$$ 需要很大训练集，属性一多就很难估准。朴素贝叶斯假定给定类标号后各属性条件独立，于是 $$P(X\mid Y=y)=\prod_i P(X_i\mid Y=y)$$，每个属性的条件概率可以分开估计。
- 优点或限制：离散属性用类内频率估计条件概率；连续属性可以先离散化，也可以假定类条件分布为高斯，用该类的样本均值和方差代入密度公式。密度在某一点上的概率为 0，但比较类别时仍可把密度当作条件概率来用。某个属性组合在训练集中没出现时，类条件概率会变成 0，整类后验也会变成 0，教材用 $$m$$ 估计 $$P(x_i\mid y_j)=(n_c+mp)/(n+m)$$ 处理。三个特点是：对孤立噪声较稳健，预测时可忽略缺失属性；对无关属性较稳健；给定类别后仍相关的属性会破坏独立假设，可能把同一份证据重复计入。属性相关时，教材建议改用允许属性之间有依赖关系的贝叶斯信念网络。
- 和本实验的关系：本实验的 Iris 分类对应教材里“连续属性用高斯分布估计条件概率”这一条。训练时按类别估计每个特征的均值和方差，预测时把 4 个特征值代入高斯密度再连乘。相同点是都用先验乘条件概率得到后验，并选后验最大的类。不同点是教材贷款例子同时有离散属性和连续属性，本实验 4 个特征全是连续值；教材还专门讨论了相关属性会降低朴素贝叶斯性能，而 Iris 的花瓣长度和花瓣宽度本身高度相关。

#### 资料 2
- 出处：Vidhya K. A.、Aghila G. A Survey of Naïve Bayes Machine Learning approach in Text Document Classification. arXiv:1003.1795, 2010. https://arxiv.org/abs/1003.1795
- 应用场景：文本文档分类，具体任务包括把文档分到预定义类别、电子邮件过滤，以及医学文本相关分类。文中还提到 Reuters21578、20 Newsgroups、WebKB、LingSpam 等常用语料。
- 为什么用朴素贝叶斯：文档由词或短语组成，特征维数很高。直接估计整篇文档的条件概率 $$P(d\mid c)$$ 不现实。朴素贝叶斯假定给定类别后各属性相互独立，每个属性的参数可以单独学习，属性很多时训练仍然简单。文本里常见两种事件模型：多元伯努利模型只看某个词是否出现；多项式模型把文档看成词袋，用词频。连续属性则改用各类下的高斯分布，估计均值和标准差。
- 优点或限制：作者认为朴素贝叶斯实现简单，在大规模文本数据上即使独立假设并不严格成立，也常常能得到较好准确率。独立假设在真实文本里通常不成立，因为词与词会共现。小数据集上效果不够稳定。类别训练样本很少时，传统多项式朴素贝叶斯容易变差，需要归一化等改进。作者还总结：和特征选择、SVM、决策树等方法结合后，准确率往往还能再提高；大数据集上多项式模型通常比多元伯努利模型更合适。
- 和本实验的关系：相同点是都用贝叶斯公式，由先验和条件概率得到后验，再选后验最大的类。不同点是文本任务的特征是高维、稀疏的词出现或词频，条件概率按频率估计；本实验只有 4 个连续特征，条件概率用高斯密度。本实验样本量只有 150 条，更接近作者所说的小数据情形，准确率主要靠花瓣特征把三类分开，并不依赖高维词特征。

#### 资料 3
- 出处：Androutsopoulos I.、Koutsias J.、Chandrinos K. V.、Paliouras G.、Spyropoulos C. D. An evaluation of Naive Bayesian anti-spam filtering. arXiv:cs/0006013, 2000. https://arxiv.org/abs/cs/0006013
- 应用场景：垃圾邮件过滤。作者把垃圾邮件和 Linguist 邮件列表中的正常邮件混合，做成公开语料 Ling-Spam，共 2893 封，其中垃圾邮件约占 16.6%。任务是根据邮件正文中的词，判断一封信是垃圾邮件还是正常邮件。
- 为什么用朴素贝叶斯：手工规则需要按用户来信不断维护，垃圾邮件用词也会随时间变化，因此希望分类器能从已标注邮件里自动学习。每封邮件表示成词是否出现的二元向量，用互信息选出区分能力强的词。直接估计整封邮件的条件概率会遇到数据稀疏，朴素贝叶斯假定给定类别后各个词属性条件独立，先验和条件概率都可以用训练集中的相对频率估计。
- 优点或限制：在 Ling-Spam 上，过滤器的垃圾邮件精确率和召回率都很高，词形还原通常有帮助。作者同时指出，误拦一封正常邮件通常比漏过一封垃圾邮件更严重。若把误拦正常邮件的代价设成漏过垃圾邮件的 999 倍，并直接删除被拦截邮件，代价敏感评估显示这个过滤器还不够安全，需要额外保护措施，例如把可疑邮件退回并要求重发。属性数加得太多、互信息较低的词被选进来以后，效果反而会下降。训练集变大时，低代价设定下效果会改善，但高代价设定下结果并不稳定。
- 和本实验的关系：相同点是都先从训练数据估计先验和条件概率，再按后验做分类，并且都观察到训练数据变化后分类结果可能变化。不同点是垃圾邮件过滤的特征是高维二元词属性，本实验是 4 维连续测量值；垃圾邮件任务里两类错误代价不对称，本实验用准确率、混淆矩阵评估，三类错误代价按相同方式计算。本实验第 0 条样本后验几乎为 1，远离边界；垃圾邮件过滤更关心阈值和误拦代价，不能只看准确率。

#### 资料 4
- 出处：Metsis V.、Androutsopoulos I.、Paliouras G. Spam Filtering with Naive Bayes — Which Naive Bayes? CEAS 2006. https://www2.aueb.gr/users/ion/docs/ceas2006_paper.pdf
- 应用场景：个性化垃圾邮件过滤。作者用 6 个 Enron-Spam 数据集，每个数据集对应一位用户的正常邮件，再混入新收集的垃圾邮件，并按时间顺序增量训练和测试。
- 为什么用朴素贝叶斯：商业和开源反垃圾邮件系统里，朴素贝叶斯很常见。原因是实现简单、训练和分类的计算量随特征数近似线性增长，准确率又常常接近更复杂的学习算法。邮件被表示成词属性向量后，先验用各类邮件比例估计，条件概率则按具体的朴素贝叶斯版本来估。
- 优点或限制：作者比较了五种版本：多元伯努利、多项式词频、多项式布尔属性、多元高斯、Flexible Bayes。高斯版本假定每个属性在每一类里服从正态分布，适合实值属性，例如按邮件长度归一化后的词频。问题是词频往往并不服从正态分布；归一化词频又都是非负数，均值接近 0、方差较大时，高斯密度会把一部分概率质量放到负值一侧。实验里，多项式布尔属性版本和 Flexible Bayes 总体最好；多元伯努利往往最弱。属性从 500 增到 3000，效果提升很小。增量学习曲线并不单调上升，因为垃圾邮件比例、主题和对抗手段会随时间变化。作者因此强调：同样叫朴素贝叶斯，事件模型和属性取值方式不同，结果也会不同。
- 和本实验的关系：本实验使用的高斯朴素贝叶斯，对应文中的多元高斯版本：每个特征在每一类下用一个正态分布描述。相同点是都估计各类均值和方差，再把条件密度连乘。不同点是本实验的花萼、花瓣尺寸是真正的连续测量值，用高斯分布比把词频硬套成高斯更自然；文本过滤则要先决定用布尔、词频还是归一化词频。本实验步骤九看到训练集扩大后边界样本可能改判，这篇论文的增量实验也说明，数据随时间增加后，过滤结果会波动。

#### 资料 5
- 出处：Langarizadeh M.、Moghbeli F. Applying Naive Bayesian Networks to Disease Prediction: a Systematic Review. Acta Informatica Medica, 2016, 24(5): 364–369. https://pmc.ncbi.nlm.nih.gov/articles/PMC5203736/
- 应用场景：疾病预测。综述纳入 2005–2015 年 PubMed 上的 23 项研究、合计 53725 名患者，病种包括脑部疾病、乳腺癌、前列腺癌、哮喘加重、冠心病等。具体任务例如：根据临床和检查属性预测是否患病、评估乳腺癌风险、判断儿童轻微头部外伤是否需要做 CT。
- 为什么用朴素贝叶斯：临床上要把验前概率和新观察到的症状、检查结果结合起来，得到验后概率。朴素贝叶斯网络结构简单，只有一个类结点和若干属性结点，给定类别后假定各属性条件独立，因而容易估计后验，也便于做成辅助医生决策的预测模型。
- 优点或限制：作者报告，在多数纳入研究中，朴素贝叶斯的准确率、灵敏度、特异度或 AUC 具有竞争力，不少研究准确率高于 75%。他们也承认条件独立假设并不现实，但模型表现仍然可用。预测效果依赖所选属性；属性定义不同，结果会差很多。这篇综述只检索了 PubMed，部分文献拿不到全文，结论需要谨慎看待，不能理解成朴素贝叶斯在所有疾病预测任务上都优于其他算法。
- 和本实验的关系：相同点是都根据一组属性估计后验，再给出类别。不同点是疾病预测的属性常常是症状、化验值和病史，类别是患病或未患病，并且直接服务临床决策；本实验的属性是花的尺寸，类别是三种鸢尾花。教材里的心脏病贝叶斯信念网络允许属性之间有依赖，这篇综述讨论的则是属性条件独立的朴素贝叶斯网络。本实验特征少、样本干净；临床数据往往有缺失、噪声和相关属性，更需要处理教材提到的零概率、缺失值和相关属性问题。

### 需要回答的问题

1. 文献中朴素贝叶斯最常见的三类应用场景是什么？各举一个具体任务。
2. 为什么垃圾邮件过滤、文本分类经常使用朴素贝叶斯？这和条件独立假设、高维特征有什么关系？
3. 朴素贝叶斯不适合什么情况？如果特征和本实验一样是连续值，和文本词频特征相比，建模时有什么不同？
4. 结合本实验和文献，用一段话讨论：朴素贝叶斯适合解决什么样的分类问题？

### 答案

1. 文献里最常见的三类应用是文本分类、垃圾邮件过滤和疾病预测。文本分类的具体任务是把文档分到预定义主题，例如 Vidhya 和 Aghila 综述中的 20 Newsgroups、Reuters21578 新闻分类。垃圾邮件过滤的具体任务是根据邮件正文判断一封信是垃圾邮件还是正常邮件，例如 Androutsopoulos 等人在 Ling-Spam 上的过滤实验，以及 Metsis 等人在 Enron-Spam 上的个性化过滤实验。疾病预测的具体任务是根据症状、检查和病史估计患病概率，例如 Langarizadeh 和 Moghbeli 综述中的乳腺癌风险预测、脑部疾病预测，以及教材用贝叶斯信念网络推断心脏病。

2. 垃圾邮件过滤和文本分类经常使用朴素贝叶斯，因为邮件和文档可以表示成很高维的词特征：每个词是否出现，或出现了多少次。若直接估计整篇文档的联合条件概率，可能的词组合太多，训练集再大也不够。条件独立假设把 $$P(X\mid Y=c)$$ 拆成各个词条件概率的乘积，每个词的参数可以单独按频率估计，训练代价随特征数近似线性增长。实现简单，也便于新邮件到来后增量更新。独立假设在文本里通常并不严格成立，词会共现；但分类只需要后验最大的类选对，许多实验里朴素贝叶斯仍然有效。高维特征还带来稀疏问题：某个词在某一类里可能从未出现，所以实际系统通常要做平滑，并先用互信息或信息增益选出一部分词。Androutsopoulos 等人的实验还说明，属性加得过多、区分能力弱的词被选进来以后，效果会下降。

3. 朴素贝叶斯在这些情况下容易不好用：给定类别后属性仍然明显相关，同一份证据会被重复计算，教材用“属性 A、B 在一类中完全相关、在另一类中独立”说明这时可能分错；连续属性明显偏离正态分布，却仍被套进高斯密度；训练样本很少，频率或均值方差估计不稳；类别训练样本极少，零概率又没有做平滑；任务对概率校准或错误代价很敏感，例如误删正常邮件的代价远高于漏过垃圾邮件。特征和本实验一样是连续值时，建模方式和文本词频不同。Iris 的花萼、花瓣尺寸是实数测量值，本实验假定每个特征在每一类下服从正态分布，训练时估计该类该特征的均值和方差，预测时计算高斯密度 $$p(x_i\mid Y=c)$$。文本词频是计数或比例，更常见的做法是多项式朴素贝叶斯，按词在该类中出现的次数估计 $$P(w_t\mid c)$$，并用拉普拉斯平滑避免零概率；也可以先把词频改成“是否出现”的布尔值。Metsis 等人指出，把归一化词频直接交给高斯朴素贝叶斯并不理想，因为词频分布往往偏斜，而且取值不为负。连续测量值更接近高斯假设时，本实验这种做法更合适；高维词特征则更适合按频率或布尔属性建模。

4. 朴素贝叶斯适合类别事先给定、能够从训练数据估计先验和类条件概率的分类问题，尤其适合特征维数高、需要快速训练和预测的任务，例如文本分类和垃圾邮件过滤；也适合像本实验这样特征为连续测量值、类内分布可以近似成高斯的问题。本实验在 Iris 上用 4 个连续特征得到约 0.96 的准确率，说明只要类条件分布能够分开，简单的高斯朴素贝叶斯就能工作。文献同时说明它的适用边界：独立假设被明显破坏、属性强相关、连续分布明显非高斯、样本很少或错误代价严重不对称时，需要平滑、特征选择、改用其他分布，或者换用能刻画属性依赖的模型。因此，朴素贝叶斯适合“属性可以分开估计条件概率、分类主要关心后验最大类”的问题，用之前要先看特征类型和属性之间的关系。
