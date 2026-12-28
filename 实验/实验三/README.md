# 实验三 分类器集成

## 实验步骤一：加载并观察 Iris 数据集

> 实验三使用 Iris（鸢尾花）数据集，和实验一、实验二保持一致。先把数据加载进来，并看清它的结构。后面的**特征选择**、**数据清洗**、**划分训练集和测试集**、**训练随机森林**，以及和单棵决策树的比较，都建立在这份数据上。随机森林本质上是许多决策树的集合，因此本实验的基础分类器选用决策树。

### 准备

在 `实验三` 下建立 `code` 目录，并新建 `01_load_iris.py`。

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

print("\n缺失值个数：")
print(df.isnull().sum())
```

最后多打印了缺失值，是为后面的数据清洗做准备：先确认这份数据有没有空值。

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验三\code"
python .\01_load_iris.py
```

### 需要回答的问题

1. 一共有多少条样本、几个特征？
2. 四个特征分别叫什么？它们是连续值还是离散值？
3. 三个类别分别叫什么？每类各有多少条？
4. 标签 `species` 里的 `0、1、2` 分别对应哪一种花？
5. 这份数据有没有缺失值？这对后面的数据清洗意味着什么？

第 2 题决定后面的特征处理方式：四个特征都是连续测量值，决策树和随机森林可以直接按阈值划分，不必先做独热编码。第 5 题决定清洗时要不要填补缺失值。

### 答案

1. 一共有 **150** 条样本，**4** 个特征。
2. 四个特征分别是 `sepal length (cm)`、`sepal width (cm)`、`petal length (cm)`、`petal width (cm)`。它们都是连续值（单位 cm）。
3. 三个类别分别是 `setosa`、`versicolor`、`virginica`，每类各有 **50** 条。三类一样大，因此若按类别比例估计先验，有

$$
P(Y=c)=\frac{50}{150}=\frac{1}{3}
$$

4. 标签 `species` 中：`0` 对应 `setosa`，`1` 对应 `versicolor`，`2` 对应 `virginica`。
5. 四个特征和标签列的缺失值个数都是 **0**。这份数据已经完整，后面清洗时主要检查有没有重复样本、异常值和类别是否均衡，不必做缺失值填补。



## 实验步骤二：特征选择

> 指导书第二步是**特征选择**。步骤一已经确认 Iris 有 4 个连续特征。这一步要判断：这 4 个特征对分类的贡献是否一样大，哪些更值得保留。后面训练决策树和随机森林时，还会再看到模型自己给出的特征重要性，可以和这一步的排序对照。

### 这一步在做什么

特征选择是从原有属性里挑出一个子集，去掉对分类帮助不大的特征。教材里常见三类方法：

- **过滤方法**：先按特征和类别的相关程度打分，再决定留哪些。打分不依赖后面用哪一个分类器。
- **包装方法**：把分类器当作黑盒，用分类效果来评价特征子集。
- **嵌入方法**：特征选择发生在训练过程中。决策树每次选当前最好的划分特征，随机森林还会在结点上随机抽取候选特征，都属于这一类。

本步先用过滤方法给 4 个特征排序。后面建立模型时，决策树和随机森林还会再做一次嵌入式选择。

Iris 只有 4 个特征，维度不高。本步的目的是看清哪些特征更能区分三类花，并得到一个排序。主实验后面比较随机森林和单棵决策树时，仍使用全部 4 个特征，避免过早丢掉花萼信息。`SelectKBest` 选出的 2 个最强特征，留给后面解释结果时对照。

严格评估时，特征选择应只在训练集上拟合，避免测试集信息提前进入选择过程。本步是在观察数据、给特征排序，先在全部 150 条上计算。后面划分训练集和测试集之后，如果还要按分数筛特征，再改成只看训练集。

### 三种打分

**1. 各类均值。** 如果某个特征在三类上的均值差得很开，它就更有区分能力。例如花瓣长度：
$$
\bar{x}_{c}=\frac{1}{n_c}\sum_{x \in D_c} x
$$

**2. 方差分析 F 值。** `f_classif` 比较类间差异和类内差异。特征 $$j$$ 的 F 值越大，说明不同类别在这个特征上分得越开：
$$
F_j=\frac{\sum_{c=1}^{C} n_c(\bar{x}_{c,j}-\bar{x}_j)^2/(C-1)}{\sum_{c=1}^{C}\sum_{x \in D_c}(x_j-\bar{x}_{c,j})^2/(N-C)}
$$

其中 $$C=3$$，$$N=150$$，$$n_c=50$$。

**3. 互信息。** 互信息衡量特征和类别之间的统计依赖，线性和非线性关系都能反映：
$$
I(X_j;Y)=\sum_{x}\sum_{y}p(x,y)\log\frac{p(x,y)}{p(x)p(y)}
$$

`mutual_info_classif` 对连续特征会做近邻估计，结果受随机性影响。计算时固定 `random_state=42`，方便核对。

另外可以看特征之间的 Pearson 相关系数：

$$
r_{jk}=\frac{\sum_{i=1}^{N}(x_{ij}-\bar{x}_j)(x_{ik}-\bar{x}_k)}{\sqrt{\sum_{i=1}^{N}(x_{ij}-\bar{x}_j)^2}\sqrt{\sum_{i=1}^{N}(x_{ik}-\bar{x}_k)^2}}
$$

如果两个特征高度相关，它们携带的信息有重叠。随机森林每次只随机看一部分特征，这种重叠不一定有害；单棵决策树则可能在相关特征之间换来换去。

### 准备

新建 `code/02_feature_selection.py`，完成这些事：

1. 读入 Iris，做成和第一步一样的 `df`
2. 按类别打印 4 个特征的均值
3. 打印 4 个特征之间的相关系数
4. 用 `f_classif` 和 `mutual_info_classif` 给 4 个特征打分
5. 用 `SelectKBest(f_classif, k=2)` 选出得分最高的 2 个特征

### 代码

```python
from sklearn.datasets import load_iris
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import pandas as pd

data = load_iris()
feature_names = list(data.feature_names)

df = pd.DataFrame(data=data.data, columns=feature_names)
df["species"] = data.target
df["species_name"] = df["species"].map(
    {i: name for i, name in enumerate(data.target_names)}
)

print("各类别下各特征的均值：")
print(df.groupby("species_name")[feature_names].mean())

print("\n四个特征之间的相关系数：")
print(df[feature_names].corr())

X = data.data
y = data.target

f_scores, p_values = f_classif(X, y)
print("\n方差分析 F 值：")
for name, score, p_value in zip(feature_names, f_scores, p_values):
    print(f"  {name}: F={score:.4f}, p={p_value:.6e}")

mi_scores = mutual_info_classif(X, y, random_state=42)
print("\n互信息：")
for name, score in zip(feature_names, mi_scores):
    print(f"  {name}: MI={score:.4f}")

selector = SelectKBest(score_func=f_classif, k=2)
selector.fit(X, y)
selected = [
    name for name, keep in zip(feature_names, selector.get_support()) if keep
]
print("\nSelectKBest 选出的 2 个特征：", selected)
```

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验三\code"
python .\02_feature_selection.py
```

### 核对

各类均值应接近：

- `setosa`：花瓣长度约 `1.462`，花瓣宽度约 `0.246`
- `versicolor`：花瓣长度约 `4.260`，花瓣宽度约 `1.326`
- `virginica`：花瓣长度约 `5.552`，花瓣宽度约 `2.026`

花萼宽度三类均值比较接近，大约在 `2.77` 到 `3.43` 之间。

F 值从大到小应是：花瓣长度、花瓣宽度、花萼长度、花萼宽度。花瓣长度的 F 值大约是 `1180`，花萼宽度大约是 `49`。

互信息在 `random_state=42` 时应接近：花瓣长度 `0.99`，花瓣宽度 `0.99`，花萼长度 `0.51`，花萼宽度 `0.30`。

`SelectKBest(..., k=2)` 应选出 `petal length (cm)` 和 `petal width (cm)`。

花瓣长度和花瓣宽度的相关系数应接近 `0.96`，说明这两个最强特征彼此也很相关。

### 需要回答的问题

1. 按 F 值和互信息，4 个特征从强到弱应怎样排序？
2. 为什么花瓣长度、花瓣宽度比花萼长度、花萼宽度更能区分三类花？请结合各类均值说明。
3. `SelectKBest` 选出了哪两个特征？后面比较随机森林和决策树时，为什么仍建议先用全部 4 个特征？
4. 过滤方法和嵌入方法有什么不同？决策树、随机森林属于哪一类？

### 答案

1. 两种打分的排序相同：`petal length (cm)`、`petal width (cm)`、`sepal length (cm)`、`sepal width (cm)`。F 值大约是 `1180.16`、`960.01`、`119.26`、`49.16`。`random_state=42` 时，互信息大约是 `0.9926`、`0.9856`、`0.5114`、`0.2994`。
2. 花瓣两个特征在三类上的均值差得更开。花瓣长度均值大约是 `1.462`、`4.260`、`5.552`，花瓣宽度大约是 `0.246`、`1.326`、`2.026`。花萼宽度三类均值大约是 `3.428`、`2.770`、`2.974`，重叠更多。类间差得开、类内又相对集中，F 值和互信息就会更高。
3. 选出的是 `petal length (cm)` 和 `petal width (cm)`。Iris 只有 4 个特征，丢掉花萼后维度已经很低，但花萼长度的 F 值仍明显高于花萼宽度，对分类还有贡献。本实验的重点是比较随机森林和单棵决策树，主实验先保留全部 4 个特征，更稳妥。选出的两个花瓣特征用来解释：为什么后面模型也会更依赖花瓣。
4. 过滤方法在训练分类器之前，只根据特征和类别的关系打分，本步的 F 值和互信息属于这一类。嵌入方法把特征选择放进训练过程。决策树每次挑选当前最优划分特征，随机森林还在结点上随机抽取候选特征，都属于嵌入方法。



## 实验步骤三：数据清洗

> 指导书第三步是**数据清洗**。步骤一已经看到这份数据没有缺失值。这一步继续检查重复样本、非法取值、离群点和类别是否均衡，再决定哪些记录要改、哪些要留。后面划分训练集和测试集、训练决策树和随机森林，都使用清洗后的数据。

### 这一步在做什么

数据清洗是发现并处理低质量数据。教材里常见的问题包括：遗漏值、噪声、离群点、不一致的值和重复数据。处理之前要先检测，再决定纠正、删除，还是保留。

清洗时按下面顺序检查：

1. **缺失值**：有没有空值。步骤一已经打印过，这里再确认一次。
2. **取值是否合法**：花萼、花瓣长度和宽度应大于 0；类别只能是 `0、1、2`。
3. **重复样本**：4 个特征和类别都相同的记录。
4. **离群点**：某个特征上明显偏离大多数样本的取值。
5. **类别是否均衡**：三类样本数是否接近。

Iris 是测量数据。两条花的尺寸完全相同，并不自动等于“同一条记录被复制了一次”。花萼宽度偏大或偏小，也可能是真实测量值。所以本步先把问题找出来，再判断要不要删。决策树和随机森林对个别极端值相对不敏感，后面建模时这一点还会用到。

### 离群点怎么判定

本步用两种常见规则。

**1. IQR 规则。** 先算四分位数 $$Q_1$$、$$Q_3$$ 和四分位距
$$
\mathrm{IQR}=Q_3-Q_1
$$

若某个取值满足

$$
x<Q_1-1.5\cdot\mathrm{IQR}
\quad\text{或}\quad
x>Q_3+1.5\cdot\mathrm{IQR}
$$

就把它记为 IQR 离群点。

**2. z 分数规则。** 先算该特征的均值 $$\mu$$ 和标准差 $$\sigma$$：
$$
z=\frac{x-\mu}{\sigma}
$$

若 $$\lvert z\rvert>3$$，就把它记为 z 分数离群点。这里的 $$\sigma$$ 用 **pandas** 默认的样本标准差，分母是 $$N-1$$。

两种规则都只是筛查工具。被标出来的样本要再看它的类别和具体数值，不能一律删除。

### 准备

新建 `code/03_data_cleaning.py`，完成这些事：

1. 读入 Iris，做成和前两步一样的 `df`
2. 打印缺失值、数据类型、各特征最小值，以及类别取值
3. 找出 4 个特征和类别都相同的重复样本
4. 按 IQR 规则和 z 分数规则检查 4 个特征的离群点
5. 打印各类样本数
6. 根据检查结果决定是否删除样本，并打印清洗后的样本数

### 代码

```python
from sklearn.datasets import load_iris
import pandas as pd

data = load_iris()
feature_names = list(data.feature_names)

df = pd.DataFrame(data=data.data, columns=feature_names)
df["species"] = data.target
df["species_name"] = df["species"].map(
    {i: name for i, name in enumerate(data.target_names)}
)

print("缺失值个数：")
print(df.isnull().sum())

print("\n数据类型：")
print(df.dtypes)

print("\n各特征最小值：")
print(df[feature_names].min())
print("是否存在小于等于 0 的测量值：", bool((df[feature_names] <= 0).any().any()))
print("类别取值：", sorted(df["species"].unique().tolist()))

print("\n重复样本数（特征和类别都相同，不含首次出现）：", int(df.duplicated().sum()))
print("全部重复样本：")
print(df[df.duplicated(keep=False)])

print("\nIQR 离群点：")
for col in feature_names:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    mask = (df[col] < low) | (df[col] > high)
    print(
        f"{col}: Q1={q1:.4f}, Q3={q3:.4f}, IQR={iqr:.4f}, "
        f"下界={low:.4f}, 上界={high:.4f}, 离群点数={int(mask.sum())}"
    )
    if mask.any():
        print(df.loc[mask, [col, "species_name"]])

print("\nz 分数离群点（|z| > 3）：")
for col in feature_names:
    mean = df[col].mean()
    std = df[col].std()
    z = (df[col] - mean) / std
    mask = z.abs() > 3
    print(f"{col}: 离群点数={int(mask.sum())}, 最大|z|={z.abs().max():.4f}")
    if mask.any():
        out = df.loc[mask, [col, "species_name"]].copy()
        out["z"] = z[mask]
        print(out)

print("\n各类样本数：")
print(df["species_name"].value_counts())

# Iris 中的重复测量和花萼宽度离群点都保留，不删样本
df_clean = df.copy()
print("\n清洗后样本数：", len(df_clean))
print("清洗后各类样本数：")
print(df_clean["species_name"].value_counts())
```

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验三\code"
python .\03_data_cleaning.py
```

### 核对

- 所有列的缺失值个数都是 `0`
- 4 个特征都是 `float64`，最小值分别是 `4.3`、`2.0`、`1.0`、`0.1`，没有小于等于 0 的测量值
- 类别取值是 `[0, 1, 2]`
- 重复样本有 **1** 对：第 **101** 条和第 **142** 条，都是 `virginica`，特征都是 `[5.8, 2.7, 5.1, 1.9]`
- IQR 规则只在 `sepal width (cm)` 上标出 **4** 条：第 15、32、33 条是 `setosa`，花萼宽度分别是 `4.4`、`4.1`、`4.2`；第 60 条是 `versicolor`，花萼宽度是 `2.0`。另外 3 个特征的 IQR 离群点数都是 `0`
- z 分数规则只标出第 **15** 条：`setosa`，花萼宽度 `4.4`，$$z$$ 大约是 `3.08`
- 三类仍各有 **50** 条
- 本步不删样本，清洗后仍是 **150** 条

### 需要回答的问题

1. 这份数据有没有缺失值、非法测量值？清洗时要不要填补或改值？
2. 第 101 条和第 142 条为什么会被判为重复？本实验删不删这一对？为什么？
3. IQR 规则和 z 分数规则分别标出了哪些离群点？这些点要不要删？
4. 三类样本是否均衡？清洗结束后保留多少条样本？后面划分数据集时用哪一份数据？

### 答案

1. 没有缺失值，4 个特征的测量值都大于 0，类别也只有 `0、1、2`。因此不必填补缺失值，也不必改正非法取值。
2. 第 101 条和第 142 条的 4 个特征和类别完全相同，都是 `virginica`，特征都是 `[5.8, 2.7, 5.1, 1.9]`，所以被判为重复。本实验保留这两条。Iris 记录的是不同花朵的测量值，尺寸相同可以同时出现，不能直接当成同一条记录被复制。删掉其中一条后，样本数会变成 149，`virginica` 也会变成 49 条，后面和实验一、实验二的 150 条结果就不便对照。
3. IQR 规则在花萼宽度上标出 4 条：第 15、32、33 条 `setosa` 的花萼宽度分别是 `4.4`、`4.1`、`4.2`，第 60 条 `versicolor` 的花萼宽度是 `2.0`。z 分数规则只标出第 15 条，$$z \approx 3.08$$。这些值偏离花萼宽度的中心，但仍是合理的厘米测量值，没有证据表明它们是录入错误。本实验保留这些样本。决策树和随机森林按阈值划分，个别极端值通常不会单独决定整体分类结果。
4. 三类各有 50 条，类别均衡。清洗后仍保留 **150** 条。后面划分训练集和测试集时，使用这份检查过、但没有删样本的数据。





## 实验步骤四：划分训练集和测试集

> 指导书第四步是划分训练集和测试集。步骤三清洗后仍保留 150 条。这一步把它们分成训练集和测试集：后面训练决策树、随机森林只用训练集，测试集留到评估时再用。如果 150 条全部拿去训练，再在这 150 条上报准确率，结果会偏乐观。

### 这一步在做什么

把清洗后的样本分成两部分：

- **训练集**：用来训练模型。决策树的划分阈值、随机森林里每棵树用到的样本和特征，都只从这里产生。
- **测试集**：训练时不看这些样本，只用来检查模型对没见过的花预测得怎么样。

样本数满足

$$
n_{\text{train}}+n_{\text{test}}=N
$$

其中 $$N=150$$。划分时使用：

- `test_size=0.3`：大约 30% 做测试。sklearn 对小数测试集大小向上取整，因此测试集是 **45** 条，训练集是 **105** 条。
- `stratify=y`：按类别分层抽样，训练集和测试集里三类比例仍接近原来的比例。
- `random_state=42`：固定随机种子，每次运行划分结果相同。后面各步都沿用这一组参数，方便对照。

分层之后，类别 $$c$$ 在训练集、测试集中的比例应接近它在全部数据中的比例：

$$
\frac{n_{c,\text{train}}}{n_{\text{train}}}
\approx
\frac{n_{c,\text{test}}}{n_{\text{test}}}
\approx
\frac{n_c}{N}
$$

Iris 三类原来各占

$$
\frac{n_c}{N}=\frac{50}{150}=\frac{1}{3}
$$

所以分层后，训练集三类应各 **35** 条，测试集三类应各 **15** 条。

`train_test_split` 默认 `shuffle=True`，会先打乱再划分。Iris 原始顺序是先 50 条 `setosa`，再 50 条 `versicolor`，再 50 条 `virginica`。如果不打乱、直接按顺序切开，测试集可能几乎只剩最后一类。

步骤二为了观察特征，曾在全部 150 条上打分。从这一步开始，凡是要“学”出来的量，都只允许用训练集。测试集的标签不能提前拿来选特征、估参数或调模型。

### 准备

新建 `code/04_train_test_split.py`，完成这些事：

1. 读入 Iris，取出特征矩阵 `X` 和标签 `y`。步骤三已经确认不必删样本，这里直接使用 150 条。
2. 用 `train_test_split` 划分训练集和测试集，参数为 `test_size=0.3`、`stratify=y`、`random_state=42`。
3. 打印训练集、测试集的样本数，以及各自三类的样本数和比例。
4. 检查训练集和测试集有没有相同的“特征 + 类别”记录。
5. 再做一次不分层的划分：只保留 `test_size=0.3` 和 `random_state=42`，去掉 `stratify=y`，比较三类样本数有没有被拉歪。

后面步骤如果还要划分，继续使用同一组参数，不要改 `random_state`。

### 代码

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import pandas as pd

data = load_iris()
X = data.data
y = data.target
target_names = list(data.target_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("训练集样本数:", len(y_train), "测试集样本数:", len(y_test))
print("训练集各类样本数:", pd.Series(y_train).value_counts().sort_index().to_dict())
print("测试集各类样本数:", pd.Series(y_test).value_counts().sort_index().to_dict())
print(
    "训练集各类比例:",
    pd.Series(y_train).value_counts(normalize=True).sort_index().round(4).to_dict(),
)
print(
    "测试集各类比例:",
    pd.Series(y_test).value_counts(normalize=True).sort_index().round(4).to_dict(),
)

train_keys = {tuple(row) + (int(label),) for row, label in zip(X_train, y_train)}
test_keys = {tuple(row) + (int(label),) for row, label in zip(X_test, y_test)}
print("训练集与测试集相同记录数:", len(train_keys & test_keys))

print("\n不分层时的划分：")
_, _, y_train_raw, y_test_raw = train_test_split(
    X, y, test_size=0.3, random_state=42
)
print("训练集各类样本数:", pd.Series(y_train_raw).value_counts().sort_index().to_dict())
print("测试集各类样本数:", pd.Series(y_test_raw).value_counts().sort_index().to_dict())

print("\n类别编号对应：")
for i, name in enumerate(target_names):
    print(f"  {i}: {name}")
```

打印类别样本数时，字典的键是 `0、1、2`，分别对应 `setosa`、`versicolor`、`virginica`。

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验三\code"
python .\04_train_test_split.py
```

### 核对

分层划分、`random_state=42` 时：

- 训练集 **105** 条，测试集 **45** 条
- 训练集三类各 **35** 条，测试集三类各 **15** 条
- 训练集、测试集各类比例都接近 `0.3333`
- 训练集与测试集相同记录数是 **0**

不分层、同样 `random_state=42` 时，三类样本数会被拉歪。本次运行中，训练集三类是 **31、37、37**，测试集三类是 **19、13、13**。具体数字以分层和不分层的对比为准：不分层后，测试集里某一类会明显偏多或偏少。

步骤三那一对重复样本，在这次分层划分里都进入了训练集。它们特征和类别相同，但没有同时出现在训练集和测试集两边。

### 需要回答的问题

1. 为什么不能把 150 条全部拿来训练，再在这 150 条上报告准确率？
2. 本次训练集、测试集各有多少条？三类各有多少条？
3. 为什么要设置 `stratify=y`？如果不分层，本次划分会出现什么情况？
4. 为什么要固定 `random_state=42`？后面训练模型时，能不能把测试集也拿去 `fit`？

### 答案

1. 如果 150 条全部用来训练，模型已经见过这些花，再在同一批样本上算准确率，得到的是训练集准确率，会偏乐观，不能说明它对没见过的样本预测得怎么样。测试集必须在训练时不参加学习，测试准确率才有意义。
2. 训练集 **105** 条，测试集 **45** 条。分层后训练集三类各 **35** 条，测试集三类各 **15** 条，比例都接近 $$1/3$$。
3. `stratify=y` 按类别分层抽样，让训练集和测试集都保持三类大约各占 $$1/3$$。如果不分层，只设 `test_size=0.3` 和 `random_state=42`，本次训练集三类变成 **31、37、37**，测试集三类变成 **19、13、13**。测试集里 `setosa` 偏多，另外两类偏少，后面比较准确率时会受类别比例影响。
4. 固定 `random_state=42` 后，每次运行得到同一份训练集和测试集，后面决策树、随机森林的结果才能互相比较，也才能和实验二的划分对照。训练时只能 `fit` 训练集。测试集要留到 `predict` 和评估时再用，不能拿去训练。



## 实验步骤五：特征转换

> 指导书第五步是特征转换。步骤四已经把数据分成 105 条训练集和 45 条测试集。这一步把连续特征变换到新的尺度上，并判断后面的决策树、随机森林要不要使用变换后的特征。教材把标准化、归一化归入变量变换：它会改变数据的数值，但不一定改变样本在每个特征上的大小顺序。

### 这一步在做什么

Iris 的 4 个特征单位都是厘米，但取值范围不同。花瓣宽度大约在 `0.1` 到 `2.5` 之间，花瓣长度大约在 `1.0` 到 `6.9` 之间。有些分类方法按距离或梯度计算，尺度大的特征会占更大比重，这时通常要先做**特征转换**。

本步做两种常见变换。均值、标准差、最小值、最大值都只从**训练集**估计，再把同一套参数用到测试集上。如果把测试集也拿去 `fit`，测试信息就会提前进入转换过程。

**1. 标准化。** `StandardScaler` 把每个特征变成均值接近 0、标准差接近 1：

$$
z=\frac{x-\mu_{\text{train}}}{\sigma_{\text{train}}}
$$

这里的 $$\sigma_{\text{train}}$$ 分母是训练集样本数 $$n$$。pandas 的 `std()` 默认分母是 $$n-1$$，核对 `scale_` 时不要直接拿两者对比。

**2. 归一化。** `MinMaxScaler` 默认把训练集每个特征映射到 $$[0,1]$$：

$$
x'=\frac{x-x_{\min,\text{train}}}{x_{\max,\text{train}}-x_{\min,\text{train}}}
$$

测试集里如果出现比训练集更小或更大的值，变换后可以落到 $$[0,1]$$ 之外。这是正常现象，因为最小、最大值只来自训练集。

决策树每次只看一个特征，并按阈值划分：

$$
x_j \le t
$$

标准化和归一化都是严格递增变换。只要 $$\sigma_{\text{train}}>0$$，就有

$$
x_j \le t
\quad\Leftrightarrow\quad
\frac{x_j-\mu_{\text{train}}}{\sigma_{\text{train}}}
\le
\frac{t-\mu_{\text{train}}}{\sigma_{\text{train}}}
$$

样本在这个特征上的大小顺序保持不变，候选划分也一一对应。随机森林由许多决策树组成，同样按单个特征的阈值划分。因此后面主实验继续使用原始特征：单位仍是厘米，阈值更好解释。本步仍要把转换做完，并实际检查变换前后树模型的预测是否基本一致。

### 准备

新建 `code/05_feature_transform.py`，完成这些事：

1. 按步骤四的参数划分训练集和测试集：`test_size=0.3`、`stratify=y`、`random_state=42`
2. 打印训练集 4 个特征的最小值、最大值、均值
3. 用 `StandardScaler` **只在训练集上** `fit`，再分别 `transform` 训练集和测试集
4. 打印 `mean_`、`scale_`，以及变换后训练集的均值和标准差
5. 用 `MinMaxScaler` 做同样的拟合和变换，检查训练集是否落到 $$[0,1]$$，测试集有没有越界
6. 用同一棵决策树、同一座随机森林，分别在原始特征、标准化特征、归一化特征上训练，比较测试集预测是否一致

第 6 步只用来检查特征转换会不会改变树模型的结果。决策树和随机森林的正式训练、评估放到后面两步。

### 代码

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import numpy as np
import pandas as pd

data = load_iris()
X = data.data
y = data.target
feature_names = list(data.feature_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("训练集原始特征统计：")
print(pd.DataFrame(X_train, columns=feature_names).agg(["min", "max", "mean"]))

std_scaler = StandardScaler()
X_train_std = std_scaler.fit_transform(X_train)
X_test_std = std_scaler.transform(X_test)

print("\nStandardScaler 的 mean_:", np.round(std_scaler.mean_, 4))
print("StandardScaler 的 scale_:", np.round(std_scaler.scale_, 4))
print("标准化后训练集均值:", np.round(X_train_std.mean(axis=0), 6))
print("标准化后训练集标准差:", np.round(X_train_std.std(axis=0), 6))
print("标准化后测试集均值:", np.round(X_test_std.mean(axis=0), 4))
print("训练集第 1 条原始特征:", X_train[0])
print("训练集第 1 条标准化后:", np.round(X_train_std[0], 4))

mm_scaler = MinMaxScaler()
X_train_mm = mm_scaler.fit_transform(X_train)
X_test_mm = mm_scaler.transform(X_test)

print("\nMinMaxScaler 的 data_min_:", np.round(mm_scaler.data_min_, 4))
print("MinMaxScaler 的 data_max_:", np.round(mm_scaler.data_max_, 4))
print("归一化后训练集最小值:", np.round(X_train_mm.min(axis=0), 4))
print("归一化后训练集最大值:", np.round(X_train_mm.max(axis=0), 4))
print("归一化后测试集最小值:", np.round(X_test_mm.min(axis=0), 4))
print("归一化后测试集最大值:", np.round(X_test_mm.max(axis=0), 4))
print("测试集是否出现 [0, 1] 之外的值:", bool(((X_test_mm < 0) | (X_test_mm > 1)).any()))


def compare_tree_models(X_tr, X_te, tag):
    tree = DecisionTreeClassifier(random_state=42)
    forest = RandomForestClassifier(n_estimators=100, random_state=42)
    tree.fit(X_tr, y_train)
    forest.fit(X_tr, y_train)
    print(f"\n{tag}")
    print("决策树测试准确率:", round(tree.score(X_te, y_test), 4))
    print("随机森林测试准确率:", round(forest.score(X_te, y_test), 4))
    return tree.predict(X_te), forest.predict(X_te)


pred_tree_raw, pred_forest_raw = compare_tree_models(X_train, X_test, "原始特征")
pred_tree_std, pred_forest_std = compare_tree_models(X_train_std, X_test_std, "标准化特征")
pred_tree_mm, pred_forest_mm = compare_tree_models(X_train_mm, X_test_mm, "归一化特征")

print("\n决策树：标准化后预测是否与原始特征一致:", np.array_equal(pred_tree_raw, pred_tree_std))
print("决策树：归一化后预测是否与原始特征一致:", np.array_equal(pred_tree_raw, pred_tree_mm))
print("随机森林：标准化后预测是否与原始特征一致:", np.array_equal(pred_forest_raw, pred_forest_std))
print("随机森林：归一化后预测是否与原始特征一致:", np.array_equal(pred_forest_raw, pred_forest_mm))
```

`StandardScaler` 和 `MinMaxScaler` 都必须先 `fit(X_train)`，再 `transform(X_test)`。不要对测试集单独 `fit`。

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验三\code"
python .\05_feature_transform.py
```

### 核对

训练集原始特征均值应接近：花萼长度 `5.8733`，花萼宽度 `3.0552`，花瓣长度 `3.7848`，花瓣宽度 `1.2057`。

`StandardScaler` 的 `mean_` 应与上面一致。`scale_` 应接近 `[0.8588, 0.4550, 1.7755, 0.7738]`。标准化后，训练集每个特征的均值应接近 `0`，标准差应接近 `1`。测试集均值不必正好是 `0`，本次大约是 `[-0.1164, 0.0153, -0.0502, -0.0275]`。

训练集第 1 条原始特征是 `[5.1, 2.5, 3.0, 1.1]`，标准化后大约是 `[-0.9005, -1.2202, -0.4420, -0.1366]`。

归一化后，训练集每个特征的最小值应是 `0`，最大值应是 `1`。测试集花瓣长度最小值大约是 `-0.0172`，说明有测试样本的花瓣长度比训练集最小值还小。

本次检查里：

- 原始特征上，决策树测试准确率大约是 `0.9333`，随机森林大约是 `0.8889`
- 归一化后，决策树、随机森林的测试预测都与原始特征一致
- 标准化后，随机森林的测试预测与原始特征一致
- 标准化后，决策树测试集有 **1** 条预测与原始特征不同。这是浮点数和分裂选择带来的数值差别，树仍然按单个特征的阈值划分

后面正式比较决策树和随机森林时，使用原始特征。

### 需要回答的问题

1. 为什么 `StandardScaler`、`MinMaxScaler` 只能在训练集上 `fit`，不能在全部 150 条或测试集上 `fit`？
2. 标准化之后，训练集每个特征的均值和标准差应接近多少？测试集均值为什么不必正好是 0？
3. 归一化后，测试集为什么可能出现小于 0 或大于 1 的值？
4. 决策树、随机森林为什么通常不必先标准化？本实验后面建模时使用哪一套特征？

### 答案

1. 均值、标准差、最小值、最大值都是转换参数。它们只能从训练集估计，再应用到测试集。如果用全部 150 条或测试集来 `fit`，测试样本的信息就会提前进入转换过程，后面的测试评估会偏乐观。
2. 标准化之后，训练集每个特征的均值应接近 **0**，标准差应接近 **1**。测试集用的是训练集的均值和标准差，测试样本本身的分布和训练集不完全相同，所以测试集均值通常不会正好是 0。本次测试集均值大约是 `[-0.1164, 0.0153, -0.0502, -0.0275]`。
3. `MinMaxScaler` 的最小值、最大值只来自训练集。测试集里如果出现比训练集更小或更大的值，变换后就会落到 $$[0,1]$$ 之外。本次测试集花瓣长度最小值大约是 `-0.0172`，就是这种情况。
4. 决策树和随机森林每次只在一个特征上按阈值划分。标准化、归一化都是严格递增变换，样本在该特征上的大小顺序保持不变，候选划分也对应。因此这两类模型通常不必先标准化。本实验后面建模使用原始特征，单位仍是厘米，划分阈值更好解释。本步仍然完成了标准化和归一化，并检查了变换前后的预测。本次随机森林在三种特征上的测试预测一致；决策树在标准化后有 1 条测试预测不同，属于数值计算上的差别。



## 实验步骤六：训练单棵决策树，作为基础分类器

> 指导书第六步是建立模型及性能测试。实验目的要求把随机森林和基础分类的效果进行比较。随机森林由许多决策树组成，因此本步先训练**一棵**决策树，作为基础分类器。后面一步再训练随机森林，再比较两者。训练只用步骤四划出的 105 条训练集，特征使用步骤五决定保留的原始特征。

### 这一步在做什么

决策树从根结点开始，每次选一个特征和一个阈值，把当前样本分成左右两组，再对子结点重复这个过程。sklearn 的 `DecisionTreeClassifier` 默认用基尼系数衡量结点纯度：

$$
Gini(t)=1-\sum_{i=0}^{C-1}[p(i\mid t)]^2
$$

其中 $$C=3$$，$$p(i\mid t)$$ 是结点 $$t$$ 中第 $$i$$ 类样本所占比例。结点越纯，$$Gini(t)$$ 越小。三类完全均匀时，

$$
Gini(t)=1-3\times\left(\frac{1}{3}\right)^2=\frac{2}{3}\approx 0.6667
$$

一次划分后的加权基尼是

$$
Gini_{\text{split}}=\sum_{j}\frac{n_j}{n}Gini(t_j)
$$

基尼下降越多，这次划分越好。实验一用过信息增益，这里改用基尼，是因为 sklearn 决策树和随机森林默认都按基尼选划分，后面比较时口径一致。

训练完成后，对一条样本从根走到叶，叶结点上的多数类就是预测结果。准确率是

$$
\mathrm{Accuracy}=\frac{\text{预测正确的样本数}}{\text{样本数}}
$$

要分别报告训练集准确率和测试集准确率。单棵决策树可以把训练集分得很细，训练集准确率常常接近 1，测试集准确率通常更低。这个差距说明模型可能对训练数据过拟合。随机森林要解决的，就是这种单棵树容易过拟合的问题。

`feature_importances_` 表示每个特征在这棵树上带来的基尼下降，总和为 1。它可以和步骤二的 F 值、互信息排序对照。

### 准备

新建 `code/06_decision_tree.py`，完成这些事：

1. 按步骤四的参数划分数据：`test_size=0.3`、`stratify=y`、`random_state=42`
2. 创建 `DecisionTreeClassifier(random_state=42)`，只在训练集上 `fit`
3. 打印根结点划分特征、阈值和基尼
4. 用 `export_text` 打印整棵树
5. 打印树深、叶结点数、4 个特征的重要性
6. 分别打印训练集、测试集准确率和正确条数
7. 打印测试集中预测错误的样本：序号、真实类别、预测类别、4 个特征

固定 `random_state=42`，后面和随机森林比较时继续用同一划分、同一随机种子。

### 代码

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
import numpy as np

data = load_iris()
X = data.data
y = data.target
feature_names = list(data.feature_names)
target_names = list(data.target_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

root_feature = feature_names[clf.tree_.feature[0]]
print("根结点划分特征:", root_feature)
print("根结点划分阈值:", round(float(clf.tree_.threshold[0]), 4))
print("根结点基尼:", round(float(clf.tree_.impurity[0]), 4))
print("树深:", clf.get_depth())
print("叶结点数:", clf.get_n_leaves())

print("\n决策树结构：")
print(export_text(clf, feature_names=feature_names))

print("特征重要性：")
for name, importance in zip(feature_names, clf.feature_importances_):
    print(f"  {name}: {importance:.4f}")

print("\n训练集准确率:", round(clf.score(X_train, y_train), 4))
print("训练集正确条数:", int((clf.predict(X_train) == y_train).sum()), "/", len(y_train))
print("测试集准确率:", round(clf.score(X_test, y_test), 4))
print("测试集正确条数:", int((clf.predict(X_test) == y_test).sum()), "/", len(y_test))

print("\n测试集错分样本：")
y_test_pred = clf.predict(X_test)
for i, (true_label, pred_label) in enumerate(zip(y_test, y_test_pred)):
    if true_label != pred_label:
        print(
            i,
            "真实:", target_names[true_label],
            "预测:", target_names[pred_label],
            "特征:", X_test[i].tolist(),
        )

print("\n测试集第 1 条真实类别:", target_names[y_test[0]])
print("测试集第 1 条预测类别:", target_names[clf.predict(X_test[:1])[0]])
print("测试集第 1 条各类概率:", np.round(clf.predict_proba(X_test[:1])[0], 4))
```

`export_text` 里的 `class: 0/1/2` 分别对应 `setosa`、`versicolor`、`virginica`。

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验三\code"
python .\06_decision_tree.py
```

### 核对

在本次划分和 `random_state=42` 下：

- 根结点按 `petal length (cm)` 划分，阈值约 `2.45`，基尼约 `0.6667`
- 树深是 **5**，叶结点是 **8** 个
- 特征重要性大约是：花萼长度 `0.0000`，花萼宽度 `0.0286`，花瓣长度 `0.5412`，花瓣宽度 `0.4303`
- 训练集准确率是 **105 / 105 = 1.0000**
- 测试集准确率是 **42 / 45 ≈ 0.9333**
- 测试集错分 **3** 条，都是真实 `versicolor`、被预测成 `virginica`：测试集第 3、32、39 条
- 测试集第 1 条真实类别是 `virginica`，预测也是 `virginica`，概率接近 `[0, 0, 1]`

花瓣长度小于等于 `2.45` 的训练样本会直接进入 `setosa` 叶结点。这和实验一里用信息增益找到的根划分一致。

### 需要回答的问题

1. 这棵决策树的根结点用哪个特征、什么阈值划分？根结点基尼为什么大约是 `0.6667`？
2. 训练集准确率和测试集准确率分别是多少？两者为什么不同？
3. 4 个特征的重要性从高到低怎样排序？这和步骤二的结论有什么关系？
4. 为什么本实验把单棵决策树当作基础分类器，而后面还要再训练随机森林？

### 答案

1. 根结点按 `petal length (cm)` 划分，阈值约 `2.45`。训练集三类各 35 条，比例都是 $$1/3$$，所以

$$
Gini(\text{root})=1-3\times\left(\frac{1}{3}\right)^2=\frac{2}{3}\approx 0.6667
$$

花瓣长度小于等于 `2.45` 的训练样本被分到 `setosa`，这一侧已经很纯。

2. 训练集准确率是 **105 / 105 = 1.0000**，测试集准确率是 **42 / 45 ≈ 0.9333**。训练集准确率看的是参加过训练的 105 条，这棵树把它们全部拟合了。测试集是训练时没见过的 45 条，其中 3 条真实 `versicolor` 被预测成 `virginica`。训练集全对、测试集还有错分，说明单棵决策树对训练数据拟合得很充分，对未见样本的表现会差一些。

3. 重要性从高到低是：`petal length (cm)` 约 `0.5412`，`petal width (cm)` 约 `0.4303`，`sepal width (cm)` 约 `0.0286`，`sepal length (cm)` 为 `0.0000`。花瓣两个特征贡献了绝大部分基尼下降，这和步骤二里花瓣长度、花瓣宽度得分最高的结论一致。这棵树没有用到花萼长度。

4. 随机森林是许多决策树的集合，比较集成效果时，基础分类器应选用同类型的单棵决策树。本步先得到单棵树的训练集、测试集准确率。单棵树训练集全对、测试集还有错分，后面用随机森林对照，看集成以后测试效果和过拟合情况有没有变化。



## 实验步骤七：训练随机森林

> 步骤六已经得到单棵决策树这个基础分类器。本步按指导书使用 `sklearn.ensemble.RandomForestClassifier` 训练随机森林。随机森林是许多决策树的集合：每棵树都对目标值做出预测，再把这些预测组合起来。训练仍只用 105 条训练集，特征仍用原始特征。正式比较两种模型放到下一步。

### 这一步在做什么

单棵决策树容易把训练集分得很细。步骤六里，训练集准确率是 `1.0000`，测试集还有 3 条错分。随机森林的思路是：构造很多棵彼此不同的树，每棵树都可能对部分数据过拟合，但过拟合的方式不同；再对它们的结果投票，用来降低过拟合。

随机森林里，树的差异来自两处随机性：

1. **样本扰动。** 每棵树从训练集中有放回地抽取一份自助样本。抽出的样本数仍是 $$n_{\text{train}}=105$$，但有的原样本会重复出现，有的不会出现。某条训练样本一次都没被抽中的概率大约是

$$
\left(1-\frac{1}{n_{\text{train}}}\right)^{n_{\text{train}}}
\approx e^{-1}
\approx 0.368
$$

**这些没进入该树训练集的样本叫袋外样本。**把 `oob_score=True` 打开后，可以用袋外样本估计泛化表现。

袋外分数看的是训练集内部留下的样本，和测试集准确率不是同一个量。

>袋外样本：在训练集中(比如在这里就是105个样例)，再进行一次有放回的抽样(这里就是抽105次)，如果被抽到的样本就是**袋内样本**，如果没被抽到的就是**袋外样本**。

2. **属性扰动。** 每次划分结点时，不看全部 4 个特征，只随机抽取一部分候选特征，再从中选最好的划分。分类任务里，`RandomForestClassifier` 默认 `max_features="sqrt"`。本实验有 4 个特征，因此每个结点大约看

$$
\sqrt{4}=2
$$

个特征。

对一条新样本 $$x$$，设森林里有 $$B$$ 棵树，第 $$b$$ 棵树的预测是 $$C_b(x)$$。随机森林按多数投票给出最终类别：

$$
\hat{y}=\arg\max_{c}\sum_{b=1}^{B}I\bigl(C_b(x)=c\bigr)
$$

其中 $$I(\cdot)$$ 是示性函数：括号里的条件成立时取 1，否则取 0。`predict_proba` 给出的是各棵树投票比例形成的类别概率。

**本步使用：**

- `n_estimators=100`：构造 100 棵树，也是当前 sklearn 的默认值
- `random_state=42`：固定随机种子，每次运行结果相同
- `oob_score=True`：计算袋外分数
- 其余参数保持默认：`criterion="gini"`，`bootstrap=True`，`max_features="sqrt"`

### 准备

新建 `code/07_random_forest.py`，完成这些事：

1. 按步骤四的参数划分数据：`test_size=0.3`、`stratify=y`、`random_state=42`
2. 创建 `RandomForestClassifier(n_estimators=100, random_state=42, oob_score=True)`，只在训练集上 `fit`
3. 打印树的棵数、`max_features`、`bootstrap`、袋外分数
4. 打印 100 棵树的深度、叶结点数的最小值、平均值、最大值
5. 打印前 5 棵树的根结点划分特征和阈值，确认各棵树并不相同
6. 打印 4 个特征的重要性
7. 分别打印训练集、测试集准确率和正确条数
8. 打印测试集错分样本，以及测试集第 1 条的预测、概率和 100 棵树的投票数

### 代码

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np

data = load_iris()
X = data.data
y = data.target
feature_names = list(data.feature_names)
target_names = list(data.target_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

rf = RandomForestClassifier(n_estimators=100, random_state=42, oob_score=True)
rf.fit(X_train, y_train)

print("树的棵数:", len(rf.estimators_))
print("max_features:", rf.max_features)
print("bootstrap:", rf.bootstrap)
print("袋外分数:", round(float(rf.oob_score_), 4))

depths = [tree.get_depth() for tree in rf.estimators_]
leaves = [tree.get_n_leaves() for tree in rf.estimators_]
print("树深 最小/平均/最大:", min(depths), round(float(np.mean(depths)), 2), max(depths))
print("叶结点数 最小/平均/最大:", min(leaves), round(float(np.mean(leaves)), 2), max(leaves))

print("\n前 5 棵树的根结点：")
for i, tree in enumerate(rf.estimators_[:5]):
    feature = feature_names[tree.tree_.feature[0]]
    threshold = round(float(tree.tree_.threshold[0]), 4)
    print(f"  树 {i}: {feature} <= {threshold}, 树深 {tree.get_depth()}")

print("\n特征重要性：")
for name, importance in zip(feature_names, rf.feature_importances_):
    print(f"  {name}: {importance:.4f}")

print("\n训练集准确率:", round(rf.score(X_train, y_train), 4))
print("训练集正确条数:", int((rf.predict(X_train) == y_train).sum()), "/", len(y_train))
print("测试集准确率:", round(rf.score(X_test, y_test), 4))
print("测试集正确条数:", int((rf.predict(X_test) == y_test).sum()), "/", len(y_test))

print("\n测试集错分样本：")
y_test_pred = rf.predict(X_test)
for i, (true_label, pred_label) in enumerate(zip(y_test, y_test_pred)):
    if true_label != pred_label:
        proba = np.round(rf.predict_proba(X_test[i:i + 1])[0], 4)
        print(
            i,
            "真实:", target_names[true_label],
            "预测:", target_names[pred_label],
            "特征:", X_test[i].tolist(),
            "概率:", proba.tolist(),
        )

print("\n测试集第 1 条真实类别:", target_names[y_test[0]])
print("测试集第 1 条预测类别:", target_names[rf.predict(X_test[:1])[0]])
print("测试集第 1 条各类概率:", np.round(rf.predict_proba(X_test[:1])[0], 4))

votes = [int(tree.predict(X_test[:1])[0]) for tree in rf.estimators_]
print("测试集第 1 条 100 棵树的投票数:", np.bincount(votes, minlength=3).tolist())
```

投票数列表的三个位置依次对应 `setosa`、`versicolor`、`virginica`。

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验三\code"
python .\07_random_forest.py
```

### 核对

在本次划分和 `random_state=42` 下：

- 树的棵数是 **100**，`max_features` 是 `sqrt`，`bootstrap` 是 `True`
- 袋外分数大约是 **0.9524**
- 树深大约在 **2** 到 **8** 之间，平均约 **4.56**；叶结点数平均约 **6.87**
- 前 5 棵树的根结点并不相同。本次分别是：花瓣宽度 `1.55`、花瓣长度 `2.45`、花瓣长度 `4.95`、花瓣长度 `2.35`、花瓣宽度 `1.65`
- 特征重要性大约是：花萼长度 `0.1206`，花萼宽度 `0.0243`，花瓣长度 `0.4002`，花瓣宽度 `0.4549`
- 训练集准确率是 **105 / 105 = 1.0000**
- 测试集准确率是 **40 / 45 ≈ 0.8889**
- 测试集错分 **5** 条：第 2、24、30、42 条真实是 `virginica`，被预测成 `versicolor`；第 39 条真实是 `versicolor`，被预测成 `virginica`
- 测试集第 1 条真实类别是 `virginica`，预测也是 `virginica`。100 棵树的投票大约是 `[0, 1, 99]`，概率接近 `[0.00, 0.01, 0.99]`

袋外分数 `0.9524` 高于本次测试集准确率 `0.8889`。前者用的是训练集里的袋外样本，后者用的是事先留出的 45 条测试集，两者不要混成同一个指标。

本次测试集上，随机森林对了 40 条，步骤六的单棵决策树对了 42 条。然而下一步才把两者放在一起比较，不要只根据一次划分就认定集成一定更高。（这是幸存者偏差）

### 需要回答的问题

1. 随机森林里，每棵树的差异来自哪两处随机性？本实验每个结点大约随机看几个特征？
2. 对一条样本，随机森林怎样由 100 棵树的预测得到最终类别？测试集第 1 条的投票结果是什么？
3. 本次随机森林的训练集准确率、测试集准确率、袋外分数分别是多少？袋外分数和测试集准确率有什么不同？
4. 随机森林的特征重要性和步骤六单棵决策树相比，有什么相同点和不同点？

### 答案

1. 差异来自样本扰动和属性扰动。每棵树先从 105 条训练集中有放回抽样；每个结点再随机抽取候选特征。本实验有 4 个特征，`max_features="sqrt"`，每个结点大约看 $$\sqrt{4}=2$$ 个特征。前 5 棵树的根结点特征和阈值都不完全相同，说明这些随机性确实让树彼此不同。
2. 100 棵树各自给出类别，随机森林按多数投票决定最终类别。测试集第 1 条真实类别是 `virginica`，投票大约是 `setosa` 0 票、`versicolor` 1 票、`virginica` 99 票，因此预测为 `virginica`，概率接近 `[0.00, 0.01, 0.99]`。
3. 训练集准确率是 **105 / 105 = 1.0000**，测试集准确率是 **40 / 45 ≈ 0.8889**，袋外分数大约是 **0.9524**。袋外分数用的是每棵树自助抽样时没有抽中的训练样本；测试集准确率用的是划分时留出、训练全过程都没看过的 45 条。本次袋外分数高于测试集准确率，报告时要分开写。
4. 相同点是：花瓣长度和花瓣宽度仍然最重要，花萼宽度仍然最低。不同点是：单棵决策树的重要性大约是花萼长度 `0.0000`、花萼宽度 `0.0286`、花瓣长度 `0.5412`、花瓣宽度 `0.4303`，这棵树没有用到花萼长度；随机森林的重要性大约是 `0.1206`、`0.0243`、`0.4002`、`0.4549`，花萼长度也分到了一部分重要性。因为每个结点只随机看部分特征，花萼长度也有机会参与划分。随机森林里花瓣宽度的重要性略高于花瓣长度，单棵树则是花瓣长度更高。



## 实验步骤八：比较随机森林和单棵决策树

> 步骤六、七已经分别得到单棵决策树和随机森林的准确率。实验目的要求把随机森林和基础分类的效果进行比较。这一步把两个模型放在**同一份**训练集和测试集上，比较准确率、训练集与测试集差距、混淆矩阵，以及每一类的精确率、召回率和 $$F_1$$。Iris 样本少，一次划分的高低还不够，所以再换多组 `random_state`，看平均测试准确率。

### 这一步在做什么

两个模型必须使用同一划分：`test_size=0.3`、`stratify=y`、`random_state=42`。训练集都是 105 条，测试集都是 45 条。这样比较的是模型本身，不是两份不同的测试样本。

准确率是

$$
\mathrm{Accuracy}=\frac{\text{预测正确的样本数}}{\text{样本数}}
$$

训练集准确率和测试集准确率的差距可以写成

$$
\Delta=\mathrm{Accuracy}_{\text{train}}-\mathrm{Accuracy}_{\text{test}}
$$

$$\Delta$$ 越大，说明模型在训练样本上的表现比在未见样本上高出越多。

准确率只说明总共对了多少条。混淆矩阵 $$C$$ 的第 $$i$$ 行、第 $$j$$ 列，表示真实类别是 $$i$$、却被预测成 $$j$$ 的样本数：

$$
C_{ij}=\#\{n \mid y_n=i,\ \hat{y}_n=j\}
$$

对角线上是分对的样本，对角线外是分错的样本。对类别 $$c$$：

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

随机森林的设计目标是降低单棵树的过拟合。Iris 只有 150 条，类别也比较容易分开，一次划分里随机森林不一定更高。所以本步先比较固定划分，再让 `random_state` 从 0 变到 29，每次重新分层划分、重新训练，记录 30 次测试准确率的平均值。

### 准备

在 `实验三` 下建立 `figures` 目录。新建 `code/08_compare_models.py`，完成这些事：

1. 按步骤四的参数划分数据，分别训练步骤六的决策树和步骤七的随机森林
2. 打印两个模型的训练集准确率、测试集准确率和差距 $$\Delta$$
3. 打印测试集混淆矩阵和 `classification_report`
4. 找出：两个模型都分错的样本、只有决策树分错的样本、只有随机森林分错的样本
5. 把两张混淆矩阵图画出来，保存到 `figures`
6. 让划分用的 `random_state` 取 `0` 到 `29`，每次重新训练两个模型，打印 30 次测试准确率的平均值，以及随机森林更高、决策树更高、两者相同各出现多少次

模型自己的 `random_state` 仍固定为 42。变化的是数据划分。

### 代码

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def train_models(X_train, y_train):
    tree = DecisionTreeClassifier(random_state=42)
    forest = RandomForestClassifier(n_estimators=100, random_state=42)
    tree.fit(X_train, y_train)
    forest.fit(X_train, y_train)
    return tree, forest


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
    target_names = list(data.target_names)
    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    tree, forest = train_models(X_train, y_train)
    y_tree = tree.predict(X_test)
    y_forest = forest.predict(X_test)

    tree_train = tree.score(X_train, y_train)
    tree_test = tree.score(X_test, y_test)
    forest_train = forest.score(X_train, y_train)
    forest_test = forest.score(X_test, y_test)

    print("决策树训练集准确率:", round(tree_train, 4), "测试集准确率:", round(tree_test, 4))
    print("决策树差距 Δ:", round(tree_train - tree_test, 4))
    print("随机森林训练集准确率:", round(forest_train, 4), "测试集准确率:", round(forest_test, 4))
    print("随机森林差距 Δ:", round(forest_train - forest_test, 4))

    show_result(
        "测试集：单棵决策树",
        y_test,
        y_tree,
        target_names,
        fig_dir / "confusion_tree.png",
    )
    show_result(
        "测试集：随机森林",
        y_test,
        y_forest,
        target_names,
        fig_dir / "confusion_forest.png",
    )

    print("两个模型预测是否完全一致:", np.array_equal(y_tree, y_forest))
    print("两个模型都分错的测试序号:", np.where((y_tree != y_test) & (y_forest != y_test))[0].tolist())
    print("只有决策树分错的测试序号:", np.where((y_tree != y_test) & (y_forest == y_test))[0].tolist())
    print("只有随机森林分错的测试序号:", np.where((y_tree == y_test) & (y_forest != y_test))[0].tolist())

    tree_scores = []
    forest_scores = []
    forest_better = tree_better = tie = 0
    for split_state in range(30):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.3, random_state=split_state, stratify=y
        )
        tree_i, forest_i = train_models(X_tr, y_tr)
        tree_score = tree_i.score(X_te, y_te)
        forest_score = forest_i.score(X_te, y_te)
        tree_scores.append(tree_score)
        forest_scores.append(forest_score)
        if forest_score > tree_score:
            forest_better += 1
        elif tree_score > forest_score:
            tree_better += 1
        else:
            tie += 1

    print("\nrandom_state=0..29 的平均测试准确率:")
    print("决策树:", round(float(np.mean(tree_scores)), 4))
    print("随机森林:", round(float(np.mean(forest_scores)), 4))
    print("随机森林更高的次数:", forest_better)
    print("决策树更高的次数:", tree_better)
    print("两者相同的次数:", tie)
```

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验三\code"
python .\08_compare_models.py
```

运行后应生成：

- `实验三/figures/confusion_tree.png`
- `实验三/figures/confusion_forest.png`

### 核对

固定划分 `random_state=42` 时：

- 决策树训练集准确率 `1.0000`，测试集准确率 `0.9333`，差距 $$\Delta=0.0667$$
- 随机森林训练集准确率 `1.0000`，测试集准确率 `0.8889`，差距 $$\Delta=0.1111$$
- 决策树测试集混淆矩阵是

```text
[[15  0  0]
 [ 0 12  3]
 [ 0  0 15]]
```

- 随机森林测试集混淆矩阵是

```text
[[15  0  0]
 [ 0 14  1]
 [ 0  4 11]]
```

- `setosa` 在两个模型上都是 15 条全对
- 决策树把 3 条 `versicolor` 分成了 `virginica`；随机森林把 1 条 `versicolor` 分成了 `virginica`，又把 4 条 `virginica` 分成了 `versicolor`
- 两个模型都分错的是测试集第 39 条；只有决策树分错的是第 3、32 条；只有随机森林分错的是第 2、24、30、42 条

`random_state=0..29` 时，决策树平均测试准确率大约是 **0.9526**，随机森林大约是 **0.9519**。30 次里，随机森林更高 8 次，决策树更高 9 次，两者相同 13 次。

### 需要回答的问题

1. 在 `random_state=42` 这份划分上，哪个模型的测试准确率更高？两个模型的训练集准确率分别是多少？
2. 两个模型的测试集混淆矩阵分别是什么？错误主要发生在哪两类之间？
3. 为什么这次随机森林的测试准确率没有高于单棵决策树？这能否说明随机森林不如决策树？
4. 比较 `random_state=0..29` 的平均测试准确率后，可以得到什么结论？

### 答案

1. 这份划分上，单棵决策树的测试准确率更高：决策树是 **42 / 45 ≈ 0.9333**，随机森林是 **40 / 45 ≈ 0.8889**。两个模型的训练集准确率都是 **105 / 105 = 1.0000**。决策树的差距 $$\Delta=0.0667$$，随机森林的差距 $$\Delta=0.1111$$。
2. 决策树的混淆矩阵是

$$
\begin{bmatrix}
15 & 0 & 0 \\
0 & 12 & 3 \\
0 & 0 & 15
\end{bmatrix}
$$

随机森林的混淆矩阵是

$$
\begin{bmatrix}
15 & 0 & 0 \\
0 & 14 & 1 \\
0 & 4 & 11
\end{bmatrix}
$$

行、列顺序都是 `setosa`、`versicolor`、`virginica`。两个模型都把 `setosa` 的 15 条全部分对，错误都发生在 `versicolor` 和 `virginica` 之间。决策树的 `versicolor` 召回率是 `0.8000`，随机森林的 `virginica` 召回率是 `0.7333`。

3. 这次随机森林测试准确率更低，是因为 Iris 样本少、类别相对容易分开，单棵决策树已经能把测试集分到 42 / 45。随机森林每个结点只随机看部分特征，投票后这次多分错了 2 条，主要是把 `virginica` 分成了 `versicolor`。这不能说明随机森林不如决策树：两个模型训练集都是全对，差别出在这一份 45 条测试集上。一次划分只能说明这一次的结果。
4. `random_state=0..29` 时，决策树平均测试准确率大约是 **0.9526**，随机森林大约是 **0.9519**，两者非常接近。30 次里随机森林更高 8 次，决策树更高 9 次，相同 13 次。在这份 Iris 数据上，随机森林没有稳定地超过单棵决策树，也没有稳定地落后。比较集成效果时，要同时看固定划分的混淆矩阵和多次划分的平均结果。随机森林的价值主要是用多棵不同的树投票来降低单棵树的过拟合；在样本少、单棵树已经较强的 Iris 上，这个优势不一定每次都表现为更高的测试准确率。



## 实验步骤九：改变训练集大小，观察分类结果是否变化

> 指导书思考题是：数据集合扩大以后，分类结果会不会发生变化？步骤八已经在固定的 105 条训练集上比较了两个模型。这一步把测试集固定住，只扩大训练集，看决策树、随机森林的结构、测试准确率和具体样本的预测会不会变。

### 这一步在做什么

单棵决策树的划分特征和阈值由训练集决定。随机森林里每棵树的自助样本、结点上的候选特征，以及最后的投票，也都依赖训练集。训练集扩大以后：

1. 决策树的根结点阈值、树深可能改变
2. 随机森林里各棵树可能改用不同的划分
3. 测试准确率可能上升，也可能下降
4. 远离边界的样本往往仍预测成原来的类
5. 靠近 `versicolor` 和 `virginica` 边界的样本，预测类别可能改变

所以“分类结果会不会变”要分开看：不是每一朵花都会改判，但至少有一部分样本可能改判。

实验设计：

1. 先固定测试集：`test_size=0.3`、`stratify=y`、`random_state=42`，得到 45 条测试样本。后面始终用这 45 条，不再重划。
2. 剩下 105 条作为训练池。
3. 从训练池里分层抽取 $$n=30,60,90,105$$ 条，分别训练决策树和随机森林。
4. 每次都在**同一份** 45 条测试集上预测，记录两个模型的测试准确率。
5. 再盯住 4 条固定样本，看它们的预测有没有改判：
   - 第 0 条，真实 `setosa`，特征 `[5.1, 3.5, 1.4, 0.2]`
   - 第 50 条，真实 `versicolor`，特征 `[7.0, 3.2, 4.7, 1.4]`
   - 第 70 条，真实 `versicolor`，特征 `[5.9, 3.2, 4.8, 1.8]`，靠近 `virginica`
   - 第 100 条，真实 `virginica`，特征 `[6.3, 3.3, 6.0, 2.5]`

这 4 条在本次划分里都落在训练池中，不在固定测试集里。它们用来观察“同一朵花在训练集扩大后会不会改判”。测试集上的预测变化另外单独统计。

测试准确率仍是

$$
\mathrm{Accuracy}_{\text{test}}=\frac{\text{测试集中预测正确的样本数}}{45}
$$

从训练池再抽样时，继续用 `stratify`，保证三类数量尽量均衡。$$n=30$$ 时三类各 10 条，$$n=60$$ 时各 20 条，$$n=90$$ 时各 30 条，$$n=105$$ 时直接使用整个训练池，三类各 35 条。

### 准备

新建 `code/09_dataset_size.py`，完成这些事：

1. 划分并固定测试集、训练池
2. 对每个训练集大小 $$n$$：分层抽样，训练决策树和随机森林，打印三类样本数、决策树根结点、两个模型的测试准确率、4 条观察样本的预测
3. 打印：和上一个更小的 $$n$$ 相比，测试集上有多少条预测发生了变化
4. 把“训练集大小 vs 测试准确率”画成折线图，保存到 `figures/dataset_size.png`

模型参数与步骤六、七保持一致：决策树和随机森林都设 `random_state=42`，随机森林 `n_estimators=100`。

### 代码

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


if __name__ == "__main__":
    data = load_iris()
    X = data.data
    y = data.target
    feature_names = list(data.feature_names)
    target_names = list(data.target_names)

    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    watch_idx = [0, 50, 70, 100]
    X_watch = X[watch_idx]
    y_watch = y[watch_idx]
    print("观察样本真实类别:", [target_names[c] for c in y_watch])

    sizes = [30, 60, 90, 105]
    tree_accs = []
    forest_accs = []
    prev_tree_pred = None
    prev_forest_pred = None

    for n in sizes:
        if n == len(y_pool):
            X_train, y_train = X_pool, y_pool
        else:
            X_train, _, y_train, _ = train_test_split(
                X_pool, y_pool, train_size=n, random_state=42, stratify=y_pool
            )

        tree = DecisionTreeClassifier(random_state=42)
        forest = RandomForestClassifier(n_estimators=100, random_state=42)
        tree.fit(X_train, y_train)
        forest.fit(X_train, y_train)

        tree_pred = tree.predict(X_test)
        forest_pred = forest.predict(X_test)
        tree_acc = tree.score(X_test, y_test)
        forest_acc = forest.score(X_test, y_test)
        tree_accs.append(tree_acc)
        forest_accs.append(forest_acc)

        root_feature = feature_names[tree.tree_.feature[0]]
        print(f"\n训练集大小 n={n}")
        print("各类样本数:", np.bincount(y_train).tolist())
        print(
            "决策树根结点:",
            root_feature,
            "阈值",
            round(float(tree.tree_.threshold[0]), 4),
            "树深",
            tree.get_depth(),
        )
        print("决策树测试准确率:", round(tree_acc, 4))
        print("随机森林测试准确率:", round(forest_acc, 4))
        print("决策树观察样本预测:", [target_names[c] for c in tree.predict(X_watch)])
        print("随机森林观察样本预测:", [target_names[c] for c in forest.predict(X_watch)])

        if prev_tree_pred is not None:
            print("与上一档相比，决策树测试集预测改变条数:", int((tree_pred != prev_tree_pred).sum()))
            print("与上一档相比，随机森林测试集预测改变条数:", int((forest_pred != prev_forest_pred).sum()))
        prev_tree_pred = tree_pred
        prev_forest_pred = forest_pred

    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(sizes, tree_accs, marker="o", label="决策树")
    plt.plot(sizes, forest_accs, marker="s", label="随机森林")
    plt.xlabel("训练集大小")
    plt.ylabel("测试集准确率")
    plt.title("训练集扩大后，测试集准确率的变化")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "dataset_size.png", dpi=150)
    plt.close()
```

### 运行

```powershell
cd "D:\context\knowledge\Data-Mining\实验\实验三\code"
python .\09_dataset_size.py
```

运行后应生成 `实验三/figures/dataset_size.png`。

### 核对

在上述固定划分下，本次结果是：

- 四档训练集三类数量均衡
- 4 条观察样本在四档里都被两个模型预测正确，没有改判
- $$n=30$$ 时，决策树根结点按花瓣长度划分，阈值约 `2.75`，树深 3；测试准确率两个模型都是 **39 / 45 ≈ 0.8667**
- $$n=60$$ 时，决策树根结点阈值回到约 `2.45`，树深 4；决策树测试准确率 **40 / 45 ≈ 0.8889**，随机森林 **41 / 45 ≈ 0.9111**。与上一档相比，决策树有 1 条测试预测改变，随机森林有 2 条改变
- $$n=90$$ 时，决策树树深变成 6；两个模型测试准确率都是 **40 / 45 ≈ 0.8889**。决策树有 4 条测试预测改变，随机森林有 1 条改变
- $$n=105$$ 时，决策树树深 5；决策树测试准确率 **42 / 45 ≈ 0.9333**，随机森林仍是 **40 / 45 ≈ 0.8889**。决策树有 4 条测试预测改变，随机森林这 45 条预测没有再变

具体改判都发生在 `versicolor` 和 `virginica` 之间。例如测试集第 4 条真实是 `virginica`，特征 `[6.1, 3.0, 4.9, 1.8]`：$$n=30$$ 时两个模型都预测成 `versicolor`，$$n=60$$ 时都改判为 `virginica`；决策树在 $$n=90$$ 时又改回 `versicolor`，$$n=105$$ 时再次改判为 `virginica`。

### 需要回答的问题

1. 训练集从 30 扩大到 105 以后，决策树的根结点、树深、测试准确率有没有变化？
2. 4 条观察样本的预测有没有改变？测试集上有没有样本改判？请各举一个例子。
3. 随机森林在训练集扩大后，测试准确率和测试预测有没有变化？
4. 数据集合扩大以后，分类结果会不会发生变化？请结合本次实验回答。

### 答案

1. 有变化。$$n=30$$ 时，决策树根结点按花瓣长度划分，阈值约 `2.75`，树深 3，测试准确率 **39 / 45 ≈ 0.8667**。$$n=60$$ 时，根结点阈值变成约 `2.45`，树深 4，测试准确率升到 **40 / 45 ≈ 0.8889**。$$n=90$$ 时树深变成 6，测试准确率仍是 `0.8889`。$$n=105$$ 时树深 5，测试准确率升到 **42 / 45 ≈ 0.9333**。训练集扩大后，用来选特征和阈值的样本变了，树的结构和测试结果都会跟着变。
2. 4 条观察样本没有改判。第 0、50、70、100 条在四档训练集上，都被决策树和随机森林预测成原来的真实类别。测试集上有样本改判。例如测试集第 4 条真实是 `virginica`，花瓣长度 `4.9`、花瓣宽度 `1.8`，落在两类交界附近：$$n=30$$ 时被预测成 `versicolor`，$$n=60$$ 时改判为 `virginica`。远离边界的样本，正确类通常更明确，训练集增加后仍保持原来的预测。
3. 有变化，但不是每一档都变。随机森林测试准确率依次是 **0.8667、0.9111、0.8889、0.8889**。从 30 扩大到 60 时，测试集有 2 条预测改变；从 60 扩大到 90 时，有 1 条改变；从 90 扩大到 105 时，这 45 条预测没有再变。$$n=60$$ 时随机森林测试准确率最高，继续扩大训练集后这次没有继续升高。
4. 会发生变化，但不是每一条样本都会改判。本次先固定 45 条测试集，再把训练集从 30 扩大到 105。决策树的根结点阈值、树深和测试准确率都变了，测试集上多次出现改判；随机森林的测试准确率和部分测试预测也变了。4 条观察样本始终预测正确。原因是决策树和随机森林都从训练集学习划分，数据集合扩大以后，候选样本和边界位置会变。靠近 `versicolor` 与 `virginica` 边界的样本更容易改判，远离边界的样本往往仍预测成原来的类。所以数据集合扩大以后，分类结果可能发生变化。

