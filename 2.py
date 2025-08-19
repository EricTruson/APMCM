import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import kaiwu as kw

# 1. 加载Iris数据集
iris = datasets.load_iris()
iris_local = pd.DataFrame(data=iris.data, columns=iris.feature_names)
iris_local['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# 2. 数据预处理：标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(iris.data)

# 3. 划分数据集为训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X_scaled, iris.target, test_size=0.3, random_state=42)

# 4. 训练SVM模型
svm = SVC(kernel='linear', random_state=42)
svm.fit(X_train, y_train)

# 5. 获取SVM模型的决策函数（这部分可用于QUBO的构建）
decision_function = svm.decision_function(X_train)

# 6. 将SVM模型的输出转换为QUBO问题
# 这里假设decision_function是一个线性模型的决策值，我们将其作为QUBO矩阵的输入。
qubo_matrix = np.outer(decision_function, decision_function)  # 示例: 生成一个简单的QUBO矩阵

# 7. 使用模拟退火求解QUBO问题
sa_optimizer = kw.classical.SimulatedAnnealingOptimizer(
    initial_temperature=100,
    alpha=0.99,
    cutoff_temperature=0.001,
    iterations_per_t=10,
    size_limit=10
)

# 8. 求解QUBO问题
sa_solution = sa_optimizer.solve(qubo_matrix)

# 9. 评估结果
y_pred = np.argmax(sa_solution, axis=1)  # 简单示例：选择最大值作为预测
accuracy = np.sum(y_pred == y_test) / len(y_test)

# 输出分类准确率
print("模型分类准确率：", svm.score(X_test, y_test))


# 10. 可视化部分

# 设置颜色主题
antV = ['#1890FF', '#2FC25B', '#FACC14', '#223273', '#8543E0', '#13C2C2', '#3436c7', '#F04864']

# 绘制 Violinplot
f, axes = plt.subplots(2, 2, figsize=(8, 8), sharex=True)
sns.despine(left=True)

sns.violinplot(x='species', y='sepal length (cm)', data=iris_local, palette=antV, ax=axes[(0, 0)])
sns.violinplot(x='species', y='sepal width (cm)', data=iris_local, palette=antV, ax=axes[(0, 1)])
sns.violinplot(x='species', y='petal length (cm)', data=iris_local, palette=antV, ax=axes[(1, 0)])
sns.violinplot(x='species', y='petal width (cm)', data=iris_local, palette=antV, ax=axes[(1, 1)])

plt.show()

# 绘制 Pointplot
f, axes = plt.subplots(2, 2, figsize=(8, 8), sharex=True)
sns.despine(left=True)

sns.pointplot(x='species', y='sepal length (cm)', data=iris_local, color=antV[0], ax=axes[0, 0])
sns.pointplot(x='species', y='sepal width (cm)', data=iris_local, color=antV[0], ax=axes[0, 1])
sns.pointplot(x='species', y='petal length (cm)', data=iris_local, color=antV[0], ax=axes[1, 0])
sns.pointplot(x='species', y='petal width (cm)', data=iris_local, color=antV[0], ax=axes[1, 1])

plt.show()

# 生成各特征之间关系的矩阵图
g = sns.pairplot(data=iris_local, palette=antV, hue='species')
plt.show()

# 使用 Andrews Curves 将每个多变量观测值转换为曲线并表示傅立叶级数的系数
plt.subplots(figsize=(10, 8))
pd.plotting.andrews_curves(iris_local, 'species', colormap='cool')
plt.show()

# 平行坐标可视化
plt.figure(figsize=(10, 8))
pd.plotting.parallel_coordinates(iris_local, 'species', colormap='brg')
plt.show()

# 基于花萼和花瓣做线性回归的可视化
g = sns.lmplot(data=iris_local, x='sepal width (cm)', y='sepal length (cm)', palette=antV, hue='species')
plt.show()

g = sns.lmplot(data=iris_local, x='petal width (cm)', y='petal length (cm)', palette=antV, hue='species')
plt.show()

# 热图：不同特征之间的相关性
fig = plt.gcf()
fig.set_size_inches(12, 8)
sns.heatmap(iris_local.corr(), annot=True, cmap='GnBu', linewidths=1, linecolor='k',
            square=True, mask=False, vmin=-1, vmax=1, cbar_kws={"orientation": "vertical"}, cbar=True)
plt.show()
