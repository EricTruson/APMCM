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

# 5. 获取SVM模型的决策函数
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

# 可视化部分
antV = ['#1890FF', '#2FC25B', '#FACC14']  # 限制为 3 个颜色

# 绘制 Violinplot
f, axes = plt.subplots(2, 2, figsize=(8, 8), sharex=True)
sns.despine(left=True)

# 绘制每个小提琴图并添加标签
sns.violinplot(x='species', y='sepal length (cm)', data=iris_local, hue='species', palette=antV, ax=axes[(0, 0)], legend=False)
axes[(0, 0)].set_title('Sepal Length (cm)')
axes[(0, 0)].set_ylabel('Sepal Length (cm)')
axes[(0, 0)].set_xlabel('')
axes[(0, 0)].tick_params(axis='x', labelsize=0)  # 去掉 x 轴标签
axes[(0, 0)].set_yticks(axes[(0, 0)].get_yticks()[::3])  # 每隔三行显示 y 轴刻度

sns.violinplot(x='species', y='sepal width (cm)', data=iris_local, hue='species', palette=antV, ax=axes[(0, 1)], legend=False)
axes[(0, 1)].set_title('Sepal Width (cm)')
axes[(0, 1)].set_ylabel('Sepal Width (cm)')
axes[(0, 1)].set_xlabel('')
axes[(0, 1)].tick_params(axis='x', labelsize=0)  # 去掉 x 轴标签
axes[(0, 1)].set_yticks(axes[(0, 1)].get_yticks()[::3])  # 每隔三行显示 y 轴刻度

sns.violinplot(x='species', y='petal length (cm)', data=iris_local, hue='species', palette=antV, ax=axes[(1, 0)], legend=False)
axes[(1, 0)].set_title('Petal Length (cm)')
axes[(1, 0)].set_ylabel('Petal Length (cm)')
axes[(1, 0)].set_xlabel('')
axes[(1, 0)].tick_params(axis='x', labelsize=0)  # 去掉 x 轴标签
axes[(1, 0)].set_yticks(axes[(1, 0)].get_yticks()[::3])  # 每隔三行显示 y 轴刻度

sns.violinplot(x='species', y='petal width (cm)', data=iris_local, hue='species', palette=antV, ax=axes[(1, 1)], legend=False)
axes[(1, 1)].set_title('Petal Width (cm)')
axes[(1, 1)].set_ylabel('Petal Width (cm)')
axes[(1, 1)].set_xlabel('')
axes[(1, 1)].tick_params(axis='x', labelsize=0)  # 去掉 x 轴标签
axes[(1, 1)].set_yticks(axes[(1, 1)].get_yticks()[::3])  # 每隔三行显示 y 轴刻度

plt.tight_layout()
plt.show()

# 绘制 Pointplot
f, axes = plt.subplots(2, 2, figsize=(8, 8), sharex=True)
sns.despine(left=True)

sns.pointplot(x='species', y='sepal length (cm)', data=iris_local, color=antV[0], ax=axes[0, 0])
axes[0, 0].set_title('Sepal Length (cm)')
axes[0, 0].set_ylabel('Sepal Length (cm)')
axes[0, 0].set_xlabel('')
axes[0, 0].tick_params(axis='x', labelsize=0)  # 去掉 x 轴标签
axes[0, 0].set_yticks(axes[0, 0].get_yticks()[::3])  # 每隔三行显示 y 轴刻度

sns.pointplot(x='species', y='sepal width (cm)', data=iris_local, color=antV[0], ax=axes[0, 1])
axes[0, 1].set_title('Sepal Width (cm)')
axes[0, 1].set_ylabel('Sepal Width (cm)')
axes[0, 1].set_xlabel('')
axes[0, 1].tick_params(axis='x', labelsize=0)  # 去掉 x 轴标签
axes[0, 1].set_yticks(axes[0, 1].get_yticks()[::3])  # 每隔三行显示 y 轴刻度

sns.pointplot(x='species', y='petal length (cm)', data=iris_local, color=antV[0], ax=axes[1, 0])
axes[1, 0].set_title('Petal Length (cm)')
axes[1, 0].set_ylabel('Petal Length (cm)')
axes[1, 0].set_xlabel('')
axes[1, 0].tick_params(axis='x', labelsize=0)  # 去掉 x 轴标签
axes[1, 0].set_yticks(axes[1, 0].get_yticks()[::3])  # 每隔三行显示 y 轴刻度

sns.pointplot(x='species', y='petal width (cm)', data=iris_local, color=antV[0], ax=axes[1, 1])
axes[1, 1].set_title('Petal Width (cm)')
axes[1, 1].set_ylabel('Petal Width (cm)')
axes[1, 1].set_xlabel('')
axes[1, 1].tick_params(axis='x', labelsize=0)  # 去掉 x 轴标签
axes[1, 1].set_yticks(axes[1, 1].get_yticks()[::3])  # 每隔三行显示 y 轴刻度

plt.tight_layout()
plt.show()

# 生成各特征之间关系的矩阵图
g = sns.pairplot(data=iris_local, palette=antV, hue='species')
plt.show()

# 使用 Andrews Curves
plt.subplots(figsize=(10, 8))
pd.plotting.andrews_curves(iris_local, 'species', colormap='cool')
plt.show()

# 使用平行坐标图
pd.plotting.parallel_coordinates(iris_local, 'species', colormap='brg')
plt.show()

# 热图
fig = plt.gcf()
fig.set_size_inches(12, 8)
sns.heatmap(iris_local.corr(), annot=True, cmap='GnBu', linewidths=1, linecolor='k', square=True, mask=False, vmin=-1, vmax=1, cbar_kws={"orientation": "vertical"})
plt.show()
