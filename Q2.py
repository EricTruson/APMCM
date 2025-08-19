import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import kaiwu as kw

# 1. Load Iris dataset
iris = datasets.load_iris()
iris_local = pd.DataFrame(data=iris.data, columns=iris.feature_names)
iris_local['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# 2. Data preprocessing: Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(iris.data)

# 3. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, iris.target, test_size=0.3, random_state=42)

# 4. Train SVM model
svm = SVC(kernel='linear', random_state=42)
svm.fit(X_train, y_train)

# 5. Get decision function from SVM model (used for QUBO construction)
decision_function = svm.decision_function(X_train)

# 6. Convert SVM model output to QUBO problem
# Here, decision_function is assumed to be the decision values of a linear model, used as input for the QUBO matrix.
qubo_matrix = np.outer(decision_function, decision_function)  # Example: Generate a simple QUBO matrix

# 7. Solve QUBO problem using simulated annealing
sa_optimizer = kw.classical.SimulatedAnnealingOptimizer(
    initial_temperature=100,
    alpha=0.99,
    cutoff_temperature=0.001,
    iterations_per_t=10,
    size_limit=10
)

# 8. Solve QUBO problem
sa_solution = sa_optimizer.solve(qubo_matrix)

# 9. Evaluate results
y_pred = np.argmax(sa_solution, axis=1)  # Example: Choose the maximum value as prediction
accuracy = np.sum(y_pred == y_test) / len(y_test)

# Output classification accuracy
print("Model classification accuracy:", svm.score(X_test, y_test))


# 10. Visualization section

# Set color theme
antV = ['#1890FF', '#2FC25B', '#FACC14', '#223273', '#8543E0', '#13C2C2', '#3436c7', '#F04864']

# Draw Violinplot
f, axes = plt.subplots(2, 2, figsize=(8, 8), sharex=True)
sns.despine(left=True)

sns.violinplot(x='species', y='sepal length (cm)', data=iris_local, palette=antV, ax=axes[(0, 0)])
sns.violinplot(x='species', y='sepal width (cm)', data=iris_local, palette=antV, ax=axes[(0, 1)])
sns.violinplot(x='species', y='petal length (cm)', data=iris_local, palette=antV, ax=axes[(1, 0)])
sns.violinplot(x='species', y='petal width (cm)', data=iris_local, palette=antV, ax=axes[(1, 1)])

plt.show()

# Draw Pointplot
f, axes = plt.subplots(2, 2, figsize=(8, 8), sharex=True)
sns.despine(left=True)

sns.pointplot(x='species', y='sepal length (cm)', data=iris_local, color=antV[0], ax=axes[0, 0])
sns.pointplot(x='species', y='sepal width (cm)', data=iris_local, color=antV[0], ax=axes[0, 1])
sns.pointplot(x='species', y='petal length (cm)', data=iris_local, color=antV[0], ax=axes[1, 0])
sns.pointplot(x='species', y='petal width (cm)', data=iris_local, color=antV[0], ax=axes[1, 1])

plt.show()

# Generate a pairplot of relationships between features
g = sns.pairplot(data=iris_local, palette=antV, hue='species')
plt.show()

# Use Andrews Curves to transform each multivariate observation into a curve representing Fourier coefficients
plt.subplots(figsize=(10, 8))
pd.plotting.andrews_curves(iris_local, 'species', colormap='cool')
plt.show()

# Parallel coordinates visualization
plt.figure(figsize=(10, 8))
pd.plotting.parallel_coordinates(iris_local, 'species', colormap='brg')
plt.show()

# Visualize linear regression based on sepals and petals
g = sns.lmplot(data=iris_local, x='sepal width (cm)', y='sepal length (cm)', palette=antV, hue='species')
plt.show()

g = sns.lmplot(data=iris_local, x='petal width (cm)', y='petal length (cm)', palette=antV, hue='species')
plt.show()

# Heatmap: Correlation between different features
fig = plt.gcf()
fig.set_size_inches(12, 8)
sns.heatmap(iris_local.corr(), annot=True, cmap='GnBu', linewidths=1, linecolor='k',
            square=True, mask=False, vmin=-1, vmax=1, cbar_kws={"orientation": "vertical"}, cbar=True)
plt.show()
