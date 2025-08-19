import numpy as np
import tensorflow as tf
from sklearn.decomposition import PCA
import kaiwu as kw
from sklearn.metrics import accuracy_score
from tensorflow.keras import datasets, layers, models

# 加载 MNIST 数据集
print("加载 MNIST 数据集...")
(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()

# 预处理数据
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = np.expand_dims(x_train, axis=-1)  # 扩展通道维度
x_test = np.expand_dims(x_test, axis=-1)

# 转换标签为 one-hot 编码
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)

# 构建 CNN 模型
print("构建 CNN 模型...")
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 训练 CNN 模型
print("训练 CNN 模型...")
model.fit(x_train, y_train, epochs=5, batch_size=64, validation_data=(x_test, y_test))

# 在测试集上评估模型
y_pred = model.predict(x_test)
initial_accuracy = accuracy_score(np.argmax(y_test, axis=1), np.argmax(y_pred, axis=1))
print(f"模型准确率: {initial_accuracy * 100:.2f}%")

# 将 CNN 模型的优化问题转化为 QUBO
def cnn_qubo(model, n_components=50):
    """
    将 CNN 模型的训练问题转化为 QUBO 问题，并对模型权重进行降维。
    """
    weights = model.get_weights()

    # 收集每一层的权重，并进行展平
    flattened_weights = []
    for layer_weights in weights:
        if len(layer_weights.shape) > 1:  # 对权重进行展平
            flattened_weights.append(layer_weights.flatten())
        else:
            flattened_weights.append(layer_weights)  # 偏置项不展平

    # 找出最大长度，用于填充
    max_len = max(len(w) for w in flattened_weights)
    padded_weights = np.array([np.pad(w, (0, max_len - len(w))) for w in flattened_weights])

    # 动态调整 n_components
    n_components = min(n_components, min(padded_weights.shape))

    # 使用 PCA 对权重进行降维
    pca = PCA(n_components=n_components)
    reduced_weights = pca.fit_transform(padded_weights)

    # 构建 QUBO 矩阵
    qubo_matrix_size = reduced_weights.shape[1]
    qubo_matrix = np.zeros((qubo_matrix_size, qubo_matrix_size))

    for i in range(qubo_matrix_size):
        for j in range(qubo_matrix_size):
            qubo_matrix[i, j] = np.dot(reduced_weights[:, i], reduced_weights[:, j])  # 简单示例

    return qubo_matrix

# 将模型权重转化为 QUBO
print("将 CNN 模型训练问题转化为 QUBO，并求解...")
qubo_matrix = cnn_qubo(model)

# 使用 Kaiwu SDK 求解 QUBO
sa_solver = kw.classical.SimulatedAnnealingOptimizer(
    initial_temperature=100, alpha=0.95, cutoff_temperature=0.001, iterations_per_t=50
)

# 求解 QUBO
solution = sa_solver.solve(qubo_matrix)

# 输出 QUBO 解
print("QUBO 求解完成，解如下：")
print(solution)

# 输出模型分类结果
print("模型分类结果（前 30 张图片）：")
y_pred_labels = np.argmax(y_pred, axis=1)  # 模型的预测结果
y_true_labels = np.argmax(y_test, axis=1)  # 实际标签
for i in range(30):  # 输出前 30 张图片的分类结果
    print(f"图片 {i + 1}: 实际数字={y_true_labels[i]}, 预测数字={y_pred_labels[i]}")