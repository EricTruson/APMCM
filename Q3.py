import numpy as np
import tensorflow as tf
from sklearn.decomposition import PCA
import kaiwu as kw
from sklearn.metrics import accuracy_score
from tensorflow.keras import datasets, layers, models

# Load MNIST dataset
print("Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()

# Preprocess data
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = np.expand_dims(x_train, axis=-1)  # Expand channel dimension
x_test = np.expand_dims(x_test, axis=-1)

# Convert labels to one-hot encoding
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)

# Build CNN model
print("Building CNN model...")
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

# Train CNN model
print("Training CNN model...")
model.fit(x_train, y_train, epochs=5, batch_size=64, validation_data=(x_test, y_test))

# Evaluate the model on the test set
y_pred = model.predict(x_test)
initial_accuracy = accuracy_score(np.argmax(y_test, axis=1), np.argmax(y_pred, axis=1))
print(f"Model accuracy: {initial_accuracy * 100:.2f}%")

# Convert CNN optimization problem to QUBO
def cnn_qubo(model, n_components=50):
    """
    Convert the CNN model's training problem into a QUBO problem and reduce the dimensionality of weights.
    """
    weights = model.get_weights()

    # Collect weights from each layer and flatten them
    flattened_weights = []
    for layer_weights in weights:
        if len(layer_weights.shape) > 1:  # Flatten weights
            flattened_weights.append(layer_weights.flatten())
        else:
            flattened_weights.append(layer_weights)  # Bias terms are not flattened

    # Find maximum length for padding
    max_len = max(len(w) for w in flattened_weights)
    padded_weights = np.array([np.pad(w, (0, max_len - len(w))) for w in flattened_weights])

    # Dynamically adjust n_components
    n_components = min(n_components, min(padded_weights.shape))

    # Use PCA to reduce dimensionality of weights
    pca = PCA(n_components=n_components)
    reduced_weights = pca.fit_transform(padded_weights)

    # Build QUBO matrix
    qubo_matrix_size = reduced_weights.shape[1]
    qubo_matrix = np.zeros((qubo_matrix_size, qubo_matrix_size))

    for i in range(qubo_matrix_size):
        for j in range(qubo_matrix_size):
            qubo_matrix[i, j] = np.dot(reduced_weights[:, i], reduced_weights[:, j])  # Simplified example

    return qubo_matrix

# Convert model weights to QUBO
print("Converting CNN training problem to QUBO and solving...")
qubo_matrix = cnn_qubo(model)

# Solve QUBO using Kaiwu SDK
sa_solver = kw.classical.SimulatedAnnealingOptimizer(
    initial_temperature=100, alpha=0.95, cutoff_temperature=0.001, iterations_per_t=50
)

# Solve QUBO
solution = sa_solver.solve(qubo_matrix)

# Output QUBO solution
print("QUBO solution completed. Solution:")
print(solution)

# Output model classification results
print("Model classification results (first 30 images):")
y_pred_labels = np.argmax(y_pred, axis=1)  # Model's predicted labels
y_true_labels = np.argmax(y_test, axis=1)  # True labels
for i in range(30):  # Print results for the first 30 images
    print(f"Image {i + 1}: True label={y_true_labels[i]}, Predicted label={y_pred_labels[i]}")
