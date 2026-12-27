"""
Dog vs Cat Image Classifier
Author: Isata Dionne Koroma
Description: Build a simple neural network
to classify dog and cat images.
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import cifar10

# Set random seeds for reproducibility
keras.utils.set_random_seed(42)
tf.config.experimental.enable_op_determinism()

# Check the environment
print("TensorFlow version:", tf.__version__)
print("Keras version:", keras.__version__)
print("GPU available:", tf.config.list_physical_devices("GPU"))

# Step 2: Loading and Preparing the Data

print("\nLoading CIFAR-10 dataset...")

(x_train_full, y_train_full), (x_test_full, y_test_full) = cifar10.load_data()

print("Training images:", x_train_full.shape)
print("Test images:", x_test_full.shape)
print("Training labels:", y_train_full.shape)
print("Test labels:", y_test_full.shape)

# Filter cats (class 3) and dogs (class 5)

cat_class = 3
dog_class = 5

# Filter training data
train_mask = (y_train_full.flatten() == cat_class) | (
    y_train_full.flatten() == dog_class
)

x_train = x_train_full[train_mask]
y_train = y_train_full[train_mask]

# Filter test data
test_mask = (y_test_full.flatten() == cat_class) | (
    y_test_full.flatten() == dog_class
)

x_test = x_test_full[test_mask]
y_test = y_test_full[test_mask]

# Convert labels: cat = 0, dog = 1
y_train = np.where(y_train == cat_class, 0, 1)
y_test = np.where(y_test == cat_class, 0, 1)

# Check filtered dataset
print("\nFiltered dataset:")
print("Training images:", x_train.shape)
print("Test images:", x_test.shape)

print("Training cats:", (y_train == 0).sum())
print("Training dogs:", (y_train == 1).sum())
print("Test cats:", (y_test == 0).sum())
print("Test dogs:", (y_test == 1).sum())

# Normalize pixel values to [0, 1]

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Verify normalization
print("\nNormalized pixel values:")
print("Minimum:", x_train.min())
print("Maximum:", x_train.max())

# Flatten images for the neural network

x_train_flat = x_train.reshape(x_train.shape[0], -1)
x_test_flat = x_test.reshape(x_test.shape[0], -1)

# Verify flattened shapes
print("\nFlattened dataset:")
print("Training shape:", x_train_flat.shape)
print("Test shape:", x_test_flat.shape)

# Visualize sample training images

fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for i in range(10):
    row = i // 5
    col = i % 5

    axes[row, col].imshow(x_train[i])

    label = "Cat" if y_train[i, 0] == 0 else "Dog"

    axes[row, col].set_title(label)
    axes[row, col].axis("off")

plt.tight_layout()

plt.savefig("sample_images.png", dpi=150, bbox_inches="tight")

print("\nSaved sample images to sample_images.png")

plt.close()

# Step 3: Building the Neural Network

print("\nBUILDING NEURAL NETWORK")

model = keras.Sequential([
    keras.Input(shape=(3072,)),
    layers.Dense(128, activation="relu", name="hidden_layer_1"),
    layers.Dense(64, activation="relu", name="hidden_layer_2"),
    layers.Dense(1, activation="sigmoid", name="output_layer")
])

# Display model architecture
model.summary()

# Compile the model

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Count model parameters
total_params = model.count_params()

print(f"\nTotal parameters: {total_params:,}")
print("Model compiled successfully!")

# Step 4: Training the Model

print("\nTRAINING THE MODEL")

EPOCHS = 20
BATCH_SIZE = 32

print(f"Training for {EPOCHS} epochs")
print(f"Batch size: {BATCH_SIZE}")

history = model.fit(
    x_train_flat,
    y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.2,
    verbose=1
)

print("\nTraining complete!")

# Step 5: Evaluating the Model

print("\nEVALUATING THE MODEL")

test_loss, test_accuracy = model.evaluate(
    x_test_flat,
    y_test,
    verbose=0
)

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Make predictions on test data
predictions = model.predict(x_test_flat, verbose=0)

predicted_classes = (predictions > 0.5).astype(int).flatten()

# Calculate accuracy manually
correct = (predicted_classes == y_test.flatten()).sum()
total = len(y_test)

print(f"Correct predictions: {correct}/{total}")
print(f"Manual accuracy: {correct / total * 100:.2f}%")

# Visualize training history

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

epochs_range = range(1, EPOCHS + 1)

# Plot accuracy
axes[0].plot(
    epochs_range, history.history["accuracy"],
    label="Training Accuracy"
)
axes[0].plot(
    epochs_range, history.history["val_accuracy"],
    label="Validation Accuracy"
)

axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Model Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot loss
axes[1].plot(
    epochs_range, history.history["loss"],
    label="Training Loss"
)
axes[1].plot(
    epochs_range, history.history["val_loss"],
    label="Validation Loss"
)

axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].set_title("Model Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    "training_history.png",
    dpi=150,
    bbox_inches="tight"
)

print("\nSaved training history to training_history.png")

plt.close()

# Visualize sample predictions

print("\nSAMPLE PREDICTIONS")

fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for i in range(10):
    row = i // 5
    col = i % 5

    pred = predictions[i, 0]

    pred_class = "Dog" if pred > 0.5 else "Cat"
    actual = "Dog" if y_test[i, 0] == 1 else "Cat"

    confidence = pred if pred > 0.5 else 1 - pred

    is_correct = pred_class == actual

    color = "green" if is_correct else "red"

    axes[row, col].imshow(x_test[i])

    axes[row, col].set_title(
        f"Predicted: {pred_class} ({confidence:.0%})\n"
        f"Actual: {actual}",
        color=color
    )

    axes[row, col].axis("off")

plt.tight_layout()

plt.savefig(
    "sample_predictions.png",
    dpi=150,
    bbox_inches="tight"
)

print("Saved sample predictions to sample_predictions.png")

plt.close()

# Step 6: Exporting Model Weights

import os

print("\nEXPORTING MODEL WEIGHTS")

# Create directory for saved models
os.makedirs("saved_models", exist_ok=True)

# Save the full model
model_path = "saved_models/dog_cat_classifier.keras"
model.save(model_path)

print(f"Saved full model to: {model_path}")

# Save model weights only
weights_path = "saved_models/dog_cat_classifier.weights.h5"
model.save_weights(weights_path)

print(f"Saved model weights to: {weights_path}")

# Verify the saved model

print("\nVERIFYING SAVED MODEL")

loaded_model = keras.models.load_model(model_path)

loaded_loss, loaded_accuracy = loaded_model.evaluate(
    x_test_flat,
    y_test,
    verbose=0
)

print(f"Original accuracy: {test_accuracy * 100:.2f}%")
print(f"Loaded model accuracy: {loaded_accuracy * 100:.2f}%")

accuracy_match = abs(loaded_accuracy - test_accuracy) < 0.001

print("Accuracy match:", accuracy_match)

# Verify saved files
print("Full model exists:", os.path.isfile(model_path))
print("Weights file exists:", os.path.isfile(weights_path))

# Step 7: Hyperparameter Experimentation

import csv

print("\nHYPERPARAMETER EXPERIMENTS")

experiments = [
    ("Baseline", 128, 64, 20, 32),
    ("Fewer epochs", 128, 64, 10, 32),
    ("Larger batch", 128, 64, 20, 64),
    ("More neurons", 256, 64, 20, 32)
]

results = []

for name, neurons1, neurons2, epochs, batch_size in experiments:

    keras.backend.clear_session()
    keras.utils.set_random_seed(42)

    print(f"\nRunning experiment: {name}")

    experiment_model = keras.Sequential([
        keras.Input(shape=(3072,)),
        layers.Dense(neurons1, activation="relu"),
        layers.Dense(neurons2, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])

    experiment_model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    experiment_history = experiment_model.fit(
        x_train_flat,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        verbose=0
    )

    train_acc = experiment_history.history["accuracy"][-1]
    val_acc = experiment_history.history["val_accuracy"][-1]

    results.append([
        name, neurons1, neurons2, epochs,
        batch_size, train_acc, val_acc
    ])

    print(f"Training accuracy: {train_acc:.2%}")
    print(f"Validation accuracy: {val_acc:.2%}")

# Save experiment results

with open("experiment_results.csv", "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Experiment", "Hidden Layer 1", "Hidden Layer 2",
        "Epochs", "Batch Size",
        "Training Accuracy", "Validation Accuracy"
    ])

    writer.writerows(results)

print("\nExperiment results saved to experiment_results.csv")

best_result = max(results, key=lambda result: result[-1])

print(f"Best experiment: {best_result[0]}")
print(f"Best validation accuracy: {best_result[-1]:.2%}")

# Train and save the selected model

keras.backend.clear_session()
keras.utils.set_random_seed(42)

best_name, n1, n2, epochs, batch_size, _, _ = best_result

best_model = keras.Sequential([
    keras.Input(shape=(3072,)),
    layers.Dense(n1, activation="relu"),
    layers.Dense(n2, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

best_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

best_model.fit(
    x_train_flat,
    y_train,
    epochs=epochs,
    batch_size=batch_size,
    validation_split=0.2,
    verbose=0
)

best_loss, best_accuracy = best_model.evaluate(
    x_test_flat,
    y_test,
    verbose=0
)

print("\nFINAL SELECTED MODEL")
print("Configuration:", best_name)
print(f"Final test accuracy: {best_accuracy:.2%}")
print(f"Final test loss: {best_loss:.4f}")

best_model.save("saved_models/best_model.keras")
best_model.save_weights(
    "saved_models/best_model.weights.h5"
)

print("Selected model and weights saved successfully!")