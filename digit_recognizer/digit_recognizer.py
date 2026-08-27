"""
Handwritten Digit Recognizer
-----------------------------
Trains a neural network to recognize handwritten digits (0-9).

Uses sklearn's built-in `load_digits` dataset (1,797 8x8 images) so it
runs 100% OFFLINE - no download needed. This is the easiest way to get
a working digit recognizer with zero setup friction.

Want the "real" MNIST (28x28, 70,000 images) + a true CNN instead?
See the "UPGRADE TO REAL MNIST" section at the bottom of this file.

Usage:
    python digit_recognizer.py
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib


def main():
    print("Loading digits dataset (built-in, no download needed)...")
    digits = load_digits()
    X, y = digits.data, digits.target
    print(f"Dataset shape: {X.shape} | Classes: {np.unique(y)}")

    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features (helps the neural net converge faster)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train a small neural network (Multi-Layer Perceptron)
    print("Training neural network...")
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=300,
        random_state=42,
    )
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Save the trained model + scaler so you can reuse it later
    joblib.dump(model, "digit_model.pkl")
    joblib.dump(scaler, "digit_scaler.pkl")
    print("Saved trained model to digit_model.pkl")

    # Visualize a few predictions
    show_sample_predictions(X_test, y_test, y_pred)

    # Show confusion matrix
    show_confusion_matrix(y_test, y_pred)


def show_sample_predictions(X_test, y_test, y_pred, n=10):
    fig, axes = plt.subplots(2, 5, figsize=(10, 5))
    for i, ax in enumerate(axes.flat):
        img = X_test[i].reshape(8, 8)
        ax.imshow(img, cmap="gray")
        color = "green" if y_test[i] == y_pred[i] else "red"
        ax.set_title(f"True: {y_test[i]} Pred: {y_pred[i]}", color=color, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("sample_predictions.png", dpi=120)
    print("Saved sample_predictions.png")
    plt.close()


def show_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(10))
    plt.yticks(range(10))
    for i in range(10):
        for j in range(10):
            plt.text(j, i, cm[i, j], ha="center", va="center",
                      color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=120)
    print("Saved confusion_matrix.png")
    plt.close()


if __name__ == "__main__":
    main()


# ============================================================
# UPGRADE TO REAL MNIST (28x28 images, 70,000 samples, true CNN)
# ============================================================
# If you have internet access and want the "textbook" version:
#
#   pip install tensorflow
#
#   import tensorflow as tf
#   from tensorflow.keras import layers, models
#
#   (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
#   X_train, X_test = X_train / 255.0, X_test / 255.0
#   X_train = X_train.reshape(-1, 28, 28, 1)
#   X_test = X_test.reshape(-1, 28, 28, 1)
#
#   model = models.Sequential([
#       layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
#       layers.MaxPooling2D((2, 2)),
#       layers.Conv2D(64, (3, 3), activation="relu"),
#       layers.MaxPooling2D((2, 2)),
#       layers.Flatten(),
#       layers.Dense(64, activation="relu"),
#       layers.Dense(10, activation="softmax"),
#   ])
#   model.compile(optimizer="adam",
#                 loss="sparse_categorical_crossentropy",
#                 metrics=["accuracy"])
#   model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))
# ============================================================
