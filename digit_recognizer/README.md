# Handwritten Digit Recognizer

Trains a neural network to recognize handwritten digits (0-9). Runs
completely offline using sklearn's built-in `load_digits` dataset — no
downloads, no big installs.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python digit_recognizer.py
```

## What it does

1. Loads 1,797 8x8 grayscale digit images (built into sklearn).
2. Splits into train/test sets.
3. Trains an MLP (small neural network) to classify digits 0-9.
4. Prints accuracy + a classification report.
5. Saves the trained model to `digit_model.pkl`.
6. Saves two images: `sample_predictions.png` (predictions vs true
   labels) and `confusion_matrix.png`.

Expect ~97-98% test accuracy out of the box.

## Want the "real" MNIST + a true CNN?

The bottom of `digit_recognizer.py` has a commented-out block showing
how to swap in the full 28x28 MNIST dataset with TensorFlow/Keras and
a proper Convolutional Neural Network, if you have internet access and
want to install `tensorflow`.

## Using the saved model later

```python
import joblib
model = joblib.load("digit_model.pkl")
scaler = joblib.load("digit_scaler.pkl")

# X_new should be shape (n_samples, 64) - flattened 8x8 images
X_new_scaled = scaler.transform(X_new)
predictions = model.predict(X_new_scaled)
```
