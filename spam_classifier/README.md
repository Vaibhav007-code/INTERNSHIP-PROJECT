# Spam Email/SMS Classifier

Trains a Naive Bayes model to classify messages as **spam** or **ham**
(not spam). Runs completely offline using an embedded dataset
(`dataset.csv`, 100 hand-picked example messages) — no download needed.

## Setup

```bash
pip install -r requirements.txt
```

## Run — train + evaluate

```bash
python spam_classifier.py
```

This trains the model, prints accuracy + a classification report, saves
the trained model, and runs two demo predictions.

## Run — classify your own message

```bash
python spam_classifier.py "Congratulations, you won a free prize! Click now!"
```

## What it does

1. Loads `dataset.csv` (message + label columns).
2. Converts text to TF-IDF vectors.
3. Trains a Multinomial Naive Bayes classifier.
4. Prints accuracy, classification report, and confusion matrix.
5. Saves `spam_model.pkl` and `spam_vectorizer.pkl` for reuse.

## Want a bigger, more realistic dataset?

The included 100-message dataset is enough to see the technique work
end-to-end. For a more robust model, swap in the classic **SMS Spam
Collection Dataset** (5,574 real messages) from the UCI Machine
Learning Repository or Kaggle — just replace `dataset.csv` with a file
that has the same two columns: `label` (spam/ham) and `message`.

## Using the saved model later

```python
import joblib
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("spam_vectorizer.pkl")

vec = vectorizer.transform(["your message here"])
prediction = model.predict(vec)[0]
```
