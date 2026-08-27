"""
Spam Email/SMS Classifier
--------------------------
Trains a Naive Bayes model to classify messages as spam or ham (not spam).

Uses a small embedded dataset (dataset.csv) so it runs 100% OFFLINE -
no download needed, works immediately after `pip install -r requirements.txt`.

Usage:
    python spam_classifier.py                # train + evaluate
    python spam_classifier.py "your message"  # classify a single message
"""

import sys
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix


MODEL_PATH = "spam_model.pkl"
VECTORIZER_PATH = "spam_vectorizer.pkl"


def train():
    print("Loading dataset...")
    df = pd.read_csv("dataset.csv")
    print(f"Loaded {len(df)} messages ({(df.label == 'spam').sum()} spam / "
          f"{(df.label == 'ham').sum()} ham)")

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
    )

    # Convert text to TF-IDF feature vectors
    vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train Naive Bayes classifier
    print("Training Naive Bayes classifier...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    # Evaluate
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix (rows=true, cols=predicted, order=[ham, spam]):")
    print(confusion_matrix(y_test, y_pred, labels=["ham", "spam"]))

    # Save model + vectorizer for later reuse
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"\nSaved model to {MODEL_PATH} and vectorizer to {VECTORIZER_PATH}")

    return model, vectorizer


def classify(message, model=None, vectorizer=None):
    if model is None or vectorizer is None:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
    vec = vectorizer.transform([message])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    classes = list(model.classes_)
    confidence = proba[classes.index(pred)]
    print(f"\nMessage: {message!r}")
    print(f"Prediction: {pred.upper()} (confidence: {confidence * 100:.1f}%)")
    return pred


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Classify a message passed on the command line
        user_message = " ".join(sys.argv[1:])
        try:
            classify(user_message)
        except FileNotFoundError:
            print("No trained model found. Training first...")
            model, vectorizer = train()
            classify(user_message, model, vectorizer)
    else:
        train()
        # Demo classification on a couple of examples
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        classify("Congratulations! You won a free iPhone, click here to claim now!", model, vectorizer)
        classify("Hey, are we still meeting for coffee tomorrow?", model, vectorizer)
