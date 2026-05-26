import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Load datasets
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# Labels
fake["label"] = 0
true["label"] = 1

# Combine datasets
df = pd.concat([fake, true])

# Shuffle data
df = df.sample(frac=1, random_state=42)

# Features + labels
X = df["text"]
y = df["label"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model pipeline
pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            max_df=0.7,
            min_df=2,
            ngram_range=(1, 2)
        )
    ),
    (
        "model",
        LogisticRegression(max_iter=500)
    )
])

# Train
pipeline.fit(X_train, y_train)

# Accuracy
pred = pipeline.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))

# Save model
joblib.dump(
    pipeline.named_steps["model"],
    "model.pkl"
)

joblib.dump(
    pipeline.named_steps["tfidf"],
    "vectorizer.pkl"
)

print("Model files created successfully!")