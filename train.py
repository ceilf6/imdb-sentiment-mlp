from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "imdb_top_500.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
VECTORIZER_PATH = ARTIFACTS_DIR / "vectorizer.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
MODEL_CARD_PATH = ARTIFACTS_DIR / "README.md"

RANDOM_STATE = 42
REPO_ID = "ceilf6/imdb-sentiment-mlp"


def load_data() -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(DATA_PATH)
    required_columns = {"text", "label"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].astype(int)

    return df["text"].astype(str), df["label"]


def build_pipeline() -> Pipeline:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_features=5000,
        sublinear_tf=True,
    )
    classifier = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.0005,
        batch_size=32,
        learning_rate_init=0.001,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("mlp", classifier),
        ]
    )


def write_model_card(metrics: dict) -> None:
    accuracy_pct = metrics["accuracy"] * 100
    MODEL_CARD_PATH.write_text(
        f"""---
license: mit
language:
- en
tags:
- sentiment-analysis
- imdb
- scikit-learn
- mlp
- text-classification
pipeline_tag: text-classification
---

# IMDB Sentiment MLP

This model is a course project for IMDB movie-review sentiment classification.

It uses a TF-IDF text representation followed by a small `scikit-learn` MLP neural network.

## Metrics

- Accuracy: {accuracy_pct:.2f}%
- Train samples: {metrics["train_size"]}
- Test samples: {metrics["test_size"]}
- Dataset: `imdb_top_500.csv`
- Labels: `0 = negative`, `1 = positive`

## Files

- `model.joblib`: full scikit-learn pipeline
- `vectorizer.joblib`: standalone TF-IDF vectorizer
- `metrics.json`: training and evaluation metrics

## Example

```python
import joblib

model = joblib.load("model.joblib")
prediction = model.predict(["This movie is great and deeply moving."])[0]
print("positive" if prediction == 1 else "negative")
```
""",
        encoding="utf-8",
    )


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    texts, labels = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        target_names=["negative", "positive"],
        output_dict=True,
        zero_division=0,
    )

    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(pipeline.named_steps["tfidf"], VECTORIZER_PATH)

    metrics = {
        "repo_id": REPO_ID,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(DATA_PATH.relative_to(ROOT)),
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
        "accuracy": float(accuracy),
        "model": {
            "feature_extractor": "TfidfVectorizer",
            "classifier": "MLPClassifier",
            "hidden_layer_sizes": [64, 32],
            "activation": "relu",
            "max_features": 5000,
            "ngram_range": [1, 2],
            "random_state": RANDOM_STATE,
        },
        "classification_report": report,
    }
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_model_card(metrics)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Wrote artifacts to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()

