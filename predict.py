from __future__ import annotations

import argparse
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "model.joblib"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict IMDB review sentiment.")
    parser.add_argument("text", help="Review text to classify.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not MODEL_PATH.exists():
        raise SystemExit("Model artifact not found. Run `python train.py` first.")

    model = joblib.load(MODEL_PATH)
    label = int(model.predict([args.text])[0])
    probabilities = model.predict_proba([args.text])[0]
    sentiment = "positive" if label == 1 else "negative"

    print(f"sentiment={sentiment}")
    print(f"negative_probability={probabilities[0]:.4f}")
    print(f"positive_probability={probabilities[1]:.4f}")


if __name__ == "__main__":
    main()

