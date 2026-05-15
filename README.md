# IMDB Sentiment MLP

Small neural-network sentiment classifier for the 2026 machine learning course task.

The project trains an `sklearn.neural_network.MLPClassifier` on TF-IDF vectors from IMDB reviews, then uploads the generated model artifacts to Hugging Face through GitHub Actions.

## Links

- GitHub: https://github.com/ceilf6/imdb-sentiment-mlp
- Hugging Face: https://huggingface.co/ceilf6/imdb-sentiment-mlp

## Local Usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
python predict.py "This movie is great and deeply moving."
```

Training writes these files under `artifacts/`:

- `model.joblib`
- `vectorizer.joblib`
- `metrics.json`
- `README.md`

## CI/CD

The workflow in `.github/workflows/train-and-upload.yml` runs on pushes to `main` and on manual dispatch. It trains the model from the checked-in dataset and uploads `artifacts/` to Hugging Face using the `HF_TOKEN` repository secret.

