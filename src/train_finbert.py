
import pandas as pd
import torch

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


MODEL_NAME = "ProsusAI/finbert"
BATCH_SIZE = 16


def train_finbert():

    print("Loading cleaned dataset...")

    df = pd.read_csv(
        "data/processed/financial_phrasebank_clean.csv"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        df["sentence"],
        df["label_id"],
        test_size=0.20,
        random_state=42,
        stratify=df["label_id"]
    )

    print("Test records:", len(X_test))

    device = torch.device("cpu")
    print("\nUsing device:", device)

    print("\nLoading FinBERT tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading pretrained FinBERT model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    model.to(device)
    model.eval()

    # FinBERT labels differ from our dataset labels.
    model_label_to_dataset_id = {
        "negative": 0,
        "neutral": 1,
        "positive": 2
    }

    id_to_dataset_id = {}

    for model_id, label in model.config.id2label.items():

        label = label.lower()

        if label not in model_label_to_dataset_id:
            raise ValueError(f"Unknown FinBERT label: {label}")

        id_to_dataset_id[int(model_id)] = (
            model_label_to_dataset_id[label]
        )

    predictions = []

    print("\nRunning FinBERT inference...")

    for start in range(0, len(X_test), BATCH_SIZE):

        batch_texts = X_test.iloc[
            start:start + BATCH_SIZE
        ].tolist()

        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            outputs = model(**inputs)

            batch_predictions = torch.argmax(
                outputs.logits,
                dim=1
            ).tolist()

        predictions.extend(
            id_to_dataset_id[pred]
            for pred in batch_predictions
        )

        print(
            f"Processed {min(start + BATCH_SIZE, len(X_test))}"
            f"/{len(X_test)}"
        )

    # Evaluation
    y_true = y_test.tolist()

    print("\nFINBERT ACCURACY:")
    print(accuracy_score(y_true, predictions))

    print("\nFINBERT MACRO F1:")
    print(f1_score(
        y_true,
        predictions,
        average="macro"
    ))

    print("\nCLASSIFICATION REPORT:")

    print(classification_report(
        y_true,
        predictions,
        labels=[0, 1, 2],
        target_names=["Negative", "Neutral", "Positive"],
        zero_division=0
    ))

    print("\nCONFUSION MATRIX:")

    print(confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1, 2]
    ))

    # Save predictions
    results = pd.DataFrame({
        "sentence": X_test.tolist(),
        "actual_label": y_true,
        "predicted_label": predictions
    })

    output_path = Path("results/finbert_predictions.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_path, index=False)

    print("\nPredictions saved to:", output_path)


if __name__ == "__main__":
    train_finbert()
