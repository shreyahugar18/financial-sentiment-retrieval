
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


def train_baseline():

    print("Loading cleaned dataset...")

    df = pd.read_csv(
        "data/processed/financial_phrasebank_clean.csv"
    )

    X = df["sentence"]
    y = df["label_id"]

    # Split dataset: 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # Build ML pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    print("\nTraining Logistic Regression...")

    model.fit(X_train, y_train)

    print("Training completed!")

    # Predictions
    predictions = model.predict(X_test)

    # Evaluation
    print("\nACCURACY:")
    print(accuracy_score(y_test, predictions))

    print("\nMACRO F1 SCORE:")
    print(f1_score(y_test, predictions, average="macro"))

    print("\nCLASSIFICATION REPORT:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=["Negative", "Neutral", "Positive"],
            zero_division=0
        )
    )

    print("\nCONFUSION MATRIX:")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1, 2]
        )
    )

    # Save trained model
    model_path = Path(
        "models/tfidf_logistic_regression.joblib"
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)

    print("\nModel saved to:", model_path)


if __name__ == "__main__":
    train_baseline()
