
import pandas as pd
from pathlib import Path


def compare_models():

    results = {
        "Model": [
            "TF-IDF + Logistic Regression",
            "FinBERT"
        ],
        "Accuracy": [
            0.74,
            0.875
        ],
        "Macro F1": [
            0.71,
            0.8674
        ]
    }

    df = pd.DataFrame(results)

    print("\nMODEL COMPARISON")
    print(df.to_string(index=False))

    output_path = Path("results/model_comparison.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    print("\nComparison saved to:", output_path)


if __name__ == "__main__":
    compare_models()
