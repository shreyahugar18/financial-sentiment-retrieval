
import pandas as pd
from pathlib import Path


def preprocess_dataset():

    input_path = Path("data/raw/financial_phrasebank.csv")
    output_path = Path("data/processed/financial_phrasebank_clean.csv")

    print("Loading dataset...")

    df = pd.read_csv(input_path)

    print("Original records:", len(df))

    # Remove missing values
    df = df.dropna(subset=["sentence", "label"])

    # Remove leading and trailing spaces
    df["sentence"] = df["sentence"].str.strip()
    df["label"] = df["label"].str.strip().str.lower()

    # Remove empty sentences
    df = df[df["sentence"] != ""]

    # Remove duplicate records
    before = len(df)
    df = df.drop_duplicates(subset=["sentence"])
    print("Duplicates removed:", before - len(df))

    # Encode sentiment labels
    label_mapping = {
        "negative": 0,
        "neutral": 1,
        "positive": 2
    }

    df["label_id"] = df["label"].map(label_mapping)

    # Verify labels
    if df["label_id"].isna().any():
        raise ValueError("Unexpected sentiment labels found!")

    # Save cleaned dataset
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("\nPreprocessing completed!")
    print("Final records:", len(df))
    print("\nFinal sentiment distribution:")
    print(df["label"].value_counts())

    print("\nEncoded label distribution:")
    print(df["label_id"].value_counts().sort_index())

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    preprocess_dataset()
