
import urllib.request
import zipfile
from pathlib import Path
import pandas as pd


DATA_URL = (
    "https://huggingface.co/datasets/takala/"
    "financial_phrasebank/resolve/main/"
    "data/FinancialPhraseBank-v1.0.zip"
)

RAW_DIR = Path("data/raw")
EXTRACT_DIR = RAW_DIR / "financial_phrasebank"


def load_financial_phrasebank():

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = RAW_DIR / "financial_phrasebank.zip"

    # Download dataset
    if not zip_path.exists():
        print("Downloading Financial PhraseBank...")

        urllib.request.urlretrieve(DATA_URL, zip_path)

        print("Download completed!")

    # Extract ZIP file
    print("\nExtracting dataset...")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)

    # Locate the 50% agreement dataset
    dataset_file = None

    for file in EXTRACT_DIR.rglob("*"):
        if file.name.lower() == "sentences_50agree.txt":
            dataset_file = file
            break

    if dataset_file is None:
        raise FileNotFoundError(
            "Sentences_50Agree.txt was not found in the ZIP."
        )

    # Read financial statements
    records = []

    with open(dataset_file, "r", encoding="iso-8859-1") as f:
        for line in f:
            line = line.strip()

            if "@" not in line:
                continue

            sentence, sentiment = line.rsplit("@", 1)

            records.append({
                "sentence": sentence.strip(),
                "label": sentiment.strip().lower()
            })

    df = pd.DataFrame(records)

    # Save processed dataset
    output_path = RAW_DIR / "financial_phrasebank.csv"

    df.to_csv(output_path, index=False)

    print("\nDataset loaded successfully!")

    print("\nFirst five records:")
    print(df.head())

    print("\nDataset shape:")
    print(df.shape)

    print("\nSentiment distribution:")
    print(df["label"].value_counts())

    print("\nMissing values:")
    print(df.isnull().sum())

    print(f"\nDataset saved to: {output_path}")


if __name__ == "__main__":
    load_financial_phrasebank()
