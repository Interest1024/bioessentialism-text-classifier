import pandas as pd
from datasets import Dataset, ClassLabel

def load_corpus_as_hf_dataset(csv_path: str = "data/bioessentialism_corpus.csv"):
    """
    Load corpus CSV using pandas, convert it into a Hugging Face Dataset object,
    and map standard classification labels (ClassLabel).
    """
    # 1. Load and clean data with pandas
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["text", "gold_label"])
    
    # 2. Convert to Hugging Face Dataset
    hf_dataset = Dataset.from_pandas(df)
    
    # 3. Cast string labels to standard ClassLabel features for downstream training and evaluation
    label_names = ["Bioessentialism", "Non-Essentialism", "Neutral"]
    hf_dataset = hf_dataset.cast_column("gold_label", ClassLabel(names=label_names))

    """
    print(hf_dataset)
    for i in range(hf_dataset.num_rows):
        print(f"No {i}: {hf_dataset[i]}")
    """

    return df, hf_dataset

if __name__ == "__main__":
    # Run local smoke test
    df, ds = load_corpus_as_hf_dataset()
    print("Pandas DataFrame Shape:", df.shape)
    print("Hugging Face Dataset Features:", ds.features)