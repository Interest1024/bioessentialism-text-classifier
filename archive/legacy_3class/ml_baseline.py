import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

LABELS = ["Bioessentialism", "Non-Essentialism", "Neutral"]

def train_and_evaluate_baseline(df: pd.DataFrame, test_size: float = 0.3, random_state: int = 42):
    """
    Train a TF-IDF + LogisticRegression baseline model and evaluate it strictly on a held-out test set.
    """
    X = df["text"]
    y = df["gold_label"]

    # Split into train and test sets using stratified sampling to preserve class proportions.
    # Fall back to non-stratified split if the dataset is too small (test samples < number of classes).
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

    # Build the scikit-learn pipeline
    clf_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=1000)),
        ("clf", LogisticRegression(max_iter=1000, random_state=random_state))
    ])

    # Fit the model
    clf_pipeline.fit(X_train, y_train)

    # Predict on the test set
    y_pred = clf_pipeline.predict(X_test)

    # Compute evaluation metrics
    acc = accuracy_score(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report_dict).transpose()
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    cm_df = pd.DataFrame(cm, index=[f"Actual: {l}" for l in LABELS], columns=[f"Pred: {l}" for l in LABELS])

    # Package test set details for downstream comparative analysis
    test_results_df = pd.DataFrame({
        "text": X_test.values,
        "gold_label": y_test.values,
        "ml_pred": y_pred
    })

    return clf_pipeline, acc, report_df, cm_df, test_results_df

if __name__ == "__main__":
    from archive.legacy_3class.data_loader import load_corpus_as_hf_dataset
    df, _ = load_corpus_as_hf_dataset()
    _, acc, report_df, cm_df, _ = train_and_evaluate_baseline(df)
    print(f"Baseline Accuracy: {acc:.2%}")
    print("\nClassification Report:\n", report_df)
    print("\nConfusion Matrix:\n", cm_df)