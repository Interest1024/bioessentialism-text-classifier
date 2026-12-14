# Bioessentialism Text Classifier

A reproducible computational linguistics and philosophy of science repository for detecting and analyzing **bioessentialist** framing in text. This project benchmarks classical machine learning baselines against neural semantic retrieval (`sentence-transformers/all-MiniLM-L6-v2`) and Large Language Model prompting (`gpt-4o-mini`), structured to align with conceptual frameworks on genetic essentialism (e.g., Reimann et al., 2025).

## Repository Structure

```text
bioessentialism-text-classifier/
├── app_001.py                                  # Interactive Streamlit prototype for sentence classification
├── data_loader.py                              # Corpus loading and Hugging Face Dataset formatting utilities
├── embedding_retriever.py                      # Semantic retrieval helper using sentence embeddings
├── llm_evaluator.py                            # Zero-shot and few-shot LLM evaluation utilities
├── ml_baseline.py                              # Classical machine learning baseline helpers
├── data/
│   └── bioessentialism_corpus.csv              # Annotated sentence corpus (Bioessentialism / Non-Essentialism / Neutral)
├── notebooks/
│   ├── 01_corpus_and_baseline.ipynb            # Exploratory corpus analysis & classical ML baselines (TF-IDF + LR/RF/NB)
│   └── 02_embeddings_and_llm_experiments.ipynb # Dense embedding retrieval + Zero-Shot vs. Dynamic Few-Shot LLM experiments
├── requirements.txt                            # Python dependencies
└── .gitignore                                  # Git ignore rules
```

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Interest1024/bioessentialism-text-classifier.git
   cd bioessentialism-text-classifier
   ```

2. **Create and activate a Python 3.10 environment**
   ```bash
   conda create -n usyd_nlp python=3.10 -y
   conda activate usyd_nlp
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   Create a `.env` file in the project root with your OpenAI API key (required for `02_embeddings_and_llm_experiments.ipynb` and LLM features in the Streamlit app):
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## Usage

### 1. Run the Experimental Notebooks
Execute the notebooks sequentially using the `usyd_nlp` Jupyter kernel:
* **`notebooks/01_corpus_and_baseline.ipynb`**: Inspects class balance and evaluates classical TF-IDF + Logistic Regression / Random Forest / Naive Bayes baselines on a stratified train/test split (`random_state=42`).
* **`notebooks/02_embeddings_and_llm_experiments.ipynb`**: Encodes training sentences with `sentence-transformers/all-MiniLM-L6-v2` and compares `gpt-4o-mini` Zero-Shot prompting against Dynamic Few-Shot (`k=3`) retrieval-augmented prompting on the identical test split.

### 2. Launch the Interactive Streamlit Demo
```bash
streamlit run app_001.py
```

## Initial Benchmark Results

Evaluated on the held-out test split (`test_size=0.3`, `random_state=42`):

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | 88.89% | 0.917 | 0.889 | 0.886 |
| LLM Zero-Shot (`gpt-4o-mini`) | 100.00% | 1.000 | 1.000 | 1.000 |
| LLM Dynamic Few-Shot (`k=3`, `gpt-4o-mini`) | 100.00% | 1.000 | 1.000 | 1.000 |

**Key Observation**: Classical TF-IDF + Logistic Regression misclassified one deterministic statement (*"Intelligence and criminal tendencies are prede..."*) as `Non-Essentialism` due to lexical sparsity, whereas both Zero-Shot and Dynamic Few-Shot LLM prompting resolved the conceptual framing accurately.

## Roadmap

1. **Four-Dimension Schema Expansion**: Extend the 3-way coarse taxonomy into the four dimensions of genetic essentialism (*Determinism*, *Specific Aetiology*, *Naturalness*, and *Homogeneity*) following Reimann et al. (2025).
2. **Corpus Scaling**: Expand annotated training and evaluation splits across scientific abstracts, media reporting, and philosophical texts to stress-test Zero-Shot vs. Dynamic Few-Shot performance differences.
3. **Structured Reasoning Pipelines**: Incorporate reason-first Chain-of-Thought prompting and Self-Consistency majority voting for borderline or conceptually ambiguous statements.