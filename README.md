# 4D Genetic Essentialism Text Classifier

A text classification and evaluation pipeline operationalizing the **four-dimensional genetic essentialism** framework from Reimann et al. (2025) (*Review of Philosophy and Psychology*) across biomedical and news corpora (**Europe PMC** abstracts and **The Guardian** articles).

## Four Binary Dimensions

Each sentence is evaluated independently across four binary dimensions (`0` / `1`), allowing multiple dimensions to co-occur within a single statement:

* **Determinism**: Claims or implies that traits, behaviors, or outcomes are genetically fixed, inevitable, or unmodifiable across normal environments.
* **Specific Aetiology**: Attributes a trait or outcome to specific gene(s), variants, or mutations (e.g., *"gene for X"*).
* **Naturalness**: Frames a genetically linked trait or disposition as natural, innate essence, or normatively given.
* **Homogeneity**: Portrays individuals or groups sharing genetic markers or traits as internally uniform or categorically bounded.

## Repository Layout

```text
├── app_002.py                                      # Read-only Streamlit dashboard for 4D benchmarks, corpus stats & live single-sentence test
├── four_d_classifier.py                            # 4D genetic essentialism classification module
├── run_4d_eval.py                                  # Classical ML & LLM evaluation pipeline with long-format metrics upsert
├── run_bert_eval.py                                # GroupKFold CV evaluation for bert-base-uncased & long-format metrics export
├── fetch_europe_pmc.py                             # Fetch data from Europe PMC
├── fetch_guardian.py                               # Fetch data from The Guardian Open Platform
├── prepare_dual_corpus.py                          # Dual-source corpus preparation
├── sync_annotations_to_jsonl.py                    # Sync annotations to JSONL format
├── notebooks/
│   └── 03_4d_reimann_comparison.ipynb              # Interactive 4D experiment notebook with toggles (decoupled from long metrics CSV)
├── data/
│   ├── raw/
│   ├── processed/
│   └── annotations/
│       ├── 4d_gold_sample_annotated_draft.jsonl
│       ├── 4d_gold_sample_annotated_draft.csv
│       ├── 4d_eval_metrics.csv
│       ├── 4d_eval_disagreements.csv
│       ├── 4d_res_bert.csv
│       └── 4d_model_metrics_long.csv
└── archive/                                        # Archived earlier/legacy files
```

## Live Demo
The interactive app is deployed on Streamlit Community Cloud and can be accessed here:  
👉 [https://bioessentialism-demo.streamlit.app](https://bioessentialism-demo.streamlit.app)

## Quick Start (Run Locally)
If you prefer to clone the repository and run the app on your own machine:

1. **Clone the repository and install dependencies** (Python 3.10+ recommended):
   ```bash
   git clone https://github.com/Interest1024/bioessentialism-text-classifier.git
   cd bioessentialism-text-classifier
   pip install -r requirements.txt
   ```
   Configure environment variables in a local `.env` file as needed:
      - `OPENAI_API_KEY`: required for online LLM 4D classification.
      - `GUARDIAN_API_KEY`: required if fetching new articles/sentences via `fetch_guardian.py`.

2. If you want to use existing annotations (`data/annotations/4d_gold_sample_annotated_draft.csv` and `data/annotations/4d_gold_sample_annotated_draft.jsonl`), **skip this step** and go straight to Step 3.

   If you want to annotate yourself, here are the steps from fetching data to annotation:
      - Run the three commands below to build the corpus (`data/processed/corpus_sentences.parquet`) and generate the `4d_gold_sample_texts.txt`, `4d_gold_sample_to_label.csv`, and `gold_sample.jsonl` sample files in `data/annotations/`:
      ```bash
      python fetch_europe_pmc.py
      python fetch_guardian.py
      python prepare_dual_corpus.py
      ```
      - Copy `data/annotations/4d_gold_sample_to_label.csv` to `data/annotations/4d_gold_sample_annotated_draft.csv` so you keep the raw sampled file untouched.
      - Manually edit the 4D label columns (`determinism`, `specific_aetiology`, `naturalness`, `homogeneity`) and `rationale` in `data/annotations/4d_gold_sample_annotated_draft.csv` (integers **`0`** or **`1`** are recommended; if a spreadsheet editor or pandas writes `0.0` or `1.0`, `sync_annotations_to_jsonl.py` normalizes them to `0` or `1`).
      - Run `sync_annotations_to_jsonl.py` to sync your labels from `data/annotations/4d_gold_sample_annotated_draft.csv` into `data/annotations/4d_gold_sample_annotated_draft.jsonl` so downstream steps run on your annotations:
      ```bash
      python sync_annotations_to_jsonl.py
      ```

3. If you want to use existing evaluation results (`data/annotations/4d_model_metrics_long.csv` and `data/annotations/4d_res_bert.csv`), **skip this step** and go straight to Step 4.

   If you want to re-run model evaluations yourself, run the scripts below as needed:
      - Run `GroupKFold` cross-validation with `bert-base-uncased` (saves `data/annotations/4d_res_bert.csv` and updates `data/annotations/4d_model_metrics_long.csv`):
      ```bash
      python run_bert_eval.py
      ```
      - Run classical ML (`GroupKFold`) and `gpt-4o-mini` (`Zero-Shot` and `Dynamic Few-Shot`) evaluations (updates `data/annotations/4d_model_metrics_long.csv` and saves evaluation/disagreement CSVs):
      ```bash
      python run_4d_eval.py
      ```

4. Launch the interactive Streamlit interface:
   ```bash
   streamlit run app_002.py
   
5. Open and run `03_4d_reimann_comparison.ipynb` to compare classical baselines, BERT fine-tuning, and LLM prompting across the 4D metrics and inspect disagreement cases (`4d_eval_disagreements.csv`). Set `FORCE_RECOMPUTE = True` and `RUN_BERT = True` when you want a full recomputation reflecting updated data or annotations.

## Models & Evaluation

* Classical Baselines: TF-IDF with Multinomial Naive Bayes, Random Forest, and Logistic Regression.
* Encoder Fine-Tuning: BERT (bert-base-uncased).
* LLM Prompting: gpt-4o-mini with Zero-Shot and Dynamic Few-Shot (k=3) prompting.
Classical and BERT models are evaluated using document-level GroupKFold cross-validation. Evaluation metrics include per-dimension Precision, Recall, F1, and MACRO_4D.

## Recent Engineering Improvements

* Concurrent API Requests: Uses ThreadPoolExecutor with 8 workers to accelerate LLM evaluation.
* Response Caching: Uses a local JSONL cache with SHA-256 keys to avoid redundant API requests across runs.
* Progress Logging: Reports elapsed time and cache-hit summaries during evaluation.
* GPU Acceleration for BERT: Uses GPU acceleration when available during BERT fine-tuning.
* Cloud Deployment: Deployed an interactive Streamlit Community Cloud demo with streamlined dependencies for easier access and review.