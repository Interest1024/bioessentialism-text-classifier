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
├── app_002.py                              # Streamlit app for 4D sentence analysis, benchmarks & co-occurrence
├── four_d_classifier.py                    # Core 4D classifier, classical/BERT/LLM evaluation & metrics
├── run_4d_eval.py                          # Batch evaluation script for 4D models
├── fetch_europe_pmc.py                     # Fetch data from Europe PMC
├── fetch_guardian.py                       # Fetch data from The Guardian Open Platform
├── prepare_dual_corpus.py                  # Dual-source corpus preparation
├── sync_annotations_to_jsonl.py            # Sync annotations to JSONL format
├── notebooks/
│   └── 03_4d_reimann_comparison.ipynb      # 4D model comparison, co-occurrence & disagreement analysis
├── data/
│   ├── raw/
│   ├── processed/
│   └── annotations/
│       ├── 4d_gold_sample_annotated_draft.jsonl
│       ├── 4d_gold_sample_annotated_draft.csv
│       ├── 4d_eval_metrics.csv
│       └── 4d_eval_disagreements.csv
└── archive/                                # Archived earlier/legacy files
```

## Quick Start

1. Install dependencies and configure environment variables (such as `OPENAI_API_KEY` in `.env` if running LLM classification).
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
3. Run batch 4D evaluation:
   ```bash
   python run_4d_eval.py
   ```
4. Launch the interactive Streamlit interface:
   ```bash
   streamlit run app_002.py
   ```
5. Open and run `03_4d_reimann_comparison.ipynb` to compare classical baselines, BERT fine-tuning, and LLM prompting across the 4D metrics and inspect disagreement cases (`4d_eval_disagreements.csv`). Set `FORCE_RECOMPUTE = True` and `RUN_BERT = True` when you want a full recomputation reflecting updated data or annotations.

## Models & Evaluation Scope

* **Classical Baselines**: TF-IDF features evaluated with `MultinomialNB`, `RandomForestClassifier`, and `LogisticRegression` using `GroupKFold` grouped by `doc_id` to prevent cross-sentence leakage from the same source document.
* **Encoder Fine-Tuning**: Per-dimension binary fine-tuning of `bert-base-uncased` under `GroupKFold` (`doc_id`).
* **LLM Prompting**: `gpt-4o-mini` in **Zero-Shot** and **Dynamic Few-Shot** (retrieving similar annotated examples via `sentence-transformers/all-MiniLM-L6-v2`) with reason-first JSON outputs.
* **Metrics**: Per-dimension `Precision`, `Recall`, `F1`, and `MACRO_4D`, alongside disagreement inspection (`4d_eval_disagreements.csv`) and dimension co-occurrence analysis.

## Notes & Current Status

* Current gold annotations use a draft working set (`4d_gold_sample_annotated_draft.jsonl`) with sparse positives on certain dimensions; model vs. annotation disagreement rows are saved to `4d_eval_disagreements.csv` for ongoing error analysis and prompt/threshold refinement.
* Local BERT fine-tuning is computationally heavier on CPU, and intermediate results are cached under `data/processed/4d_eval_cache/`; set `FORCE_RECOMPUTE = True` and `RUN_BERT = True` in `03_4d_reimann_comparison.ipynb` when you need a full rerun that reflects updated data or annotations rather than cached/skipped runs.