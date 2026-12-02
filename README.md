# Bioessentialism Classification Prototype

A small digital-humanities / NLP research prototype for exploring how computational methods can be used to identify and evaluate conceptual patterns in text.

The project focuses on **bioessentialist discourse** and compares several approaches to text classification, including:

- classical machine learning;
- zero-shot and few-shot LLM classification;
- transformer-based semantic embeddings;
- semantic retrieval;
- retrieval-assisted dynamic few-shot classification; and
- quantitative and qualitative evaluation of model outputs.

The broader methodological aim is to explore how an abstract philosophical concept can be translated into a reproducible computational workflow involving conceptual definition, coding, classification, evaluation and interpretation.

## Research Motivation

Concepts such as *bioessentialism* are not directly observable features of a text. Before they can be analysed computationally, they need to be operationalised through explicit definitions and coding rules.

The current prototype uses three classification labels:

- **Bioessentialism** — text suggesting that human traits, behaviours or social roles are determined by biology or genes;
- **Non-Essentialism** — text emphasising social, environmental or cultural influences;
- **Neutral** — text that does not clearly express either position.

The project investigates how different computational approaches classify these categories and where their results agree or diverge.

It is intended as a methodological prototype rather than as a completed empirical study.

## Main Features

### 1. Interactive Text Classification

The Streamlit interface allows a user to enter a passage or load an example from the benchmark corpus.

The passage can then be classified using:

- **zero-shot LLM prompting**; or
- **few-shot prompting with a philosophical definition and labelled examples**.

A classical machine-learning prediction is displayed alongside the LLM result for comparison.

## 2. Classical Machine-Learning Baseline

The project includes a conventional text-classification baseline using:

- TF-IDF vectorisation;
- unigram and bigram features;
- logistic regression; and
- a held-out train/test split.

The baseline provides a simple lexical model against which LLM-based approaches can be compared.

## 3. LLM Classification

The prototype uses the OpenAI API for LLM-based classification.

The current implementation includes:

- zero-shot classification;
- fixed few-shot classification;
- classification of a held-out test set; and
- dynamic few-shot classification using semantically retrieved examples.

The current default model is `gpt-4o-mini`.

## 4. Model Evaluation

Classical ML and LLM predictions can be compared on the same held-out test data.

The application reports:

- accuracy;
- precision;
- recall;
- F1 score;
- confusion matrices; and
- row-level prediction results.

The interface also supports inspection of cases in which the classical ML model and the LLM disagree.

This makes it possible to move beyond overall accuracy and examine the types of classification errors made by different approaches.

## 5. Hugging Face Dataset Representation

The corpus is loaded using `pandas` and converted into a Hugging Face `Dataset`.

Classification labels are represented using Hugging Face `ClassLabel` features.

The Streamlit interface exposes both the corpus and the resulting Hugging Face dataset schema for inspection.

## 6. Transformer Embeddings and Semantic Retrieval

The project uses the pretrained transformer model:

`sentence-transformers/all-MiniLM-L6-v2`

through Hugging Face Transformers and PyTorch.

Texts are converted into sentence-level embeddings using:

1. transformer tokenisation;
2. model inference;
3. attention-mask-aware mean pooling; and
4. L2 normalisation.

Cosine similarity is then used to retrieve the passages in the corpus that are semantically closest to a query.

## 7. Dynamic Few-Shot Classification

Semantic retrieval is also used as part of the LLM classification pipeline.

For a new query passage, the system:

1. generates a transformer embedding;
2. retrieves the top-K semantically similar passages from the corpus;
3. extracts their gold labels;
4. inserts these passages dynamically into the LLM prompt as few-shot examples; and
5. asks the LLM to classify the new passage.

This provides a simple example of retrieval-assisted prompt construction and allows comparison with fixed few-shot prompting.

## Application Structure

The Streamlit interface is organised into four main sections:

### Single Text Classification

Classify a user-supplied or sampled passage using LLM prompting and the classical ML baseline.

### Corpus Explorer & Hugging Face Dataset

Inspect the benchmark corpus, label distribution and Hugging Face dataset structure.

### Evaluation & ML Baseline

Compare classical ML and LLM performance using accuracy, precision, recall, F1 scores, confusion matrices and error analysis.

### PyTorch & Hugging Face Semantic Similarity

Generate transformer embeddings, retrieve semantically similar passages and use the retrieved examples for dynamic few-shot classification.

## Project Structure

```text
.
├── app_007.py
├── data_loader.py
├── embedding_retriever.py
├── llm_evaluator.py
├── ml_baseline.py
├── data/
│   └── bioessentialism_corpus.csv
└── .env
```

### `app_001.py`

Main Streamlit application. Integrates the corpus, classical ML model, LLM classification, evaluation and semantic-retrieval components.

### `data_loader.py`

Loads and cleans the corpus with `pandas` and converts it into a Hugging Face `Dataset` with structured classification labels.

### `ml_baseline.py`

Implements the TF-IDF + Logistic Regression baseline, train/test splitting and evaluation.

### `llm_evaluator.py`

Implements few-shot LLM classification, held-out test-set evaluation and retrieval-assisted dynamic few-shot prompting.

### `embedding_retriever.py`

Implements Hugging Face/PyTorch transformer embeddings, mean pooling, L2 normalisation and cosine-similarity retrieval.

## Technologies

The prototype currently uses:

- Python
- Streamlit
- pandas
- scikit-learn
- Hugging Face Datasets
- Hugging Face Transformers
- PyTorch
- NumPy
- OpenAI API
- python-dotenv

## Installation

Clone the repository and install the required Python packages.

```bash
pip install streamlit pandas scikit-learn datasets transformers torch numpy openai python-dotenv
```

## OpenAI API Configuration

Create a `.env` file in the project root containing:

```text
OPENAI_API_KEY=your_api_key_here
```

The API key should not be committed to the repository.

## Corpus Format

The current application expects a CSV file at:

```text
data/bioessentialism_corpus.csv
```

The dataset should contain at least the following fields:

```text
text
gold_label
source_type
```

`gold_label` should currently contain one of:

```text
Bioessentialism
Non-Essentialism
Neutral
```

## Running the Application

Start the Streamlit application with:

```bash
streamlit run app_007.py
```

The application will load the corpus, train the classical ML baseline, load the transformer encoder and initialise the interactive interface.

LLM-based functions require a valid OpenAI API key.

## Current Research Workflow

At its current stage, the prototype supports the following workflow:

```text
Conceptual definition
        ↓
Labelled text corpus
        ↓
Classical ML baseline
        ↓
Zero-shot / Few-shot LLM classification
        ↓
Precision / Recall / F1 / Confusion Matrix
        ↓
Transformer embeddings
        ↓
Semantic retrieval
        ↓
Dynamic few-shot classification
        ↓
Error and disagreement analysis
        ↓
Conceptual interpretation
```

This structure is intended to make both the computational process and the conceptual assumptions behind classification visible and open to revision.

## Current Limitations

This repository is a developing research prototype.

In particular:

- the current corpus is relatively small;
- the three-label classification scheme simplifies the conceptual complexity of bioessentialist discourse;
- model performance is sensitive to corpus composition, annotation decisions and prompt design;
- semantic similarity does not by itself establish conceptual equivalence;
- LLM classifications require systematic comparison with human-labelled data;
- the current results should not be treated as establishing substantive philosophical or empirical conclusions about bioessentialism.

The purpose of the prototype is primarily to demonstrate and investigate the methodological pipeline.

## Ongoing Development

Current and planned development includes:

- expanding and improving the labelled corpus;
- refining conceptual definitions and annotation criteria;
- comparing alternative prompting strategies;
- extending error and disagreement analysis;
- improving evaluation across different model types;
- experimenting with alternative embedding and classification models;
- documenting the research workflow in Jupyter notebooks; and
- investigating how computational results can inform conceptual and philosophical analysis.

## About

This project is being developed as part of my broader interest in the relationship between philosophical conceptual analysis and computational methods.

My background combines research in philosophy with professional experience in software development, databases and business intelligence. The project is an initial attempt to bring these two strands together in a reproducible text-analysis workflow.
