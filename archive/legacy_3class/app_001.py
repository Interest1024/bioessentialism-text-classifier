import os
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from data_loader import load_corpus_as_hf_dataset
from ml_baseline import train_and_evaluate_baseline
from embedding_retriever import load_encoder, encode_texts, find_top_k_similar
from llm_evaluator import evaluate_llm_on_test_set
from sklearn.metrics import classification_report, confusion_matrix

LABELS = ["Bioessentialism", "Non-Essentialism", "Neutral"]

@st.cache_data
def get_cached_llm_test_eval(texts: tuple[str, ...], gold_labels: tuple[str, ...], model_name: str = "gpt-4o-mini"):
    return evaluate_llm_on_test_set(client, texts, gold_labels, model=model_name)

# Load corpus data and cache it to avoid repeated disk reads across reruns
@st.cache_data
def get_data():
    return load_corpus_as_hf_dataset()

# Cache the trained classical ML baseline model and evaluation outputs
@st.cache_resource
def get_baseline_results(df):
    return train_and_evaluate_baseline(df)

# Cache the Hugging Face encoder model and precomputed corpus embeddings (PyTorch tensors)
@st.cache_resource
def get_semantic_index(texts: tuple[str, ...]):
    tokenizer, model = load_encoder()
    corpus_embeddings = encode_texts(list(texts), tokenizer, model)
    return tokenizer, model, corpus_embeddings

df_corpus, hf_dataset = get_data()

ml_model, ml_acc, ml_report_df, ml_cm_df, test_results_df = get_baseline_results(df_corpus)
tokenizer, hf_model, corpus_embeddings = get_semantic_index(tuple(df_corpus["text"].tolist()))

# 1. Explicitly load environment variables from the local .env file
load_dotenv()

# 2. Read OPENAI_API_KEY safely from environment variables
api_key_env = os.environ.get("OPENAI_API_KEY")

# 3. Validate the API key and initialize the OpenAI client
if not api_key_env:
    raise ValueError("Error: OPENAI_API_KEY not found in environment variables or .env file.")

client = OpenAI(api_key=api_key_env)

st.set_page_config(page_title="Bioessentialism Classification Prototype", page_icon="🧬", layout="wide")

# Create four functional tabs for the application
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Single Text Classification",
    "📚 Corpus Explorer & HF Dataset",
    "📈 Evaluation & ML Baseline",
    "🧬 PyTorch & HF Semantic Similarity"
])

# --- TAB 1: Single-text classification (corpus sampling + LLM + classical ML baseline) ---
with tab1:
    st.markdown("### 📥 Text Corpus Input")

    # Allow reviewers to sample a benchmark passage directly from the corpus
    if st.button("🎲 Load Sample from Benchmark Corpus"):
        sample_row = df_corpus.sample(1).iloc[0]
        st.session_state["sample_text"] = sample_row["text"]
        st.session_state["sample_gold"] = sample_row["gold_label"]

    user_input = st.text_area(
        "Paste a text segment from news media, social media, or academic literature to analyse:",
        value=st.session_state.get("sample_text", ""),
        height=150,
        placeholder="Example: Men have an innate, evolutionary drive to lead companies, driven entirely by testosterone levels..."
    ) or ""

    # Display the ground-truth label when the text comes from a sampled corpus row
    if "sample_gold" in st.session_state and user_input == st.session_state.get("sample_text"):
        st.caption(f"📌 *Ground Truth Label in Corpus:* **{st.session_state['sample_gold']}**")

    # Switch between prompting strategies for prompt engineering comparison
    strategy = st.radio(
        "Select Prompting Strategy:",
        ["Zero-shot Prompting", "Few-shot (With Philosophical Definition) Prompting"],
        horizontal=True
    )

    # Trigger the classification pipeline
    if st.button("Run Classification Pipeline", type="primary"):
        if not api_key_env:
            st.error("Error: OPENAI_API_KEY env variable not found.")
        elif user_input.strip() == "":
            st.warning("Please enter some text to classify.")
        else:
            with st.spinner("Processing text through automated LLM & ML pipelines..."):

                # --- Prompt Engineering definitions ---
                if strategy == "Zero-shot Prompting":
                    prompt = f"""
                    You are a research assistant in Philosophy of Science. 
                    Classify the following text into one of these categories:
                    - 'Bioessentialism': if the text implies human traits, gender roles, or behaviors are entirely and immutably determined by biology/genes.
                    - 'Non-Essentialism': if the text highlights social, environmental, or cultural constructs.
                    - 'Neutral': if it is a general scientific statement without philosophical bias.

                    Text: "{user_input}"
                    Response format: Return ONLY the category name. Do not include quotes or punctuation.
                    """
                else:
                    prompt = f"""
                    You are a Postdoctoral researcher in Digital Humanities. Analyse if the text exhibits 'Bioessentialism'.
                    
                    Definition: Bioessentialism is the belief that certain biological characteristics (like genes or biological sex) dictate an inevitable social, psychological, or behavioral destiny.
                    
                    Examples:
                    1. "Women are naturally worse at spatial tasks due to ancient evolutionary foraging design." -> Bioessentialism
                    2. "Gender roles in leadership are heavily shaped by structural education and cultural history." -> Non-Essentialism
                    
                    Now classify this text: "{user_input}"
                    Response format: Return ONLY the category name. Do not include quotes or punctuation.
                    """

                try:
                    # 1. Call the LLM API
                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0
                    )
                    result = (response.choices[0].message.content or "").strip()

                    # 2. Run the local classical ML baseline (TF-IDF + Logistic Regression) for comparison
                    ml_single_pred = ml_model.predict([user_input])[0]
                    ml_proba = ml_model.predict_proba([user_input]).max()

                    # --- Render classification results and comparison ---
                    st.markdown("### 📤 Pipeline Output")

                    col1, col2 = st.columns([1, 3])
                    with col1:
                        if "Bioessentialism" in result:
                            st.error(f"🏷️ LLM: {result}")
                        elif "Non-Essentialism" in result:
                            st.success(f"🏷️ LLM: {result}")
                        else:
                            st.info(f"🏷️ LLM: {result}")

                    with col2:
                        st.write("Classification complete. The result has been structured and is ready for export to public repositories (e.g., OSF).")
                        # Show the classical ML baseline prediction alongside the LLM output
                        st.caption(f"🤖 **Classical ML Baseline (TF-IDF + LogReg) Prediction:** `{ml_single_pred}` (Confidence: {ml_proba:.1%})")

                except Exception as e:
                    print("================================")
                    print(e)
                    print("================================")
                    st.error(f"API Error: {str(e)}")

# --- TAB 2: Corpus overview and Hugging Face Dataset inspection ---
with tab2:
    st.markdown("### 📊 Benchmark Corpus Overview")
    st.write("This dataset is structured for evaluating LLM vs. Classical ML performance on Bioessentialism discourse.")

    # Display summary corpus metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Documents", len(df_corpus))
    col2.metric("Source Types", df_corpus["source_type"].nunique())
    col3.metric("HF Dataset Format", "Arrow / ClassLabel Ready")

    # Plot label distribution using Pandas
    st.markdown("#### Label Distribution")
    label_counts = df_corpus["gold_label"].value_counts()
    st.bar_chart(label_counts)

    # Display interactive corpus table
    st.markdown("#### Raw Corpus Data (Pandas DataFrame)")
    st.dataframe(df_corpus, width="stretch")

    # Expose underlying Hugging Face Dataset schema and metadata
    with st.expander("🛠️ View Hugging Face `Dataset` Schema & Metadata"):
        st.code(str(hf_dataset), language="text")
        st.json(hf_dataset.features.to_dict())

# --- TAB 3: Academic evaluation and classical ML baseline ---
with tab3:
    st.markdown("### 📈 Classical ML Baseline vs. LLM Evaluation")
    st.write(
        "To establish a rigorous scientific benchmark, a **TF-IDF + Logistic Regression** classifier "
        "was trained on a stratified split of the corpus. You can also run `gpt-4o-mini` on the "
        "exact same held-out test set for a direct side-by-side comparison."
    )

    if st.button("🧪 Evaluate LLM on Held-Out Test Set", key="btn_eval_llm_testset"):
        with st.spinner("Running gpt-4o-mini on the held-out test set..."):
            llm_preds, llm_acc = get_cached_llm_test_eval(
                tuple(test_results_df["text"].tolist()),
                tuple(test_results_df["gold_label"].tolist()),
                model_name="gpt-4o-mini",
            )
            st.session_state["llm_test_preds"] = llm_preds
            st.session_state["llm_test_acc"] = llm_acc
            st.toast("✅ LLM test set evaluation complete! Switch to Tab 3 to view results.")

    col1, col2 = st.columns(2)
    col1.metric("Classical ML Test Accuracy", f"{ml_acc:.1%}")
    if "llm_test_acc" in st.session_state:
        delta_vs_ml = st.session_state["llm_test_acc"] - ml_acc
        col2.metric(
            "LLM (gpt-4o-mini) Test Accuracy",
            f"{st.session_state['llm_test_acc']:.1%}",
            delta=f"{delta_vs_ml:+.1%} vs ML",
        )
    else:
        col2.metric("LLM (gpt-4o-mini) Test Accuracy", "Not run yet")

    # --- 1. Precision, Recall & F1-Score Breakdown ---
    st.markdown("#### 1. Precision, Recall & F1-Score Breakdown")
    if "llm_test_preds" in st.session_state:
        y_true = test_results_df["gold_label"].tolist()
        y_llm = st.session_state["llm_test_preds"]
        llm_report_df = pd.DataFrame(
            classification_report(y_true, y_llm, labels=LABELS, output_dict=True, zero_division=0)
        ).transpose()

        rep_col1, rep_col2 = st.columns(2)
        with rep_col1:
            st.caption("**Classical ML (TF-IDF + LogReg)**")
            st.dataframe(ml_report_df.style.format("{:.2f}"), width="stretch")
        with rep_col2:
            st.caption("**LLM (gpt-4o-mini Few-shot)**")
            st.dataframe(llm_report_df.style.format("{:.2f}"), width="stretch")
    else:
        st.dataframe(ml_report_df.style.format("{:.2f}"), width="stretch")

    # --- 2. Confusion Matrix ---
    st.markdown("#### 2. Confusion Matrix")
    if "llm_test_preds" in st.session_state:
        llm_cm = confusion_matrix(y_true, y_llm, labels=LABELS)
        llm_cm_df = pd.DataFrame(
            llm_cm,
            index=[f"Actual: {l}" for l in LABELS],
            columns=[f"Pred: {l}" for l in LABELS],
        )

        cm_col1, cm_col2 = st.columns(2)
        with cm_col1:
            st.caption("**Classical ML Confusion Matrix**")
            st.dataframe(ml_cm_df, width='stretch')
        with cm_col2:
            st.caption("**LLM Confusion Matrix**")
            st.dataframe(llm_cm_df, width='stretch')
    else:
        st.dataframe(ml_cm_df, width='stretch')
        
    # --- 3. Test Set Error & Model Disagreement Analysis ---
    st.markdown("#### 3. Test Set Error & Model Disagreement Analysis")
    st.caption(
        "Compare ground-truth labels (`gold_label`), classical lexical predictions (`ml_pred`), "
        "and LLM predictions (`llm_pred`) row by row:"
    )

    analysis_df = test_results_df.copy()

    if "llm_test_preds" in st.session_state:
        llm_preds = st.session_state["llm_test_preds"]
        analysis_df["llm_pred"] = llm_preds
        analysis_df["ml_correct"] = analysis_df["ml_pred"] == analysis_df["gold_label"]
        analysis_df["llm_correct"] = analysis_df["llm_pred"] == analysis_df["gold_label"]
        analysis_df["models_agree"] = analysis_df["ml_pred"] == analysis_df["llm_pred"]

        # Optional: Add a filter toggle to inspect only samples where the two models disagree or at least one gets it wrong.
        only_disagree = st.checkbox(
            "Show only rows where ML and LLM disagree",
            value=False,
            key="chk_only_disagree",
        )
        display_df = (
            analysis_df[~analysis_df["models_agree"]]
            if only_disagree
            else analysis_df
        )
        st.dataframe(display_df, width="stretch")
    else:
        st.info(
            "Click **Evaluate LLM on Held-Out Test Set** above to append `llm_pred` "
            "and model agreement/error columns here."
        )
        st.dataframe(analysis_df, width="stretch")    

# --- TAB 4: Semantic similarity search with Hugging Face Transformers & PyTorch ---
with tab4:
    st.markdown("### 🧬 Semantic Similarity Search & Dynamic Few-Shot Classification")
    st.write(
        "Uses a pretrained Hugging Face Transformer encoder with mean pooling and L2-normalized "
        "PyTorch tensors to retrieve semantically similar passages via cosine similarity, then "
        "injects those top matches as dynamic few-shot examples for LLM classification."
    )

    query_text = st.text_area(
        "Enter a query passage to find semantically close examples in the corpus:",
        value=st.session_state.get("tab4_query", ""),
        height=120,
        placeholder="Example: Genes and evolutionary history shape human social hierarchy...",
        key="tab4_query_input",
    ) or ""

    top_k = st.slider(
        "Number of similar passages to retrieve (Top-K):",
        min_value=1,
        max_value=5,
        value=3,
        key="tab4_topk_slider",
    )

    if st.button("Find Similar Passages", key="btn_similarity"):
        if query_text.strip() == "":
            st.warning("Please enter a query passage first.")
        else:
            with st.spinner("Computing PyTorch sentence embeddings and cosine similarity..."):
                top_indices, top_scores = find_top_k_similar(
                    query=query_text,
                    corpus_texts=df_corpus["text"].tolist(),
                    corpus_embeddings=corpus_embeddings,
                    tokenizer=tokenizer,
                    model=hf_model,
                    top_k=top_k,
                )

            results_rows = []
            retrieved_examples = []
            for rank, (idx, score) in enumerate(zip(top_indices, top_scores), start=1):
                row = df_corpus.iloc[idx]
                results_rows.append({
                    "Rank": rank,
                    "Cosine Similarity": round(float(score), 4),
                    "Gold Label": row["gold_label"],
                    "Source Type": row["source_type"],
                    "Text": row["text"],
                })
                retrieved_examples.append({
                    "text": row["text"],
                    "gold_label": row["gold_label"],
                })

            st.session_state["tab4_query"] = query_text
            st.session_state["tab4_results_df"] = pd.DataFrame(results_rows)
            st.session_state["tab4_examples"] = retrieved_examples
            st.session_state.pop("tab4_dynamic_pred", None)
            st.session_state.pop("tab4_dynamic_prompt", None)

    if "tab4_results_df" in st.session_state and not st.session_state["tab4_results_df"].empty:
        st.markdown("#### Top Matching Corpus Passages")
        st.dataframe(st.session_state["tab4_results_df"], width="stretch")

        if st.button("⚡ Classify Using Retrieved Examples (Dynamic Few-shot)", key="btn_dynamic_fewshot"):
            with st.spinner("Running dynamic few-shot classification with gpt-4o-mini..."):
                from archive.legacy_3class.llm_evaluator import classify_with_dynamic_few_shot

                dyn_pred, dyn_prompt = classify_with_dynamic_few_shot(
                    client=client,
                    query_text=st.session_state["tab4_query"],
                    examples=st.session_state["tab4_examples"],
                    model="gpt-4o-mini",
                )
                st.session_state["tab4_dynamic_pred"] = dyn_pred
                st.session_state["tab4_dynamic_prompt"] = dyn_prompt

    if "tab4_dynamic_pred" in st.session_state:
        st.markdown("#### Dynamic Few-Shot Classification Result")
        pred_label = st.session_state["tab4_dynamic_pred"]
        if "Bioessentialism" in pred_label:
            st.error(f"🏷️ Predicted Label: **{pred_label}**")
        elif "Non-Essentialism" in pred_label:
            st.success(f"🏷️ Predicted Label: **{pred_label}**")
        else:
            st.info(f"🏷️ Predicted Label: **{pred_label}**")

        with st.expander("🔍 Inspect Dynamically Constructed Prompt"):
            st.code(st.session_state["tab4_dynamic_prompt"], language="text")
