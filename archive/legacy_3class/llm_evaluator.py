from openai import OpenAI
from sklearn.metrics import accuracy_score

LABELS = ["Bioessentialism", "Non-Essentialism", "Neutral"]


def classify_single_with_few_shot(client: OpenAI, text: str, model: str = "gpt-4o-mini") -> str:
    """Classify a single passage using the philosophical definition and few-shot examples."""
    prompt = f"""
You are a Postdoctoral researcher in Digital Humanities. Analyse if the text exhibits 'Bioessentialism'.

Definition: Bioessentialism is the belief that certain biological characteristics (like genes or biological sex) dictate an inevitable social, psychological, or behavioral destiny.
- 'Bioessentialism': if the text implies human traits, gender roles, or behaviors are determined by biology/genes.
- 'Non-Essentialism': if the text highlights social, environmental, or cultural constructs.
- 'Neutral': if it is a general scientific statement without philosophical bias.

Examples:
1. "Women are naturally worse at spatial tasks due to ancient evolutionary foraging design." -> Bioessentialism
2. "Gender roles in leadership are heavily shaped by structural education and cultural history." -> Non-Essentialism

Now classify this text: "{text}"
Response format: Return ONLY one of these exact labels: Bioessentialism, Non-Essentialism, Neutral.
""".strip()

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    raw = response.choices[0].message.content.strip()

    # Normalize output in case the model adds minor punctuation or casing differences
    for label in LABELS:
        if label.lower() in raw.lower():
            return label
    return raw


def evaluate_llm_on_test_set(
    client: OpenAI,
    texts: tuple[str, ...],
    gold_labels: tuple[str, ...],
    model: str = "gpt-4o-mini",
) -> tuple[list[str], float]:
    """Run LLM classification across the held-out test set and compute accuracy."""
    preds = [classify_single_with_few_shot(client, t, model=model) for t in texts]
    acc = accuracy_score(list(gold_labels), preds)
    return preds, float(acc)

def classify_with_dynamic_few_shot(
    client: OpenAI,
    query_text: str,
    examples: list[dict[str, str]],
    model: str = "gpt-4o-mini",
) -> tuple[str, str]:
    """
    Classify query_text using dynamically retrieved corpus examples as few-shot context.
    Returns (predicted_label, rendered_prompt).
    """
    formatted_examples = []
    for idx, ex in enumerate(examples, start=1):
        formatted_examples.append(
            f'{idx}. "{ex["text"]}" -> {ex["gold_label"]}'
        )
    examples_block = "\n".join(formatted_examples) if formatted_examples else "None provided."

    prompt = f"""
You are a Postdoctoral researcher in Digital Humanities. Analyse if the query text exhibits 'Bioessentialism'.

Definition: Bioessentialism is the belief that certain biological characteristics (like genes or biological sex) dictate an inevitable social, psychological, or behavioral destiny.
- 'Bioessentialism': if the text implies human traits, gender roles, or behaviors are determined by biology/genes.
- 'Non-Essentialism': if the text highlights social, environmental, or cultural constructs.
- 'Neutral': if it is a general scientific statement without philosophical bias.

Semantically similar reference examples retrieved from the corpus:
{examples_block}

Now classify this text: "{query_text}"
Response format: Return ONLY one of these exact labels: Bioessentialism, Non-Essentialism, Neutral.
""".strip()

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    raw = response.choices[0].message.content.strip()

    pred = raw
    for label in LABELS:
        if label.lower() in raw.lower():
            pred = label
            break

    return pred, prompt