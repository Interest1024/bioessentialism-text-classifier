import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_encoder(model_name: str = MODEL_NAME):
    """Load Hugging Face tokenizer and encoder model (PyTorch backend)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()  # Switch to evaluation mode and disable dropout
    return tokenizer, model

def mean_pooling(model_output, attention_mask):
    """Apply attention-mask-aware mean pooling over token embeddings (basic PyTorch tensor operations)."""
    token_embeddings = model_output[0]  # shape: [batch_size, seq_len, hidden_size]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask

def encode_texts(texts: list[str], tokenizer, model) -> torch.Tensor:
    """Encode a list of texts into L2-normalized PyTorch sentence embedding tensors."""
    encoded_input = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():  # Disable gradient computation during inference to save memory/VRAM
        model_output = model(**encoded_input)
    sentence_embeddings = mean_pooling(model_output, encoded_input["attention_mask"])
    # L2-normalize so dot product / cosine similarity directly measures semantic closeness
    sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
    return sentence_embeddings

def find_top_k_similar(query: str, corpus_texts: list[str], corpus_embeddings: torch.Tensor, tokenizer, model, top_k: int = 3):
    """Compute cosine similarity between the query and corpus embeddings, returning top-K indices and scores."""
    query_emb = encode_texts([query], tokenizer, model)  # shape: [1, hidden_dim]
    # Cosine similarity via matrix multiplication since embeddings are L2-normalized
    scores = torch.matmul(query_emb, corpus_embeddings.T).squeeze(0)  # shape: [N]
    top_scores, top_indices = torch.topk(scores, k=min(top_k, len(corpus_texts)))
    return top_indices.tolist(), top_scores.tolist()