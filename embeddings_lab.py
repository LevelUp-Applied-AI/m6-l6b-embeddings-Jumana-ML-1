"""
Module 6 Week B — Lab: Embeddings Comparison

Compare three text representation methods — TF-IDF, GloVe, and
DistilBERT — on the BBC News corpus (5 categories).
"""

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine


def build_tfidf(texts):
    """Build TF-IDF representations for a list of texts.

    Returns (tfidf_matrix, vectorizer).
    """
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)
    return tfidf_matrix, vectorizer


def compute_tfidf_similarity(tfidf_matrix):
    """Compute pairwise cosine similarity from a TF-IDF matrix.

    Returns a numpy array of shape (n, n).
    """
    return sklearn_cosine(tfidf_matrix)


def load_glove(filepath):
    """Load pre-trained GloVe vectors from a text file.

    Returns a dict mapping each word to a numpy array.
    """
    embeddings_dict = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype='float32')
            embeddings_dict[word] = vector
    return embeddings_dict


def text_to_glove(text, embeddings):
    """Compute the average GloVe embedding for a text.

    Skip out-of-vocabulary words. If every word is OOV, return a zero
    vector of shape (50,).
    """
    words = text.lower().split()
    # Filter words that exist in the GloVe vocabulary
    valid_vectors = [embeddings[w] for w in words if w in embeddings]
    
    if not valid_vectors:
        return np.zeros(50)
    
    # Return the average of all found word vectors
    return np.mean(valid_vectors, axis=0)


def extract_bert_embedding(text, tokenizer, model):
    """Extract a sentence embedding from DistilBERT.

    Returns a numpy array of shape (768,).
    """
    # Tokenize input text
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    
    # Forward pass without gradient calculation
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Extract last_hidden_state (shape: [1, sequence_length, 768])
    last_hidden_state = outputs.last_hidden_state
    
    # Perform Mean Pooling while accounting for the attention mask
    attention_mask = inputs['attention_mask']
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    mean_pooled = sum_embeddings / sum_mask
    
    return mean_pooled.squeeze(0).cpu().numpy()


def compare_similarities(texts, queries, tfidf_sim, glove_embeddings,
                         bert_model, bert_tokenizer):
    """Compare similarity rankings across TF-IDF, GloVe, and BERT.

    For each query, find the top-3 most similar texts under each method,
    excluding the query itself. Return:

        {query_text: {"tfidf": [(text, score), ...],
                      "glove": [(text, score), ...],
                      "bert":  [(text, score), ...]}}
    """
    results = {}
    
    # Pre-compute GloVe and BERT embeddings for the entire corpus for efficiency
    corpus_glove = np.array([text_to_glove(t, glove_embeddings) for t in texts])
    corpus_bert = np.array([extract_bert_embedding(t, bert_tokenizer, bert_model) for t in texts])
    
    for query in queries:
        query_res = {}
        
        # 1. TF-IDF Similarity
        # Find index of query in original texts to use precomputed tfidf_sim
        q_idx = texts.index(query)
        tfidf_scores = tfidf_sim[q_idx]
        # Sort indices by score descending, excluding the query index itself
        tfidf_indices = np.argsort(tfidf_scores)[::-1]
        tfidf_indices = [i for i in tfidf_indices if i != q_idx][:3]
        query_res["tfidf"] = [(texts[i], tfidf_scores[i]) for i in tfidf_indices]
        
        # 2. GloVe Similarity
        q_glove = text_to_glove(query, glove_embeddings).reshape(1, -1)
        glove_scores = sklearn_cosine(q_glove, corpus_glove)[0]
        glove_indices = np.argsort(glove_scores)[::-1]
        glove_indices = [i for i in glove_indices if texts[i] != query][:3]
        query_res["glove"] = [(texts[i], glove_scores[i]) for i in glove_indices]
        
        # 3. BERT Similarity
        q_bert = extract_bert_embedding(query, bert_tokenizer, bert_model).reshape(1, -1)
        bert_scores = sklearn_cosine(q_bert, corpus_bert)[0]
        bert_indices = np.argsort(bert_scores)[::-1]
        bert_indices = [i for i in bert_indices if texts[i] != query][:3]
        query_res["bert"] = [(texts[i], bert_scores[i]) for i in bert_indices]
        
        results[query] = query_res
        
    return results


if __name__ == "__main__":
    import torch
    from transformers import AutoTokenizer, AutoModel

    # Load data
    try:
        df = pd.read_csv("data/bbc_news.csv")
    except FileNotFoundError:
        print("Error: data/bbc_news.csv not found.")
        df = pd.DataFrame(columns=["text", "category"])

    texts = df["text"].tolist()
    print(f"Loaded {len(texts)} texts")

    # Task 1: TF-IDF
    result = build_tfidf(texts)
    tfidf_sim = None
    if result:
        tfidf_matrix, vectorizer = result
        print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
        tfidf_sim = compute_tfidf_similarity(tfidf_matrix)
        if tfidf_sim is not None:
            print(f"TF-IDF similarity matrix shape: {tfidf_sim.shape}")

    # Task 2: GloVe
    glove = load_glove("data/glove_50k_50d.txt")
    if glove:
        print(f"Loaded {len(glove)} GloVe vectors")
        sample_emb = text_to_glove(texts[0], glove)
        if sample_emb is not None:
            print(f"Sample GloVe text embedding shape: {sample_emb.shape}")

    # Task 3: DistilBERT
    print("Loading DistilBERT model...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()
    sample_bert = extract_bert_embedding(texts[0], tokenizer, model)
    if sample_bert is not None:
        print(f"Sample BERT embedding shape: {sample_bert.shape}")

    # Task 4: Compare
    if result and glove and tfidf_sim is not None:
        # Pick one representative query from each category
        queries = [df[df["category"] == cat]["text"].iloc[0]
                   for cat in df["category"].unique()]
        
        print("\nComputing comparisons...")
        comparison = compare_similarities(
            texts, queries, tfidf_sim, glove, model, tokenizer
        )
        
        if comparison:
            # Show results for the first few queries
            for q in list(comparison.keys()):
                print(f"\nQuery: {q[:80]}...")
                for method in ["tfidf", "glove", "bert"]:
                    top = comparison[q].get(method, [])
                    print(f"  {method}: {[t[:40] for t, _ in top[:3]]}")