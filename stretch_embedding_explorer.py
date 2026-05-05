import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity

# --- Helper Functions (Reusing Lab Logic) ---

def load_glove(filepath):
    embeddings_dict = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype='float32')
            embeddings_dict[word] = vector
    return embeddings_dict

def extract_bert_embedding(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    last_hidden_state = outputs.last_hidden_state
    attention_mask = inputs['attention_mask']
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * mask, 1)
    sum_mask = torch.clamp(mask.sum(1), min=1e-9)
    return (sum_embeddings / sum_mask).squeeze(0).numpy()

# --- 1. GloVe Word Visualization ---

def visualize_glove(glove_dict):
    # Define 5 semantic categories (40 words each = 200 words)
    categories = {
        "Sports": ["soccer", "basketball", "tennis", "cricket", "swimming", "olympics", "athlete", "stadium", "goal", "referee", "tournament", "medal", "fitness", "racing", "baseball", "hockey", "coach", "victory", "league", "marathon", "wrestling", "gymnastics", "rugby", "volleyball", "boxer", "karate", "skating", "climbing", "cycling", "sailing", "goalkeeper", "pitch", "quarterback", "touchdown", "ball", "bat", "glove", "racket", "helmet", "whistle"],
        "Technology": ["computer", "software", "internet", "algorithm", "digital", "smartphone", "hacker", "database", "robotics", "processor", "server", "coding", "interface", "network", "bandwidth", "encryption", "firewall", "cloud", "startup", "innovation", "hardware", "pixel", "laptop", "tablet", "automation", "cyber", "virtual", "blockchain", "nanotechnology", "gadget", "protocol", "mainframe", "wireless", "binary", "firmware", "debugger", "compiler", "circuit", "silicon", "sensor"],
        "Business": ["revenue", "profit", "market", "stock", "banking", "investment", "corporate", "tax", "entrepreneur", "economy", "finance", "audit", "merger", "bankruptcy", "dividend", "insurance", "pension", "retail", "wholesale", "commerce", "negotiation", "strategy", "equity", "liability", "commodity", "inflation", "recession", "surplus", "deficit", "monopoly", "subsidiary", "payroll", "shareholder", "capital", "broker", "forecast", "consumer", "brand", "marketing", "logistics"],
        "Emotions": ["happy", "sad", "angry", "excited", "joy", "fear", "love", "depression", "anxiety", "guilt", "shame", "surprise", "disgust", "envy", "calm", "lonely", "brave", "pity", "trust", "hope", "despair", "frustration", "boredom", "jealousy", "affection", "delight", "misery", "optimism", "panic", "relief", "regret", "satisfaction", "sympathy", "terror", "wonder", "zeal", "rage", "grief", "humility", "pride"],
        "Countries": ["france", "germany", "japan", "brazil", "canada", "italy", "india", "china", "australia", "egypt", "mexico", "russia", "spain", "argentina", "turkey", "thailand", "greece", "sweden", "norway", "nigeria", "kenya", "morocco", "vietnam", "korea", "indonesia", "pakistan", "poland", "portugal", "chile", "peru", "ireland", "belgium", "austria", "switzerland", "denmark", "finland", "cuba", "jamaica", "iraq", "iran"]
    }

    words = []
    labels = []
    vectors = []

    for cat, cat_words in categories.items():
        for w in cat_words:
            if w in glove_dict:
                words.append(w)
                labels.append(cat)
                vectors.append(glove_dict[w])

    vectors = np.array(vectors)

    # Dimensionality Reduction using t-SNE
    # t-SNE is better for local clusters (keeping similar words together)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    reduced = tsne.fit_transform(vectors)

    plt.figure(figsize=(12, 8))
    for cat in categories.keys():
        idx = [i for i, l in enumerate(labels) if l == cat]
        plt.scatter(reduced[idx, 0], reduced[idx, 1], label=cat, alpha=0.7)

    # Annotate 10 notable words (2 from each category)
    notable_indices = [0, 10, 40, 50, 80, 90, 120, 130, 160, 170]
    for i in notable_indices:
        plt.annotate(words[i], (reduced[i, 0], reduced[i, 1]), fontsize=9, fontweight='bold')

    plt.title("GloVe Word Embeddings: Semantic Clusters (t-SNE)")
    plt.legend()
    plt.savefig("glove_clusters.png")
    print("Saved glove_clusters.png")
    plt.show()

# --- 2. DistilBERT Document Visualization ---

def visualize_bert(df, tokenizer, model):
    # Select 20 articles (4 per category)
    sample_df = df.groupby('category').head(4).reset_index()
    
    texts = sample_df['text'].tolist()
    categories = sample_df['category'].tolist()
    embeddings = np.array([extract_bert_embedding(t, tokenizer, model) for t in texts])

    # t-SNE for documents
    tsne = TSNE(n_components=2, perplexity=5, random_state=42)
    reduced = tsne.fit_transform(embeddings)

    plt.figure(figsize=(10, 7))
    unique_cats = sample_df['category'].unique()
    for cat in unique_cats:
        idx = [i for i, l in enumerate(categories) if l == cat]
        plt.scatter(reduced[idx, 0], reduced[idx, 1], label=cat, s=100)

    plt.title("DistilBERT BBC News Article Clusters (t-SNE)")
    plt.legend()
    plt.savefig("bert_articles.png")
    print("Saved bert_articles.png")
    plt.show()

if __name__ == "__main__":
    # Load GloVe
    glove = load_glove("data/glove_50k_50d.txt")
    visualize_glove(glove)

    # Load BERT & Data
    df = pd.read_csv("data/bbc_news.csv")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()
    
    visualize_bert(df, tokenizer, model)