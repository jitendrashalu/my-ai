import re
import math
import sqlite3
from collections import Counter
import numpy as np
import streamlit as st

CHAT_DB = "chat_history.db"
STOP_WORDS = {
    "the", "is", "at", "which", "on", "and", "a", "an", "in", "to", "for", "of",
    "with", "as", "by", "that", "this", "it", "from", "or", "be", "are", "was",
    "were", "what", "how", "why", "when", "where", "who", "can", "you", "me", "my",
    "i", "do", "does", "did", "have", "has", "had", "will", "would", "could", "should",
    "about", "into", "through", "during", "before", "after", "above", "below", "up",
    "down", "out", "off", "over", "under", "again", "further", "then", "once", "here",
    "there", "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "just", "now", "please", "tell", "give", "make", "get", "like", "use", "want"
}

def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
    return [t for t in tokens if t not in STOP_WORDS]

def _fetch_unlabeled_corpus(max_docs: int = 300) -> list[str]:
    texts = []
    try:
        with sqlite3.connect(CHAT_DB) as conn:
            rows = conn.execute(
                "SELECT content FROM chat_messages WHERE role = 'user' ORDER BY id DESC LIMIT ?",
                (max_docs,),
            ).fetchall()
        texts.extend([r[0].strip() for r in rows if r[0] and len(r[0].strip()) > 12])
    except Exception:
        pass

    for m in st.session_state.get("messages", []):
        if m.get("role") == "user" and len(m.get("content", "").strip()) > 12:
            texts.append(m["content"].strip())

    return list(dict.fromkeys(texts))

def _build_tfidf_matrix(docs: list[str], max_features: int = 400):
    tokenized = [_tokenize(d) for d in docs]
    df = Counter()
    for toks in tokenized:
        df.update(set(toks))

    vocab = [w for w, _ in df.most_common(max_features)]
    if not vocab:
        return np.zeros((len(docs), 1)), ["general"]

    word_to_idx = {w: i for i, w in enumerate(vocab)}
    n_docs = len(docs)
    idf = np.array([math.log((1 + n_docs) / (1 + df[w])) + 1.0 for w in vocab], dtype=np.float32)

    X = np.zeros((n_docs, len(vocab)), dtype=np.float32)
    for row_i, toks in enumerate(tokenized):
        if not toks:
            continue
        tf = Counter(toks)
        total = len(toks)
        for w, cnt in tf.items():
            if w in word_to_idx:
                col_i = word_to_idx[w]
                X[row_i, col_i] = (cnt / total) * idf[col_i]
        norm = np.linalg.norm(X[row_i])
        if norm > 0:
            X[row_i] /= norm

    return X, vocab

def _numpy_kmeans(X: np.ndarray, k: int, max_iters: int = 25, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    indices = rng.choice(n, size=k, replace=False)
    centroids = X[indices].copy()
    labels = np.zeros(n, dtype=int)

    for _ in range(max_iters):
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            members = X[labels == c]
            if len(members) > 0:
                centroids[c] = members.mean(axis=0)

    return labels, centroids

def discover_latent_topics(num_clusters: int = 4) -> dict:
    corpus = _fetch_unlabeled_corpus()
    if len(corpus) < 4:
        return {"status": "need_more_data", "count": len(corpus), "clusters": []}

    k = min(num_clusters, len(corpus))
    X, vocab = _build_tfidf_matrix(corpus)
    labels, centroids = _numpy_kmeans(X, k)

    clusters = []
    for cid in range(k):
        member_indices = [i for i, lbl in enumerate(labels) if lbl == cid]
        if not member_indices:
            continue
        top_idx = np.argsort(centroids[cid])[::-1][:4]
        top_keywords = [vocab[idx] for idx in top_idx if centroids[cid][idx] > 0] or ["general"]
        sample_queries = [corpus[i][:90] for i in member_indices[:3]]
        clusters.append({
            "cluster_id": cid + 1,
            "keywords": ", ".join(top_keywords),
            "size": len(member_indices),
            "samples": sample_queries,
        })

    clusters.sort(key=lambda c: c["size"], reverse=True)
    return {"status": "ok", "count": len(corpus), "clusters": clusters}

def detect_query_novelty(query: str) -> float:
    corpus = _fetch_unlabeled_corpus(max_docs=150)
    if len(corpus) < 3 or not query.strip():
        return 0.5
    X, _ = _build_tfidf_matrix(corpus + [query])
    q_vec = X[-1]
    hist_mat = X[:-1]
    sims = hist_mat @ q_vec
    return round(float(1.0 - np.max(sims)), 3)

def render_unsupervised_panel():
    with st.expander("?? Unsupervised Learning (Topic Clusters)", expanded=False):
        st.caption("Automatically discovers hidden user themes & patterns without manual labels.")
        k = st.slider("Number of Latent Clusters (K)", min_value=2, max_value=8, value=4, key="unsup_k")
        if st.button("Run K-Means Discovery", key="run_unsup_btn", use_container_width=True):
            result = discover_latent_topics(num_clusters=k)
            if result["status"] != "ok":
                st.info(f"Need at least 4 user messages to cluster (currently {result['count']}). Chat more first!")
            else:
                st.success(f"Clustered {result['count']} unlabeled prompts into {len(result['clusters'])} latent topics:")
                for c in result["clusters"]:
                    st.markdown(f"**Cluster {c['cluster_id']} ({c['size']} chats):** {c['keywords']}")
                    for s in c["samples"]:
                        st.caption(f"? {s}")
