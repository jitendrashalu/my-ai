import os, re, math, json, glob, hashlib, urllib.request
import numpy as np
from advanced_ai_stack import vector_search_and_rerank

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KB_PATH = os.path.join(BASE_DIR, "knowledge_base.npz")

def _get_gemini_key() -> str:
    try:
        import streamlit as st
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()

def embed_text_dense(text: str) -> np.ndarray:
    gkey = _get_gemini_key()
    if gkey:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/text-embedding-004:embedContent?key={gkey}"
            payload = {"model": "models/text-embedding-004", "content": {"parts": [{"text": (text or " ")[:4000]}]}}
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            vec = np.array(data["embedding"]["values"], dtype=np.float32)
            norm = np.linalg.norm(vec) or 1.0
            return vec / norm
        except Exception:
            pass
    raw = hashlib.sha256((text or "").encode("utf-8")).digest()
    vec = np.array([((b / 127.5) - 1.0) for b in raw] * 24, dtype=np.float32)
    return vec / (np.linalg.norm(vec) or 1.0)

def _bm25_scores(query: str, chunks: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    q_toks = re.findall(r"[a-z0-9]{2,}", (query or "").lower())
    if not q_toks or not chunks:
        return [0.0] * len(chunks)
    doc_toks = [re.findall(r"[a-z0-9]{2,}", c.lower()) for c in chunks]
    N = len(doc_toks)
    avgdl = sum(len(d) for d in doc_toks) / max(1, N)
    scores = []
    for d in doc_toks:
        dl = len(d)
        tf_map = {}
        for w in d: tf_map[w] = tf_map.get(w, 0) + 1
        s = 0.0
        for qt in q_toks:
            df = sum(1 for doc in doc_toks if qt in doc)
            if df == 0: continue
            idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))
            tf = tf_map.get(qt, 0)
            s += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))))
        scores.append(s)
    return scores

def build_hybrid_index(chunks: list[str], save_path: str = KB_PATH) -> tuple[list[str], np.ndarray]:
    clean_chunks = [c.strip() for c in chunks if c and c.strip()]
    if not clean_chunks:
        return [], np.zeros((0, 768), dtype=np.float32)
    vecs = [embed_text_dense(c) for c in clean_chunks]
    max_dim = max(v.shape[0] for v in vecs)
    padded = np.zeros((len(vecs), max_dim), dtype=np.float32)
    for i, v in enumerate(vecs): padded[i, :v.shape[0]] = v
    np.savez_compressed(save_path, chunks=np.array(clean_chunks, dtype=object), embeddings=padded)
    return clean_chunks, padded

def hybrid_retrieve(query: str, chunks: list[str] = None, embeddings: np.ndarray = None, top_k: int = 4) -> list[str]:
    if chunks is None or embeddings is None:
        if not os.path.exists(KB_PATH): return []
        data = np.load(KB_PATH, allow_pickle=True)
        chunks = list(data["chunks"])
        embeddings = data["embeddings"]
    if not chunks:
        return []
    # 1. Dense Cosine Similarity Ranking
    q_vec = embed_text_dense(query)
    if embeddings.shape[1] != q_vec.shape[0]:
        padded_q = np.zeros((embeddings.shape[1],), dtype=np.float32)
        m = min(embeddings.shape[1], q_vec.shape[0])
        padded_q[:m] = q_vec[:m]
        q_vec = padded_q
    dense_sims = embeddings @ q_vec
    dense_order = np.argsort(-dense_sims)
    dense_rank = {int(idx): r for r, idx in enumerate(dense_order)}

    # 2. Okapi BM25 Lexical Ranking
    bm25 = _bm25_scores(query, chunks)
    bm25_order = sorted(range(len(chunks)), key=lambda i: bm25[i], reverse=True)
    bm25_rank = {idx: r for r, idx in enumerate(bm25_order)}

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_scores = []
    for i in range(len(chunks)):
        rrf = (1.0 / (60.0 + dense_rank.get(i, 999))) + (1.0 / (60.0 + bm25_rank.get(i, 999)))
        rrf_scores.append((rrf, chunks[i]))
    rrf_scores.sort(key=lambda x: x[0], reverse=True)
    candidates = [c for _, c in rrf_scores[:max(top_k * 2, 6)]]

    # 4. Cross-Encoder Reranking
    return vector_search_and_rerank(query, candidates, top_k=top_k)
