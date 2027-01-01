import os, re, math, hashlib, sqlite3
from collections import OrderedDict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "user_credentials", "semantic_cache.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

_HOT_CACHE = OrderedDict()
_DIM = 64

def _conn():
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.execute("PRAGMA journal_mode=WAL;")
    c.execute("CREATE TABLE IF NOT EXISTS sem_cache (id INTEGER PRIMARY KEY AUTOINCREMENT, prompt TEXT NOT NULL, response TEXT NOT NULL, vec_csv TEXT NOT NULL, hits INTEGER DEFAULT 1, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
    return c

def _text_to_vec(text: str) -> list[float]:
    clean = re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower()).strip()
    tokens = clean.split()
    grams = tokens + [clean[i:i+3] for i in range(max(0, len(clean) - 2))]
    vec = [0.0] * _DIM
    for g in grams:
        h = int(hashlib.blake2b(g.encode("utf-8"), digest_size=4).hexdigest(), 16)
        vec[h % _DIM] += 1.0 if ((h >> 8) & 1) else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]

def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))

_VOLATILE = ("today", "now", "latest", "current", "weather", "price", "news", "time", "date", "schedule", "email", "img", "image", "pic", "video", "draw", "make ", "create ")

def lookup_semantic_cache(prompt: str, threshold: float = 0.86) -> str | None:
    pl = (prompt or "").lower().strip()
    if len(pl.split()) < 3 or any(w in pl for w in _VOLATILE): return None
    qv = _text_to_vec(pl)
    best_s, best_r, best_id = 0.0, None, None
    for _, (v, r) in list(_HOT_CACHE.items()):
        sim = _cosine(qv, v)
        if sim > best_s: best_s, best_r = sim, r
    if best_s >= threshold and best_r: return best_r
    try:
        with _conn() as c:
            rows = c.execute("SELECT id, response, vec_csv FROM sem_cache ORDER BY id DESC LIMIT 250").fetchall()
        for rid, resp, vcsv in rows:
            sim = _cosine(qv, [float(x) for x in vcsv.split(",")])
            if sim > best_s: best_s, best_r, best_id = sim, resp, rid
        if best_s >= threshold and best_r:
            _HOT_CACHE[pl] = (qv, best_r)
            if len(_HOT_CACHE) > 128: _HOT_CACHE.popitem(last=False)
            if best_id:
                with _conn() as c: c.execute("UPDATE sem_cache SET hits = hits + 1 WHERE id = ?", (best_id,))
            return best_r
    except Exception: pass
    return None

def store_semantic_cache(prompt: str, response: str) -> None:
    pl = (prompt or "").lower().strip()
    if len(pl.split()) < 3 or len(response or "") < 40 or any(w in pl for w in _VOLATILE): return
    if "Error:" in response or "temporarily busy" in response: return
    vec = _text_to_vec(pl)
    _HOT_CACHE[pl] = (vec, response)
    if len(_HOT_CACHE) > 128: _HOT_CACHE.popitem(last=False)
    try:
        with _conn() as c:
            c.execute("INSERT INTO sem_cache (prompt, response, vec_csv) VALUES (?, ?, ?)", (prompt[:400], response[:12000], ",".join(f"{x:.5f}" for x in vec)))
    except Exception: pass
