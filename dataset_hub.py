import os
import re
import json
import sqlite3
import urllib.parse
import urllib.request

os.makedirs("dataset_knowledge", exist_ok=True)
DATASET_DB = "dataset_knowledge/datasets.db"

DATASETS_META = {
    "openhermes": {
        "hf_id": "teknium/OpenHermes-2.5",
        "config": "default",
        "split": "train",
        "label": "OpenHermes 2.5 (Instruction & Synthesis)",
    },
    "codefeedback": {
        "hf_id": "m-a-p/CodeFeedback-Filtered-Instruction",
        "config": "default",
        "split": "train",
        "label": "CodeFeedback (Multi-Turn Coding & Debugging)",
    },
    "opencodereasoning": {
        "hf_id": "nvidia/OpenCodeReasoning",
        "config": "split_0",
        "split": "train",
        "label": "OpenCodeReasoning (Algorithmic Chain-of-Thought)",
    },
    "openthoughts3": {
        "hf_id": "open-thoughts/OpenThoughts3-1.2M",
        "config": "default",
        "split": "train",
        "label": "OpenThoughts 3 (Verified Math, Code & Science Reasoning)",
    },
    "synthetic2sft": {
        "hf_id": "PrimeIntellect/SYNTHETIC-2-SFT-verified",
        "config": "default",
        "split": "train",
        "label": "SYNTHETIC-2-SFT-verified (Long-Horizon Verified Trajectories)",
    },
    "fineweb": {
        "hf_id": "HuggingFaceFW/fineweb",
        "config": "sample-10BT",
        "split": "train",
        "label": "FineWeb (High-Quality Web Knowledge)",
    },
}

def init_dataset_db():
    with sqlite3.connect(DATASET_DB) as conn:
        conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS dataset_docs USING fts5(
                source,
                title,
                content,
                tokenize='porter unicode61'
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS dataset_stats (
                source TEXT PRIMARY KEY,
                row_count INTEGER DEFAULT 0
            )
        """)

def _extract_row_text(source: str, row: dict) -> tuple[str, str]:
    if source in ("openhermes", "openthoughts3"):
        convs = row.get("conversations") or []
        q = next((c.get("value", "") for c in convs if c.get("from") in ("human", "user")), "")
        a = next((c.get("value", "") for c in convs if c.get("from") in ("gpt", "assistant")), "")
        return q[:180], f"Problem: {q[:500]}\nVerified Reasoning & Answer: {a[:1400]}"
    elif source == "synthetic2sft":
        msgs = row.get("messages") or []
        q = next((m.get("content", "") for m in msgs if m.get("role") == "user"), str(row.get("prompt") or ""))
        a = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), str(row.get("response") or ""))
        return q[:180], f"Task: {q[:500]}\nVerified Trajectory: {a[:1400]}"
    elif source == "codefeedback":
        q = str(row.get("query") or row.get("instruction") or "")
        a = str(row.get("answer") or row.get("response") or "")
        return q[:180], f"Coding Task: {q[:500]}\nVerified Solution: {a[:1300]}"
    elif source == "opencodereasoning":
        q = str(row.get("input") or row.get("problem") or "")
        sol = str(row.get("solution") or row.get("output") or "")
        return q[:180], f"Algorithm Problem: {q[:450]}\nStep-by-Step Reasoning & Code: {sol[:1400]}"
    else:
        txt = str(row.get("text") or "")
        title = txt.splitlines()[0][:160] if txt else "FineWeb Reference"
        return title, txt[:1600]

def sync_dataset_slice(source: str, limit: int = 50) -> int:
    init_dataset_db()
    meta = DATASETS_META.get(source)
    if not meta:
        return 0
    base_ep = f"https://datasets-server{chr(46)}huggingface{chr(46)}co/rows"
    url = (
        f"{base_ep}?dataset={urllib.parse.quote(meta['hf_id'])}"
        f"&config={urllib.parse.quote(meta['config'])}"
        f"&split={urllib.parse.quote(meta['split'])}"
        f"&offset=0&length={min(limit, 100)}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "MY-AI-DatasetHub/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    rows = payload.get("rows", [])
    inserted = 0
    with sqlite3.connect(DATASET_DB) as conn:
        for item in rows:
            r = item.get("row", {})
            title, content = _extract_row_text(source, r)
            if content.strip():
                conn.execute(
                    "INSERT INTO dataset_docs (source, title, content) VALUES (?, ?, ?)",
                    (source, title, content),
                )
                inserted += 1
        conn.execute(
            "INSERT INTO dataset_stats (source, row_count) VALUES (?, ?) "
            "ON CONFLICT(source) DO UPDATE SET row_count = row_count + excluded.row_count",
            (source, inserted),
        )
    return inserted

def ensure_seed_knowledge():
    init_dataset_db()
    with sqlite3.connect(DATASET_DB) as conn:
        existing = {r[0] for r in conn.execute("SELECT DISTINCT source FROM dataset_docs").fetchall()}
        seeds = [
            ("openthoughts3", "Step-by-Step Verified STEM & Math Reasoning",
             "Decompose complex math, physics, or logic problems into explicit lemmas, verify intermediate equations, and double-check boundary conditions before stating the final result."),
            ("synthetic2sft", "Long-Horizon Multi-Step Verification Trajectory",
             "Plan sub-goals sequentially, validate each intermediate conclusion against constraints, self-correct inconsistencies immediately, and output a clean verified solution."),
            ("opencodereasoning", "Algorithmic Optimization & Edge-Case Verification",
             "Analyze time/space complexity first (aim for O(n) or O(n log n)). Check empty inputs, duplicates, and integer overflow before writing clean modular code."),
            ("codefeedback", "Iterative Debugging & Root-Cause Code Refinement",
             "Reproduce the exact traceback, isolate the failing state transition, apply the minimal targeted fix, and verify edge cases without breaking existing interfaces."),
            ("openhermes", "Structured Multi-Domain Instruction Synthesis",
             "Lead with the direct core answer, organize multi-step explanations into scannable sections with concrete examples, and avoid filler."),
            ("fineweb", "Grounded Factual Web Knowledge Synthesis",
             "Cross-verify technical claims, dates, and definitions against authoritative web corpus context and state clear caveats when data is uncertain."),
        ]
        missing = [s for s in seeds if s[0] not in existing]
        if missing:
            conn.executemany("INSERT INTO dataset_docs (source, title, content) VALUES (?, ?, ?)", missing)

def route_and_retrieve(query: str, top_k: int = 2) -> tuple[str, str]:
    ensure_seed_knowledge()
    ql = query.lower()

    if any(k in ql for k in ["math", "theorem", "proof", "equation", "calculus", "physics", "chemistry", "integral", "probability", "olympiad"]):
        target = "openthoughts3"
    elif any(k in ql for k in ["step by step", "reason", "deduce", "puzzle", "logic", "verify", "multi-step", "analyze deeply", "strategy"]):
        target = "synthetic2sft"
    elif any(k in ql for k in ["algorithm", "dynamic programming", "time complexity", "leetcode", "optimize", "graph", "tree", "binary search"]):
        target = "opencodereasoning"
    elif any(k in ql for k in ["code", "python", "bug", "error", "traceback", "function", "api", "sql", "javascript", "html", "css", "fix", "script"]):
        target = "codefeedback"
    elif any(k in ql for k in ["who is", "what is", "history", "when did", "capital", "science", "news", "define", "explain"]):
        target = "fineweb"
    else:
        target = "openhermes"

    tokens = [w for w in re.findall(r"[a-zA-Z0-9]{3,}", ql) if w not in {"the", "and", "for", "with", "how", "what", "this", "that"}]
    fts_query = " OR ".join(tokens[:8])

    matches = []
    if fts_query:
        try:
            with sqlite3.connect(DATASET_DB) as conn:
                matches = conn.execute(
                    "SELECT title, content FROM dataset_docs WHERE source = ? AND dataset_docs MATCH ? LIMIT ?",
                    (target, fts_query, top_k),
                ).fetchall()
                if not matches:
                    matches = conn.execute(
                        "SELECT title, content FROM dataset_docs WHERE dataset_docs MATCH ? LIMIT ?",
                        (fts_query, top_k),
                    ).fetchall()
        except Exception:
            matches = []

    if not matches:
        with sqlite3.connect(DATASET_DB) as conn:
            matches = conn.execute(
                "SELECT title, content FROM dataset_docs WHERE source = ? LIMIT 1",
                (target,),
            ).fetchall()

    label = DATASETS_META[target]["label"]
    context_block = "\n\n".join(f"[{label} | {t}]\n{c}" for t, c in matches)
    return label, context_block
