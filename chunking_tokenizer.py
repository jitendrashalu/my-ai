import re
import math
from collections import Counter
import numpy as np

# Try tiktoken (exact BPE tokens); fallback to calibrated subword estimator (~3.7 chars/token)
try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None

def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    # Subword-aware fallback (splits punctuation, numbers, CamelCase, and words)
    subwords = re.findall(r"[A-Za-z]+(?:'[a-z]+)?|[0-9]{1,3}|[^\sA-Za-z0-9]", text)
    return max(1, int(len(subwords) * 1.15))

def tokenize_subwords(text: str) -> list[str]:
    if _ENC is not None:
        return [str(t) for t in _ENC.encode(text)]
    return re.findall(r"[a-z0-9]{2,}", text.lower())

def _sentence_similarity(s1: str, s2: str) -> float:
    t1 = Counter(re.findall(r"[a-z0-9]{3,}", s1.lower()))
    t2 = Counter(re.findall(r"[a-z0-9]{3,}", s2.lower()))
    if not t1 or not t2:
        return 0.0
    common = set(t1.keys()) & set(t2.keys())
    num = sum(t1[w] * t2[w] for w in common)
    den = math.sqrt(sum(v * v for v in t1.values())) * math.sqrt(sum(v * v for v in t2.values()))
    return num / den if den > 0 else 0.0

def recursive_token_chunk(text: str, max_tokens: int = 256, overlap_tokens: int = 32) -> list[str]:
    """Structure-aware recursive splitter that preserves code blocks, headers, and exact token budgets."""
    if not text or not text.strip():
        return []

    # 1. Protect fenced code blocks & split by Markdown headings / double newlines first
    blocks = re.split(r"(\n#{1,4}\s+[^\n]+|\n`[\s\(\S\)]*?`\n|\n\n+)", text)
    units = []
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        if count_tokens(b) <= max_tokens:
            units.append(b)
        else:
            # Split oversized paragraphs into sentences while keeping punctuation
            sents = re.split(r"(?<=[.!?])\s+", b)
            units.extend([s.strip() for s in sents if s.strip()])

    chunks = []
    current_units = []
    current_toks = 0

    for unit in units:
        u_toks = count_tokens(unit)
        if current_toks + u_toks <= max_tokens:
            current_units.append(unit)
            current_toks += u_toks
        else:
            if current_units:
                chunks.append("\n".join(current_units).strip())
            # Build token-bounded overlap from trailing units
            overlap_units = []
            ov_toks = 0
            for prev in reversed(current_units):
                pt = count_tokens(prev)
                if ov_toks + pt <= overlap_tokens:
                    overlap_units.insert(0, prev)
                    ov_toks += pt
                else:
                    break
            current_units = overlap_units + [unit]
            current_toks = ov_toks + u_toks

    if current_units:
        chunks.append("\n".join(current_units).strip())
    return chunks

def semantic_topic_chunk(text: str, max_tokens: int = 300, sim_threshold: float = 0.12) -> list[str]:
    """Splits text whenever lexical/semantic similarity drops between consecutive sentences."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip()) if s.strip()]
    if not sents:
        return []
    chunks = []
    curr = [sents[0]]
    curr_toks = count_tokens(sents[0])

    for i in range(1, len(sents)):
        sim = _sentence_similarity(sents[i - 1], sents[i])
        s_toks = count_tokens(sents[i])
        # Break on topic shift (low similarity) once chunk has enough context, or at max_tokens
        if (sim < sim_threshold and curr_toks >= 80) or (curr_toks + s_toks > max_tokens):
            chunks.append(" ".join(curr))
            curr = [sents[i]]
            curr_toks = s_toks
        else:
            curr.append(sents[i])
            curr_toks += s_toks

    if curr:
        chunks.append(" ".join(curr))
    return chunks

def hierarchical_parent_child_chunks(text: str, parent_tokens: int = 512, child_tokens: int = 128) -> list[dict]:
    """Small-to-Big retrieval: embeds precise 128-token child chunks linked to rich 512-token parent context."""
    parents = recursive_token_chunk(text, max_tokens=parent_tokens, overlap_tokens=48)
    records = []
    for p_idx, p_text in enumerate(parents):
        children = recursive_token_chunk(p_text, max_tokens=child_tokens, overlap_tokens=16)
        for c_idx, c_text in enumerate(children):
            records.append({
                "parent_id": p_idx,
                "child_id": f"{p_idx}_{c_idx}",
                "child_text": c_text,
                "parent_text": p_text,
                "tokens": count_tokens(c_text),
            })
    return records

def hybrid_smart_chunk(text: str, strategy: str = "recursive_token", max_tokens: int = 256, overlap_tokens: int = 32) -> list[str]:
    if strategy == "semantic":
        return semantic_topic_chunk(text, max_tokens=max_tokens)
    if strategy == "hierarchical":
        return [r["child_text"] for r in hierarchical_parent_child_chunks(text, parent_tokens=max_tokens * 2, child_tokens=max_tokens)]
    return recursive_token_chunk(text, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
