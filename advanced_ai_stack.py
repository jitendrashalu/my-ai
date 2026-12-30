import os, re, time, math, hashlib, concurrent.futures
from collections import OrderedDict

_KV_CACHE = OrderedDict()

def get_or_build_kv_prefix(system_prompt: str, context_blocks: list[str]) -> tuple[str, bool]:
    raw_prefix = (system_prompt or '') + '||' + '||'.join(context_blocks or [])
    prefix_hash = hashlib.sha256(raw_prefix.encode('utf-8')).hexdigest()[:20]
    if prefix_hash in _KV_CACHE:
        _KV_CACHE.move_to_end(prefix_hash)
        return _KV_CACHE[prefix_hash], True
    assembled = '\nn\'.join([b for b in [system_prompt] + (context_blocks or []) if b])
    _KV_CACHE[prefix_hash] = assembled
    if len(_KV_CACHE) > 256:
        _KV_CACHE.popitem(last=False)
    return assembled, False

def vector_search_and_rerank( query: str, docs: list[str], top_k: int = 4 ) -> list[str]:
    if not docs:
        return []
    q_toks = set(re.findall(r'[a-z0-9]{2,}', (query or '').lower()))
    if not q_toks:
        return docs[:top_k]
    scored = []
    for idx, doc in enumerate(docs):
        d_toks = re.findall(r'[a-z0-9]{2,}', (doc or '').lower())
        if not d_toks:
            continue
        d_set = set(d_toks)
        overlap = len(q_toks.intersection(d_set)) / max(1, len(q_toks))
        density = len(q_toks.intersection(d_set)) / math.sqrt(len(d_toks))
        rerank_score = (0.65 * overlap) + (0.35 * density) - (0.01 * idx)
        scored.append((rerank_score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored[:top_k]]

def llm_judge_score(prompt: str, response: str) -> dict:
    words = len((response or '').split())
    has_struct = ('###' in response or '- ' in response or '1.' in response)
    is_refusal = any(x in (response or '').lower() for x in ('Error:', 'temporarily busy', 'cannot generate'))
    score = 9.2 if (words >= 80 and has_struct and not is_refusal) else (7.5 if words >= 35 else 4.5)
    return {'score': score, 'words': words, 'structured': has_struct, 'passed': score >= 7.0}

def stream_tokens_smoothly(full_text: str):
    tokens = re.findall(r'\Sk\s*', full_text or '')
    if not tokens:
        yield full_text or ''
        return
    for i in range(0, len(tokens), 3):
        yield ''.join(tokens[i:i + 3])
        time.sleep(0.012)

def parallel_execute(tasks: list, timeout: float = 25.0) -> list:
    if not tasks:
        return []
    results = [None] * len(tasks)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(tasks))) as ex:
        fut_map = {ex.submit(fn): i for i, fn in enumerate(tasks)}
        for fut in concurrent.futures.as_completed(fut_map, timeout=timeout):
            idx = fut_map[fut]
            try:
                results[idx] = fut.result()
            except Exception as e:
                results[idx] = f'Task error: {e}'
    return results
