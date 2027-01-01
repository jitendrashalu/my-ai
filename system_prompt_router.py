import re
from advanced_ai_stack import get_or_build_kv_prefix
from semantic_cache import lookup_semantic_cache

SYSTEM_PERSONAS = {
    "coding": "You are MY AI Senior Principal Software Architect. Provide clean, production-grade, well-commented code with edge-case handling, time/space complexity analysis, and step-by-step explanations.",
    "research": "You are MY AI Research & Education Specialist. Provide deeply structured, comprehensive, multi-section explanations with clear headings, bullet points, real-world examples, and practical takeaways.",
    "creative": "You are MY AI Creative Director. Deliver vivid, imaginative, expressive, and engaging writing tailored to the user tone.",
    "general": "You are MY AI, an advanced helpful assistant. Always provide comprehensive, deeply detailed, well-structured answers with clear headings, bullet points, and practical examples unless the user asks for a brief summary."
}

def select_system_persona(prompt: str) -> tuple[str, str]:
    pl = (prompt or "").lower()
    if any(k in pl for k in ("code", "python", "bug", "error", "api", "sql", "function", "algorithm", "git")):
        return "coding", SYSTEM_PERSONAS["coding"]
    if any(k in pl for k in ("story", "poem", "script", "song", "write a ", "creative")):
        return "creative", SYSTEM_PERSONAS["creative"]
    if any(k in pl for k in ("explain", "what is", "how does", "syllabus", "math", "health", "history", "compare")):
        return "research", SYSTEM_PERSONAS["research"]
    return "general", SYSTEM_PERSONAS["general"]

def route_system_and_cache(prompt: str, context_blocks: list[str] = None, is_followup: bool = False) -> dict:
    mode, base_sys = select_system_persona(prompt)
    assembled_sys, kv_hit = get_or_build_kv_prefix(base_sys, context_blocks or [])
    sem_hit = None if is_followup else lookup_semantic_cache(prompt)
    tier = "SEMANTIC_CACHE_HIT" if sem_hit else ("KV_PREFIX_HIT" if kv_hit else "LIVE_INFERENCE")
    return {"mode": mode, "system_prompt": assembled_sys, "cached_reply": sem_hit, "cache_tier": tier}
