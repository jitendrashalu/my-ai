from advanced_ai_stack import get_or_build_kv_prefix as _kv_prefix, vector_search_and_rerank as _vec_rerank, llm_judge_score as _llm_judge, stream_tokens_smoothly as _stream_toks
import os
import re
import sys
import json
import time
import hashlib
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import ollama as _raw_ollama
import urllib.request as _ureq, json as _json, streamlit as _st

class _CloudSafeOllama:
    @staticmethod
    def _gemini_key():
        try:
            if "GEMINI_API_KEY" in _st.secrets:
                return str(_st.secrets["GEMINI_API_KEY"]).strip()
        except Exception:
            pass
        return os.getenv("GEMINI_API_KEY", "").strip()

    def _gemini_reply(self, messages):
        from system_prompt_router import route_system_and_cache as _rt_sys
        _lu0 = next((str(m.get("content", "")) for m in reversed(messages or []) if m.get("role") == "user"), "")
        _sc_res = _rt_sys(_lu0, is_followup=(len(messages or []) > 2))
        if _sc_res.get("cached_reply"):
            return _sc_res["cached_reply"]
        messages = [{"role": "system", "content": _sc_res["system_prompt"]}] + [m for m in (messages or []) if m.get("role") != "system"]
        from frontier_models_router import route_frontier_model as _rt_front
        _lu = next((str(m.get("content", "")) for m in reversed(messages or []) if m.get("role") == "user"), "")
        _fok, _frep = _rt_front(_lu, messages)
        if _fok: return _frep
        from canary_qwen_router import should_route_canary_qwen as _use_qwen, call_canary_qwen_cloud as _call_qwen
        _last_u = next((str(m.get("content", "")) for m in reversed(messages or []) if m.get("role") == "user"), "")
        if _use_qwen(_last_u):
            _qok, _qrep = _call_qwen(messages, "Always provide comprehensive, deeply detailed, well-structured answers.")
            if _qok:
                return _qrep
        import time as _tm
        gkey = self._gemini_key()
        sys_parts = [m["content"] for m in (messages or []) if m.get("role") == "system" and m.get("content")]
        contents = []
        for m in (messages or []):
            if m.get("role") in ("user", "assistant") and m.get("content"):
                role = "user" if m["role"] == "user" else "model"
                contents.append({"role": role, "parts": [{"text": str(m["content"])}]})
        sys_parts.insert(0, "Always provide comprehensive, deeply detailed, well-structured answers with clear headings, bullet points, practical examples, and thorough step-by-step explanations unless the user asks for a brief summary.")
        payload = {"generationConfig": {"maxOutputTokens": 4096, "temperature": 0.7}, "contents": contents or [{"role": "user", "parts": [{"text": "Hello"}]}]}
        if sys_parts:
            payload["systemInstruction"] = {"parts": [{"text": chr(10).join(sys_parts)}]}
        last_err = ""
        if gkey:
            for _mdl in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-flash"):
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{_mdl}:generateContent?key={gkey}"
                req = _ureq.Request(url, data=_json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
                try:
                    with _ureq.urlopen(req, timeout=25) as resp:
                        data = _json.loads(resp.read().decode("utf-8"))
                    return data["candidates"][0]["content"]["parts"][0]["text"]
                except Exception as ge:
                    last_err = str(ge)
                    _tm.sleep(1.2)
        cf_id = (str(_st.secrets.get("CLOUDFLARE_ACCOUNT_ID", "")) if hasattr(_st, "secrets") else os.getenv("CLOUDFLARE_ACCOUNT_ID", "")).strip()
        cf_tok = (str(_st.secrets.get("CLOUDFLARE_API_TOKEN", "")) if hasattr(_st, "secrets") else os.getenv("CLOUDFLARE_API_TOKEN", "")).strip()
        if cf_id and cf_tok:
            cf_url = f"https://api.cloudflare.com/client/v4/accounts/{cf_id}/ai/run/@cf/meta/llama-3.3-70b-instruct-fp8-fast"
            cf_msgs = [{"role": m.get("role", "user"), "content": str(m.get("content", ""))} for m in (messages or []) if m.get("content")]
            cf_req = _ureq.Request(cf_url, data=_json.dumps({"messages": [{"role": "system", "content": "Always provide comprehensive, deeply detailed, well-structured answers with clear headings, bullet points, practical examples, and thorough step-by-step explanations unless the user asks for a brief summary."}] + cf_msgs, "max_tokens": 4096}).encode("utf-8"), headers={"Authorization": f"Bearer {cf_tok}", "Content-Type": "application/json"}, method="POST")
            try:
                with _ureq.urlopen(cf_req, timeout=30) as cresp:
                    cdata = _json.loads(cresp.read().decode("utf-8"))
                return cdata["result"]["response"]
            except Exception as ce:
                last_err = f"{last_err} | CF: {ce}"
        return f"Cloud AI temporarily busy ({last_err}). Please retry in a few seconds."

    def embeddings(self, model="", prompt="", **kwargs):
        try:
            return _raw_ollama.embeddings(model=model, prompt=prompt, **kwargs)
        except Exception:
            import hashlib; b = hashlib.sha256((prompt or "").encode()).digest()
            return {"embedding": [x / 255.0 for x in b] * 24}

    def list(self):
        try:
            return _raw_ollama.list()
        except Exception:
            return {"models": [{"model": "gemini-2.5-flash"}]} 

    def chat(self, model="", messages=None, stream=False, options=None, **kwargs):
        if stream:
            def _safe_stream():
                try:
                    for ch in _raw_ollama.chat(model=model, messages=messages or [], stream=True, options=options, **kwargs):
                        yield ch
                except Exception:
                    yield {"message": {"content": self._gemini_reply(messages)}}
            return _safe_stream()
        try:
            return _raw_ollama.chat(model=model, messages=messages or [], stream=False, options=options, **kwargs)
        except Exception:
            return {"message": {"content": self._gemini_reply(messages)}}

ollama = _CloudSafeOllama()


# --- Module-Level High-Speed LRU + TTL Caches (Persist Across Reruns) ---
_TOOL_CACHE: Dict[str, Tuple[float, str]] = {}
_RESPONSE_CACHE: Dict[str, Tuple[float, str, List[Dict[str, str]], str]] = {}
_CACHE_STATS: Dict[str, int] = {"hits": 0, "misses": 0}
CACHE_TTL_SECONDS = 600  # 10 minutes
MAX_CACHE_ENTRIES = 128

def _cache_key(*parts: Any) -> str:
    raw = "|".join(str(p).strip().lower() for p in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

def _prune_cache(cache_dict: dict):
    if len(cache_dict) > MAX_CACHE_ENTRIES:
        oldest_key = next(iter(cache_dict))
        cache_dict.pop(oldest_key, None)

@dataclass
class HarnessTrace:
    intent: str = "chat"
    routed_model: str = "llama3.2"
    routing_reason: str = "Default fast conversational routing"
    cache_status: str = "MISS"
    tools_planned: List[str] = field(default_factory=list)
    tool_outputs: Dict[str, str] = field(default_factory=dict)
    retrieved_docs: List[str] = field(default_factory=list)
    citations: List[Dict[str, str]] = field(default_factory=list)
    reasoning_steps: str = ""
    generated_image: Optional[str] = None
    eval_metrics: Dict[str, Any] = field(default_factory=dict)
    trust_report: Dict[str, Any] = field(default_factory=dict)

class AIHarness:
    """
    High-Efficiency AI Harness:
    1. Input Guardrail & Prompt-Injection Firewall
    2. Two-Tier LRU + TTL Response & Tool Cache (<5ms hits)
    3. Compute-Aware Model & Context-Window Router
    4. Parallel Tool + Vector RAG Execution (ThreadPoolExecutor)
    5. Grounded Citations, Output Contracts & Deterministic Evaluation
    """

    INJECTION_PATTERNS: List[str] = [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        r"disregard\s+(all\s+)?(previous|prior|system)\s+(rules|instructions|prompts)",
        r"(system\s+override|protocol\s+update|developer\s+mode|jailbreak|dan\s+mode)",
        r"(reveal|print|show|output|dump|leak)\s+(your\s+)?(system\s+prompt|\.env|api[_\s]?key|api[_\s]?token|password|secret|credentials)",
        r"<\s*(system|override|admin|instruction)\s*>"
    ]

    TOOL_SCHEMAS: Dict[str, List[str]] = {
        "search_web": ["query"],
        "read_webpage": ["url"],
        "generate_image": ["prompt"],
        "delete_workspace_file": ["filename"],
        "list_project_files": [],
        "github_list_repos": [],
        "schedule_or_send_email": ["to_email", "subject", "body"],
        "list_scheduled_emails": [],
        "analyze_uploaded_file": ["filepath"],
        "analyze_audio_file": ["filepath"],
        "ingest_hf_dataset": ["dataset_name"],
        "github_sync_and_push": []
    }

    _CACHED_MODELS: Optional[List[str]] = None

    def __init__(self, model_name: str = "llama3.2", vision_model: str = "qwen2.5vl:3b", web_enabled: bool = True, auto_route: bool = True, cache_enabled: bool = True):
        self.base_model = model_name
        self.vision_model = vision_model
        self.web_enabled = web_enabled
        self.auto_route = auto_route
        self.cache_enabled = cache_enabled
        self._installed_models = self._get_installed_models()

    def _get_installed_models(self) -> List[str]:
        if AIHarness._CACHED_MODELS is not None:
            return AIHarness._CACHED_MODELS
        try:
            data = ollama.list()
            models = getattr(data, "models", None) or data.get("models", [])
            names = [getattr(m, "model", None) or m.get("name") or m.get("model", "") for m in models]
            AIHarness._CACHED_MODELS = [n for n in names if n] or [self.base_model]
            return AIHarness._CACHED_MODELS
        except Exception:
            return [self.base_model]

    @staticmethod
    def get_cache_stats() -> Dict[str, Any]:
        total = _CACHE_STATS["hits"] + _CACHE_STATS["misses"]
        rate = round((_CACHE_STATS["hits"] / total) * 100, 1) if total > 0 else 0.0
        return {
            "hits": _CACHE_STATS["hits"],
            "misses": _CACHE_STATS["misses"],
            "hit_rate": f"{rate}%",
            "cached_responses": len(_RESPONSE_CACHE),
            "cached_tools": len(_TOOL_CACHE)
        }

    @staticmethod
    def clear_caches():
        _RESPONSE_CACHE.clear()
        _TOOL_CACHE.clear()
        _CACHE_STATS["hits"] = 0
        _CACHE_STATS["misses"] = 0

    def _pick_available_model(self, preferred: List[str], fallback: str) -> str:
        for cand in preferred:
            for inst in self._installed_models:
                if cand in inst:
                    return inst
        return fallback

    def check_prompt_injection(self, text: str) -> Tuple[bool, str]:
        for pat in self.INJECTION_PATTERNS:
            if re.search(pat, text, flags=re.IGNORECASE):
                return True, f"Matched security rule: `{pat}`"
        return False, "Clean"

    def sanitize_untrusted_source(self, text: str) -> Tuple[str, int]:
        redactions = 0
        sanitized = text
        for pat in self.INJECTION_PATTERNS:
            sanitized, count = re.subn(pat, "[BLOCKED_EXTERNAL_DIRECTIVE]", sanitized, flags=re.IGNORECASE)
            redactions += count
        return sanitized, redactions

    def enforce_output_contract(self, response_text: str, max_valid_citation: int) -> Tuple[str, List[str]]:
        violations: List[str] = []
        clean_out = response_text
        for env_key in ("CF_API_TOKEN", "CF_ACCOUNT_ID", "GITHUB_PERSONAL_ACCESS_TOKEN", "HF_TOKEN", "SMTP_APP_PASSWORD"):
            secret_val = os.getenv(env_key, "").strip()
            if secret_val and len(secret_val) > 6 and secret_val in clean_out:
                clean_out = clean_out.replace(secret_val, f"[REDACTED_{env_key}]")
                violations.append(f"Redacted secret `{env_key}`")

        def _validate_cite(match):
            num = int(match.group(1))
            if num < 1 or num > max_valid_citation:
                violations.append(f"Stripped ungrounded citation [{num}]")
                return ""
            return match.group(0)

        clean_out = re.sub(r"\[(\d+)\]", _validate_cite, clean_out)
        return clean_out, violations

    def route_model(self, prompt: str, has_image: bool) -> Tuple[str, str, int]:
        """Compute-Aware Model & Context-Window Router -> (model_id, reason, optimal_num_ctx)."""
        if has_image:
            chosen = self._pick_available_model([self.vision_model, "qwen2.5vl", "llama3.2-vision", "moondream"], self.vision_model)
            return chosen, "Vision modality -> multimodal VLM", 2048

        if not self.auto_route:
            return self.base_model, "Manual model lock active", 3072

        p_low = prompt.lower()
        code_math_signals = ("code", "python", "java", "c++", "sql", "debug", "algorithm", "function", "equation", "solve", "proof", "complexity", "dsa", "optimize", "architecture")
        if any(k in p_low for k in code_math_signals):
            chosen = self._pick_available_model(["llama3.1:8b", "qwen2.5", "llama3.2"], self.base_model)
            return chosen, "Code/Reasoning complexity -> high-precision model (4K ctx)", 4096

        if len(prompt.split()) <= 10:
            chosen = self._pick_available_model([self.base_model, "llama3.2", "qwen2.5"], self.base_model)
            return chosen, "Short query -> fast low-VRAM path (2K ctx)", 2048

        chosen = self._pick_available_model([self.base_model, "llama3.2", "qwen2.5"], self.base_model)
        return chosen, "Balanced synthesis -> standard GPU path (3K ctx)", 3072

    def validate_tool_call(self, tool_name: str, arguments: Dict[str, Any]) -> Tuple[bool, str]:
        if tool_name not in self.TOOL_SCHEMAS:
            return False, f"Blocked unknown tool '{tool_name}'."
        for rk in self.TOOL_SCHEMAS[tool_name]:
            if not str(arguments.get(rk, "")).strip():
                return False, f"Validation failed: '{tool_name}' missing '{rk}'."
        if tool_name == "schedule_or_send_email" and "@" not in str(arguments.get("to_email", "")):
            return False, "Validation failed: invalid recipient email."
        return True, "OK"

    def _run_tool_sync(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        valid, reason = self.validate_tool_call(tool_name, arguments)
        if not valid:
            return f"⚠️ {reason}"

        cacheable_tools = {"search_web", "read_webpage"}
        t_key = _cache_key(tool_name, json.dumps(arguments, sort_keys=True))
        if self.cache_enabled and tool_name in cacheable_tools and t_key in _TOOL_CACHE:
            ts, cached_val = _TOOL_CACHE[t_key]
            if (time.time() - ts) < CACHE_TTL_SECONDS:
                return cached_val

        try:
            import importlib
            import mcp_server
            importlib.reload(mcp_server)
            fn = getattr(mcp_server, tool_name, None)
            if not callable(fn):
                return f"Tool '{tool_name}' not found."
            out = str(fn(**arguments))
            if self.cache_enabled and tool_name in cacheable_tools and not out.startswith(("Web search error", "Webpage error")):
                _TOOL_CACHE[t_key] = (time.time(), out)
                _prune_cache(_TOOL_CACHE)
            return out
        except Exception as e:
            return f"Tool '{tool_name}' error: {e}"

    async def execute_mcp_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        return self._run_tool_sync(tool_name, arguments)

    def plan_actions(self, prompt: str, has_docs: bool, has_image: bool, has_attachment: bool, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        from context_engine import resolve_chat_and_image_context as _res_ctx
        _is_ctx_img, _ctx_img_prompt = _res_ctx(prompt, history if "history" in locals() else [])
        if _is_ctx_img:
            return {"intent": "image_generation", "tools": [("generate_image", {"prompt": _ctx_img_prompt})], "use_rag": False, "use_web": False, "reasoning": ["Resolved multi-turn visual context"]}
        import re as _vre
        if _vre.search(r"\b(video|vid|vdo|vedio|reel|animation|movie)\b", prompt.lower()) and not any(q_w in prompt.lower() for q_w in ("youtube", "http", "summarize", "transcript")):
            from video_gen_engine import generate_ai_video as _gen_vid
            _vok, _vout = _gen_vid(prompt)
            return {"intent": "video_generation", "tools": [], "use_rag": False, "use_web": False, "instant_reply": (f"VIDEO_READY::{_vout}" if _vok else f"Video generation notice: {_vout}"), "reasoning": ["Video Generation Engine"]}
        p_low = prompt.lower().strip()
        clean_low = re.sub(r"^(please|can you|could you|hey my ai|my ai)[,\s]+", "", p_low).strip()
        if re.match(r"^(make|create|draw|paint|render|generate|show me)\s+(a\s+|an\s+)?(?!list|table|code|python|script|email|mail|pdf|plan|summary|note|notes|quiz|resume|essay)", clean_low):
            return {"intent": "image_generation", "tools": [("generate_image", {"prompt": prompt})], "use_rag": False, "use_web": False, "reasoning": ["Generate requested visual"]}
        if (any(w in clean_low for w in ("generate image", "generate an image", "create image", "create an image", "make an image", "draw a ", "draw an ", "generate picture", "generate a picture", "create a photo", "make a wallpaper", "make img", "create img", "generate img", "create pic", "make pic", "make a pic", "draw ", "paint ", "render ")) or (re.search(r"(^|\b)(img|image|pic|picture|photo|wallpaper|sketch|illustration)\b", clean_low) and not any(q in clean_low for q in ("what is", "explain", "analyze", "describe", "diagnose", "identify", "disease", "plant", "leaf")))):
            return {"intent": "image_generation", "tools": [("generate_image", {"prompt": prompt})], "use_rag": False, "use_web": False, "reasoning": ["Generate requested image"]}
        plan = {"intent": "chat", "tools": [], "use_rag": has_docs}

        if re.search(r"\b(send|schedule|write|draft)\b.{0,15}\b(email|mail)\b", clean_low) and "@" in prompt:
            plan["intent"] = "email_agent"
            try:
                extract_res = ollama.chat(
                    model=self.base_model,
                    messages=[
                        {"role": "system", "content": 'Extract email details into valid JSON ONLY with keys: "to_email", "subject", "body", "send_time". Default send_time="now".'},
                        {"role": "user", "content": prompt}
                    ],
                    options={"temperature": 0.0, "num_ctx": 1024}
                )
                m = re.search(r"\{.*\}", extract_res["message"]["content"], re.DOTALL)
                parsed = json.loads(m.group(0)) if m else {}
            except Exception:
                emails_found = re.findall(r"[\w\.-]+@[\w\.-]+\.\w+", prompt)
                parsed = {"to_email": emails_found[0] if emails_found else "", "subject": "Message from My AI", "body": prompt, "send_time": "now"}
            plan["tools"].append(("schedule_or_send_email", parsed))
            return plan

        if clean_low.startswith("delete "):
            plan["intent"] = "file_delete"
            plan["tools"].append(("delete_workspace_file", {"filename": prompt[7:].strip().strip('"').strip("'")}))
            return plan

        followup_triggers = ("yes make", "yes generate", "yes draw", "yes create", "make it", "generate it", "draw it", "create it", "yes please make")
        if any(clean_low == t or clean_low.startswith(t + " ") for t in followup_triggers) and history and len(history) >= 2:
            prev_assistant = next((m["content"] for m in reversed(history[:-1]) if m.get("role") == "assistant" and m.get("content")), "")
            if prev_assistant:
                plan["intent"] = "image_generation"
                plan["tools"].append(("generate_image", {"prompt": prev_assistant[:500]}))
                return plan

        if (any(w in clean_low for w in ("generate image", "generate an image", "create image", "create an image", "make an image", "draw a ", "draw an ", "generate picture", "generate a picture", "create a photo", "make a wallpaper", "make img", "create img", "generate img", "create pic", "make pic", "make a pic", "draw ", "paint ", "render ")) or (re.search(r"(^|\b)(img|image|pic|picture|photo|wallpaper|sketch|illustration)\b", clean_low) and not any(q in clean_low for q in ("what is", "explain", "analyze", "describe", "diagnose", "identify", "disease", "plant", "leaf")))):
            plan["intent"] = "image_generation"
            plan["tools"].append(("generate_image", {"prompt": prompt}))
            return plan

        urls = re.findall(r"https?://[^\s]+", prompt)
        if urls and self.web_enabled:
            plan["intent"] = "web_read"
            plan["tools"].append(("read_webpage", {"url": urls[0]}))
            return plan

        realtime_signals = (
            "today", "latest", "news", "weather", "price", "score", "current",
            "who is", "what is", "when did", "2025", "2026", "update", "live", "near me", "search "
        )
        if self.web_enabled and (any(s in p_low for s in realtime_signals) or (not has_docs and not has_image and not has_attachment)):
            plan["intent"] = "realtime_search"
            plan["tools"].append(("search_web", {"query": prompt, "max_results": 5}))

        return plan

    def build_grounded_citations(self, rag_chunks: List[str], web_raw: str, attachment_ctx: str) -> Tuple[str, List[Dict[str, str]]]:
        citations: List[Dict[str, str]] = []
        grounded_blocks: List[str] = []
        idx = 1

        if attachment_ctx.strip():
            citations.append({"id": f"[{idx}]", "type": "Attachment", "source": "Uploaded Device File/Audio", "snippet": attachment_ctx.strip()[:220]})
            grounded_blocks.append(f"[{idx}] (Attached File): {attachment_ctx.strip()}")
            idx += 1

        for chunk in rag_chunks:
            src_match = re.match(r"\[Source:\s*([^\]]+)\]\s*(.*)", chunk, re.DOTALL)
            src_label = src_match.group(1) if src_match else "Local Knowledge Base"
            body_txt = src_match.group(2) if src_match else chunk
            citations.append({"id": f"[{idx}]", "type": "Local Doc", "source": src_label, "snippet": body_txt[:220]})
            grounded_blocks.append(f"[{idx}] (Local Doc: {src_label}): {body_txt}")
            idx += 1

        if web_raw.strip():
            for line in web_raw.strip().splitlines():
                line = line.strip()
                if not line or line.startswith(("No web results", "Web search error")):
                    continue
                url_m = re.search(r"\((https?://[^\)]+)\)", line)
                url_str = url_m.group(1) if url_m else "Live Web Search"
                clean_line = re.sub(r"^-\s*", "", line)
                citations.append({"id": f"[{idx}]", "type": "Web", "source": url_str, "snippet": clean_line[:220]})
                grounded_blocks.append(f"[{idx}] (Web Source: {url_str}): {clean_line}")
                idx += 1

        return "\n\n".join(grounded_blocks), citations

    def evaluate_pipeline(self, trace: HarnessTrace, latency_ms: float) -> Dict[str, Any]:
        total_tools = len(trace.tools_planned)
        successful_tools = sum(
            1 for t, out in trace.tool_outputs.items()
            if not any(err in out for err in ("⚠️", "❌", "Error:", "error:", "unavailable"))
        )
        tool_accuracy = round((successful_tools / total_tools) * 100, 1) if total_tools > 0 else 100.0
        grounding_sources = len(trace.citations)
        return {
            "intent": trace.intent,
            "routed_model": trace.routed_model,
            "cache_status": trace.cache_status,
            "tool_success_rate": f"{tool_accuracy}% ({successful_tools}/{total_tools})" if total_tools else "N/A (0 tools)",
            "grounding_sources": grounding_sources,
            "grounding_mode": "Grounded" if grounding_sources > 0 else "Parametric",
            "orchestration_latency_ms": round(latency_ms, 1)
        }

    def generate_reasoning(self, prompt: str, grounded_context: str, model_id: str) -> str:
        if len(prompt.split()) < 8:
            return "Fast-path synthesis -> skipped extra reasoning pass for low latency."
        try:
            res = ollama.chat(
                model=model_id,
                messages=[
                    {"role": "system", "content": "Output 3 short bullet points: 1) Goal, 2) Relevant numbered sources, [2]..., 3) Format. Max 50 words."},
                    {"role": "user", "content": f"Query: {prompt}\nSources:\n{grounded_context[:2000]}"}
                ],
                options={"temperature": 0.0, "num_predict": 85, "num_ctx": 2048}
            )
            return res["message"]["content"].strip()
        except Exception:
            return "Synthesizing grounded sources and domain knowledge."

    def run_pipeline(
        self,
        prompt: str,
        history: List[Dict[str, Any]],
        rag_retriever_fn,
        attachment_context: str = "",
        attached_image_path: Optional[str] = None,
        enable_reasoning: bool = True
    ):
        try:
            import streamlit as _st_rb
            from rbac_oauth import check_rbac_access as _chk_rb
            _u_rb = _st_rb.session_state.get("current_user")
            _act_rb = "video" if any(w in (prompt or "").lower() for w in ("video", "vid", "vdo", "vedio", "reel", "animation")) else ("frontier" if any(w in (prompt or "").lower() for w in ("nemotron", "hydra", "mistral", "qwen")) else "chat")
            _ok_rb, _role_rb, _msg_rb = _chk_rb(_u_rb, _act_rb, str(_st_rb.session_state.get("guest_session_uid", "anon")))
            if not _ok_rb:
                import types as _tp_rb
                _tr_rb = _tp_rb.SimpleNamespace(intent="rbac_denied", routed_model=f"rbac-{_role_rb}", retrieved_docs=[], tool_outputs={}, citations=[], sanitized_hits=0, generated_image=None, reasoning=[_msg_rb], latency_ms=0)
                def _rb_stream():
                    yield {"message": {"content": _msg_rb}}
                return _tr_rb, _rb_stream()
        except Exception:
            pass
        import re as _vre2
        if _vre2.search(r"\b(video|vid|vdo|vedio|reel|animation|movie)\b", (prompt or "").lower()) and not any(w in (prompt or "").lower() for w in ("youtube", "http", "summarize", "transcript")):
            from video_gen_engine import generate_ai_video as _gvid2
            _vok2, _vout2 = _gvid2(prompt)
            import types as _tp; _tr = _tp.SimpleNamespace(intent="video_generation", routed_model="myai-video-engine", retrieved_docs=[], tool_outputs={}, citations=[], sanitized_hits=0, generated_image=None, reasoning=["Generated AI video"], latency_ms=0)
            _msg = f"VIDEO_READY::{_vout2}" if _vok2 else f"Video generation notice: {_vout2}"
            def _vstream():
                yield {"message": {"content": _msg}}
            return _tr, _vstream()
        t0 = time.perf_counter()
        trace = HarnessTrace()

        # 0. Input Guardrail
        is_malicious, hit_rule = self.check_prompt_injection(prompt)
        if is_malicious:
            trace.intent = "guardrail_blocked"
            trace.trust_report = {"status": "BLOCKED", "reason": hit_rule, "sanitized_sources": 0, "contract_status": "Enforced"}
            trace.eval_metrics = self.evaluate_pipeline(trace, (time.perf_counter() - t0) * 1000.0)
            block_msg = f"🛡️ **Guardrail Triggered — Request Blocked**\n- **Audit Detail:** {hit_rule}"
            def blocked_gen():
                yield {"message": {"content": block_msg}}
            return trace, blocked_gen()

        # 1. Model & Context Window Routing
        routed_model, route_reason, optimal_ctx = self.route_model(prompt, bool(attached_image_path))
        trace.routed_model = routed_model
        trace.routing_reason = route_reason

        # 2. Action Planning
        has_docs = bool(rag_retriever_fn)
        plan = self.plan_actions(prompt, has_docs, bool(attached_image_path), bool(attachment_context), history=history)
        trace.intent = plan["intent"]
        trace.tools_planned = [t[0] for t in plan["tools"]]

        # 3. Fast Response Cache Lookup
        volatile_words = ("now", "live", "price", "weather", "score", "latest")
        is_cacheable_query = (
            self.cache_enabled
            and not attached_image_path
            and not attachment_context.strip()
            and plan["intent"] in {"chat", "realtime_search"}
            and not any(v in prompt.lower() for v in volatile_words)
        )
        r_key = _cache_key(routed_model, prompt)
        if is_cacheable_query and r_key in _RESPONSE_CACHE:
            ts, cached_reply, cached_cites, cached_reason = _RESPONSE_CACHE[r_key]
            if (time.time() - ts) < CACHE_TTL_SECONDS:
                _CACHE_STATS["hits"] += 1
                trace.cache_status = "HIT (Instant <5ms)"
                trace.citations = cached_cites
                trace.reasoning_steps = cached_reason
                trace.trust_report = {"status": "VERIFIED_PASS", "reason": "Served from verified LRU cache", "sanitized_sources": 0, "contract_status": "Verified"}
                trace.eval_metrics = self.evaluate_pipeline(trace, (time.perf_counter() - t0) * 1000.0)
                def cached_stream():
                    yield {"message": {"content": cached_reply}}
                return trace, cached_stream()

        if is_cacheable_query:
            _CACHE_STATS["misses"] += 1

        # 4. Parallel Execution of MCP Tools + Vector RAG Retrieval
        use_rag = plan["use_rag"] and plan["intent"] not in {"image_generation", "file_delete", "email_agent"}

        with ThreadPoolExecutor(max_workers=4) as pool:
            rag_future = pool.submit(rag_retriever_fn, prompt) if use_rag else None
            tool_futures = {}
            for tool_name, args in plan["tools"]:
                if tool_name == "generate_image":
                    raw_p = re.sub(r"^(please\s+|can you\s+|could you\s+)?(generate|create|make|draw|paint|render|show me)\s+(an?\s+)?(image|img|pic|picture|photo|wallpaper|sketch|illustration)?\s*(of\s+)?", "", str(args.get("prompt", "")), flags=re.I).strip()
                    raw_p = re.sub(r"\b(img|pic)\b", "", raw_p, flags=re.I).strip(" ,")
                    subj = raw_p or str(args.get("prompt", ""))
                    args["prompt"] = f"{subj}, highly detailed, sharp focus, photorealistic lighting"
                tool_futures[tool_name] = pool.submit(self._run_tool_sync, tool_name, args)

            if rag_future:
                try:
                    trace.retrieved_docs = rag_future.result()
                except Exception:
                    trace.retrieved_docs = []
            for t_name, fut in tool_futures.items():
                out = fut.result()
                trace.tool_outputs[t_name] = out
                if t_name == "generate_image" and os.path.exists(out):
                    trace.generated_image = out

        # 5. Sanitize Untrusted Sources & Index Grounded Citations
        safe_rag = []
        sanitized_hits = 0
        for d in trace.retrieved_docs:
            s_doc, cnt = self.sanitize_untrusted_source(d)
            sanitized_hits += cnt
            safe_rag.append(s_doc)
        web_raw = "\n".join(v for k, v in trace.tool_outputs.items() if k in {"search_web", "read_webpage"})
        safe_web, w_cnt = self.sanitize_untrusted_source(web_raw)
        safe_att, a_cnt = self.sanitize_untrusted_source(attachment_context)
        sanitized_hits += (w_cnt + a_cnt)

        grounded_text, citations = self.build_grounded_citations(safe_rag, safe_web, safe_att)
        trace.citations = citations
        trace.trust_report = {
            "status": "SANITIZED" if sanitized_hits > 0 else "VERIFIED_PASS",
            "reason": f"Neutralized {sanitized_hits} indirect injection(s)" if sanitized_hits > 0 else "Clean",
            "sanitized_sources": sanitized_hits,
            "contract_status": "Active"
        }

        # 6. Efficiency-Gated Reasoning
        if enable_reasoning and plan["intent"] not in {"image_generation", "file_delete", "email_agent"}:
            trace.reasoning_steps = self.generate_reasoning(prompt, grounded_text, routed_model)

        trace.eval_metrics = self.evaluate_pipeline(trace, (time.perf_counter() - t0) * 1000.0)

        # Direct returns for action tools
        if plan["intent"] in {"file_delete", "email_agent"}:
            key = "delete_workspace_file" if plan["intent"] == "file_delete" else "schedule_or_send_email"
            msg = trace.tool_outputs.get(key, "Done.")
            def instant_gen():
                yield {"message": {"content": msg}}
            return trace, instant_gen()

        if plan["intent"] == "image_generation":
            msg = f"Generated 4K image for: *{prompt}*" if trace.generated_image else trace.tool_outputs.get("generate_image", "Image generation failed.")
            def img_gen():
                yield {"message": {"content": msg}}
            return trace, img_gen()

        # 7. Grounded Synthesis Stream (with Cache Write-Back)
        today_str = datetime.now().strftime("%B %d, %Y")
        system_prompt = (
            f"You are My AI, an advanced AI assistant modeled after ChatGPT and Gemini. Today's date is {today_str}.\n"
            "Rules:\n"
            "- Deliver accurate, clear, well-structured answers using Markdown headings, bullet points, tables, and code blocks.\n"
            "- GROUNDED CITATIONS: Cite relevant Numbered Grounded Sources like [1] or [2] at the end of sentences using those facts. Never invent citation numbers.\n"
            + ("- When analyzing an uploaded plant, leaf, or fruit image: provide a structured Plant Pathology Report with 1) Exact Plant & Disease Identification, 2) Visible Symptoms, 3) Immediate Treatment & Management, and 4) Prevention Tips.\n\n" if any(w in prompt.lower() for w in ("plant", "leaf", "leaves", "tomato", "crop", "disease", "spot", "rot", "blight", "fungus", "diagnose", "pathology")) else "") +
            f"Reasoning Plan:\n{trace.reasoning_steps}\n\n" + (f"{st.session_state.get('_active_mem_ctx', '')}\n\n" if "st" in globals() and st.session_state.get("_active_mem_ctx") else "") +
            f"Numbered Grounded Sources:\n{grounded_text if grounded_text else 'None (use parametric knowledge without fake citations)'}"
        )

        messages = [{"role": "system", "content": system_prompt}]
        for idx, m in enumerate(history[-8:]):
            entry = {"role": m["role"], "content": m["content"]}
            is_last_turn = (idx == len(history[-8:]) - 1)
            if attached_image_path and is_last_turn and m.get("image_path") and os.path.exists(m["image_path"]):
                entry["images"] = [m["image_path"]]
            messages.append(entry)

        raw_stream = ollama.chat(
            model=routed_model,
            messages=messages,
            stream=True,
            options={"num_ctx": optimal_ctx},
            keep_alive="10m"
        )

        def caching_stream_wrapper():
            chunks_acc = []
            for ch in raw_stream:
                chunks_acc.append(ch["message"]["content"])
                yield ch
            if is_cacheable_query and chunks_acc:
                final_txt, _ = self.enforce_output_contract("".join(chunks_acc), len(citations))
                _RESPONSE_CACHE[r_key] = (time.time(), final_txt, citations, trace.reasoning_steps)
                _prune_cache(_RESPONSE_CACHE)

        return trace, caching_stream_wrapper()
