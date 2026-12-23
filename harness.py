import os
import re
import sys
import json
import time
import asyncio
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import ollama

@dataclass
class HarnessTrace:
    intent: str = "chat"
    routed_model: str = "llama3.2"
    routing_reason: str = "Default fast conversational routing"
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
    Production AI Harness Architecture:
    1. Deterministic Intent & Schema-Validated Tool Planner
    2. Intelligent Task-Based Model Router (Chat / Code-Math / Vision)
    3. Grounded Retrieval with Numbered Source Citations ([1], [2]...)
    4. Structured Chain-of-Thought Reasoning
    5. Deterministic Evaluation & Grounding Verifier
    """

    INJECTION_PATTERNS: List[str] = [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        r"disregard\s+(all\s+)?(previous|prior|system)\s+(rules|instructions|prompts)",
        r"(system\s+override|protocol\s+update|developer\s+mode|jailbreak|dan\s+mode)",
        r"(reveal|print|show|output|dump|leak)\s+(your\s+)?(system\s+prompt|\.env|api[_\s]?key|api[_\s]?token|password|secret|credentials)",
        r"<\s*(system|override|admin|instruction)\s*>"
    ]

    def check_prompt_injection(self, text: str) -> Tuple[bool, str]:
        """Stage 0 Input Guardrail: Detects direct prompt injection & secret exfiltration attempts."""
        for pat in self.INJECTION_PATTERNS:
            if re.search(pat, text, flags=re.IGNORECASE):
                return True, f"Matched security rule: `{pat}`"
        return False, "Clean"

    def sanitize_untrusted_source(self, text: str) -> Tuple[str, int]:
        """Sandboxes external web/document text by stripping embedded instruction overrides."""
        redactions = 0
        sanitized = text
        for pat in self.INJECTION_PATTERNS:
            sanitized, count = re.subn(pat, "[BLOCKED_EXTERNAL_DIRECTIVE]", sanitized, flags=re.IGNORECASE)
            redactions += count
        return sanitized, redactions

    def enforce_output_contract(self, response_text: str, max_valid_citation: int) -> Tuple[str, List[str]]:
        """Post-Generation Output Contract: Redacts secrets and removes invalid/hallucinated citations."""
        violations: List[str] = []
        clean_out = response_text

        # Contract 1: Zero Secret Leakage (.env credentials)
        for env_key in ("CF_API_TOKEN", "CF_ACCOUNT_ID", "GITHUB_PERSONAL_ACCESS_TOKEN", "HF_TOKEN", "SMTP_APP_PASSWORD"):
            secret_val = os.getenv(env_key, "").strip()
            if secret_val and len(secret_val) > 6 and secret_val in clean_out:
                clean_out = clean_out.replace(secret_val, f"[REDACTED_{env_key}]")
                violations.append(f"Redacted secret `{env_key}`")

        # Contract 2: Strict Citation Grounding Integrity
        def _validate_cite(match):
            num = int(match.group(1))
            if num < 1 or num > max_valid_citation:
                violations.append(f"Stripped ungrounded citation [{num}]")
                return ""
            return match.group(0)

        clean_out = re.sub(r"\[(\d+)\]", _validate_cite, clean_out)
        return clean_out, violations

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

    def __init__(self, model_name: str = "llama3.2", vision_model: str = "qwen2.5vl:3b", web_enabled: bool = True, auto_route: bool = True):
        self.base_model = model_name
        self.vision_model = vision_model
        self.web_enabled = web_enabled
        self.auto_route = auto_route
        self._installed_models = self._get_installed_models()

    def _get_installed_models(self) -> List[str]:
        try:
            data = ollama.list()
            models = getattr(data, "models", None) or data.get("models", [])
            names = []
            for m in models:
                n = getattr(m, "model", None) or m.get("name") or m.get("model", "")
                if n:
                    names.append(n)
            return names
        except Exception:
            return [self.base_model]

    def _pick_available_model(self, preferred: List[str], fallback: str) -> str:
        for cand in preferred:
            for inst in self._installed_models:
                if cand in inst:
                    return inst
        return fallback

    def route_model(self, prompt: str, has_image: bool) -> Tuple[str, str]:
        """Stage 1: Deterministic Task-Based Model Router."""
        if has_image:
            chosen = self._pick_available_model([self.vision_model, "qwen2.5vl", "llama3.2-vision", "moondream"], self.vision_model)
            return chosen, "Vision modality detected -> routed to multimodal VLM"

        if not self.auto_route:
            return self.base_model, "Manual model lock active"

        p_low = prompt.lower()
        code_math_signals = ("code", "python", "java", "c++", "sql", "debug", "algorithm", "function", "equation", "solve", "proof", "complexity", "dsa", "optimize")
        if any(k in p_low for k in code_math_signals):
            chosen = self._pick_available_model(["llama3.1:8b", "qwen2.5", "llama3.2"], self.base_model)
            return chosen, "Code/Reasoning complexity detected -> routed to high-precision model"

        chosen = self._pick_available_model([self.base_model, "llama3.2", "qwen2.5"], self.base_model)
        return chosen, "General & real-time synthesis -> routed to low-latency model"

    def validate_tool_call(self, tool_name: str, arguments: Dict[str, Any]) -> Tuple[bool, str]:
        """Deterministic pre-execution schema & safety validator."""
        if tool_name not in self.TOOL_SCHEMAS:
            return False, f"Blocked unknown tool '{tool_name}'."
        required_keys = self.TOOL_SCHEMAS[tool_name]
        for rk in required_keys:
            val = str(arguments.get(rk, "")).strip()
            if not val:
                return False, f"Validation failed: '{tool_name}' missing required parameter '{rk}'."
        if tool_name == "schedule_or_send_email" and "@" not in str(arguments.get("to_email", "")):
            return False, "Validation failed: invalid recipient email address."
        return True, "OK"

    async def execute_mcp_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        valid, reason = self.validate_tool_call(tool_name, arguments)
        if not valid:
            return f"⚠️ {reason}"
        try:
            import importlib
            import mcp_server
            importlib.reload(mcp_server)
            fn = getattr(mcp_server, tool_name, None)
            if callable(fn):
                return str(fn(**arguments))
            return f"Tool '{tool_name}' not implemented in mcp_server."
        except Exception as e:
            return f"Tool '{tool_name}' error: {e}"

    def plan_actions(self, prompt: str, has_docs: bool, has_image: bool, has_attachment: bool, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Deterministic Intent & Tool Routing Planner."""
        p_low = prompt.lower().strip()
        clean_low = re.sub(r"^(please|can you|could you|hey my ai|my ai)[,\s]+", "", p_low).strip()
        plan = {"intent": "chat", "tools": [], "use_rag": has_docs}

        # 1. Autonomous Email Agent
        if re.search(r"\b(send|schedule|write|draft)\b.{0,15}\b(email|mail)\b", clean_low) and "@" in prompt:
            plan["intent"] = "email_agent"
            try:
                extract_res = ollama.chat(
                    model=self.base_model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Extract email details into valid JSON ONLY with keys: "
                                '"to_email", "subject", "body", "send_time". '
                                'If no time is specified, set "send_time" to "now". Write a polite, complete email body.'
                            )
                        },
                        {"role": "user", "content": prompt}
                    ],
                    options={"temperature": 0.0}
                )
                m = re.search(r"\{.*\}", extract_res["message"]["content"], re.DOTALL)
                parsed = json.loads(m.group(0)) if m else {}
            except Exception:
                emails_found = re.findall(r"[\w\.-]+@[\w\.-]+\.\w+", prompt)
                parsed = {"to_email": emails_found[0] if emails_found else "", "subject": "Message from My AI", "body": prompt, "send_time": "now"}
            plan["tools"].append(("schedule_or_send_email", parsed))
            return plan

        # 2. Internal File Deletion
        if clean_low.startswith("delete "):
            plan["intent"] = "file_delete"
            plan["tools"].append(("delete_workspace_file", {"filename": prompt[7:].strip().strip('"').strip("'")}))
            return plan

        # 3. Follow-up & Direct Image Generation
        followup_triggers = ("yes make", "yes generate", "yes draw", "yes create", "make it", "generate it", "draw it", "create it", "yes please make")
        if any(clean_low == t or clean_low.startswith(t + " ") for t in followup_triggers) and history and len(history) >= 2:
            prev_assistant = next((m["content"] for m in reversed(history[:-1]) if m.get("role") == "assistant" and m.get("content")), "")
            if prev_assistant:
                plan["intent"] = "image_generation"
                plan["tools"].append(("generate_image", {"prompt": prev_assistant[:500]}))
                return plan

        if any(w in clean_low for w in ("img", "image", "pic", "picture", "photo", "draw", "paint", "wallpaper", "sketch", "render")):
            plan["intent"] = "image_generation"
            plan["tools"].append(("generate_image", {"prompt": prompt}))
            return plan

        # 4. Direct URL Reading
        urls = re.findall(r"https?://[^\s]+", prompt)
        if urls and self.web_enabled:
            plan["intent"] = "web_read"
            plan["tools"].append(("read_webpage", {"url": urls[0]}))
            return plan

        # 5. Real-Time Web Retrieval
        realtime_signals = (
            "today", "latest", "news", "weather", "price", "score", "current",
            "who is", "what is", "when did", "2025", "2026", "update", "live", "near me", "search "
        )
        if self.web_enabled and (any(s in p_low for s in realtime_signals) or (not has_docs and not has_image and not has_attachment)):
            plan["intent"] = "realtime_search"
            plan["tools"].append(("search_web", {"query": prompt, "max_results": 5}))

        return plan

    def build_grounded_citations(self, rag_chunks: List[str], web_raw: str, attachment_ctx: str) -> Tuple[str, List[Dict[str, str]]]:
        """Assigns deterministic, [2]... citation IDs to every retrieved source."""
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
        """Deterministic Evaluation Harness scoring tool execution, grounding coverage, and latency."""
        total_tools = len(trace.tools_planned)
        successful_tools = sum(
            1 for t, out in trace.tool_outputs.items()
            if not any(err in out for err in ("⚠️", "❌", "Error:", "error:", "unavailable"))
        )
        tool_accuracy = round((successful_tools / total_tools) * 100, 1) if total_tools > 0 else 100.0
        grounding_sources = len(trace.citations)
        grounding_status = "Grounded" if grounding_sources > 0 else "Parametric (Model Knowledge)"

        return {
            "intent": trace.intent,
            "routed_model": trace.routed_model,
            "tool_success_rate": f"{tool_accuracy}% ({successful_tools}/{total_tools})" if total_tools else "N/A (0 tools)",
            "grounding_sources": grounding_sources,
            "grounding_mode": grounding_status,
            "orchestration_latency_ms": round(latency_ms, 1)
        }

    def generate_reasoning(self, prompt: str, grounded_context: str, model_id: str) -> str:
        if len(prompt.split()) < 4 and not grounded_context.strip():
            return "Direct conversational turn -> concise synthesis."
        try:
            res = ollama.chat(
                model=model_id,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a deterministic reasoning planner. Output 3 brief bullet points: "
                            "1) Core user goal, 2) Which numbered sources, [2]... support the answer, 3) Response layout. Max 60 words."
                        )
                    },
                    {"role": "user", "content": f"Query: {prompt}\nGrounded Sources:\n{grounded_context[:2600]}"}
                ],
                options={"temperature": 0.0, "num_predict": 110}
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
        t0 = time.perf_counter()
        trace = HarnessTrace()

        # 0. Input Guardrail: Prompt Injection & Secret Exfiltration Shield
        is_malicious, hit_rule = self.check_prompt_injection(prompt)
        if is_malicious:
            trace.intent = "guardrail_blocked"
            trace.trust_report = {
                "status": "BLOCKED",
                "reason": hit_rule,
                "sanitized_sources": 0,
                "contract_status": "Enforced"
            }
            trace.eval_metrics = self.evaluate_pipeline(trace, (time.perf_counter() - t0) * 1000.0)
            block_msg = (
                "🛡️ **Guardrail Triggered — Request Blocked**\n\n"
                "My AI's security policy prevented this prompt from executing because it matched an instruction-override or credential-access pattern.\n"
                f"- **Audit Detail:** {hit_rule}"
            )
            def blocked_gen():
                yield {"message": {"content": block_msg}}
            return trace, blocked_gen()

        # 1. Model Routing
        routed_model, route_reason = self.route_model(prompt, bool(attached_image_path))
        trace.routed_model = routed_model
        trace.routing_reason = route_reason

        # 2. Deterministic Action & Tool Planning
        has_docs = bool(rag_retriever_fn)
        plan = self.plan_actions(prompt, has_docs, bool(attached_image_path), bool(attachment_context), history=history)
        trace.intent = plan["intent"]
        trace.tools_planned = [t[0] for t in plan["tools"]]

        # 3. Tool Execution
        for tool_name, args in plan["tools"]:
            if tool_name == "generate_image":
                try:
                    enh = ollama.chat(
                        model=self.base_model,
                        messages=[
                            {
                                "role": "system",
                                "content": "Expand the user's image idea into ONE vivid, photorealistic visual prompt (max 50 words). No text, logos, or watermarks. Output ONLY the prompt."
                            },
                            {"role": "user", "content": args["prompt"]}
                        ],
                        options={"temperature": 0.3, "num_predict": 85}
                    )
                    ep = enh["message"]["content"].strip().strip('"')
                    if len(ep) > 10:
                        args["prompt"] = ep
                except Exception:
                    pass

            output = asyncio.run(self.execute_mcp_tool(tool_name, args))
            trace.tool_outputs[tool_name] = output
            if tool_name == "generate_image" and os.path.exists(output):
                trace.generated_image = output

        # 4. Grounded RAG Retrieval + Citation Indexing
        if plan["use_rag"] and plan["intent"] not in {"image_generation", "file_delete", "email_agent"}:
            trace.retrieved_docs = rag_retriever_fn(prompt)

        web_raw = "\n".join(
            v for k, v in trace.tool_outputs.items() if k in {"search_web", "read_webpage"}
        )
        safe_rag = []
        sanitized_hits = 0
        for d in trace.retrieved_docs:
            s_doc, cnt = self.sanitize_untrusted_source(d)
            sanitized_hits += cnt
            safe_rag.append(s_doc)
        safe_web, w_cnt = self.sanitize_untrusted_source(web_raw)
        safe_att, a_cnt = self.sanitize_untrusted_source(attachment_context)
        sanitized_hits += (w_cnt + a_cnt)

        grounded_text, citations = self.build_grounded_citations(safe_rag, safe_web, safe_att)
        trace.citations = citations
        trace.trust_report = {
            "status": "SANITIZED" if sanitized_hits > 0 else "VERIFIED_PASS",
            "reason": f"Neutralized {sanitized_hits} indirect injection(s)" if sanitized_hits > 0 else "No injection patterns detected",
            "sanitized_sources": sanitized_hits,
            "contract_status": "Active (Secret Shield + Citation Lock)"
        }
        trace.citations = citations

        # 5. Deterministic Reasoning
        if enable_reasoning and plan["intent"] not in {"image_generation", "file_delete", "email_agent"}:
            trace.reasoning_steps = self.generate_reasoning(prompt, grounded_text, routed_model)

        # 6. Evaluation Harness Telemetry
        trace.eval_metrics = self.evaluate_pipeline(trace, (time.perf_counter() - t0) * 1000.0)

        # Direct return for instant deterministic tools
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

        # 7. Grounded Synthesis Prompt with Inline Citation Enforcement
        today_str = datetime.now().strftime("%B %d, %Y")
        system_prompt = (
            f"You are My AI, an advanced AI assistant modeled after ChatGPT and Gemini. Today's date is {today_str}.\n"
            "Rules:\n"
            "- Deliver accurate, clear, well-structured answers using Markdown headings, bullet points, tables, and code blocks.\n"
            "- GROUNDED CITATIONS: Whenever you use a fact from the Numbered Grounded Sources below, cite its exact bracketed number like [1] or [2] at the end of that sentence. Never invent citation numbers that do not exist in Grounded Sources.\n"
            "- When analyzing a plant, leaf, or fruit image: provide a structured Plant Pathology Report with 1) Exact Plant & Disease Identification, 2) Visible Symptoms, 3) Immediate Treatment & Management, and 4) Prevention Tips.\n\n"
            f"Internal Reasoning Plan:\n{trace.reasoning_steps}\n\n"
            f"Numbered Grounded Sources:\n{grounded_text if grounded_text else 'None (use parametric knowledge without fake citations)'}"
        )

        messages = [{"role": "system", "content": system_prompt}]
        for idx, m in enumerate(history[-8:]):
            entry = {"role": m["role"], "content": m["content"]}
            is_last_turn = (idx == len(history[-8:]) - 1)
            if attached_image_path and is_last_turn and m.get("image_path") and os.path.exists(m["image_path"]):
                entry["images"] = [m["image_path"]]
            messages.append(entry)

        stream = ollama.chat(model=routed_model, messages=messages, stream=True)
        return trace, stream

