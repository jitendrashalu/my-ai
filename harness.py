import os
import re
import sys
import json
import asyncio
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

@dataclass
class HarnessTrace:
    intent: str = "general_chat"
    tools_planned: List[str] = field(default_factory=list)
    tool_outputs: Dict[str, str] = field(default_factory=dict)
    retrieved_docs: List[str] = field(default_factory=list)
    reasoning_steps: str = ""
    generated_image: Optional[str] = None

class AIHarness:
    """
    Structured AI Harness:
    1. Observe & Guardrail Check
    2. Dynamic Tool & Retrieval Planning
    3. Real-Time Retrieval + MCP Tool Execution
    4. Internal Reasoning & Context Assembly
    5. Final Streaming Synthesis
    """

    def __init__(self, model_name: str, vision_model: str = "moondream", web_enabled: bool = True):
        self.model_name = model_name
        self.vision_model = vision_model
        self.web_enabled = web_enabled

    async def execute_mcp_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        try:
            import importlib
            import mcp_server
            importlib.reload(mcp_server)
            fn = getattr(mcp_server, tool_name, None)
            if callable(fn):
                return str(fn(**arguments))
            return f"Tool '{tool_name}' not found in mcp_server."
        except Exception as e:
            return f"Tool '{tool_name}' error: {e}"

    def plan_actions(self, prompt: str, has_docs: bool, has_image: bool, has_attachment: bool, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Stage 1: Intelligent Intent & Tool Routing Planner."""
        p_low = prompt.lower().strip()
        clean_low = re.sub(r"^(please|can you|could you|hey my ai|my ai)[,\s]+", "", p_low).strip()

        plan = {"intent": "chat", "tools": [], "use_rag": has_docs}

        # Autonomous Email Agent intent
        if re.search(r"\b(send|schedule|write|draft)\b.{0,15}\b(email|mail)\b", clean_low) and "@" in prompt:
            plan["intent"] = "email_agent"
            try:
                extract_res = ollama.chat(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Extract email details from the user request into valid JSON ONLY with keys: "
                                '"to_email", "subject", "body", "send_time". '
                                'If no time is specified, set "send_time" to "now". Write a polite, complete email body.'
                            )
                        },
                        {"role": "user", "content": prompt}
                    ],
                    options={"temperature": 0.1}
                )
                raw_json = extract_res["message"]["content"]
                m = re.search(r"\{.*\}", raw_json, re.DOTALL)
                parsed = json.loads(m.group(0)) if m else {}
            except Exception:
                emails_found = re.findall(r"[\w\.-]+@[\w\.-]+\.\w+", prompt)
                parsed = {
                    "to_email": emails_found[0] if emails_found else "",
                    "subject": "Message from My AI",
                    "body": prompt,
                    "send_time": "now"
                }
            plan["tools"].append(("schedule_or_send_email", parsed))
            return plan

        # Guardrail & workspace actions
        if clean_low.startswith("delete "):
            plan["intent"] = "file_delete"
            plan["tools"].append(("delete_workspace_file", {"filename": prompt[7:].strip().strip('"').strip("'")}))
            return plan

        if any(k in clean_low for k in ("list files", "workspace files", "my files")):
            plan["intent"] = "workspace_inspect"
            plan["tools"].append(("list_project_files", {}))

        if any(k in clean_low for k in ("my github", "github repo", "list repo")):
            plan["intent"] = "github_inspect"
            plan["tools"].append(("github_list_repos", {}))

        # Follow-up confirmation matcher ("yes make", "make it", "yes generate", "do it")
        followup_triggers = ("yes make", "yes generate", "yes draw", "yes create", "make it", "generate it", "draw it", "create it", "yes please make")
        if any(clean_low == t or clean_low.startswith(t + " ") for t in followup_triggers) and history and len(history) >= 2:
            prev_assistant = next((m["content"] for m in reversed(history[:-1]) if m.get("role") == "assistant" and m.get("content")), "")
            if prev_assistant:
                plan["intent"] = "image_generation"
                plan["tools"].append(("generate_image", {"prompt": prev_assistant[:500]}))
                return plan

        # Broad natural image generation matcher
        img_pattern = r"(\b(img|image|images|pic|picture|photo|wallpaper|illustration|artwork|portrait|poster|logo)\b|\b(draw|paint|sketch|render)\b|^(make|create|generate)\s+(a|an|me\s+a|me\s+an)\s+(?!summary|list|table|code|script|plan|notes|file|folder|report|essay|story|poem|function|class|app))"
        if any(w in clean_low for w in ("img", "image", "pic", "picture", "photo", "draw", "paint", "wallpaper", "sketch", "render")):
            plan["intent"] = "image_generation"
            plan["tools"].append(("generate_image", {"prompt": prompt}))
            return plan

        # Direct URL reading
        urls = re.findall(r"https?://[^\s]+", prompt)
        if urls and self.web_enabled:
            plan["intent"] = "web_read"
            plan["tools"].append(("read_webpage", {"url": urls[0]}))
            return plan

        # Real-time web retrieval trigger
        realtime_signals = (
            "today", "latest", "news", "weather", "price", "score", "current",
            "who is", "what is", "when did", "2025", "2026", "update", "live", "near me", "search "
        )
        if self.web_enabled and (any(s in p_low for s in realtime_signals) or (not has_docs and not has_image and not has_attachment)):
            plan["intent"] = "realtime_search"
            plan["tools"].append(("search_web", {"query": prompt, "max_results": 5}))

        return plan

    def generate_reasoning(self, prompt: str, context_summary: str) -> str:
        """Stage 3: Fast structured reasoning trace before final synthesis."""
        if len(prompt.split()) < 4 and not context_summary.strip():
            return "Direct conversational query -> responding concisely."
        try:
            res = ollama.chat(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an internal reasoning planner. Output ONLY 3 short bullet points outlining: "
                            "1) Core user goal, 2) Key facts from retrieved context, 3) Best response structure. Max 60 words."
                        )
                    },
                    {"role": "user", "content": f"Query: {prompt}\nContext:\n{context_summary[:2500]}"}
                ],
                options={"temperature": 0.2, "num_predict": 110}
            )
            return res["message"]["content"].strip()
        except Exception:
            return "Synthesizing retrieved context and domain knowledge."

    def run_pipeline(
        self,
        prompt: str,
        history: List[Dict[str, Any]],
        rag_retriever_fn,
        attachment_context: str = "",
        attached_image_path: Optional[str] = None,
        enable_reasoning: bool = True
    ):
        """Executes the full Harness Orchestration Pipeline and yields (trace, stream_generator)."""
        trace = HarnessTrace()

        # 1. Plan
        has_docs = bool(rag_retriever_fn)
        plan = self.plan_actions(prompt, has_docs, bool(attached_image_path), bool(attachment_context), history=history)
        trace.intent = plan["intent"]
        trace.tools_planned = [t[0] for t in plan["tools"]]

        # 2. Execute MCP Tools (with ChatGPT/Nano-Banana-style prompt enhancement for image generation)
        for tool_name, args in plan["tools"]:
            if tool_name == "generate_image":
                try:
                    enh = ollama.chat(
                        model=self.model_name,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are an expert visual prompt engineer like DALL-E 3 and Imagen 3. "
                                    "Expand the user's short image request into ONE vivid, ultra-detailed image generation prompt (max 55 words). "
                                    "Include subject details, dramatic lighting, textures, depth of field, and photorealistic or artistic style. "
                                    "Output ONLY the enhanced prompt text, no intro or quotes."
                                )
                            },
                            {"role": "user", "content": args["prompt"]}
                        ],
                        options={"temperature": 0.6, "num_predict": 90}
                    )
                    enhanced_prompt = enh["message"]["content"].strip().strip('"')
                    if len(enhanced_prompt) > 10:
                        args["prompt"] = enhanced_prompt
                except Exception:
                    pass
            output = asyncio.run(self.execute_mcp_tool(tool_name, args))
            trace.tool_outputs[tool_name] = output
            if tool_name == "generate_image" and os.path.exists(output):
                trace.generated_image = output

        # 3. Real-Time Vector RAG Retrieval (skip if pure image generation or file deletion)
        if plan["use_rag"] and plan["intent"] not in {"image_generation", "file_delete"}:
            trace.retrieved_docs = rag_retriever_fn(prompt)

        # 4. Assemble Unified Context Packet
        web_data = "\n".join(
            f"[{k}]: {v}" for k, v in trace.tool_outputs.items() if k not in {"generate_image", "delete_workspace_file"}
        )
        rag_data = "\n".join(trace.retrieved_docs)
        combined_context = f"Attachments:\n{attachment_context}\n\nLocal Knowledge:\n{rag_data}\n\nTool & Live Web Results:\n{web_data}"

        # 5. Structured Reasoning Step
        if enable_reasoning and plan["intent"] not in {"image_generation", "file_delete"}:
            trace.reasoning_steps = self.generate_reasoning(prompt, combined_context)

        # 6. Build Final Synthesis Prompt
        today_str = datetime.now().strftime("%B %d, %Y")
        system_prompt = (
            f"You are My AI, an intelligent AI assistant with real-time retrieval, tool execution, and reasoning. Today is {today_str}.\n"
            "Instructions:\n"
            "- Deliver accurate, clear, well-structured answers modeled after ChatGPT and Gemini.\n- When analyzing an image of a plant, crop, leaf, or fruit: ALWAYS provide a structured Plant Pathology Report with:\n  1) **Exact Plant & Disease Identification** (name the exact disease/condition and likely pathogen/cause, plus 1-2 differential possibilities if symptoms overlap),\n  2) **Visible Symptoms** (spots, lesions, discoloration, rot pattern),\n  3) **Immediate Treatment & Management** (pruning, organic/fungicide/bactericide options, watering/soil adjustments), and\n  4) **Prevention Tips**.\n"
            "- Use Markdown headings, bullet points, tables, and code blocks where helpful.\n"
            "- Silently synthesize relevant facts from Attached Files, Local Knowledge, and Tool/Web Results without mentioning internal harness stages, RAG, or MCP.\n\n"
            f"Internal Reasoning Plan:\n{trace.reasoning_steps}\n\n"
            f"{combined_context}"
        )

        # Direct return for instant tool actions (file delete / image generation)
        if plan["intent"] in {"file_delete", "email_agent"}:
            key = "delete_workspace_file" if plan["intent"] == "file_delete" else "schedule_or_send_email"
            msg = trace.tool_outputs.get(key, "Done.")
            def instant_gen():
                yield {"message": {"content": msg}}
            return trace, instant_gen()

        if plan["intent"] == "image_generation":
            msg = f"Generated image for: *{prompt}*" if trace.generated_image else trace.tool_outputs.get("generate_image", "Failed.")
            def img_gen():
                yield {"message": {"content": msg}}
            return trace, img_gen()

        # Prepare clean message history for Ollama (attach images ONLY when using vision model)
        active_model = self.vision_model if attached_image_path else self.model_name
        messages = [{"role": "system", "content": system_prompt}]
        for idx, m in enumerate(history[-8:]):
            entry = {"role": m["role"], "content": m["content"]}
            is_last_turn = (idx == len(history[-8:]) - 1)
            if attached_image_path and is_last_turn and m.get("image_path") and os.path.exists(m["image_path"]):
                entry["images"] = [m["image_path"]]
            messages.append(entry)

        stream = ollama.chat(model=active_model, messages=messages, stream=True)
        return trace, stream











