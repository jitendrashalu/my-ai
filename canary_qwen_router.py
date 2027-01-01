import os, json, hashlib, urllib.request
from advanced_ai_stack import llm_judge_score

CANARY_PERCENT = 20

def should_route_canary_qwen(prompt: str, session_key: str = "default") -> bool:
    pl = (prompt or "").lower()
    if "qwen" in pl or "canary" in pl:
        return True
    bucket = int(hashlib.sha256((session_key + ":" + pl[:40]).encode("utf-8")).hexdigest(), 16) % 100
    return bucket < CANARY_PERCENT

def call_canary_qwen_cloud(messages: list, system_prompt: str = "") -> tuple[bool, str]:
    cf_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    cf_tok = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not cf_id or not cf_tok:
        try:
            import streamlit as st
            cf_id = str(st.secrets.get("CLOUDFLARE_ACCOUNT_ID", "")).strip()
            cf_tok = str(st.secrets.get("CLOUDFLARE_API_TOKEN", "")).strip()
        except Exception:
            pass
    if not cf_id or not cf_tok:
        return False, "Missing Cloudflare credentials for Canary Qwen"
    q_msgs = []
    if system_prompt:
        q_msgs.append({"role": "system", "content": system_prompt})
    for m in (messages or []):
        if m.get("content"):
            q_msgs.append({"role": m.get("role", "user"), "content": str(m["content"])})
    for q_model in ("@cf/qwen/qwen2.5-coder-32b-instruct", "@cf/qwen/qwen1.5-14b-chat-awq"):
        url = f"https://api.cloudflare.com/client/v4/accounts/{cf_id}/ai/run/{q_model}"
        req = urllib.request.Request(url, data=json.dumps({"messages": q_msgs, "max_tokens": 4096}).encode("utf-8"), headers={"Authorization": f"Bearer {cf_tok}", "Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            reply = data.get("result", {}).get("response", "").strip()
            judge = llm_judge_score("", reply)
            if reply and judge["score"] >= 6.5:
                return True, f"{reply}\n\n---\n*Served via Canary Qwen ({q_model.split("/")[-1]}) • Judge Score: {judge["score"]}/10*"
        except Exception:
            continue
    return False, "Canary Qwen fallback triggered"
