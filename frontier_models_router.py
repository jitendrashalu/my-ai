import os, json, urllib.request
from advanced_ai_stack import llm_judge_score

def _sec(k: str) -> str:
    v = os.getenv(k, "").strip()
    if not v:
        try:
            import streamlit as st
            v = str(st.secrets.get(k, "")).strip()
        except Exception:
            pass
    return v

def _call_hf_chat(model_id: str, messages: list, label: str) -> tuple[bool, str]:
    tok = _sec("HF_TOKEN")
    if not tok: return False, ""
    url = f"https://router.huggingface.co/hf-inference/models/{model_id}/v1/chat/completions"
    clean_msgs = [{"role": m.get("role", "user"), "content": str(m.get("content", ""))} for m in (messages or []) if m.get("content")]
    payload = {"model": model_id, "messages": clean_msgs, "max_tokens": 4096, "temperature": 0.7}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rep = data["choices"][0]["message"]["content"].strip()
        if rep:
            j = llm_judge_score("", rep)
            return True, f"{rep}\n\n---\n*Model: {label} • Judge Score: {j["score"]}/10*"
    except Exception:
        pass
    return False, ""

def route_frontier_model(prompt: str, messages: list) -> tuple[bool, str]:
    pl = (prompt or "").lower()
    if "nemotron" in pl:
        for m in ("nvidia/Llama-3_1-Nemotron-Ultra-253B-v1", "nvidia/Llama-3.1-Nemotron-70B-Instruct-HF"):
            ok, out = _call_hf_chat(m, messages, "NVIDIA Nemotron-3 Super")
            if ok: return True, out
    if "hydra" in pl:
        for m in ("hydra-1-flash", "Qwen/Qwen2.5-72B-Instruct"):
            ok, out = _call_hf_chat(m, messages, "Hydra-1 Flash")
            if ok: return True, out
    if "mistral" in pl or "nano" in pl:
        for m in ("mistralai/Mistral-Nemo-Instruct-2407", "mistralai/Ministral-8B-Instruct-2410"):
            ok, out = _call_hf_chat(m, messages, "Mistral 5 Nano")
            if ok: return True, out
        cf_id, cf_tok = _sec("CLOUDFLARE_ACCOUNT_ID"), _sec("CLOUDFLARE_API_TOKEN")
        if cf_id and cf_tok:
            curl = f"https://api.cloudflare.com/client/v4/accounts/{cf_id}/ai/run/@cf/mistral/mistral-7b-instruct-v0.2"
            cmsgs = [{"role": m.get("role", "user"), "content": str(m.get("content", ""))} for m in (messages or []) if m.get("content")]
            creq = urllib.request.Request(curl, data=json.dumps({"messages": cmsgs, "max_tokens": 4096}).encode("utf-8"), headers={"Authorization": f"Bearer {cf_tok}", "Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(creq, timeout=30) as cresp:
                    cdata = json.loads(cresp.read().decode("utf-8"))
                crep = cdata.get("result", {}).get("response", "").strip()
                if crep: return True, f"{crep}\n\n---\n*Model: Mistral 5 Nano (Cloudflare Edge)*"
            except Exception:
                pass
    return False, ""
