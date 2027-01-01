import os, json, time, urllib.request

def _get_sec(key: str) -> str:
    val = os.getenv(key, "").strip()
    if not val:
        try:
            import streamlit as st
            val = str(st.secrets.get(key, "")).strip()
        except Exception:
            pass
    return val

def transcribe_parakeet_ctc(audio_bytes: bytes) -> tuple[str, str]:
    t0 = time.time()
    hf_tok = _get_sec("HF_TOKEN")
    if hf_tok:
        for mdl in ("nvidia/parakeet-ctc-1.1b", "nvidia/parakeet-ctc-0.6b"):
            url = f"https://router.huggingface.co/hf-inference/models/{mdl}"
            req = urllib.request.Request(url, data=audio_bytes, headers={"Authorization": f"Bearer {hf_tok}", "Content-Type": "audio/wav"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=25) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                txt = (data.get("text") or "").strip()
                if txt:
                    ms = int((time.time() - t0) * 1000)
                    return txt, f"NVIDIA Parakeet CTC ({mdl.split("/")[-1]} • {ms}ms)"
            except Exception:
                continue
    cf_id = _get_sec("CLOUDFLARE_ACCOUNT_ID") or _get_sec("CF_ACCOUNT_ID")
    cf_tok = _get_sec("CLOUDFLARE_API_TOKEN") or _get_sec("CF_API_TOKEN")
    if cf_id and cf_tok:
        cf_url = f"https://api.cloudflare.com/client/v4/accounts/{cf_id}/ai/run/@cf/openai/whisper"
        req = urllib.request.Request(cf_url, data=audio_bytes, headers={"Authorization": f"Bearer {cf_tok}", "Content-Type": "application/octet-stream"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            txt = (data.get("result", {}).get("text") or "").strip()
            if txt:
                ms = int((time.time() - t0) * 1000)
                return txt, f"Cloudflare Whisper Fallback ({ms}ms)"
        except Exception as e:
            return "", f"ASR Error: {e}"
    return "", "Add HF_TOKEN or CLOUDFLARE_API_TOKEN in Secrets for Parakeet CTC ASR."
