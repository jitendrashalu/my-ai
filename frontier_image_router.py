import os, json, base64, urllib.request, urllib.error

def _get_cf_creds():
    try:
        import streamlit as st
        for k, v in st.secrets.items():
            if isinstance(v, str): os.environ[k] = v.strip()
    except Exception:
        pass
    aid = (os.getenv("CLOUDFLARE_ACCOUNT_ID") or os.getenv("CF_ACCOUNT_ID") or "").strip()
    tok = (os.getenv("CLOUDFLARE_API_TOKEN") or os.getenv("CF_API_TOKEN") or "").strip()
    return aid, tok

def _fallback_pollinations(prompt: str, out_path: str):
    import urllib.parse
    try:
        enc = urllib.parse.quote((prompt or "cinematic scene")[:300])
        purl = f"https://image.pollinations.ai/prompt/{enc}?width=768&height=432&nologo=true"
        preq = urllib.request.Request(purl, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(preq, timeout=45) as presp:
            pdata = presp.read()
        if len(pdata) > 2000:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            import io as _io; from PIL import Image as _Im; _im = _Im.open(_io.BytesIO(pdata)).convert("RGB"); _im = _im.crop((0, 0, _im.width, max(64, _im.height - 32))); _im.save(out_path)
            return True, "Generated via Secondary FLUX Cloud"
    except Exception as pe:
        return False, f"Secondary image fallback error: {pe}"
    return False, "Image generation temporarily busy."

def generate_cloudflare_flux(prompt: str, out_path: str):
    aid, tok = _get_cf_creds()
    if not aid or not tok:
        return False, "Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN in Secrets"
    url = f"https://api.cloudflare.com/client/v4/accounts/{aid}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    req = urllib.request.Request(url, data=json.dumps({"prompt": prompt}).encode("utf-8"), headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            if raw.startswith(b"{"):
                data = json.loads(raw.decode("utf-8"))
                b64 = data.get("result", {}).get("image")
                if not b64: return False, str(data)[:180]
                open(out_path, "wb").write(base64.b64decode(b64))
                return True, "Generated via Cloudflare FLUX.1-schnell"
            open(out_path, "wb").write(raw)
            return True, "Generated via Cloudflare FLUX.1-schnell"
    except Exception as e:
        if "400" in str(e): return False, "Image blocked by Cloudflare safety filter. Please rephrase as a general product, poster, or educational illustration."
        if "429" in str(e): return _fallback_pollinations(prompt, out_path)
        return False, f"Cloudflare AI error: {e}"

def route_image_generation(prompt: str, out_path: str):
    return generate_cloudflare_flux(prompt, out_path)

def render_image_models_panel():
    pass
