import os
import json
import base64
import urllib.request
import urllib.error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")

def _load_env_file():
    try:
        import streamlit as _st
        for _k, _v in _st.secrets.items():
            if isinstance(_v, str): os.environ[_k] = _v.strip().strip(")
    except Exception:
        pass
    try:
        import streamlit as _st
        for _k, _v in _st.secrets.items():
            if isinstance(_v, str): os.environ[_k] = _v.strip().strip(")
    except Exception:
        pass
    if os.path.exists(ENV_PATH):
        with open(ENV_PATH, "r", encoding="utf-8-sig", errors="ignore") as _ef:
            for _line in _ef:
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _k, _v = _line.split("=", 1)
                    clean_key = _k.strip().lstrip("\ufeff")
                    clean_val = _v.strip().strip('"').strip("'")
                    os.environ[clean_key] = clean_val

_load_env_file()

def generate_cloudflare_flux(prompt: str, out_path: str) -> tuple[bool, str]:
    _load_env_file()
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()

    if not account_id or not api_token:
        return False, "Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN in .env"

    cf_host = f"https://api{chr(46)}cloudflare{chr(46)}com"
    url = f"{cf_host}/client/v4/accounts/{account_id}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    payload = json.dumps({"prompt": prompt}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw_bytes = resp.read()
            content_type = resp.headers.get("Content-Type", "")

            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

            if "application/json" in content_type or raw_bytes.startswith(b"{"):
                data = json.loads(raw_bytes.decode("utf-8"))
                img_b64 = data.get("result", {}).get("image")
                if not img_b64:
                    return False, f"Cloudflare AI returned no image: {str(data)[:180]}"
                with open(out_path, "wb") as f:
                    f.write(base64.b64decode(img_b64))
                return True, "Generated via Cloudflare FLUX.1-schnell"

            with open(out_path, "wb") as f:
                f.write(raw_bytes)
            return True, "Generated via Cloudflare FLUX.1-schnell"

    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        return False, f"Cloudflare AI error (HTTP {e.code}: {body[:180] or e.reason})"
    except Exception as e:
        return False, f"Cloudflare AI error ({str(e)})"

def route_image_generation(prompt: str, out_path: str) -> tuple[bool, str]:
    return generate_cloudflare_flux(prompt, out_path)

def render_image_models_panel():
    pass