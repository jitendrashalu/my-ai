import os
import json
import base64
import urllib.request
import urllib.parse
from google_oauth_login import load_local_env

load_local_env()

def together_chat(messages: list[dict], model: str = "openai/gpt-oss-20b") -> str:
    load_local_env()
    api_key = os.environ.get("TOGETHER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing TOGETHER_API_KEY in .env")

    host = ".".join(["api", "together", "xyz"])
    url = urllib.parse.urlunsplit(("https", host, "/v1/chat/completions", "", ""))
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.7
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "MyAI/1.0"
        },
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=40) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]

def together_generate_image(prompt: str, out_path: str, model: str = "black-forest-labs/FLUX.1-schnell-Free") -> bool:
    load_local_env()
    api_key = os.environ.get("TOGETHER_API_KEY", "").strip()
    if not api_key:
        return False

    host = ".".join(["api", "together", "xyz"])
    url = urllib.parse.urlunsplit(("https", host, "/v1/images/generations", "", ""))
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "width": 1024,
        "height": 1024,
        "steps": 4,
        "n": 1,
        "response_format": "b64_json"
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "MyAI/1.0"
        },
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = data.get("data", [])
    if items and items[0].get("b64_json"):
        with open(out_path, "wb") as f:
            f.write(base64.b64decode(items[0]["b64_json"]))
        return True
    return False
