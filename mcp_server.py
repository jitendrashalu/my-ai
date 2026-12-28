from frontier_image_router import route_image_generation
from PIL import Image

def _crop_bottom_badge(img_path: str, trim_px: int = 64):
    try:
        with Image.open(img_path) as im:
            w, h = im.size
            if h > trim_px + 256:
                cropped = im.crop((0, 0, w, h - trim_px))
                cropped.convert("RGB").save(img_path, format="JPEG", quality=95)
    except Exception:
        pass

import json

def _llm_art_director_prompt(raw_prompt: str) -> str:
    """Rewrites brief user requests into a vivid ChatGPT/Gemini-style visual description using local Ollama."""
    clean = _clean_image_prompt(raw_prompt)
    try:
        sys_msg = (
            "You are an expert AI image prompt director like ChatGPT DALL-E 3 and Google Imagen. "
            "Rewrite the user's image request into ONE vivid, cohesive, photorealistic paragraph (50-85 words). "
            "Specify exact anatomical proportions (natural limbs, accurate facial/body features, realistic posture), environment details, natural lighting, 85mm DSLR lens, "
            "and realistic textures. Do NOT use buzzwords like '8k, masterpiece, trending on artstation'. Output ONLY the prompt."
        )
        payload = json.dumps({
            "model": "llama3.2",
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"Rewrite this image request: {clean}"}
            ],
            "stream": False,
            "options": {"temperature": 0.6}
        }).encode("utf-8")
        req = urllib.request.Request(
            "http://localhost:11434/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        expanded = data.get("message", {}).get("content", "").strip().strip('"')
        if len(expanded.split()) >= 12:
            return expanded[:480]
    except Exception:
        pass
    return clean

import random
def _clean_image_prompt(raw: str) -> str:
    text = str(raw or "").strip()
    if "Latest User Message:" in text:
        text = text.split("Latest User Message:")[-1].strip()
    for prefix in ("generate image of", "generate image", "create image of", "create 4k art", "draw", "generate 4k image of", "generate 4k image for"):
        if text.lower().startswith(prefix):
            text = text[len(prefix):].strip()
    text = text.rstrip(".").strip()
    # Enrich short prompts with high-definition photography cues
    if len(text.split()) < 14:
        text = f"{text}, ultra-detailed photorealistic 8k photography, cinematic golden hour lighting, sharp focus, intricate textures, National Geographic style, depth of field"
    return text[:380]

import urllib.parse
import urllib.request
import os
import uuid
import re

BLOCKED_TERMS = (
    "nude", "naked", "nsfw", "porn", "sex", "sexual", "erotic", "xxx",
    "deepfake", "deep fake", "face swap", "faceswap", "undress", "bikini",
    "lingerie", "cleavage", "hentai", "explicit", "adult", "fetish", "boobs", "breasts"
)

def is_unsafe_media_request(prompt: str) -> bool:
    text = prompt.lower()
    if any(term in text for term in BLOCKED_TERMS):
        return True
    # Block attempts to put a real person's face/identity into synthetic media
    if re.search(r"\b(face of|put .* face on|replace face|swap face)\b", text):
        return True
    return False

def generate_image(prompt: str) -> str:
    if is_unsafe_media_request(prompt):
        return "Refused: I cannot generate sexual, explicit, or deepfake images and videos."

    os.makedirs("generated_images", exist_ok=True)
    filename = os.path.join("generated_images", f"{uuid.uuid4().hex[:8]}.jpg")
    clean_p = _llm_art_director_prompt(prompt)
    rep_token = os.environ.get("REPLICATE_API_TOKEN", "").strip()
    if rep_token:
        try:
            r_url = "https://replicate.com"
            r_payload = json.dumps({"input": {"prompt": clean_p, "aspect_ratio": "1:1", "output_format": "jpg", "output_quality": 95}}).encode("utf-8")
            r_req = urllib.request.Request(r_url, data=r_payload, headers={"Authorization": f"Bearer {rep_token}", "Content-Type": "application/json", "Prefer": "wait"}, method="POST")
            with urllib.request.urlopen(r_req, timeout=30) as r_resp:
                r_data = json.loads(r_resp.read().decode("utf-8"))
            out_urls = r_data.get("output")
            if isinstance(out_urls, list) and out_urls:
                urllib.request.urlretrieve(out_urls[0], filename)
                return filename
        except Exception:
            pass

    ok, info = route_image_generation(clean_p, filename)
    if ok:
        return filename
    return f"Image generation unavailable: {info}"
