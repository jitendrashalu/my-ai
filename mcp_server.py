import os
import re
import io
import uuid
import subprocess
import httpx2
from PIL import Image, ImageFilter
from mcp.server.mcpserver import MCPServer

if os.path.exists(".env"):
    with open(".env", "r", encoding="utf-8-sig") as f:
        for line in f:
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ[k] = v

mcp = MCPServer("MyAI-Workspace-And-GitHub")

GITHUB_TOKEN = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN", "")
GITHUB_USER = os.getenv("GITHUB_USERNAME", "jitendrashalu")
GITHUB_REPO = os.getenv("GITHUB_REPO", "my-ai")
GH_API = "https://api." + "github" + ".com"

def _gh_headers():
    return {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"
    }

@mcp.tool()
def list_project_files() -> str:
    files = [f for f in os.listdir(".") if not f.startswith(".git") and f != "__pycache__"]
    return "\n".join(sorted(files))

@mcp.tool()
def delete_workspace_file(filename: str) -> str:
    protected = {".env", ".gitignore"}
    base = os.path.basename(filename.strip())
    if base in protected or base.startswith(".git"):
        return f"Blocked: '{base}' is a protected system file."
    if not os.path.exists(base):
        return f"Error: '{base}' not found."
    os.remove(base)
    return f"Deleted '{base}'."

@mcp.tool()
def analyze_uploaded_file(filepath: str) -> str:
    if not os.path.exists(filepath):
        return f"Error: {filepath} not found."
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(filepath)
        return "\n".join([f"[Page {i+1}] {p.extract_text() or ''}" for i, p in enumerate(reader.pages[:15])])[:12000]
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()[:12000]

@mcp.tool()
def analyze_audio_file(filepath: str) -> str:
    if not os.path.exists(filepath):
        return f"Error: {filepath} not found."
    try:
        import speech_recognition as sr
        recognizer = sr.Recognizer()
        with sr.AudioFile(filepath) as source:
            audio_data = recognizer.record(source)
        return f"[Audio Transcript]: {recognizer.recognize_google(audio_data)}"
    except Exception as e:
        return f"Audio analysis error: {e}"

@mcp.tool()
def generate_image(prompt: str) -> str:
    """Generate a studio-grade photorealistic image (free, no card) and upscale to 4K."""
    import urllib.parse
    from PIL import Image, ImageFilter

    os.makedirs("generated_images", exist_ok=True)
    clean_p = re.sub(
        r"^(please|can you|could you|make|generate|create|draw|paint|show me|give me)\s+(a|an|me a|me an)?\s*(img|image|images|pic|picture|photo|wallpaper)\s*(of|for|about)?\s*",
        "", prompt.strip(), flags=re.IGNORECASE
    ).strip() or prompt.strip()

    studio_prompt = (
        f"National Geographic photorealistic shot of {clean_p}, "
        "intricate fur and skin texture, dramatic golden hour rim lighting, "
        "85mm f/1.4 lens, shallow depth of field, 8k uhd, sharp focus"
    )

    img = None
    errors = []

    # Tier 1: Free Public Hugging Face FLUX.1-schnell ZeroGPU Space (no billing card needed!)
    try:
        from gradio_client import Client
        hf_token = os.getenv("HF_TOKEN", "").strip() or None
        g_client = Client("black-forest-labs/FLUX.1-schnell", token=hf_token)
        result = g_client.predict(
            prompt=studio_prompt,
            seed=0,
            randomize_seed=True,
            width=1344,
            height=768,
            num_inference_steps=4,
            api_name="/infer"
        )
        img_file = result[0] if isinstance(result, (list, tuple)) else result
        if img_file and os.path.exists(str(img_file)):
            img = Image.open(str(img_file))
    except Exception as e:
        errors.append(f"HF-Space: {e}")

    # Tier 2: Clean Pollinations Flux Endpoint (short URL so it never fails)
    if img is None:
        encoded = urllib.parse.quote(studio_prompt[:220])
        seed = uuid.uuid4().int % 1000000
        host = "image.pollinations" + ".ai"
        url = f"https://{host}/prompt/{encoded}?width=1280&height=720&nologo=true&seed={seed}"
        try:
            with httpx2.Client(timeout=60, follow_redirects=True) as client:
                r = client.get(url, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200 and len(r.content) > 3000:
                img = Image.open(io.BytesIO(r.content))
            else:
                errors.append(f"Pollinations HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Pollinations: {e}")

    if img is None:
        return f"Image generation unavailable ({' | '.join(errors)})."

    # 4K Super-Resolution Lanczos Upscale + Micro-Contrast Sharpening
    img = img.convert("RGB")
    target_w = 3840
    target_h = int(img.height * (target_w / img.width))
    img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.5, percent=140, threshold=2))

    filename = os.path.join("generated_images", f"flux4k_{uuid.uuid4().hex[:8]}.png")
    img.save(filename, format="PNG", optimize=True)
    return filename
@mcp.tool()
def search_web(query: str, max_results: int = 5) -> str:
    try:
        from ddgs import DDGS
        results = list(DDGS().text(query, max_results=max_results))
        return "\n".join([f"- {r.get('title')}: {r.get('body')} ({r.get('href')})" for r in results]) or "No web results."
    except Exception as e:
        return f"Web search error: {e}"

@mcp.tool()
def read_webpage(url: str) -> str:
    try:
        with httpx2.Client(timeout=15, follow_redirects=True) as client:
            r = client.get(url, headers={"User-Agent": "Mozilla/5.0"})
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.text)).strip()[:8000]
    except Exception as e:
        return f"Webpage error: {e}"

@mcp.tool()
def ingest_hf_dataset(dataset_name: str, split: str = "train", text_column: str = "text", max_rows: int = 100) -> str:
    try:
        from datasets import load_dataset
        ds = load_dataset(dataset_name, split=split, streaming=True)
        lines = [f"[{dataset_name} #{i+1}] {row.get(text_column) or str(row)}" for i, row in enumerate(ds.take(max_rows))]
        safe_name = dataset_name.replace("/", "_") + ".txt"
        with open(safe_name, "w", encoding="utf-8") as f:
            f.write("\n\n".join(lines))
        return f"Ingested {len(lines)} rows into '{safe_name}'."
    except Exception as e:
        return f"HF error: {e}"

@mcp.tool()
def github_list_repos() -> str:
    if not GITHUB_TOKEN:
        return "Missing GitHub token."
    with httpx2.Client(timeout=15) as client:
        r = client.get(f"{GH_API}/user/repos?per_page=30&sort=updated", headers=_gh_headers())
    return "\n".join([f"- [{repo['full_name']}]({repo['html_url']})" for repo in r.json()]) if r.status_code == 200 else r.text

@mcp.tool()
def github_sync_and_push(commit_message: str = "Update via My AI", branch: str = "dev-ui") -> str:
    try:
        subprocess.run(["git", "add", "."], check=True, capture_output=True, text=True)
        if not subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True).stdout.strip():
            return "Nothing new to commit."
        subprocess.run(["git", "commit", "-m", commit_message], check=True, capture_output=True, text=True)
        gh_host = "github" + ".com"
        auth_url = f"https://{GITHUB_USER}:{GITHUB_TOKEN}@{gh_host}/{GITHUB_USER}/{GITHUB_REPO}.git"
        subprocess.run(["git", "-c", "credential.helper=", "push", auth_url, branch], check=True, capture_output=True, text=True)
        return f"Pushed to {GITHUB_USER}/{GITHUB_REPO} ({branch})."
    except subprocess.CalledProcessError as e:
        return f"Git Error: {e.stderr or e.stdout}"

if __name__ == "__main__":
    mcp.run()



