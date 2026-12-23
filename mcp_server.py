import os
import re
import io
import uuid
import subprocess
import httpx2
from PIL import Image, ImageFilter
from mcp.server.mcpserver import MCPServer

if os.path.exists(".env"):
    with open(".env", "rb") as fb: lines = fb.read().replace(b"\x00", b"").decode("utf-8", errors="ignore").splitlines()
    for line in lines:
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
    """Generate a studio-grade photorealistic image via Cloudflare Workers AI FLUX.1 and upscale to 4K."""
    import base64
    from PIL import Image, ImageFilter

    os.makedirs("generated_images", exist_ok=True)
    clean_p = re.sub(
        r"^(please|can you|could you|make|generate|create|draw|paint|show me|give me)\s+(a|an|me a|me an)?\s*(img|image|images|pic|picture|photo|wallpaper)\s*(of|for|about)?\s*",
        "", prompt.strip(), flags=re.IGNORECASE
    ).strip() or prompt.strip()

    studio_prompt = (
        f"Clean full-bleed raw candid photography of {clean_p}, "
        "intricate micro-details, dramatic golden-hour rim lighting, "
        "shallow depth of field, shot on 85mm f/1.4 prime lens, 8k uhd, sharp focus, "
        "clean unobstructed frame, no text, no logos, no watermarks, no borders, no signatures"
    )

    cf_acc = os.getenv("CF_ACCOUNT_ID", "").strip()
    cf_tok = os.getenv("CF_API_TOKEN", "").strip()
    if not cf_acc or not cf_tok:
        return "Error: CF_ACCOUNT_ID or CF_API_TOKEN missing in .env."

    img = None
    errors = []
    cf_host = "api.cloudflare" + ".com"
    headers = {"Authorization": f"Bearer {cf_tok}", "Content-Type": "application/json"}

    # Tier 1: Cloudflare Workers AI FLUX.1-schnell (8 steps for maximum detail)
    try:
        url_flux = f"https://{cf_host}/client/v4/accounts/{cf_acc}/ai/run/@cf/black-forest-labs/flux-1-schnell"
        with httpx2.Client(timeout=60) as client:
            r = client.post(url_flux, headers=headers, json={"prompt": studio_prompt, "steps": 8})
        if r.status_code == 200:
            data = r.json()
            b64_img = data.get("result", {}).get("image")
            if b64_img:
                img = Image.open(io.BytesIO(base64.b64decode(b64_img)))
        else:
            errors.append(f"CF-FLUX {r.status_code}: {r.text[:120]}")
    except Exception as e:
        errors.append(f"CF-FLUX: {e}")

    # Tier 2: Cloudflare Workers AI Stable Diffusion XL (1024x1024, 20 steps)
    if img is None:
        try:
            url_sdxl = f"https://{cf_host}/client/v4/accounts/{cf_acc}/ai/run/@cf/stabilityai/stable-diffusion-xl-base-1.0"
            with httpx2.Client(timeout=60) as client:
                r = client.post(url_sdxl, headers=headers, json={"prompt": studio_prompt, "width": 1024, "height": 1024, "num_steps": 20})
            if r.status_code == 200 and len(r.content) > 5000:
                img = Image.open(io.BytesIO(r.content))
            else:
                errors.append(f"CF-SDXL {r.status_code}")
        except Exception as e:
            errors.append(f"CF-SDXL: {e}")

    if img is None:
        return f"Cloudflare image error ({' | '.join(errors)})."

    # 4K Super-Resolution Lanczos Upscale + Micro-Contrast Sharpening
    img = img.convert("RGB")
    # Crop outer 3% border to remove any corner badges/watermarks cleanly
    w, h = img.size
    img = img.crop((int(w * 0.03), int(h * 0.03), int(w * 0.97), int(h * 0.97)))
    target_w = 3840
    target_h = int(img.height * (target_w / img.width))
    img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.5, percent=140, threshold=2))

    filename = os.path.join("generated_images", f"cf_flux4k_{uuid.uuid4().hex[:8]}.png")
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

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

_jobstores = {"default": SQLAlchemyJobStore(url="sqlite:///scheduled_tasks.sqlite")}
_scheduler = BackgroundScheduler(jobstores=_jobstores)
if not _scheduler.running:
    _scheduler.start()

def _execute_smtp_send(to_email: str, subject: str, body: str):
    sender = os.getenv("SMTP_EMAIL", "").strip()
    app_pass = os.getenv("SMTP_APP_PASSWORD", "").strip()
    default_host = "smtp." + "gmail.com"
    smtp_host = os.getenv("SMTP_HOST", default_host).strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    if not sender or not app_pass:
        return
    msg = MIMEMultipart()
    msg["From"] = sender
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain", "utf-8"))
    with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
        server.starttls()
        server.login(sender, app_pass)
        server.send_message(msg)

@mcp.tool()
def schedule_or_send_email(to_email: str, subject: str, body: str, send_time: str = "now") -> str:
    """Send an email immediately or schedule it autonomously for a future date/time."""
    sender = os.getenv("SMTP_EMAIL", "").strip()
    app_pass = os.getenv("SMTP_APP_PASSWORD", "").strip()
    if not sender or not app_pass:
        return "⚠️ Email Agent not configured yet. Open **Explore -> Email Agent** and enter your Gmail address & App Password."

    if send_time.lower().strip() in ("now", "immediately", ""):
        try:
            _execute_smtp_send(to_email, subject, body)
            return f"✅ **Email Sent Immediately!**\n- **To:** `{to_email}`\n- **Subject:** {subject}"
        except Exception as e:
            return f"❌ Email send failed: {e}"

    try:
        import dateparser
        from datetime import datetime
        dt = dateparser.parse(send_time, settings={"PREFER_DATES_FROM": "future"})
        if not dt:
            return f"⚠️ Could not understand time '{send_time}'. Try 'in 5 minutes' or '2026-12-25 09:00'."
        if dt <= datetime.now():
            _execute_smtp_send(to_email, subject, body)
            return f"✅ **Email Sent Immediately** (requested time was in the past):\n- **To:** `{to_email}`\n- **Subject:** {subject}"

        job_id = f"email_{uuid.uuid4().hex[:6]}"
        _scheduler.add_job(
            _execute_smtp_send,
            "date",
            run_date=dt,
            args=[to_email, subject, body],
            id=job_id,
            name=f"To: {to_email} | {subject}"
        )
        formatted_dt = dt.strftime("%b %d, %Y at %I:%M %p")
        return f"⏰ **Autonomous Email Scheduled!**\n- **Recipient:** `{to_email}`\n- **Scheduled Time:** `{formatted_dt}`\n- **Subject:** {subject}\n- **Message:** {body}\n\n*(My AI will send this automatically at that exact time.)*"
    except Exception as e:
        return f"❌ Scheduling error: {e}"

@mcp.tool()
def list_scheduled_emails() -> str:
    """List all pending scheduled email jobs."""
    jobs = _scheduler.get_jobs()
    if not jobs:
        return "No pending scheduled emails."
    lines = []
    for j in jobs:
        run_t = j.next_run_time.strftime("%b %d, %Y %I:%M %p") if j.next_run_time else "Pending"
        lines.append(f"- `{j.id}` | **{j.name}** -> Runs at `{run_t}`")
    return "\n".join(lines)
if __name__ == "__main__":
    mcp.run()







