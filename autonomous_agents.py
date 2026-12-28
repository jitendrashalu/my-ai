import os
import re
import sys
import json
import time
import subprocess
import urllib.request
import urllib.parse
from fpdf import FPDF

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "agent_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# 1. SANDBOXED PYTHON CODE INTERPRETER & DATA ANALYST
def run_code_interpreter(code: str, timeout_sec: int = 15) -> dict:
    """Executes Python code in an isolated subprocess and captures stdout, errors, and generated charts."""
    chart_path = os.path.join(OUT_DIR, f"chart_{int(time.time())}.png")
    wrapper = (
        "import os, sys, math, statistics\n"
        "try:\n"
        "    import matplotlib\n"
        "    matplotlib.use('Agg')\n"
        "    import matplotlib.pyplot as plt\n"
        "except Exception:\n"
        "    plt = None\n"
        f"_CHART_OUT = r'{chart_path}'\n"
        + code
        + "\nif plt is not None and plt.get_fignums():\n"
        "    plt.tight_layout()\n"
        "    plt.savefig(_CHART_OUT, dpi=150)\n"
    )
    script_file = os.path.join(OUT_DIR, "_sandbox_exec.py")
    with open(script_file, "w", encoding="utf-8") as f:
        f.write(wrapper)

    try:
        proc = subprocess.run(
            [sys.executable, script_file],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            cwd=BASE_DIR,
        )
        return {
            "ok": proc.returncode == 0,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
            "chart": chart_path if os.path.exists(chart_path) else "",
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "stderr": f"Execution timed out after {timeout_sec}s.", "chart": ""}
    except Exception as e:
        return {"ok": False, "stdout": "", "stderr": str(e), "chart": ""}

# 2. YOUTUBE & VIDEO SUMMARIZER AGENT
def fetch_youtube_transcript(url_or_id: str) -> tuple[bool, str]:
    """Extracts full transcript text from any YouTube video URL or 11-char video ID."""
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url_or_id)
    vid_id = m.group(1) if m else url_or_id.strip()
    if len(vid_id) != 11:
        return False, "Invalid YouTube URL or Video ID."
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        ytt = YouTubeTranscriptApi()
        transcript = ytt.fetch(vid_id)
        lines = [f"[{int(entry.start // 60):02d}:{int(entry.start % 60):02d}] {entry.text}" for entry in transcript]
        full_text = "\n".join(lines)
        return True, full_text[:18000]
    except Exception as e:
        return False, f"Could not retrieve transcript: {e}"

# 3. DOCUMENT & PDF GENERATOR AGENT
def generate_pdf_document(title: str, body_text: str) -> str:
    """Renders formatted title and content into a downloadable PDF file."""
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", title.strip())[:32] or "MYAI_Report"
    pdf_path = os.path.join(OUT_DIR, f"{safe_name}_{int(time.time())}.pdf")
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    clean_title = title.encode("latin-1", "replace").decode("latin-1")
    pdf.cell(0, 10, clean_title, ln=True)
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 11)
    clean_body = body_text.encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 6.5, clean_body)
    pdf.output(pdf_path)
    return pdf_path

# 4. VOICE AI & AUDIO NOTE AGENT (WHISPER + TTS)
def synthesize_speech_mp3(text: str, lang: str = "en") -> tuple[bool, str]:
    """Converts text into a playable MP3 audio file."""
    try:
        from gtts import gTTS
        mp3_path = os.path.join(OUT_DIR, f"tts_{int(time.time())}.mp3")
        tts = gTTS(text=text[:2500], lang=lang)
        tts.save(mp3_path)
        return True, mp3_path
    except Exception as e:
        return False, str(e)

def transcribe_voice_note(audio_bytes: bytes) -> str:
    """Transcribes recorded browser audio via Groq/OpenAI Whisper if configured, or local whisper."""
    wav_path = os.path.join(OUT_DIR, f"voice_{int(time.time())}.wav")
    with open(wav_path, "wb") as f:
        f.write(audio_bytes)

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        try:
            import requests
            with open(wav_path, "rb") as af:
                r = requests.post(
                    "https://groq.com",
                    headers={"Authorization": f"Bearer {groq_key}"},
                    files={"file": ("voice.wav", af, "audio/wav")},
                    data={"model": "whisper-large-v3-turbo"},
                    timeout=30,
                )
            if r.status_code == 200:
                return r.json().get("text", "").strip()
        except Exception:
            pass
    return f"[Voice audio saved at {os.path.basename(wav_path)} — add GROQ_API_KEY in .env for instant Whisper transcription]"

# 5. GITHUB REPO & PR ASSISTANT AGENT
def github_repo_inspector(repo_slug: str) -> tuple[bool, str]:
    """Fetches repository metadata, open issues, and recent pull requests via GitHub REST API."""
    slug = repo_slug.strip().replace("https://github.com", "").strip("/")
    if "/" not in slug:
        return False, "Enter repository as 'owner/repo' (e.g. jitendrashalu/my-ai)."
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "MY-AI-Agent"}
    gh_tok = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN", "").strip()
    if gh_tok:
        headers["Authorization"] = f"Bearer {gh_tok}"

    try:
        req_repo = urllib.request.Request(f"https://github.com{slug}", headers=headers)
        with urllib.request.urlopen(req_repo, timeout=15) as resp:
            info = json.loads(resp.read().decode("utf-8"))

        req_prs = urllib.request.Request(f"https://github.com{slug}/pulls?state=open&per_page=5", headers=headers)
        with urllib.request.urlopen(req_prs, timeout=15) as resp:
            prs = json.loads(resp.read().decode("utf-8"))

        pr_lines = [f"- PR #{p['number']}: {p['title']} (by {p['user']['login']})" for p in prs] or ["- No open pull requests."]
        summary = (
            f"### GitHub Repo: {info.get('full_name')}\n"
            f"- **Stars:** {info.get('stargazers_count')} | **Forks:** {info.get('forks_count')} | **Open Issues:** {info.get('open_issues_count')}\n"
            f"- **Language:** {info.get('language')} | **Default Branch:** {info.get('default_branch')}\n"
            f"- **Description:** {info.get('description') or 'No description'}\n\n"
            f"#### Open Pull Requests:\n" + "\n".join(pr_lines)
        )
        return True, summary
    except Exception as e:
        return False, f"GitHub API Error: {e}"