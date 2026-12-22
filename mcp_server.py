import os
import subprocess
import httpx2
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
    """List all files in the local workspace directory."""
    files = [f for f in os.listdir(".") if not f.startswith(".git") and f != "__pycache__"]
    return "\n".join(sorted(files))

@mcp.tool()
def read_local_file(filename: str) -> str:
    """Read the text content of a local project file."""
    if not os.path.exists(filename):
        return f"Error: {filename} not found."
    with open(filename, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()[:12000]

@mcp.tool()
def write_local_file(filename: str, content: str) -> str:
    """Create or overwrite a local project file safely."""
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Successfully wrote {len(content)} characters to {filename}."

@mcp.tool()
def github_list_repos() -> str:
    """List all repositories for the authenticated GitHub user."""
    if not GITHUB_TOKEN:
        return "Error: GITHUB_PERSONAL_ACCESS_TOKEN is missing in .env."
    with httpx2.Client(timeout=15) as client:
        r = client.get(f"{GH_API}/user/repos?per_page=30&sort=updated", headers=_gh_headers())
    if r.status_code != 200:
        return f"GitHub API Error ({r.status_code}): {r.text}"
    repos = [f"- [{repo['full_name']}]({repo['html_url']}) (`{'private' if repo['private'] else 'public'}`)" for repo in r.json()]
    return "\n".join(repos) if repos else "No repositories found."

@mcp.tool()
def github_create_repo(repo_name: str, private: bool = True, description: str = "") -> str:
    """Create a new GitHub repository."""
    if not GITHUB_TOKEN:
        return "Error: GITHUB_PERSONAL_ACCESS_TOKEN is missing in .env."
    payload = {"name": repo_name, "private": private, "description": description}
    with httpx2.Client(timeout=15) as client:
        r = client.post(f"{GH_API}/user/repos", headers=_gh_headers(), json=payload)
    if r.status_code in (200, 201):
        return f"Created repository: {r.json().get('html_url')}"
    return f"GitHub API Error ({r.status_code}): {r.text}"

@mcp.tool()
def github_sync_and_push(commit_message: str = "Update via My AI MCP", branch: str = "dev-ui") -> str:
    """Stage all changes, commit, and push to GitHub using the configured token."""
    if not GITHUB_TOKEN:
        return "Error: GITHUB_PERSONAL_ACCESS_TOKEN is missing in .env."
    try:
        subprocess.run(["git", "add", "."], check=True, capture_output=True, text=True)
        status = subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True).stdout.strip()
        if not status:
            return "Working tree clean: nothing new to commit."
        subprocess.run(["git", "commit", "-m", commit_message], check=True, capture_output=True, text=True)
        gh_host = "github" + ".com"
        auth_url = f"https://{GITHUB_USER}:{GITHUB_TOKEN}@{gh_host}/{GITHUB_USER}/{GITHUB_REPO}.git"
        subprocess.run(["git", "-c", "credential.helper=", "push", auth_url, branch], check=True, capture_output=True, text=True)
        return f"Successfully committed and pushed to {GITHUB_USER}/{GITHUB_REPO} ({branch})."
    except subprocess.CalledProcessError as e:
        return f"Git Error: {e.stderr or e.stdout}"

@mcp.tool()
def delete_knowledge_file(filename: str) -> str:
    """Safely delete a knowledge base document (PDF, TXT, or MD) from the workspace."""
    allowed_exts = (".pdf", ".txt", ".md")
    protected = {"AGENTS.md", "GROK.md", "README.md"}
    base = os.path.basename(filename)
    if base in protected or not base.lower().endswith(allowed_exts):
        return f"Blocked: '{base}' is a protected or non-document file."
    if not os.path.exists(base):
        return f"Error: '{base}' does not exist."
    os.remove(base)
    return f"Deleted '{base}'. Rebuild the vector index to update search results."
@mcp.tool()
def delete_workspace_file(filename: str) -> str:
    """Delete any internal workspace file safely (excluding .env and .git)."""
    protected = {".env", ".gitignore"}
    base = os.path.basename(filename.strip())
    if base in protected or base.startswith(".git"):
        return f"Blocked: '{base}' is a protected system file."
    if not os.path.exists(base):
        return f"Error: '{base}' not found in workspace."
    os.remove(base)
    return f"Successfully deleted '{base}' internally."
@mcp.tool()
def delete_workspace_file(filename: str) -> str:
    """Delete any internal workspace file safely (excluding .env and .git)."""
    protected = {".env", ".gitignore"}
    base = os.path.basename(filename.strip())
    if base in protected or base.startswith(".git"):
        return f"Blocked: '{base}' is a protected system file."
    if not os.path.exists(base):
        return f"Error: '{base}' not found in workspace."
    os.remove(base)
    return f"Successfully deleted '{base}' internally."
@mcp.tool()
def search_web(query: str, max_results: int = 5) -> str:
    """Search the live internet using DuckDuckGo and return top snippets with URLs."""
    try:
        from ddgs import DDGS
        results = list(DDGS().text(query, max_results=max_results))
        if not results:
            return "No live web results found."
        formatted = [f"- {r.get('title')}: {r.get('body')} ({r.get('href')})" for r in results]
        return "\n".join(formatted)
    except Exception as e:
        return f"Web search error: {e}"

@mcp.tool()
def read_webpage(url: str) -> str:
    """Fetch and extract readable text from a specific webpage URL."""
    try:
        import re
        with httpx2.Client(timeout=15, follow_redirects=True) as client:
            r = client.get(url, headers={"User-Agent": "Mozilla/5.0"})
        text = re.sub(r"<[^>]+>", " ", r.text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:8000] if text else "Empty page."
    except Exception as e:
        return f"Webpage fetch error: {e}"
@mcp.tool()
def ingest_hf_dataset(dataset_name: str, split: str = "train", text_column: str = "text", max_rows: int = 100) -> str:
    """Stream rows from a Hugging Face dataset and save them as a local knowledge document."""
    try:
        from datasets import load_dataset
        ds = load_dataset(dataset_name, split=split, streaming=True)
        lines = []
        for i, row in enumerate(ds.take(max_rows)):
            val = row.get(text_column) or str(row)
            lines.append(f"[{dataset_name} #{i+1}] {val}")
        safe_name = dataset_name.replace("/", "_") + ".txt"
        with open(safe_name, "w", encoding="utf-8") as f:
            f.write("\n\n".join(lines))
        return f"Ingested {len(lines)} rows from '{dataset_name}' into '{safe_name}'. Rebuild index to search."
    except Exception as e:
        return f"Hugging Face dataset error: {e}"
@mcp.tool()
def generate_image(prompt: str) -> str:
    """Generate an image from any text prompt and save it locally."""
    import urllib.parse
    import uuid
    import re
    os.makedirs("generated_images", exist_ok=True)
    clean_p = re.sub(r"^(please|can you|could you|hey my ai|my ai|make|generate|create|draw|paint|show me)\s+(a|an|me a|me an)?\s*(img|image|pic|picture|photo|drawing|illustration|art|wallpaper)\s*(of|for|about)?\s*", "", prompt.strip(), flags=re.IGNORECASE).strip()
    if not clean_p:
        clean_p = prompt.strip()
    encoded = urllib.parse.quote(clean_p)
    filename = os.path.join("generated_images", f"gen_{uuid.uuid4().hex[:8]}.png")

    urls = [
        f"https://pollinations.ai{encoded}?width=1024&height=1024&nologo=true&seed={uuid.uuid4().int % 100000}",
        f"https://pollinations.ai{encoded}?width=1024&height=1024&nologo=true"
    ]
    for url in urls:
        try:
            with httpx2.Client(timeout=45, follow_redirects=True) as client:
                r = client.get(url, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200 and len(r.content) > 2000 and "image" in r.headers.get("content-type", "image"):
                with open(filename, "wb") as f:
                    f.write(r.content)
                return filename
        except Exception:
            continue
    return "Image service temporarily busy. Please try again in a few seconds."
@mcp.tool()
def analyze_uploaded_file(filepath: str) -> str:
    """Extract and inspect text/data from PDF, CSV, JSON, PY, TXT, or MD files."""
    if not os.path.exists(filepath):
        return f"Error: {filepath} not found."
    ext = os.path.splitext(filepath)[1].lower()
    try:
        if ext == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(filepath)
            pages = [f"[Page {i+1}] {p.extract_text() or ''}" for i, p in enumerate(reader.pages[:15])]
            return "\n".join(pages)[:12000]
        else:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()[:12000]
    except Exception as e:
        return f"File analysis error: {e}"

@mcp.tool()
def analyze_audio_file(filepath: str) -> str:
    """Transcribe an uploaded WAV/MP3/M4A/OGG audio file into text for AI analysis."""
    if not os.path.exists(filepath):
        return f"Error: {filepath} not found."
    try:
        import speech_recognition as sr
        import subprocess
        wav_path = filepath
        if not filepath.lower().endswith(".wav"):
            wav_path = filepath + ".converted.wav"
            subprocess.run(["ffmpeg", "-y", "-i", filepath, wav_path], capture_output=True, check=True)
        recognizer = sr.Recognizer()
        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)
        transcript = recognizer.recognize_google(audio_data)
        if wav_path != filepath and os.path.exists(wav_path):
            os.remove(wav_path)
        return f"[Audio Transcript]: {transcript}"
    except Exception as e:
        return f"Audio analysis error (ensure WAV format or ffmpeg installed): {e}"
if __name__ == "__main__":
    mcp.run()










