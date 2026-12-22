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

if __name__ == "__main__":
    mcp.run()

