import os
import json
import time
import hashlib
import sqlite3
import urllib.parse
import urllib.request
from typing import Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "user_credentials", "users.db")

def ensure_workspace_schema():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS workspace_tokens (
                user_id INTEGER PRIMARY KEY,
                access_token TEXT NOT NULL,
                refresh_token TEXT,
                expires_at INTEGER NOT NULL
            )
        """)

def save_workspace_tokens(user_id: int, tokens: dict):
    ensure_workspace_schema()
    expires_at = int(time.time()) + int(tokens.get("expires_in", 3500)) - 60
    with sqlite3.connect(DB_PATH) as conn:
        old = conn.execute("SELECT refresh_token FROM workspace_tokens WHERE user_id=?", (user_id,)).fetchone()
        ref_tok = tokens.get("refresh_token") or (old[0] if old else "")
        conn.execute(
            "INSERT OR REPLACE INTO workspace_tokens (user_id, access_token, refresh_token, expires_at) VALUES (?, ?, ?, ?)",
            (user_id, tokens["access_token"], ref_tok, expires_at),
        )

def get_valid_workspace_token(user_id: int) -> Optional[str]:
    ensure_workspace_schema()
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT access_token, refresh_token, expires_at FROM workspace_tokens WHERE user_id=?",
            (user_id,),
        ).fetchone()
    if not row:
        return None
    access_token, refresh_token, expires_at = row
    if time.time() < expires_at:
        return access_token
    if not refresh_token:
        return None

    cid = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    csec = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    data = urllib.parse.urlencode({
        "client_id": cid,
        "client_secret": csec,
        "refresh_token": refresh_token,
        "grant_type": "refresh_token",
    }).encode("utf-8")
    token_url = f"https://oauth2{chr(46)}googleapis{chr(46)}com/token"
    req = urllib.request.Request(token_url, data=data, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            new_tokens = json.loads(resp.read().decode("utf-8"))
            save_workspace_tokens(user_id, new_tokens)
            return new_tokens["access_token"]
    except Exception:
        return None

def _google_get(url: str, token: str) -> dict:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))

def fetch_workspace_context(user_id: int, query: str) -> str:
    token = get_valid_workspace_token(user_id)
    if not token:
        return ""

    q_low = query.lower()
    sections = []
    gapi = f"https://www{chr(46)}googleapis{chr(46)}com"
    gmail_api = f"https://gmail{chr(46)}googleapis{chr(46)}com"

    if any(w in q_low for w in ("email", "gmail", "mail", "inbox", "message", "sent", "workspace")):
        try:
            q_enc = urllib.parse.quote(query)
            msgs = _google_get(f"{gmail_api}/gmail/v1/users/me/messages?maxResults=5&q={q_enc}", token)
            snippets = []
            for m in msgs.get("messages", [])[:5]:
                detail = _google_get(f"{gmail_api}/gmail/v1/users/me/messages/{m['id']}?format=metadata", token)
                headers = {h["name"]: h["value"] for h in detail.get("payload", {}).get("headers", [])}
                snippets.append(f"- From: {headers.get('From', '')} | Subject: {headers.get('Subject', '')} | Snippet: {detail.get('snippet', '')}")
            if snippets:
                sections.append("### Gmail Results:\n" + "\n".join(snippets))
        except Exception as e:
            sections.append(f"### Gmail Note:\nCould not fetch Gmail ({e})")

    if any(w in q_low for w in ("drive", "doc", "docs", "sheet", "file", "folder", "pdf", "workspace")):
        try:
            files = _google_get(f"{gapi}/drive/v3/files?pageSize=8&orderBy=modifiedTime%20desc&fields=files(id,name,mimeType,modifiedTime)", token)
            items = [f"- {f['name']} ({f['mimeType']}, modified {f.get('modifiedTime', '')[:10]})" for f in files.get("files", [])]
            if items:
                sections.append("### Google Drive Files:\n" + "\n".join(items))
        except Exception as e:
            sections.append(f"### Drive Note:\nCould not fetch Drive ({e})")

    if any(w in q_low for w in ("calendar", "event", "meeting", "schedule", "today", "tomorrow", "agenda", "workspace")):
        try:
            now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            events = _google_get(f"{gapi}/calendar/v3/calendars/primary/events?maxResults=8&timeMin={now_iso}&singleEvents=true&orderBy=startTime", token)
            ev_lines = []
            for ev in events.get("items", []):
                start = ev.get("start", {}).get("dateTime") or ev.get("start", {}).get("date", "")
                ev_lines.append(f"- {start}: {ev.get('summary', '(No Title)')}")
            if ev_lines:
                sections.append("### Upcoming Google Calendar Events:\n" + "\n".join(ev_lines))
        except Exception as e:
            sections.append(f"### Calendar Note:\nCould not fetch Calendar ({e})")

    return "\n\n".join(sections)

_ACTIVE_KV_CACHES = {}

def get_or_create_1m_context_cache(
    large_corpus: str,
    system_instruction: str = "You are My AI. Answer strictly using the cached 1M-token context.",
    model_name: str = "gemini-2.5-flash",
    ttl_seconds: int = 3600,
) -> Optional[str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or len(large_corpus) < 9000:
        return None

    bounded_corpus = large_corpus[:3_800_000]
    digest = hashlib.sha256(f"{model_name}:{bounded_corpus[:4096]}:{len(bounded_corpus)}".encode("utf-8")).hexdigest()

    cached = _ACTIVE_KV_CACHES.get(digest)
    if cached and time.time() < cached[1] - 60:
        return cached[0]

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        cache_obj = client.caches.create(
            model=model_name,
            config=types.CreateCachedContentConfig(
                display_name=f"myai_1m_{digest[:12]}",
                system_instruction=system_instruction,
                contents=[bounded_corpus],
                ttl=f"{ttl_seconds}s",
            ),
        )
        _ACTIVE_KV_CACHES[digest] = (cache_obj.name, time.time() + ttl_seconds)
        return cache_obj.name
    except Exception:
        return None

def query_with_1m_cache(cache_name: str, user_question: str, model_name: str = "gemini-2.5-flash") -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", "").strip())
    resp = client.models.generate_content(
        model=model_name,
        contents=user_question,
        config=types.GenerateContentConfig(cached_content=cache_name),
    )
    return resp.text or ""