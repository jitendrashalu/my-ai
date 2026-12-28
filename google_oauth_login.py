import os
import json
import uuid
import sqlite3
import pathlib
import urllib.request
import urllib.parse
import streamlit as st

ENV_FILE = pathlib.Path(".env")

def load_local_env():
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

def save_env_var(key: str, value: str):
    value = value.strip()
    if not value:
        return
    os.environ[key] = value
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.exists() else []
    updated = False
    new_lines = []
    for line in lines:
        if line.strip().startswith(f"{key}="):
            new_lines.append(f"{key}={value}")
            updated = True
        else:
            new_lines.append(line)
    if not updated:
        new_lines.append(f"{key}={value}")
    ENV_FILE.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

def get_google_auth_url(redirect_uri: str) -> str:
    load_local_env()
    client_id = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
    if not client_id:
        return ""
    query = urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "access_type": "offline",
        "prompt": "select_account",
    })
    return urllib.parse.urlunsplit(("https", "https://google.com", "/o/oauth2/v2/auth", query, ""))

def exchange_google_code(code: str, redirect_uri: str) -> dict | None:
    load_local_env()
    client_id = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        return None

    token_url = urllib.parse.urlunsplit(("https", "https://googleapis.com", "/token", "", ""))
    payload = urllib.parse.urlencode({
        "code": code,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
    }).encode("utf-8")

    req = urllib.request.Request(token_url, data=payload, headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        token_data = json.loads(resp.read().decode("utf-8"))

    access_token = token_data.get("access_token")
    if not access_token:
        return None

    info_url = urllib.parse.urlunsplit(("https", "https://googleapis.com", "/oauth2/v2/userinfo", "", ""))
    info_req = urllib.request.Request(info_url, headers={"Authorization": f"Bearer {access_token}"})
    with urllib.request.urlopen(info_req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))

def handle_google_oauth_callback(db_path: str):
    """Checks for ?code= from Google redirect, logs user in or registers them in SQLite, and sets session."""
    load_local_env()
    code = st.query_params.get("code")
    if not code or st.session_state.get("current_user"):
        return

    redirect_uri = os.environ.get("GOOGLE_REDIRECT_URI", "http://localhost:8501").strip()
    try:
        profile = exchange_google_code(code, redirect_uri)
        if not profile or not profile.get("email"):
            return

        email = profile["email"].lower().strip()
        full_name = profile.get("name") or email.split("@")[0]
        username = email.split("@")[0]

        with sqlite3.connect(db_path) as conn:
            row = conn.execute("SELECT id, username, full_name, email FROM users WHERE LOWER(email) = ?", (email,)).fetchone()
            if not row:
                conn.execute(
                    "INSERT INTO users (username, full_name, email, password_hash) VALUES (?, ?, ?, ?)",
                    (username, full_name, email, "GOOGLE_OAUTH_USER"),
                )
                row = conn.execute("SELECT id, username, full_name, email FROM users WHERE LOWER(email) = ?", (email,)).fetchone()

            sess_token = str(uuid.uuid4())
            conn.execute("INSERT INTO sessions (token, user_id) VALUES (?, ?)", (sess_token, row[0]))

        st.session_state.current_user = {"id": row[0], "username": row[1], "full_name": row[2], "email": row[3]}
        st.session_state.allow_session_restore = True
        st.query_params.clear()
        st.query_params["session"] = sess_token
        st.rerun()
    except Exception as e:
        st.error(f"Google Login Error: {e}")

def render_google_login_widget():
    load_local_env()
    redirect_uri = os.environ.get("GOOGLE_REDIRECT_URI", "http://localhost:8501").strip()
    auth_url = get_google_auth_url(redirect_uri)

    if auth_url:
        st.link_button("?? Continue with Google (Gmail)", auth_url, use_container_width=True)
    else:
        st.info("Add your Google OAuth Client ID & Secret below to enable 1-click Gmail login.")

    