import os, sqlite3
from datetime import date

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "user_credentials", "rbac.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

ROLE_PERMISSIONS = {
    "guest": {"daily_limit": 15, "video": False, "frontier": False, "agents": True, "admin_panel": False},
    "member": {"daily_limit": 60, "video": True, "frontier": True, "agents": True, "admin_panel": False},
    "pro": {"daily_limit": 250, "video": True, "frontier": True, "agents": True, "admin_panel": False},
    "admin": {"daily_limit": 99999, "video": True, "frontier": True, "agents": True, "admin_panel": True},
}

def _conn():
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.execute("PRAGMA journal_mode=WAL;")
    c.execute("CREATE TABLE IF NOT EXISTS user_roles (email TEXT PRIMARY KEY, role TEXT NOT NULL DEFAULT 'member', updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
    c.execute("CREATE TABLE IF NOT EXISTS usage_quota (subject TEXT NOT NULL, day TEXT NOT NULL, count INTEGER DEFAULT 0, PRIMARY KEY (subject, day))")
    return c

def _admin_emails() -> set[str]:
    raw = os.getenv("ADMIN_EMAILS", "")
    try:
        import streamlit as st
        raw = raw or str(st.secrets.get("ADMIN_EMAILS", ""))
    except Exception:
        pass
    return {e.strip().lower() for e in raw.split(",") if e.strip()}

def get_user_role(user: dict | None) -> str:
    if not user or not user.get("email"):
        return "guest"
    email = str(user["email"]).strip().lower()
    with _conn() as c:
        cnt = c.execute("SELECT COUNT(*) FROM user_roles").fetchone()[0]
        row = c.execute("SELECT role FROM user_roles WHERE email=?", (email,)).fetchone()
        if row:
            if email in _admin_emails() and row[0] != "admin":
                c.execute("UPDATE user_roles SET role='admin' WHERE email=?", (email,))
                return "admin"
            return row[0]
        default_role = "admin" if (cnt == 0 or email in _admin_emails()) else "member"
        c.execute("INSERT INTO user_roles (email, role) VALUES (?, ?)", (email, default_role))
        return default_role

def set_user_role(email: str, new_role: str) -> None:
    if new_role not in ROLE_PERMISSIONS: return
    with _conn() as c:
        c.execute("INSERT INTO user_roles (email, role) VALUES (?, ?) ON CONFLICT(email) DO UPDATE SET role=excluded.role, updated_at=CURRENT_TIMESTAMP", (email.strip().lower(), new_role))

def check_rbac_access(user: dict | None, action: str = "chat", subject_id: str = "anon") -> tuple[bool, str, str]:
    role = get_user_role(user)
    perms = ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["guest"])
    if action == "video" and not perms["video"]:
        return False, role, "RBAC Policy: Video generation requires Google OAuth sign-in (Member/Pro/Admin role)."
    if action == "frontier" and not perms["frontier"]:
        return False, role, "RBAC Policy: Frontier models (Nemotron-3 / Qwen / Mistral-5) require Google OAuth sign-in."
    subj = str(user.get("email")).lower() if (user and user.get("email")) else subject_id
    today = date.today().isoformat()
    with _conn() as c:
        row = c.execute("SELECT count FROM usage_quota WHERE subject=? AND day=?", (subj, today)).fetchone()
        used = row[0] if row else 0
        if used >= perms["daily_limit"]:
            return False, role, f"RBAC Daily Quota ({perms["daily_limit"]} requests) reached for role [{role.upper()}]. Sign in with Google or upgrade role."
        c.execute("INSERT INTO usage_quota (subject, day, count) VALUES (?, ?, 1) ON CONFLICT(subject, day) DO UPDATE SET count = count + 1", (subj, today))
    return True, role, "OK"
