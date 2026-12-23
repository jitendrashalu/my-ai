import sqlite3, hashlib, secrets
import streamlit as st

DB_PATH = "users.db"

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, full_name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, salt TEXT NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL)")

def _hash(pw, salt):
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 120_000).hex()

def register_user(u, fn, em, pw):
    init_db()
    u, em, fn = u.strip().lower(), em.strip().lower(), fn.strip()
    if not (u and em and pw and fn) or len(pw) < 6:
        return False, "Fill all fields (password 6+ chars).", None
    salt = secrets.token_hex(16)
    try:
        with sqlite3.connect(DB_PATH) as conn:
            uid = conn.execute("INSERT INTO users (username, full_name, email, password_hash, salt) VALUES (?,?,?,?,?)", (u, fn, em, _hash(pw, salt), salt)).lastrowid
        return True, "Account created!", {"id": uid, "username": u, "full_name": fn, "email": em}
    except sqlite3.IntegrityError:
        return False, "Username or email already exists.", None

def authenticate_user(login_id, pw):
    init_db()
    lid = login_id.strip().lower()
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT id, username, full_name, email, password_hash, salt FROM users WHERE username=? OR email=?", (lid, lid)).fetchone()
    if row and secrets.compare_digest(_hash(pw, row[5]), row[4]):
        return {"id": row[0], "username": row[1], "full_name": row[2], "email": row[3]}
    return None

def _save_session(user):
    tok = secrets.token_urlsafe(32)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("INSERT INTO sessions VALUES (?,?)", (tok, user["id"]))
    st.session_state.current_user = user
    st.query_params["session"] = tok
    st.rerun()

MODAL_CSS = """<style>
div[data-testid="stDialog"] > div {
background: radial-gradient(circle at top right, rgba(56, 189, 248, 0.14), transparent 55%),
radial-gradient(circle at bottom left, rgba(129, 140, 248, 0.14), transparent 55%),
rgba(7, 11, 25, 0.96) !important;
border: 1px solid rgba(56, 189, 248, 0.38) !important;
border-radius: 26px !important;
box-shadow: 0 30px 80px rgba(0, 0, 0, 0.9), 0 0 45px rgba(56, 189, 248, 0.18) !important;
backdrop-filter: blur(28px) !important;
padding: 12px 18px 22px 18px !important;
animation: modalPop 0.28s cubic-bezier(0.16, 1, 0.3, 1);
}
@keyframes modalPop {
from { opacity: 0; transform: scale(0.94) translateY(10px); }
to { opacity: 1; transform: scale(1) translateY(0); }
}
div[data-testid="stDialog"] input {
background: rgba(15, 23, 42, 0.78) !important;
border: 1px solid rgba(148, 163, 184, 0.22) !important;
border-radius: 12px !important;
color: #f8fafc !important;
transition: all 0.2s ease !important;
}
div[data-testid="stDialog"] input:focus {
border-color: #38bdf8 !important;
box-shadow: 0 0 18px rgba(56, 189, 248, 0.3) !important;
}
div[data-testid="stDialog"] button[kind="primaryFormSubmit"] {
background: linear-gradient(135deg, #0ea5e9, #6366f1) !important;
border: none !important;
border-radius: 12px !important;
font-weight: 700 !important;
letter-spacing: 0.3px !important;
box-shadow: 0 8px 24px rgba(14, 165, 233, 0.38) !important;
transition: transform 0.18s ease, box-shadow 0.2s ease !important;
}
div[data-testid="stDialog"] button[kind="primaryFormSubmit"]:hover {
transform: translateY(-2px) !important;
box-shadow: 0 12px 30px rgba(99, 102, 241, 0.52) !important;
}
</style>"""

MODAL_HEADER = """<div style="text-align:center;padding:4px 0 14px 0;">
<div style="display:inline-flex;align-items:center;gap:6px;padding:4px 12px;border-radius:999px;background:rgba(56,189,248,0.12);border:1px solid rgba(56,189,248,0.3);color:#38bdf8;font-size:11px;font-weight:700;letter-spacing:0.8px;margin-bottom:8px;">
<span>⚡ NEURAL ID</span>
</div>
<h2 style="margin:0;font-size:24px;font-weight:800;background:linear-gradient(90deg,#ffffff,#7dd3fc,#c4b5fd);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Welcome to MY AI</h2>
<p style="margin:5px 0 0 0;font-size:12.5px;color:#94a3b8;">Sign in to unlock persistent memory, synced chats & personal workspace</p>
</div>"""

@st.dialog(" ", width="small")
def _open_auth_modal():
    st.markdown(MODAL_CSS + MODAL_HEADER, unsafe_allow_html=True)
    t1, t2 = st.tabs(["🔑 Sign In", "✨ Create Account"])
    with t1:
        with st.form("m_in", border=False):
            lid = st.text_input("Username or Email", placeholder="you@example.com")
            pw = st.text_input("Password", type="password", placeholder="••••••••")
            if st.form_submit_button("Launch Workspace →", use_container_width=True, type="primary"):
                user = authenticate_user(lid, pw)
                if user:
                    _save_session(user)
                else:
                    st.error("Invalid username/email or password.")
    with t2:
        with st.form("m_up", border=False):
            fn = st.text_input("Full Name", placeholder="Your full name")
            u = st.text_input("Username", placeholder="Unique handle")
            em = st.text_input("Email", placeholder="you@example.com")
            npw = st.text_input("Password (6+ chars)", type="password", placeholder="Create a strong password")
            if st.form_submit_button("Create Lifetime ID ✨", use_container_width=True, type="primary"):
                ok, msg, user = register_user(u, fn, em, npw)
                if ok and user:
                    _save_session(user)
                else:
                    st.error(msg)

def render_sidebar_auth():
    init_db()
    if "current_user" not in st.session_state:
        st.session_state.current_user = None
    if not st.session_state.current_user and st.query_params.get("session"):
        with sqlite3.connect(DB_PATH) as conn:
            row = conn.execute("SELECT u.id, u.username, u.full_name, u.email FROM sessions s JOIN users u ON s.user_id=u.id WHERE s.token=?", (st.query_params["session"],)).fetchone()
        if row:
            st.session_state.current_user = {"id": row[0], "username": row[1], "full_name": row[2], "email": row[3]}
    with st.sidebar:
        st.markdown('''<style>
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    display: flex !important;
    flex-direction: column !important;
    min-height: calc(100vh - 3.5rem) !important;
    padding-bottom: 12px !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div:first-child {
    display: flex !important;
    flex-direction: column !important;
    flex: 1 1 auto !important;
}
.sb-bottom-anchor {
    margin-top: auto !important;
    padding-top: 14px !important;
    border-top: 1px solid rgba(148, 163, 184, 0.14) !important;
}
[data-testid="stSidebar"] button[kind="secondary"] {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.65)) !important;
    border: 1px solid rgba(56, 189, 248, 0.35) !important;
    border-radius: 14px !important;
    color: #f8fafc !important;
    font-weight: 600 !important;
    padding: 10px 14px !important;
    box-shadow: 0 6px 18px rgba(2, 6, 23, 0.5) !important;
    transition: all 0.2s ease !important;
}
[data-testid="stSidebar"] button[kind="secondary"]:hover {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 20px rgba(56, 189, 248, 0.28) !important;
    transform: translateY(-1px);
}
</style><div class="sb-bottom-anchor"></div>''', unsafe_allow_html=True)
        user = st.session_state.current_user
        if user:
            ini = "".join(p[0].upper() for p in user["full_name"].split()[:2]) or "AI"
            card = f'<div style="display:flex;align-items:center;gap:11px;padding:10px 12px;border-radius:16px;background:linear-gradient(135deg,rgba(15,23,42,0.9),rgba(30,41,59,0.6));border:1px solid rgba(56,189,248,0.35);box-shadow:0 8px 24px rgba(2,6,23,0.6);margin-bottom:8px;"><div style="position:relative;width:36px;height:36px;border-radius:50%;background:linear-gradient(135deg,#38bdf8,#818cf8);color:#040711;font-weight:800;display:flex;align-items:center;justify-content:center;box-shadow:0 0 14px rgba(56,189,248,0.45);">{ini}<span style="position:absolute;bottom:0;right:0;width:9px;height:9px;border-radius:50%;background:#22c55e;border:2px solid #080e21;"></span></div><div style="overflow:hidden;"><div style="font-size:13.5px;font-weight:600;color:#f8fafc;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{user["full_name"]}</div><div style="font-size:11px;color:#38bdf8;">@{user["username"]} • Neural Sync</div></div></div>'
            st.markdown(card, unsafe_allow_html=True)
            if st.button("Sign Out", key="sb_out", use_container_width=True):
                with sqlite3.connect(DB_PATH) as conn:
                    conn.execute("DELETE FROM sessions WHERE token=?", (st.query_params.get("session", ""),))
                if "session" in st.query_params:
                    del st.query_params["session"]
                st.session_state.current_user = None
                st.rerun()
        else:
            if st.button("⚡ Neural ID • Sign In", key="sb_in", use_container_width=True):
                _open_auth_modal()
    return st.session_state.current_user
