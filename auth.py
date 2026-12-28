import uuid, os, re, json, sqlite3, secrets, urllib.parse, urllib.request, urllib.error
import streamlit as st

def _get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip().strip('"').strip("'")
    except Exception:
        pass
    return os.getenv(key, default).strip().strip('"').strip("'")

import streamlit as _st
try:
    for _k, _v in _st.secrets.items():
        if isinstance(_v, str):
            os.environ[_k] = _v.strip()
except Exception:
    pass


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")

def _load_env_file():
    if os.path.exists(ENV_PATH):
        with open(ENV_PATH, "r", encoding="utf-8-sig", errors="ignore") as _ef:
            for _line in _ef:
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _k, _v = _line.split("=", 1)
                    clean_key = _k.strip().lstrip("\ufeff")
                    clean_val = _v.strip().strip('"').strip("'")
                    os.environ[clean_key] = clean_val

_load_env_file()

os.makedirs(os.path.join(BASE_DIR, "user_credentials"), exist_ok=True)
DB_PATH = os.path.join(BASE_DIR, "user_credentials", "users.db")

def _get_redirect_uri() -> str:
    exp = _get_secret("GOOGLE_REDIRECT_URI") or _get_secret("REDIRECT_URI")
    if exp: return exp.strip().rstrip("/")
    try:
        host = st.context.headers.get("Host", "").strip()
        proto = st.context.headers.get("X-Forwarded-Proto", "").strip()
        if host:
            if not proto:
                proto = "http" if host.startswith(("localhost", "127.0.0.1")) else "https"
            return f"{proto}://{host}"
    except Exception:
        pass
    return os.getenv("REDIRECT_URI", "http://localhost:8501").strip().rstrip("/")

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, full_name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, salt TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
        conn.execute("CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL)")

def _save_session(user: dict):
    token = secrets.token_urlsafe(32)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("INSERT INTO sessions (token, user_id) VALUES (?, ?)", (token, user["id"]))
    st.session_state.current_user = user
    st.session_state.old_user_loaded = False
    st.query_params.clear()
    st.query_params["session"] = token

def _google_auth_url() -> str:
    _load_env_file()
    cid = _get_secret("GOOGLE_CLIENT_ID").strip()
    if not cid or "PASTE_" in cid:
        return ""
    params = {
        "client_id": cid,
        "redirect_uri": _get_redirect_uri(),
        "response_type": "code",
        "scope": "openid email profile",
        "access_type": "offline",
        "prompt": "select_account",
    }
    base_url = f"https://accounts{chr(46)}google{chr(46)}com/o/oauth2/v2/auth"
    return base_url + "?" + urllib.parse.urlencode(params)

def _handle_google_callback():
    code_param = st.query_params.get("code")
    if not code_param or st.session_state.get("current_user"):
        return
    _load_env_file()
    cid = _get_secret("GOOGLE_CLIENT_ID").strip()
    csec = _get_secret("GOOGLE_CLIENT_SECRET").strip()
    if not cid or not csec:
        st.error("Missing GOOGLE_CLIENT_ID or GOOGLE_CLIENT_SECRET in .env!")
        return
    try:
        token_url = f"https://oauth2{chr(46)}googleapis{chr(46)}com/token"
        token_data = urllib.parse.urlencode({
            "code": code_param,
            "client_id": cid,
            "client_secret": csec,
            "redirect_uri": _get_redirect_uri(),
            "grant_type": "authorization_code",
        }).encode("utf-8")
        req = urllib.request.Request(token_url, data=token_data, method="POST")
        with urllib.request.urlopen(req, timeout=15) as resp:
            tokens = json.loads(resp.read().decode("utf-8"))

        userinfo_url = f"https://www{chr(46)}googleapis{chr(46)}com/oauth2/v2/userinfo"
        userinfo_req = urllib.request.Request(userinfo_url, headers={"Authorization": f"Bearer {tokens['access_token']}"})
        with urllib.request.urlopen(userinfo_req, timeout=15) as uresp:
            guser = json.loads(uresp.read().decode("utf-8"))

        email = guser.get("email", "").strip().lower()
        name = guser.get("name", email.split("@")[0]).strip()
        if email:
            with sqlite3.connect(DB_PATH) as conn:
                row = conn.execute("SELECT id, username, full_name, email FROM users WHERE email=?", (email,)).fetchone()
                if not row:
                    base_u = re.sub(r"[^a-zA-Z0-9_]", "", email.split("@")[0]) or "user"
                    u_name = f"{base_u}_{secrets.token_hex(2)}"
                    conn.execute("INSERT INTO users (username, full_name, email, password_hash, salt) VALUES (?, ?, ?, ?, ?)", (u_name, name, email, "GOOGLE_OAUTH_VERIFIED", "GOOGLE_OAUTH"))
                    row = conn.execute("SELECT id, username, full_name, email FROM users WHERE email=?", (email,)).fetchone()
            _save_session({"id": row[0], "username": row[1], "full_name": row[2], "email": row[3]})
            st.rerun()
    except Exception as e:
        detail = e.read().decode("utf-8", errors="ignore") if isinstance(e, urllib.error.HTTPError) else str(e)
        st.query_params.clear()
        st.error(f"Google Sign-In Error: {detail}")

def init_auth_session():
    init_db()
    if "guest_session_uid" not in st.session_state:
        st.session_state.guest_session_uid = f"guest_{uuid.uuid4().hex[:12]}"
    if "current_user" not in st.session_state:
        st.session_state.current_user = None
        st.session_state.allow_session_restore = False
        st.session_state.messages = []
        st.session_state.active_chat_id = str(uuid.uuid4())
    _handle_google_callback()
    if not st.session_state.current_user and st.query_params.get("session"):
        with sqlite3.connect(DB_PATH) as conn:
            row = conn.execute("SELECT u.id, u.username, u.full_name, u.email FROM sessions s JOIN users u ON s.user_id=u.id WHERE s.token=?", (st.query_params["session"],)).fetchone()
        if row:
            st.session_state.allow_session_restore = True
            st.session_state.current_user = {"id": row[0], "username": row[1], "full_name": row[2], "email": row[3]}
    return st.session_state.current_user

@st.dialog("Account", width="small")
def _open_auth_modal():
    google_icon = f"https://www{chr(46)}gstatic{chr(46)}com/firebasejs/ui/2.0.0/images/auth/google.svg"
    st.markdown('<div style="text-align:center;padding:6px 0 16px 0;"><h3 style="margin:0;font-size:22px;font-weight:800;color:#ffffff;">Welcome to MY AI</h3><p style="margin:6px 0 0 0;font-size:13px;color:#94a3b8;">Sign in directly with your Google account</p></div>', unsafe_allow_html=True)
    g_url = _google_auth_url()
    if g_url:
        st.markdown(f'<a href="{g_url}" target="_top" style="display:flex;align-items:center;justify-content:center;gap:12px;width:100%;padding:12px 18px;border-radius:12px;background:#ffffff;color:#1f2937;font-weight:700;font-size:15px;text-decoration:none;border:1px solid #d1d5db;margin:8px 0 12px 0;"><img src="{google_icon}" width="20" height="20"/><span>Continue with Google</span></a>', unsafe_allow_html=True)
    else:
        st.warning("Add GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET to your .env file.")

def render_sidebar_auth():
    init_auth_session()
    call_idx = st.session_state.get("_sb_auth_render_count", 0) + 1
    st.session_state._sb_auth_render_count = call_idx
    with st.sidebar:
        st.markdown('<style>[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { display: flex !important; flex-direction: column !important; min-height: calc(100vh - 3.5rem) !important; padding-bottom: 12px !important; } [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div:first-child { display: flex !important; flex-direction: column !important; flex: 1 1 auto !important; } .sb-bottom-anchor { margin-top: auto !important; padding-top: 14px !important; border-top: 1px solid rgba(148, 163, 184, 0.14) !important; }</style><div class="sb-bottom-anchor"></div>', unsafe_allow_html=True)
        user = st.session_state.current_user
        if user:
            initials = "".join([p[0].upper() for p in user["full_name"].split()[:2]]) or "AI"
            st.markdown(f'<div style="display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:12px;background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);margin-bottom:8px;"><div style="width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#38bdf8,#6366f1);color:#fff;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0;">{initials}</div><div style="overflow:hidden;"><div style="font-weight:600;font-size:13.5px;color:#f8fafc;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{user["full_name"]}</div><div style="font-size:11px;color:#94a3b8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{user["email"]}</div></div></div>', unsafe_allow_html=True)
            if st.button("Sign Out", key=f"sb_out_{call_idx}", use_container_width=True):
                with sqlite3.connect(DB_PATH) as conn:
                    conn.execute("DELETE FROM sessions WHERE token=?", (st.query_params.get("session", ""),))
                st.session_state.current_user = None
                st.session_state.allow_session_restore = False
                st.session_state.old_user_loaded = False
                st.session_state.guest_session_uid = f"guest_{uuid.uuid4().hex[:12]}"
                st.session_state.messages = []
                st.session_state.active_chat_id = str(uuid.uuid4())
                st.query_params.clear()
                st.rerun()
        else:
            if st.button("👤 Account", key=f"sb_in_{call_idx}", use_container_width=True):
                _open_auth_modal()
    st.session_state._sb_auth_render_count = 0
    return st.session_state.current_user
