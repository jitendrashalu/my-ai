import sqlite3
import hashlib
import secrets
import streamlit as st

DB_PATH = "users.db"

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()

def register_user(username: str, full_name: str, email: str, password: str) -> tuple[bool, str]:
    init_db()
    username = username.strip().lower()
    email = email.strip().lower()
    full_name = full_name.strip()
    if not username or not email or not password or not full_name:
        return False, "All fields are required."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)
    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO users (username, full_name, email, password_hash, salt) VALUES (?, ?, ?, ?, ?)",
                (username, full_name, email, pw_hash, salt),
            )
        return True, "Account saved! Switch to Log In."
    except sqlite3.IntegrityError:
        return False, "Username or email already exists."

def authenticate_user(login_id: str, password: str) -> dict | None:
    init_db()
    login_id = login_id.strip().lower()
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT id, username, full_name, email, password_hash, salt FROM users WHERE username = ? OR email = ?",
            (login_id, login_id),
        ).fetchone()
    if not row:
        return None
    uid, username, full_name, email, stored_hash, salt = row
    if secrets.compare_digest(_hash_password(password, salt), stored_hash):
        return {"id": uid, "username": username, "full_name": full_name, "email": email}
    return None

def render_sidebar_auth():
    """Renders a ChatGPT-style account pill pinned at the bottom-left of the sidebar."""
    init_db()
    if "current_user" not in st.session_state:
        st.session_state.current_user = None

    with st.sidebar:
        st.markdown("""
        <style>
        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            display: flex;
            flex-direction: column;
            min-height: 92vh;
        }
        .sidebar-bottom-spacer { flex: 1 1 auto; }
        .gpt-user-pill {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 8px 10px;
            border-radius: 12px;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.12);
            margin-bottom: 6px;
        }
        .gpt-avatar {
            width: 32px;
            height: 32px;
            border-radius: 50%;
            background: linear-gradient(135deg, #7042f8, #00d2ff);
            color: #fff;
            font-weight: 700;
            font-size: 13px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .gpt-user-meta { line-height: 1.2; overflow: hidden; }
        .gpt-user-name { font-size: 13px; font-weight: 600; color: #fff; white-space: nowrap; text-overflow: ellipsis; overflow: hidden; }
        .gpt-user-sub { font-size: 11px; color: rgba(255,255,255,0.6); white-space: nowrap; text-overflow: ellipsis; overflow: hidden; }
        </style>
        <div class="sidebar-bottom-spacer"></div>
        """, unsafe_allow_html=True)

        user = st.session_state.current_user
        if user:
            initials = "".join(p[0].upper() for p in user["full_name"].split()[:2]) or "U"
            st.markdown(f"""
            <div class="gpt-user-pill">
                <div class="gpt-avatar">{initials}</div>
                <div class="gpt-user-meta">
                    <div class="gpt-user-name">{user['full_name']}</div>
                    <div class="gpt-user-sub">@{user['username']}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Log out", key="sidebar_logout_btn", use_container_width=True):
                st.session_state.current_user = None
                st.rerun()
        else:
            with st.popover("👤 Log in / Sign up", use_container_width=True):
                tab_in, tab_up = st.tabs(["Log In", "Sign Up"])
                with tab_in:
                    with st.form("sb_login_form", clear_on_submit=False):
                        login_id = st.text_input("Username or Email", key="sb_login_id")
                        pw = st.text_input("Password", type="password", key="sb_login_pw")
                        if st.form_submit_button("Log In", use_container_width=True):
                            found = authenticate_user(login_id, pw)
                            if found:
                                st.session_state.current_user = found
                                st.rerun()
                            else:
                                st.error("Invalid credentials.")
                with tab_up:
                    with st.form("sb_signup_form", clear_on_submit=True):
                        fn = st.text_input("Full Name", key="sb_fn")
                        un = st.text_input("Username", key="sb_un")
                        em = st.text_input("Email", key="sb_em")
                        npw = st.text_input("Password (6+ chars)", type="password", key="sb_npw")
                        if st.form_submit_button("Save & Create Account", use_container_width=True):
                            ok, msg = register_user(un, fn, em, npw)
                            if ok:
                                st.success(msg)
                            else:
                                st.error(msg)

    return st.session_state.current_user
