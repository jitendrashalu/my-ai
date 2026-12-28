import os
import json
import uuid
import hashlib
import sqlite3
from datetime import datetime, timezone
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE_DIR, "user_credentials"), exist_ok=True)
CHAT_DB = os.path.join(BASE_DIR, "user_credentials", "chats.db")


def _get_conn():
    conn = sqlite3.connect(CHAT_DB, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA cache_size=-64000;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    return conn


@st.cache_resource
def init_chat_db():
    with _get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL,
                messages_json TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_conv_user_updated
                ON conversations(user_id, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_msg_user_id
                ON chat_messages(user_id, id DESC);
            CREATE INDEX IF NOT EXISTS idx_msg_conv_id
                ON chat_messages(conversation_id);
        """)
    return True


def _active_uid() -> str:
    user = st.session_state.get("current_user")
    if user and "id" in user:
        return str(user["id"])
    return st.session_state.setdefault("guest_session_uid", f"guest_{uuid.uuid4().hex[:12]}")


@st.cache_data(ttl=60, show_spinner=False)
def _fetch_sidebar_list(uid: str):
    with _get_conn() as conn:
        return conn.execute(
            "SELECT id, title, updated_at FROM conversations WHERE user_id = ? ORDER BY updated_at DESC LIMIT 50",
            (uid,),
        ).fetchall()


@st.cache_data(ttl=60, show_spinner=False)
def _search_conversations(uid: str, q_low: str):
    like_pat = f"%{q_low}%"
    with _get_conn() as conn:
        return conn.execute(
            "SELECT id, title, updated_at FROM conversations WHERE user_id = ? AND (LOWER(title) LIKE ? OR LOWER(messages_json) LIKE ?) ORDER BY updated_at DESC LIMIT 50",
            (uid, like_pat, like_pat),
        ).fetchall()


def _load_single_chat(cid: str):
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT messages_json FROM conversations WHERE id = ? LIMIT 1",
            (cid,),
        ).fetchone()
    return json.loads(row[0]) if row else []


def save_current_chat():
    init_chat_db()
    msgs = st.session_state.get("messages", [])
    if not msgs:
        return
    uid = _active_uid()
    cid = st.session_state.setdefault("active_chat_id", str(uuid.uuid4()))
    clean_msgs = [
        {"role": m.get("role", "user"), "content": str(m.get("content", ""))}
        for m in msgs
        if m.get("content")
    ]
    if not clean_msgs:
        return

    serialized = json.dumps(clean_msgs)
    digest = hashlib.sha256(f"{uid}:{cid}:{serialized}".encode("utf-8")).hexdigest()
    if st.session_state.get("_last_saved_chat_hash") == digest:
        return

    first_user = next((m["content"] for m in clean_msgs if m["role"] == "user"), "New Chat")
    clean_title = " ".join(first_user.split())[:60] or "New Chat"

    with _get_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO conversations (id, user_id, title, messages_json, updated_at) VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)",
            (cid, uid, clean_title, serialized),
        )
        conn.execute("DELETE FROM chat_messages WHERE conversation_id = ?", (cid,))
        conn.executemany(
            "INSERT INTO chat_messages (conversation_id, user_id, role, content) VALUES (?, ?, ?, ?)",
            [(cid, uid, m["role"], m["content"]) for m in clean_msgs],
        )

    st.session_state["_last_saved_chat_hash"] = digest
    _fetch_sidebar_list.clear()
    _search_conversations.clear()


def build_memory_context(current_query: str) -> str:
    """Combines active-chat history and relevant past-chat facts so the AI understands context everywhere."""
    init_chat_db()
    uid = _active_uid()
    cid = st.session_state.get("active_chat_id", "")
    msgs = st.session_state.get("messages", [])

    is_plant_q = any(w in current_query.lower() for w in ("plant", "leaf", "leaves", "tomato", "crop", "disease", "blight", "fungus", "pathology"))
    recent_turns = []
    for m in msgs[-7:-1]:
        c_str = str(m.get("content", ""))
        if not is_plant_q and "Plant Pathology Report" in c_str:
            continue
        role_label = "User" if m.get("role") == "user" else "Assistant"
        recent_turns.append(f"{role_label}: {c_str[:450]}")

    keywords = [w.lower() for w in current_query.split() if len(w) > 3][:5]
    past_snippets = []
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT role, content FROM chat_messages WHERE user_id = ? AND conversation_id != ? ORDER BY id DESC LIMIT 40",
            (uid, cid),
        ).fetchall()
    for role, content in rows:
        low = content.lower()
        if not is_plant_q and "plant pathology report" in low:
            continue
        if any(k in low for k in keywords):
            tag = "Past User Note" if role == "user" else "Past AI Reply"
            past_snippets.append(f"- [{tag}]: {content[:220]}")
        if len(past_snippets) >= 4:
            break

    blocks = []
    if past_snippets:
        blocks.append("### Cross-Chat Memory (Facts & Context From Earlier Chats):\n" + "\n".join(past_snippets))
    if recent_turns:
        blocks.append("### Current Conversation History:\n" + "\n".join(recent_turns))
    return "\n\n".join(blocks)


def _date_group(ts_str: str) -> str:
    try:
        dt = datetime.strptime(ts_str[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        days = (datetime.now(timezone.utc).date() - dt.date()).days
        if days <= 0:
            return "Today"
        if days == 1:
            return "Yesterday"
        if days <= 7:
            return "Previous 7 Days"
        return "Older"
    except Exception:
        return "Recent"


def render_left_sidebar():
    init_chat_db()
    uid = _active_uid()
    user = st.session_state.get("current_user")

    if user and not st.session_state.get("old_user_loaded"):
        with _get_conn() as conn:
            last_row = conn.execute(
                "SELECT id, messages_json FROM conversations WHERE user_id = ? ORDER BY updated_at DESC LIMIT 1",
                (uid,),
            ).fetchone()
        if last_row:
            st.session_state.active_chat_id = last_row[0]
            st.session_state.current_session_id = last_row[0]
            st.session_state.messages = json.loads(last_row[1])
            st.session_state["_last_saved_chat_hash"] = hashlib.sha256(
                f"{uid}:{last_row[0]}:{last_row[1]}".encode("utf-8")
            ).hexdigest()
        st.session_state.old_user_loaded = True
    elif not user:
        st.session_state.old_user_loaded = False

    save_current_chat()

    with st.sidebar:
        st.markdown(
            '<style>[data-testid="stSidebar"] { background: rgba(7, 10, 24, 0.95) !important; border-right: 1px solid rgba(56, 189, 248, 0.16) !important; } .sb-group-hdr { font-size: 11px; font-weight: 700; letter-spacing: 0.7px; color: #64748b; text-transform: uppercase; margin: 14px 4px 6px 4px; }</style>',
            unsafe_allow_html=True,
        )
        if st.button("＋  New Chat", key="gpt_new_chat", use_container_width=True, type="primary"):
            save_current_chat()
            st.session_state.active_chat_id = str(uuid.uuid4())
            st.session_state.current_session_id = st.session_state.active_chat_id
            st.session_state.messages = []
            st.session_state["_last_saved_chat_hash"] = ""
            st.rerun()

        search_q = st.text_input(
            "Search chats",
            placeholder="🔍 Search history...",
            label_visibility="collapsed",
            key="sb_hist_search",
        )

        if search_q.strip():
            rows = _search_conversations(uid, search_q.strip().lower())
        else:
            rows = _fetch_sidebar_list(uid)

        active_id = st.session_state.get("active_chat_id", "")
        last_grp = None

        for cid, title, updated_at in rows:
            grp = _date_group(str(updated_at))
            if grp != last_grp:
                st.markdown(f'<div class="sb-group-hdr">{grp}</div>', unsafe_allow_html=True)
                last_grp = grp

            c1, c2 = st.columns([0.84, 0.16])
            btn_type = "secondary" if cid != active_id else "primary"
            if c1.button(title or "New Chat", key=f"sel_{cid}", use_container_width=True, type=btn_type):
                save_current_chat()
                loaded_msgs = _load_single_chat(cid)
                st.session_state.active_chat_id = cid
                st.session_state.current_session_id = cid
                st.session_state.messages = loaded_msgs
                st.session_state["_last_saved_chat_hash"] = hashlib.sha256(
                    f"{uid}:{cid}:{json.dumps(loaded_msgs)}".encode("utf-8")
                ).hexdigest()
                st.rerun()

            if c2.button("✕", key=f"del_{cid}", help="Delete chat"):
                with _get_conn() as conn:
                    conn.execute("DELETE FROM conversations WHERE id = ?", (cid,))
                    conn.execute("DELETE FROM chat_messages WHERE conversation_id = ?", (cid,))
                _fetch_sidebar_list.clear()
                _search_conversations.clear()
                if cid == active_id:
                    st.session_state.active_chat_id = str(uuid.uuid4())
                    st.session_state.messages = []
                    st.session_state["_last_saved_chat_hash"] = ""
                st.rerun()