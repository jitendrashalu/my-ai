def _is_image_gen_intent(text: str) -> bool:
    t = str(text or "").lower().strip()
    img_words = ("img", "image", "picture", "photo", "art", "wallpaper", "illustration", "portrait", "drawing")
    act_words = ("generate", "genrate", "grtes", "make", "create", "draw", "render", "show me a", "paint")
    return any(w in t for w in img_words) and (any(a in t for a in act_words) or len(t.split()) <= 4)

def _clean_prompt_preview(p: str) -> str:
    t = str(p or "").strip()
    return t.split("Latest User Message:")[-1].strip() if "Latest User Message:" in t else t

from chunking_tokenizer import hybrid_smart_chunk, count_tokens, hierarchical_parent_child_chunks
from rlhf_engine import render_feedback_bar, get_rlhf_policy_hint, export_dpo_dataset
import os
import re
import io
import sys
import glob
import json
import uuid
import base64
import asyncio
from datetime import datetime, date
import numpy as np
import streamlit as st
from harness import ollama
from pypdf import PdfReader
from harness import AIHarness

INDEX_FILE = "knowledge_base.npz"
HISTORY_FILE = "chat_history.json"
DEFAULT_MODEL = "llama3.2"

st.set_page_config(page_title="My AI", page_icon="🪐", layout="wide", initial_sidebar_state="collapsed")


# Live ChatGPT/Gemini-style Auto-Scroll (mounted before streaming begins)
import streamlit.components.v1 as _components
_components.html(
    """
    <script>
    (function() {
        const win = window.parent;
        const doc = win.document;

        function scrollLatestIntoView(smooth = false) {
            if (win._userScrolledUp) return;
            const msgs = doc.querySelectorAll('[data-testid="stChatMessage"]');
            const lastMsg = msgs.length ? msgs[msgs.length - 1] : null;
            if (lastMsg) {
                lastMsg.scrollIntoView({ behavior: smooth ? 'smooth' : 'auto', block: 'end' });
            }
            const bottomBar = doc.querySelector('[data-testid="stBottom"]');
            if (bottomBar) {
                bottomBar.scrollIntoView({ behavior: 'auto', block: 'end' });
            }
        }

        // Reset lock whenever a new user rerun starts
        win._userScrolledUp = false;
        setTimeout(() => scrollLatestIntoView(true), 50);

        if (!win._liveChatScrollerActive) {
            win._liveChatScrollerActive = true;

            // Pause auto-scroll only when user manually wheels/touches upward
            win.addEventListener('wheel', (e) => {
                if (e.deltaY < 0) win._userScrolledUp = true;
            }, { passive: true, capture: true });

            win.addEventListener('touchmove', () => {
                win._userScrolledUp = true;
            }, { passive: true, capture: true });

            // Continuously track DOM updates while tokens stream in
            const observer = new MutationObserver(() => {
                scrollLatestIntoView(false);
            });
            observer.observe(doc.body, { childList: true, subtree: true, characterData: true });
        }
    })();
    </script>
    """,
    height=0,
)


# Deep Space Black-Hole & Orbital Tech CSS (Inspired by space-portfolio)
st.markdown("""
<style>
    @import url('https://googleapis.com');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    #MainMenu, footer, div[data-testid="stToolbar"], div[data-testid="stStatusWidget"], div[data-testid="stAppDeployButton"], button[kind="header"] {
        visibility: hidden;
        height: 0;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Pitch-Black #030014 Space Starfield & Top Black-Hole Horizon */
    .stApp {
        background-color: #030014 !important;
        background-image: none;
        color: #f8fafc !important;
    }

    .block-container {
        max-width: 1160px;
        padding-top: 1rem;
        padding-bottom: 7rem;
    }

    /* Glassmorphic Top Navbar Pill */
    .nav-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #ffffff;
        padding-top: 0.25rem;
    }
    .nav-planet {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background: #040812;
        box-shadow: 0 0 18px rgba(168, 85, 247, 0.85);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.95rem;
    }

    /* Glowing Black-Hole Event Horizon Arc at Top Center */
    

    /* Sidebar Obsidian Space Theme */
    section
    section[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] div.stButton > button {
        text-align: left !important;
        justify-content: flex-start !important;
        border-radius: 10px !important;
        padding: 0.45rem 0.75rem !important;
        font-size: 0.88rem !important;
        border: 1px solid transparent !important;
        background: transparent !important;
    }
    section[data-testid="stSidebar"] div.stButton > button:hover {
        background: rgba(112, 66, 248, 0.2) !important;
        border-color: rgba(168, 85, 247, 0.4) !important;
    }
    section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #7042f8, #a855f7) !important;
        justify-content: center !important;
        font-weight: 600 !important;
        color: #ffffff !important;
        box-shadow: 0 0 20px rgba(112, 66, 248, 0.5);
    }

    @keyframes fadeSlideUp {
        0% { opacity: 0; transform: translateY(18px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    @keyframes orbitFloat {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-9px); }
    }
    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 22px rgba(112, 66, 248, 0.35), inset 0 0 12px rgba(168, 85, 247, 0.2); }
        50% { box-shadow: 0 0 36px rgba(168, 85, 247, 0.65), inset 0 0 18px rgba(56, 189, 248, 0.35); }
    }

    /* Left Hero Copy ("Providing the best AI experience.") */
    .space-hero-left {
        padding-top: 2.2rem;
        animation: fadeSlideUp 0.65s ease-out forwards;
    }
    .welcome-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 14px;
        border-radius: 999px;
        border: 1px solid rgba(112, 66, 248, 0.55);
        background: rgba(112, 66, 248, 0.14);
        color: #d8b4fe;
        font-size: 0.82rem;
        font-weight: 500;
        margin-bottom: 1.2rem;
        box-shadow: 0 0 18px rgba(112, 66, 248, 0.25);
    }
    .space-title {
        font-size: 3rem;
        font-weight: 800;
        line-height: 1.14;
        letter-spacing: -0.03em;
        color: #ffffff;
        margin-bottom: 1.1rem;
    }
    .space-gradient-word {
        background: linear-gradient(90deg, #a855f7 0%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .space-sub {
        color: #94a3b8;
        font-size: 1.02rem;
        line-height: 1.65;
        max-width: 490px;
        margin-bottom: 1.8rem;
    }

    /* Right Orbital Tech Constellation (JS / AI / Vision / 4K / Voice / Email / RAG tiles) */
    .constellation-grid {
        position: relative;
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 16px;
        padding: 2.2rem 1rem;
        animation: orbitFloat 5s ease-in-out infinite;
    }
    .tech-node {
        background: rgba(12, 7, 38, 0.82);
        border: 1px solid rgba(112, 66, 248, 0.42);
        border-radius: 16px;
        padding: 1.05rem 0.75rem;
        text-align: center;
        backdrop-filter: blur(12px);
        animation: pulseGlow 4s ease-in-out infinite;
        transition: transform 0.25s ease, border-color 0.25s ease;
    }
    .tech-node:hover {
        transform: translateY(-5px) scale(1.04);
        border-color: #38bdf8;
    }
    .tech-node-icon {
        font-size: 1.55rem;
        margin-bottom: 0.35rem;
    }
    .tech-node-label {
        font-size: 0.82rem;
        font-weight: 700;
        color: #e2e8f0;
        letter-spacing: 0.04em;
    }
    .tech-node-sub {
        font-size: 0.7rem;
        color: #94a3b8;
    }

    /* Space Glass Buttons */
    .main div.stButton > button, div[data-testid="stPopover"] > button, a[data-testid="stBaseLinkButton-secondary"] {
        border-radius: 12px !important;
        border: 1px solid rgba(112, 66, 248, 0.48) !important;
        background: linear-gradient(135deg, rgba(18, 11, 54, 0.85), rgba(42, 21, 102, 0.65)) !important;
        color: #f8fafc !important;
        backdrop-filter: blur(12px);
        transition: all 0.25s ease !important;
        font-weight: 600 !important;
    }
    .main div.stButton > button:hover, div[data-testid="stPopover"] > button:hover, a[data-testid="stBaseLinkButton-secondary"]:hover {
        transform: translateY(-2px);
        border-color: #38bdf8 !important;
        box-shadow: 0 0 24px rgba(112, 66, 248, 0.55) !important;
    }

    /* Chat Messages */
    div[data-testid="stChatMessage"] {
        animation: fadeSlideUp 0.35s ease-out forwards;
        background: rgba(11, 7, 36, 0.75) !important;
        border: 1px solid rgba(112, 66, 248, 0.28) !important;
        border-radius: 18px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.85rem;
        color: #f1f5f9 !important;
    }
    div[data-testid="stChatMessage"]:has(div[aria-label="user"]) {
        background: linear-gradient(135deg, rgba(112, 66, 248, 0.32), rgba(56, 189, 248, 0.18)) !important;
        border: 1px solid rgba(168, 85, 247, 0.5) !important;
        margin-left: auto;
        max-width: 80%;
    }

    div[data-testid="stBottom"] {
        background: linear-gradient(to top, #030014 70%, transparent) !important;
    }
    div[data-testid="stChatInput"] {
        border-radius: 18px !important;
        border: 1px solid rgba(112, 66, 248, 0.5) !important;
        background: rgba(10, 6, 32, 0.94) !important;
    }

/* Touch Feedback */
button, [role=button], .tech-node, .stButton > button { -webkit-tap-highlight-color: transparent; touch-action: manipulation; transition: transform 0.12s ease, filter 0.15s ease !important; cursor: pointer; user-select: none; }
button:active, [role=button]:active, .tech-node:active, .stButton > button:active { transform: scale(0.95) !important; filter: brightness(0.92); }
@media (pointer: coarse) { button, .stButton > button { min-height: 44px !important; } }

/* Restore Sidebar Chat History & Align Top Home Button */


[data-testid="stMainBlockContainer"] {
    padding-top: 2.2rem !important;
}
div[data-testid="stHorizontalBlock"]:has(button) {
    align-items: center !important;
}
button[kind="secondary"], .stButton > button {
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    vertical-align: middle !important;
    margin-top: 0 !important;
}

/* Align Top Navbar (Home, Explore, GitHub) & Restore Sidebar */
[data-testid="stSidebar"] {
    display: flex !important;
    visibility: visible !important;
    transform: none !important;
    min-width: 260px !important;
}
[data-testid="collapsedControl"] {
    display: flex !important;
    visibility: visible !important;
}
div[data-testid="stHorizontalBlock"] [data-testid="column"]:has(button) .stButton > button {
    height: 36px !important;
    min-height: 36px !important;
    padding: 0 16px !important;
    border-radius: 999px !important;
    margin-top: 2px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    line-height: 1 !important;
    font-size: 13px !important;
}
</style>
""", unsafe_allow_html=True)

def load_all_chats() -> dict:
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_all_chats(chats: dict):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(chats, f, ensure_ascii=False, indent=2)

def create_new_chat():
    st.session_state.current_chat_id = str(uuid.uuid4())[:8]
    st.session_state.messages = []

def smart_chunk(text, max_chars=800, overlap=150):
    return hybrid_smart_chunk(text, strategy='recursive_token', max_tokens=max(128, max_chars // 4), overlap_tokens=max(16, overlap // 4))

def _legacy_smart_chunk(text, max_chars=800, overlap=150):
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?]) +", text)
    chunks, current = [], ""
    for sentence in sentences:
        if len(current) + len(sentence) <= max_chars:
            current += " " + sentence
        else:
            if current:
                chunks.append(current.strip())
            current = current[-overlap:] + " " + sentence
    if current:
        chunks.append(current.strip())
    return chunks

def build_or_load_index(force_rebuild=False):
    if os.path.exists(INDEX_FILE) and not force_rebuild:
        data = np.load(INDEX_FILE, allow_pickle=True)
        return data["chunks"].tolist(), data["embeddings"]

    chunks = []
    for pdf in glob.glob("*.pdf"):
        reader = PdfReader(pdf)
        for page_num, page in enumerate(reader.pages, start=1):
            for c in smart_chunk(page.extract_text() or ""):
                chunks.append(f"[Source: {pdf} | Page {page_num}] {c}")

    for ext in ("*.txt", "*.md"):
        for filepath in glob.glob(ext):
            if filepath in {"AGENTS.md", "GROK.md", "README.md"}:
                continue
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                for c in smart_chunk(f.read()):
                    chunks.append(f"[Source: {filepath}] {c}")

    if not chunks:
        return [], np.array([])

    embeddings = [ollama.embeddings(model="nomic-embed-text", prompt=chunk)["embedding"] for chunk in chunks]
    embeddings = np.array(embeddings)
    np.savez(INDEX_FILE, chunks=np.array(chunks, dtype=object), embeddings=embeddings)
    return chunks, embeddings

_QUERY_EMB_CACHE = {}

def retrieve_context(query, chunks, embeddings, top_k=5):
    if not chunks or len(embeddings) == 0:
        return []
    q_key = query.strip().lower()
    if q_key in _QUERY_EMB_CACHE:
        q_emb = _QUERY_EMB_CACHE[q_key]
    else:
        q_emb = np.array(ollama.embeddings(model="nomic-embed-text", prompt=query)["embedding"])
        if len(_QUERY_EMB_CACHE) > 256:
            _QUERY_EMB_CACHE.pop(next(iter(_QUERY_EMB_CACHE)))
        _QUERY_EMB_CACHE[q_key] = q_emb
    norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q_emb)
    sims = np.dot(embeddings, q_emb) / np.where(norms == 0, 1e-10, norms)
    top_indices = np.argsort(sims)[::-1][:top_k]
    return [chunks[i] for i in top_indices]

if "chunks" not in st.session_state:
    st.session_state.chunks, st.session_state.embeddings = build_or_load_index()
if "guest_boot_clean" not in st.session_state:
    st.session_state.guest_boot_clean = True
    has_oauth = any(k in st.query_params for k in ("code", "state", "session", "oauth"))
    if not st.session_state.get("current_user") and not has_oauth:
        st.session_state.messages = []
        st.session_state.active_chat_id = str(uuid.uuid4())

from auth import init_auth_session
current_user = init_auth_session()

st.markdown("""<style>
[data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessageAvatarUser"],
[data-testid="chatAvatarIcon-assistant"],
[data-testid="chatAvatarIcon-user"] {
    display: none !important;
}
[data-testid="stChatMessage"] {
    gap: 0 !important;
}
</style>""", unsafe_allow_html=True)

if "all_chats" not in st.session_state:
    st.session_state.all_chats = load_all_chats()
if "current_chat_id" not in st.session_state:
    create_new_chat()
if "active_page" not in st.session_state:
    st.session_state.active_page = "home"
if "fresh_boot_done" not in st.session_state:
    st.session_state.fresh_boot_done = True
    st.session_state.active_page = "home"
    if not st.session_state.get("current_user"):
        st.session_state.messages = []
        st.session_state.active_chat_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Left Sidebar: New Chat + Previous Chats History ---
model_name = DEFAULT_MODEL if 'DEFAULT_MODEL' in globals() else "llama3.2"
vision_model = "qwen2.5vl:3b"
temperature = 0.7
top_k = 5
reasoning_on = True
web_search_on = True
auto_route_on = True
cache_on = True
show_trace = False
voice_on = False
tts_enabled = False
voice_reply_on = False
if False:  # Hidden Settings UI
        with st.expander("⚙️ Settings"):
            model_options = ["llama3.2", "llama3.1:8b", "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF"]
            model_name = st.selectbox("Chat Model", options=model_options, index=0)
            vision_options = ["qwen2.5vl:3b", "llama3.2-vision", "moondream"]
            vision_model = st.selectbox("Vision Model", options=vision_options, index=0)
            top_k = st.slider("Memory depth", 2, 10, 5)
            web_search_on = st.toggle("Real-Time Web Search", value=True)
            voice_reply_on = st.toggle("🎙️ Spoken Voice Replies", value=True)
            reasoning_on = st.toggle("🧠 Deep Reasoning", value=True)
            auto_route_on = st.toggle("🔀 Auto Model Routing", value=True)
            cache_on = st.toggle("⚡ Semantic & Tool Caching", value=True)
            c_stats = AIHarness.get_cache_stats()
            st.caption(f"Cache: {c_stats['hit_rate']} hit rate ({c_stats['hits']} hits / {c_stats['cached_responses']} saved)")
            if st.button("🧹 Clear AI Cache", use_container_width=True):
                AIHarness.clear_caches()
                _QUERY_EMB_CACHE.clear()
                st.toast("AI caches cleared!")
            show_trace = st.toggle("🔍 Show Harness Trace & Eval", value=True)
            st.divider()
            hf_ds = st.text_input("HF Dataset ID", placeholder="e.g. fka/awesome-chatgpt-prompts")
            hf_col = st.text_input("Text Column", value="prompt")
            hf_rows = st.number_input("Rows to stream", min_value=10, max_value=2000, value=100, step=50)
            if st.button("🤗 Stream & Index Dataset", use_container_width=True) and hf_ds:
                h_tmp = AIHarness(model_name=model_name)
                with st.spinner("Streaming from Hugging Face..."):
                    asyncio.run(h_tmp.execute_mcp_tool("ingest_hf_dataset", {"dataset_name": hf_ds.strip(), "text_column": hf_col.strip(), "max_rows": int(hf_rows)}))
                    st.session_state.chunks, st.session_state.embeddings = build_or_load_index(force_rebuild=True)
                st.rerun()
            st.link_button("Open GitHub", "https://" + "github" + ".com/jitendrashalu/my-ai", use_container_width=True)
            if st.button("Sync to GitHub", use_container_width=True):
                h_tmp = AIHarness(model_name=model_name)
                asyncio.run(h_tmp.execute_mcp_tool("github_sync_and_push", {"commit_message": "Apply Space Black-Hole Portfolio Theme"}))
                st.rerun()
    
# --- Top Navigation Bar (Centered Horizontal Row) ---
gh_url = "https://" + "github" + ".com/jitendrashalu/my-ai"
st.markdown("""<style>
div[data-testid="stHorizontalBlock"]:first-of-type {
    justify-content: center !important;
    align-items: center !important;
    margin: 4px auto 14px auto !important;
}
div[data-testid="stHorizontalBlock"]:first-of-type button,
div[data-testid="stHorizontalBlock"]:first-of-type a[data-testid="stBaseLinkButton-secondary"] {
    min-height: 48px !important;
    padding: 10px 16px !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    white-space: nowrap !important;
    border-radius: 12px !important;
    background: rgba(8, 15, 32, 0.88) !important;
    backdrop-filter: blur(14px) !important;
    border: 1.5px solid rgba(56, 189, 248, 0.42) !important;
    color: #f8fafc !important;
    justify-content: center !important;
    text-align: center !important;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.45) !important;
    transition: all 0.2s ease !important;
}
div[data-testid="stHorizontalBlock"]:first-of-type button:hover,
div[data-testid="stHorizontalBlock"]:first-of-type a[data-testid="stBaseLinkButton-secondary"]:hover {
    border-color: #22d3ee !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 22px rgba(34, 211, 238, 0.28) !important;
}
</style>""", unsafe_allow_html=True)

pad_l, nav_exp, nav_sch, nav_flux, nav_ag, nav_gh, pad_r = st.columns([0.05, 1.8, 1.85, 1.85, 1.8, 1.7, 0.95], gap="small")

with nav_exp:
    if st.session_state.active_page != "home":
        if st.button("🏠 Chat", key="top_nav_home", use_container_width=True):
            st.session_state.active_page = "home"
            st.rerun()
    else:
        if st.button("🧭 Explore", key="top_nav_exp", use_container_width=True):
            st.session_state.active_page = "explore"
            st.rerun()

with nav_sch:
    with st.popover("📅 Scheduler", use_container_width=True):
        st.markdown("#### 📅 AI Task & Mail Scheduler")
        top_to = st.text_input("Recipient Email", placeholder="name@example.com", key="top_sch_to")
        top_sub = st.text_input("Subject", placeholder="Meeting Reminder", key="top_sch_sub")
        top_msg = st.text_area("Message", placeholder="Write your message...", height=75, key="top_sch_msg")
        top_mode = st.radio("Timing", ["Send Now", "Schedule Later"], horizontal=True, key="top_sch_mode")
        top_when = "now"
        if top_mode == "Schedule Later":
            tc1, tc2 = st.columns(2)
            with tc1:
                td = st.date_input("Date", value=date.today(), key="top_sch_d")
            with tc2:
                tt = st.time_input("Time", value=datetime.now().time(), key="top_sch_t")
            top_when = f"{td.isoformat()} {tt.strftime('%H:%M')}"
        if st.button("🚀 Schedule / Send", key="top_sch_go", use_container_width=True, type="primary"):
            if top_to.strip() and top_msg.strip():
                h_top = AIHarness(model_name=model_name)
                res_top = asyncio.run(h_top.execute_mcp_tool("schedule_or_send_email", {
                    "to_email": top_to.strip(),
                    "subject": top_sub.strip() or "Message from My AI",
                    "body": top_msg.strip(),
                    "send_time": top_when
                }))
                st.success("Dispatched!")
                st.caption(res_top)
            else:
                st.warning("Enter recipient and message.")

with nav_flux:
    with st.popover("🎨 4K FLUX", use_container_width=True):
        st.markdown("#### 🎨 FLUX.1 4K Studio")
        top_img_p = st.text_input("Describe image", placeholder="e.g. Futuristic city at sunset", key="top_flux_p")
        top_style = st.selectbox("Style", ["Photorealistic 4K", "Cyberpunk Neon", "Cinematic Concept Art", "3D Render"], key="top_flux_sty")
        if st.button("✨ Generate Image", key="top_flux_go", use_container_width=True, type="primary") and top_img_p.strip():
            st.session_state.active_page = "home"
            st.session_state.direct_img_prompt = f"generate image of {top_img_p.strip()}, {top_style}, ultra detailed, 4k resolution"
            st.rerun()

with nav_ag:
    with st.popover("🤖 Agents", use_container_width=True):
        st.markdown("#### 🤖 Autonomous AI Agents")
        from autonomous_agents import (
            run_code_interpreter,
            fetch_youtube_transcript,
            generate_pdf_document,
            synthesize_speech_mp3,
            transcribe_voice_note,
            github_repo_inspector,
        )
        t_code, t_yt, t_pdf, t_voice, t_gh, t_vid = st.tabs(["🐍 Python", "🎬 YouTube", "📄 PDF", "🎙️ Voice", "🐙 Repo/PR", "🎞️ Wan 2.2 Studio"])

        with t_code:
            py_in = st.text_area("Sandboxed Python Code", value="import math" + chr(10) + "print('2^16 =', 2**16)", height=95, key="ag_py_code")
            if st.button("▶ Run Code", key="ag_py_run", use_container_width=True, type="primary"):
                res = run_code_interpreter(py_in)
                if res["stdout"]:
                    st.code(res["stdout"], language="text")
                if res["stderr"]:
                    st.error(res["stderr"])
                if res["chart"]:
                    st.image(res["chart"], use_container_width=True)

        with t_yt:
            yt_url = st.text_input("YouTube URL or Video ID", placeholder="https://youtube.com...", key="ag_yt_url")
            if st.button("📝 Summarize Video", key="ag_yt_go", use_container_width=True, type="primary") and yt_url.strip():
                ok, tr_text = fetch_youtube_transcript(yt_url)
                if ok:
                    st.session_state.active_page = "home"
                    st.session_state.direct_img_prompt = "Summarize this YouTube video transcript with key takeaways and timestamps:" + chr(10)*2 + tr_text[:8000]
                    st.rerun()
                else:
                    st.error(tr_text)

        with t_pdf:
            pdf_title = st.text_input("Document Title", value="MY AI Report", key="ag_pdf_title")
            last_ai = next((m["content"] for m in reversed(st.session_state.get("messages", [])) if m.get("role") == "assistant"), "")
            pdf_body = st.text_area("Content (Auto-fills last AI reply)", value=last_ai, height=90, key="ag_pdf_body")
            if st.button("📥 Build PDF", key="ag_pdf_go", use_container_width=True, type="primary") and pdf_body.strip():
                out_pdf = generate_pdf_document(pdf_title, pdf_body)
                with open(out_pdf, "rb") as pf:
                    st.download_button("Download PDF File", data=pf.read(), file_name=os.path.basename(out_pdf), mime="application/pdf", use_container_width=True)

        with t_voice:
            from parakeet_ctc_asr import transcribe_parakeet_ctc as _pk_asr
            _pk_aud = st.audio_input("NVIDIA Parakeet CTC Fast Voice Input", key="pk_ctc_mic")
            if _pk_aud is not None:
                _pk_txt, _pk_meta = _pk_asr(_pk_aud.getvalue())
                if _pk_txt:
                    st.caption(_pk_meta)
                    st.success(_pk_txt)
                    if st.button("Send Voice to Chat", key="pk_send_btn"):
                        st.session_state.messages.append({"role": "user", "content": _pk_txt})
                        st.rerun()
                else:
                    st.warning(_pk_meta)
            mic_audio = st.audio_input("Record Voice Prompt", key="ag_mic")
            if mic_audio is not None:
                if st.button("🗣️ Send Voice to AI", key="ag_mic_send", use_container_width=True, type="primary"):
                    spoken = transcribe_voice_note(mic_audio.getvalue())
                    st.session_state.active_page = "home"
                    st.session_state.direct_img_prompt = spoken
                    st.rerun()
            last_reply = next((m["content"] for m in reversed(st.session_state.get("messages", [])) if m.get("role") == "assistant"), "")
            if st.button("🔊 Read Last Reply Aloud", key="ag_tts_btn", use_container_width=True) and last_reply:
                ok, mp3_or_err = synthesize_speech_mp3(last_reply)
                if ok:
                    st.audio(mp3_or_err, format="audio/mp3")
                else:
                    st.error(mp3_or_err)

        with t_vid:
            from video_gen_engine import generate_wan22_image_to_video as _wan_i2v
            from vision_nn_engine import analyze_image_neural_net as _vnn_img
            _i2v_up = st.file_uploader("Upload Image for Wan 2.2 I2V & Vision NN", type=["png", "jpg", "jpeg", "webp"], key="wan22_up")
            if _i2v_up is not None:
                _mot = st.text_input("Motion Prompt", value="Smooth cinematic motion, dynamic camera", key="wan22_mot")
                c_a, c_b = st.columns(2)
                if c_a.button("Animate (Wan 2.2 I2V)", key="wan22_go"):
                    _wok, _wout = _wan_i2v(_i2v_up.getvalue(), _mot)
                    if _wok and os.path.exists(_wout):
                        _ = st.image(_wout, use_container_width=True) if _wout.endswith(".webp") else st.video(_wout)
                if c_b.button("Neural Vision Scan", key="vnn_go"):
                    _ir = _vnn_img(_i2v_up.getvalue())
                    st.markdown(_ir["summary"])
                    st.image([_ir["edge_map"], _ir["attn_map"]], caption=["Conv2D Edges", "ViT Attention"], width=220)
        with t_gh:
            repo_in = st.text_input("GitHub Repository", value="jitendrashalu/my-ai", key="ag_gh_repo")
            if st.button("🔍 Inspect Repo & PRs", key="ag_gh_go", use_container_width=True, type="primary"):
                ok, gh_md = github_repo_inspector(repo_in)
                st.markdown(gh_md)

with nav_gh:
    st.link_button("🌐 GitHub", gh_url, use_container_width=True)

st.markdown('', unsafe_allow_html=True)

# --- Page View 1: Explore (Autonomous Email Agent Only) ---
if st.session_state.active_page == "explore":
    st.markdown("## 📧 Autonomous Email Agent")
    st.caption("Configure your sender account and schedule or send emails automatically at an exact date and time.")

    c_cfg, c_send = st.columns(2, gap="large")
    with c_cfg:
        st.markdown("#### 🔐 1. Sender Credentials")
        smtp_email = st.text_input("Your Gmail Address", value=os.getenv("SMTP_EMAIL", ""), placeholder="you@gmail.com")
        smtp_pass = st.text_input("16-Char App Password", type="password", placeholder="xxxx xxxx xxxx xxxx")
        if st.button("💾 Save Credentials", use_container_width=True):
            env_lines = [l for l in (open(".env", "rb").read().replace(b"\x00", b"").decode("utf-8", errors="ignore").splitlines() if os.path.exists(".env") else []) if not l.startswith(("SMTP_EMAIL=", "SMTP_APP_PASSWORD=")) and l.strip()]
            env_lines.append(f"SMTP_EMAIL={smtp_email.strip()}")
            if smtp_pass.strip():
                env_lines.append(f"SMTP_APP_PASSWORD={smtp_pass.strip().replace(' ', '')}")
            with open(".env", "w", encoding="utf-8") as ef:
                ef.write("\n".join(env_lines) + "\n")
            os.environ["SMTP_EMAIL"] = smtp_email.strip()
            if smtp_pass.strip():
                os.environ["SMTP_APP_PASSWORD"] = smtp_pass.strip().replace(" ", "")
            st.success("Credentials saved!")

        st.divider()
        st.markdown("#### ⏳ Scheduled Email Queue")
        h_email = AIHarness(model_name=model_name)
        st.markdown(asyncio.run(h_email.execute_mcp_tool("list_scheduled_emails", {})))

    with c_send:
        st.markdown("#### ✉️ 2. Schedule or Send Email")
        to_addr = st.text_input("Recipient Email", placeholder="recipient@example.com")
        mail_subj = st.text_input("Subject", placeholder="Meeting Reminder")
        mail_body = st.text_area("Message", placeholder="Write your message here...", height=110)

        send_mode = st.radio("Delivery Timing", ["Send Now", "Schedule Date & Time"], horizontal=True)
        sched_str = "now"
        if send_mode == "Schedule Date & Time":
            t_col1, t_col2 = st.columns(2)
            with t_col1:
                pick_date = st.date_input("Date", value=date.today())
            with t_col2:
                pick_time = st.time_input("Time", value=datetime.now().time())
            sched_str = f"{pick_date.isoformat()} {pick_time.strftime('%H:%M')}"

        if st.button("🚀 Schedule / Send Email", use_container_width=True, type="primary"):
            if not to_addr.strip() or not mail_body.strip():
                st.warning("Please enter both recipient email and message.")
            else:
                h_send = AIHarness(model_name=model_name)
                res = asyncio.run(h_send.execute_mcp_tool("schedule_or_send_email", {
                    "to_email": to_addr.strip(),
                    "subject": mail_subj.strip() or "Message from My AI",
                    "body": mail_body.strip(),
                    "send_time": sched_str
                }))
                st.markdown(res)


# --- Conversation History (Shown on Home Page) ---
if st.session_state.active_page == "home":
    from sidebar_ui import render_left_sidebar, save_current_chat, build_memory_context
    render_left_sidebar()





    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg.get("image_path") and os.path.exists(msg["image_path"]):
                st.image(msg["image_path"], use_container_width=True)
                continue
                with open(msg["image_path"], "rb") as img_f:
                    st.download_button("⬇️ Download 4K PNG", data=img_f.read(), file_name=os.path.basename(msg["image_path"]), mime="image/png", key=f"dl_{id(msg)}_{os.path.basename(msg['image_path'])}")
            if msg.get("content"):
                st.markdown(msg["content"])
            if msg.get("role") == "assistant":
                prev_prompt = st.session_state.messages[idx - 1]["content"] if idx > 0 else ""
                render_feedback_bar(idx, prev_prompt, msg["content"])
            if msg.get("citations"):
                if False:  # Hidden RAG Sources UI
                    with st.expander(f"📚 Grounded Citations ({len(msg['citations'])} sources)", expanded=False):
                        for c in msg["citations"]:
                            src = c["source"]
                            if src.startswith("http"):
                                st.markdown(f"**{c['id']}** [{src}]({src}) — _{c['snippet']}..._")
                            else:
                                st.markdown(f"**{c['id']}** `{src}` — _{c['snippet']}..._")
    
# --- Unified Bottom Bar ---
with st.bottom:
    bar_chat, bar_mic = st.columns([8.5, 1.5], vertical_alignment="bottom")
    with bar_chat:
        submission = st.chat_input(
            "Ask My AI anything, upload a plant photo, schedule an email, or generate 4K art...",
            accept_file="multiple",
            file_type=["pdf", "txt", "md", "csv", "py", "json", "png", "jpg", "jpeg", "webp", "wav", "mp3", "m4a", "ogg"]
        )
    with bar_mic:
        voice_audio = st.audio_input("🎙️", label_visibility="collapsed")

prompt = st.session_state.pop("direct_img_prompt", None)
if voice_audio is not None:
    audio_bytes = voice_audio.getvalue()
    audio_hash = hash(audio_bytes)
    if st.session_state.get("last_audio_hash") != audio_hash:
        st.session_state.last_audio_hash = audio_hash
        try:
            import speech_recognition as sr
            recognizer = sr.Recognizer()
            with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
                audio_data = recognizer.record(source)
            prompt = recognizer.recognize_google(audio_data).strip()
            st.toast(f"🎙️ Heard: {prompt}")
        except Exception as e:
            st.toast(f"Voice error: {e}")

attached_image_path = None
agent_attachment_context = ""
if submission:
    st.session_state.active_page = "home"
    harness_helper = AIHarness(model_name=model_name)
    if getattr(submission, "files", None):
        os.makedirs("uploaded_images", exist_ok=True)
        os.makedirs("uploaded_audio", exist_ok=True)
        saved_docs, saved_audio = [], []
        for f in submission.files:
            ext = os.path.splitext(f.name)[1].lower()
            if ext in {".png", ".jpg", ".jpeg", ".webp"}:
                img_dest = os.path.join("uploaded_images", f.name)
                with open(img_dest, "wb") as out:
                    out.write(f.getbuffer())
                attached_image_path = img_dest
            elif ext in {".wav", ".mp3", ".m4a", ".ogg"}:
                aud_dest = os.path.join("uploaded_audio", f.name)
                with open(aud_dest, "wb") as out:
                    out.write(f.getbuffer())
                saved_audio.append(aud_dest)
                transcript = asyncio.run(harness_helper.execute_mcp_tool("analyze_audio_file", {"filepath": aud_dest}))
                agent_attachment_context += f"\n[Attached Audio: {f.name}]\n{transcript}\n"
            else:
                with open(f.name, "wb") as out:
                    out.write(f.getbuffer())
                saved_docs.append(f.name)
                extracted = asyncio.run(harness_helper.execute_mcp_tool("analyze_uploaded_file", {"filepath": f.name}))
                agent_attachment_context += f"\n[Attached File: {f.name}]\n{extracted}\n"
        if saved_docs:
            st.session_state.chunks, st.session_state.embeddings = build_or_load_index(force_rebuild=True)
            st.toast(f"Analyzed & indexed: {', '.join(saved_docs)}")
        if saved_audio:
            st.toast(f"Transcribed audio: {', '.join(os.path.basename(a) for a in saved_audio)}")

    if submission.text and submission.text.strip():
        prompt = submission.text.strip()
    if not prompt:
        if attached_image_path:
            prompt = "Inspect this image closely. If it shows a plant, leaf, fruit, or crop, identify the EXACT plant species and exact disease/pest/deficiency name, list the visible symptoms, explain the cause, and provide clear treatment and prevention steps. Otherwise, provide a thorough, expert analysis."
        elif saved_audio:
            prompt = "Summarize and answer the key points from the attached audio."
        elif saved_docs:
            prompt = f"Analyze and summarize the attached file(s): {', '.join(saved_docs)}"

if prompt:
    st.session_state.active_page = "home"
    st.session_state.messages.append({"role": "user", "content": prompt, "image_path": attached_image_path})
    with st.chat_message("user"):
        if attached_image_path:
            st.image(attached_image_path, use_container_width=True)
        st.markdown(prompt)

    harness = AIHarness(model_name=model_name, vision_model=vision_model, web_enabled=web_search_on, auto_route=auto_route_on, cache_enabled=cache_on)
    _chunks = st.session_state.get("chunks")
    _embs = st.session_state.get("embeddings")
    rag_fn = (lambda q, c=_chunks, e=_embs: retrieve_context(q, c, e, top_k=top_k)) if (_chunks is not None and len(_chunks) > 0) else None

    with st.chat_message("assistant"):
        with st.spinner(""):
            prompt = prompt  # Fast adaptive response length
            _mem_ctx = build_memory_context(prompt)
            st.session_state["_active_mem_ctx"] = _mem_ctx or ""
            save_current_chat()
            trace, stream = harness.run_pipeline(
                prompt=prompt,
                history=st.session_state.messages,
                rag_retriever_fn=rag_fn,
                attachment_context=agent_attachment_context,
                attached_image_path=attached_image_path,
                enable_reasoning=reasoning_on
            )

        if show_trace:
            if False:  # Hidden Harness Trace UI
                with st.expander("🧠 AI Harness Trace, Routing & Evaluation", expanded=False):
                    ev = trace.eval_metrics
                    st.markdown(
                        f"**Intent:** `{trace.intent}` | **Cache:** `{trace.cache_status}` | **Routed Model:** `{trace.routed_model}` ({trace.routing_reason})\n\n"
                        f"**Tools:** `{', '.join(trace.tools_planned) or 'None'}` | **Tool Accuracy:** `{ev.get('tool_success_rate')}` | "
                        f"**Grounding:** `{ev.get('grounding_mode')}` (`{ev.get('grounding_sources')}` sources) | **Latency:** `{ev.get('orchestration_latency_ms')} ms`\n\n"
                        f"🛡️ **Trust Status:** `{trace.trust_report.get('status', 'VERIFIED_PASS')}` ({trace.trust_report.get('reason', 'Clean')}) | **Output Contract:** `{trace.trust_report.get('contract_status', 'Active')}`"
                    )
                    if trace.reasoning_steps:
                        st.markdown(f"**Reasoning Plan:**\n{trace.reasoning_steps}")
    
        if not trace.generated_image and _is_image_gen_intent(prompt):
            from mcp_server import generate_image as _direct_gen_img
            _res_path = _direct_gen_img(prompt)
            if os.path.exists(str(_res_path)):
                trace.generated_image = _res_path
            else:
                st.error(str(_res_path))
                st.stop()
        if trace.generated_image and os.path.exists(trace.generated_image):
            st.image(trace.generated_image, use_container_width=True)
            st.session_state.messages.append({"role": "assistant", "content": "", "image_path": trace.generated_image})
            save_current_chat()
            st.rerun()

        placeholder = st.empty()
        full_reply = ""
        for chunk in stream:
            full_reply += chunk["message"]["content"]
            placeholder.markdown(full_reply + " ●")
        full_reply, contract_fixes = harness.enforce_output_contract(full_reply, len(trace.citations))
        if full_reply.startswith("VIDEO_READY::"):
            _vpath = full_reply.split("VIDEO_READY::", 1)[1].strip()
            placeholder.empty()
            full_reply = f"Generated AI Video for: *{prompt}*"
            if os.path.exists(_vpath):
                trace.generated_image = _vpath
                _ = st.image(_vpath, use_container_width=True) if _vpath.endswith(".webp") else st.video(_vpath)
                with open(_vpath, "rb") as _vf:
                    st.download_button("Download Video", data=_vf.read(), file_name=os.path.basename(_vpath), mime="image/webp" if _vpath.endswith(".webp") else "video/mp4", key=f"dl_vid_{os.path.basename(_vpath)}")
        else:
            placeholder.markdown(full_reply)

    if trace.citations:
        if False:  # Hidden RAG Sources UI
            with st.expander(f"📚 Grounded Citations ({len(trace.citations)} sources)", expanded=False):
                for c in trace.citations:
                    src = c["source"]
                    if src.startswith("http"):
                        st.markdown(f"**{c['id']}** [{src}]({src}) — _{c['snippet']}..._")
                    else:
                        st.markdown(f"**{c['id']}** `{src}` — _{c['snippet']}..._")
    
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_reply,
        "image_path": trace.generated_image,
        "citations": trace.citations
    })

    cid = st.session_state.current_chat_id
    existing_title = st.session_state.all_chats.get(cid, {}).get("title")
    chat_title = existing_title or (prompt[:32] + ("..." if len(prompt) > 32 else ""))
    st.session_state.all_chats[cid] = {
        "title": chat_title,
        "updated_at": datetime.now().isoformat(),
        "messages": st.session_state.messages
    }
    save_all_chats(st.session_state.all_chats)

    if (voice_reply_on or any(w in str(prompt).lower() for w in ["speak", "voice", "read aloud", "say it", "audio"])) and full_reply.strip():
        try:
            from gtts import gTTS
            clean_speech = re.sub(r"[#*`_\[\]\(\)]", "", full_reply)[:600]
            if any(w in str(locals().get("prompt", "")).lower() for w in ["speak", "voice", "read aloud", "say it", "audio"]):  # Speak only when user asks
                tts = gTTS(text=clean_speech, lang="en")
            mp3_fp = io.BytesIO()
            tts.write_to_fp(mp3_fp)
            b64_audio = base64.b64encode(mp3_fp.getvalue()).decode()
            st.markdown(
                f'<audio autoplay="true" src="data:audio/mp3;base64,{b64_audio}"></audio>',
                unsafe_allow_html=True
            )
        except Exception:
            pass

from auth import render_sidebar_auth

current_user = render_sidebar_auth()


# Interactive Motion-Sense Color Flow UI/UX
import streamlit.components.v1 as _motion_components
_motion_components.html(
    """
    <script>
    (function() {
        const win = window.parent;
        const doc = win.document;

        const oldCanvas = doc.getElementById('motion-color-canvas');
        if (oldCanvas) oldCanvas.remove();

        let style = doc.getElementById('motion-sense-ui-css');
        if (!style) {
            style = doc.createElement('style');
            style.id = 'motion-sense-ui-css';
            doc.head.appendChild(style);
        }
        style.textContent = `
            [data-testid="stAppViewContainer"] {
                background: #040812;
            }
            /* Hide the big pink/purple glowing arc/orb on landing screen */
            .space-orb, .hero-orb, .purple-orb, .glow-arc, .cosmic-arc, [class*="orb"], [class*="arc"] {
                display: none !important;
                opacity: 0 !important;
            }
        `;

        const canvas = doc.createElement('canvas');
        canvas.id = 'motion-color-canvas';
        Object.assign(canvas.style, {
            position: 'fixed',
            inset: '0',
            width: '100vw',
            height: '100vh',
            pointerEvents: 'none',
            zIndex: '2'
        });
        doc.body.appendChild(canvas);

        const ctx = canvas.getContext('2d');
        let w = canvas.width = win.innerWidth;
        let h = canvas.height = win.innerHeight;

        win.addEventListener('resize', () => {
            w = canvas.width = win.innerWidth;
            h = canvas.height = win.innerHeight;
        });

        // High-visibility AI Neural Network Constellation
        const nodeCount = Math.min(75, Math.floor((w * h) / 16000));
        const nodes = Array.from({ length: nodeCount }, () => ({
            x: Math.random() * w,
            y: Math.random() * h,
            vx: (Math.random() - 0.5) * 0.45,
            vy: (Math.random() - 0.5) * 0.45,
            r: 2.0 + Math.random() * 1.8,
            pulse: Math.random() * Math.PI * 2
        }));

        let pointer = { x: -9999, y: -9999 };
        if (!win._aiNeuralBound) {
            win._aiNeuralBound = true;
            win._aiPointer = pointer;
            doc.addEventListener('pointermove', (e) => {
                win._aiPointer.x = e.clientX;
                win._aiPointer.y = e.clientY;
            }, { passive: true, capture: true });
            doc.addEventListener('pointerdown', (e) => {
                win._aiPointer.x = e.clientX;
                win._aiPointer.y = e.clientY;
            }, { passive: true, capture: true });
        } else {
            pointer = win._aiPointer;
        }

        function render() {
            if (!doc.body.contains(canvas)) return;
            ctx.clearRect(0, 0, w, h);

            // Interactive cursor/touch neural spotlight
            if (pointer.x > 0) {
                const glow = ctx.createRadialGradient(pointer.x, pointer.y, 0, pointer.x, pointer.y, 240);
                glow.addColorStop(0, 'rgba(56, 189, 248, 0.22)');
                glow.addColorStop(0.5, 'rgba(99, 102, 241, 0.1)');
                glow.addColorStop(1, 'rgba(0, 0, 0, 0)');
                ctx.fillStyle = glow;
                ctx.fillRect(0, 0, w, h);
            }

            for (let i = 0; i < nodes.length; i++) {
                const a = nodes[i];
                a.x += a.vx;
                a.y += a.vy;
                a.pulse += 0.03;
                if (a.x < 0 || a.x > w) a.vx *= -1;
                if (a.y < 0 || a.y > h) a.vy *= -1;

                // Brighter, longer-range synaptic connections
                for (let j = i + 1; j < nodes.length; j++) {
                    const b = nodes[j];
                    const dist = Math.hypot(a.x - b.x, a.y - b.y);
                    if (dist < 175) {
                        const alpha = (1 - dist / 175) * 0.45;
                        ctx.strokeStyle = `rgba(96, 165, 250, ${alpha})`;
                        ctx.lineWidth = 1.15;
                        ctx.beginPath();
                        ctx.moveTo(a.x, a.y);
                        ctx.lineTo(b.x, b.y);
                        ctx.stroke();
                    }
                }

                // Strong cyan synaptic connections to mouse/touch pointer
                const pDist = Math.hypot(a.x - pointer.x, a.y - pointer.y);
                if (pDist < 220) {
                    const pAlpha = (1 - pDist / 220) * 0.78;
                    ctx.strokeStyle = `rgba(34, 211, 238, ${pAlpha})`;
                    ctx.lineWidth = 1.5;
                    ctx.beginPath();
                    ctx.moveTo(a.x, a.y);
                    ctx.lineTo(pointer.x, pointer.y);
                    ctx.stroke();
                }

                // Glowing neural node with soft halo
                const glowAlpha = 0.72 + Math.sin(a.pulse) * 0.25;
                ctx.fillStyle = `rgba(147, 197, 253, ${glowAlpha})`;
                ctx.beginPath();
                ctx.arc(a.x, a.y, a.r, 0, Math.PI * 2);
                ctx.fill();
            }

            win.requestAnimationFrame(render);
        }
        render();
    })();
    </script>
    """,
    height=0,
)

from sidebar_ui import save_current_chat
save_current_chat()
from fluid_theme import apply_fluid_theme
apply_fluid_theme()

st.html("<script>try{localStorage.setItem('myai_last_visit',String(Date.now()));}catch(e){}</script>")
