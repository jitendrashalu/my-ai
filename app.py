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
import ollama
from pypdf import PdfReader
from harness import AIHarness

INDEX_FILE = "knowledge_base.npz"
HISTORY_FILE = "chat_history.json"
DEFAULT_MODEL = "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF"

st.set_page_config(page_title="My AI", page_icon="✨", layout="centered", initial_sidebar_state="expanded")

st.markdown("""
<style>
    @import url('https://googleapis.com');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    #MainMenu, footer, div[data-testid="stToolbar"], div[data-testid="stStatusWidget"], div[data-testid="stAppDeployButton"], button[kind="header"] {
        visibility: hidden;
        height: 0;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    .stApp {
        background: radial-gradient(circle at 55% 18%, rgba(99, 102, 241, 0.09) 0%, rgba(168, 85, 247, 0.04) 38%, transparent 72%);
    }

    .block-container {
        max-width: 780px;
        padding-top: 1.5rem;
        padding-bottom: 6.5rem;
    }

    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(148, 163, 184, 0.14);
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
        background: rgba(139, 92, 246, 0.12) !important;
        border-color: rgba(139, 92, 246, 0.25) !important;
        transform: none !important;
    }
    section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.22), rgba(168, 85, 247, 0.22)) !important;
        border: 1px solid rgba(139, 92, 246, 0.4) !important;
        justify-content: center !important;
        font-weight: 600 !important;
    }

    @keyframes fadeSlideUp {
        0% { opacity: 0; transform: translateY(16px) scale(0.98); filter: blur(4px); }
        100% { opacity: 1; transform: translateY(0) scale(1); filter: blur(0); }
    }

    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    @keyframes pulseOrb {
        0%, 100% { transform: scale(1); box-shadow: 0 0 24px rgba(99, 102, 241, 0.45); }
        50% { transform: scale(1.06); box-shadow: 0 0 38px rgba(168, 85, 247, 0.65); }
    }

    .hero-wrap {
        text-align: center;
        margin-top: 11vh;
        margin-bottom: 2.2rem;
        animation: fadeSlideUp 0.65s cubic-bezier(0.16, 1, 0.3, 1) forwards;
    }
    .hero-orb {
        width: 54px;
        height: 54px;
        margin: 0 auto 1.1rem auto;
        border-radius: 50%;
        background: linear-gradient(135deg, #6366f1, #a855f7, #ec4899);
        background-size: 200% 200%;
        animation: gradientShift 6s ease infinite, pulseOrb 3.5s ease-in-out infinite;
    }
    .hero-title {
        font-size: 2.35rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        background: linear-gradient(120deg, #ffffff 10%, #c4b5fd 50%, #f472b6 90%);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: gradientShift 7s ease infinite;
        margin-bottom: 0.35rem;
    }
    @media (prefers-color-scheme: light) {
        .hero-title {
            background: linear-gradient(120deg, #111827 10%, #4f46e5 55%, #db2777 95%);
            background-size: 200% auto;
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
    }
    .hero-sub {
        color: #9ca3af;
        font-size: 1rem;
        font-weight: 400;
    }

    .main div.stButton > button, div[data-testid="stPopover"] > button, a[data-testid="stBaseLinkButton-secondary"] {
        border-radius: 14px !important;
        border: 1px solid rgba(148, 163, 184, 0.22) !important;
        background: rgba(255, 255, 255, 0.04) !important;
        backdrop-filter: blur(12px);
        transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1) !important;
        font-weight: 500 !important;
    }
    .main div.stButton > button:hover, div[data-testid="stPopover"] > button:hover, a[data-testid="stBaseLinkButton-secondary"]:hover {
        transform: translateY(-2px);
        border-color: rgba(139, 92, 246, 0.6) !important;
        box-shadow: 0 8px 24px -6px rgba(99, 102, 241, 0.32) !important;
    }

    div[data-testid="stChatMessage"] {
        animation: fadeSlideUp 0.38s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        background: transparent;
        border: none;
        padding: 0.9rem 0.2rem;
    }
    div[data-testid="stChatMessage"]:has(div[aria-label="user"]) {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.16), rgba(168, 85, 247, 0.14));
        border: 1px solid rgba(139, 92, 246, 0.25);
        border-radius: 20px 20px 6px 20px;
        padding: 0.85rem 1.25rem;
        margin-left: auto;
        max-width: 82%;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
    }

    div[data-testid="stChatInput"] {
        border-radius: 22px !important;
        transition: box-shadow 0.3s ease !important;
    }
    div[data-testid="stChatInput"]:focus-within {
        box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.45), 0 12px 30px rgba(99, 102, 241, 0.2) !important;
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

def retrieve_context(query, chunks, embeddings, top_k=5):
    if not chunks or len(embeddings) == 0:
        return []
    q_emb = np.array(ollama.embeddings(model="nomic-embed-text", prompt=query)["embedding"])
    norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q_emb)
    sims = np.dot(embeddings, q_emb) / np.where(norms == 0, 1e-10, norms)
    top_indices = np.argsort(sims)[::-1][:top_k]
    return [chunks[i] for i in top_indices]

if "chunks" not in st.session_state:
    st.session_state.chunks, st.session_state.embeddings = build_or_load_index()
if "all_chats" not in st.session_state:
    st.session_state.all_chats = load_all_chats()
if "current_chat_id" not in st.session_state:
    create_new_chat()
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- ChatGPT & Gemini-Style Sidebar ---
with st.sidebar:
    st.markdown("### ✨ My AI")
    if st.button("＋  New Chat", use_container_width=True, type="primary"):
        create_new_chat()
        st.rerun()

    st.markdown("")
    history_search = st.text_input("Search chats", placeholder="🔍 Search previous chats...", label_visibility="collapsed")

    sorted_chats = sorted(
        st.session_state.all_chats.items(),
        key=lambda x: x[1].get("updated_at", ""),
        reverse=True
    )

    today_str = date.today().isoformat()
    today_chats = [(cid, c) for cid, c in sorted_chats if c.get("updated_at", "").startswith(today_str)]
    older_chats = [(cid, c) for cid, c in sorted_chats if not c.get("updated_at", "").startswith(today_str)]

    def render_chat_group(group_label, items):
        filtered = [
            (cid, c) for cid, c in items
            if not history_search or history_search.lower() in c.get("title", "").lower()
        ]
        if not filtered:
            return
        st.caption(group_label)
        for cid, cdata in filtered:
            title = cdata.get("title", "Untitled Chat")
            is_active = (cid == st.session_state.current_chat_id)
            col_t, col_d = st.columns([5, 1])
            display_label = f"● {title}" if is_active else title
            if col_t.button(display_label, key=f"open_{cid}", use_container_width=True):
                st.session_state.current_chat_id = cid
                st.session_state.messages = list(cdata.get("messages", []))
                st.rerun()
            if col_d.button("✕", key=f"del_{cid}", help="Delete chat"):
                del st.session_state.all_chats[cid]
                save_all_chats(st.session_state.all_chats)
                if is_active:
                    create_new_chat()
                st.rerun()

    if sorted_chats:
        render_chat_group("Today", today_chats)
        render_chat_group("Previous Chats", older_chats)
    else:
        st.caption("No previous chats yet.")

    st.divider()
    with st.expander("⚙️ Settings"):
        model_name = st.text_input("Chat Model", value=DEFAULT_MODEL)
        vision_options = ["qwen2.5vl:3b", "llama3.2-vision", "moondream"]
        vision_model = st.selectbox("Vision Model", options=vision_options, index=0)
        top_k = st.slider("Memory depth", 2, 10, 5)
        web_search_on = st.toggle("Real-Time Web Search", value=True)
        voice_reply_on = st.toggle("🎙️ Spoken Voice Replies", value=True)
        reasoning_on = st.toggle("🧠 Deep Reasoning", value=True)
        show_trace = st.toggle("🔍 Show Harness Trace", value=False)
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
            asyncio.run(h_tmp.execute_mcp_tool("github_sync_and_push", {"commit_message": "Sync My AI"}))
            st.rerun()

# --- Top Quick Bar ---
if st.session_state.messages:
    t_col1, t_col2 = st.columns([5, 1.3])
    with t_col2:
        if st.button("＋ New Chat", key="top_new_chat", use_container_width=True):
            create_new_chat()
            st.rerun()

# --- Welcome Screen ---
if not st.session_state.messages:
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-orb"></div>
        <div class="hero-title">My AI</div>
        <div class="hero-sub">What would you like to explore today?</div>
    </div>
    """, unsafe_allow_html=True)

    c_up, c_img, c_gh = st.columns(3)
    with c_img:
        with st.popover("🎨 Create Image", use_container_width=True):
            direct_img_prompt = st.text_input("Describe your image", placeholder="e.g. Jungle king lion atop a rocky hill at sunset")
            if st.button("✨ Generate 4K Image", use_container_width=True, type="primary") and direct_img_prompt:
                st.session_state.direct_img_prompt = f"generate image of {direct_img_prompt.strip()}"
                st.rerun()
    with c_up:
        with st.popover("📎 Upload Document", use_container_width=True):
            quick_files = st.file_uploader("Select PDF, TXT, or MD", type=["pdf", "txt", "md"], accept_multiple_files=True, key="main_uploader")
            if quick_files:
                for f in quick_files:
                    with open(f.name, "wb") as out:
                        out.write(f.getbuffer())
                st.session_state.chunks, st.session_state.embeddings = build_or_load_index(force_rebuild=True)
                st.rerun()
    with c_gh:
        st.link_button("🌐 Open GitHub", "https://" + "github" + ".com/jitendrashalu/my-ai", use_container_width=True)

# --- Conversation History ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("image_path") and os.path.exists(msg["image_path"]):
            st.image(msg["image_path"], use_container_width=True)
            with open(msg["image_path"], "rb") as img_f:
                st.download_button("⬇️ Download 4K PNG", data=img_f.read(), file_name=os.path.basename(msg["image_path"]), mime="image/png", key=f"dl_{id(msg)}_{os.path.basename(msg['image_path'])}")
        if msg.get("content"):
            st.markdown(msg["content"])

# --- Unified Bottom Bar (File Attachment + Chat + Voice) ---
with st.bottom:
    bar_chat, bar_mic = st.columns([8.5, 1.5], vertical_alignment="bottom")
    with bar_chat:
        submission = st.chat_input(
            "Message My AI...",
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

    if submission.text and submission.text.strip(): prompt = submission.text.strip()
    if not prompt:
        if attached_image_path:
            prompt = "Inspect this image closely. If it shows a plant, leaf, fruit, or crop, identify the EXACT plant species and exact disease/pest/deficiency name, list the visible symptoms, explain the cause, and provide clear treatment and prevention steps. Otherwise, provide a thorough, expert analysis."
        elif saved_audio:
            prompt = "Summarize and answer the key points from the attached audio."
        elif saved_docs:
            prompt = f"Analyze and summarize the attached file(s): {', '.join(saved_docs)}"

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt, "image_path": attached_image_path})
    with st.chat_message("user"):
        if attached_image_path:
            st.image(attached_image_path, use_container_width=True)
        st.markdown(prompt)

    harness = AIHarness(model_name=model_name, vision_model=vision_model, web_enabled=web_search_on)
    rag_fn = (lambda q: retrieve_context(q, st.session_state.chunks, st.session_state.embeddings, top_k=top_k)) if st.session_state.chunks else None

    with st.chat_message("assistant"):
        with st.status("Orchestrating...", expanded=False) as status_box:
            trace, stream = harness.run_pipeline(
                prompt=prompt,
                history=st.session_state.messages,
                rag_retriever_fn=rag_fn,
                attachment_context=agent_attachment_context,
                attached_image_path=attached_image_path,
                enable_reasoning=reasoning_on
            )
            status_box.update(label=f"Done ({trace.intent})", state="complete", expanded=False)

        if show_trace:
            with st.expander("🧠 AI Harness Trace", expanded=False):
                st.markdown(f"**Intent:** `{trace.intent}` | **Tools:** `{', '.join(trace.tools_planned) or 'None'}`")
                if trace.reasoning_steps:
                    st.markdown(f"**Reasoning Plan:**\n{trace.reasoning_steps}")

        if trace.generated_image and os.path.exists(trace.generated_image):
            st.image(trace.generated_image, use_container_width=True)
            with open(trace.generated_image, "rb") as img_f:
                st.download_button("⬇️ Download 4K PNG", data=img_f.read(), file_name=os.path.basename(trace.generated_image), mime="image/png", key=f"dl_live_{os.path.basename(trace.generated_image)}")

        placeholder = st.empty()
        full_reply = ""
        for chunk in stream:
            full_reply += chunk["message"]["content"]
            placeholder.markdown(full_reply + " ●")
        placeholder.markdown(full_reply)

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_reply,
        "image_path": trace.generated_image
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

    if voice_reply_on and full_reply.strip():
        try:
            from gtts import gTTS
            clean_speech = re.sub(r"[#*`_\[\]\(\)]", "", full_reply)[:600]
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




