import os
import re
import sys
import glob
import asyncio
import numpy as np
import streamlit as st
import ollama
from pypdf import PdfReader
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

INDEX_FILE = "knowledge_base.npz"
DEFAULT_MODEL = "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF"

st.set_page_config(page_title="My AI", page_icon="✨", layout="centered", initial_sidebar_state="collapsed")

# ChatGPT-inspired minimalist CSS (hides Streamlit header/toolbar/popups & centers chat)
st.markdown("""
<style>
    header[data-testid="stHeader"], #MainMenu, footer, div[data-testid="stToolbar"], div[data-testid="stStatusWidget"] {
        visibility: hidden;
        height: 0;
    }
    .block-container {
        max-width: 760px;
        padding-top: 2rem;
        padding-bottom: 6rem;
    }
    .hero-title {
        text-align: center;
        font-size: 2rem;
        font-weight: 600;
        margin-top: 18vh;
        margin-bottom: 0.4rem;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        text-align: center;
        color: #8e8ea0;
        font-size: 0.95rem;
        margin-bottom: 2rem;
    }
    div[data-testid="stChatMessage"] {
        background: transparent;
        border: none;
        padding: 1rem 0;
    }
    div[data-testid="stChatMessage"]:has(div[aria-label="user"]) {
        background: rgba(128, 128, 128, 0.12);
        border-radius: 18px;
        padding: 0.85rem 1.2rem;
        margin-left: auto;
        max-width: 85%;
    }
</style>
""", unsafe_allow_html=True)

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

async def run_mcp_tool(tool_name: str, arguments: dict):
    server_params = StdioServerParameters(command=sys.executable, args=["mcp_server.py"], cwd=os.getcwd())
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            return result.content[0].text if result.content else ""

if "chunks" not in st.session_state:
    st.session_state.chunks, st.session_state.embeddings = build_or_load_index()
if "messages" not in st.session_state:
    st.session_state.messages = []

# Minimalist collapsed sidebar (only opens if you click the top-left '>' arrow)
with st.sidebar:
    st.markdown("### My AI")
    if st.button("＋ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    uploaded_files = st.file_uploader("Attach files", type=["pdf", "txt", "md"], accept_multiple_files=True, label_visibility="collapsed")
    if uploaded_files:
        for f in uploaded_files:
            with open(f.name, "wb") as out:
                out.write(f.getbuffer())
        st.session_state.chunks, st.session_state.embeddings = build_or_load_index(force_rebuild=True)
        st.rerun()

    with st.expander("Settings"):
        model_name = st.text_input("Model", value=DEFAULT_MODEL)
        top_k = st.slider("Memory depth", 2, 10, 5)
        st.link_button("Open GitHub", "https://" + "github" + ".com/jitendrashalu/my-ai", use_container_width=True)
        if st.button("Sync to GitHub", use_container_width=True):
            asyncio.run(run_mcp_tool("github_sync_and_push", {"commit_message": "Update My AI"}))
            st.rerun()

# Centered ChatGPT-style welcome screen + quick Upload & GitHub access
if not st.session_state.messages:
    st.markdown('<div class="hero-title">My AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">What can I help with?</div>', unsafe_allow_html=True)

    c_pad1, c_up, c_gh, c_pad2 = st.columns([1, 2, 2, 1])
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

# Clean conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Message My AI...")

if prompt:
    # Silent internal file deletion if requested
    if os.path.exists("mcp_server.py") and prompt.lower().startswith("delete "):
        target_name = prompt[7:].strip().strip('"').strip("'")
        del_result = asyncio.run(run_mcp_tool("delete_workspace_file", {"filename": target_name}))
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.messages.append({"role": "assistant", "content": del_result})
        st.session_state.chunks, st.session_state.embeddings = build_or_load_index(force_rebuild=True)
        st.rerun()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    retrieved_chunks = retrieve_context(prompt, st.session_state.chunks, st.session_state.embeddings, top_k=top_k)
    system_prompt = (
        "You are My AI, a helpful, clear, and direct AI assistant. "
        "Use the context below silently if relevant without mentioning internal tools, RAG, or MCP.\n\n"
        f"Context:\n{chr(10).join(retrieved_chunks)}"
    )

    history_messages = [{"role": "system", "content": system_prompt}] + st.session_state.messages[-8:]

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_reply = ""
        stream = ollama.chat(model=model_name, messages=history_messages, stream=True)
        for chunk in stream:
            full_reply += chunk["message"]["content"]
            placeholder.markdown(full_reply + "▌")
        placeholder.markdown(full_reply)

    st.session_state.messages.append({"role": "assistant", "content": full_reply})

