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

st.set_page_config(page_title="My AI Workspace", page_icon="🧠", layout="wide")

st.markdown("""
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1050px; }
    .stChatMessage { border-radius: 14px; padding: 0.85rem 1.1rem; margin-bottom: 0.6rem; border: 1px solid rgba(128,128,128,0.15); }
    div[data-testid="stMetric"] { background: rgba(128,128,128,0.06); padding: 0.6rem 0.9rem; border-radius: 10px; }
    div[data-testid="stMetricValue"] { font-size: 1.35rem; }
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
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                for c in smart_chunk(f.read()):
                    chunks.append(f"[Source: {filepath}] {c}")

    if not chunks:
        return [], np.array([])

    progress = st.progress(0, text="Indexing documents...")
    embeddings = []
    for i, chunk in enumerate(chunks):
        emb = ollama.embeddings(model="nomic-embed-text", prompt=chunk)["embedding"]
        embeddings.append(emb)
        progress.progress((i + 1) / len(chunks))
    progress.empty()

    embeddings = np.array(embeddings)
    np.savez(INDEX_FILE, chunks=np.array(chunks, dtype=object), embeddings=embeddings)
    return chunks, embeddings

def retrieve_context(query, chunks, embeddings, top_k=6):
    if not chunks or len(embeddings) == 0:
        return []
    q_emb = np.array(ollama.embeddings(model="nomic-embed-text", prompt=query)["embedding"])
    norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q_emb)
    sims = np.dot(embeddings, q_emb) / np.where(norms == 0, 1e-10, norms)
    top_indices = np.argsort(sims)[::-1][:top_k]
    return [f"(Score: {sims[i]:.2f}) {chunks[i]}" for i in top_indices]

async def run_mcp_tool(tool_name: str, arguments: dict):
    server_params = StdioServerParameters(command=sys.executable, args=["mcp_server.py"], cwd=os.getcwd())
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            return result.content[0].text if result.content else "No output."

if "chunks" not in st.session_state:
    st.session_state.chunks, st.session_state.embeddings = build_or_load_index()
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title("🧠 My AI Workspace")
    st.caption("Local RAG + Full GitHub & File MCP")

    c1, c2 = st.columns(2)
    doc_count = len(glob.glob("*.pdf") + glob.glob("*.txt") + glob.glob("*.md"))
    c1.metric("Documents", doc_count)
    c2.metric("Chunks", len(st.session_state.chunks))

    tab_kb, tab_mcp, tab_cfg = st.tabs(["📚 Docs", "🔌 MCP & GitHub", "⚙️ Model"])

    with tab_kb:
        uploaded_files = st.file_uploader("Upload PDF, TXT, or MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
        if uploaded_files:
            for f in uploaded_files:
                with open(f.name, "wb") as out:
                    out.write(f.getbuffer())
            st.success(f"Saved {len(uploaded_files)} file(s).")
        if st.button("🔄 Rebuild Vector Index", use_container_width=True):
            st.session_state.chunks, st.session_state.embeddings = build_or_load_index(force_rebuild=True)
            st.rerun()

    with tab_mcp:
        use_mcp = st.toggle("Enable Workspace & GitHub MCP", value=os.path.exists("mcp_server.py"))
        if use_mcp and os.path.exists("mcp_server.py"):
            st.success("🟢 MCP Bridge Active (Files + GitHub)")
            if st.button("📂 List Workspace Files", use_container_width=True):
                st.session_state.mcp_log = asyncio.run(run_mcp_tool("list_project_files", {}))
            st.link_button("🌐 Open GitHub Repository", "https://" + "github" + ".com/jitendrashalu/my-ai/tree/dev-ui", use_container_width=True)
            st.link_button("👤 Open My GitHub Profile", "https://" + "github" + ".com/jitendrashalu?tab=repositories", use_container_width=True)
            st.divider()
            st.markdown("#### 👤 Profile Repositories")
            if st.button("🔄 Load / Refresh Profile Repos", use_container_width=True):
                st.session_state.profile_repos = asyncio.run(run_mcp_tool("github_list_repos", {}))
            if "profile_repos" in st.session_state:
                repo_filter = st.text_input("🔍 Search repositories", placeholder="Type repo name...")
                lines = [l for l in st.session_state.profile_repos.splitlines() if repo_filter.lower() in l.lower()]
                st.markdown("\n".join(lines) if lines else "_No matching repositories found._")
            commit_msg = st.text_input("Commit Message", value="Update via My AI MCP")
            if st.button("🚀 Commit & Push to GitHub", use_container_width=True, type="primary"):
                st.session_state.mcp_log = asyncio.run(run_mcp_tool("github_sync_and_push", {"commit_message": commit_msg}))
            if "mcp_log" in st.session_state:
                with st.expander("📋 Last MCP Output", expanded=True):
                    st.markdown(st.session_state.mcp_log)
        else:
            st.warning("MCP disabled or `mcp_server.py` missing.")

    with tab_cfg:
        model_name = st.text_input("Ollama Model", value=DEFAULT_MODEL)
        top_k = st.slider("Context Chunks (Top-K)", min_value=2, max_value=10, value=6)
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

st.title("🤖 My AI — Local RAG & GitHub MCP")
st.caption("Query local PDFs & notes, inspect workspace files, and sync changes to GitHub seamlessly.")

if not st.session_state.messages:
    st.markdown("#### 💡 Quick Actions")
    q_cols = st.columns(3)
    starters = [
        "Summarize my CP syllabus PDF",
        "Give me sample DSA questions from my files",
        "List my workspace files and GitHub repos"
    ]
    for idx, text in enumerate(starters):
        if q_cols[idx].button(text, use_container_width=True):
            st.session_state.pending_prompt = text
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask about your docs, workspace files, or GitHub...")
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    retrieved_chunks = retrieve_context(prompt, st.session_state.chunks, st.session_state.embeddings, top_k=top_k)
    mcp_context = ""
    if use_mcp and any(k in prompt.lower() for k in ("file", "github", "repo", "workspace", "code")):
        files_list = asyncio.run(run_mcp_tool("list_project_files", {}))
        repos_list = asyncio.run(run_mcp_tool("github_list_repos", {}))
        mcp_context = f"\n[Workspace Files]:\n{files_list}\n\n[GitHub Repositories]:\n{repos_list}\n"

    system_prompt = (
        "You are a helpful AI assistant with access to the user's local knowledge base and GitHub MCP tools. "
        "Cite sources when using document context.\n\n"
        f"Retrieved Document Context:\n{chr(10).join(retrieved_chunks)}\n{mcp_context}"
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

        if retrieved_chunks:
            with st.expander("🔍 View Retrieved Sources & Relevance Scores"):
                for idx, c in enumerate(retrieved_chunks, start=1):
                    st.markdown(f"**Result {idx}:**\n{c}")

    st.session_state.messages.append({"role": "assistant", "content": full_reply})




