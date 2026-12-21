import os
import sys
import re
import glob
import asyncio
import ollama
import numpy as np
import streamlit as st
from pypdf import PdfReader
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

INDEX_FILE = "knowledge_base.npz"
DEFAULT_MODEL = "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF"

# --- Page Config & Custom CSS for Cleaner UI/UX ---
st.set_page_config(page_title="My AI Workspace", page_icon="🧠", layout="wide")
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 950px; }
    .stChatMessage { border-radius: 12px; padding: 0.75rem 1rem; margin-bottom: 0.5rem; }
    div[data-testid="stMetricValue"] { font-size: 1.4rem; }
</style>
""", unsafe_allow_html=True)

# --- RAG Indexing Functions ---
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

    progress = st.progress(0, text="Indexing your documents...")
    embeddings = []
    for i, chunk in enumerate(chunks):
        emb = ollama.embeddings(model="nomic-embed-text", prompt=chunk)["embedding"]
        embeddings.append(emb)
        progress.progress((i + 1) / len(chunks))
    progress.empty()

    embeddings = np.array(embeddings)
    np.savez(INDEX_FILE, chunks=np.array(chunks, dtype=object), embeddings=embeddings)
    return chunks, embeddings

# --- MCP Client Helper ---
async def run_mcp_tool(tool_name: str, arguments: dict):
    server_params = StdioServerParameters(command=sys.executable, args=["mcp_server.py"], cwd=os.getcwd())
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            return result.content[0].text if result.content else "No output."

# --- Session State Initialization ---
if "chunks" not in st.session_state:
    st.session_state.chunks, st.session_state.embeddings = build_or_load_index()
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar: Knowledge Base, Settings & MCP Status ---
with st.sidebar:
    st.title("🧠 My AI Control Panel")
    
    col1, col2 = st.columns(2)
    doc_count = len(glob.glob("*.pdf") + glob.glob("*.txt") + glob.glob("*.md"))
    col1.metric("Documents", doc_count)
    col2.metric("Chunks", len(st.session_state.chunks))

    st.divider()
    st.subheader("📁 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Add PDF, TXT, or MD files", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if uploaded_files:
        for f in uploaded_files:
            with open(f.name, "wb") as out:
                out.write(f.getbuffer())
        st.success(f"Saved {len(uploaded_files)} file(s). Click Rebuild Index.")

    if st.button("🔄 Rebuild Index", use_container_width=True):
        st.session_state.chunks, st.session_state.embeddings = build_or_load_index(force_rebuild=True)
        st.rerun()

    st.divider()
    st.subheader("⚙️ Assistant & MCP Settings")
    model_name = st.text_input("Ollama Model", value=DEFAULT_MODEL)
    top_k = st.slider("Context Chunks (Top-K)", min_value=2, max_value=10, value=6)
    use_mcp = st.toggle("🔌 Enable MCP File & Search Bridge", value=os.path.exists("mcp_server.py"))

    if use_mcp and os.path.exists("mcp_server.py"):
        st.caption("🟢 MCP Server (`mcp_server.py`) ready")
        if st.button("📂 Test MCP: List Project Files", use_container_width=True):
            files_out = asyncio.run(run_mcp_tool("list_project_files", {}))
            st.info(f"**MCP Output:**\n\n{files_out}")
    elif use_mcp:
        st.warning("Create `mcp_server.py` to activate MCP tools.")

    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Workspace Header ---
st.title("🤖 My AI — Local RAG & MCP Assistant")
st.caption("Ask questions across your PDFs, notes, and workspace files with local vector search & MCP.")

# Quick Starter Prompts when chat is empty
if not st.session_state.messages:
    st.markdown("#### 💡 Quick Prompts")
    q_cols = st.columns(3)
    starter_prompts = [
        "Summarize my CP syllabus PDF",
        "Give me sample DSA questions from my files",
        "What notes do I have saved locally?"
    ]
    for idx, prompt_text in enumerate(starter_prompts):
        if q_cols[idx].button(prompt_text, use_container_width=True):
            st.session_state.pending_prompt = prompt_text
            st.rerun()

# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle Input (either typed or clicked from Quick Prompts)
user_input = st.chat_input("Ask a question about your documents or workspace...")
if "pending_prompt" in st.session_state:
    user_input = st.session_state.pop("pending_prompt")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    if len(st.session_state.chunks) == 0:
        reply = "Please upload at least one PDF, TXT, or MD file in the sidebar first!"
        with st.chat_message("assistant"):
            st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})
    else:
        # Retrieve via MCP Server if enabled, otherwise direct NumPy search
        with st.status("Searching knowledge base...", expanded=False) as status:
            if use_mcp and os.path.exists("mcp_server.py"):
                context = asyncio.run(
                    run_mcp_tool("search_knowledge_base", {"query": user_input, "top_k": top_k})
                )
                retrieved_chunks = context.split("\n\n---\n\n")
                status.update(label="Retrieved context via MCP Server", state="complete")
            else:
                q_emb = np.array(ollama.embeddings(model="nomic-embed-text", prompt=user_input)["embedding"])
                scores = np.dot(st.session_state.embeddings, q_emb) / (
                    np.linalg.norm(st.session_state.embeddings, axis=1) * np.linalg.norm(q_emb)
                )
                top_indices = np.argsort(scores)[::-1][:top_k]
                retrieved_chunks = [
                    f"[Score: {scores[i]:.2f}] {st.session_state.chunks[i]}" for i in top_indices
                ]
                context = "\n---\n".join(retrieved_chunks)
                status.update(label="Retrieved context locally", state="complete")

        history_messages = [
            {
                "role": "system",
                "content": (
                    "You are My AI, a helpful local assistant. Use the provided Context to answer clearly "
                    "and thoroughly. Always cite the [Source: ...] tags you used. "
                    "Only say you do not know if the context is completely unrelated to the question."
                ),
            }
        ]
        for m in st.session_state.messages[-5:-1]:
            history_messages.append({"role": m["role"], "content": m["content"]})

        history_messages.append({
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {user_input}",
        })

        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_reply = ""
            stream = ollama.chat(model=model_name, messages=history_messages, stream=True)
            for chunk in stream:
                full_reply += chunk["message"]["content"]
                placeholder.markdown(full_reply + "▌")
            placeholder.markdown(full_reply)

            with st.expander("🔍 View Retrieved Sources & Relevance Scores"):
                for idx, c in enumerate(retrieved_chunks, start=1):
                    st.markdown(f"**Result {idx}:**\n{c}")

        st.session_state.messages.append({"role": "assistant", "content": full_reply})


