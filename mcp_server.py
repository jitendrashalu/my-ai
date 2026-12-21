import os
import glob
import ollama
import numpy as np
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("My-AI-Knowledge-Server")
INDEX_FILE = "knowledge_base.npz"

@mcp.tool()
def search_knowledge_base(query: str, top_k: int = 5) -> str:
    """Search the local PDF, TXT, and MD knowledge base using semantic vector search."""
    if not os.path.exists(INDEX_FILE):
        return "Knowledge base index not found. Please build it in the Streamlit app first."
    
    data = np.load(INDEX_FILE, allow_pickle=True)
    chunks = data["chunks"].tolist()
    embeddings = data["embeddings"]
    
    if len(chunks) == 0:
        return "Knowledge base is empty."

    q_emb = np.array(ollama.embeddings(model="nomic-embed-text", prompt=query)["embedding"])
    scores = np.dot(embeddings, q_emb) / (
        np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q_emb)
    )
    top_indices = np.argsort(scores)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        results.append(f"[Score: {scores[idx]:.2f}] {chunks[idx]}")
    return "\n\n---\n\n".join(results)

@mcp.tool()
def list_project_files() -> str:
    """List all documents and code files currently in the My AI folder."""
    files = [f for f in os.listdir(".") if os.path.isfile(f)]
    return "\n".join(files) if files else "No files found."

@mcp.tool()
def read_local_file(filename: str) -> str:
    """Read the text content of a local .txt, .md, or .py file in the project directory."""
    safe_name = os.path.basename(filename)
    if not os.path.exists(safe_name):
        return f"File '{safe_name}' not found."
    if not safe_name.endswith((".txt", ".md", ".py")):
        return "Only .txt, .md, and .py files can be read directly."
    with open(safe_name, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()[:6000]

if __name__ == "__main__":
    mcp.run()

