import os
import re
import glob
from harness from harness import ollama
import numpy as np
from pypdf import PdfReader

INDEX_FILE = "knowledge_base.npz"

def smart_chunk(text, max_chars=800, overlap=150):
    text = re.sub(r'\s+', ' ', text).strip()
    sentences = re.split(r'(?<=[.!?]) +', text)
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

# 1. Load saved knowledge base if it exists, otherwise build from all files
if os.path.exists(INDEX_FILE):
    print("Loading saved knowledge base...")
    data = np.load(INDEX_FILE, allow_pickle=True)
    chunks = data["chunks"].tolist()
    embeddings = data["embeddings"]
else:
    print("Scanning all files in folder...")
    chunks = []

    # Read all PDFs (with page numbers)
    for pdf in glob.glob("*.pdf"):
        print(f"Processing PDF: {pdf}")
        reader = PdfReader(pdf)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for c in smart_chunk(text):
                chunks.append(f"[Source: {pdf} | Page {page_num}] {c}")

    # Read all TXT and Markdown (.md) files
    for ext in ("*.txt", "*.md"):
        for filepath in glob.glob(ext):
            print(f"Processing Text: {filepath}")
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                for c in smart_chunk(f.read()):
                    chunks.append(f"[Source: {filepath}] {c}")

    if not chunks:
        print("No readable text found! Add .pdf, .txt, or .md files to C:\\Users\\l\\my-ai.")
        exit()

    print(f"Indexing {len(chunks)} chunks (first time only)...")
    embeddings = []
    for i, chunk in enumerate(chunks, start=1):
        emb = ollama.embeddings(model="nomic-embed-text", prompt=chunk)["embedding"]
        embeddings.append(emb)
        if i % 25 == 0:
            print(f"Indexed {i}/{len(chunks)} chunks...")

    embeddings = np.array(embeddings)
    np.savez(INDEX_FILE, chunks=np.array(chunks, dtype=object), embeddings=embeddings)

user_name = input("Enter your name: ").strip() or "User"
print(f"\nMy AI is ready for {user_name} ({len(chunks)} chunks loaded)! Type 'exit' to quit.\n")

# 2. Interactive Q&A loop with source citations
while True:
    query = input(f"{user_name}: ")
    if query.lower() in ["exit", "quit"]:
        break

    q_emb = np.array(ollama.embeddings(model="nomic-embed-text", prompt=query)["embedding"])
    scores = np.dot(embeddings, q_emb) / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q_emb))
    top_indices = np.argsort(scores)[::-1][:4]
    context = "\n---\n".join([chunks[i] for i in top_indices])

    prompt = (
        "Answer using ONLY the context below. Cite the exact [Source: ...] "
        "tag at the end of your answer. If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )

    print("My AI: ", end="", flush=True)
    stream = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}],
        stream=True
    )
    for chunk in stream:
        print(chunk["message"]["content"], end="", flush=True)
    print("\n")
