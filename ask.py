import os
import chromadb
import streamlit as st
from sentence_transformers import SentenceTransformer
from google import genai

def get_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.getenv("GEMINI_API_KEY", "")

model = SentenceTransformer("all-MiniLM-L6-v2")
llm = genai.Client(api_key=get_key())

# Load the vector DB; if it doesn't exist yet (e.g. on the cloud), build it from data/
client = chromadb.PersistentClient(path="chroma_db")
try:
    collection = client.get_collection("documind")
except Exception:
    from ingest import load_pdfs, build_chunks
    chunks = build_chunks(load_pdfs())
    texts = [c["text"] for c in chunks]
    collection = client.create_collection("documind")
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=model.encode(texts).tolist(),
        metadatas=[{"file": c["file"], "page": c["page"]} for c in chunks],
    )

def answer(question, k=4):
    q_emb = model.encode([question]).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=k)

    context = ""
    sources = []
    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
        tag = f'{meta["file"]}, page {meta["page"]}'
        context += f"[{tag}]\n{doc}\n\n"
        sources.append(tag)

    prompt = f"""Answer the question using ONLY the context below.
Cite the source (file, page) for each claim.
If the answer is not in the context, reply exactly: "I couldn't find this in the documents."

Context:
{context}
Question: {question}"""

    reply = llm.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    return reply.text, sorted(set(sources))