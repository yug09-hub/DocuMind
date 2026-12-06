import chromadb
from sentence_transformers import SentenceTransformer
from ingest import load_pdfs, build_chunks

# 1. Load and chunk the PDFs (Stage 2 code)
pages = load_pdfs()
chunks = build_chunks(pages)
print("Chunks to index:", len(chunks))

# 2. Load the free embedding model (downloads ~90 MB the first time)
model = SentenceTransformer("all-MiniLM-L6-v2")

# 3. Turn every chunk's text into numbers (embeddings)
texts = [c["text"] for c in chunks]
embeddings = model.encode(texts, show_progress_bar=True).tolist()

# 4. Store everything in ChromaDB (saved in the folder 'chroma_db')
client = chromadb.PersistentClient(path="chroma_db")
try:
    client.delete_collection("documind")
except Exception:
    pass
collection = client.create_collection("documind")

collection.add(
    ids=[c["id"] for c in chunks],
    documents=texts,
    embeddings=embeddings,
    metadatas=[{"file": c["file"], "page": c["page"]} for c in chunks],
)
print("Done! Stored", collection.count(), "chunks.")

# 5. Quick test: ask a question and see what it finds
question = "What is self-attention?"
q_emb = model.encode([question]).tolist()
res = collection.query(query_embeddings=q_emb, n_results=3)

print("\nQuestion:", question)
for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
    print("\n--- Source:", meta["file"], "page", meta["page"])
    print(doc[:300])