import chromadb
from sentence_transformers import SentenceTransformer
from ingest import load_pdfs, build_chunks

ATT = "1706.03762v7.pdf"
BERT = "1810.04805v2.pdf"

# (question, file, keyword that must appear in the retrieved chunk)
TESTS = [
    ("What is self-attention?", ATT, "self-attention"),
    ("What is multi-head attention?", ATT, "multi-head"),
    ("Why does the Transformer use positional encoding?", ATT, "positional"),
    ("What optimizer was used to train the Transformer?", ATT, "Adam"),
    ("How many layers are in the Transformer encoder?", ATT, "N = 6"),
    ("What is scaled dot-product attention?", ATT, "scaled dot-product"),
    ("What BLEU score did the Transformer get on English-to-German?", ATT, "BLEU"),
    ("What regularization techniques were used?", ATT, "label smoothing"),
    ("What is masked language modeling in BERT?", BERT, "masked"),
    ("What is next sentence prediction?", BERT, "next sentence"),
    ("What datasets was BERT pre-trained on?", BERT, "BooksCorpus"),
    ("What are BERT-base and BERT-large?", BERT, "BASE"),
    ("What is the difference between feature-based and fine-tuning approaches?", BERT, "fine-tuning"),
    ("What is the GLUE benchmark?", BERT, "GLUE"),
    ("What does BERT stand for?", BERT, "Bidirectional"),
]

def run(chunk_size, overlap, k=4):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    chunks = build_chunks(load_pdfs(), chunk_size, overlap)
    client = chromadb.EphemeralClient()
    col = client.get_or_create_collection(f"eval_{chunk_size}")
    texts = [c["text"] for c in chunks]
    col.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=model.encode(texts).tolist(),
        metadatas=[{"file": c["file"], "page": c["page"]} for c in chunks],
    )
    hits = 0
    for q, f, kw in TESTS:
        res = col.query(query_embeddings=model.encode([q]).tolist(), n_results=k)
        found = any(
            m["file"] == f and kw.lower() in d.lower()
            for d, m in zip(res["documents"][0], res["metadatas"][0])
        )
        if not found and chunk_size == 800:
            print("   MISS:", q)
        hits += found
    return hits, len(TESTS), len(chunks)

if __name__ == "__main__":
    for size, overlap in [(500, 50), (800, 100), (1200, 150)]:
        h, n, c = run(size, overlap)
        print(f"chunk={size}, overlap={overlap}, chunks={c}: {h}/{n} = {100*h/n:.0f}%")