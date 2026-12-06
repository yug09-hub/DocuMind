from pathlib import Path
from pypdf import PdfReader

def load_pdfs(folder="data"):
    """Read every PDF page by page, remembering file name and page number."""
    pages = []
    for pdf_path in Path(folder).glob("*.pdf"):
        reader = PdfReader(pdf_path)
        for i, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"file": pdf_path.name, "page": i, "text": text})
    return pages

def chunk_text(text, size=800, overlap=100):
    """Cut text into pieces of `size` characters, overlapping a little."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks

def build_chunks(pages, size=800, overlap=100):
    """Turn pages into chunks, keeping file + page for citations."""
    out = []
    for p in pages:
        for j, c in enumerate(chunk_text(p["text"], size, overlap)):
            out.append({
                "id": f'{p["file"]}-p{p["page"]}-c{j}',
                "text": c,
                "file": p["file"],
                "page": p["page"],
            })
    return out

if __name__ == "__main__":
    pages = load_pdfs()
    chunks = build_chunks(pages)
    print("Pages loaded:", len(pages))
    print("Chunks created:", len(chunks))
    print("\nSample chunk:\n", chunks[0])