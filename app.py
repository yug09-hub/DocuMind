import time
from collections import Counter

import pandas as pd
import streamlit as st

from ask import model, collection, llm   # reuse what ask.py already loads

MODEL_NAME = "gemini-3.5-flash-lite"
NAMES = {
    "1706.03762v7.pdf": "Attention Is All You Need",
    "1810.04805v2.pdf": "BERT",
}
EXAMPLES = [
    "What is self-attention?",
    "What is multi-head attention?",
    "What is masked language modeling in BERT?",
    "What datasets was BERT pre-trained on?",
]
EVAL = pd.DataFrame({
    "Chunk size": ["500", "800", "1200"],
    "Chunks": [247, 164, 114],
    "Hit rate (%)": [53, 67, 67],
})

st.set_page_config(page_title="DocuMind", page_icon="📄", layout="wide")

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
[data-testid="stToolbar"] {visibility: hidden;}
.block-container {padding-top: 2rem; max-width: 1100px;}
.hero {padding: 28px 32px; border-radius: 16px; margin-bottom: 18px; color: white;
       background: linear-gradient(135deg, #6C63FF 0%, #3B82F6 60%, #06B6D4 100%);}
.hero h1 {margin: 0; font-size: 2.2rem; color: white; padding: 0;}
.hero p {margin: 6px 0 0; opacity: .92; font-size: 1.02rem;}
.badge {display: inline-block; padding: 3px 12px; margin: 14px 6px 0 0; border-radius: 999px;
        background: rgba(255,255,255,.18); font-size: .78rem;}
[data-testid="stMetric"] {background: rgba(128,128,128,.08); border: 1px solid rgba(128,128,128,.2);
        padding: 14px 16px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)


# ---------- helper functions ----------
@st.cache_data
def doc_stats():
    metas = collection.get(include=["metadatas"])["metadatas"]
    chunks = Counter(m["file"] for m in metas)
    pages = {}
    for m in metas:
        pages.setdefault(m["file"], set()).add(m["page"])
    return dict(chunks), {f: len(p) for f, p in pages.items()}, len(metas)


def retrieve(question, k):
    q_emb = model.encode([question]).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=k,
                           include=["documents", "metadatas", "distances"])
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({"text": doc, "file": meta["file"], "page": meta["page"],
                     "score": max(0.0, min(1.0, 1 - dist / 2))})
    return hits


def generate(question, hits):
    context = "".join(f'[{h["file"]}, page {h["page"]}]\n{h["text"]}\n\n' for h in hits)
    prompt = f"""Answer the question using ONLY the context below.
Cite the source (file, page) for each claim.
If the answer is not in the context, reply exactly: "I couldn't find this in the documents."

Context:
{context}
Question: {question}"""
    return llm.models.generate_content(model=MODEL_NAME, contents=prompt).text


def render_sources(hits, show_passages):
    with st.expander(f"📎 Sources ({len(hits)})"):
        for h in hits:
            title = NAMES.get(h["file"], h["file"])
            st.markdown(f"**{title}** · page {h['page']} · relevance **{h['score']:.0%}**")
            st.progress(h["score"])
            if show_passages:
                st.caption(h["text"][:350].replace("\n", " ") + "…")


def render_message(msg, show_passages):
    if msg["role"] == "user":
        st.write(msg["text"])
        return
    if msg.get("refused"):
        st.info("🔍 " + msg["text"])
        st.caption("No relevant passage found, so the answer was withheld instead of guessed.")
    else:
        st.write(msg["text"])
        if msg.get("hits"):
            render_sources(msg["hits"], show_passages)
    if msg.get("meta"):
        st.caption(msg["meta"])


# ---------- session state ----------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("## 📄 DocuMind")
    st.caption("RAG-based document Q&A assistant")
    st.divider()

    st.markdown("**⚙️ Settings**")
    top_k = st.slider("Passages to retrieve (top-k)", 2, 8, 4)
    show_passages = st.toggle("Show passage previews", value=True)

    st.divider()
    st.markdown("**💡 Try an example**")
    for ex in EXAMPLES:
        if st.button(ex, key=ex):
            st.session_state.pending = ex

    st.divider()
    if st.button("🗑️ Clear chat"):
        st.session_state.history = []
        st.rerun()

    st.divider()
    st.caption("Built with Python · ChromaDB · Sentence-Transformers · Gemini · Streamlit")

# ---------- hero + stats ----------
st.markdown("""
<div class="hero">
  <h1>📄 DocuMind</h1>
  <p>Ask questions about your documents. Every answer is grounded in the source text, with page-level citations.</p>
  <span class="badge">RAG</span><span class="badge">Semantic search</span>
  <span class="badge">Citations</span><span class="badge">No hallucination</span>
</div>
""", unsafe_allow_html=True)

chunks_per_file, pages_per_file, total_chunks = doc_stats()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Documents", len(chunks_per_file))
c2.metric("Pages indexed", sum(pages_per_file.values()))
c3.metric("Chunks", total_chunks)
c4.metric("Embedding model", "MiniLM-L6")

# chat_input stays pinned to the bottom of the page
typed = st.chat_input("Ask a question about the documents...")
question = typed or st.session_state.pop("pending", None)

tab_chat, tab_docs, tab_eval, tab_how = st.tabs(
    ["💬 Chat", "📚 Documents", "📊 Evaluation", "⚙️ How it works"]
)

# ---------- chat tab ----------
with tab_chat:
    if not st.session_state.history and not question:
        st.info("👋 Ask anything about the indexed papers, or click an example in the sidebar.")

    for msg in st.session_state.history:
        with st.chat_message(msg["role"]):
            render_message(msg, show_passages)

    if question:
        user_msg = {"role": "user", "text": question}
        st.session_state.history.append(user_msg)
        with st.chat_message("user"):
            render_message(user_msg, show_passages)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                start = time.time()
                hits = retrieve(question, top_k)
                try:
                    text = generate(question, hits)
                except Exception as e:
                    text = f"⚠️ Could not reach the language model: {e}"
                    hits = []
                elapsed = time.time() - start

            refused = text.strip().lower().startswith("i couldn't find")
            bot_msg = {
                "role": "assistant", "text": text,
                "hits": [] if refused else hits, "refused": refused,
                "meta": f"⏱ {elapsed:.1f}s · top-{top_k} retrieval",
            }
            render_message(bot_msg, show_passages)
        st.session_state.history.append(bot_msg)

# ---------- documents tab ----------
with tab_docs:
    st.subheader("Indexed documents")
    for f, n_chunks in chunks_per_file.items():
        with st.container(border=True):
            st.markdown(f"**📄 {NAMES.get(f, f)}**")
            st.caption(f"{f} · {pages_per_file[f]} pages · {n_chunks} chunks")

# ---------- evaluation tab ----------
with tab_eval:
    st.subheader("Retrieval evaluation")
    st.write("15 test questions. A question counts as a hit when the correct file and keyword "
             "appear in the top-4 retrieved chunks.")
    st.bar_chart(EVAL.set_index("Chunk size")["Hit rate (%)"])
    st.dataframe(EVAL, hide_index=True)
    st.caption("Larger chunks improved retrieval from 53% to 67%. Update the table at the top of "
               "app.py whenever you re-run eval.py.")

# ---------- how it works tab ----------
with tab_how:
    st.subheader("Architecture")
    st.graphviz_chart("""
    digraph {
        rankdir=LR;
        node [shape=box, style="rounded,filled", fillcolor="#6C63FF", fontcolor="white",
              color="#6C63FF", fontname="Helvetica"];
        edge [color="#888888"];
        PDFs -> Chunking -> Embeddings -> ChromaDB;
        Question -> "Query embedding" -> ChromaDB;
        ChromaDB -> "Top-k passages" -> "Gemini LLM" -> "Answer + citations";
    }
    """)
    st.markdown("""
**Indexing (once):** PDFs are split into overlapping chunks, converted to embeddings and stored in ChromaDB.

**Querying (every question):** the question is embedded, the most similar chunks are retrieved,
and the LLM answers using only those chunks, citing file and page.

**Safety:** if the answer isn't in the documents, the system says so instead of guessing.

**Known limits:** two-column PDFs extract imperfectly, tables and scanned PDFs are not supported,
and multi-document reasoning is limited.
""")