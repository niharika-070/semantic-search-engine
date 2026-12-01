import html

import faiss
import fitz  # PyMuPDF
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_WORDS = 100
OVERLAP_WORDS = 20
TOP_K = 5

st.set_page_config(page_title="Semantic Search Engine", page_icon="🔎", layout="wide")

# ---------------------------------------------------------------- CSS
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(160deg, #060d1f 0%, #0a1430 55%, #0c1a3d 100%); color: #e2e8f0; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 1rem; max-width: 1100px; }

section[data-testid="stSidebar"] { background: #08122b; border-right: 1px solid #1e2b50; }
section[data-testid="stSidebar"] * { color: #cbd5e1; }

.hero { padding: 1.4rem 0 1.2rem 0; border-bottom: 1px solid #1e2b50; margin-bottom: 1.4rem; }
.hero .badge { display: inline-block; background: rgba(59,130,246,0.15); color: #60a5fa; border: 1px solid rgba(59,130,246,0.4);
  padding: 4px 12px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; }
.hero h1 { font-size: 2.3rem; font-weight: 800; margin: 0.7rem 0 0.3rem 0; color: #f8fafc; letter-spacing: -0.02em; }
.hero h1 span { background: linear-gradient(90deg, #3b82f6, #38bdf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { color: #94a3b8; font-size: 1.02rem; margin: 0; }

.metric-card { background: #0f1b3d; border: 1px solid #1e2b50; border-radius: 14px; padding: 1.1rem 1.3rem; }
.metric-card .label { color: #94a3b8; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; }
.metric-card .value { color: #f8fafc; font-size: 1.9rem; font-weight: 700; margin-top: 0.15rem; }
.metric-card .value.blue { color: #60a5fa; }

.result-card { background: #0f1b3d; border: 1px solid #1e2b50; border-left: 4px solid #3b82f6; border-radius: 12px;
  padding: 1.1rem 1.3rem; margin-bottom: 0.9rem; }
.result-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.6rem; gap: 1rem; }
.result-rank { color: #60a5fa; font-weight: 700; font-size: 0.85rem; }
.result-src { color: #e2e8f0; font-weight: 600; font-size: 0.95rem; }
.result-page { color: #94a3b8; font-size: 0.82rem; margin-left: 0.5rem; }
.score-pill { background: rgba(56,189,248,0.12); color: #38bdf8; border: 1px solid rgba(56,189,248,0.35);
  padding: 3px 12px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; white-space: nowrap; }
.bar-bg { background: #16264f; border-radius: 999px; height: 6px; margin-bottom: 0.8rem; overflow: hidden; }
.bar-fill { background: linear-gradient(90deg, #2563eb, #38bdf8); height: 6px; border-radius: 999px; }
.result-text { color: #cbd5e1; font-size: 0.93rem; line-height: 1.65; }

.empty-box { background: #0f1b3d; border: 1px dashed #2a3b6b; border-radius: 14px; padding: 2.6rem 1.5rem; text-align: center; margin-top: 1rem; }
.empty-box .icon { font-size: 2.4rem; }
.empty-box h3 { color: #f8fafc; margin: 0.6rem 0 0.3rem 0; font-weight: 700; }
.empty-box p { color: #94a3b8; margin: 0; }

.success-box { background: rgba(34,197,94,0.1); border: 1px solid rgba(34,197,94,0.4); color: #86efac;
  padding: 0.7rem 1rem; border-radius: 10px; font-size: 0.9rem; margin-top: 0.7rem; }

.stTextInput input { background: #0f1b3d !important; color: #f8fafc !important; border: 1px solid #2a3b6b !important;
  border-radius: 10px !important; padding: 0.8rem 1rem !important; font-size: 1rem !important; }
.stTextInput input:focus { border-color: #3b82f6 !important; box-shadow: 0 0 0 2px rgba(59,130,246,0.3) !important; }
.stButton > button, .stFormSubmitButton > button { background: linear-gradient(90deg, #2563eb, #3b82f6); color: white; border: none;
  border-radius: 10px; font-weight: 600; padding: 0.65rem 1.4rem; width: 100%; }
.stButton > button:hover, .stFormSubmitButton > button:hover { background: linear-gradient(90deg, #1d4ed8, #2563eb); color: white; border: none; }

.section-title { color: #f8fafc; font-weight: 700; font-size: 1.15rem; margin: 1.4rem 0 0.8rem 0; }
.footer { text-align: center; color: #64748b; font-size: 0.82rem; margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #1e2b50; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- Core functions
@st.cache_resource(show_spinner=False)
def load_model():
    return SentenceTransformer(MODEL_NAME)


def extract_pages(data: bytes):
    """Return list of (page_number, cleaned_text) for a PDF given as bytes."""
    pages = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for i, page in enumerate(doc, start=1):
            text = " ".join(page.get_text().split())
            if text:
                pages.append((i, text))
    return pages


def chunk_text(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS):
    """Split text into overlapping word-based chunks."""
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def build_index(files):
    """Extract, chunk, embed and index all uploaded PDFs."""
    chunks = []
    for f in files:
        for page_no, text in extract_pages(f.getvalue()):
            for piece in chunk_text(text):
                chunks.append({"source": f.name, "page": page_no, "text": piece})
    if not chunks:
        return None

    texts = [c["text"] for c in chunks]
    model = load_model()
    emb = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    emb = np.asarray(emb, dtype="float32")

    index = faiss.IndexFlatIP(emb.shape[1])  # inner product == cosine for normalized vectors
    index.add(emb)

    tfidf = TfidfVectorizer(stop_words="english")
    matrix = tfidf.fit_transform(texts)

    return {
        "chunks": chunks,
        "index": index,
        "tfidf": tfidf,
        "matrix": matrix,
        "doc_count": len({c["source"] for c in chunks}),
        "dim": emb.shape[1],
    }


def semantic_search(query, store, k=TOP_K):
    qv = load_model().encode([query], normalize_embeddings=True).astype("float32")
    scores, ids = store["index"].search(qv, min(k, len(store["chunks"])))
    return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]


def tfidf_search(query, store, k=TOP_K):
    qv = store["tfidf"].transform([query])
    scores = linear_kernel(qv, store["matrix"]).ravel()
    order = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


def metric_card(label, value, blue=False):
    cls = "value blue" if blue else "value"
    return f'<div class="metric-card"><div class="label">{label}</div><div class="{cls}">{value}</div></div>'


def result_card(rank, chunk, score, method_label):
    """Render a result with an explicitly named score (not a probability)."""
    bar_pct = max(0.0, min(float(score), 1.0)) * 100
    if method_label == "Semantic":
        score_text = f"Cosine similarity: {score:.3f}"
    else:
        score_text = f"TF-IDF score: {score:.3f}"
    return (
        '<div class="result-card">'
        '<div class="result-top"><div>'
        f'<span class="result-rank">#{rank}</span>&nbsp;&nbsp;'
        f'<span class="result-src">📄 {html.escape(chunk["source"])}</span>'
        f'<span class="result-page">Page {chunk["page"]}</span></div>'
        f'<div class="score-pill">{score_text}</div></div>'
        f'<div class="bar-bg"><div class="bar-fill" style="width:{bar_pct:.1f}%"></div></div>'
        f'<div class="result-text">{html.escape(chunk["text"])}</div>'
        "</div>"
    )


# ---------------------------------------------------------------- Header
st.markdown(
    """
<div class="hero">
  <span class="badge">Deep Learning Project</span>
  <h1>Semantic <span>Search Engine</span></h1>
  <p>Search academic PDFs by meaning, not just keywords, using transformer-based sentence embeddings.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- Sidebar
with st.sidebar:
    st.markdown("### 📚 Document Library")
    uploaded = st.file_uploader("Upload PDF documents", type=["pdf"], accept_multiple_files=True)
    if st.button("⚡ Build Search Index"):
        if not uploaded:
            st.warning("Please upload at least one PDF first.")
        else:
            with st.spinner("Extracting text and generating embeddings..."):
                store = build_index(uploaded)
            if store is None:
                st.error("No readable text found. The PDFs may be scanned images.")
            else:
                st.session_state["store"] = store
    st.markdown("---")
    method = st.radio("Search method", ["Semantic (Transformer + FAISS)", "TF-IDF (Keyword baseline)"])
    st.markdown("---")
    st.caption(f"Model: {MODEL_NAME}\n\nChunk size: {CHUNK_WORDS} words\n\nOverlap: {OVERLAP_WORDS} words\n\nResults: top {TOP_K}")

store = st.session_state.get("store")

# ---------------------------------------------------------------- Metrics
c1, c2, c3 = st.columns(3)
c1.markdown(metric_card("Documents Indexed", store["doc_count"] if store else 0), unsafe_allow_html=True)
c2.markdown(metric_card("Indexed Chunks", len(store["chunks"]) if store else 0), unsafe_allow_html=True)
c3.markdown(metric_card("Embedding Dimension", store["dim"] if store else "-", blue=True), unsafe_allow_html=True)

if store:
    st.markdown(
        f'<div class="success-box">✅ Index ready: {store["doc_count"]} document(s) and '
        f'{len(store["chunks"])} chunks are searchable.</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- Search
st.markdown('<div class="section-title">Ask a question</div>', unsafe_allow_html=True)
with st.form("search_form"):
    col_a, col_b = st.columns([5, 1])
    query = col_a.text_input("Query", placeholder="e.g. How does a router determine the best path?",
                             label_visibility="collapsed")
    submitted = col_b.form_submit_button("🔎 Search")

if not store:
    st.markdown(
        '<div class="empty-box"><div class="icon">📂</div><h3>No documents indexed yet</h3>'
        "<p>Upload one or more PDFs in the sidebar and click <b>Build Search Index</b> to begin.</p></div>",
        unsafe_allow_html=True,
    )
elif submitted:
    if not query.strip():
        st.warning("Please type a search query.")
    else:
        with st.spinner("Searching..."):
            if method.startswith("Semantic"):
                results = semantic_search(query.strip(), store)
            else:
                results = tfidf_search(query.strip(), store)
        label = "Semantic" if method.startswith("Semantic") else "TF-IDF"
        st.markdown(f'<div class="section-title">Top {TOP_K} results ({label})</div>', unsafe_allow_html=True)
        if not results:
            st.markdown(
                '<div class="empty-box"><div class="icon">🤷</div><h3>No matching passages</h3>'
                "<p>No keyword overlap was found. Try the semantic method or rephrase the query.</p></div>",
                unsafe_allow_html=True,
            )
        else:
            for rank, (idx, score) in enumerate(results, start=1):
                st.markdown(result_card(rank, store["chunks"][idx], score, label), unsafe_allow_html=True)
else:
    st.markdown(
        '<div class="empty-box"><div class="icon">💡</div><h3>Ready to search</h3>'
        "<p>Type a natural-language question above and press <b>Search</b>.</p></div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- Footer
st.markdown(
    '<div class="footer">Semantic Search Engine · B.Tech Deep Learning Project · '
    "Built with Sentence-Transformers, FAISS, PyMuPDF and Streamlit</div>",
    unsafe_allow_html=True,
)
