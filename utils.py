import os
import fitz
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer

# Optional OCR (safe fallback)
import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

try:
    pytesseract.get_tesseract_version()
    OCR_AVAILABLE = True
except:
    OCR_AVAILABLE = False


# -------------------------
# EMBEDDING MODEL
# -------------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")


# -------------------------
# PDF TEXT EXTRACTION
# -------------------------
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    pages = []

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text()

        # OCR fallback only if needed
        if not text.strip() and OCR_AVAILABLE:
            pix = page.get_pixmap()
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text = pytesseract.image_to_string(img)

        pages.append((page_num + 1, text))

    return pages


# -------------------------
# IMPROVED CHUNKING (IMPORTANT FIX)
# -------------------------
def chunk_text(text, chunk_size=1000, overlap=200):
    sentences = text.split(". ")
    chunks = []
    current = ""

    for s in sentences:
        if len(current) + len(s) < chunk_size:
            current += s + ". "
        else:
            chunks.append(current.strip())
            current = s + ". "

    if current:
        chunks.append(current.strip())

    return chunks


# -------------------------
# BUILD FAISS INDEX
# -------------------------
def build_faiss_index(all_docs):
    texts = []
    metadata = []

    for doc_name, pages in all_docs.items():
        for page_num, text in pages:

            chunks = chunk_text(text)

            for i, chunk in enumerate(chunks):
                texts.append(chunk)

                # 🔥 FIXED METADATA (page accuracy + traceability)
                metadata.append({
                    "source": doc_name,
                    "page": page_num,
                    "chunk_id": i,
                    "text": chunk
                })

    embeddings = embedder.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return index, metadata


# -------------------------
# SAVE INDEX
# -------------------------
def save_index(index, metadata, folder="vectorstore"):
    os.makedirs(folder, exist_ok=True)

    faiss.write_index(index, f"{folder}/faiss.index")

    with open(f"{folder}/meta.pkl", "wb") as f:
        pickle.dump(metadata, f)


# -------------------------
# LOAD INDEX
# -------------------------
def load_index(folder="vectorstore"):
    index = faiss.read_index(f"{folder}/faiss.index")

    with open(f"{folder}/meta.pkl", "rb") as f:
        metadata = pickle.load(f)

    return index, metadata


# -------------------------
# SEARCH (FIXED + BETTER RETRIEVAL)
# -------------------------
def search(query, index, metadata, k=5):
    q_emb = embedder.encode([query]).astype("float32")

    # get more candidates for better accuracy
    distances, indices = index.search(q_emb, k * 3)

    results = []
    used_pages = set()

    for idx in indices[0]:
        item = metadata[idx]

        # avoid duplicate page spam
        key = (item["source"], item["page"])

        if key not in used_pages:
            results.append(item)
            used_pages.add(key)

        if len(results) >= k:
            break

    return results