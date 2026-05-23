import os
from utils import extract_text_from_pdf, build_faiss_index, save_index

PDF_FOLDER = r"C:\Users\sunch\RAG chatbot\data"


def load_pdfs():
    all_docs = {}

    for file in os.listdir(PDF_FOLDER):
        if file.endswith(".pdf"):
            path = os.path.join(PDF_FOLDER, file)
            print("Processing:", file)

            pages = extract_text_from_pdf(path)
            all_docs[file] = pages

    return all_docs


if __name__ == "__main__":
    docs = load_pdfs()

    print("Total PDFs:", len(docs))

    index, metadata = build_faiss_index(docs)

    save_index(index, metadata)

    print("✅ Vector DB created successfully!")