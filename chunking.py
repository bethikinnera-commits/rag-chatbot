from langchain.text_splitter import RecursiveCharacterTextSplitter

def chunk_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = []

    for doc in documents:
        texts = splitter.split_text(doc["text"])

        for chunk in texts:
            chunks.append({
                "content": chunk,
                "metadata": {
                    "source": doc["source"],
                    "page": doc["page"]
                }
            })

    return chunks