import streamlit as st
from utils import load_index, search
from transformers import pipeline

# -------------------------
# LOAD VECTOR DB
# -------------------------
index, metadata = load_index()

# -------------------------
# FIXED LLM PIPELINE
# -------------------------
generator = pipeline(
    "text-generation",
    model="google/flan-t5-small"
)

st.set_page_config(page_title="RAG Chatbot", layout="wide")

st.title("📚 RAG PDF Chatbot (FAISS + Open Source)")

if "chat" not in st.session_state:
    st.session_state.chat = []


# -------------------------
# GENERATE ANSWER
# -------------------------
def generate_answer(query, contexts):

    context_text = "\n\n".join([
        f"[{c['source']} | Page {c['page']}]\n{c['text']}"
        for c in contexts
    ])

    prompt = f"""
You are a helpful assistant.
Answer ONLY using the context below.

CONTEXT:
{context_text}

QUESTION:
{query}

Give a clear answer and include source + page number.
"""

    result = generator(
        prompt,
        max_new_tokens=256,
        do_sample=False
    )

    return result[0]["generated_text"]


# -------------------------
# USER INPUT
# -------------------------
query = st.chat_input("Ask from your PDFs...")

if query:
    st.session_state.chat.append(("user", query))

    # Retrieve top-k chunks
    results = search(query, index, metadata, k=5)

    # Generate answer
    answer = generate_answer(query, results)

    st.session_state.chat.append(("bot", answer))

    # -------------------------
    # SHOW RETRIEVED CONTEXT
    # -------------------------
    with st.expander("🔎 Retrieved Context"):
        for r in results:
            st.markdown(f"**📄 {r['source']} | Page {r['page']}**")
            st.write(r["text"][:600])
            st.markdown("---")


# -------------------------
# CHAT HISTORY
# -------------------------
for role, msg in st.session_state.chat:
    if role == "user":
        st.chat_message("user").write(msg)
    else:
        st.chat_message("assistant").write(msg)