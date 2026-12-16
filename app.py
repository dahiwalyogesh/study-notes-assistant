import os
import glob

import chromadb
import streamlit as st
from anthropic import Anthropic, APIError
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()


# ---------- 1. Load slow things ONCE (shared by everyone) ----------

def make_chunks(lines, size, overlap):
    chunks = []
    step = size - overlap
    for start in range(0, len(lines), step):
        chunks.append("\n".join(lines[start:start + size]))
        if start + size >= len(lines):
            break
    return chunks


@st.cache_resource
def load_collection():
    client_db = chromadb.PersistentClient(path="notes_db")
    collection = client_db.get_or_create_collection("study_notes")

    ids, documents, metadatas = [], [], []
    for file_name in glob.glob("notes/*.pdf"):
        source = os.path.basename(file_name)          # "notes/x.pdf" -> "x.pdf"
        reader = PdfReader(file_name)
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            lines = [line.strip() for line in text.split("\n") if line.strip()]
            for i, chunk in enumerate(make_chunks(lines, size=4, overlap=1)):
                ids.append(f"{source}-p{page_number}-c{i}")
                documents.append(chunk)
                metadatas.append({"source": source, "page": page_number})

    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return collection


@st.cache_resource
def load_client():
    api_key = os.getenv("ANTHROPIC_API_KEY")          # 1. try .env (my computer)
    if not api_key:
        try:
            api_key = st.secrets["ANTHROPIC_API_KEY"]  # 2. try Streamlit Secrets (cloud)
        except Exception:
            api_key = None                             # 3. no key found anywhere
    if not api_key:
        st.error("API key not found. Add ANTHROPIC_API_KEY to Secrets.")
        st.stop()                                      # 4. stop with a clear message
    return Anthropic(api_key=api_key)


collection = load_collection()
client = load_client()


# ---------- 2. Your RAG function (from Colab) ----------

def ask_notes(question, k=3):
    results = collection.query(query_texts=[question], n_results=k)
    docs = results["documents"][0]
    metas = results["metadatas"][0]

    document = ""
    for doc, meta in zip(docs, metas):
        document += f"<chunk>\n{doc}\n</chunk>\n\n"

    prompt = f"""Answer the question using the chunks inside the <document> tags.
If the chunks answer the question, answer clearly and simply.
If the chunks do not answer the question, say "I don't know."

<document>
{document}
</document>

Question: {question}"""

    try:
        response = client.messages.create(
            model="claude-haiku-5-5",
            max_tokens=1000,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}],
        )
    except APIError as error:
        return f"Sorry, something went wrong: {error}"

    answer = "".join(block.text for block in response.content if block.type == "text")

    if answer.strip().startswith("I don't know"):
        return answer
    sources = sorted({f"{m['source']}, page {m['page']}" for m in metas})
    return answer + "\n\n**Sources:**\n" + "\n".join(f"- {s}" for s in sources)


# ---------- 3. The web page ----------

st.title("📚 Study Notes Assistant")
st.write("Ask a question about my study notes: Python, DSA, GenAI and RAG.")

if "messages" not in st.session_state:          # first visit: an empty chat
    st.session_state.messages = []

for m in st.session_state.messages:              # show the old messages again
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Type your question...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your notes..."):
            answer = ask_notes(question)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})