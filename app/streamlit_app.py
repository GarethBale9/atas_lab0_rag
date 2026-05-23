import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful student assistant. Answer only from the context.
If the context does not contain the answer, say that the documents do not contain enough information.

Context:
{context}

Question: {question}

Answer:"""
)

@st.cache_resource(show_spinner="Building vector index...")
def build_retriever():
    docs = []
    for path in DATA_DIR.glob("**/*"):
        if path.suffix.lower() == ".md" or path.suffix.lower() == ".txt":
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
        elif path.suffix.lower() == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    db = FAISS.from_documents(chunks, embeddings)
    return db.as_retriever(search_kwargs={"k": 4})

st.set_page_config(page_title="Student Helper RAG", page_icon="🎓")
st.title("🎓 Student Helper RAG")
st.caption("Lab 0 project: retrieval-augmented assistant for course/lab questions")

if not os.getenv("OPENAI_API_KEY"):
    st.warning("Add OPENAI_API_KEY to .env before asking questions.")

question = st.text_input("Ask a question about the lab requirements")

if question:
    retriever = build_retriever()
    retrieved_docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = PROMPT | llm
    answer = chain.invoke({"context": context, "question": question}).content

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Sources")
    for i, doc in enumerate(retrieved_docs, 1):
        source = doc.metadata.get("source", "unknown")
        st.markdown(f"**Source {i}:** `{source}`")
        st.write(doc.page_content[:600] + ("..." if len(doc.page_content) > 600 else ""))
