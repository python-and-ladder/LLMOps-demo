"""Streamlit UI for the RAG demo."""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from rag import LLM_MODEL, build_chain, build_vectorstore, load_documents

st.set_page_config(page_title="Local RAG Demo", page_icon="📚", layout="wide")
st.title("📚 Local RAG Demo")
st.caption(f"Ollama · {LLM_MODEL} · LangChain · FAISS")

with st.sidebar:
    st.header("1. Index documents")
    uploads = st.file_uploader(
        "Upload PDF / TXT / MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if st.button("Build index", type="primary", disabled=not uploads):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for f in uploads:
                (tmp_dir / f.name).write_bytes(f.getbuffer())
            with st.spinner("Loading and embedding documents…"):
                docs = load_documents(tmp_dir)
                vs = build_vectorstore(docs)
                st.session_state["chain"] = build_chain(vs)
                st.session_state["doc_count"] = len(docs)
        st.success(f"Indexed {st.session_state['doc_count']} document(s).")

    if "chain" in st.session_state:
        st.info(f"Index ready · {st.session_state.get('doc_count', 0)} doc(s)")

st.header("2. Ask a question")
question = st.text_input("Your question", placeholder="What does the document say about…?")
if st.button("Ask", disabled="chain" not in st.session_state or not question):
    with st.spinner("Thinking…"):
        answer = st.session_state["chain"].invoke(question)
    st.markdown("### Answer")
    st.write(answer)

if "chain" not in st.session_state:
    st.info("Upload documents and click **Build index** in the sidebar to begin.")
