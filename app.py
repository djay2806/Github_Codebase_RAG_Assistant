"""Streamlit UI for the GitHub Codebase RAG Assistant (Phase 1)."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.rag_pipeline import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_LLM_MODEL,
    ask_codebase,
    create_vectorstore,
    split_code_documents,
)
from src.repo_loader import extract_repo_name, load_github_repo

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CLONE_DIR = BASE_DIR / "cloned_repos"
CHROMA_DIR = BASE_DIR / DEFAULT_CHROMA_DIR

st.set_page_config(
    page_title="GitHub Codebase RAG Assistant",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 GitHub Codebase RAG Assistant")
st.caption("Phase 1 — Clone a GitHub repo, index source code in ChromaDB, and ask questions with Gemini + LangChain.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "repo_stats" not in st.session_state:
    st.session_state.repo_stats = None

with st.sidebar:
    st.header("1. Configuration")
    api_key = st.text_input(
        "Google API Key",
        value=os.getenv("GOOGLE_API_KEY", ""),
        type="password",
        help="Get a key from Google AI Studio or set GOOGLE_API_KEY in .env",
    )

    repo_url = st.text_input(
        "GitHub Repository URL",
        placeholder="https://github.com/owner/repo",
    )

    with st.expander("Advanced Settings"):
        branch = st.text_input(
            "Branch (optional)",
            value="",
            placeholder="Auto-detect (main / master)",
        )
        llm_model = st.selectbox(
            "Gemini Model",
            options=["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"],
            index=0,
        )
        top_k = st.slider("Retrieved Chunks (k)", min_value=2, max_value=10, value=5)

    index_clicked = st.button("Clone & Index Repository", type="primary", use_container_width=True)

    if index_clicked:
        if not api_key.strip():
            st.error("Please provide your Google API Key.")
        elif not repo_url.strip():
            st.error("Please enter a GitHub repository URL.")
        else:
            try:
                repo_name = extract_repo_name(repo_url)
                with st.status(f"Indexing `{repo_name}`...", expanded=True) as status:
                    st.write("Cloning repository & loading source files with LangChain `GitLoader`...")
                    docs = load_github_repo(
                        repo_url=repo_url,
                        base_dir=CLONE_DIR,
                        branch=branch or None,
                    )
                    if not docs:
                        status.update(label="No supported code files found.", state="error")
                        st.warning("This repository does not contain any supported source code files.")
                    else:
                        st.write(f"Loaded {len(docs)} code files. Splitting into chunks...")
                        chunks = split_code_documents(docs)

                        st.write(f"Generating Gemini embeddings for {len(chunks)} chunks & storing in ChromaDB...")
                        vectorstore = create_vectorstore(
                            chunks=chunks,
                            api_key=api_key.strip(),
                            collection_name=repo_name,
                            persist_directory=CHROMA_DIR,
                        )

                        st.session_state.vectorstore = vectorstore
                        st.session_state.repo_stats = {
                            "repo_name": repo_name,
                            "files": len(docs),
                            "chunks": len(chunks),
                        }
                        st.session_state.messages = []
                        status.update(label="Repository indexed successfully!", state="complete")
            except Exception as exc:
                st.error(f"Failed to index repository: {exc}")

    if st.session_state.repo_stats:
        stats = st.session_state.repo_stats
        st.divider()
        st.subheader("Indexed Repository")
        st.markdown(f"**Repo:** `{stats['repo_name']}`")
        col1, col2 = st.columns(2)
        col1.metric("Code Files", stats["files"])
        col2.metric("Code Chunks", stats["chunks"])

if st.session_state.vectorstore is None:
    st.info("👈 Enter your Google API Key and a GitHub repository URL in the sidebar, then click **Clone & Index Repository** to get started.")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Retrieved Code Snippets"):
                    for i, src in enumerate(msg["sources"], start=1):
                        st.markdown(f"**{i}. `{src['path']}`**")
                        st.code(src["content"], language=None)

    if prompt := st.chat_input("Ask a question about this codebase..."):
        if not api_key.strip():
            st.error("Please enter your Google API Key in the sidebar.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Searching codebase and generating answer..."):
                    try:
                        result = ask_codebase(
                            question=prompt,
                            vectorstore=st.session_state.vectorstore,
                            api_key=api_key.strip(),
                            llm_model=llm_model,
                            top_k=top_k,
                        )
                        answer = result["answer"]
                        sources = [
                            {
                                "path": doc.metadata.get("source", "unknown"),
                                "content": doc.page_content,
                            }
                            for doc in result["sources"]
                        ]
                        st.markdown(answer)
                        if sources:
                            with st.expander("Retrieved Code Snippets"):
                                for i, src in enumerate(sources, start=1):
                                    st.markdown(f"**{i}. `{src['path']}`**")
                                    st.code(src["content"], language=None)

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": sources,
                            }
                        )
                    except Exception as exc:
                        st.error(f"Error generating answer: {exc}")
