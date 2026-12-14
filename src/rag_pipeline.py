"""Chunking, Gemini embeddings, ChromaDB storage, and LangChain RAG querying."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_CHROMA_DIR = "chroma_db"

SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions about a GitHub codebase.
Use ONLY the retrieved code snippets below to answer the user's question.
Always reference the relevant file paths (e.g. `src/app.js` or `index.html`) when explaining how the code works.
If the answer is not present in the retrieved context, clearly say so instead of guessing.

Retrieved Code Context:
{context}
"""

EXTENSION_LANGUAGE_MAP = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".jsx": Language.JS,
    ".mjs": Language.JS,
    ".cjs": Language.JS,
    ".ts": Language.TS,
    ".tsx": Language.TS,
    ".html": Language.HTML,
    ".htm": Language.HTML,
    ".md": Language.MARKDOWN,
    ".java": Language.JAVA,
    ".kt": Language.KOTLIN,
    ".go": Language.GO,
    ".rs": Language.RUST,
    ".c": Language.C,
    ".h": Language.C,
    ".cpp": Language.CPP,
    ".hpp": Language.CPP,
    ".cs": Language.CSHARP,
    ".php": Language.PHP,
    ".rb": Language.RUBY,
    ".swift": Language.SWIFT,
    ".ps1": Language.POWERSHELL,
}


def split_code_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """Split Document objects using language-aware LangChain text splitters."""
    splitters: Dict[Optional[Language], RecursiveCharacterTextSplitter] = {}
    chunks: List[Document] = []

    for doc in documents:
        ext = Path(doc.metadata.get("source", "")).suffix.lower()
        language = EXTENSION_LANGUAGE_MAP.get(ext)

        if language not in splitters:
            if language is not None:
                splitters[language] = RecursiveCharacterTextSplitter.from_language(
                    language=language,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            else:
                splitters[None] = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )

        chunks.extend(splitters[language].split_documents([doc]))

    return chunks


def get_embeddings(
    api_key: str,
    model: str = DEFAULT_EMBEDDING_MODEL,
) -> GoogleGenerativeAIEmbeddings:
    """Create a Google Gemini embeddings client."""
    return GoogleGenerativeAIEmbeddings(
        model=model,
        google_api_key=api_key,
    )


def create_vectorstore(
    chunks: List[Document],
    api_key: str,
    collection_name: str,
    persist_directory: str | Path = DEFAULT_CHROMA_DIR,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> Chroma:
    """Embed code chunks and store them in a persistent ChromaDB collection."""
    embeddings = get_embeddings(api_key=api_key, model=embedding_model)
    persist_path = str(Path(persist_directory))

    # Clear existing collection with the same name so re-indexing stays clean.
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_path,
    )
    existing_ids = vectorstore.get().get("ids", [])
    if existing_ids:
        vectorstore.delete(ids=existing_ids)

    if chunks:
        vectorstore.add_documents(chunks)

    return vectorstore


def _format_docs(docs: List[Document]) -> str:
    """Format retrieved chunks with their source file paths."""
    formatted = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        formatted.append(f"--- Snippet {i} ({source}) ---\n{doc.page_content}")
    return "\n\n".join(formatted)


def ask_codebase(
    question: str,
    vectorstore: Chroma,
    api_key: str,
    llm_model: str = DEFAULT_LLM_MODEL,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Retrieve relevant code chunks and generate an answer using Gemini."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return {
            "answer": "No relevant Python code snippets were found in the indexed repository.",
            "sources": [],
        }

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )
    llm = ChatGoogleGenerativeAI(
        model=llm_model,
        google_api_key=api_key,
        temperature=0.2,
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke(
        {
            "context": _format_docs(retrieved_docs),
            "question": question,
        }
    )

    return {
        "answer": answer,
        "sources": retrieved_docs,
    }
