# GitHub Codebase RAG Assistant

A beginner-friendly **Phase 1** GitHub Codebase RAG Assistant built with **LangChain**, **Google Gemini**, **ChromaDB**, and **Streamlit**.

## Features (Phase 1)
1. Enter any public GitHub repository URL.
2. Shallow-clone the repository locally.
3. Extract `.py` source files.
4. Split Python code into syntax-aware chunks (`RecursiveCharacterTextSplitter`).
5. Generate embeddings with Gemini (`gemini-embedding-001`).
6. Store vectors in a persistent **ChromaDB** collection.
7. Ask natural-language questions and receive grounded answers with source file citations.

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

3. Configure your Google API Key:
   - Copy `.env.example` to `.env` and add your `GOOGLE_API_KEY`, **or** paste it directly into the Streamlit sidebar.

4. Run the Streamlit app:
   ```powershell
   streamlit run app.py
   ```
