"""Load source code files from a GitHub repository using LangChain's GitLoader."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlparse

from git.exc import GitCommandError
from langchain_community.document_loaders import GitLoader
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".html",
    ".htm",
    ".css",
    ".scss",
    ".sass",
    ".less",
    ".json",
    ".md",
    ".yaml",
    ".yml",
    ".toml",
    ".sql",
    ".sh",
    ".ps1",
    ".java",
    ".kt",
    ".go",
    ".rs",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".cs",
    ".php",
    ".rb",
    ".swift",
}

IGNORED_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Pipfile.lock",
    "Cargo.lock",
}

IGNORED_DIR_PARTS = {
    "node_modules",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "__pycache__",
    "venv",
    ".venv",
    "coverage",
}


def _is_supported_code_file(file_path: str) -> bool:
    """Return True for non-minified, non-lockfile source code and config files."""
    path = Path(file_path)
    if any(part in IGNORED_DIR_PARTS for part in path.parts):
        return False
    name = path.name
    if name in IGNORED_FILENAMES or name.endswith((".min.js", ".min.css")):
        return False
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def extract_repo_name(repo_url: str) -> str:
    """Extract a filesystem-safe 'owner__repo' identifier from a GitHub URL."""
    parsed = urlparse(repo_url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Please enter a valid HTTP/HTTPS GitHub repository URL.")

    path = parsed.path.strip("/")
    if path.endswith(".git"):
        path = path[:-4]

    parts = [p for p in path.split("/") if p]
    if len(parts) < 2:
        raise ValueError(
            "URL must point to a repository, e.g. https://github.com/owner/repo"
        )

    raw_name = f"{parts[0]}__{parts[1]}"
    return re.sub(r"[^a-zA-Z0-9._-]", "_", raw_name)


def load_github_repo(
    repo_url: str,
    base_dir: str | Path = "cloned_repos",
    branch: Optional[str] = None,
) -> List[Document]:
    """Clone (if needed) and load source files from a GitHub repo via LangChain GitLoader."""
    clean_url = repo_url.strip()
    repo_name = extract_repo_name(clean_url)
    target_dir = Path(base_dir) / repo_name
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    branches_to_try = [branch.strip()] if branch and branch.strip() else ["main", "master"]
    last_error: Optional[Exception] = None

    for candidate_branch in branches_to_try:
        try:
            loader = GitLoader(
                repo_path=str(target_dir),
                clone_url=clean_url,
                branch=candidate_branch,
                file_filter=_is_supported_code_file,
            )
            docs = loader.load()
            return [doc for doc in docs if doc.page_content.strip()]
        except GitCommandError as exc:
            last_error = exc

    raise RuntimeError(f"Failed to load repository with GitLoader: {last_error}")
