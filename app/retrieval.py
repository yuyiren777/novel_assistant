from __future__ import annotations

import os
import re
from pathlib import Path
from typing import List, Optional

from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "storage" / "faiss_db"
UPLOAD_DIR = PROJECT_ROOT / "storage" / "uploads"


def get_embedding(api_key: str) -> ZhipuAIEmbeddings:
    return ZhipuAIEmbeddings(api_key=api_key, model="embedding-2")


def load_text(file_path: str) -> str:
    return Path(file_path).read_text(encoding="utf-8")


def split_text(text: str, chunk_size: int = 300, chunk_overlap: int = 30) -> List[str]:
    normalized = re.sub(r"\s+", "\n", text.strip())
    parts = [part for part in re.split(r"(?<=[\u3002\uff01\uff1f\uff1b])|\n+", normalized) if part.strip()]

    chunks: List[str] = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(current) + len(part) <= chunk_size:
            current += part
            continue
        if current:
            chunks.append(current)
            current = current[-chunk_overlap:] if chunk_overlap else ""
        while len(part) > chunk_size:
            chunks.append(part[:chunk_size])
            part = part[chunk_size - chunk_overlap :]
        current += part

    if current:
        chunks.append(current)
    return chunks


def load_documents(file_path: str) -> List[Document]:
    text = load_text(file_path)
    return load_documents_from_text(text, source=str(file_path))


def load_documents_from_text(text: str, *, source: str) -> List[Document]:
    return [
        Document(page_content=chunk, metadata={"source": source, "chunk": index})
        for index, chunk in enumerate(split_text(text))
    ]


def db_path_for_document(document_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", document_id):
        raise ValueError("Invalid document_id.")
    return DEFAULT_DB_PATH / document_id


def upload_path_for_document(document_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", document_id):
        raise ValueError("Invalid document_id.")
    return UPLOAD_DIR / f"{document_id}.txt"


def create_vectorstore_from_documents(
    *,
    api_key: str,
    documents: List[Document],
    db_path: Path,
    batch_size: int = 20,
) -> tuple[FAISS, int]:
    if not documents:
        raise ValueError("Novel file is empty. Cannot create vector database.")

    db_path = Path(db_path)
    db_path.mkdir(parents=True, exist_ok=True)

    embed = get_embedding(api_key)
    db: Optional[FAISS] = None
    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        if db is None:
            db = FAISS.from_documents(batch, embed)
        else:
            db.add_documents(batch)

    if db is None:
        raise ValueError("Failed to create vector database.")

    db_path.mkdir(parents=True, exist_ok=True)
    db.save_local(str(db_path))
    return db, len(documents)


def create_vectorstore_from_text(
    *,
    api_key: str,
    text: str,
    source: str,
    db_path: Path,
    batch_size: int = 20,
) -> tuple[FAISS, int]:
    return create_vectorstore_from_documents(
        api_key=api_key,
        documents=load_documents_from_text(text, source=source),
        db_path=db_path,
        batch_size=batch_size,
    )


def load_or_create_vectorstore(
    *,
    api_key: str,
    file_path: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
    rebuild: bool = False,
    batch_size: int = 20,
) -> tuple[FAISS, int]:
    embed = get_embedding(api_key)

    if db_path.exists() and not rebuild:
        db = FAISS.load_local(
            str(db_path),
            embed,
            allow_dangerous_deserialization=True,
        )
        return db, 0

    if not file_path:
        raise FileNotFoundError("No local vector database. Please provide a novel txt file first.")

    source = Path(file_path)
    if not source.exists():
        raise FileNotFoundError(f"Novel file not found: {source}")

    return create_vectorstore_from_documents(
        api_key=api_key,
        documents=load_documents(str(source)),
        db_path=db_path,
        batch_size=batch_size,
    )


def retrieve_contexts(db: FAISS, query: str, top_k: int) -> List[Document]:
    retriever = db.as_retriever(search_kwargs={"k": top_k})
    return retriever.invoke(query)
