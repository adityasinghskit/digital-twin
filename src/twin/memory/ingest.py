from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sqlalchemy import delete

from twin.db.engine import SessionLocal
from twin.db.models import MemoryChunk
from twin.llm import get_embeddings

SUFFIXES = {".md", ".txt", ".pdf"}

# Splits on blank lines first, then lines, then words, to keep ideas whole.
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        content = "\n\n".join(page.extract_text() for page in PdfReader(path).pages)
    else:
        content = path.read_text(encoding="utf-8")
    return content.replace("\x00", "")  # Postgres text can't hold NUL; PDFs sometimes do


def ingest_file(user_id: int, path: Path) -> int:
    """Replace this file's chunks with fresh ones. Returns the number stored."""
    source_id = path.resolve().as_posix()
    chunks = splitter.split_text(read_text(path))
    # The file name goes into the vector, so "my resume" can find resume.pdf.
    vectors = (
        get_embeddings().embed_documents([f"{path.name}\n\n{c}" for c in chunks])
        if chunks else []
    )

    with SessionLocal() as db:  # delete + insert in one commit: never half a document
        db.execute(delete(MemoryChunk).where(
            MemoryChunk.user_id == user_id,
            MemoryChunk.source_type == "document",
            MemoryChunk.source_id == source_id,
        ))
        db.add_all(
            MemoryChunk(
                user_id=user_id,
                source_type="document",
                source_id=source_id,
                chunk_index=i,
                content=content,
                embedding=vector,
                meta={"title": path.name},
            )
            for i, (content, vector) in enumerate(zip(chunks, vectors, strict=True))
        )
        db.commit()
    return len(chunks)


def ingest_path(user_id: int, path: Path) -> None:
    if not path.exists():
        print(f"Not found: {path}")
        return
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for file in files:
        if file.suffix.lower() not in SUFFIXES:
            print(f"  skip  {file.name} (unsupported type)")
            continue
        try:
            n = ingest_file(user_id, file)
            print(f"  ok    {file.name}: {n} chunks" + ("" if n else " (no text found)"))
        except Exception as exc:
            print(f"  FAIL  {file.name}: {exc}")
