"""Store and search transcript parts in one SQLite file with sqlite-vec."""

import re
import sqlite3
from contextlib import closing
from pathlib import Path

from core.embeddings import embed_documents, embed_query
from utils.text import split_text

DATABASE_DIR = Path("vector_db")
PROJECT_ID_RE = re.compile(r"^[a-z0-9]{1,40}$")


def vector_db_path(project_id: str = "cli") -> Path:
    """Return the SQLite vector store path for one validated project id."""
    if not isinstance(project_id, str) or not PROJECT_ID_RE.fullmatch(project_id):
        raise ValueError("Invalid project id.")
    return DATABASE_DIR / f"{project_id}.sqlite3"


def _connect(project_id: str = "cli") -> sqlite3.Connection:
    """Open a new connection per operation, because requests run in different threads."""
    import sqlite_vec

    db_path = vector_db_path(project_id)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, timeout=30)
    try:
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        connection.enable_load_extension(False)
    except AttributeError as exc:
        connection.close()
        raise RuntimeError(
            "This Python cannot load SQLite extensions. Install Python from python.org."
        ) from exc
    return connection


def build_vector_store(transcript: str, project_id: str = "cli") -> None:
    """Replace the stored transcript with this one. The old one survives any failure."""
    from sqlite_vec import serialize_float32

    parts = split_text(transcript, size=500, overlap=50) or ["No transcript available."]
    vectors = embed_documents(parts)
    rows = [
        (position, serialize_float32(vector), part)
        for position, (part, vector) in enumerate(zip(parts, vectors, strict=True))
    ]
    with closing(_connect(project_id)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("DROP TABLE IF EXISTS transcript_parts")
        # The column size must match the model, so the table is created for each transcript.
        connection.execute(
            "CREATE VIRTUAL TABLE transcript_parts USING vec0("
            "position INTEGER PRIMARY KEY, "
            f"embedding FLOAT[{len(vectors[0])}] distance_metric=cosine, "
            "+text TEXT)"
        )
        connection.executemany(
            "INSERT INTO transcript_parts(position, embedding, text) VALUES (?, ?, ?)", rows
        )


def search_transcript(question: str, k: int = 4, project_id: str = "cli") -> list[str]:
    """Return the k best parts, in the order they appear in the video."""
    from sqlite_vec import serialize_float32

    vector = serialize_float32(embed_query(question))
    with closing(_connect(project_id)) as connection:
        rows = connection.execute(
            "SELECT position, text FROM transcript_parts WHERE embedding MATCH ? AND k = ?",
            (vector, k),
        ).fetchall()
    return [text for _, text in sorted(rows)]


def delete_vector_store(project_id: str) -> None:
    """Remove the vector database file for a project if it exists."""
    vector_db_path(project_id).unlink(missing_ok=True)
