"""Store and search transcript parts in one SQLite file with sqlite-vec."""

import sqlite3
from contextlib import closing
from pathlib import Path

from core.embeddings import embed_documents, embed_query
from utils.text import split_text

DATABASE = Path("vector_db") / "transcripts.sqlite3"


def _connect() -> sqlite3.Connection:
    """Open a new connection per operation, because requests run in different threads."""
    import sqlite_vec

    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE, timeout=30)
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


def build_vector_store(transcript: str) -> None:
    """Replace the stored transcript with this one. The old one survives any failure."""
    from sqlite_vec import serialize_float32

    parts = split_text(transcript, size=500, overlap=50) or ["No transcript available."]
    vectors = embed_documents(parts)
    rows = [
        (position, serialize_float32(vector), part)
        for position, (part, vector) in enumerate(zip(parts, vectors, strict=True))
    ]
    with closing(_connect()) as connection, connection:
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


def search_transcript(question: str, k: int = 4) -> list[str]:
    """Return the k best parts, in the order they appear in the video."""
    from sqlite_vec import serialize_float32

    vector = serialize_float32(embed_query(question))
    with closing(_connect()) as connection:
        rows = connection.execute(
            "SELECT position, text FROM transcript_parts WHERE embedding MATCH ? AND k = ?",
            (vector, k),
        ).fetchall()
    return [text for _, text in sorted(rows)]
