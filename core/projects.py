"""Projects, their edit history and background jobs, kept in one SQLite file."""

import json
import os
import queue
import sqlite3
import threading
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, video_path TEXT, result TEXT NOT NULL,
  timeline TEXT, revision INTEGER NOT NULL DEFAULT 0, proposal TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS edits (
  number INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  label TEXT NOT NULL, actor TEXT NOT NULL, before TEXT NOT NULL, after TEXT NOT NULL,
  undone INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS versions (
  id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  name TEXT NOT NULL, timeline TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, project_id TEXT, kind TEXT NOT NULL, payload TEXT NOT NULL,
  status TEXT NOT NULL, stage TEXT NOT NULL DEFAULT '', progress REAL NOT NULL DEFAULT 0,
  result TEXT, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS choices (
  number INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  request TEXT NOT NULL, details TEXT NOT NULL, created_at TEXT NOT NULL
);
"""
MAX_HISTORY = 200


class StaleEdit(Exception):
    """The project changed after the caller last read it."""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Store:
    def __init__(self, path: str | os.PathLike):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._open()) as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(SCHEMA)

    def _open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def _write(self, sql: str, values: tuple = ()) -> int:
        with closing(self._open()) as db:
            return db.execute(sql, values).rowcount

    def _rows(self, sql: str, values: tuple = ()) -> list[dict]:
        with closing(self._open()) as db:
            return [dict(row) for row in db.execute(sql, values)]

    # Projects

    def create_project(self, name: str, video_path: str | None, result: dict, timeline) -> str:
        project_id, time = uuid4().hex, now()
        self._write(
            "INSERT INTO projects (id, name, video_path, result, timeline, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (project_id, name, video_path, json.dumps(result), json.dumps(timeline), time, time),
        )
        return project_id

    def project(self, project_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM projects WHERE id = ?", (project_id,))
        if not rows:
            return None
        project = rows[0]
        for key in ("result", "timeline", "proposal"):
            project[key] = json.loads(project[key]) if project[key] else None
        return project

    def projects(self) -> list[dict]:
        return self._rows(
            "SELECT id, name, created_at, updated_at FROM projects ORDER BY updated_at DESC"
        )

    def rename(self, project_id: str, name: str) -> bool:
        return bool(
            self._write(
                "UPDATE projects SET name = ?, updated_at = ? WHERE id = ?",
                (name, now(), project_id),
            )
        )

    def save_result(self, project_id: str, result: dict) -> None:
        self._write(
            "UPDATE projects SET result = ?, updated_at = ? WHERE id = ?",
            (json.dumps(result), now(), project_id),
        )

    def change_result(self, project_id: str, change) -> dict | None:
        """Let change(result) edit the newest saved result. Nothing can be saved in between."""
        return self._change(project_id, "result", change, ", updated_at = ?", (now(),))

    def change_proposal(self, project_id: str, change) -> dict | None:
        """Let change(proposal) edit the waiting suggestion, if there is still one."""
        return self._change(project_id, "proposal", change)

    def _change(self, project_id: str, column: str, change, more: str = "", values: tuple = ()):
        with closing(self._open()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute(
                    f"SELECT {column} FROM projects WHERE id = ?", (project_id,)
                ).fetchone()
                data = json.loads(row[column]) if row and row[column] else None
                if data is not None:
                    change(data)
                    db.execute(
                        f"UPDATE projects SET {column} = ?{more} WHERE id = ?",
                        (json.dumps(data), *values, project_id),
                    )
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return data

    def delete_project(self, project_id: str) -> bool:
        return bool(self._write("DELETE FROM projects WHERE id = ?", (project_id,)))

    # Edits

    def commit(self, project_id: str, revision: int, timeline: dict, label: str, actor: str) -> int:
        """Save a new timeline as one undoable step. Fails if someone else edited first."""
        with closing(self._open()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute(
                    "SELECT timeline FROM projects WHERE id = ? AND revision = ?",
                    (project_id, revision),
                ).fetchone()
                if row is None:
                    raise StaleEdit("This project changed. Reload it and try again.")
                after = json.dumps(timeline)
                db.execute("DELETE FROM edits WHERE project_id = ? AND undone = 1", (project_id,))
                db.execute(
                    "INSERT INTO edits (project_id, label, actor, before, after, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (project_id, label, actor, row["timeline"], after, now()),
                )
                db.execute(
                    "DELETE FROM edits WHERE project_id = ? AND number NOT IN (SELECT number"
                    " FROM edits WHERE project_id = ? ORDER BY number DESC LIMIT ?)",
                    (project_id, project_id, MAX_HISTORY),
                )
                self._set_timeline(db, project_id, after)
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return revision + 1

    @staticmethod
    def _set_timeline(db: sqlite3.Connection, project_id: str, timeline: str) -> None:
        db.execute(
            "UPDATE projects SET timeline = ?, revision = revision + 1, updated_at = ?"
            " WHERE id = ?",
            (timeline, now(), project_id),
        )

    def step(self, project_id: str, *, undo: bool) -> str | None:
        """Undo or redo one edit. Returns its label, or None when there is nothing to do."""
        order = "DESC" if undo else "ASC"
        with closing(self._open()) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                f"SELECT * FROM edits WHERE project_id = ? AND undone = ? ORDER BY number {order}",
                (project_id, 0 if undo else 1),
            ).fetchone()
            if row:
                db.execute(
                    "UPDATE edits SET undone = ? WHERE number = ?", (int(undo), row["number"])
                )
                self._set_timeline(db, project_id, row["before"] if undo else row["after"])
                # The user took this clip back, or took it again after all.
                for choice in db.execute(
                    "SELECT number, details FROM choices WHERE project_id = ?", (project_id,)
                ).fetchall():
                    details = json.loads(choice["details"])
                    if details.get("edit") == row["number"]:
                        db.execute(
                            "UPDATE choices SET details = ? WHERE number = ?",
                            (json.dumps(details | {"undone": undo}), choice["number"]),
                        )
            db.execute("COMMIT")
        return row["label"] if row else None

    def history(self, project_id: str) -> list[dict]:
        return self._rows(
            "SELECT number, label, actor, undone, created_at FROM edits"
            " WHERE project_id = ? ORDER BY number DESC",
            (project_id,),
        )

    def last_edit(self, project_id: str) -> int | None:
        """The number of the newest edit that is not undone."""
        rows = self._rows(
            "SELECT MAX(number) AS number FROM edits WHERE project_id = ? AND undone = 0",
            (project_id,),
        )
        return rows[0]["number"]

    def save_version(self, project_id: str, name: str, timeline: dict) -> str:
        version_id = uuid4().hex
        self._write(
            "INSERT INTO versions VALUES (?, ?, ?, ?, ?)",
            (version_id, project_id, name, json.dumps(timeline), now()),
        )
        return version_id

    def versions(self, project_id: str) -> list[dict]:
        return self._rows(
            "SELECT id, name, created_at FROM versions WHERE project_id = ?"
            " ORDER BY created_at DESC",
            (project_id,),
        )

    def version(self, project_id: str, version_id: str) -> dict | None:
        rows = self._rows(
            "SELECT timeline FROM versions WHERE id = ? AND project_id = ?",
            (version_id, project_id),
        )
        return json.loads(rows[0]["timeline"]) if rows else None

    def save_choice(self, project_id: str, request: str, details: dict) -> None:
        """What the user did with a clip. It stays on this computer, and goes with the project."""
        self._write(
            "INSERT INTO choices (project_id, request, details, created_at) VALUES (?, ?, ?, ?)",
            (project_id, request, json.dumps(details), now()),
        )

    def choices(self) -> list[dict]:
        rows = self._rows("SELECT * FROM choices ORDER BY number")
        return [{**row, "details": json.loads(row["details"])} for row in rows]

    def set_proposal(self, project_id: str, proposal: dict | None) -> None:
        self._write(
            "UPDATE projects SET proposal = ? WHERE id = ?",
            (json.dumps(proposal) if proposal else None, project_id),
        )

    # Jobs

    def job(self, job_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if not rows:
            return None
        job = rows[0]
        job["payload"] = json.loads(job["payload"])
        job["result"] = json.loads(job["result"]) if job["result"] else None
        return job

    def jobs(self, limit: int = 50) -> list[dict]:
        return self._rows(
            "SELECT id, project_id, kind, status, stage, progress, error, created_at, updated_at"
            " FROM jobs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )


class JobCancelled(Exception):
    pass


class JobRunner:
    """Runs one job at a time: the speech and language models share one small GPU."""

    def __init__(self, store: Store, handlers: dict):
        self.store, self.handlers = store, handlers
        self._queue: queue.Queue[str] = queue.Queue()
        # A job that was running when the server stopped cannot be continued safely.
        store._write(
            "UPDATE jobs SET status = 'failed', updated_at = ?,"
            " error = 'Relent was closed while this was running. Try again.'"
            " WHERE status = 'running'",
            (now(),),
        )
        for row in store._rows("SELECT id FROM jobs WHERE status = 'waiting' ORDER BY created_at"):
            self._queue.put(row["id"])
        threading.Thread(target=self._work, name="relent-jobs", daemon=True).start()

    def start(self, kind: str, payload: dict, project_id: str | None = None) -> str:
        if kind not in self.handlers:
            raise ValueError(f"Unknown job: {kind}")
        job_id, time = uuid4().hex, now()
        self.store._write(
            "INSERT INTO jobs (id, project_id, kind, payload, status, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, 'waiting', ?, ?)",
            (job_id, project_id, kind, json.dumps(payload), time, time),
        )
        self._queue.put(job_id)
        return job_id

    def active(self, kind: str, project_id: str) -> str | None:
        """The job of this kind that is already waiting or running for a project."""
        rows = self.store._rows(
            "SELECT id FROM jobs WHERE kind = ? AND project_id = ?"
            " AND status IN ('waiting', 'running') ORDER BY created_at DESC LIMIT 1",
            (kind, project_id),
        )
        return rows[0]["id"] if rows else None

    def cancel(self, job_id: str) -> bool:
        """A waiting job stops now. A running one stops at its next progress report."""
        return bool(
            self.store._write(
                "UPDATE jobs SET updated_at = ?, status ="
                " CASE status WHEN 'waiting' THEN 'cancelled' ELSE 'cancelling' END"
                " WHERE id = ? AND status IN ('waiting', 'running')",
                (now(), job_id),
            )
        )

    def _finish(self, job_id: str, status: str, result=None, error: str | None = None) -> None:
        self.store._write(
            "UPDATE jobs SET status = ?, result = ?, error = ?, updated_at = ?,"
            " progress = CASE ? WHEN 'done' THEN 1 ELSE progress END WHERE id = ?",
            (status, json.dumps(result) if result else None, error, now(), status, job_id),
        )

    def _work(self) -> None:
        while True:
            job_id = self._queue.get()
            started = self.store._write(
                "UPDATE jobs SET status = 'running', updated_at = ?"
                " WHERE id = ? AND status = 'waiting'",
                (now(), job_id),
            )
            if not started:
                continue

            def report(stage: str, progress: float, job_id: str = job_id) -> None:
                changed = self.store._write(
                    "UPDATE jobs SET stage = ?, progress = ?, updated_at = ?"
                    " WHERE id = ? AND status = 'running'",
                    (stage, min(1.0, max(0.0, progress)), now(), job_id),
                )
                if not changed:
                    raise JobCancelled

            try:
                job = self.store.job(job_id)
                result = self.handlers[job["kind"]](job, report)
                self._finish(job_id, "done", result)
            except JobCancelled:
                self._finish(job_id, "cancelled")
            except Exception as exc:
                self._finish(job_id, "failed", error=str(exc) or "Something went wrong.")
