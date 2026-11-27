"""SQLite table of login accounts. Only password hashes are stored (see app/auth.py)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path


class UserRegistry:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def add(self, username: str, password_hash: str) -> bool:
        """Store a new account. Returns False when the username is already taken."""
        with self._connect() as db:
            try:
                db.execute(
                    "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                    (username, password_hash, datetime.now(UTC).isoformat()),
                )
                return True
            except sqlite3.IntegrityError:
                return False

    def password_hash(self, username: str) -> str | None:
        with self._connect() as db:
            row = db.execute("SELECT password_hash FROM users WHERE username = ?", (username,)).fetchone()
        return row[0] if row else None
