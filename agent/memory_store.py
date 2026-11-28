#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build0 (from scratch) - Memori jangka panjang ringan (SQLite murni).

Tabel:
  - facts                  : fakta/preferensi pengguna (subject, predicate, object)
  - conversation_summaries : ringkasan percakapan penting
  - notes                  : catatan lokal untuk tool [NOTE_SAVE] / [NOTE_READ]

Pencarian memakai TF-IDF sederhana yang dihitung dengan Python murni
(tanpa numpy/scikit/chromadb) agar tetap cepat & hemat RAM di T612.

Tidak ada dependensi eksternal.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent / "memory.sqlite3"

_STOPWORDS = {
    "dan", "atau", "yang", "di", "ke", "dari", "dengan", "untuk", "pada",
    "aku", "saya", "kamu", "dia", "nya", "ini", "itu", "adalah", "juga",
    "sangat", "lebih", "tidak", "bukan", "ya", "nih", "deh", "dong", "kok",
    "kalau", "jika", "lalu", "jadi", "the", "is", "of", "to", "and", "for",
    "in", "on", "it", "my", "your", "i", "you", "a", "an",
}
_PATTERNS = [
    (r"(?:nama\s+saya|nama\s+aku)\s*(?:adalah|:|=)?\s*(.+)", "nama"),
    (r"aku\s+(?:bernama|nama)\s*(.+)", "nama"),
    (r"(?:saya|aku)\s+tinggal\s+di\s+(.+)", "tempat_tinggal"),
    (r"(?:saya|aku)\s+suka\s+(.+)", "suka"),
    (r"(?:saya|aku)\s+tidak\s+suka\s+(.+)", "tidak_suka"),
    (r"(?:saya|aku)\s+kerja\s+sebagai\s+(.+)", "pekerjaan"),
    (r"(?:ingat|simpan|catat)\s+(?:kan\s+|lah\s+)?(?:bahwa\s+|:)?\s*(.+)", "catatan"),
]
_CLAUSE_SPLIT = re.compile(r"\s+(?:dan|lalu|juga|tapi|tetapi|karena|ya|nih|deh|dong)\b", re.I)
_TRAILING = re.compile(r"[\s.,!?;:]+$")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, db_path: str | Path = DEFAULT_DB):
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object TEXT NOT NULL,
                    text TEXT DEFAULT '',
                    tags TEXT DEFAULT '',
                    source TEXT DEFAULT 'chat',
                    importance REAL DEFAULT 1.0,
                    hits INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(subject, predicate)
                );
                CREATE TABLE IF NOT EXISTS conversation_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_text TEXT NOT NULL,
                    reply_text TEXT DEFAULT '',
                    tags TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(title)
                );
                CREATE INDEX IF NOT EXISTS idx_facts_updated ON facts(updated_at);
                CREATE INDEX IF NOT EXISTS idx_notes_title ON notes(title);
                """
            )

    # ---------------------------------- tulis
    def add_fact(self, subject: str, predicate: str, obj: str, text: str = "",
                 tags=None, source: str = "chat", importance: float = 1.0) -> bool:
        subject = (subject or "user").strip().lower()
        predicate = (predicate or "catatan").strip().lower()
        obj = (obj or "").strip()
        if not obj:
            return False
        tag_str = " ".join(tags) if isinstance(tags, (list, tuple, set)) else str(tags or "")
        ts = _now()
        row = self.conn.execute(
            "SELECT id FROM facts WHERE subject=? AND predicate=?", (subject, predicate)
        ).fetchone()
        with self.conn:
            if row:
                self.conn.execute(
                    """UPDATE facts SET object=?, text=?, tags=?, source=?, importance=?, updated_at=?
                       WHERE id=?""",
                    (obj, text or obj, tag_str, source, importance, ts, row["id"]),
                )
                return False
            self.conn.execute(
                """INSERT INTO facts
                   (subject,predicate,object,text,tags,source,importance,hits,created_at,updated_at)
                   VALUES (?,?,?,?,?,?,?,0,?,?)""",
                (subject, predicate, obj, text or obj, tag_str, source, importance, ts, ts),
            )
        return True

    def add_summary(self, user_text: str, reply_text: str = "", tags=None) -> None:
        tag_str = " ".join(tags) if isinstance(tags, (list, tuple, set)) else str(tags or "")
        with self.conn:
            self.conn.execute(
                """INSERT INTO conversation_summaries (user_text,reply_text,tags,created_at)
                   VALUES (?,?,?,?)""",
                ((user_text or "")[:500], (reply_text or "")[:500], tag_str[:200], _now()),
            )
            self.conn.execute(
                """DELETE FROM conversation_summaries WHERE id NOT IN (
                       SELECT id FROM conversation_summaries ORDER BY id DESC LIMIT 150
                   )"""
            )

    # [UPGRADE-FASE-3] Titik perluasan tool: catatan dipakai [NOTE_SAVE]/[NOTE_READ].
    #                  Tambahkan tool pembaca file/jadwal di sini bila diperlukan.
    def save_note(self, title: str, content: str) -> str:
        title = (title or "catatan").strip()[:80] or "catatan"
        ts = _now()
        with self.conn:
            self.conn.execute(
                """INSERT INTO notes (title,content,created_at,updated_at) VALUES (?,?,?,?)
                   ON CONFLICT(title) DO UPDATE SET content=excluded.content, updated_at=excluded.updated_at""",
                (title, content[:20000], ts, ts),
            )
        return f"Catatan '{title}' tersimpan ({len(content)} karakter)."

    def read_note(self, title: str | None = None) -> str:
        if title:
            row = self.conn.execute(
                "SELECT * FROM notes WHERE title=?", (title.strip(),)
            ).fetchone()
            return row["content"] if row else f"Catatan '{title}' tidak ada."
        rows = self.conn.execute(
            "SELECT title, content FROM notes ORDER BY updated_at DESC LIMIT 8"
        ).fetchall()
        if not rows:
            return "Belum ada catatan tersimpan."
        return "\n".join(f"- {r['title']}: {r['content'][:160]}" for r in rows)

    def extract_and_store(self, user_text: str, reply_text: str = "") -> int:
        clean = (user_text or "").strip()
        if not clean:
            return 0
        found = 0
        for pattern, predicate in _PATTERNS:
            m = re.search(pattern, clean.lower(), re.UNICODE)
            if not m:
                continue
            value = _TRAILING.sub("", _CLAUSE_SPLIT.split(m.group(1), 1)[0]).strip()
            value = re.sub(r"\s+", " ", value)
            if 0 < len(value) <= 160 and value not in {"itu", "ini", "aja", "saja"}:
                if self.add_fact("user", predicate, value, text=clean, tags=self._tokens(clean)[:12]):
                    found += 1
            if found >= 3:
                break
        self.add_summary(clean, reply_text, self._tokens(clean)[:12])
        return found

    # ---------------------------------- baca & cari
    @staticmethod
    def _tokens(text: str) -> list[str]:
        words = re.findall(r"[\w]+", (text or "").lower(), re.UNICODE)
        return [w for w in words if len(w) > 1 and w not in _STOPWORDS]

    @staticmethod
    def _recency_bonus(ts: str) -> float:
        try:
            days = (datetime.now().astimezone() - datetime.fromisoformat(ts)).total_seconds() / 86400.0
            return max(0.0, 2.0 - days / 30.0)
        except (ValueError, TypeError):
            return 0.0

    def search(self, query: str, limit: int = 5) -> list[sqlite3.Row]:
        q_tokens = set(self._tokens(query))
        if not q_tokens:
            return []
        rows = self.conn.execute("SELECT * FROM facts").fetchall()
        docs, df = [], Counter()
        for row in rows:
            tokens = self._tokens(" ".join(
                str(row[k] or "") for k in ("subject", "predicate", "object", "text", "tags")
            ))
            tf = Counter(tokens)
            docs.append((row, tf))
            for token in tf:
                df[token] += 1
        n_docs = max(1, len(docs))
        scored = []
        for row, tf in docs:
            score = 0.0
            for token in q_tokens:
                if tf[token]:
                    idf = math.log((n_docs + 1) / (df[token] + 1)) + 1.0
                    score += (1.0 + math.log(tf[token])) * idf
            if score <= 0:
                continue
            score += float(row["importance"] or 1.0) * 0.5
            score += min(int(row["hits"] or 0), 20) * 0.02
            score += self._recency_bonus(row["updated_at"])
            scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        selected = [row for _, row in scored[: max(1, limit)]]
        if selected:
            ids = [row["id"] for row in selected]
            with self.conn:
                self.conn.execute(
                    "UPDATE facts SET hits=hits+1 WHERE id IN (%s)" % ",".join("?" for _ in ids),
                    ids,
                )
        return selected

    @staticmethod
    def format_fact(row: sqlite3.Row) -> str:
        return f"- {row['subject']} · {str(row['predicate']).replace('_', ' ')}: {row['object']}"

    def get_context(self, query: str = "", limit: int = 3, max_chars: int = 500) -> str:
        rows = self.search(query, limit) if (query or "").strip() else self.recent(limit)
        if not rows:
            return ""
        block = "[MEMORI] " + " | ".join(str(r["object"]) for r in rows)
        return block[:max_chars]

    def recent(self, limit: int = 5) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM facts ORDER BY updated_at DESC LIMIT ?", (max(1, limit),)
        ).fetchall()

    def stats(self) -> dict:
        def count(table: str) -> int:
            return self.conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"]
        return {
            "facts": count("facts"),
            "summaries": count("conversation_summaries"),
            "notes": count("notes"),
            "db_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
            "path": str(self.db_path),
        }

    def forget(self, subject: str) -> int:
        with self.conn:
            cur = self.conn.execute("DELETE FROM facts WHERE subject=?", (subject.lower(),))
        return cur.rowcount

    def close(self) -> None:
        try:
            self.conn.commit()
        finally:
            self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build0 - memori SQLite lokal")
    p.add_argument("--db", default=str(DEFAULT_DB))
    p.add_argument("--search", metavar="QUERY")
    p.add_argument("--add", metavar="TEKS")
    p.add_argument("--subject", default="user")
    p.add_argument("--predicate", default="catatan")
    p.add_argument("--note", metavar="JUDUL")
    p.add_argument("--content", default="")
    p.add_argument("--read-note", metavar="JUDUL", nargs="?", const="")
    p.add_argument("--list", action="store_true")
    p.add_argument("--stats", action="store_true")
    args = p.parse_args(argv)

    store = MemoryStore(args.db)
    try:
        if args.add:
            store.add_fact(args.subject, args.predicate, args.add, text=args.add,
                           tags=store._tokens(args.add), source="cli")
            print("Fakta disimpan.")
        if args.note:
            print(store.save_note(args.note, args.content))
        if args.read_note is not None:
            print(store.read_note(args.read_note or None))
        if args.search:
            results = store.search(args.search, 8)
            print("\n".join(store.format_fact(r) for r in results) or "Tidak ada yang cocok.")
        if args.list:
            print("\n".join(store.format_fact(r) for r in store.recent(20)))
        if args.stats or not (args.add or args.search or args.note or args.read_note is not None or args.list):
            print(json.dumps(store.stats(), ensure_ascii=False, indent=2))
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
