#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build0 - Guard berbasis data, bukan if/else.

Tidak ada string jawaban di kode Python. Semua contoh intent + jawaban
diambil dari data/guard_intents.jsonl. Kalau pertanyaan mirip dengan
contoh di atas ambang kemiripan, jawaban diambil dari contoh terdekat.
Kalau tidak mirip, kembalikan None dan biarkan model yang menjawab.

Ini "training wheel": dipakai sampai model cukup andal, lalu bisa dimatikan
lewat --no-guard. Pemakaiannya dicatat ke logs/guard_usage.jsonl.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "guard_intents.jsonl"
USAGE_LOG = ROOT / "logs" / "guard_usage.jsonl"

_STOP = {
    "dan", "atau", "yang", "di", "ke", "dari", "dengan", "untuk", "pada",
    "aku", "saya", "kamu", "nya", "ini", "itu", "adalah", "ya", "nih",
    "the", "is", "are", "of", "to", "and", "for", "a", "an",
}


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[\w]+", (text or "").lower(), re.UNICODE)
            if len(w) > 1 and w not in _STOP]


class IntentGuard:
    def __init__(self, path: str | Path = DEFAULT_DATA, threshold: float = 0.38):
        rows = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            rows.append((obj["user"], obj["rel"]))
        if not rows:
            raise ValueError(f"Guard dataset kosong: {path}")
        self.rows = rows
        self.threshold = threshold

        docs = [Counter(_tokens(u)) for u, _ in rows]
        self.df = Counter()
        for doc in docs:
            for token in doc:
                self.df[token] += 1

    def vector(self, text: str) -> dict[str, float]:
        counts = Counter(_tokens(text))
        vec = {}
        for token, count in counts.items():
            idf = math.log((len(self.rows) + 1) / (self.df[token] + 1)) + 1.0
            vec[token] = (1.0 + math.log(count)) * idf
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    def answer(self, text: str) -> str | None:
        query = self.vector(text)
        if not query:
            return None
        best_score, best_index = 0.0, -1
        for index, answer_vec in enumerate(self._row_vectors):
            score = sum(value * answer_vec.get(token, 0.0) for token, value in query.items())
            if score > best_score:
                best_score, best_index = score, index
        if best_index < 0 or best_score < self.threshold:
            return None
        return self.rows[best_index][1]

    @property
    def _row_vectors(self):
        if not hasattr(self, "_cached_vectors"):
            self._cached_vectors = [self.vector(u) for u, _ in self.rows]
        return self._cached_vectors


@lru_cache(maxsize=4)
def get_guard(path: str = str(DEFAULT_DATA), threshold: float = 0.38) -> IntentGuard:
    return IntentGuard(path, threshold)


def guard_answer(text: str, threshold: float = 0.38) -> str | None:
    return get_guard(threshold=threshold).answer(text)


def log_usage(user_text: str, answer: str) -> None:
    try:
        USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
        with USAGE_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                "user": user_text[:200], "answer": answer[:200],
            }, ensure_ascii=False) + "\n")
    except OSError:
        pass


if __name__ == "__main__":
    for sample in ["siapa kamu?", "who are you", "coba apa saja yg kamu bisa?",
                   "jam berapa", "hitung 12 kali 8", "aku tidak paham"]:
        print(f"{sample:35s} -> {guard_answer(sample)}")
