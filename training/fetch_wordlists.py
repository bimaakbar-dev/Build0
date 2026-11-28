#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Opsional: ambil kosakata dari internet lalu merge ke data/templates/words.json.

Sumber aman:
- Wikipedia API (judul + teks pendek) untuk kata/istilah.
- KBBI seed lokal (kalau internet/KBBI tidak tersedia, pakai words.json).

Tidak membuat contoh hardcoded. Hasilnya tetap slot kosakata; template +
generator yang membuat kalimat. Kalau internet gagal, fallback pakai data lokal.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORDS_PATH = ROOT / "data" / "templates" / "words.json"

STOP = {
    "dan", "atau", "yang", "di", "ke", "dari", "dengan", "untuk", "pada", "ini", "itu",
    "adalah", "sebagai", "akan", "telah", "oleh", "karena", "dalam", "tidak", "juga",
    "tersebut", "ada", "orang", "bahasa", "indonesia", "bahwa", "saat", "menjadi",
}


def fetch_json(url: str, timeout: int = 30) -> dict | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "build0-wordlist"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"[fetch] gagal {url}: {type(exc).__name__}: {exc}")
        return None


def words_from_wikipedia(title: str) -> list[str]:
    url = ("https://id.wikipedia.org/w/api.php?action=query&titles="
           + urllib.request.quote(title)
           + "&prop=extracts&format=json&explaintext=1")
    data = fetch_json(url)
    if not data:
        return []
    pages = data.get("query", {}).get("pages", {})
    texts = [p.get("extract", "") for p in pages.values()]
    words = re.findall(r"[a-zA-ZÀ-ÿ]+", " ".join(texts).lower())
    result = [w for w in words if len(w) > 3 and w not in STOP]
    seen = set()
    ordered = []
    for word in result:
        if word not in seen:
            seen.add(word)
            ordered.append(word)
    return ordered[:200]


def main() -> int:
    titles = ["Bahasa Indonesia", "Kamus", "Tata bahasa", "Bahasa", "Sastra Indonesia"]
    base = json.loads(WORDS_PATH.read_text(encoding="utf-8"))
    added = []
    for title in titles:
        added.extend(words_from_wikipedia(title))
    cats = base.setdefault("kategori", {})
    existing = {w.lower() for values in cats.values() for w in values}
    fresh = sorted({w for w in added if w.lower() not in existing})[:500]
    cats.setdefault("wikipedia_seed", []).extend(fresh)
    base["kata_dasar"] = sorted(set(base.get("kata_dasar", [])) | set(fresh))
    WORDS_PATH.write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[fetch] tambahan kosakata: {len(fresh)} (fallback lokal tetap aman)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
