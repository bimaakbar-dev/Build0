#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Opsional Fase D: Wikipedia -> Q&A generated (bukan prosa mentah).

Ambil artikel pendek Wikipedia Indonesia, ambil 1-2 kalimat pertama, lalu
buat contoh:
  <|user|> apa itu {judul}? <|rel|> {kalimat pertama} <|end|>
  <|user|> jelaskan {judul} singkat <|rel|> {kalimat pertama} <|end|>

Output: data/wiki_qa_generated.txt
Catatan lisensi Wikipedia CC BY-SA; simpan atribusi sumber. Fase ini JANGAN
dicampur ke stage 1-3 sebelum bahasa dasar stabil.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "wiki_qa_generated.txt"
SOURCES = ROOT / "data" / "wiki_sources.json"

DEFAULT_TITLES = ["Bahasa Indonesia", "Bandung", "Jakarta", "Surabaya",
                  "Yogyakarta", "Indonesia", "Buku", "Kopi", "Sekolah"]


def fetch_extract(title: str) -> str:
    url = ("https://id.wikipedia.org/w/api.php?action=query&titles="
           + urllib.request.quote(title)
           + "&prop=extracts&format=json&explaintext=1")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "build0-wiki-qa"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        pages = data.get("query", {}).get("pages", {})
        return next(iter(pages.values())).get("extract", "")
    except Exception as exc:
        print(f"[wiki] gagal {title}: {type(exc).__name__}: {exc}")
        return ""


def short_fact(extract: str) -> str:
    text = re.sub(r"\s+", " ", extract).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    picked = [s for s in sentences if len(s) > 30 and "==" not in s]
    return picked[0][:300] if picked else ""


def main() -> int:
    lines = []
    sources = []
    for title in DEFAULT_TITLES:
        fact = short_fact(fetch_extract(title))
        if not fact:
            continue
        lines.append(f"<|user|> apa itu {title.lower()}? <|rel|> {fact} <|end|>")
        lines.append(f"<|user|> jelaskan {title.lower()} singkat <|rel|> {fact} <|end|>")
        sources.append({"title": title, "url": f"https://id.wikipedia.org/wiki/{urllib.request.quote(title.replace(' ', '_'))}",
                        "license": "CC BY-SA"})
    OUT.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    SOURCES.write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[wiki] Q&A dibuat: {len(lines)} baris -> {OUT.name}; sumber -> {SOURCES.name}")
    print("[wiki] JANGAN campur ke stage 1-3; ini kandidat Fase D.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
