#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build generated knowledge Q&A dari `data/knowledge_seed.json` (+ wiki opsional).

Tidak ada kalimat latih hardcoded di kode. Seed adalah data fakta; kalimat
Q&A dibangkitkan. Output bisa digabung ke stage3/komprehensi atau Fase D.

Output: data/stage_3_knowledge_generated.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "data" / "knowledge_seed.json"
WIKI = ROOT / "data" / "stage_3_wiki_generated.txt"
OUT = ROOT / "data" / "stage_3_knowledge_generated.txt"


def fmt(user: str, rel: str) -> str:
    return f"<|user|> {user.strip()} <|rel|> {rel.strip()} <|end|>"


def main() -> int:
    data = json.loads(SEED.read_text(encoding="utf-8"))
    lines = []
    for item in data.get("facts", []):
        title = item["title"].lower()
        fact = item["fact"]
        place = item.get("place", "")
        lines.append(fmt(f"apa itu {title}?", fact))
        lines.append(fmt(f"jelaskan {title} singkat", fact))
        where = f"{item['title']} di {place}." if place else fact
        lines.append(fmt(f"Dimana {item['title']}?", where))
        lines.append(fmt(f"dimana {title}?", where))
    if WIKI.exists():
        lines.extend(l.strip() for l in WIKI.read_text(encoding="utf-8").splitlines() if l.strip())
    seen, ordered = set(), []
    for line in lines:
        if line not in seen:
            seen.add(line)
            ordered.append(line)
    OUT.write_text("\n".join(ordered) + "\n", encoding="utf-8")
    print(f"[knowledge] {len(ordered)} contoh -> {OUT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
