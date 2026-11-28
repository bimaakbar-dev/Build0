#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build0 - Generator kurikulum berbasis GRAMMAR (belajar bahasa, bukan hafal kalimat).

Pola dan slot ada di data/templates/grammar.json. Model tidak pernah
melihat aturan ini secara eksplisit; dia hanya melihat banyak kalimat yang
dihasilkan dari kombinasi slot yang berbeda. Itu yang melatih "tata bahasa".

    python training/template_generator.py --count 300
    python training/curriculum_manager.py --generate --count 300   (alias)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))

FORMAT_RE = re.compile(r"^<\|user\|>\s*(.+?)\s*<\|rel\|>\s*(.+?)\s*<\|end\|>$")
PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_]+)\}")


def fmt(user: str, rel: str) -> str:
    return f"<|user|> {user.strip()} <|rel|> {rel.strip()} <|end|>"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower())).strip()


def load_existing(data_dir: Path) -> set[str]:
    """Contoh yang sudah ada, KECUALI file *_generated yang sedang ditulis.
    Supaya generate ulang tidak menyusut karena menyaring file outputnya sendiri."""
    result = set()
    paths = list(data_dir.glob("stage_*.txt")) + list((data_dir / "heldout").glob("*.txt"))
    for path in paths:
        if path.name.endswith("_generated.txt"):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if FORMAT_RE.match(line.strip()):
                result.add(line.strip())
    return result


def generate(data_dir: Path, grammar_path: Path, count: int, seed: int) -> None:
    grammar = json.loads(grammar_path.read_text(encoding="utf-8"))
    constants = dict(grammar.get("constants", {}))
    slots = grammar["slots"]
    templates = grammar["templates"]
    answers = {}

    # Satu sumber kebenaran identitas: data/persona.json
    persona_path = data_dir / "persona.json"
    if persona_path.exists():
        persona = json.loads(persona_path.read_text(encoding="utf-8"))
        answers = persona.get("answers", {})
        constants.update({
            "identity": answers.get("introduce", ""),
            "name_answer": answers.get("name", ""),
            "capability": answers.get("capability", ""),
            "refusal": answers.get("refusal", ""),
            "greeting": answers.get("greeting", ""),
            "thanks": answers.get("thanks", ""),
            "name": persona.get("name", "Rel"),
            "role": persona.get("role", "asisten AI"),
            "owner": persona.get("owner", "Bima"),
        })

    rng = random.Random(seed)
    existing = load_existing(data_dir)

    for stage in (1, 2, 3):
        stage_key = f"stage_{stage}"
        patterns = templates[stage_key]
        produced: list[str] = []
        seen_users: dict[str, str] = {}
        attempts = 0
        max_attempts = count * 40
        while len(produced) < count and attempts < max_attempts:
            attempts += 1
            pattern = rng.choice(patterns)
            chosen: dict[str, object] = {}

            def resolve(match):
                key = match.group(1)
                if key in chosen:
                    return str(chosen[key])
                if key in constants:
                    return str(constants[key])
                if key in slots:
                    value = rng.choice(slots[key])
                    chosen[key] = value
                    return str(value)
                if key in {"sum", "diff", "product", "bigger", "smaller"}:
                    a = int(chosen.get("a", rng.choice(slots["a"])))
                    b = int(chosen.get("b", rng.choice(slots["b"])))
                    if a < b:
                        a, b = b, a
                    chosen["a"], chosen["b"] = a, b
                    values = {
                        "sum": a + b, "diff": a - b, "product": a * b,
                        "bigger": a, "smaller": b,
                    }
                    return str(values[key])
                return match.group(0)

            user = PLACEHOLDER_RE.sub(resolve, pattern["user"])
            rel = PLACEHOLDER_RE.sub(resolve, pattern["rel"])
            # Samakan nilai a/b yang dipilih di user dan rel.
            line = fmt(user, rel)
            if line in existing or line in produced:
                continue
            nu = norm(user)
            # Hindari prompt yang hampir sama dengan jawaban berbeda.
            if nu in seen_users:
                continue
            seen_users[nu] = rel
            produced.append(line)

        target = data_dir / f"stage_{stage}_generated.txt"
        target.write_text("\n".join(sorted(produced)) + "\n", encoding="utf-8")
        print(f"[generate] stage {stage}: {len(produced)} kalimat dari {len(patterns)} pola -> {target.name}")

    # Guard juga turunan dari persona + grammar, bukan daftar hardcode.
    guard_rows = []
    for item in grammar.get("guard", []):
        answer = answers.get(item["answer"], constants.get(item["answer"], ""))
        if answer:
            guard_rows.append({"user": item["user"], "rel": answer})
    if guard_rows:
        guard_path = data_dir / "guard_intents.jsonl"
        guard_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in guard_rows) + "\n",
            encoding="utf-8",
        )
        print(f"[generate] guard: {len(guard_rows)} contoh -> {guard_path.name}")


def main() -> int:
    p = argparse.ArgumentParser(description="Build0 - generator kurikulum grammar")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--grammar", default=None)
    p.add_argument("--count", type=int, default=1000, help="kalimat baru per tahap")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    data_dir = Path(args.data_dir)
    grammar_path = Path(args.grammar) if args.grammar else data_dir / "templates" / "grammar.json"
    generate(data_dir, grammar_path, args.count, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
