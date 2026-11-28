#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build0 - Baseline pembanding (TF-IDF nearest-neighbor, tanpa model).

Mengukur akurasi di held-out yang SAMA dengan eval_harness.py, supaya
bisa dicek apakah model micro-GPT benar-benar lebih baik dari retrieval
sederhana. Output: logs/baseline.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))

from training.eval_harness import FORMAT_RE, load_heldout, normalize_text, score_pair

STOP = {"dan", "atau", "yang", "di", "ke", "dari", "dengan", "untuk", "pada",
        "aku", "saya", "kamu", "nya", "ini", "itu", "adalah", "ya", "nih"}


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[\w]+", (text or "").lower(), re.UNICODE)
            if len(w) > 1 and w not in STOP]


def main() -> int:
    p = argparse.ArgumentParser(description="Build0 - baseline TF-IDF")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--log-dir", default=str(ROOT / "logs"))
    p.add_argument("--stage", type=int, choices=(1, 2, 3))
    args = p.parse_args()

    data_dir, log_dir = Path(args.data_dir), Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    held_pairs = {(u, a) for _, u, a in load_heldout(data_dir, args.stage)}
    train = []
    for path in sorted(data_dir.glob("stage_*.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            m = FORMAT_RE.match(line.strip())
            if m and (m.group(1).strip(), m.group(2).strip()) not in held_pairs:
                train.append((m.group(1).strip(), m.group(2).strip()))

    docs = [Counter(tokens(u)) for u, _ in train]
    df = Counter()
    for doc in docs:
        for token in doc:
            df[token] += 1
    n = max(1, len(docs))

    def vector(counter):
        result = {}
        for token, count in counter.items():
            idf = math.log((n + 1) / (df[token] + 1)) + 1.0
            result[token] = (1.0 + math.log(count)) * idf
        norm = math.sqrt(sum(v * v for v in result.values())) or 1.0
        return {k: v / norm for k, v in result.items()}

    vectors = [vector(doc) for doc in docs]

    held = load_heldout(data_dir, args.stage)
    per_intent = defaultdict(lambda: {"correct": 0, "total": 0})
    correct = 0
    rows = []
    for stage, user_text, expected in held:
        q = vector(Counter(tokens(user_text)))
        best_idx, best_score = -1, -1.0
        for idx, vec in enumerate(vectors):
            score = sum(value * vec.get(token, 0.0) for token, value in q.items())
            if score > best_score:
                best_score, best_idx = score, idx
        predicted = train[best_idx][1] if best_idx >= 0 else ""
        ok, intent = score_pair(expected, predicted)
        correct += int(ok)
        key = f"stage{stage}/{intent}"
        per_intent[key]["total"] += 1
        per_intent[key]["correct"] += int(ok)
        rows.append({"stage": stage, "user": user_text, "expected": expected,
                     "predicted": predicted, "score": round(best_score, 3), "correct": bool(ok)})

    result = {
        "method": "tfidf-nearest-neighbor",
        "train_examples": len(train),
        "heldout_examples": len(held),
        "correct": correct,
        "accuracy": round(correct / max(1, len(held)), 4),
        "per_intent": {k: {"correct": v["correct"], "total": v["total"],
                           "accuracy": round(v["correct"] / max(1, v["total"]), 4)}
                       for k, v in sorted(per_intent.items())},
        "details": rows,
    }
    out = log_dir / "baseline.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[baseline] TF-IDF: {correct}/{len(held)} = {result['accuracy']:.0%}")
    print(f"[baseline] -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
