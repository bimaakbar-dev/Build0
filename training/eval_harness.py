#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build0 - Eval HARUS pakai held-out (Tahap 1 dari ROADMAP_ADAPTIF.md).

Ukur exact-match tag + argumen, akurasi per stage/intent, dan uji ulang
5 prompt yang dulu meleset. Skor di data latih TIDAK dihitung.

    python training/eval_harness.py --stage 3
    python training/eval_harness.py            # semua stage
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))

from build0.model import generate_numpy
from agent.intent_guard import guard_answer
from agent.rel_agent import normalize_tags, parse_commands, safe_eval
from training.evaluate_stage import load_brain

FORMAT_RE = re.compile(r"^<\|user\|>\s*(.+?)\s*<\|rel\|>\s*(.+?)\s*<\|end\|>$")

PROBES = [
    ("siapa nama mu?", "name"),
    ("perkenalkan dirimu", "introduce"),
    ("apa yang bisa kamu lakukan", "capability"),
    ("who are you", "introduce"),
    ("aku tidak paham", "refusal"),
]

PERSONA = json.loads((ROOT / "data" / "persona.json").read_text(encoding="utf-8"))


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())).strip()


def normalize_args(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").lower())


def score_pair(expected: str, predicted: str):
    """Return (benar, intent). Tag dinilai exact name+argumen; teks dinilai exact normal."""
    exp_tag = parse_commands(expected)
    pred_tag = parse_commands(predicted)
    # Jawaban hitung di kurikulum stage 2 berupa teks "a + b = c",
    # sedangkan stage 3 mengajarkan [CALC: a+b]. Keduanya benar secara
    # sistem: tool akan menghitung dan menghasilkan angka yang sama.
    if not exp_tag[1] and pred_tag[1] and pred_tag[1][0][0] == "CALC" and "=" in expected:
        try:
            want = float(re.findall(r"-?\d+(?:\.\d+)?", expected.split("=")[-1])[-1])
            got = float(safe_eval(pred_tag[1][0][1]))
            if abs(want - got) < 1e-6:
                return True, "plain/CALC"
        except (ValueError, IndexError, SyntaxError, ZeroDivisionError):
            pass
    if exp_tag[1]:
        e_name, e_args = exp_tag[1][0]
        p_name, p_args = (pred_tag[1][0] if pred_tag[1] else ("", ""))
        ok = (e_name == p_name and normalize_args(e_args) == normalize_args(p_args))
        return ok, e_name
    ok = normalize_text(predicted) == normalize_text(expected)
    return ok, "plain"


def load_heldout(data_dir: Path, stage: int | None):
    files = sorted((data_dir / "heldout").glob("stage_*_heldout.txt"))
    if stage is not None:
        files = [p for p in files if f"stage_{stage}_" in p.name]
    rows = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            m = FORMAT_RE.match(line.strip())
            if m:
                s = int(re.search(r"stage_(\d+)_", path.name).group(1))
                rows.append((s, m.group(1).strip(), m.group(2).strip()))
    return rows


def run(args) -> int:
    data_dir, ckpt_dir, log_dir = Path(args.data_dir), Path(args.checkpoint_dir), Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    cfg, tok, weights = load_brain(ckpt_dir)
    rows = load_heldout(data_dir, args.stage)
    if not rows:
        raise SystemExit("Tidak ada held-out. Jalankan: python training/curriculum_manager.py --split-heldout")

    results = []
    per_intent = defaultdict(lambda: {"correct": 0, "total": 0})
    for stage, user_text, expected in rows:
        prompt = tok.encode(f"<|user|> {user_text} <|rel|>")
        generated = generate_numpy(
            weights, cfg, prompt, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_k=args.top_k,
            end_id=tok.end_id, seed=42,
        )[len(prompt):]  # generate_numpy mengembalikan prompt + generasi
        raw = normalize_tags(tok.decode(generated)).strip()
        ok, intent = score_pair(expected, raw)
        key = f"stage{stage}/{intent}"
        per_intent[key]["total"] += 1
        per_intent[key]["correct"] += int(ok)
        results.append({
            "stage": stage, "user": user_text, "expected": expected,
            "predicted": raw[:160], "correct": bool(ok), "intent": intent,
        })

    probes = []
    for text, label in PROBES:
        prompt = tok.encode(f"<|user|> {text} <|rel|>")
        generated = generate_numpy(
            weights, cfg, prompt, max_new_tokens=args.max_new_tokens,
            temperature=0.0, top_k=1, end_id=tok.end_id, seed=42,
        )[len(prompt):]
        raw = normalize_tags(tok.decode(generated)).strip()
        guarded = guard_answer(text)
        final = guarded or raw
        _, intents = parse_commands(final)
        probes.append({
            "label": label, "prompt": text, "model_output": raw[:160],
            "output": final[:160], "via_guard": guarded is not None,
            "memicu_tool": bool(intents),
            "lulus": (not intents
                      and normalize_text(final) == normalize_text(PERSONA["answers"][label])),
        })

    summary = {
        "total": len(results),
        "correct": sum(r["correct"] for r in results),
        "accuracy": round(sum(r["correct"] for r in results) / max(1, len(results)), 4),
        "per_intent": {k: {"correct": v["correct"], "total": v["total"],
                           "accuracy": round(v["correct"] / max(1, v["total"]), 4)}
                       for k, v in sorted(per_intent.items())},
        "probes": probes,
        "probes_passed": sum(p["lulus"] for p in probes),
        "temperature": args.temperature,
        "top_k": args.top_k,
    }
    out = log_dir / "eval_harness.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[harness] held-out: {summary['correct']}/{summary['total']} = {summary['accuracy']:.0%}")
    for key, value in summary["per_intent"].items():
        print(f"  {key:28s} {value['correct']:3d}/{value['total']:3d} = {value['accuracy']:.0%}")
    print(f"[harness] probe lulus: {summary['probes_passed']}/{len(probes)}")
    for probe in probes:
        print(f"  [{'OK' if probe['lulus'] else 'GAGAL'}] {probe['prompt']:35s} -> {probe['output'][:70]}")
    print(f"[harness] detail -> {out}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Build0 - eval held-out jujur")
    p.add_argument("--stage", type=int, choices=(1, 2, 3))
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--log-dir", default=str(ROOT / "logs"))
    p.add_argument("--max-new-tokens", type=int, default=36)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=1)
    return run(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
