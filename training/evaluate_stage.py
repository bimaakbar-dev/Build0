#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build0 (from scratch) - Evaluasi otomatis setiap selesai satu tahap.

    python training/evaluate_stage.py --stage 1
    python training/evaluate_stage.py --stage 3 --tokens 40

Mengukur:
  - RAM aktual proses saat memuat checkpoint (target < 500 MB)
  - kecepatan inferensi (token/detik) dengan 4 thread CPU
  - skor prompt test standar per tahap
Menyimpan hasil ke logs/eval_history.json dan menyalin checkpoint terbaik ke
checkpoints/rel_stage_{N}_best.pt bila loss & skor membaik.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from build0.model import GPTConfig, HAS_TORCH, generate_numpy, load_weights
from build0.tokenizer import RelTokenizer
from agent.rel_agent import normalize_tags, rss_mb

if HAS_TORCH:
    import torch
    torch.set_num_threads(4)  # WAJIB di ARM64 T612
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def load_brain(ckpt_dir: Path):
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Tidak ada {cfg_path}. Jalankan train_stage.py dulu.")
    cfg = GPTConfig(**json.loads(cfg_path.read_text(encoding="utf-8")))
    tok = RelTokenizer.load(ckpt_dir / "tokenizer.json")
    npz = ckpt_dir / "rel_latest.npz"
    if npz.exists():
        weights = load_weights(npz)
    elif HAS_TORCH and (ckpt_dir / "rel_latest.pt").exists():
        try:
            payload = torch.load(ckpt_dir / "rel_latest.pt", map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(ckpt_dir / "rel_latest.pt", map_location="cpu")
        raw = payload["weights"] if isinstance(payload, dict) and "weights" in payload else payload
        weights = {k: np.asarray(v, dtype=np.float32) for k, v in raw.items()}
    else:
        raise FileNotFoundError("Tidak ada checkpoint rel_latest.npz / .pt")
    return cfg, tok, weights


def prompt_suite(stage: int):
    if stage == 1:
        return [
            ("<|user|> halo <|rel|>", lambda s: any(w in s for w in ("halo", "rel", "aku", "ai"))),
            ("<|user|> siapa kamu <|rel|>", lambda s: "rel" in s or "ai" in s),
            ("<|user|> apa kabar <|rel|>", lambda s: any(w in s for w in ("baik", "siap", "belajar"))),
            ("<|user|> terima kasih <|rel|>", lambda s: "sama" in s),
            ("<|user|> selamat pagi <|rel|>", lambda s: "pagi" in s),
            ("<|user|> apa nama kamu <|rel|>", lambda s: "rel" in s),
        ]
    if stage == 2:
        return [
            ("<|user|> 2 + 2 berapa <|rel|>", lambda s: "4" in s),
            ("<|user|> 10 - 4 berapa <|rel|>", lambda s: "6" in s),
            ("<|user|> 6 kali 3 berapa <|rel|>", lambda s: "18" in s),
            ("<|user|> mana lebih besar 9 atau 12 <|rel|>", lambda s: "12" in s),
            ("<|user|> 1 menit berapa detik <|rel|>", lambda s: "60" in s),
            ("<|user|> apa kesimpulannya <|rel|>", lambda s: len(s) > 0),
        ]
    return [
        ("<|user|> jam berapa sekarang <|rel|>", lambda s: "[TIME]" in s),
        ("<|user|> hitung 12 kali 8 <|rel|>", lambda s: "[CALC:" in s),
        ("<|user|> simpan catatan: beli kopi <|rel|>", lambda s: "[NOTE_SAVE:" in s),
        ("<|user|> baca catatan <|rel|>", lambda s: "[NOTE_READ]" in s),
        ("<|user|> cek folder rumah <|rel|>", lambda s: "[SHELL:" in s),
        ("<|user|> halo Rel, apa kabar <|rel|>", lambda s: "[" not in s and len(s) > 0),
    ]


def run_prompts(cfg, tok, weights, stage: int, temperature: float):
    details = []
    passed = 0
    suite = prompt_suite(stage)
    for prompt, checker in suite:
        ids = tok.encode(prompt)
        generated = generate_numpy(
            weights, cfg, ids, max_new_tokens=36, temperature=temperature,
            top_k=12, end_id=tok.end_id, seed=42,
        )[len(ids):]  # buang prompt; hanya generasi yang dinilai
        raw = tok.decode(generated)
        normalized = normalize_tags(raw).strip()
        ok = checker(normalized.lower() if stage != 3 else normalized)
        if ok:
            passed += 1
        details.append({"prompt": prompt, "output": normalized[:180], "passed": bool(ok)})
    return passed, len(suite), details


def measure_speed(cfg, tok, weights, tokens: int):
    prompt = tok.encode("<|user|> halo <|rel|>")
    generate_numpy(weights, cfg, prompt, max_new_tokens=4, temperature=0.7,
                   top_k=12, end_id=tok.end_id, seed=1)  # warm-up
    start = time.perf_counter()
    generated = generate_numpy(
        weights, cfg, prompt, max_new_tokens=tokens, temperature=0.7,
        top_k=12, end_id=tok.end_id, seed=2,
    )[len(prompt):]  # hitung token hasil saja, bukan panjang prompt
    elapsed = max(1e-6, time.perf_counter() - start)
    return len(generated) / elapsed, len(generated), elapsed


def main() -> int:
    p = argparse.ArgumentParser(description="Build0 - evaluasi bertahap")
    p.add_argument("--stage", type=int, required=True, choices=(1, 2, 3))
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    p.add_argument("--log-dir", default=str(ROOT / "logs"))
    p.add_argument("--tokens", type=int, default=24, help="token untuk tes kecepatan")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--no-backup", action="store_true")
    args = p.parse_args()

    ckpt_dir, log_dir = Path(args.checkpoint_dir), Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ram_before = rss_mb()
    cfg, tok, weights = load_brain(ckpt_dir)
    ram_loaded = rss_mb()
    print(f"[eval ] model dimuat: {cfg.num_params():,} parameter | RAM {ram_loaded:.0f} MB")

    speed, generated, elapsed = measure_speed(cfg, tok, weights, args.tokens)
    print(f"[eval ] inferensi: {generated} token / {elapsed:.2f}s = {speed:.1f} token/detik")

    passed, total, details = run_prompts(cfg, tok, weights, args.stage, args.temperature)
    score = passed / max(1, total)
    ram_after = rss_mb()
    print(f"[eval ] prompt test stage {args.stage}: {passed}/{total} = {score:.0%}")
    print(f"[eval ] RAM setelah inferensi: {ram_after:.0f} MB (batas 500 MB)")

    state_path = ckpt_dir / "pipeline_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    loss = state.get("last_loss")
    history_path = log_dir / "eval_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    previous = [e for e in history if e.get("stage") == args.stage]
    prev_best_score = max((e.get("score", 0.0) for e in previous), default=0.0)
    prev_best_loss = min((e["loss"] for e in previous if isinstance(e.get("loss"), (int, float))), default=float("inf"))

    improved = (
        not previous
        or score > prev_best_score
        or (score == prev_best_score and isinstance(loss, (int, float)) and loss < prev_best_loss)
    )
    backup_created = False
    if improved and not args.no_backup:
        for suffix in ("pt", "npz"):
            src = ckpt_dir / f"rel_latest.{suffix}"
            if src.exists():
                shutil.copy2(src, ckpt_dir / f"rel_stage_{args.stage}_evalbest.{suffix}")
        backup_created = True
        print(f"[eval ] backup terbaik -> rel_stage_{args.stage}_evalbest.*")

    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "stage": args.stage,
        "ram_mb_before": round(ram_before, 1),
        "ram_mb_loaded": round(ram_loaded, 1),
        "ram_mb_after": round(ram_after, 1),
        "ram_ok": ram_after < 500,
        "tokens_per_second": round(speed, 2),
        "tokens_generated": generated,
        "score": round(score, 4),
        "passed": passed,
        "total": total,
        "loss": loss,
        "improved": improved,
        "backup_created": backup_created,
        "details": details,
    }
    history.append(entry)
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval ] riwayat -> {history_path}")
    print("[eval ] " + ("LULUS batas RAM & evaluasi selesai." if ram_after < 500
                        else "PERINGATAN: RAM melebihi 500 MB, turunkan block_size/batch_size."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
