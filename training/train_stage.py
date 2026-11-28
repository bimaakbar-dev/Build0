#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build0 (from scratch) - Sekolah bertahap di Termux.

Contoh:
    python training/train_stage.py --stage 1 --epochs 20
    python training/train_stage.py --stage 2 --epochs 20
    python training/train_stage.py --stage 3 --epochs 20

Yang dilakukan:
  1. Tahap 1 -> bobot acak baru. Tahap 2/3 -> muat checkpoint tahap sebelumnya.
  2. Campur 20% contoh dari tahap sebelumnya (experience replay).
  3. torch.set_num_threads(4) bila torch tersedia; backend NumPy selalu bisa.
  4. Cetak loss tiap beberapa step + contoh "ucapan bayi" tiap sample-every step.
  5. Simpan checkpoints/rel_latest.pt (+ rel_latest.npz) dan rel_stage_prev.*.
"""

from __future__ import annotations

import os

# Batasi thread BLAS SEBELUM numpy/torch diimpor (mencegah HP panas).
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from build0.model import (
    GPTConfig, Adam, HAS_TORCH, TorchMicroGPT, init_weights,
    forward_numpy, backward_numpy, generate_numpy, save_weights, load_weights,
    softmax,
)
from build0.tokenizer import RelTokenizer

if HAS_TORCH:
    import torch
    torch.set_num_threads(4)  # WAJIB: 4 thread di ARM64 T612
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def parse_args():
    # [UPGRADE-FASE-1] Titik tuning dasar: block_size, batch_size, lr, epochs.
    #                  Turunkan batch_size ke 4 bila RAM HP mepet.
    p = argparse.ArgumentParser(description="Build0 - latih dari nol, tahap demi tahap")
    p.add_argument("--stage", type=int, required=True, choices=(1, 2, 3))
    p.add_argument("--epochs", type=float, default=20.0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-steps", type=int, default=-1, help="-1 = sampai epoch selesai")
    p.add_argument("--replay-frac", type=float, default=0.2)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--sample-every", type=int, default=40)
    p.add_argument("--max-new-tokens", type=int, default=60)
    p.add_argument("--backend", choices=("auto", "numpy", "torch"), default="auto")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    p.add_argument("--vocab-size", type=int, default=2048,
                   help="Fase A: perbesar kosakata BPE dari 512 ke ~2048")
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-every", type=int, default=200, help="evaluasi held-out tiap N step")
    p.add_argument("--patience", type=int, default=999,
                   help="early stopping; default mati agar tool tidak undertrain")
    p.add_argument("--use-best-val", action="store_true",
                   help="pakai checkpoint val terbaik sebagai rel_latest (default: epoch terakhir)")
    p.add_argument("--resume", action="store_true", help="lanjut dari checkpoint terakhir (juga di stage 1)")
    return p.parse_args()


def load_corpus(data_dir: Path, stage: int) -> list[str]:
    files = sorted(data_dir.glob(f"stage_{stage}_*.txt"))
    if not files:
        raise FileNotFoundError(f"Tidak ada dataset stage {stage} di {data_dir}")
    examples = []
    for path in files:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        examples.extend(lines)
        print(f"  [data] {path.name}: {len(lines)} contoh")
    return examples


def load_heldout(data_dir: Path) -> set[str]:
    """Baris uji tidak boleh masuk training maupun replay."""
    result = set()
    for path in (data_dir / "heldout").glob("stage_*_heldout.txt"):
        result.update(load_corpus_text(path))
    return result


def load_corpus_text(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def collect_examples(args, rng) -> tuple[list[str], int, int]:
    # [UPGRADE-FASE-2] Titik experience replay: rasio dinamis bisa dihitung
    #                  dari panjang tiap tahap di sini (default 20%).
    data_dir = Path(args.data_dir)
    held = load_heldout(data_dir)
    current = [ln for ln in load_corpus(data_dir, args.stage) if ln not in held]
    previous: list[str] = []
    for stage in range(1, args.stage):
        previous.extend(ln for ln in load_corpus(data_dir, stage) if ln not in held)
    n_replay = int(round(len(current) * args.replay_frac / max(1e-6, 1.0 - args.replay_frac)))
    picked = rng.sample(previous, min(n_replay, len(previous))) if previous else []
    examples = current + picked
    rng.shuffle(examples)
    return examples, len(current), len(picked)


def make_batches(examples, tok: RelTokenizer, batch_size: int, block_size: int, rng) -> list[np.ndarray]:
    seqs = []
    for text in examples:
        ids = tok.encode(text)
        if len(ids) >= 2:
            seqs.append(ids[:block_size])
    rng.shuffle(seqs)
    batches = []
    for start in range(0, len(seqs), batch_size):
        chunk = seqs[start:start + batch_size]
        width = min(block_size, max(len(s) for s in chunk))
        arr = np.full((len(chunk), width), tok.pad_id, dtype=np.int64)
        for row, seq in enumerate(chunk):
            arr[row, :len(seq)] = seq[:width]
        batches.append(arr)
    rng.shuffle(batches)
    return batches


def compute_val_loss_numpy(weights, cfg, batches, pad_id: int = -1) -> float:
    total, count = 0.0, 0
    for batch in batches:
        logits = forward_numpy(weights, cfg, batch)
        B, T = batch.shape
        probs = softmax(logits[:, :-1, :])
        rows = np.arange(B)[:, None]
        cols = np.arange(T - 1)[None, :]
        targets = batch[:, 1:]
        if pad_id >= 0:
            valid = targets != pad_id
            safe = np.where(valid, targets, 0)
            values = -np.log(np.maximum(probs[rows, cols, safe], 1e-12))
            loss = values[valid].mean() if bool(valid.any()) else 0.0
        else:
            loss = -np.log(np.maximum(probs[rows, cols, targets], 1e-12)).mean()
        total += float(loss)
        count += 1
    return total / max(1, count)


def compute_val_loss_torch(model, batches, pad_id: int = -1) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in batches:
            idx = torch.from_numpy(batch)
            targets = idx.clone()
            if pad_id >= 0:
                targets[idx == pad_id] = -100
            _, loss = model(idx, targets)
            total += float(loss.item())
            count += 1
    model.train()
    return total / max(1, count)


def show_sample(weights, cfg, tok, step: int, seed: int) -> None:
    prompts = ("<|user|> halo <|rel|>", "<|user|> siapa kamu <|rel|>")
    prompt = prompts[(step // 40) % len(prompts)]
    prompt_ids = tok.encode(prompt)
    out = generate_numpy(
        weights, cfg, prompt_ids, max_new_tokens=40,
        temperature=0.8, top_k=12, end_id=tok.end_id, seed=seed + step,
    )[len(prompt_ids):]  # generate_numpy mengembalikan prompt + hasil; tampilkan hasil saja
    print(f"  [bayi step {step}] {tok.decode(out)}", flush=True)


def save_checkpoint(weights, cfg: GPTConfig, ckpt_dir: Path, stage: int, use_torch: bool) -> None:
    # [UPGRADE-FASE-4] Titik kuantisasi: simpan salinan int8 dinamis di sini
    #                  (torch.quantization.quantize_dynamic) bila model membesar.
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest = ckpt_dir / "rel_latest.npz"
    stage_path = ckpt_dir / f"rel_stage_{stage}.npz"
    prev_path = ckpt_dir / "rel_stage_prev.npz"
    save_weights(weights, latest)
    save_weights(weights, stage_path)
    shutil.copy2(latest, prev_path)
    (ckpt_dir / "config.json").write_text(
        json.dumps(cfg.__dict__, indent=2), encoding="utf-8"
    )
    if use_torch and HAS_TORCH:
        payload = {
            "config": cfg.__dict__,
            "weights": {k: torch.from_numpy(np.array(v, dtype=np.float32)) for k, v in weights.items()},
        }
        torch.save(payload, ckpt_dir / "rel_latest.pt")
        torch.save(payload, ckpt_dir / f"rel_stage_{stage}.pt")
        shutil.copy2(ckpt_dir / "rel_latest.pt", ckpt_dir / "rel_stage_prev.pt")


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    backend = args.backend
    if backend == "auto":
        backend = "torch" if HAS_TORCH else "numpy"
    if backend == "torch" and not HAS_TORCH:
        print("[error] PyTorch tidak tersedia. Pakai --backend numpy (default auto).")
        return 1
    print(f"[setup] backend={backend} | torch={HAS_TORCH} | threads=4 | RAM target <500 MB")

    tokenizer_path = ckpt_dir / "tokenizer.json"
    if tokenizer_path.exists():
        tok = RelTokenizer.load(tokenizer_path)
        print(f"[setup] tokenizer dimuat: {len(tok)} token ({tokenizer_path.name})")
    else:
        all_text = []
        for stage in (1, 2, 3):
            held_for_tok = load_heldout(data_dir)
            all_text.extend(ln for ln in load_corpus(data_dir, stage)
                            if ln not in held_for_tok)
        # Fase A: tambahkan bank kata dasar supaya BPE punya fondasi kosakata,
        # bukan hanya kata-kata yang kebetulan muncul di dialog.
        words_path = data_dir / "templates" / "words.json"
        if words_path.exists():
            word_data = json.loads(words_path.read_text(encoding="utf-8"))
            for group in word_data.get("kategori", {}).values():
                all_text.extend(group)
            all_text.extend(word_data.get("kata_dasar", []))
        tok = RelTokenizer().fit(all_text, vocab_size=args.vocab_size, use_bpe=True)
        tok.save(tokenizer_path)
        print(f"[setup] tokenizer baru: {len(tok)} token, {len(tok.merges)} BPE merge")

    cfg = GPTConfig(
        vocab_size=len(tok), d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, block_size=args.block_size,
    )
    if cfg.d_model % cfg.n_heads != 0:
        raise ValueError("d_model harus habis dibagi n_heads")
    print(f"[setup] model: {cfg.num_params():,} parameter | konteks {cfg.block_size} token")

    examples, n_new, n_replay = collect_examples(args, rng)
    print(f"[data ] {n_new} baru + {n_replay} replay (20%) = {len(examples)} contoh")
    batches = make_batches(examples, tok, args.batch_size, cfg.block_size, rng)

    val_path = data_dir / "heldout" / f"stage_{args.stage}_heldout.txt"
    val_lines = load_corpus_text(val_path) if val_path.exists() else []
    val_batches = make_batches(val_lines, tok, args.batch_size, cfg.block_size, rng) if val_lines else []
    print(f"[val  ] held-out stage {args.stage}: {len(val_lines)} contoh, "
          f"{len(val_batches)} batch (training tidak memakai baris ini)")

    # ---------- muat bobot ----------
    source = ckpt_dir / "rel_stage_prev.npz"
    if not source.exists():
        source = ckpt_dir / "rel_latest.npz"
    if args.stage == 1 and not args.resume:
        weights = init_weights(cfg, seed=args.seed)
        print("[init ] Bobot acak baru (bayi kosong).")
    elif source.exists():
        weights = load_weights(source)
        if weights["wte"].shape[0] != len(tok):
            raise ValueError("Ukuran vocab checkpoint tidak cocok dengan tokenizer.")
        print(f"[init ] Checkpoint dimuat: {source.name}")
    else:
        weights = init_weights(cfg, seed=args.seed)
        print("[init ] Checkpoint tidak ada -> bobot acak baru.")

    # [UPGRADE-FASE-2] Titik cosine learning-rate decay: bungkus lr dengan
    #                  cosine schedule di sini bila loss plateau di tahap 2/3.
    optimizer_np = Adam(weights, lr=args.lr) if backend == "numpy" else None
    torch_model = None
    torch_optimizer = None
    if backend == "torch":
        torch_model = TorchMicroGPT(cfg, weights)
        torch_optimizer = torch.optim.AdamW(torch_model.parameters(), lr=args.lr, betas=(0.9, 0.95))

    step, running_loss, start = 0, 0.0, time.time()
    final_loss = 0.0
    stop = False
    best_val, best_weights, bad_steps = float("inf"), None, 0
    for epoch in range(1, int(args.epochs) + 1):
        epoch_loss = 0.0
        for batch in batches:
            if backend == "numpy":
                _, cache = forward_numpy(weights, cfg, batch, cache={})
                targets = np.where(batch == tok.pad_id, -100, batch)
                loss, grads = backward_numpy(weights, cfg, cache, targets)
                optimizer_np.step(weights, grads)
                loss_value = loss
                current_weights = weights
            else:
                idx = torch.from_numpy(batch)
                targets_t = idx.clone()
                targets_t[idx == tok.pad_id] = -100
                _, loss = torch_model(idx, targets_t)
                torch_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(torch_model.parameters(), 1.0)
                torch_optimizer.step()
                loss_value = float(loss.item())
                current_weights = None

            step += 1
            running_loss += loss_value
            epoch_loss += loss_value

            if val_batches and step % args.eval_every == 0:
                val_loss = (compute_val_loss_numpy(weights, cfg, val_batches, tok.pad_id)
                            if backend == "numpy" else compute_val_loss_torch(torch_model, val_batches, tok.pad_id))
                if val_loss < best_val - 1e-4:
                    best_val = val_loss
                    best_weights = ({k: v.copy() for k, v in weights.items()}
                                    if backend == "numpy" else torch_model.export_weights())
                    bad_steps = 0
                    print(f"  [val ] step {step}: loss {val_loss:.4f} (BARU)", flush=True)
                else:
                    bad_steps += 1
                    print(f"  [val ] step {step}: loss {val_loss:.4f} (tidak membaik {bad_steps})",
                          flush=True)
                    if bad_steps >= args.patience:
                        stop = True
                        break

            if step % args.log_every == 0:
                elapsed = time.time() - start
                print(f"step {step:5d} | epoch {epoch:2d} | loss {running_loss / args.log_every:.4f} "
                      f"| {elapsed:.0f}s", flush=True)
                running_loss = 0.0
            if step % args.sample_every == 0:
                if backend == "torch":
                    current_weights = torch_model.export_weights()
                show_sample(current_weights, cfg, tok, step, args.seed)
            if args.max_steps > 0 and step >= args.max_steps:
                stop = True
                break
        final_loss = epoch_loss / max(1, len(batches))
        print(f"  [epoch {epoch}] rata-rata loss {final_loss:.4f}")
        if stop:
            break

    if backend == "torch":
        weights = torch_model.export_weights()
    if best_weights is not None:
        # Selalu simpan salinan terbaik, tapi default pakai bobot epoch terakhir
        # (early stopping agresif terbukti membuat tool-tag undertrain).
        save_weights(best_weights, ckpt_dir / f"rel_stage_{args.stage}_best.npz")
        if args.use_best_val:
            weights = best_weights
        print(f"[val  ] salinan val terbaik: rel_stage_{args.stage}_best.npz "
              f"(val loss {best_val:.4f})")
    save_checkpoint(weights, cfg, ckpt_dir, args.stage, backend == "torch")

    state_path = ckpt_dir / "pipeline_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    completed = state.get("completed_stages", [])
    if args.stage not in completed:
        completed.append(args.stage)
    state.update({
        "completed_stages": sorted(completed),
        "last_stage": args.stage,
        "steps": step,
        "last_loss": round(final_loss, 4),
        "best_val_loss": round(best_val, 4) if best_weights is not None else None,
        "heldout_size": len(val_lines),
        "backend": backend,
        "examples": len(examples),
        "replay_examples": n_replay,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[SELESAI] Tahap {args.stage}: {step} step, {time.time() - start:.0f} detik")
    print(f"  checkpoint : {ckpt_dir / 'rel_latest.pt' if backend == 'torch' else ckpt_dir / 'rel_latest.npz'}")
    print(f"  tokenizer  : {tokenizer_path}")
    print("  Selanjutnya: python training/train_stage.py --stage "
          f"{args.stage + 1 if args.stage < 3 else 3} --epochs 20")
    return 0


if __name__ == "__main__":
    sys.exit(main())
