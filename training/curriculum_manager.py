#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build0 - Kurikulum & dataset builder (dengan held-out & cek kebocoran).

    python training/curriculum_manager.py --validate
    python training/curriculum_manager.py --stats
    python training/curriculum_manager.py --split-heldout --frac 0.15
    python training/curriculum_manager.py --mix --stage 2
    python training/curriculum_manager.py --add --stage 2 --user "2+2?" --rel "4."

Format wajib tiap baris: <|user|> ... <|rel|> ... <|end|>
Held-out disimpan di data/heldout/stage_N_heldout.txt dan TIDAK boleh
dipakai training (train_stage.py otomatis mengecualikannya).
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))

from build0.tokenizer import RelTokenizer
from training.template_generator import generate as generate_curriculum

FORMAT_RE = re.compile(r"^<\|user\|>\s*(.+?)\s*<\|rel\|>\s*(.+?)\s*<\|end\|>$")


def dataset_files(data_dir: Path):
    """Hanya file stage_* di root data/ (folder heldout tidak ikut)."""
    return sorted(p for p in data_dir.glob("stage_*.txt") if p.is_file())


def heldout_dir(data_dir: Path) -> Path:
    return data_dir / "heldout"


def heldout_files(data_dir: Path):
    return sorted(heldout_dir(data_dir).glob("stage_*_heldout.txt"))


def load_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_vocab(ckpt_dir: Path):
    for name in ("vocab.json", "tokenizer.json"):
        path = ckpt_dir / name
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if "id_to_token" in data:
                return set(data["id_to_token"]), path
            if isinstance(data, dict) and "token_to_id" in data:
                return set(data["token_to_id"].keys()), path
    return None, None


def load_all_heldout(data_dir: Path) -> set[str]:
    result = set()
    for path in heldout_files(data_dir):
        result.update(load_lines(path))
    return result


def split_heldout(data_dir: Path, frac: float, seed: int) -> None:
    out = heldout_dir(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    pools: dict[int, list[str]] = {1: [], 2: [], 3: []}
    for path in dataset_files(data_dir):
        m = re.match(r"stage_(\d+)_", path.name)
        if m and int(m.group(1)) in pools and "_heldout" not in path.name:
            pools[int(m.group(1))].extend(load_lines(path))

    all_heldout: set[str] = set()
    for stage in (1, 2, 3):
        pool = pools[stage]
        if not pool:
            print(f"[heldout] stage {stage}: tidak ada data, dilewati")
            continue
        unique_pool = list(set(pool))  # hindari duplikat keluar ujian berkali-kali
        rng.shuffle(unique_pool)
        n = int(round(len(unique_pool) * frac))
        take = unique_pool[:n]
        merged = set(take)
        all_heldout |= merged
        target = out / f"stage_{stage}_heldout.txt"
        target.write_text("\n".join(sorted(merged)) + "\n", encoding="utf-8")
        print(f"[heldout] stage {stage}: {len(merged)} baris -> {target.name} "
              f"({len(merged) / max(1, len(unique_pool)):.0%} dari {len(unique_pool)})")

    # Hapus baris uji dari SEMUA file latih, bukan hanya stage yang sama,
    # supaya kalimat generik (mis. 'tidak paham') tidak muncul di 2 stage.
    for src in dataset_files(data_dir):
        kept = [ln for ln in load_lines(src) if ln not in all_heldout]
        src.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")


def check_leakage(data_dir: Path) -> bool:
    train_lines = set()
    for path in dataset_files(data_dir):
        train_lines.update(load_lines(path))
    held = load_all_heldout(data_dir)
    if not held:
        print("[heldout] belum ada file held-out; jalankan --split-heldout dulu.")
        return False

    exact = sorted(held & train_lines)
    near = []
    normal = lambda s: re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()

    def split_qa(line: str):
        m = FORMAT_RE.match(line)
        return (m.group(1), m.group(2)) if m else (line, "")

    train_records = []
    for line in train_lines:
        u, a = split_qa(line)
        train_records.append((normal(u), normal(a), line))
    for line in sorted(held - set(exact)):
        u, a = split_qa(line)
        nu, na = normal(u), normal(a)
        for train_u, train_a, original in train_records:
            if not nu or not train_u:
                continue
            # Jawaban identik + prompt hampir sama = benar-benar hafalan.
            # Kalau jawabannya beda (misal angka hasil hitung), ini contoh baru.
            if na != train_a:
                continue
            if difflib.SequenceMatcher(None, nu, train_u).ratio() >= 0.92:
                near.append((line, original))
                break
    status = "OK" if not exact else "GAGAL"
    print(f"[heldout] {len(held)} baris uji | exact-bocor={len(exact)} | near-dup={len(near)} -> {status}")
    if exact:
        print("         contoh exact:", exact[:3])
    if near:
        print("         PERINGATAN near-dup (variasi parafrasa, bukan hafalan persis):")
        print("         contoh:", [a[:80] for a, _ in near[:3]])
    return not exact


def validate(data_dir: Path, ckpt_dir: Path) -> bool:
    vocab, vocab_path = load_vocab(ckpt_dir)
    vocab_label = vocab_path.name if vocab_path else "(tidak ada, cek token dilewati)"
    print(f"[validasi] kosakata: {vocab_label}")
    checker = None
    if vocab is not None and "<unk>" in vocab:
        checker = RelTokenizer()
        checker.token_to_id = {t: i for i, t in enumerate(sorted(vocab))}
        checker.id_to_token = sorted(vocab)
        checker.merges = []
    all_ok = True
    total = 0
    for path in dataset_files(data_dir) + heldout_files(data_dir):
        lines = load_lines(path)
        total += len(lines)
        broken = []
        unknown = []
        for number, line in enumerate(lines, 1):
            match = FORMAT_RE.match(line)
            if not match or line.count("<|user|>") != 1 or line.count("<|rel|>") != 1 or line.count("<|end|>") != 1:
                broken.append(number)
                continue
            if checker is not None and checker.unk_id in checker.encode(line):
                unknown.append(number)
        status = "OK" if not broken and not unknown else "GAGAL"
        print(f"  [{status}] {path.relative_to(data_dir)}: {len(lines)} baris, "
              f"rusak={len(broken)}, unk={len(unknown)}")
        if broken:
            print(f"         baris rusak: {broken[:10]}")
        if unknown:
            print(f"         token asing: {unknown[:10]}")
        all_ok = all_ok and not broken and not unknown
    leak_ok = check_leakage(data_dir)
    print(f"[validasi] total {total} contoh -> "
          f"{'SEMUA VALID' if all_ok and leak_ok else 'ADA MASALAH'}")
    return all_ok and leak_ok


def stats(data_dir: Path) -> None:
    print("[statistik] dataset per tahap:")
    grand = 0
    for path in dataset_files(data_dir):
        count = len(load_lines(path))
        grand += count
        print(f"  {path.name}: {count}")
    held = load_all_heldout(data_dir)
    print(f"  heldout: {len(held)}")
    print(f"  TOTAL latih: {grand}")


def mix(data_dir: Path, stage: int, replay_frac: float, seed: int, out: Path | None) -> None:
    current = []
    current_files = []
    for path in dataset_files(data_dir):
        m = re.match(r"stage_(\d+)_", path.name)
        if m and int(m.group(1)) == stage:
            current.extend(load_lines(path))
            current_files.append(path.name)
    if not current:
        raise SystemExit(f"Tidak ada dataset untuk stage {stage}.")
    previous = []
    for path in dataset_files(data_dir):
        m = re.match(r"stage_(\d+)_", path.name)
        if m and int(m.group(1)) < stage:
            previous.extend(load_lines(path))
    # Jangan sampai contoh held-out ikut masuk replay/latih.
    held = load_all_heldout(data_dir)
    current = [ln for ln in current if ln not in held]
    previous = [ln for ln in previous if ln not in held]

    rng = random.Random(seed)
    n_replay = min(len(previous), int(round(len(current) * replay_frac / max(1e-6, 1.0 - replay_frac))))
    picked = rng.sample(previous, n_replay)
    combined = current + picked
    rng.shuffle(combined)
    target = out or (data_dir / f"mixed_stage_{stage}.txt")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(combined) + "\n", encoding="utf-8")
    print(f"[campuran] stage {stage}: {len(current)} aktif ({', '.join(current_files)})")
    print(f"[campuran] replay {n_replay} contoh ({replay_frac:.0%} dari total)")
    print(f"[campuran] ditulis: {target} ({len(combined)} baris)")


def add_example(data_dir: Path, stage: int, user_text: str, reply: str, filename: str | None) -> None:
    line = f"<|user|> {user_text.strip()} <|rel|> {reply.strip()} <|end|>"
    if not FORMAT_RE.match(line):
        raise SystemExit("Contoh tidak valid: user/rel tidak boleh kosong.")
    target = data_dir / (filename or f"stage_{stage}_custom.txt")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(f"[tambah] {line}")
    print(f"[tambah] disimpan di {target}")


def main() -> int:
    p = argparse.ArgumentParser(description="Build0 - kelola kurikulum dataset")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    p.add_argument("--validate", action="store_true")
    p.add_argument("--stats", action="store_true")
    p.add_argument("--split-heldout", action="store_true")
    p.add_argument("--generate", action="store_true", help="bangkitkan kalimat dari grammar template")
    p.add_argument("--count", type=int, default=1000, help="jumlah kalimat per tahap untuk --generate")
    p.add_argument("--grammar", default=None)
    p.add_argument("--frac", type=float, default=0.15)
    p.add_argument("--mix", action="store_true")
    p.add_argument("--add", action="store_true")
    p.add_argument("--stage", type=int, choices=(1, 2, 3))
    p.add_argument("--user", default="")
    p.add_argument("--rel", default="")
    p.add_argument("--file", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--replay-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    data_dir, ckpt_dir = Path(args.data_dir), Path(args.checkpoint_dir)

    if args.generate:
        grammar_path = Path(args.grammar) if args.grammar else data_dir / "templates" / "grammar.json"
        generate_curriculum(data_dir, grammar_path, args.count, args.seed)
        return 0
    if args.add:
        if args.stage is None or not args.user.strip() or not args.rel.strip():
            raise SystemExit("--add butuh --stage, --user, dan --rel.")
        add_example(data_dir, args.stage, args.user, args.rel, args.file)
        return 0
    if args.split_heldout:
        split_heldout(data_dir, args.frac, args.seed)
        return 0 if check_leakage(data_dir) else 1
    if args.mix:
        if args.stage is None:
            raise SystemExit("--mix butuh --stage.")
        mix(data_dir, args.stage, args.replay_frac, args.seed,
            Path(args.out) if args.out else None)
        return 0
    if args.stats:
        stats(data_dir)
        return 0
    return 0 if validate(data_dir, ckpt_dir) else 1


if __name__ == "__main__":
    sys.exit(main())
