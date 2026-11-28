#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build0 (from scratch) - Agen mandiri di Termux.

Memuat checkpoints/rel_latest.pt (atau .npz), tokenizer, dan memori SQLite,
lalu menghasilkan respons token-demi-token dengan Micro-Transformer buatan
sendiri. Tag perintah ([TIME], [CALC: ...], [NOTE_SAVE: ...], [NOTE_READ],
[SHELL: ...]) dikenali oleh Command Router dengan fallback normalisasi.

Perintah internal: /help /status /memory /stats /clear /rollback <stage>
                   /teach /exit

Tes tanpa checkpoint: python agent/rel_agent.py --self-test
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import argparse
import ast
import json
import math
import operator
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from build0.model import (
    GPTConfig, HAS_TORCH, forward_numpy, backward_numpy, init_weights,
    sample_from_logits, save_weights, load_weights,
)
from build0.tokenizer import RelTokenizer
from agent.memory_store import MemoryStore
from agent.intent_guard import guard_answer, log_usage

if HAS_TORCH:
    import torch
    torch.set_num_threads(4)  # WAJIB di ARM64 T612
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

CKPT_DIR = ROOT / "checkpoints"
DATA_DIR = ROOT / "data"

# ------------------------------------------------------------------ aman
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {
    "abs": abs, "round": round, "min": min, "max": max, "pow": pow,
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "log": math.log,
    "log10": math.log10, "exp": math.exp, "floor": math.floor,
    "ceil": math.ceil, "pi": math.pi, "e": math.e,
}
_DANGEROUS = ("rm -rf", "mkfs", "dd if=", "reboot", "shutdown", "sudo", "su -", "format ")
_TAG_NAMES = ("TIME", "CALC", "NOTE_SAVE", "NOTE_READ", "SHELL")
_TAG_ALIASES = {
    "WAKTU": "TIME", "JAM": "TIME", "HITUNG": "CALC", "CALCULATE": "CALC",
    "CATAT": "NOTE_SAVE", "SIMPAN": "NOTE_SAVE", "BACA": "NOTE_READ",
    "EXEC": "SHELL", "CMD": "SHELL", "SHELLCMD": "SHELL",
}
_LOOSE_TAG = re.compile(r"\[\s*([A-Za-z_][A-Za-z0-9_]{1,19})\s*:?\s*([^\]]*)\]?", re.I)
_STRICT_TAG = re.compile(r"\[(TIME|CALC|NOTE_SAVE|NOTE_READ|SHELL)(?::\s*([^\]]*))?\]")


def safe_eval(expression: str):
    """Kalkulator AST: tidak bisa mengakses file, import, atau builtins."""
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](walk(node.operand))
        if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS:
            return _SAFE_FUNCS[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            return _SAFE_FUNCS[node.func.id](*[walk(a) for a in node.args])
        raise ValueError(f"Ekspresi tidak didukung: {ast.dump(node)}")
    return walk(ast.parse((expression or "").strip(), mode="eval"))


def normalize_tags(text: str) -> str:
    """Fallback guard: perbaiki tag yang meleset 1-2 karakter.
    Contoh: '[CALC 2+2]' -> '[CALC: 2+2]', '[time]' -> '[TIME]',
            '[NOTE_SAVE beli kopi' -> '[NOTE_SAVE: beli kopi]'.
    """
    if not text:
        return text
    out = text
    if out.count("[") > out.count("]"):
        out += "]"

    def replace(match):
        name = match.group(1).strip().upper().replace(" ", "_")
        name = _TAG_ALIASES.get(name, name)
        payload = (match.group(2) or "").strip().lstrip(":").strip()
        if name not in _TAG_NAMES:
            return match.group(0)
        if name in ("TIME", "NOTE_READ") or not payload:
            return f"[{name}]"
        return f"[{name}: {payload}]"

    return _LOOSE_TAG.sub(replace, out)


def parse_commands(text: str):
    normalized = normalize_tags(text)
    commands = [(m.group(1), (m.group(2) or "").strip())
                for m in _STRICT_TAG.finditer(normalized)]
    return normalized, commands


def strip_tags(text: str) -> str:
    return re.sub(r"\[(?:TIME|CALC|NOTE_SAVE|NOTE_READ|SHELL)(?::\s*[^\]]*)?\]", "", text or "").strip()


def rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value / 1024.0 if sys.platform == "linux" else value / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def mem_available_mb() -> str:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return f"{int(line.split()[1]) / 1024:.0f} MB"
    except OSError:
        return "n/a"
    return "n/a"


def load_pt_weights(path: Path) -> dict[str, np.ndarray]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    raw = payload["weights"] if isinstance(payload, dict) and "weights" in payload else payload
    return {k: np.asarray(v, dtype=np.float32) for k, v in raw.items()}


# ------------------------------------------------------------------ agen
class RelAgent:
    def __init__(self, ckpt_dir: Path = CKPT_DIR, data_dir: Path = DATA_DIR,
                 db_path=None, auto_approve: bool = False,
                 temperature: float = 0.0, top_k: int = 1,
                 use_history: bool = False, use_memory_context: bool = False,
                 use_guard: bool = True, guard_threshold: float = 0.38):
        ckpt_dir, data_dir = Path(ckpt_dir), Path(data_dir)
        cfg_path = ckpt_dir / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"config.json tidak ada di {ckpt_dir}. Latih dulu (training/train_stage.py).")
        self.cfg = GPTConfig(**json.loads(cfg_path.read_text(encoding="utf-8")))
        self.tok = RelTokenizer.load(ckpt_dir / "tokenizer.json")

        npz_path = ckpt_dir / "rel_latest.npz"
        pt_path = ckpt_dir / "rel_latest.pt"
        # [UPGRADE-FASE-4] Titik optimasi inferensi: di sini bobot bisa diubah
        #                  ke int8 dinamis via torch.quantization bila model besar.
        if npz_path.exists():
            self.weights = load_weights(npz_path)
        elif HAS_TORCH and pt_path.exists():
            self.weights = load_pt_weights(pt_path)
        else:
            raise FileNotFoundError("Tidak ada rel_latest.npz / rel_latest.pt di folder checkpoints.")
        if self.weights["wte"].shape[0] != len(self.tok):
            raise ValueError("Vocab checkpoint tidak cocok dengan tokenizer.json")

        self.ckpt_dir, self.data_dir = ckpt_dir, data_dir
        self.memory = MemoryStore(db_path or ROOT / "agent" / "memory.sqlite3")
        self.history: list[list[int]] = []
        self.auto_approve = auto_approve
        # Model kecil mudah ngaco kalau sampling terlalu "panas".
        # Samakan dengan temperature evaluasi (0.2) agar perilaku konsisten.
        self.temperature = temperature
        self.top_k = top_k
        self.use_history = use_history
        self.use_memory_context = use_memory_context
        self.use_guard = use_guard
        self.guard_threshold = guard_threshold
        self.max_new_tokens = 80
        self._last_streamed = ""

    # ---------- konteks & generasi ----------
    def build_context(self, user_text: str):
        # Default MATI: format "(ingat: ...)" tidak ada di kurikulum, jadi
        # menyisipkannya menggeser distribusi prompt model kecil.
        memory_block = self.memory.get_context(user_text, limit=3, max_chars=450) \
            if self.use_memory_context else ""
        content = (f"(ingat: {memory_block})\n" if memory_block else "") + (user_text or "").strip()
        prompt_ids = self.tok.encode(f"<|user|> {content} <|rel|>")
        budget = max(32, self.cfg.block_size - 80)
        while self.history and sum(len(h) for h in self.history) + len(prompt_ids) > budget:
            self.history.pop(0)
        ids = []
        if self.use_history:
            for chunk in self.history:
                ids.extend(chunk)
        ids.extend(prompt_ids)
        return ids

    def generate(self, context_ids, max_new_tokens: int | None = None,
                 temperature: float = 0.7, top_k: int = 12, stream: bool = True):
        limit = max_new_tokens or self.max_new_tokens
        current = [int(i) for i in context_ids]
        generated: list[int] = []
        printed = 0
        rng = np.random.default_rng()
        for _ in range(limit):
            window = current[-self.cfg.block_size:]
            logits = forward_numpy(self.weights, self.cfg, np.array([window], dtype=np.int64))
            nxt = sample_from_logits(logits[0, -1], temperature, top_k, rng)
            if nxt == self.tok.end_id:
                break
            current.append(nxt)
            generated.append(nxt)
            if stream:
                text = self.tok.decode(generated)
                if len(text) > printed:
                    sys.stdout.write(text[printed:])
                    sys.stdout.flush()
                    printed = len(text)
        raw = self.tok.decode(generated)
        self._last_streamed = raw
        if stream:
            sys.stdout.write("\n")
            sys.stdout.flush()
        return generated, raw

    # ---------- tool ----------
    def confirm(self, what: str) -> bool:
        if self.auto_approve:
            return True
        print(f"\n[IZIN] Build0 ingin menjalankan: {what}")
        try:
            answer = input("Izinkan? [y/N]: ").strip().lower()
        except EOFError:
            return False
        return answer in {"y", "yes", "iya", "i"}

    def execute_tool(self, name: str, payload: str) -> str:
        try:
            # [UPGRADE-FASE-3] Titik perluasan tool: tambahkan parser baru di sini
            # (pembaca file lokal, pengingat/jadwal Termux, API lokal, dll.)
            if name == "TIME":
                now = datetime.now().astimezone()
                zone = time.tzname[0] if time.tzname else "local"
                return f"{now:%Y-%m-%d %H:%M:%S} {zone} ({now:%A})"

            if name == "CALC":
                result = safe_eval(payload)
                if isinstance(result, float) and result.is_integer():
                    return str(int(result))
                return str(result)

            if name == "NOTE_SAVE":
                title, content = "catatan", payload
                if ":" in payload and len(payload.split(":", 1)[0]) <= 24:
                    head, tail = payload.split(":", 1)
                    if head.strip():
                        title, content = head.strip(), tail.strip()
                return self.memory.save_note(title, content)

            if name == "NOTE_READ":
                return self.memory.read_note(payload or None)

            if name == "SHELL":
                command = (payload or "").strip()
                if not command:
                    return "Perintah kosong."
                if any(bad in command.lower() for bad in _DANGEROUS):
                    return "Ditolak: perintah berbahaya."
                if not self.confirm(f"shell: {command}"):
                    return "Dibatalkan pengguna."
                parts = shlex.split(command)
                proc = subprocess.run(
                    parts, shell=False, capture_output=True, text=True, timeout=20,
                    cwd=str(ROOT),
                )
                output = (proc.stdout + proc.stderr).strip()
                return (output[:4000] or "(tanpa output)") + f" [exit={proc.returncode}]"

            return f"Perintah '{name}' tidak dikenal."
        except subprocess.TimeoutExpired:
            return "Timeout 20 detik."
        except Exception as exc:
            return f"Gagal: {type(exc).__name__}: {exc}"

    # ---------- loop percakapan ----------
    @staticmethod
    def format_tool_answer(outputs: list[tuple[str, str]]) -> str:
        """Jawaban final deterministik; kurikulum tidak punya format [HASIL TOOL]
        sehingga meminta model merangkum hasil tool sering menghasilkan teks acak."""
        lines = []
        for name, result in outputs:
            if name == "CALC":
                lines.append(f"Hasilnya {result}.")
            elif name == "TIME":
                lines.append(f"Sekarang {result}.")
            elif name == "SHELL":
                lines.append(f"Hasil perintah: {result}")
            else:
                lines.append(result)
        return "\n".join(lines).strip() or "Aku sudah menjalankan perintahnya."

    def respond(self, user_text: str) -> str:
        guarded = guard_answer(user_text, self.guard_threshold) if self.use_guard else None
        if guarded is not None:
            log_usage(user_text, guarded)
            self.memory.extract_and_store(user_text, guarded)
            return guarded
        context = self.build_context(user_text)
        generated, raw = self.generate(
            context, temperature=self.temperature, top_k=self.top_k
        )
        self.history.append(generated + [self.tok.end_id])
        normalized, commands = parse_commands(raw)
        if not commands:
            final = strip_tags(normalized) or raw.strip()
        else:
            outputs = []
            for name, payload in commands:
                result = self.execute_tool(name, payload)
                print(f"  [tool] {name}: {result[:200]}")
                outputs.append((name, result))
            final = self.format_tool_answer(outputs)
        self.memory.extract_and_store(user_text, final)
        return final

    # ---------- perintah internal ----------
    def cmd_status(self) -> None:
        ckpt = self.ckpt_dir / ("rel_latest.pt" if (self.ckpt_dir / "rel_latest.pt").exists() else "rel_latest.npz")
        size_mb = ckpt.stat().st_size / (1024 * 1024) if ckpt.exists() else 0
        print("=== /status Build0 ===")
        print(f"  Model      : {ckpt.name} ({size_mb:.1f} MB)")
        print(f"  Parameter  : {self.cfg.num_params():,}")
        print(f"  Konfigurasi: d={self.cfg.d_model} heads={self.cfg.n_heads} "
              f"layers={self.cfg.n_layers} block={self.cfg.block_size}")
        print(f"  RAM proses : {rss_mb():.0f} MB | RAM bebas: {mem_available_mb()}")
        print(f"  Python     : torch={HAS_TORCH} threads=4 | vocab={len(self.tok)}")
        print(f"  Memori     : {self.memory.stats()}")
        print(f"  Riwayat    : {len(self.history)} potong (maks {max(32, self.cfg.block_size - 80)} token)")

    def cmd_rollback(self, raw: str) -> None:
        parts = raw.split()
        if len(parts) < 2 or not parts[1].isdigit():
            print("Pakai: /rollback <stage>   contoh: /rollback 1")
            return
        stage = int(parts[1])
        if stage not in (1, 2, 3):
            print("Stage harus 1, 2, atau 3.")
            return
        npz_src = self.ckpt_dir / f"rel_stage_{stage}.npz"
        pt_src = self.ckpt_dir / f"rel_stage_{stage}.pt"
        if not npz_src.exists() and not pt_src.exists():
            print(f"Checkpoint stage {stage} tidak ada.")
            return
        if npz_src.exists():
            shutil.copy2(npz_src, self.ckpt_dir / "rel_latest.npz")
            shutil.copy2(npz_src, self.ckpt_dir / "rel_stage_prev.npz")
            self.weights = load_weights(npz_src)
        if pt_src.exists():
            shutil.copy2(pt_src, self.ckpt_dir / "rel_latest.pt")
            shutil.copy2(pt_src, self.ckpt_dir / "rel_stage_prev.pt")
        self.history.clear()
        print(f"Kembali ke checkpoint stage {stage}. Coba '/status' untuk cek.")

    def cmd_teach(self) -> None:
        try:
            user_text = input("  User> ").strip()
            reply = input("  Rel > ").strip()
        except EOFError:
            return
        if not user_text or not reply:
            print("Input kosong, dibatalkan.")
            return
        state_path = self.ckpt_dir / "pipeline_state.json"
        last = 1
        if state_path.exists():
            last = int(json.loads(state_path.read_text(encoding="utf-8")).get("last_stage", 1))
        stage = min(last + 1, 3)
        target = self.data_dir / f"stage_{stage}_custom.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as f:
            f.write(f"<|user|> {user_text} <|rel|> {reply} <|end|>\n")
        print(f"Contoh baru ditambahkan ke {target.name}. Latih ulang stage {stage} agar dipelajari.")

    def run(self) -> None:
        print("=" * 58)
        print(" Build0 - mandiri, dari nol, offline (Termux)")
        print(f" Model : {self.cfg.num_params():,} param | vocab {len(self.tok)}")
        print(" /help untuk perintah, /exit untuk keluar.")
        print("=" * 58)
        while True:
            try:
                raw = input("\nKamu> ")
            except (EOFError, KeyboardInterrupt):
                print("\nBuild0: Sampai jumpa.")
                break
            text = raw.strip()
            if not text:
                continue
            low = text.lower()
            if low in {"/exit", "exit", "quit"}:
                print("Build0: Sampai jumpa.")
                break
            if low == "/help":
                print("/status | /memory | /stats | /clear | /rollback <stage> | /teach | /exit")
                continue
            if low == "/status":
                self.cmd_status()
                continue
            if low == "/memory":
                print(self.memory.get_context("", limit=5, max_chars=1200) or "Belum ada memori.")
                continue
            if low == "/stats":
                print(json.dumps(self.memory.stats(), ensure_ascii=False, indent=2))
                continue
            if low == "/clear":
                self.history.clear()
                print("Riwayat dihapus (memori tetap ada).")
                continue
            if low.startswith("/rollback"):
                self.cmd_rollback(text)
                continue
            if low == "/teach":
                self.cmd_teach()
                continue
            print("\nBuild0> ", end="", flush=True)
            try:
                final = self.respond(text)
                # Teks sudah di-stream saat generasi; hanya cetak ulang
                # kalau jawaban akhir berbeda (misal hasil tool deterministik).
                if final.strip() != self._last_streamed.strip():
                    print(final)
            except RuntimeError as exc:
                print(f"\n[error] {exc}")


# ------------------------------------------------------------------ self test
def self_test() -> int:
    print("[1] Tokenizer ...", end=" ")
    corpus = [
        "<|user|> halo <|rel|> Halo, aku Build0. <|end|>",
        "<|user|> hitung 2+2 <|rel|> [CALC: 2+2] <|end|>",
    ]
    tok = RelTokenizer().fit(corpus, vocab_size=128)
    for line in corpus:
        assert tok.decode(tok.encode(line)) == line
    print("OK")

    print("[2] Model forward/backward ...", end=" ")
    cfg = GPTConfig(vocab_size=len(tok), d_model=32, n_heads=2, n_layers=1, block_size=32)
    weights = init_weights(cfg, seed=7)
    batch = np.array([tok.encode(corpus[0])[:32]], dtype=np.int64)
    _, cache = forward_numpy(weights, cfg, batch, cache={})
    loss, grads = backward_numpy(weights, cfg, cache, batch)
    assert math.isfinite(loss) and loss > 0, loss
    assert np.any(np.abs(grads["wte"]) > 0)
    save_weights(weights, Path(os.environ.get("TEMP", "/tmp")) / "relai_selftest.npz")
    assert load_weights(Path(os.environ.get("TEMP", "/tmp")) / "relai_selftest.npz").keys() == weights.keys()
    print(f"OK (loss awal {loss:.3f})")

    print("[3] Command router ...", end=" ")
    checks = {
        "[CALC 2+2]": "[CALC: 2+2]",
        "[time]": "[TIME]",
        "[NOTE_SAVE beli kopi": "[NOTE_SAVE: beli kopi]",
        "[SHELL ls -la]": "[SHELL: ls -la]",
        "[HITUNG: 3*3]": "[CALC: 3*3]",
    }
    for src, expected in checks.items():
        norm, _ = parse_commands(src)
        assert norm == expected, (src, norm, expected)
    assert parse_commands("Halo, apa kabar?")[1] == []
    print("OK")

    print("[4] Tools & memori ...", end=" ")
    agent = RelAgent.__new__(RelAgent)
    agent.auto_approve = True
    agent.memory = MemoryStore(Path(os.environ.get("TEMP", "/tmp")) / "relai_selftest.sqlite3")
    try:
        assert safe_eval("2+3*4") == 14
        assert len(agent.execute_tool("TIME", "")) > 10
        assert agent.execute_tool("CALC", "6*7") == "42"
        assert "tersimpan" in agent.execute_tool("NOTE_SAVE", "beli kopi").lower()
        assert "beli kopi" in agent.execute_tool("NOTE_READ", "")
        agent.memory.extract_and_store("Nama saya Budi dan saya tinggal di Bandung.", "Halo!")
        assert agent.memory.search("Bandung")
        assert agent.memory.stats()["facts"] >= 2
    finally:
        agent.memory.close()
    print("OK")
    print("\nSemua tes lulus.")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build0 - agen CLI mandiri")
    p.add_argument("--checkpoint-dir", default=str(CKPT_DIR))
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--db", default=str(ROOT / "agent" / "memory.sqlite3"))
    p.add_argument("--yes", action="store_true", help="auto-izinkan tool (hati-hati)")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="default greedy; naikkan jika ingin variasi (model kecil mudah ngaco)")
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument("--history", action="store_true",
                   help="aktifkan sliding window multi-giliran (butuh data multi-turn; default mati)")
    p.add_argument("--memory-context", action="store_true",
                   help="sisipkan fakta memori ke prompt (eksperimen; default mati)")
    p.add_argument("--no-guard", action="store_true",
                   help="matikan guard data-driven (uji kemampuan model murni)")
    p.add_argument("--guard-threshold", type=float, default=0.38)
    p.add_argument("--no-color", action="store_true", help="diterima; CLI ini tidak memakai warna")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        return self_test()
    agent = RelAgent(
        ckpt_dir=Path(args.checkpoint_dir), data_dir=Path(args.data_dir),
        db_path=args.db, auto_approve=args.yes,
        temperature=args.temperature, top_k=args.top_k,
        use_history=args.history,
        use_memory_context=args.memory_context,
        use_guard=not args.no_guard,
        guard_threshold=args.guard_threshold,
    )
    try:
        agent.run()
        return 0
    finally:
        agent.memory.close()


if __name__ == "__main__":
    sys.exit(main())

