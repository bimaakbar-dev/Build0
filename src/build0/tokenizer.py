#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build0 (from scratch) - Tokenizer ringan, Python murni + JSON.

Tidak memakai library tokenizers / transformers / huggingface_hub.
Tokenisasi dasar adalah character-level, laluoptional digabung dengan
BPE sederhana (menggabungkan pasangan token paling sering) sampai
ukuran kosakatayang diminta.

Tag khusus dijaga agar tidak pernah dipecah:
    <|user|>  <|rel|>  <|end|>  <pad>  <unk>

Contoh:
    tok = RelTokenizer()
    tok.fit(open('data/stage_1_babble_to_words.txt').read().splitlines())
    tok.save('checkpoints/tokenizer.json')
    ids = tok.encode('<|user|> halo <|rel|> Halo. <|end|>')
    assert tok.decode(ids) == '<|user|> halo <|rel|> Halo. <|end|>'
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

_SPECIAL_RE = re.compile(r"(<\|user\|>|<\|rel\|>|<\|end\|>)")
_SPECIALS = ["<|user|>", "<|rel|>", "<|end|>", "<pad>", "<unk>"]


class RelTokenizer:
    def __init__(self):
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: list[str] = []
        self.merges: list[tuple[int, int, int]] = []
        self.vocab_size = 0

    # ---------- akses cepat ----------
    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def user_id(self) -> int:
        return self.token_to_id["<|user|>"]

    @property
    def rel_id(self) -> int:
        return self.token_to_id["<|rel|>"]

    @property
    def end_id(self) -> int:
        return self.token_to_id["<|end|>"]

    def __len__(self) -> int:
        return len(self.id_to_token)

    # ---------- latih kosakata ----------
    # [UPGRADE-FASE-1] Titik tuning kelahiran: naikkan/turunkan vocab_size atau
    #                  bersihkan korpus di sini bila loss belum turun di CPU.
    def fit(self, texts, vocab_size: int = 512, use_bpe: bool = True) -> "RelTokenizer":
        """Bangun kosakata dari korpus. `texts` bisa list string atau string."""
        if isinstance(texts, str):
            texts = [texts]
        texts = [str(t) for t in texts if str(t).strip()]
        if not texts:
            raise ValueError("Korpus kosong, tidak bisa melatih tokenizer.")

        self.token_to_id = {tok: i for i, tok in enumerate(_SPECIALS)}
        self.id_to_token = list(_SPECIALS)
        self.merges = []
        vocab_size = max(len(_SPECIALS) + 16, int(vocab_size))

        # Karakter normal (tag khusus tidak ikut di-BPE).
        normal_parts = []
        char_counter: Counter[str] = Counter()
        for text in texts:
            for part in _SPECIAL_RE.split(text):
                if not part or part in _SPECIALS:
                    continue
                normal_parts.append(part)
                char_counter.update(part)

        for char, _ in sorted(char_counter.items(), key=lambda kv: (-kv[1], kv[0])):
            if len(self.id_to_token) >= vocab_size:
                break
            if char not in self.token_to_id:
                self.token_to_id[char] = len(self.id_to_token)
                self.id_to_token.append(char)

        seqs = [[self.token_to_id[ch] for ch in part] for part in normal_parts]

        # [UPGRADE-FASE-2] Perluasan kosakata subword/BPE: sesuaikan ambang
        #                  frekuensi pasangan (>=2) atau target vocab_size di sini
        #                  tanpa mengubah id token lama (token lama tetap utuh).
        if use_bpe:
            seen_pairs: set[tuple[int, int]] = set()
            while len(self.id_to_token) < vocab_size:
                counts: Counter[tuple[int, int]] = Counter()
                for seq in seqs:
                    for i in range(len(seq) - 1):
                        counts[(seq[i], seq[i + 1])] += 1
                candidates = [(freq, pair) for pair, freq in counts.items()
                              if freq >= 2 and pair not in seen_pairs]
                if not candidates:
                    break
                _, pair = max(candidates, key=lambda item: (item[0], -item[1][0], -item[1][1]))
                seen_pairs.add(pair)
                a, b = pair
                new_token = self.id_to_token[a] + self.id_to_token[b]
                if new_token in self.token_to_id:
                    continue
                new_id = len(self.id_to_token)
                self.token_to_id[new_token] = new_id
                self.id_to_token.append(new_token)
                self.merges.append((a, b, new_id))
                # Terapkan merge ke semua sekuens.
                for si, seq in enumerate(seqs):
                    out = []
                    i = 0
                    while i < len(seq):
                        if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                            out.append(new_id)
                            i += 2
                        else:
                            out.append(seq[i])
                            i += 1
                    seqs[si] = out

        self.vocab_size = len(self.id_to_token)
        return self

    # ---------- encode / decode ----------
    def _encode_normal(self, text: str) -> list[int]:
        ids = [self.token_to_id.get(ch, self.unk_id) for ch in text]
        if not self.merges or not ids:
            return ids
        for a, b, new_id in self.merges:
            out = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode(self, text: str) -> list[int]:
        """Ubah teks menjadi daftar id; tag khusus tetap utuh."""
        result: list[int] = []
        for part in _SPECIAL_RE.split(text or ""):
            if not part:
                continue
            if part in ("<|user|>", "<|rel|>", "<|end|>"):
                result.append(self.token_to_id[part])
            elif part in ("<pad>", "<unk>"):
                result.append(self.token_to_id[part])
            else:
                result.extend(self._encode_normal(part))
        return result

    def decode(self, ids) -> str:
        return "".join(self.id_to_token[int(i)] for i in ids if 0 <= int(i) < len(self.id_to_token))

    # ---------- persistensi ----------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "token_to_id": self.token_to_id,
            "id_to_token": self.id_to_token,
            "merges": [list(m) for m in self.merges],
            "vocab_size": self.vocab_size,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "RelTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        tok.token_to_id = data["token_to_id"]
        tok.id_to_token = data["id_to_token"]
        tok.merges = [tuple(m) for m in data.get("merges", [])]
        tok.vocab_size = data.get("vocab_size", len(tok.id_to_token))
        return tok


if __name__ == "__main__":
    import sys
    corpus = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if len(sys.argv) > 1 else [
        "<|user|> halo <|rel|> Halo, aku Build0. <|end|>",
        "<|user|> siapa kamu <|rel|> Aku Build0. <|end|>",
    ]
    t = RelTokenizer().fit(corpus, vocab_size=256)
    sample = "<|user|> halo <|rel|> Halo, aku Build0. <|end|>"
    ids = t.encode(sample)
    print("vocab:", len(t), "merges:", len(t.merges))
    print("ids  :", ids)
    print("roundtrip:", t.decode(ids) == sample)
