#!/usr/bin/env python3
"""Smoke test: tokenizer, model, validasi format, generated-only tidak pakai hardcode kalimat."""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))

from build0.model import GPTConfig, backward_numpy, forward_numpy, init_weights
from build0.tokenizer import RelTokenizer
from training.template_generator import generate

FORMAT_RE = re.compile(r"^<\|user\|>\s*(.+?)\s*<\|rel\|>\s*(.+?)\s*<\|end\|>$")


class Smoke(unittest.TestCase):
    def test_persona(self):
        p = json.loads((ROOT / "data" / "persona.json").read_text(encoding="utf-8"))
        self.assertEqual(p["name"], "Build0")
        self.assertEqual(p["answers"]["name"], "Nama ku Build0.")

    def test_template_not_hardcoded_sentence(self):
        grammar = json.loads((ROOT / "data" / "templates" / "grammar.json").read_text(encoding="utf-8"))
        # templates punya slot {..} dan kalimat contoh persis tidak wajib ada
        self.assertIn("slots", grammar)
        self.assertTrue(any("{" in str(t) for t in grammar["templates"]["stage_1"]))

    def test_generate_and_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            (data / "templates").mkdir(parents=True)
            (data / "heldout").mkdir()
            for name in ("persona.json", "templates/grammar.json"):
                src = ROOT / "data" / name
                (dst := data / name).parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            generate(data, data / "templates" / "grammar.json", 30, 42)
            lines = [l for l in (data / "stage_1_generated.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertTrue(lines)
            self.assertTrue(all(FORMAT_RE.match(l) for l in lines))

    def test_model_forward_backward(self):
        cfg = GPTConfig(vocab_size=32, d_model=16, n_heads=2, n_layers=1, block_size=16)
        w = init_weights(cfg, seed=1)
        tok = RelTokenizer().fit(["<|user|> halo <|rel|> Halo, aku Build0. <|end|>"], vocab_size=64)
        import numpy as np
        ids = tok.encode("<|user|> halo <|rel|>")[:16]
        batch = np.array([ids], dtype=np.int64)
        _, cache = forward_numpy(w, cfg, batch, cache={})
        loss, grads = backward_numpy(w, cfg, cache, np.where(batch == tok.pad_id, -100, batch))
        self.assertTrue(loss > 0)
        self.assertIn("wte", grads)


if __name__ == "__main__":
    unittest.main()
