# Build0 — AI from scratch, generated curriculum

**Build0** adalah proyek Android/Termux + PC yang membangun model bahasa kecil **100% dari nol**:

- bobot acak;
- tokenizer BPE/character **dibangun sendiri**;
- tidak memakai pre-trained model;
- tidak memakai `transformers`, `huggingface_hub`, `tokenizers`, atau `chromadb`;
- tidak ada daftar kalimat hardcoded; hanya **persona minimal + template + slot kosakata**;
- contoh latih dihasilkan otomatis;
- held-out dipisahkan;
- tidak ada `if "siapa kamu" -> print(...)` di runtime.

## Struktur profesional

```
Build0/
├── README.md
├── pyproject.toml
├── .gitignore
├── configs/
├── src/
│   └── build0/
│       ├── __init__.py
│       ├── tokenizer.py
│       └── model.py
├── training/
│   ├── train_stage.py
│   ├── template_generator.py
│   ├── curriculum_manager.py
│   ├── evaluate_stage.py
│   ├── eval_harness.py
│   └── baseline.py
├── agent/
│   ├── __init__.py
│   ├── rel_agent.py
│   ├── memory_store.py
│   └── intent_guard.py
├── data/
│   ├── persona.json
│   ├── templates/
│   │   ├── grammar.json
│   │   └── words.json
│   ├── stage_1_generated.txt
│   ├── stage_2_generated.txt
│   ├── stage_3_generated.txt
│   ├── heldout/
│   └── guard_intents.jsonl
├── scripts/
│   ├── generate_data.sh
│   ├── train.sh
│   └── run.sh
├── tests/
├── checkpoints/
├── logs/
└── docs/
```

Pola: **prepare data → tokenizer → model → train → evaluate → agent**, dengan `src/`, `data/`, `scripts/`, `tests/`, `checkpoints/`, `logs/`, `docs/`.

## Cepat

```powershell
cd "C:\Users\Hades\Documents\Default Project\Build0"

python training/template_generator.py --count 1000
python training/curriculum_manager.py --split-heldout --frac 0.15
python training/curriculum_manager.py --validate

python training/train_stage.py --stage 1 --epochs 20
python training/train_stage.py --stage 2 --epochs 20 --replay-frac 0.30
python training/train_stage.py --stage 3 --epochs 20 --replay-frac 0.30

python training/baseline.py
python training/eval_harness.py
python agent/rel_agent.py --no-color
```

Kalau `python` tidak di PATH di PC ini, pakai `py -3`.

## Nama persona

- `Nama ku Build0.`
- `Aku Build0, asisten AI yang bisa membantu mu.`

Semua dari `data/persona.json`, bukan string di Python.

## Template

```json
{"user": "{greet}, siapa {who}?", "rel": "{identity}"}
{"user": "nama saya {name}", "rel": "Halo {name}."}
```

Slot `{name}` dari `data/templates/words.json`. `[slot]` tidak dipakai agar tidak bentrok tool tag nanti.
