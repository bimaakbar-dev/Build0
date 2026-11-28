# Build0

AI dari nol. Nama = **Build0**. Folder = **Build0/**.

Bukan `rel-ai`. Bukan model pre-trained. Bukan `transformers`.

## Referensi struktur (bukan menyalin isi)

Membandingkan pola proyek AI from-scratch: `prepare data -> tokenizer -> model -> train -> sample -> eval -> agent`, dengan pemisahan `src / data / scripts / tests / checkpoints`, seperti proyek AI from-scratch.

- `src/build0/tokenizer.py` = tokenizer dari korpus sendiri.
- `src/build0/model.py` = Micro-GPT dari nol, backprop NumPy manual.
- `training/train_stage.py` = training estafet + experience replay + checkpoint.
- `training/template_generator.py` = generate contoh dari template + slot.
- `training/curriculum_manager.py` = validasi, held-out, mix, add.
- `training/eval_harness.py` + `training/baseline.py` = eval jujur.
- `agent/rel_agent.py` + `agent/memory_store.py` = agen + memori.
- `data/persona.json` = sumber identitas minimal.
- `data/templates/` = grammar + kosakata.

## Tidak hardcoded contoh

Tidak ada `if user == ... -> return answer`. Tidak ada daftar kalimat concrete di kode. Hanya `persona.json`, `grammar.json`, `words.json`, lalu generated dataset.

## Catatan

Template-placeholder memakai `{slot}`, bukan `[slot]`, supaya tidak bentrok dengan tool tag.
