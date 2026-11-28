# Build0 Architecture

Build0 is intentionally small and inspectable.

```
data/persona.json + templates/grammar.json + templates/words.json
        -> training/template_generator.py
        -> generated dataset + heldout
        -> src/build0/tokenizer.py
        -> src/build0/model.py
        -> checkpoints/
        -> agent/rel_agent.py + memory + intent guard
```

No pre-trained weights. No external tokenizer. No heavy dependencies. Training uses NumPy; PyTorch is optional.

Folders:
- `src/build0`: library (tokenizer + model)
- `training`: CLI scripts for generate/train/eval
- `agent`: runtime CLI + memory + data-driven guard
- `data`: minimal seed + generated + heldout
- `scripts`: shell entry points
- `tests`: smoke tests
- `checkpoints`, `logs`, `configs`, `docs`
