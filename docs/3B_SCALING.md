# Build0 → target ~3B

Dataset sudah disiapkan untuk ukuran lebih besar. **Namun `Build0` engine saat ini micro-GPT NumPy ~2M**, bukan pipeline production 3B.

## Data

- `COUNT=20000`
- knowledge generated
- held-out 15%
- no hardcoded concrete examples

Hasil lokal sekarang mencapai ~16k valid karena uniqueness template, bukan wajib 20k per stage.

## Target model

`configs/build0-3b.json`:

```json
{"d_model": 2560, "n_heads": 20, "n_layers": 36, "block_size": 2048, "vocab_size": 2048, "ff_mult": 4}
```

Perkiraan parameter ~**2,9 B** (3B target).

## Yang belum tersedia di kode Build0

Untuk benar-benar training 3B from scratch di Google Colab, masih perlu:
- PyTorch **CUDA** (saat ini torch backend belum `.to("cuda")` penuh),
- mixed precision bf16/fp16,
- gradient checkpointing,
- 8-bit optimizer / sharding,
- streaming dataset (tidak semua kalimat di RAM),
- checkpoint ke Google Drive,
- dataset jauh lebih besar.

Jadi `Build0 Large` untuk data lebih besar tidak otomatis berarti 3B model.
GitHub di sini dipakai backup source/data; training 3B harus di Colab dengan resource besar, dan **tetap tidak memakai pre-trained** kalau aturan from-scratch dipertahankan.

Peringatan jujur: 3B from-scratch dengan ~16k kalimat bersih tidak akan menjadi model profesional. Itu hanya scaling eksperimen. Untuk hasil nyata perlu jutaan kalimat bersih + compute besar, atau berhenti di micro model untuk konsistensi bahasa.
