# GitHub Actions

## Build0 CI (versi sampai 5000)

Workflow `.github/workflows/build0.yml`, nama **Build0 CI**.

- `run_full=false`: verify saja.
- `run_full=true`: generate data dengan `COUNT=5000` (default), training, artifact `build0-checkpoints`.
- `epochs`: default 20.

## Build0 Large (versi lebih besar)

Workflow `.github/workflows/build0-large.yml`, nama **Build0 Large**.

- manual only
- `count`: default **20000**
- `epochs`: default 20
- `run_full`: default true
- `timeout-minutes: 240`
- artifact `build0-large-checkpoints`

Jalankan:
```
Actions -> Build0 Large -> Run workflow -> main -> run_full=true -> count=20000 -> epochs=20
```

Catatan praktis: dataset besar lebih berat; kalau timeout/RAM menjadi masalah, turunkan `count`, naikkan streaming, atau pakai GPU + model lebih besar.
