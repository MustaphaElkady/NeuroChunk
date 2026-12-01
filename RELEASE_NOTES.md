# NeuroChunk v0.3.0 — Phase 2 Engineering Preview

## Highlights

- Consolidates the hardened Phase 0/1 foundation with the Phase 2 one-document smoke runner.
- Adds lossless chunk construction, one-document retrieval/evaluation, resumable full-corpus preview, and offline analysis tools.
- Confirms Notebook cell 89 parity for non-empty `str.splitlines()` source units and sigmoid-plus-saved-threshold decisions.
- Adds Unicode line-separator regression coverage.
- Adds repository documentation and data-safety rules.

## Validation

- `python -m compileall -q src scripts tests`: passed.
- `pytest -q -p no:cacheprovider`: 47 passed in the release build container (Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5).
- The target workstation environment remains Python 3.11.11 / PyTorch 2.5.1 + CUDA 12.1; the release-container test run is not a substitute for a final `pytest -q` on that target environment.

## Explicit non-goals

- No model training or recalibration.
- No dataset/model download.
- No raw HiCBench data or model weights in the release archive.
- No claim of official FC200 benchmark parity or reproduction.
