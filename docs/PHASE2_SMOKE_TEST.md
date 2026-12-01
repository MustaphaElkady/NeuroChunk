# NeuroChunk — Engineering preview and Phase 2

The original research gate is unchanged: a normal invocation refuses an archive
whose SHA256 differs from the original historical reference. The supplied
forensic ZIP has passed local internal integrity and source linkage checks, but
its archive identity has not been reconciled with the historical archive.

The explicitly requested engineering preview is a separate, non-benchmark
execution on exactly the previously audited local archive and source-audit
report, pinned by SHA256. It uses the restored original Epoch-5 checkpoints,
train calibrations, and local BGE-M3 dense encoder. It never trains, changes
original files, downloads models, constructs chunks, or measures retrieval.

Run from the existing project directory in the active `neurochunk` environment:

```bash
python -u scripts/phase2_real_data_smoke.py --engineering-preview --device cpu --batch-size 2
```

The default selection is the smallest document by raw size with at least two
nonempty physical text lines, without considering labels or prediction scores.
Use `--document exact_filename.txt` to choose another. CPU is the conservative
FP32 choice for a 4 GB GPU. CUDA may be selected explicitly. No automatic
fallback changes device or precision. The encoder loads the trusted, hash-pinned
local tensor file with strict state-dict loading; this avoids depending on the
Transformers from_pretrained .bin loader with the project's pinned Torch 2.5.1.
The script never downloads or changes the original model files.

Outputs are saved to `reports/engineering_preview/<run_id>/summary.json` and
`predictions_<document>.json`, with source line numbers, untruncated token counts,
logits, probabilities, thresholds, timings and memory. Existing reports are not
replaced. The summary is marked ENGINEERING_PREVIEW_EXECUTED and benchmark_eligible=false.
The original archive fingerprint and historical provenance gap are retained.
Physical-line extraction and ALIF/LIF threshold semantics still require the
original notebook before scientific Phase 2 sign-off. This preview cannot unlock
formal Phase 3 or final comparison.

The provided project tests cover the preview gate, strict tensor loading with
a tiny mocked encoder fixture, and transition contracts. BGE-M3 weights and the
HiCBench ZIP are not in the uploaded project; full target-device execution must
occur on the user's WSL machine. No model-performance metric is inferred from
synthetic tests.
