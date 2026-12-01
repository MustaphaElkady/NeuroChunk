# Phase 2 — One-Document Boundary Inference Smoke Test

## Purpose

`scripts/phase2_real_data_smoke.py` validates the
real-data inference path for one verified HiCBench document. It loads the
previously audited Epoch-5 ALIF/LIF/GRU checkpoints and train calibrations,
loads the pinned local BGE-M3 snapshot, embeds each non-empty physical line,
and emits one score for each adjacent line transition.

It does not train, recalibrate, construct chunks, build an index, or measure
boundary quality against labels.

## Notebook parity

Notebook cell 89 reads UTF-8 text with `str.splitlines()`, retains non-empty
lines using `line.strip()`, and preserves original 1-based physical line
numbers. It then computes `sigmoid(logit)` for ALIF, LIF, and GRU and compares
each probability against its saved train-calibrated threshold. The runner uses
the same rules, including Python's Unicode line separators.

## Required local inputs

- `reports/phase1_artifact_audit.json` with status `PASSED`.
- `reports/hicbench_source_integrity_audit.json` with accepted status, 130
  documents, 1,200 questions, T1=659, T2=541, and zero unaligned non-empty
  evidence strings.
- The authorized HiCBench ZIP and exact pinned BGE-M3 local snapshot.
- Checkpoint/calibration artifacts recovered from the pinned Hugging Face
  dataset revision.

No dataset, checkpoint, or embedding weights are committed to Git.

## Run

```bash
python scripts/phase2_real_data_smoke.py \
  --project-root . \
  --archive /path/to/HiCBench_forensic_bundle.zip \
  --phase1-report reports/phase1_artifact_audit.json \
  --source-audit reports/hicbench_source_integrity_audit.json \
  --device cpu \
  --engineering-preview
```

`--engineering-preview` is accepted only for the exact previously audited bundle
and source-audit report hashes embedded in the script. It is explicitly
non-benchmark. Omit the flag only when the archive matches the original
reference SHA256 gate.

## Outputs

The run writes a timestamped directory under `reports/engineering_preview/`
or `reports/phase2_smoke/`, containing predictions and `summary.json`. These
files may include document-level metadata and should remain local.
