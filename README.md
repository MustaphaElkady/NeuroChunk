# NeuroChunk

**Reproducible temporal-neural semantic chunking research framework**

NeuroChunk studies document segmentation with recurrent neural boundary models
(ALIF, LIF, and GRU), followed by source-preserving chunk construction and
retrieval experiments. The repository separates model inference, chunking
policy, retrieval, and evaluation so that predictions remain auditable and
scientific decisions are not hidden inside one pipeline.

> **Current release:** Phase 0/1 artifact verification is recorded as passed on
> the user's WSL workstation. Phase 2 inference/chunking/retrieval tools are
> included as smoke tests and engineering previews. The full-dataset preview is
> **not an FC200 benchmark implementation** and always remains
> `benchmark_eligible: false`.

## Project status

| Area | Status | Notes |
|---|---|---|
| Phase 0 — environment audit | Recorded | WSL2 / Ubuntu; RTX 3050 Laptop GPU detected in the workstation report |
| Phase 1 — artifact audit | **Passed on workstation** | ALIF/LIF/GRU Epoch-5 strict loading, linked train calibrations, shared provenance, pinned checkpoint revision, and BGE-M3 snapshot/blob verification |
| Phase 2 — one-document inference | **Implemented** | Smoke test only; no boundary-quality claim |
| Chunk construction | **Engineering preview** | Lossless raw boundary splits; no min/max policy or merge optimization |
| One-document retrieval | **Engineering preview** | Diagnostic only |
| Full-corpus preview | **Engineering preview** | Global retrieval + BGE-M3 context tokenizer; not FC200 parity |
| Official FC200 comparison | **Not claimed** | Requires frozen per-document retrieval and Llama-tokenizer context packing |

The Phase 0/1 status is summarized in [`reports/PHASE01_STATUS.md`](reports/PHASE01_STATUS.md).
Machine-specific JSON reports and generated results are local-only and gitignored.

## Scientific design

- **Boundary models:** full Seed 0 / Epoch 5 ALIF, LIF, and GRU checkpoints.
- **Embedding:** `BAAI/bge-m3`, revision
  `5617a9f61b028005a4858fdac845db406aefb181`, CLS pooling, 1024 dimensions,
  L2 normalization, float32.
- **Input limit:** 512 tokens per line for BGE embedding. This is separate from
  any retrieval context budget.
- **Source units:** non-empty physical text lines defined by Python
  `str.splitlines()` (Notebook cell 89). Original physical line numbers and
  line contents are preserved.
- **Boundary scores:** `sigmoid(logit)` followed by the saved train-calibrated
  threshold for each model (Notebook cell 89). No test-set recalibration.
- **Alignment:** `N` source lines produce exactly `N-1` boundary logits.
- **State:** recurrent state resets at document boundaries.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
[`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md), and
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Repository layout

```text
configs/                  Local path/configuration template
docs/                     Architecture, protocol, and phase documentation
references/               Small, sanitized provenance manifests
scripts/                  Environment, artifact, inference, chunk, retrieval CLIs
src/neurochunk/           Model and artifact-audit modules
tests/                    Deterministic unit/regression tests
artifacts/                Local-only checkpoints, calibrations, model snapshots
reports/                  Local-only audit and experiment outputs
```

## Environment setup

The reproducible target environment is WSL2/Ubuntu, Python 3.11.11, PyTorch
2.5.1, and CUDA 12.1 runtime. The Conda environment is isolated as `neurochunk`.

```bash
conda env create -f environment.yml
conda activate neurochunk
python scripts/phase0_environment.py
pytest -q
```

Do not install a separate CUDA Toolkit solely for PyTorch. Confirm that the
NVIDIA driver is visible inside WSL with `nvidia-smi`. The assistant's build
container is not a substitute for testing the user's GPU.

## Recover and verify model artifacts

The checkpoint source is a private Hugging Face **dataset** repository pinned
to revision `79ac902aaffc3680744c865c691abb41efba67ac`. Do not use `main` or
substitute pilot weights.

```bash
export HF_TOKEN="<read-only Hugging Face token>"
python scripts/hf_checkpoint_inventory.py
python scripts/hf_checkpoint_inventory.py --download
```

The inventory downloads only the configured six source files: three full
Epoch-5 checkpoint sources and their matching train calibration reports. The
GRU source is a ZIP; the expected member is extracted as a derived local copy.

Locate the exact BGE-M3 Hugging Face cache snapshot (do not download it
automatically):

```bash
REV=5617a9f61b028005a4858fdac845db406aefb181
export NEUROCHUNK_BGE_PATH="$HOME/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/$REV"
python scripts/phase1_artifact_audit.py
```

The Phase 1 audit checks checkpoint/config/provenance/calibration fingerprints,
strict state loading, deterministic CPU forwards, BGE-M3 structure, and exact
Hugging Face cache/blob provenance. `strict=True` is compatibility evidence;
it does not by itself prove equivalence to the original training implementation.

## Phase 2 — one-document smoke test

Before running, provide the authorized HiCBench archive and a successful
source-integrity report at `reports/hicbench_source_integrity_audit.json`.
The report must cover 130 documents, 1,200 questions (T1=659, T2=541), and
zero unaligned non-empty evidence strings.

```bash
python scripts/phase2_real_data_smoke.py \
  --project-root . \
  --archive /path/to/HiCBench_forensic_bundle.zip \
  --phase1-report reports/phase1_artifact_audit.json \
  --source-audit reports/hicbench_source_integrity_audit.json \
  --device cpu \
  --engineering-preview
```

`--engineering-preview` is accepted only for the exact previously audited
bundle and source-audit report hashes embedded in the script. It is not a
benchmark run. The non-preview path additionally requires the original archive
SHA256 gate. Outputs are written under `reports/` and are gitignored.

## Chunk and retrieval engineering previews

After a smoke run, the raw chunk preview can be built from the saved predictions:

```bash
python scripts/build_chunk_preview.py \
  --summary /path/to/engineering-preview/summary.json \
  --archive /path/to/HiCBench_forensic_bundle.zip
```

The one-document retrieval path is split into two commands:

```bash
python scripts/retrieval_preview.py --summary /path/to/chunk-preview/summary.json
python scripts/evaluate_retrieval_preview.py --summary /path/to/retrieval-preview/summary.json
```

These tools preserve full source text, verify hashes, split long chunks into
non-overlapping BGE windows, use CPU FAISS `IndexFlatIP`, and pack complete
chunks without truncation. They are engineering diagnostics, not FC200 scores.

## Full-dataset engineering preview

The resumable runner processes the 130-document / 1,200-question corpus and
writes document/question caches plus per-model indexes and summaries:

```bash
python scripts/full_dataset_preview.py \
  --archive /path/to/HiCBench_forensic_bundle.zip \
  --output reports/full_dataset_preview_v1
```

It uses global cross-document retrieval and BGE-M3 token counting for the
preview context budget. The archived FC200 protocol records per-document
retrieval and a Llama tokenizer for the 4096-token context budget. These are
material differences, so this runner sets `benchmark_eligible: false`. Do not
compare its Evidence Recall directly with published FC200 values.

Post-run analysis reads saved outputs only:

```bash
python scripts/analyze_full_dataset_preview.py --root reports/full_dataset_preview_v1
python scripts/document_cluster_bootstrap.py \
  --input reports/full_dataset_preview_v1/analysis/per_question_comparison.csv
```

## Tests

```bash
pytest -q
python -m compileall -q src scripts tests
```

Tests use synthetic fixtures. They do not download models or datasets and do
not replace an end-to-end run on the target workstation.

## Data, privacy, and licensing

Raw HiCBench data, evidence text, checkpoints, BGE-M3 weights, embeddings,
FAISS indexes, and generated retrieval caches must remain outside Git. See
[`DATASET_POLICY.md`](DATASET_POLICY.md), [`LICENSE_STATUS.md`](LICENSE_STATUS.md),
and [`NOTICE.md`](NOTICE.md). The repository does not grant third-party data
or model rights.

## Citation and benchmark claims

Cite the original NeuroChunk notebook, the relevant model/checkpoint sources,
BGE-M3, HiCBench, and the FC200/HiChunk reference when publishing results.
Only claim FC200 reproduction after the exact dataset, context builder,
per-document retrieval scope, tokenizer revision, top-k, and official metric
are verified against the frozen protocol.
