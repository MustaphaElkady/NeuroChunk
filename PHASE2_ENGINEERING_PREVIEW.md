# Phase 2 — Chunking and Retrieval Engineering Previews

These scripts are intended to inspect pipeline mechanics and preserve source
traceability. They are not the official FC200 evaluator.

## Chunk construction

```bash
python scripts/build_chunk_preview.py \
  --summary reports/engineering_preview/<run-id>/summary.json \
  --archive /path/to/HiCBench_forensic_bundle.zip
```

The chunk preview cuts at saved boundary predictions and verifies lossless
reconstruction. It does not impose minimum/maximum chunk sizes, merge
adjacent boundaries, or claim optimal chunk quality.

## One-document retrieval preview

```bash
python scripts/retrieval_preview.py --summary /path/to/chunk-preview/summary.json
python scripts/evaluate_retrieval_preview.py --summary /path/to/retrieval-preview/summary.json
```

The one-document path creates non-overlapping token windows, indexes with
`faiss-cpu` `IndexFlatIP`, ranks parent chunks by their best window, and packs
whole chunks without truncation. It is a diagnostic path.

## Full-corpus engineering preview

```bash
python scripts/full_dataset_preview.py \
  --archive /path/to/HiCBench_forensic_bundle.zip \
  --output reports/full_dataset_preview_v1
```

The runner expects the Phase 1 and source-audit reports under `reports/`. It
processes the 130-document/1,200-question dataset, writes per-document caches,
builds a global FAISS index per model, and writes one result per question. It
supports safe resume by validating configuration, corpus, source, and cache
hashes.

**Important benchmark limitation:** this full-corpus preview searches a global
index across documents and counts the 4096-token context budget with the
BGE-M3 tokenizer. The archived FC200 comparison protocol uses per-document
retrieval and a Llama tokenizer for context packing. Therefore the output must
remain `benchmark_eligible: false` and must not be compared to published FC200
Evidence Recall values.

## Post-run analysis

```bash
python scripts/analyze_full_dataset_preview.py --root reports/full_dataset_preview_v1
python scripts/document_cluster_bootstrap.py \
  --input reports/full_dataset_preview_v1/analysis/per_question_comparison.csv
```

Analysis utilities read saved results only; they do not rerun inference.
