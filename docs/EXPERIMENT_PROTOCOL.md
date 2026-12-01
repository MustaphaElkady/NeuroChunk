# Experimental Protocol — Frozen Rules

This document records constraints that must hold when the later inference, chunking, and retrieval phases are implemented.

## Model comparison

Compare the full Seed 0 / Epoch 5 ALIF, LIF, and GRU checkpoints. The exploratory GRU pilot is a separate experiment and cannot substitute for the full GRU model.

## Input and transition alignment

1. Preserve original document bytes/text and physical line numbering.
2. Extract non-empty lines according to the notebook's source-unit definition.
3. Embed each line with the pinned BGE-M3 revision, CLS pooling, 1024 dimensions, L2 normalization, float32.
4. Apply max 512 tokens to the embedding representation of each line only.
5. For `N` embedded lines, each boundary model must emit exactly `N-1` logits/scores.
6. Reset sequential model state at the document boundary.

## Calibration

Use only the saved full-model train calibration artifacts. Do not re-calibrate on HiCBench test data or use validation/test labels to select thresholds. Verify checkpoint, train-data, and embedding-manifest hashes before inference.

## Chunking

Chunk construction is a separate policy stage. Keep the original predictions immutable. Record the policy, token budget, min/max chunk size, any forced split/merge, and exact source line spans. Preserve all original source text; no silent deletion.

## Retrieval comparison

The archived FC200 comparison protocol records per-document retrieval, `IndexFlatIP`, `faiss-cpu`, top-k 128, and 4096-token context budget. These are baseline conditions, not default NeuroChunk chunk-size settings. For a fair comparison, change only the chunking method where possible and record any deviations.

## Metrics

Report boundary Precision/Recall/F1 separately from downstream Evidence Recall and retrieval metrics. Report runtime, peak RAM, and peak VRAM with measurement method. Do not infer energy efficiency from spike counts or runtime alone.

## Statistical integrity

- Separate exploratory pilot outputs from final evaluation.
- Keep train/validation/test splits frozen.
- Use multiple seeds for final claims where computationally feasible.
- Report confidence intervals and negative/mixed results.
- Never tune chunking thresholds or policies on the final test set.
