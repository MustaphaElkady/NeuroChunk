# NeuroChunk

**Research status:** Phase 1 FC200 baseline reproduction scaffold. This repository is not yet a validated FC200 reproduction and does not yet contain the ALIF/GRU training experiments.

## Scope

Phase 1 reproduces the retrieval/evidence-recall path used by HiChunk on HiCBench:

1. FC200 chunk construction (200 word-like units in the inspected upstream splitter path).
2. BGE-M3 passage embeddings.
3. FAISS retrieval (top-k = 128 in the current baseline configuration).
4. HiChunk's 4096-token context construction using the Llama 3.1 8B tokenizer.
5. Official Evidence Recall scoring.

The notebook does **not** train ALIF, LIF, or GRU models and does **not** generate answers with Llama. The Llama model is used as a tokenizer for context budgeting only.

## Repository layout

- `notebooks/` — Kaggle Phase 1 reproduction notebook.
- `scripts/` — data preparation, retrieval audit, FC200 evaluation, environment capture, and reproduction gate.
- `data_integrity/` — source-document linkage audit, separate from official scoring.
- `configs/` — experiment configuration draft.
- `tests/` — local unit and pipeline tests.
- `docs/` — research scope and reproduction protocol.
- `reports/` — sanitized audit summaries and known issues.
- `manifests/` — file hashes and prior-run provenance.
- `patches/` — experimental, unapplied FAISS patch proposal (not part of the baseline).

## Current verified state

- The supplied package contains 7 Python scripts, one shell runner, and 6 test modules.
- Local test suite: **17 passed**.
- The supplied HiCBench bundle prepares to 1,200 QA rows, 130 documents, 659 T1 and 541 T2.
- The corrected source-integrity audit reports 24,454 non-empty evidence strings aligned to their linked source documents under non-destructive normalization; 108 evidence strings normalize to empty and are preserved as warnings.
- A prior Kaggle retrieval run completed but its audit returned `REVIEW_REQUIRED`: 1,197/1,200 questions contain duplicate retrieved IDs. No invalid references were reported; index scope remained ambiguous, so the root cause is unresolved.
- The prior FC200 smoke test did not complete because Hugging Face returned HTTP 403 for the gated Llama tokenizer while access was Pending.
- Published reference values in the config are T1 = 74.84 and T2 = 74.61, but the exact paper-row provenance remains provisional pending an archived row capture.

**Do not claim that FC200 has been reproduced successfully yet.** Resolve/review the retrieval duplicate issue, gated tokenizer access, smoke traces, and reference-row provenance first.

## Run on Kaggle

1. Upload `NeuroChunk_Kaggle_Ready_v2.zip` as a Kaggle Dataset and attach it as an Input.
2. Import `notebooks/NeuroChunk_FC200_Reproduction.ipynb` as a Kaggle Notebook.
3. Attach the authorized HiCBench archive as a separate Input, or allow the configured download fallback.
4. Enable Internet and a GPU accelerator.
5. After the Hugging Face gated request is approved, add a Kaggle Secret named `HF_TOKEN` for the same Hugging Face account.
6. Run with `RUN_FULL_EVAL = False`. Cell 2 checks actual access to `config.json` before cloning, installing the main dependencies, or building retrieval.
7. Inspect both T1/T2 smoke traces before manually setting `RUN_FULL_EVAL = True`.

See `README_AR.md` and `docs/REPRODUCTION_PROTOCOL.md`.

## Data and credentials

Raw HiCBench QA/document files, embeddings, FAISS indexes, model weights, Kaggle credentials, and Hugging Face tokens are intentionally excluded. Do not commit them.

## Upstream and references

- Upstream implementation: https://github.com/TencentCloudADP/hichunk
- Reference paper: https://aclanthology.org/2026.acl-long.1372.pdf

## License

No project license has been selected. Keep the repository private until a license is chosen and third-party redistribution rights are confirmed.
