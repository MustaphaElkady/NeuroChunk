# Phase 0/1 Package Hardening Changelog

Package version: `0.2.0`

## What changed

1. Flattened the duplicated archive layout. The deliverable has one project root; the nested duplicate project directory is removed.
2. Removed Python bytecode, `__pycache__`, `.pytest_cache`, and Hugging Face cache lock/metadata debris. Original checkpoint files, source HF artifacts, and reports are preserved.
3. Hardened BGE-M3 inspection:
   - exact pinned XLM-R config fields;
   - tokenizer presence;
   - real safetensors/PyTorch weight metadata;
   - expected word-embedding and final-layer tensor metadata;
   - shard-index references;
   - exact Hugging Face cache revision path;
   - model-weight symlinks to Hugging Face LFS/Xet content-addressed blobs;
   - explicit comparison with the run manifest's historical `embedding_local_snapshot` path when present.
4. Hardened checkpoint-source verification by comparing all six configured local source files against the inventory download SHA256, file size, and LFS SHA256 where available.
5. Added negative and positive regression tests for fake safetensors, copied snapshots without revision proof, HF blob integrity, and source-file hash mismatches.
6. Updated README, reproducibility notes, decisions log, and Phase 0/1 status report.

## Validation performed

- Tests: **16 passed**.
- Compile check: `python -m compileall -q src scripts tests` passed.
- Re-run of the hardened audit against the artifacts included in this package: ALIF/LIF/GRU strict load and CPU forward passed; all three calibrations passed; checkpoint source revision passed; **6/6 local source files passed SHA256 verification**.
- Overall Phase 1 remains **INCOMPLETE**, exit code `2`, because the exact BGE-M3 local snapshot is absent from the package and build-container search paths.

## Scope and safety

- No training performed.
- No checkpoint weights modified.
- No model downloads performed.
- No HiCBench inference or Phase 2 work performed.
- The package-check report was generated in a separate CPU build container, not on the user's RTX 3050 workstation. The original WSL workstation reports are preserved separately.
