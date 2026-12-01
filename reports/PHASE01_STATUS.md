# NeuroChunk — Phase 0/1 Status

Updated: 2026-12-01

## Executive status

- **Phase 0: workstation environment evidence available.** The included `phase0_environment.json` was produced on the user's WSL2 workstation and records Python 3.11.11, Conda `neurochunk`, PyTorch 2.5.1 with CUDA 12.1, and an NVIDIA GeForce RTX 3050 Laptop GPU.
- **Phase 1: INCOMPLETE.** The user's workstation audit records ALIF, LIF, and GRU strict loading plus CPU forward/repeatability as valid; all three train calibrations and shared provenance as valid; and the pinned checkpoint-source revision as verified. The BGE-M3 local snapshot is missing.
- **No training or model download was performed during this package hardening.**
- **Phase 2 remains blocked.** Do not begin real-document inference, HiCBench preparation, chunking, or retrieval until Phase 1 passes and the HiCBench source/data gate is satisfied.

## 1. User workstation evidence included in this package

Source reports:

- `reports/phase0_environment.json`
- `reports/phase1_artifact_audit_workstation_pre_hardening.json`
- `reports/hf_checkpoint_inventory.json`

The workstation Phase 1 report records:

| Check | Result |
|---|---|
| ALIF Epoch-5 strict load + CPU forward | PASSED |
| LIF Epoch-5 strict load + CPU forward | PASSED |
| GRU Epoch-5 strict load + CPU forward | PASSED |
| GRU ZIP member verification | PASSED |
| ALIF/LIF/GRU shared model provenance/config | PASSED |
| Three train-only calibrations linked to their checkpoints | PASSED |
| Checkpoint dataset revision | PASSED |
| BGE-M3 local snapshot | MISSING |
| Overall audit | INCOMPLETE, exit code 2 |

The expected BGE-M3 model/revision in the archived run manifest is `BAAI/bge-m3` / `5617a9f61b028005a4858fdac845db406aefb181`. The manifest's `/kaggle/working/...` snapshot path is historical; it is not itself a local model snapshot on the WSL workstation.

## 2. Hardening applied to the Phase 1 auditor

### BGE-M3 validation

`src/neurochunk/phase1.py` now checks:

- Exact BGE-M3 XLM-R configuration expected at the pinned revision: `model_type=xlm-roberta`, `hidden_size=1024`, `intermediate_size=4096`, `num_attention_heads=16`, `num_hidden_layers=24`, `max_position_embeddings=8194`, and `vocab_size=250002`.
- Presence of tokenizer assets and real model weight files.
- Safetensors headers or safe PyTorch state-dictionary metadata, expected word-embedding shape, and final transformer-layer tensors.
- Weight index/shard references when a shard index is present.
- Exact Hugging Face cache snapshot path for the pinned revision and weight symlinks to Hugging Face LFS/Xet content-addressed blobs. A folder name such as `bge_m3_5617a9f61b02` is not accepted as revision proof.
- The `embedding_local_snapshot` path in the run manifest. If that historical path exists, the audit checks path identity or tree-content equality; if absent, it is explicitly reported as a historical path not present on the current machine.

The audit does not download BGE-M3 and does not load the full BGE-M3 weights into GPU memory.

### Checkpoint-source SHA256 verification

The auditor now verifies all six required local files under `artifacts/source_hf/` against the `downloads[].sha256` values in `hf_checkpoint_inventory.json`. For LFS files it also requires equality with `required_file_inventory[].lfs_sha256`. File size and the configured exact six-file inventory are checked too.

### Scientific boundary

`strict=True` verifies state-dictionary key/shape compatibility. It does not, on its own, establish mathematical equivalence with the original training code. The original notebook/training-implementation comparison remains a separate scientific sign-off item; no model equations or checkpoint weights were changed in this hardening.

## 3. Package-validation environment (separate from the workstation)

The cleaned project was tested in the separate CPU build container:

- `pytest -q -p no:cacheprovider`: **16 passed**.
- The hardened Phase 1 audit re-run against the included local artifacts: **INCOMPLETE**, exit code 2.
- ALIF/LIF/GRU: all strict load + CPU forward checks passed.
- Three calibrations: all valid and linked.
- Checkpoint-source inventory: pinned revision verified; **6/6 local source files SHA256-verified**, including LFS SHA256 checks where present.
- BGE-M3: **MISSING** in the uploaded project archive and in the build-container search roots.

See `reports/phase1_artifact_audit_package_check.json` for this package-validation run. It is not a report from the user's RTX 3050 workstation.

## 4. Remaining work before Phase 1 can pass

1. Locate the exact existing BGE-M3 revision in the workstation's Hugging Face cache, or establish an approved recovery source. Do not assume that the historical Kaggle path exists locally.
2. Point `NEUROCHUNK_BGE_PATH` to the exact Hugging Face cache snapshot directory, or allow the auditor's default cache search to find it.
3. Re-run `python scripts/phase1_artifact_audit.py` on WSL and inspect the new JSON report. The expected exit code is `0` only if the BGE snapshot and all other checks pass.
4. Review the training-source architecture equations against the extracted inference classes before final scientific sign-off.

No retraining, checkpoint replacement, or Phase 2 work is authorized by this status report.
