# Reproducibility and Artifact Provenance

## Immutable references

| Artifact/source | Pinned identifier | Role |
|---|---|---|
| NeuroChunk checkpoint dataset | `mustaphaelkady/neurochunk-wikisection-checkpoints` | Full Seed 0 / Epoch 5 weights and calibration |
| Checkpoint dataset revision | `79ac902aaffc3680744c865c691abb41efba67ac` | Exact revision specified by Notebook cell 85 |
| BGE-M3 | `BAAI/bge-m3` | Line embeddings |
| BGE-M3 revision | `5617a9f61b028005a4858fdac845db406aefb181` | Revision recorded in the archived FC200 run manifest |
| WikiSection prepared data | `wikisection_prepared_manifest.json` in the pilot archive | Split counts and SHA256 reference |
| FC200 baseline run | `20261129T181225660240Z` | Archived comparison reference only |

## Required full-model artifacts

The notebook's pinned download cell (cell 85) lists the following source files:

- ALIF Epoch 5 checkpoint and train calibration.
- LIF Epoch 5 checkpoint and train calibration.
- GRU Epoch 5 checkpoint ZIP and train calibration.

The GRU ZIP must contain exactly the expected member:

`neurochunk_experiments/gru_full_train_seed0_epoch05.pt`

The full GRU checkpoint must never be replaced with `gru_boundary_train_pilot_v1.pt`.

## Calibration validation

The LIF checkpoint also records `inputs.alif_reference_sha256`; the audit verifies that this equals the SHA256 of the restored ALIF checkpoint.

The notebook calibration files are expected to include:

- `split: train`
- `seed: 0`
- `epoch: 5`
- `threshold` in finite `[0, 1]`
- `inputs.checkpoint_sha256`
- `inputs.train_sha256`
- `inputs.embedding_manifest_sha256`

Each hash is checked against the loaded checkpoint and the shared model provenance. Validation/test-derived thresholds are rejected.

## Model group provenance

The audit checks that all three full checkpoints refer to the same:

- Training-data SHA256.
- Embedding-manifest SHA256.

It also checks that ALIF and LIF configurations match apart from `adaptation_gain`, with ALIF `0.15` and LIF `0.0`, and that the full GRU hidden size is `64`.

## Embedding contract

- BGE-M3 revision: `5617a9f61b028005a4858fdac845db406aefb181`.
- CLS pooling.
- 1024 dimensions.
- L2 normalization.
- float32 output.
- 512-token maximum per line.

The 512-token limit is an embedding input limit. It does not truncate the original document text and is not a final chunk-size setting.

## Report provenance

Every local audit produces JSON with a UTC timestamp, paths, hashes, validation status, and checks. Run the audit from the activated Conda environment. Do not overwrite or edit the original model/checkpoint files. The GRU archive member may be extracted into `artifacts/checkpoints/` as a derived copy; its SHA256 is checked against the member before use.

## Host distinction

Reports created in the ChatGPT build container describe that container only. Run Phase 0 and Phase 1 on the target workstation to produce the authoritative local reports.

## Local Hugging Face source verification

The pinned checkpoint-dataset inventory is not treated as sufficient on its own. The Phase 1 audit compares the six required local files under `artifacts/source_hf/` with the inventory's `downloads[].sha256`, file sizes, and (for LFS objects) `required_file_inventory[].lfs_sha256`. The configured required-file list must match the inventory exactly. The report records per-file results in `checkpoint_source_inventory.files_verification`.

## BGE-M3 snapshot verification

The pinned revision's `config.json` is expected to describe the XLM-RoBERTa architecture: `model_type=xlm-roberta`, hidden size 1024, 24 transformer layers, 16 attention heads, intermediate size 4096, vocabulary size 250002, and 8194 position embeddings. The corresponding pinned configuration is available at:

`https://huggingface.co/BAAI/bge-m3/blob/5617a9f61b028005a4858fdac845db406aefb181/config.json`

The local audit also requires tokenizer assets, a real safetensors or PyTorch weight file, valid shard-index references where applicable, the expected word-embedding tensor shape, and tensors from the final transformer layer. PyTorch `.bin` metadata is read with `weights_only=True` and `map_location=meta`; the audit does not materialize the complete BGE-M3 weights in GPU memory.

Revision proof is deliberately stricter than a folder name or a copied `config.json`: the snapshot must be in the Hugging Face cache directory for the exact commit, and each model-weight symlink must resolve through that repository's blob entry. Standard LFS blobs are checked against their content SHA256. Xet shared blobs are checked against the Hugging Face shared-blob marker, prefix layout, and `.refs` manifest linking the shared blob to the repo-local blob entry. See the [Hugging Face cache layout](https://huggingface.co/docs/hub/en/local-cache) and [Xet cache guidance](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache). A standalone copy without this cache provenance is reported as `UNVERIFIED_REVISION`, not as a verified pinned snapshot.

The run manifest's `embedding_local_snapshot` is also checked. If the historical path exists, the audit requires the same path or identical snapshot tree content. If it does not exist on the current workstation, it is recorded as a historical path not present locally; the pinned revision still has to be independently established from the Hugging Face cache.

## Interpretation boundary for strict loading

`load_state_dict(..., strict=True)` checks that the checkpoint state dictionary has the expected parameter names and tensor shapes. The CPU forward/repeatability smoke test checks that the reconstructed inference module executes deterministically for the test input. Neither check alone proves that the reconstructed inference equations are mathematically identical to the original training implementation. That comparison must be reviewed against the source notebook/training code and documented separately before scientific sign-off.
