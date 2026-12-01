# NeuroChunk Architecture — Phase 0/1 Foundation

## Architectural direction

NeuroChunk combines the verified controller/service/provider separation observed in Mini-RAG with the scientific pipeline in the NeuroChunk notebook. The project remains a research framework; FastAPI, SQL databases, and LLM generation are optional future application concerns, not core dependencies.

## Current Phase 0/1 structure

```text
CLI scripts
  ├── phase0_environment.py
  │     └── neurochunk.phase0
  │           ├── OS / WSL / Conda inspection
  │           ├── RAM / disk / CPU inspection
  │           └── PyTorch / CUDA / NVIDIA inspection
  │
  ├── hf_checkpoint_inventory.py
  │     └── Hugging Face dataset API
  │           ├── pinned revision check
  │           ├── exact file-tree inventory
  │           └── optional download of six required files
  │
  └── phase1_artifact_audit.py
        └── neurochunk.phase1
              ├── artifact discovery and SHA256 deduplication
              ├── exact checkpoint schema/provenance validation
              ├── strict ALIF/LIF/GRU loading
              ├── train-only calibration verification
              └── local BGE-M3 snapshot inspection
```

## Responsibility boundaries

- `models.py`: only the exact ALIF/LIF and GRU forward architectures needed to load existing weights.
- `common.py`: hashing, YAML loading, path expansion, and atomic JSON reports.
- `phase0.py`: read-only hardware/software inspection.
- `phase1.py`: artifact discovery, compatibility validation, strict state loading, and report generation.
- `scripts/`: thin command-line entry points; they do not contain scientific model logic.
- `configs/local.yaml`: paths and immutable scientific expectations; local paths may be overridden by environment variables.
- `artifacts/`: local-only copies and derived artifacts; never the source of truth for training data.
- `reports/`: machine-readable outputs tied to the exact audit command.

## Planned pipeline after Phase 1

```text
Dataset Adapter
   ↓
Document / Physical-Line Domain Records
   ↓
Embedding Provider (BGE-M3, 1024-d, CLS, L2, float32)
   ↓
Boundary Model Registry (ALIF | LIF | GRU)
   ↓
Boundary Prediction Records (N lines → N-1 transitions)
   ↓
Chunking Policy (separate from prediction)
   ↓
Chunk Repository / Embedding Cache
   ↓
VectorStore Interface → CPU FAISS first
   ↓
Retriever
   ↓
Evaluation Service and Experiment Manifest
```

## Extension rules

1. Neural models must not import dataset loaders, file-system paths, FAISS, FastAPI, or database sessions.
2. Dataset adapters must produce explicit line/document records with source identity and physical line numbers.
3. Embedding providers own tokenizer/model loading and embedding cache fingerprints.
4. Boundary models return logits aligned to transitions. For `N` lines, output length is exactly `N-1`.
5. Threshold calibration is a separate artifact linked to the exact checkpoint and training/embedding fingerprints.
6. Chunk construction consumes predictions and a policy; it must not alter the model's output.
7. Vector stores consume chunk vectors and metadata; they must not own chunking or embedding generation.
8. Evaluation code must be independent from model selection and must use frozen splits/configuration.
9. Add a factory/interface only when there are multiple real implementations or a test seam that benefits from it.
10. API routes, database persistence, and LLM generation remain optional adapters around the research core.

## Hardware boundary

Phase 0/1 checkpoint forward tests run on CPU to avoid consuming the 4 GB RTX 3050 VRAM. The BGE-M3 snapshot is inspected structurally but not loaded. Real GPU visibility must be verified by running Phase 0 on the user's WSL workstation.
