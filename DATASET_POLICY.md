# Dataset and artifact policy

The repository and Kaggle code package intentionally exclude raw HiCBench QA/document files, derived embeddings, FAISS indexes, model weights, and per-question evidence text.

Before redistributing HiCBench or source documents, verify the benchmark license and the rights of the underlying documents. Use the official/authorized dataset source as a separate Kaggle Input. Keep dataset archives and extracted data outside the Git repository.

Do not commit:
- `HiCBench_dataset.zip`, `HiCBench_forensic_bundle.zip`, or extracted `dataset/`.
- QA JSONL, source-document TXT files, evidence text dumps, or per-question traces.
- `.pkl`, FAISS indexes, embeddings, model weights, or cache directories.
- Kaggle API credentials, Hugging Face tokens, `.env` files, or notebook secrets.
