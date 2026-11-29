# Third-party references and provenance

- Upstream implementation used by the Phase 1 reproduction runner: https://github.com/TencentCloudADP/hichunk
- Reference paper identified in the supplied project configuration: https://aclanthology.org/2026.acl-long.1372.pdf
- Embedding model: `BAAI/bge-m3`.
- Gated tokenizer: `meta-llama/Llama-3.1-8B-Instruct`.

The runner clones the upstream repository and records its exact commit. The NeuroChunk scripts and notebook are the project's reproduction orchestration and audit layer. Review upstream licensing before redistributing upstream-derived code or patches.
