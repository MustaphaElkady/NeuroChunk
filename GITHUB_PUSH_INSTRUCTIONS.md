# Push this release to the existing GitHub repository

Target repository shown in the supplied screenshot: `MustaphaElkady/NeuroChunk`, branch `main`.

The release ZIP is structured with files at its root, so extract it into the cloned repository root.

```bash
# 1. Clone the existing private repository (or cd into your existing clone).
git clone https://github.com/MustaphaElkady/NeuroChunk.git
cd NeuroChunk

# 2. Extract the release archive into this repository root.
unzip -o /path/to/NeuroChunk-v0.3.0-release.zip -d .

# 3. Review exactly what will be committed.
git status --short
git diff --stat
git diff -- README.md DATASET_POLICY.md LICENSE_STATUS.md NOTICE.md

# 4. Commit and push to main.
git add -A
git commit -m "Release v0.3.0: Phase 2 engineering preview"
git push origin main
```

If `unzip` is unavailable in WSL, use Python:

```bash
python -m zipfile -e /path/to/NeuroChunk-v0.3.0-release.zip .
```

Before committing, confirm that `artifacts/` and generated `reports/` files remain ignored. Do not use `git add -f` on model weights, datasets, embeddings, indexes, or per-question caches.

This procedure assumes you are authenticated to GitHub and have write access to the private repository. It does not change repository visibility or license settings.
