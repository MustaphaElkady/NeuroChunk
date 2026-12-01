# Reference Artifacts

The project keeps a sanitized FC200 embedding provenance manifest in `manifests/`.

The original source uploads remain external inputs and are not copied here because:

- `src.zip` contains a `.env` file and bytecode/editor artifacts.
- Checkpoint/pilot archives contain binary model weights that must remain outside source control.
- The original notebook and FC200 reports are retained by the user as source evidence.

`reports/source_inventory.json` records the exact uploaded filenames, sizes, SHA256 values, archive-member search, and missing-source status observed during this build.
