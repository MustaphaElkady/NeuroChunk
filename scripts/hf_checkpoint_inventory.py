from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neurochunk.common import sha256_file, write_json  # noqa: E402

REPO_ID = "mustaphaelkady/neurochunk-wikisection-checkpoints"
REPO_TYPE = "dataset"
PINNED_REVISION = "79ac902aaffc3680744c865c691abb41efba67ac"
REQUIRED_FILES = [
    "results/wikisection/alif-full-seed0/epoch05-8654c52cbbc20b2ca9fa/alif_full_train_seed0_epoch05.pt",
    "results/wikisection/alif-full-seed0/epoch05-8654c52cbbc20b2ca9fa/alif_full_train_seed0_epoch05_calibration_v1.json",
    "results/wikisection/lif-full-seed0/epoch05-d740b4db28d2bad5fafe/lif_full_train_seed0_epoch05.pt",
    "results/wikisection/lif-full-seed0/epoch05-d740b4db28d2bad5fafe/lif_full_train_seed0_epoch05_calibration_v1.json",
    "results/wikisection/gru-seed0/epoch05-626eeb20f042ea52ac8d.zip",
    "results/wikisection/gru-seed0/epoch05-evaluation-427574a329d22bf695f1/gru_full_train_seed0_epoch05_calibration_v1.json",
]
SUPPORTING_FILES = [
    "results/wikisection/alif-full-seed0/epoch05-8654c52cbbc20b2ca9fa/alif_vs_gru_full_train_seed0_remaining_validation_v1.json",
    "results/wikisection/lif-full-seed0/epoch05-d740b4db28d2bad5fafe/lif_full_train_seed0_epoch05_summary_v1.json",
    "results/wikisection/lif-full-seed0/epoch05-d740b4db28d2bad5fafe/lif_vs_alif_gru_full_train_seed0_remaining_validation_v1.json",
    "results/wikisection/gru-seed0/epoch05-evaluation-427574a329d22bf695f1/gru_full_train_seed0_epoch05_paired_bootstrap_v1.json",
    "results/wikisection/gru-seed0/epoch05-evaluation-427574a329d22bf695f1/gru_full_train_seed0_epoch05_remaining_validation_v1.json",
]
GRU_MEMBER = "neurochunk_experiments/gru_full_train_seed0_epoch05.pt"


def _lfs_sha256(item):
    lfs = getattr(item, "lfs", None)
    if isinstance(lfs, dict):
        return lfs.get("sha256")
    return getattr(lfs, "sha256", None) if lfs else None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect the pinned NeuroChunk Hugging Face dataset tree; optionally download only six required Phase-1 files."
    )
    parser.add_argument("--download", action="store_true", help="Download the six required checkpoint/calibration files after verifying the pinned tree.")
    parser.add_argument("--include-supporting", action="store_true", help="Also download the five supporting full-model validation/summary JSON reports listed in Notebook cell 85.")
    parser.add_argument("--output", default="reports/hf_checkpoint_inventory.json")
    parser.add_argument("--destination", default="artifacts/source_hf")
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        print("ERROR: huggingface_hub is missing. Install the pinned project environment first.", file=sys.stderr)
        return 2

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    report = {
        "repo_id": REPO_ID,
        "repo_type": REPO_TYPE,
        "pinned_revision": PINNED_REVISION,
        "download_requested": bool(args.download),
        "download_performed": False,
        "required_files": REQUIRED_FILES,
        "supporting_files": SUPPORTING_FILES,
        "supporting_download_requested": bool(args.include_supporting),
        "status": "INCOMPLETE",
    }

    try:
        info = api.repo_info(repo_id=REPO_ID, repo_type=REPO_TYPE, revision=PINNED_REVISION)
        report["resolved_revision"] = getattr(info, "sha", None)
        report["private"] = getattr(info, "private", None)
        tree = list(api.list_repo_tree(
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            revision=PINNED_REVISION,
            recursive=True,
            expand=True,
        ))
        files = {item.path: item for item in tree if hasattr(item, "size")}
        report["tree_file_count"] = len(files)
        report["required_file_inventory"] = []
        report["supporting_file_inventory"] = []
        missing = []
        missing_supporting = []
        for path in REQUIRED_FILES:
            item = files.get(path)
            if item is None:
                missing.append(path)
                continue
            report["required_file_inventory"].append({
                "path": path,
                "size": getattr(item, "size", None),
                "lfs_sha256": _lfs_sha256(item),
            })
        for path in SUPPORTING_FILES:
            item = files.get(path)
            if item is None:
                missing_supporting.append(path)
                continue
            report["supporting_file_inventory"].append({
                "path": path,
                "size": getattr(item, "size", None),
                "lfs_sha256": _lfs_sha256(item),
            })
        report["missing_required_files"] = missing
        report["missing_supporting_files"] = missing_supporting
        if missing:
            raise RuntimeError(f"Pinned repository revision is missing required files: {missing}")

        if args.download:
            destination = Path(args.destination).expanduser()
            if not destination.is_absolute():
                destination = ROOT / destination
            destination = destination.resolve()
            destination.mkdir(parents=True, exist_ok=True)
            downloads = []
            download_files = REQUIRED_FILES + (SUPPORTING_FILES if args.include_supporting else [])
            for filename in download_files:
                local_path = Path(hf_hub_download(
                    repo_id=REPO_ID,
                    filename=filename,
                    repo_type=REPO_TYPE,
                    revision=PINNED_REVISION,
                    token=token,
                    local_dir=str(destination),
                ))
                if not local_path.is_file() or local_path.stat().st_size == 0:
                    raise RuntimeError(f"Downloaded file is missing or empty: {filename}")
                entry = {"repo_path": filename, "local_path": str(local_path), "size": local_path.stat().st_size, "sha256": sha256_file(local_path)}
                source_entry = files[filename]
                expected_sha = _lfs_sha256(source_entry)
                if expected_sha and expected_sha != entry["sha256"]:
                    raise RuntimeError(f"SHA256 mismatch after download: {filename}")
                if local_path.suffix == ".json":
                    json.loads(local_path.read_text(encoding="utf-8"))
                    entry["content_validation"] = "VALID_JSON"
                elif local_path.suffix == ".zip":
                    with zipfile.ZipFile(local_path) as archive:
                        bad = archive.testzip()
                        if bad is not None:
                            raise RuntimeError(f"Corrupt ZIP member {bad} in {filename}")
                        if GRU_MEMBER not in archive.namelist():
                            raise RuntimeError(f"Expected GRU checkpoint member missing from {filename}")
                        entry["content_validation"] = "VALID_ZIP_AND_EXPECTED_GRU_MEMBER"
                downloads.append(entry)
            report["downloads"] = downloads
            report["download_performed"] = True

        report["status"] = "PASSED"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"

    output = Path(args.output).expanduser()
    if not output.is_absolute():
        output = ROOT / output
    write_json(output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved: {output}")
    return 0 if report["status"] == "PASSED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
