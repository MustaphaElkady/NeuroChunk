from __future__ import annotations

import hashlib
import json
import math
import os
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import torch

from .common import expand_path, load_yaml, sha256_file, sha256_tree, write_json
from .models import BoundaryALIF, BoundaryGRU

EXPECTED = {
    "alif_checkpoint": "alif_full_train_seed0_epoch05.pt",
    "lif_checkpoint": "lif_full_train_seed0_epoch05.pt",
    "gru_checkpoint": "gru_full_train_seed0_epoch05.pt",
    "alif_calibration": "alif_full_train_seed0_epoch05_calibration_v1.json",
    "lif_calibration": "lif_full_train_seed0_epoch05_calibration_v1.json",
    "gru_calibration": "gru_full_train_seed0_epoch05_calibration_v1.json",
}


def find_named_files(roots: list[Path], filename: str) -> list[Path]:
    found: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        try:
            found.extend(p for p in root.rglob(filename) if p.is_file())
        except OSError:
            continue
    return sorted(set(p.resolve() for p in found))


def resolve_unique(paths: list[Path], label: str) -> tuple[Path | None, dict[str, Any]]:
    if not paths:
        return None, {"status": "MISSING", "paths": []}
    hashes: dict[str, list[str]] = {}
    for path in paths:
        hashes.setdefault(sha256_file(path), []).append(str(path))
    if len(hashes) > 1:
        return None, {"status": "CONFLICT", "copies": hashes}
    digest, copies = next(iter(hashes.items()))
    return paths[0], {"status": "UNIQUE_CONTENT", "sha256": digest, "paths": copies}


def load_checkpoint(path: Path) -> dict:
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, dict):
        raise TypeError(f"Checkpoint root must be a dictionary: {path}")
    return value


def get_model_config(name: str, checkpoint: dict) -> dict:
    if name == "lif":
        return checkpoint["config"]
    return checkpoint["provenance"]["config"]


def get_checkpoint_provenance(name: str, checkpoint: dict) -> dict[str, str]:
    """Read the provenance fields from the exact notebook-specific schema."""
    if name == "lif":
        source = checkpoint["inputs"]
    else:
        source = checkpoint["provenance"]
    result = {
        "train_sha256": str(source["train_sha256"]),
        "embedding_manifest_sha256": str(source["embedding_manifest_sha256"]),
    }
    if name == "lif":
        result["alif_reference_sha256"] = str(source["alif_reference_sha256"])
    return result


def _valid_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
        return True
    except ValueError:
        return False


def validate_calibration(
    name: str,
    path: Path,
    checkpoint_hash: str,
    checkpoint_provenance: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate the notebook's train-only, checkpoint-linked calibration schema."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        threshold = float(record["threshold"])
        if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
            raise ValueError(f"Threshold outside finite [0,1]: {threshold}")
        if record.get("split") != "train":
            raise ValueError(f"Calibration split must be 'train', got {record.get('split')!r}")
        if record.get("epoch") != 5:
            raise ValueError(f"Expected calibration epoch 5, got {record.get('epoch')!r}")
        if record.get("seed") != 0:
            raise ValueError(f"Expected calibration seed 0, got {record.get('seed')!r}")
        inputs = record.get("inputs")
        if not isinstance(inputs, dict):
            raise ValueError("Calibration inputs must be a mapping")

        required = ("checkpoint_sha256", "train_sha256", "embedding_manifest_sha256")
        missing = [key for key in required if not _valid_sha256(inputs.get(key))]
        if missing:
            raise ValueError(f"Missing or invalid calibration fingerprints: {missing}")
        if inputs["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError("Calibration checkpoint SHA256 does not match weights")
        if checkpoint_provenance:
            for key in ("train_sha256", "embedding_manifest_sha256"):
                if inputs[key] != checkpoint_provenance.get(key):
                    raise ValueError(f"Calibration/checkpoint provenance mismatch: {key}")

        return {
            "status": "VALID_TRAIN_CALIBRATION",
            "threshold": threshold,
            "split": "train",
            "epoch": 5,
            "seed": 0,
            "sha256": sha256_file(path),
            "checkpoint_link": "MATCHED",
            "train_provenance_link": "MATCHED" if checkpoint_provenance else "NOT_CHECKED",
            "inputs_keys": sorted(inputs.keys()),
        }
    except Exception as exc:
        return {
            "status": "INVALID",
            "error": f"{type(exc).__name__}: {exc}",
            "sha256": sha256_file(path),
        }


def _zip_member_sha256(archive_path: Path, member: str) -> str:
    digest = hashlib.sha256()
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open(member) as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _extract_zip_member_atomic(archive_path: Path, member: str, target: Path) -> str:
    """Extract one explicitly named member, atomically, without unpacking the archive."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".partial")
    digest = hashlib.sha256()
    try:
        with zipfile.ZipFile(archive_path) as archive, archive.open(member) as source, temp.open("wb") as destination:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
                destination.write(block)
        temp.replace(target)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def _resolve_gru_checkpoint(roots: list[Path], config: dict, project_root: Path) -> tuple[Path | None, dict[str, Any]]:
    direct_hits = find_named_files(roots, EXPECTED["gru_checkpoint"])
    zip_hits = find_named_files(roots, config["artifacts"]["gru_archive"])
    member = config["artifacts"]["gru_archive_member"]
    valid_archives: list[dict[str, Any]] = []
    invalid_archives: list[dict[str, str]] = []

    for archive_path in zip_hits:
        try:
            with zipfile.ZipFile(archive_path) as archive:
                names = set(archive.namelist())
                if member not in names:
                    invalid_archives.append({"path": str(archive_path), "reason": f"missing member: {member}"})
                    continue
                bad_member = archive.testzip()
                if bad_member is not None:
                    invalid_archives.append({"path": str(archive_path), "reason": f"corrupt member: {bad_member}"})
                    continue
            valid_archives.append({
                "path": archive_path,
                "archive_sha256": sha256_file(archive_path),
                "member_sha256": _zip_member_sha256(archive_path, member),
            })
        except (OSError, zipfile.BadZipFile, KeyError) as exc:
            invalid_archives.append({"path": str(archive_path), "reason": f"{type(exc).__name__}: {exc}"})

    member_hashes = {item["member_sha256"] for item in valid_archives}
    if len(member_hashes) > 1:
        return None, {
            "status": "CONFLICT",
            "reason": "GRU archive members have different SHA256 values",
            "archives": [{k: str(v) for k, v in item.items()} for item in valid_archives],
            "invalid_archives": invalid_archives,
        }

    direct_hashes = {sha256_file(path) for path in direct_hits}
    if len(direct_hashes) > 1:
        return None, {"status": "CONFLICT", "reason": "direct GRU checkpoint copies differ", "paths": [str(p) for p in direct_hits]}

    archive_member_hash = next(iter(member_hashes), None)
    if direct_hashes and archive_member_hash and next(iter(direct_hashes)) != archive_member_hash:
        return None, {
            "status": "CONFLICT",
            "reason": "direct GRU checkpoint differs from pinned ZIP member",
            "direct_paths": [str(p) for p in direct_hits],
            "direct_sha256": next(iter(direct_hashes)),
            "archive_member_sha256": archive_member_hash,
        }

    if direct_hits:
        selected, info = resolve_unique(direct_hits, "GRU checkpoint")
        info["source_archive_member_verified"] = bool(archive_member_hash)
        if valid_archives:
            info["source_archive"] = str(valid_archives[0]["path"])
            info["archive_member"] = member
        if invalid_archives:
            info["invalid_archives"] = invalid_archives
        return selected, info

    if not valid_archives:
        return None, {
            "status": "MISSING",
            "paths": [],
            "archive_candidates": [str(p) for p in zip_hits],
            "invalid_archives": invalid_archives,
        }

    selected_archive = valid_archives[0]
    target = project_root / "artifacts" / "checkpoints" / EXPECTED["gru_checkpoint"]
    if target.exists():
        target_hash = sha256_file(target)
        if target_hash != selected_archive["member_sha256"]:
            return None, {
                "status": "CONFLICT",
                "reason": "existing managed GRU copy differs from the pinned ZIP member",
                "existing_sha256": target_hash,
                "archive_member_sha256": selected_archive["member_sha256"],
            }
    else:
        extracted_hash = _extract_zip_member_atomic(selected_archive["path"], member, target)
        if extracted_hash != selected_archive["member_sha256"]:
            target.unlink(missing_ok=True)
            return None, {"status": "INVALID", "reason": "extracted GRU member hash mismatch"}

    return target, {
        "status": "UNIQUE_CONTENT",
        "sha256": selected_archive["member_sha256"],
        "paths": [str(target)],
        "source_archive": str(selected_archive["path"]),
        "archive_member": member,
        "archive_sha256": selected_archive["archive_sha256"],
        "archive_member_verified": True,
        "source_archive_member_verified": True,
        "extracted_managed_copy": True,
        "invalid_archives": invalid_archives,
    }


def _hf_cache_root_for_snapshot(path: Path, model_id: str, revision: str) -> Path | None:
    """Return the Hugging Face cache repo directory only for an exact snapshot path."""
    expected_repo_dir = f"models--{model_id.replace('/', '--')}"
    parts = path.absolute().parts
    for index in range(max(0, len(parts) - 2)):
        if (
            parts[index] == expected_repo_dir
            and parts[index + 1] == "snapshots"
            and parts[index + 2] == revision
        ):
            return Path(*parts[: index + 1])
    return None


def _verify_hf_weight_blob_links(
    snapshot_path: Path,
    weight_files: list[Path],
    cache_repo_root: Path | None,
) -> dict[str, Any]:
    """Verify snapshot links to repo LFS blobs or Hugging Face's shared Xet blobs."""
    if cache_repo_root is None:
        return {"verified": False, "reason": "snapshot is not under the expected Hugging Face cache revision path", "files": []}

    cache_dir = cache_repo_root.parent
    repo_blob_root = cache_repo_root / "blobs"
    shared_blob_root = cache_dir / "blobs"
    results: list[dict[str, Any]] = []
    for weight in weight_files:
        if not weight.is_symlink():
            results.append({"path": str(weight), "verified": False, "reason": "weight file is not a Hugging Face snapshot symlink"})
            continue

        # Resolve the snapshot link by one level only. In Xet-enabled caches this
        # repo-local blob entry can itself be a symlink into the shared blob store.
        repo_blob = Path(os.path.abspath(weight.parent / os.readlink(weight)))
        if repo_blob.parent != repo_blob_root.absolute() or not repo_blob.exists():
            results.append({"path": str(weight), "verified": False, "reason": "snapshot link does not resolve to an existing repo-local blob entry"})
            continue

        if repo_blob.is_symlink():
            shared_target = repo_blob.resolve()
            refs_file = shared_target.with_name(shared_target.name + ".refs")
            expected_ref = repo_blob.relative_to(cache_dir).as_posix()
            try:
                refs = {line.strip() for line in refs_file.read_text(encoding="utf-8").splitlines() if line.strip()}
            except OSError:
                refs = set()
            shared_layout_valid = (
                (shared_blob_root / ".huggingface-shared-blobs").is_file()
                and shared_target.is_file()
                and shared_target.parent.parent == shared_blob_root
                and shared_target.parent.name == shared_target.name[:2]
                and expected_ref in refs
            )
            results.append({
                "path": str(weight),
                "repo_blob_path": str(repo_blob),
                "shared_blob_path": str(shared_target),
                "blob_kind": "HF_XET_SHARED_BLOB",
                "verified": shared_layout_valid,
                "reason": None if shared_layout_valid else "shared Xet blob marker, prefix layout, or repo reference manifest did not validate",
                "xet_hash": shared_target.name,
            })
            continue

        actual_sha256 = sha256_file(repo_blob)
        if repo_blob.name == actual_sha256:
            results.append({
                "path": str(weight),
                "blob_path": str(repo_blob),
                "blob_kind": "HF_LFS_SHA256_BLOB",
                "verified": True,
                "sha256": actual_sha256,
            })
        else:
            results.append({
                "path": str(weight),
                "blob_path": str(repo_blob),
                "blob_kind": "HF_REPO_BLOB",
                "verified": False,
                "reason": "repo-local weight blob filename does not equal its content SHA256",
                "actual_sha256": actual_sha256,
            })

    return {"verified": bool(results) and all(item["verified"] for item in results), "files": results}


def _read_transformer_weight_shapes(weight_files: list[Path]) -> tuple[dict[str, list[int]], int]:
    """Read tensor names/shapes without materializing the full BGE-M3 weights in RAM."""
    shapes: dict[str, list[int]] = {}
    total_bytes = 0
    for weight in weight_files:
        total_bytes += weight.stat().st_size
        if weight.suffix == ".safetensors":
            try:
                from safetensors import safe_open
            except ImportError as exc:
                raise RuntimeError("safetensors is required to inspect BGE-M3 safetensors weights") from exc
            with safe_open(str(weight), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key in shapes:
                        raise ValueError(f"Duplicate tensor key across BGE-M3 shards: {key}")
                    shapes[key] = [int(value) for value in handle.get_slice(key).get_shape()]
        elif weight.suffix == ".bin":
            # weights_only=True avoids arbitrary pickle object loading; map_location=meta
            # reads tensor metadata without allocating multi-gigabyte model storages.
            payload = torch.load(weight, map_location="meta", weights_only=True)
            if isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
                payload = payload["state_dict"]
            if not isinstance(payload, dict):
                raise TypeError(f"Expected a state-dict mapping in {weight.name}")
            tensor_items = [(key, value) for key, value in payload.items() if isinstance(key, str) and torch.is_tensor(value)]
            if not tensor_items:
                raise ValueError(f"No tensors found in {weight.name}")
            for key, tensor in tensor_items:
                if key in shapes:
                    raise ValueError(f"Duplicate tensor key across BGE-M3 shards: {key}")
                shapes[key] = [int(value) for value in tensor.shape]
        else:
            raise ValueError(f"Unsupported BGE-M3 weight format: {weight.name}")
    if not shapes:
        raise ValueError("No model tensors were found in the BGE-M3 weight files")
    return shapes, total_bytes


def _validate_bge_weight_index(path: Path, weight_files: list[Path]) -> None:
    indexes = [path / "model.safetensors.index.json", path / "pytorch_model.bin.index.json"]
    existing_indexes = [item for item in indexes if item.is_file()]
    if len(existing_indexes) > 1:
        raise ValueError("Multiple BGE-M3 weight index files found")
    if not existing_indexes:
        if len(weight_files) > 1:
            raise ValueError("Multiple weight shards exist but no supported weight index was found")
        return
    index = json.loads(existing_indexes[0].read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("BGE-M3 weight index has no non-empty weight_map")
    present = {item.name for item in weight_files}
    referenced = set(weight_map.values())
    missing = sorted(referenced - present)
    if missing:
        raise ValueError(f"BGE-M3 index references missing weight shards: {missing}")


def inspect_bge(
    config: dict,
    config_dir: Path,
    run_manifests: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate BGE-M3 structure, tensor metadata, and exact HF-cache revision provenance.

    A copied folder with a suggestive name is not accepted as revision evidence. The
    strongest supported local proof is an exact Hugging Face cache snapshot path whose
    model-weight symlinks still resolve to SHA256-named blobs.
    """
    embedding_cfg = config["embedding"]
    expected_model = embedding_cfg.get("model_id")
    expected_rev = embedding_cfg.get("expected_revision")
    expected_dim = int(embedding_cfg.get("expected_dimension", 1024))
    candidates = [expand_path(p, config_dir) for p in config["paths"].get("bge_snapshot_candidates", [])]
    env_path = os.environ.get("NEUROCHUNK_BGE_PATH")
    if env_path:
        candidates.insert(0, Path(env_path).expanduser().absolute())

    # Also inspect the standard Hugging Face cache without downloading anything.
    hf_home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    hf_hub_cache = Path(os.environ.get("HF_HUB_CACHE", str(hf_home / "hub"))).expanduser()
    if expected_model and expected_rev:
        candidates.append(hf_hub_cache / f"models--{expected_model.replace('/', '--')}" / "snapshots" / expected_rev)
    candidates = list(dict.fromkeys(path.absolute() for path in candidates))

    manifests = run_manifests or []
    expected_run_id = config.get("project", {}).get("expected_run_id")
    matching_manifests = [
        item for item in manifests
        if item.get("embedding_model") == expected_model and item.get("embedding_revision") == expected_rev
        and (expected_run_id is None or item.get("run_id") == expected_run_id)
        and "error" not in item
    ]
    manifest_snapshot_paths = [
        Path(item["embedding_local_snapshot"]).expanduser()
        for item in matching_manifests if item.get("embedding_local_snapshot")
    ]
    manifest_snapshot_path_checks = [
        {
            "path": str(path),
            "exists": path.is_dir(),
            "status": "PRESENT" if path.is_dir() else "HISTORICAL_PATH_NOT_PRESENT",
        }
        for path in manifest_snapshot_paths
    ]
    candidates.extend(path for path in manifest_snapshot_paths if path.is_dir())
    candidates = list(dict.fromkeys(path.absolute() for path in candidates))
    existing = [path for path in candidates if path.is_dir()]

    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    unverified: list[dict[str, Any]] = []

    for path in existing:
        try:
            config_file = path / "config.json"
            if not config_file.is_file():
                raise ValueError("missing config.json")
            model_cfg = json.loads(config_file.read_text(encoding="utf-8"))
            expected_architecture = {
                "model_type": "xlm-roberta",
                "hidden_size": expected_dim,
                "intermediate_size": 4096,
                "num_attention_heads": 16,
                "num_hidden_layers": 24,
                "max_position_embeddings": 8194,
                "vocab_size": 250002,
            }
            mismatches = {
                key: {"expected": value, "observed": model_cfg.get(key)}
                for key, value in expected_architecture.items()
                if model_cfg.get(key) != value
            }
            if mismatches:
                raise ValueError(f"BGE-M3 config does not match the pinned XLM-R architecture: {mismatches}")
            architectures = model_cfg.get("architectures", [])
            if "XLMRobertaModel" not in architectures:
                raise ValueError(f"Expected XLMRobertaModel architecture, got {architectures!r}")
            tokenizer_json = path / "tokenizer.json"
            sentencepiece_model = path / "sentencepiece.bpe.model"
            if tokenizer_json.is_file():
                tokenizer_payload = json.loads(tokenizer_json.read_text(encoding="utf-8"))
                if not isinstance(tokenizer_payload, dict):
                    raise ValueError("tokenizer.json must contain a JSON object")
            elif not sentencepiece_model.is_file() or sentencepiece_model.stat().st_size == 0:
                raise ValueError("missing valid tokenizer.json or non-empty sentencepiece.bpe.model")

            weights = sorted(list(path.glob("*.safetensors")) + list(path.glob("pytorch_model*.bin")))
            if not weights:
                raise ValueError("missing safetensors or PyTorch model weight files")
            _validate_bge_weight_index(path, weights)
            tensor_shapes, total_weight_bytes = _read_transformer_weight_shapes(weights)
            word_embedding_shapes = [
                shape for key, shape in tensor_shapes.items()
                if key.endswith("embeddings.word_embeddings.weight") or key.endswith("word_embeddings.weight")
            ]
            if [250002, expected_dim] not in word_embedding_shapes:
                raise ValueError(f"Expected a 250002x{expected_dim} word-embedding tensor; found {word_embedding_shapes}")
            final_layer_keys = [key for key in tensor_shapes if "encoder.layer.23." in key or "layers.23." in key]
            if not final_layer_keys:
                raise ValueError("BGE-M3 weights do not contain tensors for transformer layer 23")

            cache_root = _hf_cache_root_for_snapshot(path, str(expected_model), str(expected_rev))
            blob_verification = _verify_hf_weight_blob_links(path, weights, cache_root)
            revision_verified = bool(cache_root is not None and blob_verification["verified"])
            tree_hash = sha256_tree(path)

            path_match_statuses: list[str] = []
            for manifest_path in manifest_snapshot_paths:
                if not manifest_path.is_dir():
                    path_match_statuses.append("HISTORICAL_PATH_NOT_PRESENT")
                elif manifest_path.resolve() == path.resolve() or manifest_path.samefile(path):
                    path_match_statuses.append("SAME_PATH")
                elif sha256_tree(manifest_path) == tree_hash:
                    path_match_statuses.append("SAME_CONTENT_DIFFERENT_PATH")
                else:
                    path_match_statuses.append("DIFFERENT_CONTENT")
            if "DIFFERENT_CONTENT" in path_match_statuses:
                path_match_status = "DIFFERENT_CONTENT"
                manifest_path_match = False
            elif "SAME_PATH" in path_match_statuses:
                path_match_status = "SAME_PATH"
                manifest_path_match = True
            elif "SAME_CONTENT_DIFFERENT_PATH" in path_match_statuses:
                path_match_status = "SAME_CONTENT_DIFFERENT_PATH"
                manifest_path_match = True
            else:
                path_match_status = "HISTORICAL_PATH_NOT_PRESENT"
                manifest_path_match = None

            item = {
                "path": str(path),
                "tree_sha256": tree_hash,
                "hidden_size": model_cfg["hidden_size"],
                "model_type": model_cfg["model_type"],
                "num_hidden_layers": model_cfg["num_hidden_layers"],
                "vocab_size": model_cfg["vocab_size"],
                "weight_files": [weight.name for weight in weights],
                "weight_total_bytes": total_weight_bytes,
                "tensor_count": len(tensor_shapes),
                "revision_expected": expected_rev,
                "revision_verified_by_snapshot_path_and_blobs": revision_verified,
                "hf_cache_repo_root": str(cache_root) if cache_root else None,
                "weight_blob_verification": blob_verification,
                "manifest_snapshot_path_status": path_match_status,
                "manifest_snapshot_path_matches": manifest_path_match,
            }
            if path_match_status == "DIFFERENT_CONTENT":
                invalid.append({"path": str(path), "reason": "local snapshot differs from the snapshot path recorded in the matching run manifest"})
            elif revision_verified:
                valid.append(item)
            else:
                unverified.append({**item, "reason": "model structure is valid, but exact pinned revision is not proven by the Hugging Face cache snapshot and blob links"})
        except Exception as exc:
            invalid.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})

    unique_hashes = {item["tree_sha256"] for item in valid}
    if not existing:
        status = "MISSING"
    elif len(unique_hashes) > 1:
        status = "CONFLICT"
    elif valid:
        status = "VALID_SNAPSHOT"
    elif unverified and not invalid:
        status = "UNVERIFIED_REVISION"
    else:
        status = "INVALID"

    return {
        "status": status,
        "candidates": [str(path) for path in candidates],
        "valid_snapshots": valid,
        "unverified_snapshots": unverified,
        "invalid_snapshots": invalid,
        "expected_model_id": expected_model,
        "expected_revision": expected_rev,
        "expected_dimension": expected_dim,
        "matching_manifest_paths": [str(path) for path in manifest_snapshot_paths],
        "manifest_snapshot_path_checks": manifest_snapshot_path_checks,
        "manifest_revision_available": bool(matching_manifests),
    }


def validate_checkpoint_source_files(
    source_config: dict[str, Any],
    config_dir: Path,
    inventory_report: dict[str, Any],
) -> dict[str, Any]:
    """Compare every required local HF source file with its pinned inventory SHA256."""
    source_root_value = source_config.get("source_root", "../artifacts/source_hf")
    source_root = expand_path(source_root_value, config_dir)
    required = inventory_report.get("required_files")
    required_inventory = inventory_report.get("required_file_inventory")
    downloads = inventory_report.get("downloads")
    if not isinstance(required, list) or not isinstance(required_inventory, list) or not isinstance(downloads, list):
        return {"status": "INVALID_INVENTORY_SCHEMA", "source_root": str(source_root), "files": []}

    required_set = set(required)
    configured_required = source_config.get("required_files")
    inventory_by_path = {item.get("path"): item for item in required_inventory if isinstance(item, dict)}
    downloads_by_path = {item.get("repo_path"): item for item in downloads if isinstance(item, dict)}
    if (
        not isinstance(configured_required, list)
        or set(configured_required) != required_set
        or len(configured_required) != len(required_set)
        or len(inventory_by_path) != len(required_inventory)
        or len(downloads_by_path) != len(downloads)
        or set(inventory_by_path) != required_set
        or set(downloads_by_path) != required_set
    ):
        return {
            "status": "INVALID_INVENTORY_SCHEMA",
            "source_root": str(source_root),
            "reason": "required_files, required_file_inventory, and downloads do not describe the same unique paths",
            "files": [],
        }

    results: list[dict[str, Any]] = []
    for repo_path in sorted(required_set):
        relative = PurePosixPath(str(repo_path))
        if relative.is_absolute() or ".." in relative.parts:
            results.append({"repo_path": repo_path, "status": "INVALID_PATH", "reason": "unsafe repository-relative path"})
            continue
        local_path = source_root.joinpath(*relative.parts)
        inventory_item = inventory_by_path[repo_path]
        download_item = downloads_by_path[repo_path]
        expected_sha = download_item.get("sha256")
        expected_size = inventory_item.get("size")
        try:
            if not local_path.is_file():
                results.append({"repo_path": repo_path, "local_path": str(local_path), "status": "MISSING"})
                continue
            actual_size = local_path.stat().st_size
            actual_sha = sha256_file(local_path)
            errors: list[str] = []
            if not _valid_sha256(expected_sha):
                errors.append("inventory download SHA256 is missing or invalid")
            elif actual_sha != expected_sha:
                errors.append("local SHA256 differs from inventory download SHA256")
            lfs_sha = inventory_item.get("lfs_sha256")
            if lfs_sha is not None:
                if not _valid_sha256(lfs_sha):
                    errors.append("inventory LFS SHA256 is malformed")
                elif actual_sha != lfs_sha:
                    errors.append("local SHA256 differs from inventory LFS SHA256")
                if expected_sha != lfs_sha:
                    errors.append("download SHA256 and LFS SHA256 disagree")
            if expected_size is not None and actual_size != int(expected_size):
                errors.append("local file size differs from required_file_inventory")
            if download_item.get("size") is not None and actual_size != int(download_item["size"]):
                errors.append("local file size differs from downloads record")
            results.append({
                "repo_path": repo_path,
                "local_path": str(local_path),
                "size": actual_size,
                "sha256": actual_sha,
                "expected_sha256": expected_sha,
                "lfs_sha256": lfs_sha,
                "status": "PASSED" if not errors else "MISMATCH",
                "errors": errors,
            })
        except Exception as exc:
            results.append({"repo_path": repo_path, "local_path": str(local_path), "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"})

    passed = len(results) == len(required_set) and all(item.get("status") == "PASSED" for item in results)
    return {
        "status": "PASSED" if passed else "INCOMPLETE",
        "source_root": str(source_root),
        "required_file_count": len(required_set),
        "verified_file_count": sum(item.get("status") == "PASSED" for item in results),
        "files": results,
    }


def _load_run_manifests(config: dict, config_dir: Path) -> list[dict[str, Any]]:
    candidates = [expand_path(p, config_dir) for p in config["paths"].get("run_manifest_candidates", [])]
    env_manifest = os.environ.get("NEUROCHUNK_RUN_MANIFEST")
    if env_manifest:
        candidates.insert(0, Path(env_manifest).expanduser().resolve())
    manifests: list[dict[str, Any]] = []
    for path in list(dict.fromkeys(candidates)):
        if not path.is_file():
            continue
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifests.append({
                "path": str(path),
                "source_kind": manifest.get("source_kind", "local_run_manifest"),
                "run_id": manifest.get("run_id"),
                "embedding_model": manifest.get("embedding_model"),
                "embedding_revision": manifest.get("embedding_revision"),
                "embedding_local_snapshot": manifest.get("embedding_local_snapshot"),
                "sha256": sha256_file(path),
            })
        except Exception as exc:
            manifests.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
    return manifests


def _validate_model_group(metadata: dict[str, dict]) -> dict[str, Any]:
    if set(metadata) != {"alif", "lif", "gru"}:
        return {"status": "INCOMPLETE", "reason": "all three checkpoints are required"}
    try:
        alif_cfg = metadata["alif"]["config"]
        lif_cfg = metadata["lif"]["config"]
        gru_cfg = metadata["gru"]["config"]
        alif_prov = metadata["alif"]["provenance"]
        lif_prov = metadata["lif"]["provenance"]
        gru_prov = metadata["gru"]["provenance"]

        if float(alif_cfg["adaptation_gain"]) != 0.15:
            raise ValueError("ALIF adaptation_gain must be 0.15")
        if float(lif_cfg["adaptation_gain"]) != 0.0:
            raise ValueError("LIF adaptation_gain must be 0.0")
        if {k: v for k, v in alif_cfg.items() if k != "adaptation_gain"} != {
            k: v for k, v in lif_cfg.items() if k != "adaptation_gain"
        }:
            raise ValueError("ALIF and LIF configurations differ beyond adaptation_gain")
        if int(gru_cfg.get("hidden_size", -1)) != 64:
            raise ValueError(f"GRU hidden_size must be 64, got {gru_cfg.get('hidden_size')!r}")

        train_hashes = {alif_prov["train_sha256"], lif_prov["train_sha256"], gru_prov["train_sha256"]}
        embedding_hashes = {
            alif_prov["embedding_manifest_sha256"],
            lif_prov["embedding_manifest_sha256"],
            gru_prov["embedding_manifest_sha256"],
        }
        if len(train_hashes) != 1:
            raise ValueError("ALIF/LIF/GRU training data fingerprints do not match")
        if len(embedding_hashes) != 1:
            raise ValueError("ALIF/LIF/GRU embedding manifest fingerprints do not match")
        if not all(_valid_sha256(value) for value in train_hashes | embedding_hashes):
            raise ValueError("Invalid training or embedding provenance SHA256")
        if lif_prov.get("alif_reference_sha256") != alif_prov.get("checkpoint_sha256"):
            raise ValueError("LIF checkpoint does not reference the verified ALIF checkpoint SHA256")
        return {
            "status": "VALID_MATCHED_PROVENANCE",
            "train_sha256": next(iter(train_hashes)),
            "embedding_manifest_sha256": next(iter(embedding_hashes)),
            "alif_lif_config_match_except_adaptation": True,
            "alif_adaptation_gain": 0.15,
            "lif_adaptation_gain": 0.0,
            "gru_hidden_size": 64,
        }
    except Exception as exc:
        return {"status": "INVALID", "error": f"{type(exc).__name__}: {exc}"}


def run_audit(config_path: Path, report_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = load_yaml(config_path)
    config_dir = config_path.parent
    project_root = config_dir.parent
    roots = [expand_path(p, config_dir) for p in config["paths"].get("artifact_search_roots", [])]
    env_roots = os.environ.get("NEUROCHUNK_ARTIFACT_ROOTS", "")
    if env_roots:
        roots = [Path(p).expanduser().resolve() for p in env_roots.split(os.pathsep) if p] + roots
    roots = list(dict.fromkeys(roots))

    run_manifests = _load_run_manifests(config, config_dir)
    report: dict[str, Any] = {
        "experiment": "NeuroChunk phase-1 artifact audit",
        "config": str(config_path),
        "search_roots": [str(p) for p in roots],
        "models": {},
        "bge_m3": inspect_bge(config, config_dir, run_manifests),
        "status": "INCOMPLETE",
        "no_training": True,
        "no_model_downloads": True,
        "original_artifacts_modified": False,
        "notes": ["The GRU archive member may be copied into artifacts/checkpoints as a derived managed file; the source ZIP is never modified."],
    }

    loaded: dict[str, dict] = {}
    model_metadata: dict[str, dict] = {}
    for name in ("alif", "lif"):
        selected, file_info = resolve_unique(find_named_files(roots, EXPECTED[f"{name}_checkpoint"]), f"{name} checkpoint")
        if selected is None:
            report["models"][name] = {**file_info, "status": file_info["status"]}
            continue
        try:
            checkpoint = load_checkpoint(selected)
            if checkpoint.get("epoch") != int(config["project"]["expected_epoch"]):
                raise ValueError(f"Expected epoch 5, found {checkpoint.get('epoch')!r}")
            cfg = get_model_config(name, checkpoint)
            if int(cfg["seed"]) != int(config["project"]["seed"]):
                raise ValueError(f"Expected seed 0, found {cfg.get('seed')!r}")
            provenance = get_checkpoint_provenance(name, checkpoint)
            for key, value in provenance.items():
                if not _valid_sha256(value):
                    raise ValueError(f"Invalid checkpoint provenance field: {key}")
            if name == "lif" and checkpoint.get("model_type") != "recurrent_LIF_fixed_firing_threshold":
                raise ValueError(f"Unexpected LIF model_type: {checkpoint.get('model_type')!r}")

            state = checkpoint.get("model_state_dict")
            if not isinstance(state, dict) or not state:
                raise ValueError("model_state_dict missing or empty")
            tensor_count = 0
            for tensor in state.values():
                if torch.is_tensor(tensor):
                    tensor_count += 1
                    if not torch.isfinite(tensor).all().item():
                        raise ValueError("non-finite tensor in model_state_dict")
            if name == "alif":
                model = BoundaryALIF(cfg)
                if float(cfg["adaptation_gain"]) != 0.15:
                    raise ValueError("Unexpected ALIF adaptation_gain")
            else:
                model = BoundaryALIF(cfg)
                if float(cfg["adaptation_gain"]) != 0.0:
                    raise ValueError("Unexpected LIF adaptation_gain")
            model.load_state_dict(state, strict=True)
            model.eval()
            with torch.inference_mode():
                x = torch.zeros(3, int(config["project"]["expected_embedding_dim"]))
                logits, _ = model(x)
                if tuple(logits.shape) != (2,) or not torch.isfinite(logits).all().item():
                    raise ValueError("Invalid ALIF/LIF CPU forward output")
                repeat, _ = model(x)
                if not torch.equal(logits, repeat):
                    raise ValueError("ALIF/LIF forward pass is not repeatable in eval mode")
            loaded[name] = checkpoint
            provenance["checkpoint_sha256"] = file_info["sha256"]
            model_metadata[name] = {"config": cfg, "provenance": provenance}
            report["models"][name] = {
                **file_info,
                "status": "VALID_STRICT_LOAD_AND_FORWARD",
                "path": str(selected),
                "epoch": checkpoint["epoch"],
                "seed": cfg["seed"],
                "model_config": cfg,
                "provenance": provenance,
                "tensor_count": tensor_count,
                "forward_output_shape": [2],
                "forward_device": "cpu",
                "repeatability": "PASSED",
            }
        except Exception as exc:
            report["models"][name] = {**file_info, "status": "INVALID", "path": str(selected), "error": f"{type(exc).__name__}: {exc}"}

    gru_selected, gru_info = _resolve_gru_checkpoint(roots, config, project_root)
    if gru_selected is None:
        report["models"]["gru"] = {**gru_info, "status": gru_info.get("status", "MISSING")}
    else:
        try:
            checkpoint = load_checkpoint(gru_selected)
            if checkpoint.get("epoch") != int(config["project"]["expected_epoch"]):
                raise ValueError(f"Expected epoch 5, found {checkpoint.get('epoch')!r}")
            cfg = get_model_config("gru", checkpoint)
            if int(cfg["seed"]) != int(config["project"]["seed"]):
                raise ValueError(f"Expected seed 0, found {cfg.get('seed')!r}")
            provenance = get_checkpoint_provenance("gru", checkpoint)
            for key, value in provenance.items():
                if not _valid_sha256(value):
                    raise ValueError(f"Invalid checkpoint provenance field: {key}")
            if int(cfg.get("hidden_size", -1)) != 64:
                raise ValueError(f"Expected GRU hidden_size=64, found {cfg.get('hidden_size')!r}")
            state = checkpoint.get("model_state_dict")
            if not isinstance(state, dict) or not state:
                raise ValueError("model_state_dict missing or empty")
            tensor_count = 0
            for tensor in state.values():
                if torch.is_tensor(tensor):
                    tensor_count += 1
                    if not torch.isfinite(tensor).all().item():
                        raise ValueError("non-finite tensor in model_state_dict")
            model = BoundaryGRU(int(cfg["hidden_size"]))
            model.load_state_dict(state, strict=True)
            model.eval()
            with torch.inference_mode():
                x = torch.zeros(3, int(config["project"]["expected_embedding_dim"]))
                logits = model(x)
                if tuple(logits.shape) != (2,) or not torch.isfinite(logits).all().item():
                    raise ValueError("Invalid GRU CPU forward output")
                if not torch.equal(logits, model(x)):
                    raise ValueError("GRU forward pass is not repeatable in eval mode")
            loaded["gru"] = checkpoint
            provenance["checkpoint_sha256"] = gru_info["sha256"]
            model_metadata["gru"] = {"config": cfg, "provenance": provenance}
            report["models"]["gru"] = {
                **gru_info,
                "status": "VALID_STRICT_LOAD_AND_FORWARD",
                "path": str(gru_selected),
                "epoch": checkpoint["epoch"],
                "seed": cfg["seed"],
                "model_config": cfg,
                "provenance": provenance,
                "tensor_count": tensor_count,
                "forward_output_shape": [2],
                "forward_device": "cpu",
                "repeatability": "PASSED",
            }
        except Exception as exc:
            report["models"]["gru"] = {**gru_info, "status": "INVALID", "path": str(gru_selected), "error": f"{type(exc).__name__}: {exc}"}

    group_validation = _validate_model_group(model_metadata) if len(model_metadata) == 3 else {"status": "INCOMPLETE", "reason": "not all three checkpoint metadata records loaded"}
    report["model_group_validation"] = group_validation

    for name in ("alif", "lif", "gru"):
        cal_name = EXPECTED[f"{name}_calibration"]
        selected, file_info = resolve_unique(find_named_files(roots, cal_name), f"{name} calibration")
        if selected is None:
            report["models"].setdefault(name, {})["calibration"] = file_info
            continue
        checkpoint_info = report["models"].get(name, {})
        checkpoint_hash = checkpoint_info.get("sha256", "")
        provenance = checkpoint_info.get("provenance")
        validation = validate_calibration(name, selected, checkpoint_hash, provenance)
        report["models"].setdefault(name, {})["calibration"] = {**file_info, **validation, "path": str(selected)}

    # The Hugging Face inventory is produced separately so a user can inspect the
    # pinned dataset tree without downloading files. Phase 1 requires this source
    # check because the notebook pins a specific dataset revision.
    source_cfg = config.get("checkpoint_source", {})
    inventory_path_value = source_cfg.get("inventory_report")
    inventory_path = expand_path(inventory_path_value, config_dir) if inventory_path_value else None
    inventory_report: dict[str, Any] = {"status": "MISSING", "path": str(inventory_path) if inventory_path else None}
    if inventory_path and inventory_path.is_file():
        try:
            inventory_report = json.loads(inventory_path.read_text(encoding="utf-8"))
            inventory_report["path"] = str(inventory_path)
        except Exception as exc:
            inventory_report = {"status": "INVALID", "path": str(inventory_path), "error": f"{type(exc).__name__}: {exc}"}
    expected_repo_revision = source_cfg.get("revision")
    source_revision_verified = (
        inventory_report.get("status") == "PASSED"
        and inventory_report.get("repo_id") == source_cfg.get("repo_id")
        and inventory_report.get("repo_type") == source_cfg.get("repo_type", "dataset")
        and inventory_report.get("pinned_revision") == expected_repo_revision
        and inventory_report.get("resolved_revision") == expected_repo_revision
        and not inventory_report.get("missing_required_files")
    )
    source_files_validation = validate_checkpoint_source_files(source_cfg, config_dir, inventory_report)
    source_files_verified = source_files_validation.get("status") == "PASSED"
    report["checkpoint_source_inventory"] = {
        **inventory_report,
        "expected_repo_id": source_cfg.get("repo_id"),
        "expected_repo_type": source_cfg.get("repo_type", "dataset"),
        "expected_revision": expected_repo_revision,
        "revision_verified": source_revision_verified,
        "files_sha256_verified": source_files_verified,
        "files_verification": source_files_validation,
    }

    report["run_manifest"] = run_manifests
    expected_model = config["embedding"].get("model_id")
    expected_revision = config["embedding"].get("expected_revision")
    manifest_pairs = {
        (item.get("embedding_model"), item.get("embedding_revision"))
        for item in report["run_manifest"] if "error" not in item
    }
    manifest_run_ids = {item.get("run_id") for item in report["run_manifest"] if "error" not in item and item.get("run_id")}
    manifest_conflict = len(manifest_pairs) > 1
    expected_run_id = config["project"].get("expected_run_id")
    run_id_matches = expected_run_id is None or expected_run_id in manifest_run_ids
    manifest_snapshot_paths = [
        item.get("embedding_local_snapshot") for item in report["run_manifest"]
        if "error" not in item and item.get("embedding_model") == expected_model
        and item.get("embedding_revision") == expected_revision
        and (expected_run_id is None or item.get("run_id") == expected_run_id)
        and item.get("embedding_local_snapshot")
    ]
    manifest_snapshot_declared = bool(manifest_snapshot_paths)
    revision_matches = (
        not manifest_conflict
        and (expected_model, expected_revision) in manifest_pairs
        and run_id_matches
        and manifest_snapshot_declared
    )
    report["run_manifest_validation"] = {
        "status": "CONFLICT" if manifest_conflict else ("MATCHED" if revision_matches else "MISSING_OR_MISMATCHED"),
        "expected_run_id": expected_run_id,
        "observed_run_ids": sorted(manifest_run_ids),
        "run_id_matches": run_id_matches,
        "manifest_snapshot_path_declared": manifest_snapshot_declared,
        "manifest_snapshot_paths": manifest_snapshot_paths,
        "expected_model": expected_model,
        "expected_revision": expected_revision,
        "observed_model_revisions": [list(pair) for pair in sorted(manifest_pairs)],
    }
    report["bge_m3"]["manifest_revision_verified"] = revision_matches

    model_ok = all(report["models"].get(name, {}).get("status") == "VALID_STRICT_LOAD_AND_FORWARD" for name in ("alif", "lif", "gru"))
    calibration_ok = all(
        report["models"].get(name, {}).get("calibration", {}).get("status") == "VALID_TRAIN_CALIBRATION"
        for name in ("alif", "lif", "gru")
    )
    provenance_ok = group_validation.get("status") == "VALID_MATCHED_PROVENANCE"
    report["checks"] = {
        "all_three_checkpoints_strict_loaded": model_ok,
        "gru_checkpoint_matches_pinned_source_archive_member": bool(report["models"].get("gru", {}).get("source_archive_member_verified", False)),
        "model_group_provenance_and_config_match": provenance_ok,
        "all_three_train_calibrations_valid_and_linked": calibration_ok,
        "bge_m3_snapshot_valid": report["bge_m3"]["status"] == "VALID_SNAPSHOT",
        "bge_m3_revision_verified_from_manifest": revision_matches,
        "checkpoint_source_revision_verified": source_revision_verified or not source_cfg.get("require_inventory_report", True),
        "checkpoint_source_files_sha256_verified": source_files_verified or not source_cfg.get("require_inventory_report", True),
    }
    report["status"] = "PASSED" if all(report["checks"].values()) else "INCOMPLETE"
    write_json(report_path, report)
    return report


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Audit NeuroChunk Epoch-5 checkpoints, train calibration, and local BGE-M3 snapshot")
    parser.add_argument("--config", default="configs/local.yaml")
    parser.add_argument("--output", default="reports/phase1_artifact_audit.json")
    args = parser.parse_args()
    config_path = Path(args.config).expanduser().resolve()
    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path
    report = run_audit(config_path, output_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved: {output_path}")
    return 0 if report["status"] == "PASSED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
