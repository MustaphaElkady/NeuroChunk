import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import torch
import yaml

from neurochunk.common import sha256_file
from neurochunk.models import BoundaryALIF, BoundaryGRU
from neurochunk.phase1 import (
    _hf_cache_root_for_snapshot,
    _validate_model_group,
    _verify_hf_weight_blob_links,
    inspect_bge,
    resolve_unique,
    validate_calibration,
    validate_checkpoint_source_files,
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_sha256_is_stable(tmp_path):
    p = tmp_path / "sample.bin"
    p.write_bytes(b"neurochunk")
    assert sha256_file(p) == sha256_file(p)


def test_duplicate_content_is_not_conflict(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"same")
    b.write_bytes(b"same")
    selected, report = resolve_unique([a, b], "test")
    assert selected in (a, b)
    assert report["status"] == "UNIQUE_CONTENT"


def test_conflicting_content_is_detected(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    selected, report = resolve_unique([a, b], "test")
    assert selected is None
    assert report["status"] == "CONFLICT"


def test_train_calibration_must_match_checkpoint_and_provenance(tmp_path):
    p = tmp_path / "cal.json"
    checkpoint_hash = _sha("checkpoint")
    provenance = {"train_sha256": _sha("train"), "embedding_manifest_sha256": _sha("embedding")}
    record = {
        "split": "train", "threshold": 0.37, "epoch": 5, "seed": 0,
        "inputs": {
            "checkpoint_sha256": checkpoint_hash,
            **provenance,
        },
    }
    p.write_text(json.dumps(record), encoding="utf-8")
    result = validate_calibration("alif", p, checkpoint_hash, provenance)
    assert result["status"] == "VALID_TRAIN_CALIBRATION"
    assert result["checkpoint_link"] == "MATCHED"

    record["split"] = "validation"
    p.write_text(json.dumps(record), encoding="utf-8")
    assert validate_calibration("alif", p, checkpoint_hash, provenance)["status"] == "INVALID"

    record["split"] = "train"
    record["inputs"]["checkpoint_sha256"] = _sha("wrong checkpoint")
    p.write_text(json.dumps(record), encoding="utf-8")
    assert validate_calibration("alif", p, checkpoint_hash, provenance)["status"] == "INVALID"


def test_alif_lif_architecture_forward_shapes():
    cfg = {
        "hidden": 8,
        "tau_membrane_lines": 3.0,
        "tau_adaptation_lines": 10.0,
        "base_threshold": 0.1,
        "adaptation_gain": 0.15,
        "surrogate_slope": 5.0,
    }
    model = BoundaryALIF(cfg).eval()
    with torch.inference_mode():
        logits, activity = model(torch.zeros(4, 1024))
    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(activity)


def test_gru_architecture_forward_shape():
    model = BoundaryGRU(64).eval()
    with torch.inference_mode():
        logits = model(torch.zeros(4, 1024))
    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()


def test_model_group_requires_matching_training_and_embedding_provenance():
    common = {"train_sha256": _sha("train"), "embedding_manifest_sha256": _sha("embed")}
    alif_cfg = {"seed": 0, "hidden": 8, "adaptation_gain": 0.15}
    lif_cfg = {**alif_cfg, "adaptation_gain": 0.0}
    gru_cfg = {"seed": 0, "hidden_size": 64}
    metadata = {
        "alif": {"config": alif_cfg, "provenance": common},
        "lif": {"config": lif_cfg, "provenance": {**common, "alif_reference_sha256": _sha("alif checkpoint")}},
        "gru": {"config": gru_cfg, "provenance": common},
    }
    metadata["alif"]["provenance"] = {**common, "checkpoint_sha256": _sha("alif checkpoint")}
    assert _validate_model_group(metadata)["status"] == "VALID_MATCHED_PROVENANCE"
    metadata["gru"]["provenance"] = {**common, "train_sha256": _sha("other train")}
    assert _validate_model_group(metadata)["status"] == "INVALID"


def test_phase0_environment_report_has_required_sections(tmp_path):
    from neurochunk.phase0 import collect_environment
    report = collect_environment(tmp_path)
    assert "python" in report
    assert "platform" in report
    assert "pytorch" in report
    assert "nvidia_smi" in report
    assert "conda" in report
    assert report["project_root"] == str(tmp_path.resolve())


def test_hf_snapshot_revision_path_is_not_inferred_from_folder_name(tmp_path):
    revision = "5617a9f61b028005a4858fdac845db406aefb181"
    model_id = "BAAI/bge-m3"
    copied = tmp_path / "artifacts" / "models" / f"bge_m3_{revision[:12]}"
    copied.mkdir(parents=True)
    assert _hf_cache_root_for_snapshot(copied, model_id, revision) is None

    cached = tmp_path / "hub" / "models--BAAI--bge-m3" / "snapshots" / revision
    cached.mkdir(parents=True)
    assert _hf_cache_root_for_snapshot(cached, model_id, revision) == cached.parents[1]



def test_hf_cache_weight_symlink_is_bound_to_blob_sha256(tmp_path):
    revision = "5617a9f61b028005a4858fdac845db406aefb181"
    repo_root = tmp_path / "models--BAAI--bge-m3"
    blob_root = repo_root / "blobs"
    snapshot = repo_root / "snapshots" / revision
    blob_root.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    blob = blob_root / _sha("pinned BGE weight blob")
    blob.write_bytes(b"pinned BGE weight blob")
    weight = snapshot / "model.safetensors"
    weight.symlink_to(Path("../../blobs") / blob.name)

    result = _verify_hf_weight_blob_links(snapshot, [weight], repo_root)
    assert result["verified"] is True

    blob.write_bytes(b"tampered BGE weight blob")
    result = _verify_hf_weight_blob_links(snapshot, [weight], repo_root)
    assert result["verified"] is False



def test_hf_xet_shared_blob_reference_is_supported(tmp_path):
    revision = "5617a9f61b028005a4858fdac845db406aefb181"
    cache_dir = tmp_path / "hub"
    repo_root = cache_dir / "models--BAAI--bge-m3"
    repo_blob_root = repo_root / "blobs"
    snapshot = repo_root / "snapshots" / revision
    shared_blob_root = cache_dir / "blobs"
    shared_target = shared_blob_root / "ab" / "ab1234567890"
    repo_blob_root.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    shared_target.parent.mkdir(parents=True)
    (shared_blob_root / ".huggingface-shared-blobs").write_text("1", encoding="utf-8")
    shared_target.write_bytes(b"shared Xet content")

    repo_blob = repo_blob_root / "etag-entry"
    repo_blob.symlink_to(Path("../../blobs") / "ab" / shared_target.name)
    refs = shared_target.with_name(shared_target.name + ".refs")
    refs.write_text("models--BAAI--bge-m3/blobs/etag-entry\n", encoding="utf-8")
    weight = snapshot / "model.safetensors"
    weight.symlink_to(Path("../../blobs") / "etag-entry")

    result = _verify_hf_weight_blob_links(snapshot, [weight], repo_root)
    assert result["verified"] is True
    assert result["files"][0]["blob_kind"] == "HF_XET_SHARED_BLOB"

def test_valid_looking_copied_bge_folder_remains_unverified_without_hf_blob_proof(tmp_path, monkeypatch):
    import neurochunk.phase1 as phase1_module

    revision = "5617a9f61b028005a4858fdac845db406aefb181"
    model_id = "BAAI/bge-m3"
    snapshot = tmp_path / "artifacts" / "models" / f"bge_m3_{revision[:12]}"
    snapshot.mkdir(parents=True)
    model_config = {
        "architectures": ["XLMRobertaModel"], "model_type": "xlm-roberta", "hidden_size": 1024,
        "intermediate_size": 4096, "num_attention_heads": 16, "num_hidden_layers": 24,
        "max_position_embeddings": 8194, "vocab_size": 250002,
    }
    (snapshot / "config.json").write_text(json.dumps(model_config), encoding="utf-8")
    (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"structural test fixture")
    monkeypatch.setattr(
        phase1_module,
        "_read_transformer_weight_shapes",
        lambda files: ({
            "embeddings.word_embeddings.weight": [250002, 1024],
            "encoder.layer.23.output.dense.weight": [1024, 4096],
        }, sum(item.stat().st_size for item in files)),
    )
    manifest = [{
        "embedding_model": model_id,
        "embedding_revision": revision,
        "embedding_local_snapshot": str(snapshot),
    }]
    config = {
        "project": {"expected_run_id": "run-1"},
        "embedding": {"model_id": model_id, "expected_revision": revision, "expected_dimension": 1024},
        "paths": {"bge_snapshot_candidates": [str(snapshot)]},
    }
    result = inspect_bge(config, tmp_path, [{**manifest[0], "run_id": "run-1"}])
    assert result["status"] == "UNVERIFIED_REVISION"
    assert result["unverified_snapshots"][0]["manifest_snapshot_path_status"] == "SAME_PATH"


def test_bge_cache_snapshot_requires_and_accepts_exact_revision_blob_proof(tmp_path, monkeypatch):
    import neurochunk.phase1 as phase1_module

    revision = "5617a9f61b028005a4858fdac845db406aefb181"
    model_id = "BAAI/bge-m3"
    repo_root = tmp_path / "models--BAAI--bge-m3"
    blob_root = repo_root / "blobs"
    snapshot = repo_root / "snapshots" / revision
    blob_root.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    config = {
        "architectures": ["XLMRobertaModel"], "model_type": "xlm-roberta", "hidden_size": 1024,
        "intermediate_size": 4096, "num_attention_heads": 16, "num_hidden_layers": 24,
        "max_position_embeddings": 8194, "vocab_size": 250002,
    }
    (snapshot / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
    blob = blob_root / _sha("synthetic verified LFS blob")
    blob.write_bytes(b"synthetic verified LFS blob")
    weight = snapshot / "model.safetensors"
    weight.symlink_to(Path("../../blobs") / blob.name)
    monkeypatch.setattr(
        phase1_module,
        "_read_transformer_weight_shapes",
        lambda files: ({
            "embeddings.word_embeddings.weight": [250002, 1024],
            "encoder.layer.23.output.dense.weight": [1024, 4096],
        }, sum(item.stat().st_size for item in files)),
    )
    manifest = [{
        "run_id": "run-1", "embedding_model": model_id, "embedding_revision": revision,
        "embedding_local_snapshot": str(snapshot),
    }]
    audit_config = {
        "project": {"expected_run_id": "run-1"},
        "embedding": {"model_id": model_id, "expected_revision": revision, "expected_dimension": 1024},
        "paths": {"bge_snapshot_candidates": [str(snapshot)]},
    }
    result = inspect_bge(audit_config, tmp_path, manifest)
    assert result["status"] == "VALID_SNAPSHOT"
    assert result["valid_snapshots"][0]["revision_verified_by_snapshot_path_and_blobs"] is True
    assert result["valid_snapshots"][0]["manifest_snapshot_path_status"] == "SAME_PATH"

def test_bge_audit_rejects_text_file_disguised_as_safetensors(tmp_path):
    revision = "5617a9f61b028005a4858fdac845db406aefb181"
    model_id = "BAAI/bge-m3"
    snapshot = tmp_path / "models--BAAI--bge-m3" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    model_config = {
        "architectures": ["XLMRobertaModel"],
        "model_type": "xlm-roberta",
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "num_attention_heads": 16,
        "num_hidden_layers": 24,
        "max_position_embeddings": 8194,
        "vocab_size": 250002,
    }
    (snapshot / "config.json").write_text(json.dumps(model_config), encoding="utf-8")
    (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_text("not a safetensors file", encoding="utf-8")
    manifest = [{
        "embedding_model": model_id,
        "embedding_revision": revision,
        "embedding_local_snapshot": "/kaggle/working/neurochunk_runs/models/bge_m3_5617a9f61b02",
    }]
    config = {
        "embedding": {"model_id": model_id, "expected_revision": revision, "expected_dimension": 1024},
        "paths": {"bge_snapshot_candidates": [str(snapshot)]},
    }
    result = inspect_bge(config, tmp_path, manifest)
    assert result["status"] == "INVALID"
    assert "safetensor" in result["invalid_snapshots"][0]["error"].lower()


def test_checkpoint_source_inventory_compares_local_sha256_and_lfs(tmp_path):
    config_dir = tmp_path / "configs"
    source_root = tmp_path / "artifacts" / "source_hf"
    config_dir.mkdir()
    relative = "results/wikisection/alif-full-seed0/epoch05/alif.pt"
    local = source_root / relative
    local.parent.mkdir(parents=True)
    local.write_bytes(b"verified source artifact")
    digest = sha256_file(local)
    inventory = {
        "required_files": [relative],
        "required_file_inventory": [{"path": relative, "size": local.stat().st_size, "lfs_sha256": digest}],
        "downloads": [{"repo_path": relative, "size": local.stat().st_size, "sha256": digest}],
    }
    source_config = {"source_root": "../artifacts/source_hf", "required_files": [relative]}
    result = validate_checkpoint_source_files(source_config, config_dir, inventory)
    assert result["status"] == "PASSED"
    assert result["verified_file_count"] == 1

    local.write_bytes(b"changed after download")
    result = validate_checkpoint_source_files(source_config, config_dir, inventory)
    assert result["status"] == "INCOMPLETE"
    assert result["files"][0]["status"] == "MISMATCH"


def test_phase1_full_audit_with_synthetic_fixture(tmp_path):
    from neurochunk.phase1 import run_audit

    project = tmp_path / "project"
    config_dir = project / "configs"
    artifact_root = project / "artifacts"
    checkpoints = artifact_root / "checkpoints"
    calibrations = artifact_root / "calibration"
    models = artifact_root / "models" / "bge_m3_5617a9f61b02"
    source_root = artifact_root / "source_hf"
    reports = project / "reports"
    for folder in (config_dir, checkpoints, calibrations, models, reports, source_root):
        folder.mkdir(parents=True, exist_ok=True)

    train_sha = _sha("wikisection train fixture")
    embedding_sha = _sha("embedding manifest fixture")
    alif_cfg = {
        "hidden": 8, "seed": 0, "tau_membrane_lines": 3.0,
        "tau_adaptation_lines": 10.0, "base_threshold": 0.1,
        "adaptation_gain": 0.15, "surrogate_slope": 5.0,
    }
    lif_cfg = {**alif_cfg, "adaptation_gain": 0.0}
    gru_cfg = {"seed": 0, "hidden_size": 64}
    alif = BoundaryALIF(alif_cfg)
    lif = BoundaryALIF(lif_cfg)
    gru = BoundaryGRU(64)

    alif_path = checkpoints / "alif_full_train_seed0_epoch05.pt"
    lif_path = checkpoints / "lif_full_train_seed0_epoch05.pt"
    torch.save({
        "epoch": 5,
        "provenance": {"config": alif_cfg, "train_sha256": train_sha, "embedding_manifest_sha256": embedding_sha},
        "model_state_dict": alif.state_dict(),
    }, alif_path)
    torch.save({
        "epoch": 5,
        "model_type": "recurrent_LIF_fixed_firing_threshold",
        "config": lif_cfg,
        "inputs": {"train_sha256": train_sha, "embedding_manifest_sha256": embedding_sha, "alif_reference_sha256": sha256_file(alif_path)},
        "model_state_dict": lif.state_dict(),
    }, lif_path)

    gru_temp = tmp_path / "gru.pt"
    torch.save({
        "epoch": 5,
        "provenance": {"config": gru_cfg, "train_sha256": train_sha, "embedding_manifest_sha256": embedding_sha},
        "model_state_dict": gru.state_dict(),
    }, gru_temp)
    gru_zip = checkpoints / "epoch05-626eeb20f042ea52ac8d.zip"
    with zipfile.ZipFile(gru_zip, "w") as archive:
        archive.write(gru_temp, "neurochunk_experiments/gru_full_train_seed0_epoch05.pt")

    for model_name, weight_path in (("alif", alif_path), ("lif", lif_path)):
        calibration = {
            "split": "train", "seed": 0, "epoch": 5, "threshold": 0.5,
            "inputs": {
                "checkpoint_sha256": sha256_file(weight_path),
                "train_sha256": train_sha,
                "embedding_manifest_sha256": embedding_sha,
            },
        }
        (calibrations / f"{model_name}_full_train_seed0_epoch05_calibration_v1.json").write_text(json.dumps(calibration), encoding="utf-8")

    gru_calibration = {
        "split": "train", "seed": 0, "epoch": 5, "threshold": 0.5,
        "inputs": {
            "checkpoint_sha256": sha256_file(gru_temp),
            "train_sha256": train_sha,
            "embedding_manifest_sha256": embedding_sha,
        },
    }
    (calibrations / "gru_full_train_seed0_epoch05_calibration_v1.json").write_text(json.dumps(gru_calibration), encoding="utf-8")

    revision = "5617a9f61b028005a4858fdac845db406aefb181"
    manifest = project / "notebook_manifest.json"
    manifest.write_text(json.dumps({
        "run_id": "20261129T181225660240Z",
        "embedding_model": "BAAI/bge-m3",
        "embedding_revision": revision,
        "embedding_local_snapshot": "/kaggle/working/neurochunk_runs/models/bge_m3_5617a9f61b02",
    }), encoding="utf-8")

    hf_revision = "79ac902aaffc3680744c865c691abb41efba67ac"
    required_paths = [
        "results/wikisection/alif-full-seed0/epoch05-8654c52cbbc20b2ca9fa/alif_full_train_seed0_epoch05.pt",
        "results/wikisection/alif-full-seed0/epoch05-8654c52cbbc20b2ca9fa/alif_full_train_seed0_epoch05_calibration_v1.json",
        "results/wikisection/lif-full-seed0/epoch05-d740b4db28d2bad5fafe/lif_full_train_seed0_epoch05.pt",
        "results/wikisection/lif-full-seed0/epoch05-d740b4db28d2bad5fafe/lif_full_train_seed0_epoch05_calibration_v1.json",
        "results/wikisection/gru-seed0/epoch05-626eeb20f042ea52ac8d.zip",
        "results/wikisection/gru-seed0/epoch05-evaluation-427574a329d22bf695f1/gru_full_train_seed0_epoch05_calibration_v1.json",
    ]
    source_files = [alif_path, calibrations / "alif_full_train_seed0_epoch05_calibration_v1.json",
                    lif_path, calibrations / "lif_full_train_seed0_epoch05_calibration_v1.json",
                    gru_zip, calibrations / "gru_full_train_seed0_epoch05_calibration_v1.json"]
    required_inventory = []
    downloads = []
    for repo_path, source_file in zip(required_paths, source_files):
        target = source_root / repo_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, target)
        digest = sha256_file(target)
        lfs_digest = digest if target.suffix in {".pt", ".zip"} else None
        required_inventory.append({"path": repo_path, "size": target.stat().st_size, "lfs_sha256": lfs_digest})
        downloads.append({"repo_path": repo_path, "size": target.stat().st_size, "sha256": digest, "local_path": str(target)})

    (reports / "hf_checkpoint_inventory.json").write_text(json.dumps({
        "status": "PASSED",
        "repo_id": "mustaphaelkady/neurochunk-wikisection-checkpoints",
        "repo_type": "dataset",
        "pinned_revision": hf_revision,
        "resolved_revision": hf_revision,
        "required_files": required_paths,
        "required_file_inventory": required_inventory,
        "downloads": downloads,
        "missing_required_files": [],
    }), encoding="utf-8")

    # This is deliberately a text marker, not a real model. The audit must reject it.
    model_config = {
        "architectures": ["XLMRobertaModel"], "model_type": "xlm-roberta", "hidden_size": 1024,
        "intermediate_size": 4096, "num_attention_heads": 16, "num_hidden_layers": 24,
        "max_position_embeddings": 8194, "vocab_size": 250002,
    }
    (models / "config.json").write_text(json.dumps(model_config), encoding="utf-8")
    (models / "tokenizer.json").write_text("{}", encoding="utf-8")
    (models / "model.safetensors").write_text("synthetic-test-marker-not-model-weights", encoding="utf-8")

    config = {
        "project": {"name": "NeuroChunk", "seed": 0, "expected_epoch": 5, "expected_run_id": "20261129T181225660240Z", "expected_embedding_dim": 1024},
        "paths": {
            "artifact_search_roots": ["../artifacts"],
            "bge_snapshot_candidates": ["../artifacts/models/bge_m3_5617a9f61b02"],
            "run_manifest_candidates": ["../notebook_manifest.json"],
        },
        "artifacts": {
            "gru_archive": "epoch05-626eeb20f042ea52ac8d.zip",
            "gru_archive_member": "neurochunk_experiments/gru_full_train_seed0_epoch05.pt",
        },
        "checkpoint_source": {
            "repo_id": "mustaphaelkady/neurochunk-wikisection-checkpoints",
            "repo_type": "dataset",
            "revision": hf_revision,
            "inventory_report": "../reports/hf_checkpoint_inventory.json",
            "source_root": "../artifacts/source_hf",
            "required_files": required_paths,
            "require_inventory_report": True,
        },
        "embedding": {"model_id": "BAAI/bge-m3", "expected_revision": revision, "expected_dimension": 1024},
    }
    config_path = config_dir / "local.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    report = run_audit(config_path, reports / "phase1_artifact_audit.json")
    assert report["status"] == "INCOMPLETE", report
    assert report["checks"]["all_three_checkpoints_strict_loaded"] is True
    assert report["checks"]["all_three_train_calibrations_valid_and_linked"] is True
    assert report["checks"]["checkpoint_source_files_sha256_verified"] is True
    assert report["checks"]["bge_m3_snapshot_valid"] is False
