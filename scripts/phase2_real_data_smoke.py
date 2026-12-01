#!/usr/bin/env python3
"""One-document HiCBench inference smoke test for NeuroChunk.

This is deliberately a smoke test only:
- reads one verified document directly from the HiCBench ZIP;
- uses the pinned local BGE-M3 snapshot and saved Epoch-5 checkpoints/calibrations;
- runs ALIF, LIF, and GRU;
- writes scores/predictions and a reproducibility report;
- does not create chunks, indexes, retrieval outputs, or modify source artifacts.

IMPORTANT SCIENTIFIC CAVEAT:
The supplied Phase-0/1 package does not contain the original notebook cell that
defines the exact source-unit extraction rule. This runner therefore uses
non-empty physical text lines, preserves their original physical line numbers,
and records that rule as PROVISIONAL. Do not treat this run as final scientific
acceptance until this rule and ALIF/LIF sigmoid-threshold semantics are checked
against the original notebook.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import BadZipFile, ZipFile

import torch


EXPECTED_BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
EXPECTED_BGE_MODEL = "BAAI/bge-m3"
EXPECTED_ORIGINAL_HICBENCH_ARCHIVE_SHA256 = (
    "27219bc62ebc3f48925b4807527747b102bc4c5e4f6d518c76e8a16974de839a"
)
# The exact local bundle and audit already checked on the user's WSL.
AUDITED_BUNDLE_SHA256 = "379ace7d771575dd3fbb12df126c4bbacbf7f71d38b585033180b75e56469059"
AUDITED_QA_SHA256 = "83555d36019f0305469f127bda370b1e0787d0f1bf34a18a6c2d286835aaeb4a"
AUDITED_SOURCE_REPORT_SHA256 = "afb48974749b3043802228d988ffb57be7e9731ee0bbf2f9e8b7a36360d658c2"
AUDITED_BGE_FILES = {
    "pytorch_model.bin": "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38",
    "tokenizer.json": "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
}
EXPECTED_DOCS = 130
EXPECTED_T1 = 659
EXPECTED_T2 = 541
EXPECTED_QAS = 1200


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def git_commit(project_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def extract_nonempty_physical_lines(raw: bytes) -> list[dict[str, Any]]:
    """Decode UTF-8 lines, preserve physical line numbers and line content.

    Only CR/LF line terminators are removed from the embedding text. Leading
    and trailing non-newline whitespace is preserved. Whitespace-only lines
    are excluded from model input but their physical line numbers are retained
    by the numbering of subsequent records.
    """
    result: list[dict[str, Any]] = []
    for physical_line_no, raw_line in enumerate(raw.splitlines(keepends=True), start=1):
        if raw_line.endswith(b"\r\n"):
            content = raw_line[:-2]
        elif raw_line.endswith(b"\n") or raw_line.endswith(b"\r"):
            content = raw_line[:-1]
        else:
            content = raw_line
        text = content.decode("utf-8", errors="strict")
        if text.strip():
            result.append(
                {
                    "physical_line_number": physical_line_no,
                    "text": text,
                    "source_line_sha256": sha256_bytes(content),
                }
            )
    # bytes.splitlines() returns [] for an empty byte string; a non-empty
    # final line without a newline is already retained by splitlines().
    return result


def score_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "mean": None, "median": None, "max": None}
    ordered = sorted(values)
    n = len(ordered)
    if n % 2:
        median = ordered[n // 2]
    else:
        median = (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0
    return {
        "min": float(ordered[0]),
        "mean": float(sum(ordered) / n),
        "median": float(median),
        "max": float(ordered[-1]),
    }


def load_verified_phase1(project_root: Path, report_path: Path) -> dict[str, Any]:
    if not report_path.is_file():
        raise FileNotFoundError(f"Phase-1 report missing: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "PASSED":
        raise RuntimeError(f"Phase-1 status is not PASSED: {report.get('status')!r}")
    checks = report.get("checks", {})
    failed = [name for name, passed in checks.items() if passed is not True]
    if not checks or failed:
        raise RuntimeError(f"Phase-1 checks missing/failed: {failed or 'no checks found'}")
    return report


def verify_original_archive(archive_path: Path) -> None:
    actual = sha256_file(archive_path)
    if actual != EXPECTED_ORIGINAL_HICBENCH_ARCHIVE_SHA256:
        raise SystemExit(
            "BLOCKED: original HiCBench archive SHA256 not established. "
            f"Expected {EXPECTED_ORIGINAL_HICBENCH_ARCHIVE_SHA256}; got {actual}. "
            "No inference executed. Recover the original archive or independently "
            "reconcile its content with the archived baseline manifest before revising this gate."
        )


def authorize_dataset(archive_path: Path, source_audit_path: Path, preview: bool) -> None:
    """Keep scientific gate intact; preview is a separate non-benchmark run."""
    if not preview:
        verify_original_archive(archive_path)
        return
    if sha256_file(archive_path) != AUDITED_BUNDLE_SHA256:
        raise SystemExit("BLOCKED: engineering preview requires the exact previously audited bundle")
    if sha256_file(source_audit_path) != AUDITED_SOURCE_REPORT_SHA256:
        raise SystemExit("BLOCKED: engineering preview requires the previously recorded source-audit report")


def relocate_artifact(path: Path, root: Path) -> Path:
    if path.is_file():
        return path
    # Historical absolute paths are preserved in the archived report. Only
    # resolve under the existing project's artifacts directory, never search arbitrary files.
    if "artifacts" in path.parts:
        candidate = root.joinpath(*path.parts[path.parts.index("artifacts"):])
        if candidate.is_file():
            return candidate
    return path


def inspect_hicbench_archive(
    archive_path: Path,
    doc_filename: str | None,
) -> tuple[bytes, str, dict[str, Any]]:
    if not archive_path.is_file():
        raise FileNotFoundError(f"HiCBench archive not found: {archive_path}")

    archive_sha = sha256_file(archive_path)
    with ZipFile(archive_path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise RuntimeError(f"HiCBench ZIP CRC failed at member: {bad_member}")

        manifest_name = "dataset_manifest.json"
        qa_name = "dataset/qas/HiCBench.jsonl"
        if manifest_name not in archive.namelist() or qa_name not in archive.namelist():
            raise RuntimeError("HiCBench ZIP is missing dataset_manifest.json or HiCBench.jsonl")

        manifest = json.loads(archive.read(manifest_name))
        documents = manifest.get("documents")
        if not isinstance(documents, dict) or len(documents) != EXPECTED_DOCS:
            raise RuntimeError(
                f"Expected {EXPECTED_DOCS} manifest documents; got "
                f"{len(documents) if isinstance(documents, dict) else 'invalid manifest'}"
            )

        qa_bytes = archive.read(qa_name)
        qa_sha = sha256_bytes(qa_bytes)
        expected_qa_sha = manifest.get("qa_sha256")
        if not expected_qa_sha or qa_sha != expected_qa_sha:
            raise RuntimeError("HiCBench QA SHA256 does not match dataset_manifest.json")

        if doc_filename is None:
            # Choose deterministically by raw size, not predictions or labels.
            # Require at least two source units; prefer a modest real document.
            for name in sorted(documents, key=lambda n: (documents[n]["size_bytes"], n)):
                if len(extract_nonempty_physical_lines(archive.read(f"dataset/docs/HiCBench/{name}"))) >= 2:
                    doc_filename = name
                    break
            if doc_filename is None:
                raise RuntimeError("No document has at least two nonempty lines")
        if doc_filename not in documents:
            raise KeyError(
                f"Document {doc_filename!r} is not listed in dataset_manifest.json"
            )

        meta = documents[doc_filename]
        member_name = f"dataset/docs/HiCBench/{doc_filename}"
        if member_name not in archive.namelist():
            raise FileNotFoundError(f"Document member missing from ZIP: {member_name}")

        doc_bytes = archive.read(member_name)
        actual_doc_sha = sha256_bytes(doc_bytes)
        if actual_doc_sha != meta.get("sha256"):
            raise RuntimeError("Selected document SHA256 does not match dataset_manifest.json")
        if len(doc_bytes) != int(meta.get("size_bytes", -1)):
            raise RuntimeError("Selected document size does not match dataset_manifest.json")

    details = {
        "archive_path": str(archive_path.resolve()),
        "archive_sha256": archive_sha,
        "expected_original_archive_sha256": EXPECTED_ORIGINAL_HICBENCH_ARCHIVE_SHA256,
        "archive_container_hash_matches_original_reference": (
            archive_sha == EXPECTED_ORIGINAL_HICBENCH_ARCHIVE_SHA256
        ),
        "archive_container_hash_note": (
            "The archive and original reference hashes are recorded separately. "
            "Internal manifest consistency alone does not prove original dataset identity."
        ),
        "manifest_canonical_json_sha256": sha256_bytes(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ),
        "qa_sha256": qa_sha,
        "qa_sha256_matches_manifest": True,
        "manifest_document_count": len(documents),
        "selected_document_filename": doc_filename,
        "selected_document_id": PurePosixPath(doc_filename).stem,
        "selected_document_sha256": actual_doc_sha,
        "selected_document_size_bytes": len(doc_bytes),
        "selected_document_sha256_matches_manifest": True,
        "zip_crc": "PASSED",
    }
    return doc_bytes, doc_filename, details


def load_calibrated_boundary_models(
    project_root: Path,
    phase1_report: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, torch.nn.Module], dict[str, dict[str, Any]]]:
    sys.path.insert(0, str(project_root / "src"))
    from neurochunk.models import BoundaryALIF, BoundaryGRU  # noqa: E402

    models: dict[str, torch.nn.Module] = {}
    metadata: dict[str, dict[str, Any]] = {}

    for name in ("alif", "lif", "gru"):
        record = phase1_report.get("models", {}).get(name, {})
        checkpoint_path = relocate_artifact(Path(record.get("path", "")).expanduser(), project_root)
        calibration_record = record.get("calibration", {})
        calibration_path = relocate_artifact(Path(calibration_record.get("path", "")).expanduser(), project_root)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"{name.upper()} checkpoint missing: {checkpoint_path}")
        if not calibration_path.is_file():
            raise FileNotFoundError(f"{name.upper()} calibration missing: {calibration_path}")

        checkpoint_hash = sha256_file(checkpoint_path)
        if checkpoint_hash != record.get("sha256"):
            raise RuntimeError(f"{name.upper()} checkpoint hash differs from Phase-1 report")

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state_dict"), dict):
            raise TypeError(f"Unexpected {name.upper()} checkpoint schema")

        if name == "lif":
            model_cfg = checkpoint["config"]
            provenance = checkpoint["inputs"]
            model = BoundaryALIF(model_cfg)
        elif name == "alif":
            model_cfg = checkpoint["provenance"]["config"]
            provenance = checkpoint["provenance"]
            model = BoundaryALIF(model_cfg)
        else:
            model_cfg = checkpoint["provenance"]["config"]
            provenance = checkpoint["provenance"]
            model = BoundaryGRU(int(model_cfg["hidden_size"]))

        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval().to(device)

        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        inputs = calibration.get("inputs", {})
        threshold = float(calibration["threshold"])
        if (
            calibration.get("split") != "train"
            or calibration.get("epoch") != 5
            or calibration.get("seed") != 0
            or not (0.0 <= threshold <= 1.0)
            or inputs.get("checkpoint_sha256") != checkpoint_hash
            or inputs.get("train_sha256") != provenance.get("train_sha256")
            or inputs.get("embedding_manifest_sha256") != provenance.get("embedding_manifest_sha256")
        ):
            raise RuntimeError(f"{name.upper()} calibration is not valid/train-linked")

        calibration_hash = sha256_file(calibration_path)
        if calibration_record.get("sha256") and calibration_hash != calibration_record["sha256"]:
            raise RuntimeError(f"{name.upper()} calibration hash differs from Phase-1 report")

        models[name] = model
        metadata[name] = {
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_hash,
            "calibration_path": str(calibration_path),
            "calibration_sha256": calibration_hash,
            "threshold": threshold,
            "calibration_split": calibration["split"],
            "calibration_epoch": calibration["epoch"],
            "calibration_seed": calibration["seed"],
            "train_sha256": provenance["train_sha256"],
            "embedding_manifest_sha256": provenance["embedding_manifest_sha256"],
            "decision_rule": "sigmoid(logit) >= saved train threshold",
            "decision_rule_notebook_confirmation": (
                "GRU calibration explicitly records sigmoid(logit); ALIF/LIF must be "
                "cross-checked against the original notebook before final sign-off."
            ),
        }

    return models, metadata


def load_local_encoder(snapshot_path: Path, device: torch.device):
    """Load the known, hash-pinned local .bin; do not fetch or write weights.

    Transformers 4.56.2's from_pretrained .bin loader requires torch >=2.6.
    For the audited trusted artifact only, construct from local config and
    load its tensor state dict explicitly, checking every parameter strictly.
    """
    from transformers import AutoConfig, AutoModel
    from zipfile import is_zipfile
    for name, expected in AUDITED_BGE_FILES.items():
        if sha256_file(snapshot_path / name) != expected:
            raise RuntimeError(f"BGE-M3 audited file hash mismatch: {name}")
    print("Loading local BGE-M3 (FP32, no download)...", flush=True)
    config = AutoConfig.from_pretrained(str(snapshot_path), local_files_only=True)
    # Build a regular CPU model so non-persistent positional buffers are valid.
    encoder = AutoModel.from_config(config)
    weight_path = snapshot_path / "pytorch_model.bin"
    state = torch.load(weight_path, map_location="cpu", weights_only=True,
                       mmap=is_zipfile(weight_path))
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict) or not all(isinstance(k, str) and torch.is_tensor(v) for k,v in state.items()):
        raise RuntimeError("Unexpected BGE-M3 tensor state dict")
    # Some older XLM-R saves contain persistent position/token-type buffers.
    # Accept only exact copies of the deterministic current buffers.
    target = encoder.state_dict()
    buffers = dict(encoder.named_buffers())
    for k in list(state):
        if k not in target and k in buffers and k.endswith((".position_ids", ".token_type_ids")):
            if not torch.equal(state[k], buffers[k]):
                raise RuntimeError(f"Legacy BGE buffer differs: {k}")
            state.pop(k)
    encoder.load_state_dict(state, strict=True, assign=True)
    del state, target, buffers
    return encoder.eval().to(device=device, dtype=torch.float32)


def embed_lines(
    lines: list[dict[str, Any]],
    snapshot_path: Path,
    device: torch.device,
    batch_size: int,
) -> tuple[torch.Tensor, list[int], float]:
    from transformers import AutoTokenizer

    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot_path),
        local_files_only=True,
        use_fast=True,
    )
    lengths = [
        len(tokenizer.encode(item["text"], add_special_tokens=True))
        for item in lines
    ]

    config = json.loads((snapshot_path / "config.json").read_text(encoding="utf-8"))
    if (
        config.get("model_type") != "xlm-roberta"
        or int(config.get("hidden_size", -1)) != 1024
        or int(config.get("num_hidden_layers", -1)) != 24
    ):
        raise RuntimeError("Local BGE-M3 config does not match the pinned XLM-R/1024/24-layer profile")

    encoder = load_local_encoder(snapshot_path, device)

    all_vectors: list[torch.Tensor] = []
    for start in range(0, len(lines), batch_size):
        batch_texts = [item["text"] for item in lines[start : start + batch_size]]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = encoder(**encoded)
            cls_vectors = output.last_hidden_state[:, 0, :].to(dtype=torch.float32)
            normalized = torch.nn.functional.normalize(cls_vectors, p=2, dim=1)
        if normalized.ndim != 2 or normalized.shape[1] != 1024:
            raise RuntimeError(f"Unexpected embedding shape: {tuple(normalized.shape)}")
        if not torch.isfinite(normalized).all().item():
            raise RuntimeError("BGE-M3 produced NaN/Inf embeddings")
        norms = torch.linalg.vector_norm(normalized, ord=2, dim=1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-4, rtol=1e-4):
            raise RuntimeError("BGE-M3 embeddings are not L2-normalized")
        all_vectors.append(normalized.detach().cpu())
        done = min(start + batch_size, len(lines))
        if start == 0 or done == len(lines) or (start // batch_size) % 10 == 0:
            print(f"Embedding lines: {done}/{len(lines)}", flush=True)

    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    vectors = torch.cat(all_vectors, dim=0).to(dtype=torch.float32)
    if tuple(vectors.shape) != (len(lines), 1024):
        raise RuntimeError(f"Embedding alignment failure: got {tuple(vectors.shape)}")
    return vectors, lengths, time.perf_counter() - started


def run_boundary_models(
    vectors: torch.Tensor,
    models: dict[str, torch.nn.Module],
    model_metadata: dict[str, dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    started = time.perf_counter()
    x = vectors.to(device=device, dtype=torch.float32)
    model_results: dict[str, Any] = {}
    transitions: list[dict[str, Any]] = []

    with torch.inference_mode():
        for name in ("alif", "lif", "gru"):
            output = models[name](x)
            logits = output[0] if name in ("alif", "lif") else output
            expected = max(0, int(vectors.shape[0]) - 1)
            if tuple(logits.shape) != (expected,):
                raise RuntimeError(
                    f"{name.upper()} transition alignment failed: "
                    f"expected {(expected,)}, got {tuple(logits.shape)}"
                )
            if not torch.isfinite(logits).all().item():
                raise RuntimeError(f"{name.upper()} produced NaN/Inf logits")

            probabilities = torch.sigmoid(logits.float()).detach().cpu().tolist()
            threshold = float(model_metadata[name]["threshold"])
            predicted = [bool(value >= threshold) for value in probabilities]
            model_results[name] = {
                "num_logits": len(probabilities),
                "expected_transitions": expected,
                "logit_distribution": score_summary(logits.detach().float().cpu().tolist()),
                "probability_distribution": score_summary([float(v) for v in probabilities]),
                "threshold": threshold,
                "num_predicted_boundaries": int(sum(predicted)),
                "prediction_rate": (
                    float(sum(predicted) / len(predicted)) if predicted else 0.0
                ),
                "all_finite": True,
            }
            for index, (probability, is_boundary) in enumerate(zip(probabilities, predicted)):
                transitions.append(
                    {
                        "model": name,
                        "transition_index": index,
                        "left_physical_line": None,
                        "right_physical_line": None,
                        "logit": float(logits[index].item()),
                        "probability": float(probability),
                        "threshold": threshold,
                        "predicted_boundary": is_boundary,
                    }
                )

    return model_results, transitions, time.perf_counter() - started


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a one-real-document HiCBench Phase-2 smoke test (no chunking/indexing)."
    )
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("/mnt/d/Courses/00 download/HiCBench_forensic_bundle.zip"),
    )
    parser.add_argument("--document", default=None, help="Exact .txt filename from dataset/docs/HiCBench; default is the smallest document with at least two nonempty lines.")
    parser.add_argument("--phase1-report", type=Path, default=Path("reports/phase1_artifact_audit.json"))
    parser.add_argument("--source-audit", type=Path, default=Path("reports/hicbench_source_integrity_audit.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--engineering-preview", action="store_true", help="Run on the exact audited local bundle; NOT Phase-2 scientific acceptance or benchmark.")
    args = parser.parse_args()

    project_root = args.project_root.expanduser().resolve()
    os.chdir(project_root)
    phase1_path = (project_root / args.phase1_report).resolve() if not args.phase1_report.is_absolute() else args.phase1_report
    source_audit_path = (project_root / args.source_audit).resolve() if not args.source_audit.is_absolute() else args.source_audit
    archive_path = args.archive.expanduser().resolve()

    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is False")
    device = torch.device(args.device)

    phase1_report = load_verified_phase1(project_root, phase1_path)
    if not source_audit_path.is_file():
        raise SystemExit(f"HiCBench source-integrity report missing: {source_audit_path}")
    source_audit = json.loads(source_audit_path.read_text(encoding="utf-8"))
    if source_audit.get("status") not in ("PASSED", "PASSED_WITH_WARNINGS"):
        raise SystemExit(f"HiCBench source-integrity status not accepted: {source_audit.get('status')!r}")
    if (
        source_audit.get("num_qas") != EXPECTED_QAS
        or source_audit.get("num_document_files") != EXPECTED_DOCS
        or source_audit.get("task_counts") != {"T1": EXPECTED_T1, "T2": EXPECTED_T2}
        or source_audit.get("evidence_alignment", {}).get("unaligned_nonempty") != 0
    ):
        raise SystemExit("HiCBench source-integrity report does not match the verified 130/1200/T1/T2 gate")

    authorize_dataset(archive_path, source_audit_path, args.engineering_preview)
    doc_bytes, doc_filename, dataset_meta = inspect_hicbench_archive(archive_path, args.document)
    if args.engineering_preview and dataset_meta["qa_sha256"] != AUDITED_QA_SHA256:
        raise RuntimeError("Previously audited QA SHA256 mismatch")
    dataset_meta["source_audit_sha256"] = sha256_file(source_audit_path)
    dataset_meta["phase1_report_sha256"] = sha256_file(phase1_path)
    dataset_meta["run_scope"] = "ENGINEERING_PREVIEW_ONLY" if args.engineering_preview else "ORIGINAL_ARCHIVE_SMOKE"
    lines = extract_nonempty_physical_lines(doc_bytes)
    if len(lines) < 2:
        raise SystemExit(
            f"Selected document has {len(lines)} non-empty physical lines; choose another with --document."
        )

    print(f"Selected document: {doc_filename}; nonempty lines: {len(lines)}", flush=True)
    bge_path_value = os.environ.get("NEUROCHUNK_BGE_PATH")
    if bge_path_value:
        snapshot_path = Path(bge_path_value).expanduser().resolve()
    else:
        snapshot_path = (
            Path.home()
            / ".cache/huggingface/hub/models--BAAI--bge-m3/snapshots"
            / EXPECTED_BGE_REVISION
        )
    expected_snapshot = (
        Path.home()
        / ".cache/huggingface/hub/models--BAAI--bge-m3/snapshots"
        / EXPECTED_BGE_REVISION
    ).resolve()
    if not snapshot_path.is_dir():
        raise SystemExit(f"Pinned BGE-M3 snapshot not found: {snapshot_path}")
    if snapshot_path.resolve() != expected_snapshot:
        raise SystemExit(
            "BGE-M3 path is not the exact expected Hugging Face cache snapshot path: "
            f"{snapshot_path}"
        )

    model_metadata_start = time.perf_counter()
    models, model_metadata = load_calibrated_boundary_models(
        project_root, phase1_report, device
    )
    checkpoint_load_seconds = time.perf_counter() - model_metadata_start

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    vectors, token_lengths, embedding_seconds = embed_lines(
        lines, snapshot_path, device, args.batch_size
    )
    model_results, transitions, boundary_seconds = run_boundary_models(
        vectors, models, model_metadata, device
    )

    # Attach the exact physical line pair for each N-1 transition.
    per_model_transition_count = len(lines) - 1
    for row in transitions:
        index = int(row["transition_index"])
        row["left_physical_line"] = lines[index]["physical_line_number"]
        row["right_physical_line"] = lines[index + 1]["physical_line_number"]

    safe_doc = re.sub(r"[^A-Za-z0-9_.-]+", "_", PurePosixPath(doc_filename).stem)[:80]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    scope = "engineering_preview" if args.engineering_preview else "phase2_smoke"
    run_dir = project_root / "reports" / scope / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    predictions_path = run_dir / f"predictions_{safe_doc}.json"
    report_path = run_dir / "summary.json"

    peak_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_rss_mb = peak_rss_kb / 1024.0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    prediction_payload = {
        "document_id": PurePosixPath(doc_filename).stem,
        "document_sha256": dataset_meta["selected_document_sha256"],
        "source_unit_definition": "PROVISIONAL_NONEMPTY_PHYSICAL_TEXT_LINES",
        "run_scope": dataset_meta["run_scope"],
        "source_lines": [{"physical_line_number": item["physical_line_number"],
                          "source_line_sha256": item["source_line_sha256"],
                          "untruncated_token_count": length}
                         for item,length in zip(lines,token_lengths)],
        "transitions": transitions,
    }
    atomic_json(predictions_path, prediction_payload)

    report = {
        "experiment": "NeuroChunk engineering preview" if args.engineering_preview else "NeuroChunk Phase-2 one-document real-data smoke test",
        "status": "ENGINEERING_PREVIEW_EXECUTED" if args.engineering_preview else "PASSED_PROVISIONAL_SOURCE_UNIT_RULE",
        "phase2_acceptance": "BLOCKED_ORIGINAL_DATASET_PROVENANCE_AND_NOTEBOOK_REVIEW" if args.engineering_preview else "PENDING_ORIGINAL_NOTEBOOK_SOURCE_UNIT_AND_THRESHOLD_SEMANTICS_REVIEW",
        "benchmark_eligible": False,
        "software": {"python": platform.python_version(), "torch": torch.__version__, "transformers": __import__("transformers").__version__},
        "embedding_batch_size": args.batch_size,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "project_root": str(project_root),
        "git_commit": git_commit(project_root),
        "command": sys.argv,
        "dataset": dataset_meta,
        "document": {
            "document_id": PurePosixPath(doc_filename).stem,
            "filename": doc_filename,
            "sha256": dataset_meta["selected_document_sha256"],
            "num_nonempty_lines": len(lines),
            "num_transitions": per_model_transition_count,
            "source_unit_definition": "non-empty physical UTF-8 text lines; line terminators removed only",
            "source_unit_definition_status": "PROVISIONAL_NOT_CROSSCHECKED_AGAINST_ORIGINAL_NOTEBOOK_CELL_89",
            "first_physical_line": lines[0]["physical_line_number"],
            "last_physical_line": lines[-1]["physical_line_number"],
            "physical_line_numbers_preserved": True,
        },
        "embedding": {
            "model_id": EXPECTED_BGE_MODEL,
            "revision": EXPECTED_BGE_REVISION,
            "snapshot_path": str(snapshot_path),
            "verified_file_sha256": AUDITED_BGE_FILES,
            "pooling": "last_hidden_state[:, 0, :]",
            "normalization": "L2",
            "dtype": "float32",
            "max_tokens_per_line": 512,
            "embedding_shape": list(vectors.shape),
            "embedding_norm_min": float(torch.linalg.vector_norm(vectors, dim=1).min().item()),
            "embedding_norm_max": float(torch.linalg.vector_norm(vectors, dim=1).max().item()),
            "lines_over_512_tokens": int(sum(length > 512 for length in token_lengths)),
            "max_untruncated_line_tokens": int(max(token_lengths)),
            "truncation_applied_to_embedding_input_only": True,
        },
        "models": model_results,
        "model_artifacts": model_metadata,
        "decision_rule_status": (
            "GRU saved calibration explicitly documents sigmoid(logit); ALIF/LIF "
            "threshold semantics require comparison with the original notebook."
        ),
        "timing_seconds": {
            "checkpoint_and_calibration_load": checkpoint_load_seconds,
            "embedding": embedding_seconds,
            "boundary_models_all_three": boundary_seconds,
        },
        "memory": {
            "device": str(device),
            "peak_process_rss_mb_linux_ru_maxrss": peak_rss_mb,
            "peak_cuda_allocated_mb": peak_vram_mb,
            "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "outputs": {
            "predictions_path": str(predictions_path),
            "predictions_sha256": sha256_file(predictions_path),
        },
        "scientific_boundaries": [
            "No training or calibration was performed.",
            "No source document or checkpoint was modified.",
            "No chunks, FAISS index, or retrieval output was created.",
            "Only one real HiCBench document was processed.",
            "Line-unit extraction is provisional until compared with the original notebook.",
            "No boundary quality metric is claimed because this smoke test does not score predictions against labels.",
        ],
    }
    atomic_json(report_path, report)
    report["report_path"] = str(report_path)
    report["report_sha256"] = sha256_file(report_path)

    print(json.dumps({
        "status": report["status"],
        "phase2_acceptance": report["phase2_acceptance"],
        "document": report["document"],
        "embedding": report["embedding"],
        "models": report["models"],
        "timing_seconds": report["timing_seconds"],
        "memory": report["memory"],
        "predictions_path": str(predictions_path),
        "report_path": str(report_path),
        "report_sha256": report["report_sha256"],
    }, ensure_ascii=False, indent=2))
    print("\nENGINEERING PREVIEW EXECUTED (NOT A BENCHMARK)" if args.engineering_preview else "SMOKE TEST EXECUTION: PASSED (PROVISIONAL SOURCE-UNIT RULE)")
    print("FINAL SCIENTIFIC SIGN-OFF: PENDING")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
