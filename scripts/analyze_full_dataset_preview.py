#!/usr/bin/env python3
"""Analyze saved NeuroChunk full-dataset preview results without rerunning inference.

Reads:
  reports/full_dataset_preview_v1/summary.json
  reports/full_dataset_preview_v1/questions/00000.json ... 01199.json

Writes only to:
  reports/full_dataset_preview_v1/analysis/

Uses only the Python standard library. Original results are never modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path

MODELS = ("alif", "lif", "gru")
DEFAULT_ROOT = Path("reports/full_dataset_preview_v1")
BOOTSTRAP_REPS = 3000
SEED = 20261201


def percentile(values, p):
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * p
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def mean_or_none(values):
    return statistics.fmean(values) if values else None


def bootstrap_ci_mean(diffs, reps=BOOTSTRAP_REPS, seed=SEED):
    """Percentile bootstrap CI for the paired mean difference, in percentage points."""
    if not diffs:
        return None
    rng = random.Random(seed)
    n = len(diffs)
    samples = []
    for _ in range(reps):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        samples.append((total / n) * 100.0)
    return {
        "lower_95_pct_points": percentile(samples, 0.025),
        "upper_95_pct_points": percentile(samples, 0.975),
        "replicates": reps,
        "method": "paired-question percentile bootstrap; deterministic seed",
    }


def pairwise_stats(rows, left, right, clean_only=False):
    diffs = []
    for row in rows:
        a = row["models"][left]
        b = row["models"][right]
        if clean_only and (
            a["empty_normalized_evidences"] > 0
            or b["empty_normalized_evidences"] > 0
        ):
            continue
        diffs.append(a["evidence_recall"] - b["evidence_recall"])

    if not diffs:
        return {"n_questions": 0, "note": "No eligible questions"}

    wins = sum(d > 1e-12 for d in diffs)
    losses = sum(d < -1e-12 for d in diffs)
    ties = len(diffs) - wins - losses
    return {
        "left_minus_right_mean_pct_points": mean_or_none(diffs) * 100.0,
        "left_minus_right_median_pct_points": statistics.median(diffs) * 100.0,
        "left_wins": wins,
        "ties": ties,
        "right_wins": losses,
        "n_questions": len(diffs),
        "paired_bootstrap_95pct_ci": bootstrap_ci_mean(
            diffs, seed=SEED + MODELS.index(left) * 10 + MODELS.index(right)
            + (1000 if clean_only else 0)
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--expected-questions", type=int, default=1200)
    args = ap.parse_args()

    root = args.root
    qdir = root / "questions"
    summary_path = root / "summary.json"
    outdir = root / "analysis"
    outdir.mkdir(parents=True, exist_ok=True)

    if not qdir.is_dir():
        raise SystemExit(f"Missing questions directory: {qdir}")
    if not summary_path.is_file():
        raise SystemExit(f"Missing summary file: {summary_path}")

    files = sorted(
        (p for p in qdir.glob("*.json") if p.stem.isdigit()),
        key=lambda p: int(p.stem),
    )
    ids = [int(p.stem) for p in files]
    expected_ids = list(range(args.expected_questions))
    missing_ids = sorted(set(expected_ids) - set(ids))
    unexpected_ids = sorted(set(ids) - set(expected_ids))

    rows = []
    malformed = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            qid = int(path.stem)
            if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
                raise ValueError("missing top-level models object")

            model_data = {}
            for model in MODELS:
                item = data["models"].get(model)
                if not isinstance(item, dict):
                    raise ValueError(f"missing models.{model}")
                recall = float(item["evidence_recall"])
                if not math.isfinite(recall) or recall < -1e-9 or recall > 1.0 + 1e-9:
                    raise ValueError(f"invalid evidence_recall for {model}: {recall}")

                model_data[model] = {
                    "evidence_recall": min(1.0, max(0.0, recall)),
                    "matched_evidences": int(item.get("matched_evidences", 0)),
                    "total_evidences": int(item.get("total_evidences", 0)),
                    "empty_normalized_evidences": int(
                        item.get("empty_normalized_evidences", 0)
                    ),
                    "all_evidence_recalled": bool(
                        item.get("all_evidence_recalled", False)
                    ),
                    "context_tokens": int(item.get("context_tokens", 0)),
                    "selected_chunks": len(item.get("selected_chunk_ids", [])),
                    "skipped_chunks": len(item.get("skipped_chunk_ids", [])),
                }

            rows.append({
                "question_id": qid,
                "document_id": data.get("document_id", ""),
                "qa_line_index_zero_based": data.get("qa_line_index_zero_based"),
                "models": model_data,
            })
        except Exception as exc:
            malformed.append({"file": path.name, "error": str(exc)})

    rows.sort(key=lambda r: r["question_id"])
    original_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    model_summary = {}
    for model in MODELS:
        vals = [r["models"][model]["evidence_recall"] for r in rows]
        empty_counts = [
            r["models"][model]["empty_normalized_evidences"] for r in rows
        ]
        all_recalled = [
            r["models"][model]["all_evidence_recalled"] for r in rows
        ]
        contexts = [r["models"][model]["context_tokens"] for r in rows]
        totals = [r["models"][model]["total_evidences"] for r in rows]
        matched = [r["models"][model]["matched_evidences"] for r in rows]

        model_summary[model] = {
            "questions_loaded": len(vals),
            "mean_evidence_recall_pct": mean_or_none(vals) * 100.0 if vals else None,
            "median_evidence_recall_pct": statistics.median(vals) * 100.0 if vals else None,
            "stddev_evidence_recall_pct_population": (
                statistics.pstdev(vals) * 100.0 if len(vals) > 1 else 0.0
            ),
            "p10_evidence_recall_pct": percentile(vals, 0.10) * 100.0 if vals else None,
            "p25_evidence_recall_pct": percentile(vals, 0.25) * 100.0 if vals else None,
            "p75_evidence_recall_pct": percentile(vals, 0.75) * 100.0 if vals else None,
            "p90_evidence_recall_pct": percentile(vals, 0.90) * 100.0 if vals else None,
            "min_evidence_recall_pct": min(vals) * 100.0 if vals else None,
            "max_evidence_recall_pct": max(vals) * 100.0 if vals else None,
            "zero_recall_questions": sum(v <= 1e-12 for v in vals),
            "all_evidence_recalled_questions": sum(all_recalled),
            "all_evidence_recalled_rate_pct": (
                mean_or_none([float(x) for x in all_recalled]) * 100.0
                if all_recalled else None
            ),
            "empty_normalized_evidence_instances": sum(empty_counts),
            "questions_with_one_or_more_empty_normalized_evidences": sum(
                x > 0 for x in empty_counts
            ),
            "total_evidences_field_sum": sum(totals),
            "matched_evidences_field_sum": sum(matched),
            "mean_context_tokens": mean_or_none(contexts),
            "max_context_tokens": max(contexts) if contexts else None,
        }

        # Compare computed mean and all-evidence count with the top-level run summary.
        source_model = original_summary.get("models", {}).get(model, {})
        source_mean = source_model.get("mean_evidence_recall_pct")
        source_all = source_model.get("all_evidence_recalled_questions")
        model_summary[model]["summary_json_mean_pct"] = source_mean
        model_summary[model]["mean_matches_summary_within_1e-6"] = (
            source_mean is not None
            and model_summary[model]["mean_evidence_recall_pct"] is not None
            and abs(model_summary[model]["mean_evidence_recall_pct"] - float(source_mean)) < 1e-6
        )
        model_summary[model]["summary_json_all_recalled"] = source_all
        model_summary[model]["all_recalled_count_matches_summary"] = (
            source_all is not None
            and model_summary[model]["all_evidence_recalled_questions"] == int(source_all)
        )

    pairs = {}
    for left, right in (("alif", "lif"), ("alif", "gru"), ("lif", "gru")):
        key = f"{left}_vs_{right}"
        pairs[key] = {
            "all_questions": pairwise_stats(rows, left, right, clean_only=False),
            "excluding_questions_with_empty_normalized_evidence": pairwise_stats(
                rows, left, right, clean_only=True
            ),
        }

    per_question_path = outdir / "per_question_comparison.csv"
    fields = [
        "question_id", "document_id", "qa_line_index_zero_based",
        "alif_recall_pct", "lif_recall_pct", "gru_recall_pct",
        "alif_all_evidence_recalled", "lif_all_evidence_recalled",
        "gru_all_evidence_recalled",
        "alif_empty_normalized_evidences", "lif_empty_normalized_evidences",
        "gru_empty_normalized_evidences",
        "alif_context_tokens", "lif_context_tokens", "gru_context_tokens",
    ]
    with per_question_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            m = row["models"]
            writer.writerow({
                "question_id": row["question_id"],
                "document_id": row["document_id"],
                "qa_line_index_zero_based": row["qa_line_index_zero_based"],
                **{f"{x}_recall_pct": m[x]["evidence_recall"] * 100.0 for x in MODELS},
                **{f"{x}_all_evidence_recalled": m[x]["all_evidence_recalled"] for x in MODELS},
                **{f"{x}_empty_normalized_evidences": m[x]["empty_normalized_evidences"] for x in MODELS},
                **{f"{x}_context_tokens": m[x]["context_tokens"] for x in MODELS},
            })

    worst_path = outdir / "worst_50_questions.csv"
    with worst_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["model", "rank", "question_id", "document_id",
                        "evidence_recall_pct", "matched_evidences",
                        "total_evidences", "empty_normalized_evidences",
                        "all_evidence_recalled", "context_tokens"],
        )
        writer.writeheader()
        for model in MODELS:
            ranked = sorted(
                rows,
                key=lambda r: (
                    r["models"][model]["evidence_recall"],
                    r["question_id"],
                ),
            )[:50]
            for rank, row in enumerate(ranked, 1):
                item = row["models"][model]
                writer.writerow({
                    "model": model,
                    "rank": rank,
                    "question_id": row["question_id"],
                    "document_id": row["document_id"],
                    "evidence_recall_pct": item["evidence_recall"] * 100.0,
                    "matched_evidences": item["matched_evidences"],
                    "total_evidences": item["total_evidences"],
                    "empty_normalized_evidences": item["empty_normalized_evidences"],
                    "all_evidence_recalled": item["all_evidence_recalled"],
                    "context_tokens": item["context_tokens"],
                })

    report = {
        "status": "ANALYSIS_COMPLETED",
        "source": str(root),
        "question_files_found": len(files),
        "valid_question_records": len(rows),
        "expected_question_count": args.expected_questions,
        "missing_question_ids": missing_ids,
        "unexpected_question_ids": unexpected_ids,
        "malformed_records": malformed,
        "contiguous_ids_from_zero": ids == expected_ids,
        "models": model_summary,
        "paired_comparisons": pairs,
        "outputs": {
            "analysis_summary": str(outdir / "analysis_summary.json"),
            "per_question_comparison": str(per_question_path),
            "worst_50_questions": str(worst_path),
        },
        "interpretation_notes": [
            "This script analyzes saved preview outputs only; it does not run inference or modify source results.",
            "Paired comparisons use the same question IDs for both models.",
            "The clean-subset sensitivity analysis excludes a question if either compared model reports one or more empty normalized evidences.",
            "Bootstrap confidence intervals quantify question-level sampling uncertainty under the observed preview metric; they do not resolve dataset provenance or benchmark-protocol limitations.",
            "Do not interpret these preview metrics as official benchmark results until the original notebook and provenance reviews are complete.",
        ],
    }

    report_path = outdir / "analysis_summary.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("STATUS:", report["status"])
    print("QUESTION FILES:", len(files))
    print("VALID RECORDS:", len(rows))
    print("MISSING IDS:", len(missing_ids))
    print("UNEXPECTED IDS:", len(unexpected_ids))
    print("MALFORMED RECORDS:", len(malformed))
    print("\nMODEL SUMMARY")
    for model in MODELS:
        s = model_summary[model]
        print(
            f"{model.upper():4s} mean={s['mean_evidence_recall_pct']:.4f}% "
            f"median={s['median_evidence_recall_pct']:.4f}% "
            f"all_recalled={s['all_evidence_recalled_questions']} "
            f"empty_instances={s['empty_normalized_evidence_instances']} "
            f"empty_affected_questions={s['questions_with_one_or_more_empty_normalized_evidences']}"
        )
        print(
            "     mean matches summary:",
            s["mean_matches_summary_within_1e-6"],
            "| all-recalled count matches:",
            s["all_recalled_count_matches_summary"],
        )

    print("\nPAIRED COMPARISONS (percentage points; positive favors left model)")
    for key, value in pairs.items():
        allq = value["all_questions"]
        clean = value["excluding_questions_with_empty_normalized_evidence"]
        print(
            f"{key}: all n={allq.get('n_questions')} "
            f"mean_diff={allq.get('left_minus_right_mean_pct_points')} "
            f"wins/ties/losses={allq.get('left_wins')}/{allq.get('ties')}/{allq.get('right_wins')}"
        )
        print(
            f"  clean n={clean.get('n_questions')} "
            f"mean_diff={clean.get('left_minus_right_mean_pct_points')} "
            f"wins/ties/losses={clean.get('left_wins')}/{clean.get('ties')}/{clean.get('right_wins')}"
        )

    print("\nSAVED:")
    print(report_path)
    print(per_question_path)
    print(worst_path)


if __name__ == "__main__":
    main()
