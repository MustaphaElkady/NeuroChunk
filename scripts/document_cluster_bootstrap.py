#!/usr/bin/env python3
"""Document-cluster paired bootstrap for NeuroChunk preview results.

Reads the saved per-question comparison CSV only. It does not run inference
or modify any original results.

Input:
  reports/full_dataset_preview_v1/analysis/per_question_comparison.csv

Output:
  reports/full_dataset_preview_v1/analysis/document_cluster_bootstrap.json

The bootstrap resamples documents (clusters) with replacement and keeps all
questions belonging to each sampled document together. Differences are
question-weighted within each bootstrap replicate, matching the original
question-level mean estimand.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

DEFAULT_INPUT = Path(
    "reports/full_dataset_preview_v1/analysis/per_question_comparison.csv"
)
DEFAULT_OUTPUT = Path(
    "reports/full_dataset_preview_v1/analysis/document_cluster_bootstrap.json"
)
MODELS = ("alif", "lif", "gru")
PAIRS = (("alif", "lif"), ("alif", "gru"), ("lif", "gru"))
REPS = 10000
SEED = 20261202


def percentile(values: list[float], p: float) -> float:
    xs = sorted(values)
    if not xs:
        raise ValueError("Cannot calculate percentile of empty sample")
    pos = (len(xs) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return xs[lo]
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def load_rows(path: Path) -> list[dict]:
    required = {
        "question_id", "document_id",
        "alif_recall_pct", "lif_recall_pct", "gru_recall_pct",
        "alif_empty_normalized_evidences",
        "lif_empty_normalized_evidences",
        "gru_empty_normalized_evidences",
    }
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")

        rows = []
        seen_ids = set()
        for raw in reader:
            qid = int(raw["question_id"])
            if qid in seen_ids:
                raise ValueError(f"Duplicate question_id: {qid}")
            seen_ids.add(qid)

            doc = raw["document_id"].strip()
            if not doc:
                raise ValueError(f"Question {qid} has empty document_id")

            values = {}
            for model in MODELS:
                value = float(raw[f"{model}_recall_pct"])
                if not math.isfinite(value) or value < -1e-8 or value > 100 + 1e-8:
                    raise ValueError(
                        f"Invalid {model} recall for question {qid}: {value}"
                    )
                values[model] = min(100.0, max(0.0, value))
                values[f"{model}_empty"] = int(
                    raw[f"{model}_empty_normalized_evidences"]
                )

            rows.append({
                "question_id": qid,
                "document_id": doc,
                **values,
            })

    if not rows:
        raise ValueError("No question rows found")
    return rows


def summarize_pair(rows: list[dict], left: str, right: str,
                   reps: int, seed: int) -> dict:
    # Per-document sufficient statistics. Keeping each document intact during
    # resampling preserves within-document dependence.
    by_doc = defaultdict(list)
    differences = []

    for row in rows:
        diff = row[left] - row[right]
        differences.append(diff)
        by_doc[row["document_id"]].append(diff)

    docs = sorted(by_doc)
    doc_sums = [sum(by_doc[d]) for d in docs]
    doc_counts = [len(by_doc[d]) for d in docs]
    n_questions = sum(doc_counts)
    observed = sum(doc_sums) / n_questions

    wins = sum(x > 1e-12 for x in differences)
    losses = sum(x < -1e-12 for x in differences)
    ties = n_questions - wins - losses

    rng = random.Random(seed)
    boot = []
    n_docs = len(docs)

    # Sample the same number of documents as observed, with replacement.
    for _ in range(reps):
        total_sum = 0.0
        total_n = 0
        for _ in range(n_docs):
            j = rng.randrange(n_docs)
            total_sum += doc_sums[j]
            total_n += doc_counts[j]
        if total_n:
            boot.append(total_sum / total_n)

    return {
        "left_model": left.upper(),
        "right_model": right.upper(),
        "estimand": "question-weighted mean paired recall difference (percentage points)",
        "questions": n_questions,
        "documents_clusters": n_docs,
        "observed_mean_difference_pct_points": observed,
        "question_level_wins_ties_losses": {
            left.upper(): wins,
            "ties": ties,
            right.upper(): losses,
        },
        "document_cluster_bootstrap_95pct_ci_pct_points": {
            "lower": percentile(boot, 0.025),
            "upper": percentile(boot, 0.975),
        },
        "bootstrap_replicates": reps,
        "bootstrap_seed": seed,
        "bootstrap_method": (
            "Resample documents with replacement; retain all questions in each "
            "selected document; calculate pooled question-weighted paired mean"
        ),
        "ci_excludes_zero": (
            percentile(boot, 0.025) > 0 or percentile(boot, 0.975) < 0
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    if args.reps < 1000:
        raise SystemExit("--reps must be at least 1000 for this analysis")

    rows = load_rows(args.input)
    all_docs = sorted({r["document_id"] for r in rows})

    results = {
        "all_questions": {},
        "excluding_questions_with_empty_normalized_evidence": {},
    }

    for i, (left, right) in enumerate(PAIRS):
        pair_key = f"{left}_vs_{right}"
        results["all_questions"][pair_key] = summarize_pair(
            rows, left, right, args.reps, args.seed + i
        )

        clean = [
            r for r in rows
            if r[f"{left}_empty"] == 0 and r[f"{right}_empty"] == 0
        ]
        results["excluding_questions_with_empty_normalized_evidence"][pair_key] = (
            summarize_pair(clean, left, right, args.reps, args.seed + 100 + i)
        )

    report = {
        "status": "DOCUMENT_CLUSTER_BOOTSTRAP_COMPLETED",
        "input_csv": str(args.input),
        "question_count": len(rows),
        "document_cluster_count": len(all_docs),
        "bootstrap_replicates": args.reps,
        "seed": args.seed,
        "results": results,
        "interpretation": [
            "This is a sensitivity analysis that accounts for questions clustered within documents.",
            "The estimand remains the question-weighted mean paired recall difference.",
            "A 95% cluster-bootstrap interval excluding zero supports a nonzero mean difference under this resampling design.",
            "This does not resolve dataset provenance, original-notebook equivalence, benchmark protocol, or other sources of bias.",
            "No inference, embedding, checkpoint loading, or modification of source results is performed.",
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("STATUS:", report["status"])
    print("QUESTIONS:", len(rows))
    print("DOCUMENT CLUSTERS:", len(all_docs))
    print("BOOTSTRAP REPLICATES:", args.reps)

    for subset, pair_results in results.items():
        print("\n" + subset.upper())
        for key, item in pair_results.items():
            ci = item["document_cluster_bootstrap_95pct_ci_pct_points"]
            print(
                f"{key}: difference={item['observed_mean_difference_pct_points']:.6f} pp; "
                f"document-cluster 95% CI=[{ci['lower']:.6f}, {ci['upper']:.6f}]; "
                f"excludes_zero={item['ci_excludes_zero']}; "
                f"n={item['questions']}; docs={item['documents_clusters']}"
            )

    print("\nSAVED:", args.output)


if __name__ == "__main__":
    main()
