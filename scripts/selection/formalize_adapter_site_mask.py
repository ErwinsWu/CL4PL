#!/usr/bin/env python3
"""Derive a deterministic adapter-site mask from layerwise shift scores.

The input is the JSON emitted by ``analyze_stam_block_shift.py`` and must
contain a ``rows`` array with ``module`` and ``score`` fields.  This script
partitions the one-dimensional scores into dominant, moderate, and background
regimes by minimizing within-class squared error, retains the first two
regimes, and limits each early residual stage to its two highest-scoring
blocks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


EARLY_STAGES = ("layer2", "layer3", "layer4")


def _segment_cost(prefix: list[float], prefix_sq: list[float], left: int, right: int) -> float:
    """Return squared error around the mean for scores[left:right]."""
    count = right - left
    total = prefix[right] - prefix[left]
    total_sq = prefix_sq[right] - prefix_sq[left]
    return total_sq - total * total / count


def natural_breaks(scores: list[float], classes: int = 3) -> list[int]:
    """Return exclusive class boundaries for descending one-dimensional data."""
    if classes < 1 or classes > len(scores):
        raise ValueError("classes must be between one and the number of scores")
    if any(scores[index] < scores[index + 1] for index in range(len(scores) - 1)):
        raise ValueError("scores must be sorted in non-increasing order")

    prefix = [0.0]
    prefix_sq = [0.0]
    for score in scores:
        prefix.append(prefix[-1] + score)
        prefix_sq.append(prefix_sq[-1] + score * score)

    count = len(scores)
    infinity = float("inf")
    costs = [[infinity] * (count + 1) for _ in range(classes + 1)]
    previous = [[-1] * (count + 1) for _ in range(classes + 1)]
    costs[0][0] = 0.0

    for class_count in range(1, classes + 1):
        for right in range(class_count, count + 1):
            for left in range(class_count - 1, right):
                candidate = costs[class_count - 1][left] + _segment_cost(
                    prefix, prefix_sq, left, right
                )
                if candidate < costs[class_count][right]:
                    costs[class_count][right] = candidate
                    previous[class_count][right] = left

    boundaries = [count]
    right = count
    for class_count in range(classes, 0, -1):
        right = previous[class_count][right]
        boundaries.append(right)
    boundaries.reverse()
    return boundaries


def allocate_sites(rows: list[dict[str, Any]], early_stage_cap: int = 2) -> dict[str, Any]:
    """Apply natural-break selection and early-stage structural sparsification."""
    if early_stage_cap < 1:
        raise ValueError("early_stage_cap must be positive")
    ranked = sorted(rows, key=lambda row: (-float(row["score"]), str(row["module"])))
    if len(ranked) < 3:
        raise ValueError("at least three scored modules are required")

    boundaries = natural_breaks([float(row["score"]) for row in ranked], classes=3)
    initial_end = boundaries[2]
    initial = ranked[:initial_end]

    retained: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    for row in initial:
        module = str(row["module"])
        early_stage = next(
            (stage for stage in EARLY_STAGES if module.startswith(f"{stage}.block")),
            None,
        )
        if early_stage is None:
            retained.append(row)
            continue
        stage_count = sum(
            str(existing["module"]).startswith(f"{early_stage}.block")
            for existing in retained
        )
        if stage_count < early_stage_cap:
            retained.append(row)
        else:
            removed.append(row)

    return {
        "schema_version": 1,
        "selection_rule": {
            "natural_break_classes": 3,
            "retained_regimes": ["dominant", "moderate"],
            "early_residual_stages": list(EARLY_STAGES),
            "maximum_blocks_per_early_stage": early_stage_cap,
        },
        "natural_break_boundaries": boundaries,
        "initial_site_count": len(initial),
        "selected_site_count": len(retained),
        "selected_modules": [str(row["module"]) for row in retained],
        "removed_by_structural_sparsity": [
            {"module": str(row["module"]), "score": float(row["score"])}
            for row in removed
        ],
        "ranked_scores": [
            {"rank": index, "module": str(row["module"]), "score": float(row["score"])}
            for index, row in enumerate(ranked, start=1)
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--early-stage-cap", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError("input JSON must contain a rows array")
    result = allocate_sites(rows, early_stage_cap=args.early_stage_cap)
    result["source_analysis"] = str(args.input)
    result["source_task"] = payload.get("source_task")
    result["target_task"] = payload.get("target_task")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "target_task": result["target_task"],
        "natural_break_boundaries": result["natural_break_boundaries"],
        "initial_site_count": result["initial_site_count"],
        "selected_site_count": result["selected_site_count"],
        "selected_modules": result["selected_modules"],
    }, indent=2))


if __name__ == "__main__":
    main()
