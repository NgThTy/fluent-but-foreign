#!/usr/bin/env python3
"""Summarize the published diagnostic CSVs using only Python's standard library."""

import csv
import json
import math
from pathlib import Path


def read_csv(name):
    with (Path(__file__).resolve().parent / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def mean(values):
    return math.fsum(values) / len(values)


def pearson(x, y):
    dx = [v - mean(x) for v in x]
    dy = [v - mean(y) for v in y]
    return math.fsum(a * b for a, b in zip(dx, dy)) / math.sqrt(
        math.fsum(v * v for v in dx) * math.fsum(v * v for v in dy)
    )


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for i in order[start:end]:
            result[i] = (start + 1 + end) / 2
        start = end
    return result


def linear_fit(x, y):
    xm, ym = mean(x), mean(y)
    slope = math.fsum((a - xm) * (b - ym) for a, b in zip(x, y)) / math.fsum(
        (a - xm) ** 2 for a in x
    )
    intercept = ym - slope * xm
    residual = math.fsum((b - intercept - slope * a) ** 2 for a, b in zip(x, y))
    total = math.fsum((b - ym) ** 2 for b in y)
    return {"points_per_doubling": slope, "intercept": intercept, "r_squared": 1 - residual / total}


def main():
    diagnostics = read_csv("diagnostic_checks.csv")
    provenance = read_csv("provenance_checks.csv")
    scaling = read_csv("scaling_qwen3.csv")
    if len(diagnostics) != 40 or len(provenance) != 14 or len(scaling) != 6:
        raise ValueError("Unexpected published CSV row counts")
    keys = [(r["scope"], r["model"], r["subset"]) for r in diagnostics]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate diagnostic rows")
    for row in diagnostics:
        expected_n = 4357 if row["subset"] == "full" else 3457
        if int(row["n"]) != expected_n:
            raise ValueError("Unexpected evaluation support")
        gap = float(row["acc_ca"]) - float(row["acc_cs_pooled"])
        if not math.isclose(gap, float(row["delta_cs"]), abs_tol=1e-10):
            raise ValueError("Inconsistent cultural gap")
    report = {"original14": {}, "dense_scaling_fits": {}}
    for subset in ["full", "exclude_MMLU_ProX"]:
        rows = [r for r in diagnostics if r["scope"] == "original14" and r["subset"] == subset]
        x = [float(r["overall_acc"]) for r in rows]
        y = [float(r["delta_cs"]) for r in rows]
        report["original14"][subset] = {
            "n_models": len(rows),
            "spearman_rho": pearson(ranks(x), ranks(y)),
            "pearson_r": pearson(x, y),
        }
    sizes = {r["model"]: float(r["params_b"]) for r in scaling if r["architecture"] == "dense"}
    rows = sorted(
        (r for r in diagnostics if r["scope"] == "qwen3_base_scaling"
         and r["subset"] == "full" and r["model"] in sizes),
        key=lambda r: sizes[r["model"]],
    )
    x = [math.log2(sizes[r["model"]]) for r in rows]
    for metric in ["overall_acc", "acc_ca", "acc_cs_pooled"]:
        report["dense_scaling_fits"][metric] = linear_fit(x, [float(r[metric]) for r in rows])
    for row in provenance:
        if (int(row["n_nat"]), int(row["n_tra"])) != (117, 992):
            raise ValueError("Unexpected fixed-stratum support")
        lo, gap, hi = (float(row[k]) for k in ["ci95_lower", "gap_points", "ci95_upper"])
        if not 0 < lo < gap < hi or not math.isclose(gap - lo, hi - gap, abs_tol=1e-10):
            raise ValueError("Inconsistent fixed-stratum interval")
    report["fixed_stratum"] = {
        "n_models": len(provenance), "n_nat": 117, "n_tra": 992,
        "min_gap_points": min(float(r["gap_points"]) for r in provenance),
        "max_gap_points": max(float(r["gap_points"]) for r in provenance),
        "all_lower_95_endpoints_positive": True,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
