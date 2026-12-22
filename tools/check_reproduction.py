"""Compare a fresh notebook execution with the committed Phase 2 artifacts.

Usage: python tools/check_reproduction.py EXPECTED_ROOT FRESH_ROOT

Compare numerical results with tight tolerances, ignoring only runtime.
Predictions are compared by sample ID; this is not an accuracy calculation
because hidden test labels are unavailable.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

REL_TOL = 1e-6
ABS_TOL = 1e-6
IGNORED = ("resource_cost", "training_wall_time_seconds")
PHASE2 = Path("results/phase2")


def differences(expected, actual, path=()):
    label = ".".join(map(str, path)) or "<root>"
    if path == IGNORED:
        # Only timing can vary without invalidating a reproduced experiment.
        if (type(actual) not in (int, float) or not math.isfinite(actual)
                or actual < 0):
            yield f"{label}: invalid recorded runtime"
        return
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            yield f"{label}: expected object"
            return
        if expected.keys() != actual.keys():
            yield f"{label}: different keys ({expected.keys() ^ actual.keys()})"
        for key in expected.keys() & actual.keys():
            yield from differences(expected[key], actual[key], (*path, key))
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            yield f"{label}: differing list shape"
            return
        for index, (left, right) in enumerate(zip(expected, actual)):
            yield from differences(left, right, (*path, index))
    elif type(expected) is float:
        if (type(actual) not in (int, float) or not math.isfinite(actual)
                or not math.isclose(expected, actual, rel_tol=REL_TOL,
                                    abs_tol=ABS_TOL)):
            yield f"{label}: expected {expected!r}, got {actual!r}"
    elif type(expected) is not type(actual) or expected != actual:
        yield f"{label}: expected {expected!r}, got {actual!r}"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_qft(path):
    marker = "Official QFT-3 benchmark_results:"
    output = path.read_text(encoding="utf-8")
    if marker not in output:
        raise ValueError(f"Missing benchmark marker in {path.name}")
    payload, _ = json.JSONDecoder().raw_decode(output.split(marker, 1)[1].lstrip())
    return payload


def read_predictions(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["sample_id", "label"]:
            raise ValueError(f"Unexpected CSV columns in {path.name}")
        predictions = {}
        for row in reader:
            sample_id, label = row["sample_id"], row["label"]
            if len(row) != 2 or label not in {"A", "B"} or sample_id in predictions:
                raise ValueError(f"Invalid or repeated prediction in {path.name}")
            predictions[sample_id] = label
    if predictions.keys() != {f"s{i}" for i in range(200)}:
        raise ValueError(f"Expected exactly the official 200 IDs in {path.name}")
    return predictions


def check(expected, actual):
    errors = []
    for name in ("q2_metrics.json", "task_a_results.json"):
        try:
            mismatch = list(differences(read_json(expected / PHASE2 / name),
                                        read_json(actual / PHASE2 / name)))
            errors.extend(f"{name}: {error}" for error in mismatch)
        except (OSError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
    name = "processor_d_benchmark.txt"
    try:
        mismatch = list(differences(read_qft(expected / PHASE2 / name),
                                    read_qft(actual / PHASE2 / name)))
        errors.extend(f"{name}: {error}" for error in mismatch)
    except (OSError, ValueError) as exc:
        errors.append(f"{name}: {exc}")
    name = "predictions_q2.csv"
    try:
        baseline = read_predictions(expected / name)
        fresh = read_predictions(actual / name)
        changed = sorted(sample_id for sample_id in baseline if baseline[sample_id] != fresh[sample_id])
        if changed:
            errors.append(f"{name}: {len(changed)} prediction label(s) changed: {changed[:10]}")
    except (OSError, ValueError) as exc:
        errors.append(f"{name}: {exc}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expected_root", type=Path)
    parser.add_argument("fresh_root", type=Path)
    args = parser.parse_args()
    if args.expected_root.resolve() == args.fresh_root.resolve():
        parser.error("Compare two different directories; use a fresh scratch clone.")
    errors = check(args.expected_root, args.fresh_root)
    if errors:
        print("Reproduction does not match the saved artifacts:")
        for error in errors[:30]:
            print(f"- {error}")
        if len(errors) > 30:
            print(f"... plus {len(errors) - 30} additional differences")
        return 1
    print("Reproduction matches committed Phase 2 metrics, benchmarks and predictions "
          "within configured tolerance (runtime excluded).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
