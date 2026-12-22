"""Regression checks for the independent-reproduction comparison."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from tools.check_reproduction import check


def write_artifacts(root: Path):
    phase2 = root / "results" / "phase2"
    phase2.mkdir(parents=True)
    (phase2 / "q2_metrics.json").write_text(json.dumps({
        "resource_cost": {"training_wall_time_seconds": 1.0},
        "model_selection": {"balanced_accuracy_cv": {"quantum_noisy": 0.726632}},
        "dataset": {"training_rows_used": 800, "test_labels_used": False},
    }), encoding="utf-8")
    (phase2 / "task_a_results.json").write_text(
        json.dumps({"shots": 8192, "noisy": {"fidelity": 0.880126953125}}),
        encoding="utf-8",
    )
    (phase2 / "processor_d_benchmark.txt").write_text(
        'Processor D design is valid. Official QFT-3 benchmark_results:\n'
        '{"qft3_fidelity_noisy": 0.668377, "qft3_swap_overhead": 0}\n',
        encoding="utf-8",
    )
    with (root / "predictions_q2.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["sample_id", "label"])
        writer.writerows((f"s{i}", "A" if i % 2 else "B") for i in range(200))


class ReproductionComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.expected = Path(self.temp.name) / "expected"
        self.actual = Path(self.temp.name) / "actual"
        for root in (self.expected, self.actual):
            write_artifacts(root)

    def test_identical_artifacts_and_tiny_numeric_variation_pass(self):
        path = self.actual / "results/phase2/q2_metrics.json"
        data = json.loads(path.read_text())
        data["resource_cost"]["training_wall_time_seconds"] = 7.4
        data["model_selection"]["balanced_accuracy_cv"]["quantum_noisy"] += 1e-8
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(check(self.expected, self.actual), [])

    def test_changed_metrics_and_prediction_fail(self):
        path = self.actual / "results/phase2/q2_metrics.json"
        data = json.loads(path.read_text())
        data["dataset"]["test_labels_used"] = True
        data["model_selection"]["balanced_accuracy_cv"]["quantum_noisy"] = 0.5
        path.write_text(json.dumps(data), encoding="utf-8")
        pred = self.actual / "predictions_q2.csv"
        pred.write_text(pred.read_text().replace("s0,B", "s0,A"), encoding="utf-8")
        result = "\n".join(check(self.expected, self.actual))
        self.assertIn("balanced_accuracy_cv.quantum_noisy", result)
        self.assertIn("dataset.test_labels_used", result)
        self.assertIn("prediction label(s) changed", result)

    def test_missing_generated_artifact_fails(self):
        (self.actual / "results/phase2/task_a_results.json").unlink()
        self.assertTrue(any("task_a_results.json" in error
                            for error in check(self.expected, self.actual)))


if __name__ == "__main__":
    unittest.main()
