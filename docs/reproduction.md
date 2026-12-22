# Independent reproduction

The original submission was checked on 22 December 2026 in a fresh Linux clone at commit `ca0baff45f5d4873107321cb2086893b22190f3c`, using Python 3.12.16 and a new virtual environment installed from all 15 direct QML kit pins. The original submission and its recorded results were not changed.

## What was checked

- `python -m pip check`: no broken requirements.
- `python tools/validate_predictions.py q2 predictions_q2.csv`: passed the organizer's prediction-file format checks.
- `python benchmark/qff_qml_benchmark.py processor_d_config.json`: passed; the supplied Processor D simulated three-qubit QFT benchmark reproduced ideal fidelity 1.0, noisy fidelity 0.668377, circuit depths 6/18, 9 two-qubit gates and 0 routing SWAP overhead.
- `python -m unittest discover -s tests -v`: all 14 tests in the original commit passed (3.258 seconds). Six additional runtime and reproduction-comparison tests passed in the maintenance checkout, for 20 total.
- All six source code cells in `solution.ipynb` ran successfully in sequence in one fresh Python process (25.659 seconds, with OMP/OPENBLAS/MKL thread counts set to 2). Standard `nbconvert --execute` was attempted using both TCP and IPC transport, but this managed environment blocked kernel sockets. Therefore the computation was reproduced, not a successful Jupyter-kernel session.

## Reproduced training cross-validation scores

| Model | Balanced accuracy |
| --- | ---: |
| Ideal simulated quantum kernel | 0.729008424233226 |
| Noisy simulated quantum kernel | 0.7266320857123091 |
| Classical RBF-SVM | 0.7273635806841801 |

All three scores match the committed values exactly. `results/phase2/task_a_results.json`, `results/phase2/processor_d_benchmark.txt`, and `predictions_q2.csv` reproduced byte-for-byte. All other Q2 metric differences were 17 floating-point diagnostics (absolute difference below 9e-16) and the expected runtime variation (21.257 seconds measured for the model experiment versus the saved 14.781 seconds). The automated reproduction comparator passed on this pair of directories.

This confirms reproducibility of these simulator computations for the pinned direct package environment tested. The data are synthetic, the scores are cross-validation estimates on the labeled training set, and hidden test labels were not available. Neither the prediction validator nor reproduction establishes hidden-test accuracy, hardware performance, or quantum advantage.

## Reproduce locally

Use a fresh clone, Python 3.12, and the commands in the root README. The notebook writes results and predictions, so keep a separate untouched baseline clone if comparing results to the original. See `tools/check_reproduction.py` for the automated comparison.
