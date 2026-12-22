# Qiskit Fall Fest 2026: Quantum Machine Learning

This is a team hackathon project I worked on during my first year. We relied heavily on AI-assisted coding and tried to understand the methods and results as we built and tested the project.

My contributions included refining the quantum-kernel experiment, improving tests and reproducibility, and visualizing the results.

## What we explored

For the QML track (PS-Q2), we compared a simulated quantum kernel with a regular support vector machine (SVM) on a synthetic dataset provided by the organizers. The dataset has 800 labeled samples, 200 unlabeled test samples, and 50 features.

We used PCA to reduce the quantum model's inputs to six features and ran the event's provided Bell-state and three-qubit quantum Fourier transform benchmarks.

## Results

| Model | Mean balanced accuracy |
| --- | ---: |
| Ideal simulated quantum kernel | 72.90% |
| Noisy simulated quantum kernel | 72.66% |
| Classical RBF-SVM | 72.74% |

These are five-fold cross-validation results on the training data, not hidden-test scores. The classical model used all 50 features, while the quantum model used six PCA components. Settings were selected using the same folds, so the comparison is exploratory.

The scores were similar. We did not demonstrate a quantum advantage, and all quantum experiments were simulated rather than run on real quantum hardware.

## Run it locally

Use Python 3.12 in a fresh clone (Linux/WSL), from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r qml-requirements.txt
python -m nbconvert --to notebook --execute solution.ipynb --output solution-rerun.ipynb --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=1200
```

The notebook regenerates benchmark results and the prediction CSV, and checks the predictions with the organizer's file-format validator. This does not establish hidden-test accuracy.

A fresh Python 3.12 reproduction independently ran all six Phase 2 source cells and reproduced the three reported balanced-accuracy scores exactly. The predictions, Bell-state results and QFT benchmark were byte-identical. See [reproduction evidence](docs/reproduction.md) for the method, checks and Jupyter environment limitation.

## Project files

- [solution.ipynb](solution.ipynb) — Phase 2 notebook
- [q2_solution.py](q2_solution.py) — model implementation
- [results.md](results.md) — detailed experiments, results and limitations
- [Visual results dashboard (HTML source)](index.html)
- [Saved metrics](results/phase2/q2_metrics.json) and [predictions](predictions_q2.csv)

The dataset, noise model and benchmark tools are from the event's QML Track v3 kit. See the [official event](https://events.srmap.edu.in/event/qiskit-fall-fest-2026/), [hackathon instructions](https://github.com/qiskitfallfest-srmap/QisKit-Fall-Fest-2026/blob/main/HACKATHON_README.md) and [organizer terms](https://www.qffsrmap2026.com/terms). Organizer-supplied materials are distinct from the team's implementation; this repository does not grant a blanket license over them.

Post-hackathon documentation and reproducibility checks were AI-assisted maintenance, not part of the original competition submission.

Older Phase 1 files, including `main.ipynb`, `run_all.py`, `audit_repo.py` and `report.md`, are retained as historical hackathon material, not current experimental evidence. Use `solution.ipynb` and `processor_d_config.json` for Phase 2.
