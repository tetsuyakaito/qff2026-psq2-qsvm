# Qiskit Fall Fest 2026 — Phase 1 report (archive)

> **Historical context:** This is the team's early PS-Q2 hackathon experiment, not the final Phase 2 submission. The numerical tables below preserve the recorded Phase 1 outputs; they have not been rerun for this clarification. See [solution.ipynb](solution.ipynb) and [results.md](results.md) for Phase 2. All quantum calculations described here were classical simulations, not experiments on quantum hardware.

## 1. What we explored

We compared a four-qubit quantum kernel with classical SVMs using a small synthetic `make_moons` dataset expanded to four features. We also studied how coupling graphs and circuit layout affect transpiled gate counts and depth. This experiment used 100 samples and is separate from the organizer's high-dimensional Phase 2 dataset. It was a team hackathon learning project.

The modeled Phase 1 conditions were basis gates `rz`, `sx`, `x`, `cx`; one- and two-qubit depolarizing error probabilities 0.001 and 0.005 respectively; symmetric readout error 0.01 per qubit; optimization level 1; transpiler seed 42; and a nominal 4,096-shot sampling budget. [Processor A](processors/processor_A.json) uses a five-node branching tree (also tested with an extra ring edge). [Processor B](processors/processor_B.json) is a nine-node, 12-edge organizer-specified heavy-hex-inspired graph, not a standard heavy-hex lattice. Its modeled four-node subgraph is `[1, 2, 5, 6]`. The old report noted ambiguity in the description of A; this experiment used the branching-tree configuration, not an independently confirmed organizer interpretation.

## 2. Circuit routing

The recorded four-qubit `ZZFeatureMap` uses two repetitions. The logical feature-map CX counts are 12 for linear entanglement and 24 for full entanglement. The committed [routing CSV](results/tables/architecture_routing_comparison.csv) reports:

| Model | Entanglement | Logical CX | Depth | Transpiled CX | Estimated SWAP overhead | Total gates |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A (tree) | Linear | 12 | 23 | 12 | 0 | 50 |
| A (ring) | Linear | 12 | 23 | 12 | 0 | 50 |
| A (tree) | Full | 24 | 61 | 33 | 3 | 77 |
| A (ring) | Full | 24 | 55 | 40 | 5 | 84 |
| B | Linear | 12 | 23 | 12 | 0 | 50 |
| B | Full | 24 | 44 | 30 | 2 | 74 |

The full-entanglement depth was about 28% lower on B than on A (tree). Adding the ring edge to A reduced depth from 61 to 55 but increased transpiled CX from 33 to 40. These are circuit-specific transpilation results, not hardware performance measurements or universal topology advantages. In `src/routing.py`, the SWAP estimate is `max(0, (transpiled CX - logical CX) // 3)`. It is not an exact routing trace; a separate Sabre field records zero in all archived rows and can fall back to zero after an exception, so these rows cannot establish precise inserted SWAP counts. The zero estimated overhead for linear entanglement is compatible with a direct embedding, not evidence of noiseless execution.

## 3. Kernel estimates and mitigation

The ideal kernel is the squared state overlap `|<phi(x_i)|phi(x_j)>²`. It can be estimated by a compute–uncompute circuit. The default noisy implementation in `src/metrics.py`, however, simulates each feature-map density matrix, forms pairwise Hilbert–Schmidt overlaps `Tr(rho_i rho_j)`, then adds binomial shot sampling. It is an approximation, not a physical compute–uncompute measurement. The archived notebook compares it with a shot-based simulation only on a 5-by-5 Processor A subset (maximum difference 0.0327, mean 0.0100).

The [saved kernel metrics](results/tables/kernel_fidelity_metrics.csv) are:

| Model | Relative Frobenius error | Kernel-target alignment | Off-diagonal variance | Mean diagonal | Minimum eigenvalue |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ideal | 0.0000 | 0.1144 | 0.00752 | 1.0000 | +0.0118 |
| A noisy | 0.2575 | 0.1044 | 0.00366 | 0.7163 | +0.0106 |
| A mitigated | 0.1502 | 0.1043 | 0.00714 | 1.0000 | +0.0148 |
| B noisy | 0.2422 | 0.1056 | 0.00386 | 0.7329 | +0.0032 |
| B mitigated | 0.1388 | 0.1056 | 0.00719 | 1.0000 | +0.0044 |

The modeled noise reduced off-diagonal variance, an example of kernel concentration. Diagonal normalization and eigenvalue clipping brought this example closer to the ideal kernel in Frobenius distance (about 42% smaller relative error) and restored much of its variance. Kernel-target alignment did not materially improve. The observed minimum eigenvalues are positive, but the implementation subsequently clips individual entries; that operation does not guarantee a positive-semidefinite matrix in every case. The test block is normalized without the same eigenvalue projection, so this is exploratory mitigation, not a proof of general solver stability or removal of physical noise.

## 4. Recorded classification results

The archive uses five seeded 80/20 stratified splits (`42, 100, 2026, 7, 99`) of the same small synthetic dataset. The [saved classification CSV](results/tables/classification_metrics.csv) preserves the historical means and descriptive 95% t-interval half-widths:

| Model | Accuracy (mean ± half-width) | F1 (mean ± half-width) | ROC-AUC (mean ± half-width) |
| --- | ---: | ---: | ---: |
| QSVM ideal | 0.8000 ± 0.0982 | 0.7958 ± 0.0995 | 0.8460 ± 0.1212 |
| QSVM A noisy | 0.7800 ± 0.0942 | 0.7803 ± 0.0869 | 0.8380 ± 0.0914 |
| QSVM B noisy | 0.7700 ± 0.0833 | 0.7725 ± 0.0756 | 0.8360 ± 0.0948 |
| QSVM A mitigated | 0.8000 ± 0.1161 | 0.7973 ± 0.1075 | 0.8400 ± 0.1155 |
| QSVM B mitigated | 0.7900 ± 0.1194 | 0.7921 ± 0.1157 | 0.8460 ± 0.1074 |
| Classical RBF-SVM | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Classical polynomial SVM | 0.9700 ± 0.0340 | 0.9694 ± 0.0348 | 0.9780 ± 0.0544 |

The classical RBF baseline was stronger in this experiment. These repeated splits overlap, so the intervals are descriptive, not independent-test confidence intervals. The inputs were scaled on an earlier split before being recombined and split by seed; this does not satisfy split-specific preprocessing and can bias the estimates. The `n_circuits` field (3,160 per quantum training kernel) counts unique off-diagonal training pairs for 80 samples, not measured circuits, simulator executions, or a complete resource estimate. The archived decision-boundary figure generated by `run_all.py` uses classical RBF-SVC approximations under QSVM labels and must be read as an illustration, not a quantum decision-boundary measurement.

## 5. Processor D Ideology (archived proposal)

We proposed a six-node graph with a four-node complete computational core (`K4`) and two additional nodes; the graph is recorded in [processors/processor_D.json](processors/processor_D.json). All six pairs of the four-node core have a direct graph edge. This could avoid connectivity-induced routing for a four-qubit all-to-all interaction circuit under a compatible mapping; it does not guarantee a particular compiler output, circuit depth, or noise level. Each core node has degree 3 within the core and degree 4 in the full graph including the proposed ancillary nodes.

The original Phase 1 write-up projected depth 23 for D. No D entry appears in the archived routing table, no D classification result was recorded, and no physical hardware, coupler, crosstalk, or ancilla error-detection behavior was tested. We therefore treat the depth projection and hardware design as unverified ideas and do not claim elimination of depolarizing noise, preservation of hardware kernel variance, physical feasibility, hardware advantage, or scaling to 16 qubits. The actual Phase 2 six-qubit experiment and organizer benchmarks are documented separately in [results.md](results.md).

## 6. Archive navigation

- [main.ipynb](main.ipynb) — recorded Phase 1 notebook and outputs.
- [run_all.py](run_all.py), [src/](src/), [processors/](processors/) — archived Phase 1 implementation.
- [results/tables/](results/tables/) and [results/figures/](results/figures/) — reported Phase 1 artifacts.
- [audit_repo.py](audit_repo.py) — legacy submission-format checks, not a scientific verification or certification of acceptance.

Do not use the Phase 1 commands to reproduce the final submission. See the current [README](README.md) for Phase 2 reproduction instructions. The previous wording of this report remains available in Git history.

## 7. AI Disclosure and credits

This was a team hackathon project, substantially developed with AI-assisted coding (including Antigravity CLI and LLM coding agents, as recorded in the original disclosure). We tried to understand the methods and results during the project. The event specification informed the task and simulated conditions. The organizer's supplied Phase 2 data, tools and noise model are credited separately in the current README. Neither the archive nor the current project claims independent research or a hardware experiment.
