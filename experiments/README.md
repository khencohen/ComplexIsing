# Experiments of the paper: selection protocol and reference solvers

Batched re-implementation of the solvers in `main_qubo.py` and `main_ps.py`, used for the tables and
figures of the paper that follow the validation/test protocol. The dynamics are the same as in the
original scripts (Adam on the phases, same losses). Trials are batched, so the runs are fast.

Run every script from the repository root. Results are written to `experiments/results/` and figures
to `experiments/figures/`. The JSON files in `experiments/results/` are the data of record of the paper.

| Paper item | Command | Result files |
|---|---|---|
| Table 1 (planted solutions): baseline, per-instance schedules, and the single schedule selected on instances 1 and 2 | `python experiments/run_ps.py select frozen` | `ps_select.json`, `ps_frozen_schedule.json`, `ps_frozen.json` |
| Simulated annealing and SCIP on the planted instances (Section 4.3) | `python experiments/run_ps.py sa`, `python experiments/run_scip.py` | `ps_sa.json`, `ps_scip.json` |
| Fig. 2 and Table D.2 (QUBO 160x160) | `python experiments/run_qubo.py qsel qtest qsa qexact`, then `python experiments/make_fig_qubo.py` | `qubo_select.json`, `qubo_frozen_schedule.json`, `qubo_test.json`, `qubo_sa.json`, `qubo_exact.json` |
| Table D.3 (sparse coding 80x160 and 8x16) | `python experiments/run_qubo.py sc` | `sc_test.json` |
| Basin condition of Proposition 1 (Appendix D.1) | `python experiments/check_basin.py` | printed |
| Histograms of the planted-solution runs (appendix) | `python experiments/run_ps_hist.py`, then `python experiments/make_fig_ps_hist.py` | `ps_hist.json` |

## Conventions

- Loss: `L = ||A cos(theta) - b||^2 + ||A sin(theta)||^2 + beta ||sin(theta)||^2` (complex), without the
  second term for the real parametrization. A positive `beta` pushes the phases to 0 or pi. The planted-solution
  runs use `beta <= 0`: the per-instance schedules are `PAPER_K` in `ps_lib.py` (with the sign convention
  `beta = -k`), and the single schedule is `(-1.5, -1.5)`.
- Instances: `qubo_lib.gen_batch` generates `A` with `det(A A^T) = 1`, a planted binary vector of the given
  cardinality and Gaussian noise of standard deviation `sigma`. Validation and test instances use different seeds.
  The sparse-coding instances come from `qubo_lib.gen_batch_sc`, which draws a low-coherence matrix with unit-norm
  columns as in the benchmark of Romano et al. (github.com/yromano/quantum_sparse_coding).
- Selection: the reported trial is the one with the lowest rounded data loss among the trials of an instance
  (with the right cardinality for sparse coding).
- Simulated annealing: single-spin-flip Metropolis with a geometric temperature schedule, the number of sweeps set so
  that the wall-clock per replica equals the wall-clock per trial of the relaxation on the same machine. Timings in
  the JSON files are those of the machine used for the paper (Apple M1 Pro).
- SCIP is called through `pyscipopt` (SCIP 10.0), with the time limits given in the paper.
- Fig. 3 (sparse coding against OMP and LASSO) was produced with the benchmark code of Romano et al.
  (github.com/yromano/quantum_sparse_coding), with our solvers added to it. Table D.3 uses the same instance
  generator.

## Requirements

`numpy`, `torch`, `matplotlib`, and `pyscipopt` for the SCIP runs only.
