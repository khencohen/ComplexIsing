"""Condition of Proposition 1 at the planted configuration of the QUBO 160x160 test instances
(Appendix D.1): r = sigma_max * ||A s* - b|| < sqrt(N) sigma_min^2 / 4, with ||A s* - b|| = 2 sigma sqrt(N)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import qubo_lib as Q

N = 160
for sg in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
    A, m, b = Q.gen_batch(10, N, N, 80, sg, 4444 + int(sg * 100))
    sv = np.linalg.svd(A, compute_uv=False); smin, smax = sv[:, -1].mean(), sv[:, 0].mean()
    r = smax * 2 * sg * np.sqrt(N); bound = np.sqrt(N) * smin ** 2 / 4
    print(f"sigma={sg:.2f}  sigma_min={smin:.2e}  sigma_max={smax:.2f}  r={r:.3g}  bound={bound:.3g}  r/bound={r / bound:.3g}  holds={r < bound}")
