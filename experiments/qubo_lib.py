"""Batched re-implementation of the QUBO / sparse-coding solver of qubo_network_def.ComplexNet
(nbits=1), plus baselines. Dynamics identical to the original (Adam, element-wise), batched over
experiments (different A) and initial conditions.

Loss (per trial), unified convention of the paper, s = cos(pi*theta), q = sin(pi*theta):
  Real      : || A (s+1) - 2b ||^2                 + beta ||q||^2   (+ lambda * sum |s+1|)
  Complex   : || A (s+1) - 2b ||^2 + || A q ||^2   + beta ||q||^2   (+ lambda * sum |e^{i pi theta}+1|)
  Sphere/Quat: data on first coordinate u1, || A u_i ||^2 for i>=2, + beta * sum_{i>=2} ||u_i||^2
Original code uses -beta||s||^2 for Real (same up to a constant) and the same forms otherwise.
"""
import os, time
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def normalize_matrix_det(A):
    M, N = A.shape
    AA = A @ A.T if M < N else A.T @ A
    d = np.linalg.det(AA)
    while np.isinf(d):
        A = A / 1.0001; AA = A @ A.T if M < N else A.T @ A; d = np.linalg.det(AA)
    return A / d ** (0.5 / min(M, N))


def gen_problem(N, M, C, sigma, rng):
    A = normalize_matrix_det(rng.standard_normal((M, N)))
    m = np.zeros(N); m[rng.permutation(N)[:C]] = 1
    e = sigma * rng.standard_normal(M)
    return A, m, A @ m + e


def gen_batch(E, N, M, C, sigma, seed):
    rng = np.random.default_rng(seed)
    As, ms, bs = zip(*[gen_problem(N, M, C, sigma, rng) for _ in range(E)])
    return np.stack(As), np.stack(ms), np.stack(bs)


def gen_low_coherence(M, N, rng, iters=1000, lr=1.0):
    """Low-coherence matrix of the sparse-coding benchmark of Romano et al. (Quantum Machine Intelligence 6, 4 (2024),
    code at github.com/yromano/quantum_sparse_coding): Gaussian matrix with unit-norm columns, then `iters` steps of
    gradient descent on mean((A^T A - I)^2) with step `lr`, re-normalizing the columns after every step."""
    A = rng.standard_normal((M, N)); A /= np.linalg.norm(A, axis=0, keepdims=True)
    for _ in range(iters):
        G = A.T @ A - np.eye(N)
        A = A - lr * (4.0 / N ** 2) * (A @ G)
        A /= np.linalg.norm(A, axis=0, keepdims=True)
    return A


def gen_batch_sc(E, N, M, C, sigma, seed):
    """Sparse-coding instances of Fig. 3: low-coherence matrix with unit-norm columns, C-sparse binary m, b = A m + e."""
    rng = np.random.default_rng(seed)
    As, ms, bs = [], [], []
    for _ in range(E):
        A = gen_low_coherence(M, N, rng)
        m = np.zeros(N); m[rng.permutation(N)[:C]] = 1
        As.append(A); ms.append(m); bs.append(A @ m + sigma * rng.standard_normal(M))
    return np.stack(As), np.stack(ms), np.stack(bs)


def snr_db(A, m, sigma):
    """dimensionless SNR = ||A m||^2 / (M sigma^2), in dB (averaged over the batch)."""
    sig = np.einsum('emn,en->em', A, m)
    p = (sig ** 2).sum(1) / A.shape[1]
    return 10 * np.log10(p.mean() / sigma ** 2) if sigma > 0 else np.inf


def _coords(theta, model):
    """theta: (E,B,N,d). returns list of coordinate tensors [u1,...,ud'] with u1 the binary one."""
    t = theta * torch.pi
    if model == 'real':
        return [torch.cos(t[..., 0])], torch.sin(t[..., 0])
    if model == 'complex':
        return [torch.cos(t[..., 0]), torch.sin(t[..., 0])], torch.sin(t[..., 0])
    if model == 'sphere':
        X = torch.sin(t[..., 0]) * torch.cos(t[..., 1]); Y = torch.sin(t[..., 0]) * torch.sin(t[..., 1]); Z = torch.cos(t[..., 0])
        return [X, Y, Z], None
    if model == 'quat':
        c0, c1 = torch.cos(t[..., 0]), torch.cos(t[..., 1])
        X = c0 * c1 * torch.cos(t[..., 2]); Y = c0 * c1 * torch.sin(t[..., 2]); Z = c0 * torch.sin(t[..., 1]); W = torch.sin(t[..., 0])
        return [X, Y, Z, W], None
    raise ValueError(model)


DOF = dict(real=1, complex=1, sphere=2, quat=3)


def run_gd(A, m, b, n_ic, model='real', epochs=10000, lr=0.001, beta0=0.0, beta1=1.0, switch=None,
           lam=0.0, seed=0, checkpoints=(), init=None):
    """A:(E,M,N) m:(E,N) b:(E,M). Returns per (E,B): errors, nonzeros, rounded data loss at end, and
    at checkpoints; wall time."""
    torch.manual_seed(seed)
    E, M, N = A.shape
    At = torch.tensor(A, dtype=torch.float32); bt = torch.tensor(b, dtype=torch.float32)
    mt = torch.tensor(2 * m - 1, dtype=torch.float32)
    d = DOF[model]
    if init is None:
        theta = torch.nn.Parameter(2 * torch.rand(E, n_ic, N, d) - 1)
    else:
        theta = torch.nn.Parameter(torch.tensor(init[..., :d], dtype=torch.float32).clone())
    opt = torch.optim.Adam([theta], lr=lr)
    switch = epochs // 2 if switch is None else switch
    ck = {}
    t0 = time.time()

    def rounded_stats():
        with torch.no_grad():
            u, _ = _coords(theta, model)
            S = torch.where(u[0] >= 0, 1.0, -1.0)                      # (E,B,N)
            r = torch.einsum('emn,ebn->ebm', At, (S + 1)) - 2 * bt[:, None, :]
            L0 = (r ** 2).sum(-1)                                        # rounded data loss ||A(s+1)-2b||^2
            err = (S != mt[:, None, :]).sum(-1)
            nz = (S > 0).sum(-1)
        return err.numpy(), nz.numpy(), L0.numpy()

    for ep in range(epochs):
        beta = beta0 if ep < switch else beta1
        opt.zero_grad()
        u, q = _coords(theta, model)
        r = torch.einsum('emn,ebn->ebm', At, (u[0] + 1)) - 2 * bt[:, None, :]
        loss = (r ** 2).sum()
        for ui in u[1:]:
            loss = loss + (torch.einsum('emn,ebn->ebm', At, ui) ** 2).sum()
        if beta != 0:
            if model in ('real', 'complex'):
                loss = loss + beta * (q ** 2).sum()
            else:
                loss = loss + beta * sum((ui ** 2).sum() for ui in u[1:])
        if np.any(lam != 0):
            lam_t = torch.tensor(np.broadcast_to(np.asarray(lam, dtype=np.float32), (E,)).copy()).view(E, 1, 1)
            if model == 'real':
                loss = loss + (lam_t * (u[0] + 1).abs()).sum()
            elif model == 'complex':
                loss = loss + (lam_t * torch.sqrt((u[0] + 1) ** 2 + u[1] ** 2 + 1e-12)).sum()
            else:
                loss = loss + (lam_t * torch.sqrt((u[0] + 1) ** 2 + sum(ui ** 2 for ui in u[1:]) + 1e-12)).sum()
        loss.backward()
        opt.step()
        if (ep + 1) in checkpoints:
            ck[ep + 1] = rounded_stats() + (time.time() - t0,)
    err, nz, L0 = rounded_stats()
    with torch.no_grad():
        u0 = _coords(theta, model)[0][0].numpy().copy()
    return dict(err=err, nz=nz, L0=L0, wall=time.time() - t0, ck=ck, u0=u0)


def select_best(err, nz, L0, C=None):
    """Algorithm 1 selection: among ICs with the right cardinality (if C given) take min rounded loss."""
    L = L0.copy()
    if C is not None:
        L[nz != C] = np.inf
    idx = L.argmin(1)                                                  # (E,)
    out = err[np.arange(len(idx)), idx].astype(float)
    if C is not None:                                                  # no valid IC -> mean error (as original)
        none = ~np.isfinite(L.min(1)); out[none] = err[none].mean(1)
    return out


def run_sa_qubo(A, b, m, n_rep, sweeps, T0=None, T1=0.02, seed=0, C=None, init=None, sweeps_total=None):
    """Metropolis on E(x)=||A x - b||^2, x in {0,1}^N. If C is given, cardinality-preserving swap moves.
    A:(M,N) single instance; vectorised over replicas. Returns errors (B,) vs m and wall."""
    rng = np.random.default_rng(seed)
    M, N = A.shape
    G = A.T @ A; g = A.T @ b
    if init is not None:
        X = np.asarray(init, dtype=float).copy()
    elif C is None:
        X = rng.integers(0, 2, size=(n_rep, N)).astype(float)
    else:
        X = np.zeros((n_rep, N));
        for r in range(n_rep): X[r, rng.permutation(N)[:C]] = 1
    GX = X @ G                                                          # (B,N)
    if T0 is None:
        T0 = np.abs(np.diag(G)).max() + 2 * np.abs(g).max()
    tot = sweeps if sweeps_total is None else sweeps_total
    Ts = T0 * (T1 / T0) ** (np.arange(tot - sweeps, tot) / max(tot - 1, 1))
    t0 = time.time()
    for T in Ts:
        if C is None:
            for i in rng.permutation(N):
                dx = 1 - 2 * X[:, i]
                dE = dx * (2 * GX[:, i] - 2 * g[i]) + G[i, i]
                acc = (dE <= 0) | (rng.random(n_rep) < np.exp(-np.clip(dE, 0, None) / T))
                if acc.any():
                    GX[acc] += np.outer(dx[acc], G[i]); X[acc, i] += dx[acc]
        else:
            for _ in range(N):
                # pick one occupied and one empty index per replica
                ones = X.argsort(1)[:, ::-1]; i = ones[np.arange(n_rep), rng.integers(0, C, n_rep)]
                zeros = X.argsort(1); j = zeros[np.arange(n_rep), rng.integers(0, N - C, n_rep)]
                r_ = np.arange(n_rep)
                dE = (-2 * GX[r_, i] + G[i, i] + 2 * g[i]) + (2 * GX[r_, j] + G[j, j] - 2 * g[j]) - 2 * G[i, j]
                acc = (dE <= 0) | (rng.random(n_rep) < np.exp(-np.clip(dE, 0, None) / T))
                ia, ja = i[acc], j[acc]
                GX[acc] += -G[ia] + G[ja]; X[acc, ia] = 0; X[acc, ja] = 1
    wall = time.time() - t0
    L = ((X @ A.T - b) ** 2).sum(1)
    best = L.argmin()
    return dict(err=(X != m).sum(1), L=L, err_best=int((X[best] != m).sum()), wall=wall)


def solve_exact(A, b, C=None, time_limit=300, shift=0.0):
    """MIQP min ||Ax-b||^2 over x binary (optionally sum x = C) via SCIP."""
    from pyscipopt import Model, quicksum
    M, N = A.shape; G = A.T @ A - shift * np.eye(A.shape[1]); g = A.T @ b - 0.5 * shift * np.ones(A.shape[1])   # x_i^2 = x_i
    mdl = Model(); mdl.hideOutput(); mdl.setParam('limits/time', time_limit)
    x = [mdl.addVar(vtype='B', name=f'x{i}') for i in range(N)]
    obj = quicksum(G[i, j] * x[i] * x[j] for i in range(N) for j in range(N)) - 2 * quicksum(g[i] * x[i] for i in range(N))
    z = mdl.addVar(lb=None); mdl.addCons(z >= obj); mdl.setObjective(z, 'minimize')
    if C is not None:
        mdl.addCons(quicksum(x) == C)
    t0 = time.time(); mdl.optimize(); wall = time.time() - t0
    xs = np.array([mdl.getVal(v) for v in x]).round() if mdl.getNSols() > 0 else None
    return dict(status=mdl.getStatus(), x=xs, wall=wall, gap=mdl.getGap() if mdl.getNSols() > 0 else None)
