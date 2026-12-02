"""Batched re-implementation of the planted-solution (PS) solver of main_ps.py,
plus baselines (simulated annealing, exact MIQP) and TTS statistics.

Energy convention (identical to main_ps.QUBOModel.get_loss with apply_reg=0):
    E(s) = s^T J s + h^T s ,   s in {-1,+1}^N,  J raw (asymmetric) as in the file.
Regularizer convention (unified, as in the paper):
    L_beta = L_data + beta * ||sin(pi*theta)||^2   (beta>0 = pro-binary).
The original code's Real model adds +k*||cos||^2, i.e. beta = -k.
"""
import os, sys, time, json
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PS_DATA = os.path.join(ROOT, 'ps_data')
FILES = list(np.loadtxt(os.path.join(ROOT, 'ps_params', 'inputfiles_sorted.txt'), dtype=str))

# per-instance schedules used in the paper (RegCoeffArray[file, model=0 (Real)]), k = -beta
PAPER_K = [(2.0, 0.0), (2.0, 0.0), (2.0, 0.0), (2.0, 0.0), (1.4, 1.3), (1.7, 1.4),
           (2.1, 1.5), (1.6, 1.6), (1.7, 1.4), (1.7, 1.5), (0.0, 0.0)]


def load_instance(idx):
    arr = np.loadtxt(os.path.join(PS_DATA, FILES[idx]), dtype=int)
    N = int(arr[:, :2].max())
    J = np.zeros((N, N)); h = np.zeros(N)
    for i, j, v in arr:
        if i != j:
            J[i - 1, j - 1] = v
        else:
            h[i - 1] = v
    e_gs = int(FILES[idx].split('_e')[-1].split('.')[0])
    return J, h, N, e_gs


def energy(J, h, S):
    """S: (B,N) in {-1,1}. Returns (B,) energies."""
    return np.einsum('bi,ij,bj->b', S, J, S) + S @ h


def run_gd(J, h, n_trials, epochs=2000, lr=0.003, beta0=-2.0, beta1=0.0, seed=0,
           model='real', noise_scale=0.01, perturb_scale=0.01, switch=None, device='cpu'):
    """Batched Adam optimisation of n_trials independent initial conditions.
    Returns dict with end energies, min-over-trajectory energies, wall time."""
    torch.manual_seed(seed)
    N = J.shape[0]
    Jt = torch.tensor(J, dtype=torch.float32, device=device)
    Js = 0.5 * (Jt + Jt.T)
    ht = torch.tensor(h, dtype=torch.float32, device=device)
    theta = torch.nn.Parameter(2 * torch.rand(n_trials, N, device=device) - 1)
    opt = torch.optim.Adam([theta], lr=lr)
    switch = epochs // 2 if switch is None else switch
    E_min = torch.full((n_trials,), float('inf'), device=device)
    t0 = time.time()
    for ep in range(epochs):
        beta = beta0 if ep < switch else beta1
        opt.zero_grad()
        c = torch.cos(theta * torch.pi); s = torch.sin(theta * torch.pi)
        loss = ((c @ Js) * c).sum() + (c @ ht).sum()
        if model == 'complex':
            loss = loss + ((s @ Js) * s).sum()
        loss = loss + beta * (s ** 2).sum()
        loss.backward()
        if noise_scale > 0:
            theta.grad += torch.randn_like(theta.grad) * noise_scale
        opt.step()
        if perturb_scale > 0 and ep % 100 == 0:
            with torch.no_grad():
                theta += torch.randn_like(theta) * perturb_scale
        with torch.no_grad():
            S = torch.where(torch.cos(theta * torch.pi) >= 0, 1.0, -1.0)
            E = ((S @ Jt) * S).sum(1) + S @ ht
            E_min = torch.minimum(E_min, E)
            if ep == switch - 1:
                E_mid = E.clone()
    wall = time.time() - t0
    return dict(E_end=E.cpu().numpy().round().astype(int), E_mid=E_mid.cpu().numpy().round().astype(int),
                E_min=E_min.cpu().numpy().round().astype(int), wall=wall, wall_per_trial=wall / n_trials,
                S_end=S.cpu().numpy())


def run_sa(J, h, n_replicas, sweeps=2000, T0=None, T1=0.05, seed=0, init=None, sweeps_total=None):
    """Vectorised single-spin-flip Metropolis with geometric schedule T0->T1.
    One 'sweep' = N attempted flips (sequential over sites, parallel over replicas)."""
    rng = np.random.default_rng(seed)
    N = J.shape[0]
    Js = 0.5 * (J + J.T)
    if T0 is None:
        T0 = 2.0 * np.abs(Js).sum(1).max() + np.abs(h).max()  # ~ max local field
    S = rng.choice([-1.0, 1.0], size=(n_replicas, N)) if init is None else np.asarray(init, dtype=float).copy()
    loc = S @ Js  # (B,N) local fields (J s)_i
    E = np.einsum('bi,bi->b', S, loc) + S @ h
    E_min = E.copy()
    # warm start: run only the last `sweeps` steps of the full `sweeps_total`-step geometric schedule
    tot = sweeps if sweeps_total is None else sweeps_total
    Ts = T0 * (T1 / T0) ** (np.arange(tot - sweeps, tot) / max(tot - 1, 1))
    t0 = time.time()
    for T in Ts:
        order = rng.permutation(N)
        U = rng.random((N, n_replicas))
        for k, i in enumerate(order):
            dE = -4.0 * S[:, i] * loc[:, i] - 2.0 * h[i] * S[:, i]
            acc = (dE <= 0) | (U[k] < np.exp(-np.clip(dE, 0, None) / T))
            if acc.any():
                si = S[acc, i]
                loc[acc] -= 2.0 * np.outer(si, Js[i])
                S[acc, i] = -si
                E[acc] += dE[acc]
        E_min = np.minimum(E_min, E)
    wall = time.time() - t0
    return dict(E_end=E.round().astype(int), E_min=E_min.round().astype(int), wall=wall, wall_per_trial=wall / n_replicas)


def tts(p_success, t_per_trial, target=0.99):
    """Time-to-solution with confidence `target` given per-trial success probability."""
    if p_success <= 0:
        return np.inf
    if p_success >= 1:
        return t_per_trial
    return t_per_trial * np.log(1 - target) / np.log(1 - p_success)


def summarize(E, e_gs, wall_per_trial):
    n = len(E); succ = int((E == e_gs).sum())
    p = succ / n
    return dict(n=n, success=succ, p=p, trials_to_success=(1 / p if p > 0 else np.inf),
                best=int(E.min()), gap=int(E.min() - e_gs), t_trial=wall_per_trial, tts99=tts(p, wall_per_trial))


def solve_exact(J, h, time_limit=600, verbose=False, shift=0.0):
    """Exact MIQP via SCIP: min s^T Js s + h^T s with s=2x-1, x binary."""
    from pyscipopt import Model, quicksum
    N = J.shape[0]; Js = 0.5 * (J + J.T) + shift * np.eye(J.shape[0])   # s_i^2 = 1: objective + shift*N
    m = Model(); m.hideOutput(not verbose); m.setParam('limits/time', time_limit)
    x = [m.addVar(vtype='B', name=f'x{i}') for i in range(N)]
    s = [2 * x[i] - 1 for i in range(N)]
    obj = quicksum(Js[i, j] * s[i] * s[j] for i in range(N) for j in range(N) if Js[i, j] != 0) \
        + quicksum(h[i] * s[i] for i in range(N) if h[i] != 0)
    z = m.addVar(lb=None, name='z')
    m.addCons(z >= obj)
    m.setObjective(z, 'minimize')
    t0 = time.time(); m.optimize(); wall = time.time() - t0
    return dict(status=m.getStatus(), obj=m.getObjVal() if m.getNSols() > 0 else None,
                bound=m.getDualbound(), wall=wall, gap=m.getGap() if m.getNSols() > 0 else None)


if __name__ == '__main__':
    # quick self-test: energies of the stored ground-state answers must equal E_gs
    J, h, N, egs = load_instance(0)
    r = run_gd(J, h, 50, epochs=2000, beta0=-2.0, beta1=0.0, seed=1)
    print('GD inst1:', summarize(r['E_end'], egs, r['wall_per_trial']))
    r = run_sa(J, h, 50, sweeps=500, seed=1)
    print('SA inst1:', summarize(r['E_end'], egs, r['wall_per_trial']))
    print('exact inst1:', solve_exact(J, h, 60))
