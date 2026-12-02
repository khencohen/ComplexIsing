"""Planted-solution experiments.
Stages:
  select  : grid over (beta0, beta1) on instances 1-2 only -> frozen schedule
  frozen  : all 11 instances, NTRIALS trials: single selected schedule, per-instance tuned schedule
            (PAPER_K in ps_lib.py) and baseline (beta=0)
  sa      : simulated annealing with the same wall-clock per trial as GD
Results -> experiments/results/ps_*.json
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ps_lib as L

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'); os.makedirs(OUT, exist_ok=True)
NTRIALS = int(os.environ.get('NTRIALS', 6000))
EPOCHS = 2000; LR = 0.003
stages = sys.argv[1:] or ['select', 'frozen', 'sa']


def dump(name, obj):
    with open(os.path.join(OUT, name), 'w') as f:
        json.dump(obj, f, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


if 'select' in stages:
    grid0 = [-2.5, -2.0, -1.5, -1.0, -0.5]
    grid1 = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
    res = {}
    for idx in [0, 1]:
        J, h, N, egs = L.load_instance(idx)
        for b0 in grid0:
            for b1 in grid1:
                r = L.run_gd(J, h, 1000, EPOCHS, LR, b0, b1, seed=100 + idx)
                s = L.summarize(r['E_end'], egs, r['wall_per_trial'])
                res[f'{idx}|{b0}|{b1}'] = s
                log('select', idx, b0, b1, s['success'])
    dump('ps_select.json', res)
    # choose the schedule maximising the mean success probability over the two validation instances
    keys = {(float(k.split('|')[1]), float(k.split('|')[2])) for k in res}
    score = {k: np.mean([res[f'{i}|{k[0]}|{k[1]}']['p'] for i in [0, 1]]) for k in keys}
    best = max(score, key=score.get)
    dump('ps_frozen_schedule.json', dict(beta0=best[0], beta1=best[1], score=score[best],
                                         grid={f'{k[0]}|{k[1]}': v for k, v in score.items()}))
    log('FROZEN SCHEDULE', best, score[best])

if 'frozen' in stages:
    sch = json.load(open(os.path.join(OUT, 'ps_frozen_schedule.json')))
    res = {}
    for idx in range(11):
        J, h, N, egs = L.load_instance(idx)
        k0, k1 = L.PAPER_K[idx]
        for tag, (b0, b1) in {'frozen': (sch['beta0'], sch['beta1']), 'paper': (-k0, -k1), 'baseline': (0.0, 0.0)}.items():
            if tag == 'paper' and (k0, k1) == (0.0, 0.0):
                continue
            n = NTRIALS if N <= 500 else max(NTRIALS // 2, 1000)
            r = L.run_gd(J, h, n, EPOCHS, LR, b0, b1, seed=1000 + idx)
            s = L.summarize(r['E_end'], egs, r['wall_per_trial'])
            s.update(beta0=b0, beta1=b1, N=N, e_gs=egs, success_min=int((r['E_min'] == egs).sum()),
                     success_mid=int((r['E_mid'] == egs).sum()))
            res[f'{idx}|{tag}'] = s
            log('frozen', idx, N, tag, s)
            dump('ps_frozen.json', res)

if 'sa' in stages:
    gd = json.load(open(os.path.join(OUT, 'ps_frozen.json')))
    res = {}
    for idx in range(11):
        J, h, N, egs = L.load_instance(idx)
        t_gd = gd[f'{idx}|frozen']['t_trial']
        # calibrate sweeps so that SA wall-clock per replica matches GD wall-clock per trial
        n_rep = 1000
        probe = L.run_sa(J, h, n_rep, sweeps=50, seed=5)
        sweeps = max(20, int(50 * t_gd / probe['wall_per_trial']))
        r = L.run_sa(J, h, n_rep, sweeps=sweeps, seed=2000 + idx)
        s = L.summarize(r['E_end'], egs, r['wall_per_trial']); s.update(sweeps=sweeps, N=N, t_gd=t_gd,
                                                                      success_min=int((r['E_min'] == egs).sum()))
        res[str(idx)] = s
        log('sa', idx, N, s)
        dump('ps_sa.json', res)

log('DONE', stages)
