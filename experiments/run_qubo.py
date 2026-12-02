"""QUBO and sparse-coding experiments.
Stages:
  qsel   : QUBO 160x160: schedule selection on validation instances (seed V) -> frozen per model
  qtest  : QUBO 160x160: frozen schedule + baseline on 50 fresh test instances, 8 noise levels
           (also gives the ablation: real/complex x {beta=0, beta=(0,1)})
  qsa    : SA on the same test instances at matched wall-clock per trial
  qexact : SCIP MIQP on a subset of test instances (time limit)
  sc     : sparse coding 8x16/C=6 and 80x160/C=30: adaptive-lambda solver (sequential ICs) and
           fixed-lambda variant; SA with cardinality-preserving moves; exact for the small case
Results -> experiments/results/qubo_*.json / sc_*.json
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import qubo_lib as Q

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'); os.makedirs(OUT, exist_ok=True)
stages = sys.argv[1:] or ['qsel', 'qtest', 'qsa', 'qexact', 'sc']
MODELS = ['real', 'complex', 'sphere', 'quat']
NOISE = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
EPOCHS, LR, NIC = 10000, 0.001, 20
SEED_VAL, SEED_TEST = 777, 4444
N_VAL, N_TEST = int(os.environ.get('N_VAL', 10)), int(os.environ.get('N_TEST', 50))


def dump(name, obj):
    with open(os.path.join(OUT, name), 'w') as f:
        json.dump(obj, f, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else
                  (o.tolist() if isinstance(o, np.ndarray) else str(o)))


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def stats(r, C=None):
    best = Q.select_best(r['err'], r['nz'], r['L0'], C)
    return dict(mean_err_bestof=float(best.mean()), sem_bestof=float(best.std(ddof=1) / np.sqrt(len(best))) if len(best) > 1 else 0.0,
                mean_err_single=float(r['err'][:, 0].mean()), mean_err_all=float(r['err'].mean()),
                wall=r['wall'], t_trial=r['wall'] / r['err'].size)


if 'qsel' in stages:
    grid = [(0, 0), (0, 0.5), (0, 1), (0, 2), (0.5, 1), (1, 1), (2, 2), (1, 0)]
    res = {}
    for sig in [0.25, 0.30, 0.35]:
        A, m, b = Q.gen_batch(N_VAL, 160, 160, 80, sig, SEED_VAL + int(sig * 100))
        for model in MODELS:
            for b0, b1 in grid:
                r = Q.run_gd(A, m, b, NIC, model, EPOCHS, LR, b0, b1, seed=1)
                res[f'{model}|{b0}|{b1}|{sig}'] = stats(r)
                log('qsel', model, (b0, b1), sig, res[f'{model}|{b0}|{b1}|{sig}']['mean_err_bestof'])
                dump('qubo_select.json', res)
    frozen = {}
    for model in MODELS:
        score = {g: np.mean([res[f'{model}|{g[0]}|{g[1]}|{s}']['mean_err_bestof'] for s in [0.25, 0.30, 0.35]]) for g in grid}
        best = min(score, key=score.get)
        frozen[model] = dict(beta0=best[0], beta1=best[1], val_score=score[best], grid={f'{g[0]}|{g[1]}': v for g, v in score.items()})
        log('FROZEN', model, best, score[best])
    dump('qubo_frozen_schedule.json', frozen)

if 'qtest' in stages:
    frozen = json.load(open(os.path.join(OUT, 'qubo_frozen_schedule.json')))
    res = {}
    for sig in NOISE:
        A, m, b = Q.gen_batch(N_TEST, 160, 160, 80, sig, SEED_TEST + int(sig * 100))
        res[f'snr_db|{sig}'] = Q.snr_db(A, m, sig)
        for model in MODELS:
            for tag, (b0, b1) in {'frozen': (frozen[model]['beta0'], frozen[model]['beta1']), 'baseline': (0, 0),
                                  'paper': (0, 1)}.items():
                if tag == 'paper' and (b0, b1) == (frozen[model]['beta0'], frozen[model]['beta1']):
                    res[f'{model}|paper|{sig}'] = None; continue
                r = Q.run_gd(A, m, b, NIC, model, EPOCHS, LR, b0, b1, seed=2, checkpoints=(1000, 2000, 5000))
                s = stats(r); s.update(beta0=b0, beta1=b1,
                                       ck={k: dict(mean_err_bestof=float(Q.select_best(v[0], v[1], v[2]).mean()), wall=v[3]) for k, v in r['ck'].items()})
                res[f'{model}|{tag}|{sig}'] = s
                log('qtest', model, tag, sig, s['mean_err_bestof'], '+-', round(s['sem_bestof'], 2))
                dump('qubo_test.json', res)

if 'qsa' in stages:
    gd = json.load(open(os.path.join(OUT, 'qubo_test.json')))
    res = {}
    for sig in NOISE:
        A, m, b = Q.gen_batch(N_TEST, 160, 160, 80, sig, SEED_TEST + int(sig * 100))
        t_gd = gd[f'real|frozen|{sig}']['t_trial']            # wall-clock of one GD trial (10^4 epochs)
        probe = Q.run_sa_qubo(A[0], b[0], m[0], NIC, sweeps=20, seed=0)
        sweeps = max(10, int(20 * t_gd / (probe['wall'] / NIC)))
        errs_best, errs_mean, walls = [], [], []
        for e in range(N_TEST):
            r = Q.run_sa_qubo(A[e], b[e], m[e], NIC, sweeps=sweeps, seed=10 + e)
            errs_best.append(r['err_best']); errs_mean.append(r['err'].mean()); walls.append(r['wall'] / NIC)
        res[str(sig)] = dict(sweeps=sweeps, t_gd=t_gd, t_sa=float(np.mean(walls)), mean_err_bestof=float(np.mean(errs_best)),
                             sem_bestof=float(np.std(errs_best, ddof=1) / np.sqrt(N_TEST)), mean_err_single=float(np.mean(errs_mean)))
        log('qsa', sig, res[str(sig)])
        dump('qubo_sa.json', res)

if 'qexact' in stages:
    res = {}
    TL = float(os.environ.get('EXACT_TL', 300))
    for sig in [0.20, 0.25, 0.30, 0.35]:
        A, m, b = Q.gen_batch(N_TEST, 160, 160, 80, sig, SEED_TEST + int(sig * 100))
        for e in range(5):
            r = Q.solve_exact(A[e], b[e], time_limit=TL)
            err = int((r['x'] != m[e]).sum()) if r['x'] is not None else None
            res[f'{sig}|{e}'] = dict(status=r['status'], err=err, wall=r['wall'], gap=r['gap'])
            log('qexact', sig, e, res[f'{sig}|{e}'])
            dump('qubo_exact.json', res)

if 'sc' in stages:
    res = {}
    cases = [dict(N=16, M=8, C=6, E=20, noise=[0.10, 0.15, 0.20, 0.25, 0.30], exact=True),
             dict(N=160, M=80, C=30, E=20, noise=[0.10, 0.15, 0.20, 0.25, 0.30], exact=False)]
    LAM0, ALPHA = 0.035, 0.001
    for cs in cases:
        tag = f"{cs['M']}x{cs['N']}c{cs['C']}"
        for sig in cs['noise']:
            A, m, b = Q.gen_batch_sc(cs['E'], cs['N'], cs['M'], cs['C'], sig, SEED_TEST + int(sig * 100) + cs['N'])   # instances of Fig. 3
            res[f'{tag}|snr_db|{sig}'] = Q.snr_db(A, m, sig)
            for model in os.environ.get('SC_MODELS', 'real,complex').split(','):
                # (a) adaptive lambda, sequential ICs (as in the paper / code)
                lam = np.full(cs['E'], LAM0); errs, nzs, L0s = [], [], []; t0 = time.time()
                rng = np.random.default_rng(99)
                for ic in range(NIC):
                    init = 2 * rng.random((cs['E'], 1, cs['N'], 4)) - 1
                    r = Q.run_gd(A, m, b, 1, model, EPOCHS, LR, 0, 1, lam=lam, seed=ic, init=init)
                    err, nz, L0 = r['err'], r['nz'], r['L0']
                    lam = lam + ALPHA * (nz[:, 0] - cs['C'])
                    errs.append(err); nzs.append(nz); L0s.append(L0)
                rr = dict(err=np.concatenate(errs, 1), nz=np.concatenate(nzs, 1), L0=np.concatenate(L0s, 1), wall=time.time() - t0)
                res[f'{tag}|{model}|adaptive|{sig}'] = stats(rr, cs['C'])
                log('sc', tag, model, 'adaptive', sig, res[f'{tag}|{model}|adaptive|{sig}']['mean_err_bestof'])
                # (b) fixed lambda (no adaptation), all ICs independent and batched
                r = Q.run_gd(A, m, b, NIC, model, EPOCHS, LR, 0, 1, lam=LAM0, seed=3)
                res[f'{tag}|{model}|fixed|{sig}'] = stats(r, cs['C'])
                log('sc', tag, model, 'fixed', sig, res[f'{tag}|{model}|fixed|{sig}']['mean_err_bestof'])
                dump('sc_test.json', res)
            # SA with cardinality-preserving moves at matched wall-clock (vs real/adaptive per-trial time)
            t_gd = res[f'{tag}|real|adaptive|{sig}']['t_trial']
            probe = Q.run_sa_qubo(A[0], b[0], m[0], NIC, sweeps=20, seed=0, C=cs['C'])
            sweeps = max(10, int(20 * t_gd / (probe['wall'] / NIC)))
            eb = [Q.run_sa_qubo(A[e], b[e], m[e], NIC, sweeps=sweeps, seed=20 + e, C=cs['C'])['err_best'] for e in range(cs['E'])]
            res[f'{tag}|sa|{sig}'] = dict(sweeps=sweeps, mean_err_bestof=float(np.mean(eb)), sem_bestof=float(np.std(eb, ddof=1) / np.sqrt(len(eb))))
            log('sc', tag, 'sa', sig, res[f'{tag}|sa|{sig}'])
            # exact (ML decoder) via SCIP with cardinality constraint
            TL = 60 if cs['exact'] else float(os.environ.get('EXACT_TL', 300))
            ne = cs['E'] if cs['exact'] else int(os.environ.get('EXACT_N', 2))
            ex = []
            for e in range(ne):
                r = Q.solve_exact(A[e], b[e], C=cs['C'], time_limit=TL)
                ex.append(dict(status=r['status'], err=int((r['x'] != m[e]).sum()) if r['x'] is not None else None, wall=r['wall'], gap=r['gap']))
            res[f'{tag}|exact|{sig}'] = dict(mean_err=float(np.mean([x['err'] for x in ex if x['err'] is not None])),
                                            n_optimal=sum(x['status'] == 'optimal' for x in ex), mean_wall=float(np.mean([x['wall'] for x in ex])), runs=ex)
            log('sc', tag, 'exact', sig, res[f'{tag}|exact|{sig}']['mean_err'], res[f'{tag}|exact|{sig}']['n_optimal'])
            dump('sc_test.json', res)
log('DONE', stages)
