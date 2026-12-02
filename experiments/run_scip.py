"""SCIP on the eleven planted instances, without and with the convexifying diagonal shift
J + |lambda_min(J)| I of the quadratic convex reformulation. Time limit from EXACT_TL (seconds).
Results -> experiments/results/ps_scip.json
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ps_lib as L

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'); os.makedirs(OUT, exist_ok=True)


def dump(name, obj):
    with open(os.path.join(OUT, name), 'w') as f:
        json.dump(obj, f, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


res = {}
TL = float(os.environ.get('EXACT_TL', 1800))
for idx in range(11):
    J, h, N, egs = L.load_instance(idx)
    Js = 0.5 * (J + J.T); lmin = float(np.linalg.eigvalsh(Js).min())
    for tag, shift in [('none', 0.0), ('convex', -lmin)]:
        r = L.solve_exact(J, h, time_limit=TL, shift=shift)
        r.update(N=N, e_gs=egs, lmin=lmin, shift=shift, obj_unshifted=(r['obj'] - shift * N) if r['obj'] is not None else None)
        res[f'{idx}|{tag}'] = r
        log(idx, N, tag, r['status'], round(r['wall'], 1))
        dump('ps_scip.json', res)
log('DONE')
