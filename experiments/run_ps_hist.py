"""End-energy histograms of the regularized relaxation (selected schedule) on the eleven planted instances.
Same seeds and settings as the 'frozen' stage of run_ps.py, so the success counts reproduce Table 1."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ps_lib as L
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
sch = json.load(open(os.path.join(OUT, 'ps_frozen_schedule.json')))
ref = json.load(open(os.path.join(OUT, 'ps_frozen.json')))
res = {}
for idx in range(11):
    J, h, N, egs = L.load_instance(idx)
    n = 6000 if N <= 500 else 3000
    r = L.run_gd(J, h, n, 2000, 0.003, sch['beta0'], sch['beta1'], seed=1000 + idx)
    res[str(idx)] = dict(E=r['E_end'].tolist(), e_gs=int(egs), N=int(N))
    print(time.strftime('%H:%M:%S'), idx, N, 'success', int((r['E_end'] == egs).sum()), 'table', ref[f'{idx}|frozen']['success'], 'best', int(r['E_end'].min()), flush=True)
    json.dump(res, open(os.path.join(OUT, 'ps_hist.json'), 'w'))
print('DONE')
