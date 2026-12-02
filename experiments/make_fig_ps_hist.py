"""Appendix figure: histograms of the end energies of the regularized relaxation (selected schedule), all 11 instances."""
import os, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'ps_hist.json')))
fig, axs = plt.subplots(3, 4, figsize=(13, 8)); axs = axs.ravel()
for i in range(11):
    r = d[str(i)]; E = np.array(r['E']); a = axs[i]
    lo, hi = r['e_gs'], int(np.percentile(E, 99.5))
    step = max(2, (hi - lo) // 40); step += step % 2          # energies of these instances change in steps of 2
    a.hist(E, bins=np.arange(lo - step / 2, hi + step, step), color='tab:blue')
    a.axvline(r['e_gs'], color='k', ls='--', lw=1)
    a.set_title(f"Problem {i + 1} (N = {r['N']}), {int((E == r['e_gs']).sum())}/{len(E)}", fontsize=10)
    a.set_xlabel('Energy', fontsize=9); a.tick_params(labelsize=8)
    if i % 4 == 0: a.set_ylabel('Trials', fontsize=9)
axs[11].axis('off')
plt.tight_layout(); plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures', 'ps_hist_selected.png'), dpi=160); print('wrote ps_hist_selected.png')
