"""Fig. 2 from the data of record (qubo_test.json: 50 test instances x 20 trials, 10^4 epochs), same layout as before."""
import os, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
q = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'qubo_test.json')))
S = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
sty = [('real', 'Real', 'o', 'tab:blue'), ('complex', 'Complex', 's', 'tab:orange'), ('sphere', 'Sphere', '^', 'tab:green'), ('quat', 'Quaternion', 'D', 'tab:red')]
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
for a, tag, title in [(ax[0], 'baseline', 'Baseline'), (ax[1], 'paper', 'With Regularizer')]:
    if tag == 'paper':
        a.plot(S, [q[f'real|baseline|{s}']['mean_err_bestof'] for s in S], '--', color='tab:blue', alpha=0.55, lw=2, label='Real (no reg)')
    for m, lab, mk, c in sty:
        a.errorbar(S, [q[f'{m}|{tag}|{s}']['mean_err_bestof'] for s in S], [q[f'{m}|{tag}|{s}']['sem_bestof'] for s in S],
                   fmt='-' + mk, color=c, lw=2.5, ms=8, capsize=3, label=lab)
    a.set_title(title, fontsize=16, fontweight='bold'); a.set_xlabel('Noise level σ', fontsize=14); a.grid(alpha=0.3); a.legend(fontsize=12, loc='upper left'); a.tick_params(labelsize=12)
ax[0].set_ylabel('Average Number of Errors', fontsize=14)
plt.tight_layout(); plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures', 'qubo_full_sweep5.png'), dpi=150); print('wrote qubo_full_sweep5.png')
