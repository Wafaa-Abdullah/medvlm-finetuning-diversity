# ═══ J. تشخيص الـensemble (CPU، ثواني) — شغّليها في نفس النوتبوك بعد خلية I ═══
from scipy.stats import spearmanr
import os, json, numpy as np, pandas as pd

# 1) ensemble vs random choice (paired, per image; random = mean of the 4 candidates' scores)
rows = []
for m in PER:
    r = M.paired_bootstrap(ens_per[m], rand_per[m])
    rows.append({'metric': m, 'ens − random': r['diff'], 'lo': r['lo'], 'hi': r['hi'], 'p': r['p_two_sided']})
VR = pd.DataFrame(rows); print('── Ensemble vs random choice ──'); display(VR.round(4))

# 2) signal validity: per image, Spearman between each signal and each candidate's quality (4 candidates)
val = []
for s in list(EN.SIGNALS) + ['fusion']:
    for m in PER:
        rhos, top = [], 0
        for i, p in enumerate(AN['per_image']):
            x = EN.fuse(p['norm']) if s == 'fusion' else p['raw'][s]
            y = np.array([PERS[k][m][i] for k in AN['models']])
            if np.ptp(x) > 0 and np.ptp(y) > 0:
                rhos.append(spearmanr(x, y).correlation)
            top += int(np.argmax(x) == np.argmax(y))
        val.append({'signal': s, 'metric': m, 'mean ρ': float(np.nanmean(rhos)), 'n images': len(rhos),
                    'picks per-image best %': 100 * top / len(AN['per_image'])})
VAL = pd.DataFrame(val); print('── Does each signal track per-image quality? (ρ>0 = yes; chance best-pick = 25%) ──')
display(VAL.pivot(index='signal', columns='metric', values='mean ρ').round(3))
display(VAL.pivot(index='signal', columns='metric', values='picks per-image best %').round(1))

# 3) raw signal vs caption length (does a signal reward long / templated captions?)
L = {k: [len(c.split()) for c in CAPS[k]] for k in AN['models']}
lr = {s: float(np.nanmean([spearmanr(p['raw'][s], [L[k][i] for k in AN['models']]).correlation
                           for i, p in enumerate(AN['per_image']) if np.ptp(p['raw'][s]) > 0]))
      for s in EN.SIGNALS}
print('── mean per-image ρ(signal, caption length):', {k: round(v, 3) for k, v in lr.items()})

# 4) 5- vs 4-candidate diversity (permutation, exact fast engine)
if 'AN5' in globals():
    ens5 = EN.selection_captions(AN5, p5)
    d5 = M.fast_diversity_permutations(ens5, ens_caps, C.EVAL.near_dup_jaccard)
    print('── 5-cand − 4-cand diversity:', {k: (round(v['diff'], 4), round(v['p_two_sided'], 4)) for k, v in d5.items()})
else:
    d5 = None

out = {'ens_vs_random': VR.to_dict('records'), 'signal_validity': VAL.to_dict('records'),
       'signal_length_rho': lr, 'five_vs_four_diversity': d5}
p = os.path.join(C.METRIC_DIR, 'ensemble_diagnostics.json'); json.dump(out, open(p, 'w'), indent=1)
api.upload_file(path_or_fileobj=p, path_in_repo='metrics/ensemble_diagnostics.json', repo_id=C.HF_RESULTS_REPO, repo_type='dataset')
print('✅ diagnostics saved')
