# ═══ K. Ensemble بأوزان متعلَّمة على الـvalidation (CPU، ~20 دقيقة) ═══
# شغّليها في نوتبوك 07 بعد خلايا A→F (محتاجة AN, PERS, ENSEMBLE_MODELS, PER, embed, rand_per, holm).
# Pre-specified (قبل ما نشوف النتيجة): الهدف = biomedical BERTScore على الـvalidation.
#   K1 (primary):   نفس تصميم د. إبراهيم، الأوزان التلاتة متعلَّمة بـgrid search على الـvalidation.
#   K2 (secondary): ridge regression على الإشارات التلاتة + prior لكل موديل (one-hot).
import itertools
TARGET = 'bertscore_biomed'

# 1) validation captions + references (references stored in every row; must agree across models)
VAL = {}
for k in ENSEMBLE_MODELS:
    n = 'generations/' + os.path.basename(G.out_path(k, 'sftresp', 'rocoval', 3407))
    rows = G.read_jsonl(hf_hub_download(C.HF_RESULTS_REPO, n, repo_type='dataset', local_dir=C.WORK_DIR, force_download=True))
    assert len(rows) == 150 and not any(r.get('error') for r in rows), f'{k}: incomplete validation file'
    VAL[k] = rows
refs_v = [r['reference'] for r in VAL[ENSEMBLE_MODELS[0]]]
assert all([r['reference'] for r in VAL[k]] == refs_v for k in ENSEMBLE_MODELS), 'validation references differ'
assert not set(refs_v) & set(refs), 'validation/test overlap'
CAPS_V = {k: [r['generated'] for r in VAL[k]] for k in ENSEMBLE_MODELS}

# 2) per-image quality on validation (cached on HF after the first run)
PERS_V = {}
for k in ENSEMBLE_MODELS:
    qn = f'metrics/evalq__{k}__sftresp__s3407__rocoval.json'
    try:
        PERS_V[k] = json.load(open(hf_hub_download(C.HF_RESULTS_REPO, qn, repo_type='dataset', local_dir=C.WORK_DIR)))['per_sample']
        print('val quality cached', k)
    except Exception:
        print('scoring val quality', k); _, per = M.quality_report(CAPS_V[k], refs_v, device='cpu'); PERS_V[k] = per
        p = os.path.join(C.WORK_DIR, qn); os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump({'per_sample': per}, open(p, 'w'))
        api.upload_file(path_or_fileobj=p, path_in_repo=qn, repo_id=C.HF_RESULTS_REPO, repo_type='dataset')
ANV = EN.analyse(CAPS_V, embed)

# 3) K1: grid search of the three fusion weights on validation (simplex, step 0.05)
grid = [(a / 20, b / 20, (20 - a - b) / 20) for a in range(21) for b in range(21 - a)]
def val_score(w): return float(np.mean(EN.selection_per_sample(PERS_V, ANV['models'], EN.choose(ANV, w))[TARGET]))
scores = sorted(((val_score(w), w) for w in grid), reverse=True)
W_BEST = scores[0][1]
print(f'K1 learned weights (entities, similarity, consistency) = {W_BEST}  val {TARGET} = {scores[0][0]:.4f}'
      f'  (equal weights on val: {val_score(EN.EQUAL):.4f})')
picks_k1 = EN.choose(AN, W_BEST)

# 4) K2: ridge on [3 normalised signals + model one-hot] → per-image-centred target
def design(an, per):
    X, y = [], []
    for i, p in enumerate(an['per_image']):
        t = np.array([per[k][TARGET][i] for k in an['models']]) if per else np.zeros(len(an['models']))
        for j, k in enumerate(an['models']):
            X.append([p['norm'][s][j] for s in EN.SIGNALS] + [float(j == q) for q in range(len(an['models']))])
            y.append(t[j] - t.mean())
    return np.array(X), np.array(y)
Xv, yv = design(ANV, PERS_V)
beta = np.linalg.solve(Xv.T @ Xv + 1.0 * np.eye(Xv.shape[1]), Xv.T @ yv)
print('K2 coefficients:', dict(zip(list(EN.SIGNALS) + [NAMES[k] for k in ANV['models']], np.round(beta, 5))))
Xt, _ = design(AN, None); pred = (Xt @ beta).reshape(AN['n'], len(AN['models']))
picks_k2 = [int(np.argmax(r)) for r in pred]

# 5) test-set evaluation: vs best single model and vs random (paired bootstrap, Holm over 4 metrics)
res = []
for label, pk in [('equal weights (main)', picks), ('K1 learned weights', picks_k1), ('K2 ridge + model prior', picks_k2)]:
    per = EN.selection_per_sample(PERS, AN['models'], pk); caps_ = EN.selection_captions(AN, pk); d = M.diversity_report(caps_)
    row = {'system': label, **{m: float(np.mean(per[m])) for m in PER}, 'exact': d['exact_collapse_rate'],
           'near': d['near_duplicate_rate'], 'D-2': d['distinct_2'], 'S-BLEU': d['self_bleu'],
           **{f'n_{NAMES[k]}': v for k, v in EN.selection_counts(AN['models'], pk).items()}}
    for ref_name, ref_per in [(NAMES[BEST], PERS[BEST]), ('random', rand_per)]:
        rs = [M.paired_bootstrap(per[m], ref_per[m]) for m in PER]
        adj = holm(np.array([r['p_two_sided'] for r in rs]))
        for m, r, a in zip(PER, rs, adj):
            row[f'Δ{m} vs {ref_name}'] = r['diff']; row[f'p_holm {m} vs {ref_name}'] = a
    res.append(row)
LEARNED = pd.DataFrame(res).set_index('system')
pd.set_option('display.width', 250, 'display.max_columns', 10, 'display.max_rows', 60)
print(LEARNED.T.round(4).to_string())
p = os.path.join(C.METRIC_DIR, 'ensemble_learned.csv'); LEARNED.to_csv(p)
api.upload_file(path_or_fileobj=p, path_in_repo='metrics/ensemble_learned.csv', repo_id=C.HF_RESULTS_REPO, repo_type='dataset')
json.dump({'K1_weights': W_BEST, 'K1_val_score': scores[0][0], 'K1_top5': scores[:5],
           'K2_beta': beta.tolist()}, open(os.path.join(C.METRIC_DIR, 'ensemble_learned.json'), 'w'))
api.upload_file(path_or_fileobj=os.path.join(C.METRIC_DIR, 'ensemble_learned.json'), path_in_repo='metrics/ensemble_learned.json',
                repo_id=C.HF_RESULTS_REPO, repo_type='dataset')
print('✅ K done — ابعتيلي الجدول والسطور اللي فوقه')
