# ═══ L. Ensemble مبني على الصورة (BiomedCLIP) — CPU، ~40–60 دقيقة ═══
# شغّليها في نوتبوك 07 بعد خلايا A → F (مش محتاجة G/H/I/K؛ لو K اشتغلت في نفس الـsession هتستخدم الـvalidation بتاعها).
# Settings: Accelerator = None (CPU) · Internet On · Secret HF_TOKEN
#
# التصميم متحدّد قبل ما نشوف أي نتيجة test (pre-specified). كل الاختيارات بتتعمل على الـ150 صورة validation بس،
# والـtest بيتقيّم مرة واحدة. الخطة بتتحفظ على HF قبل تقييم الـtest.
#   L1 (primary):   لكل صورة نختار الكابشن الأقرب للصورة نفسها: cosine(BiomedCLIP image, caption). مفيش أي tuning.
#   L2 (secondary): ECO-style: w·clip + (1−w)·similarity (الاتنين min-max لكل صورة)، و w متعلَّم على الـvalidation.
#   L3 (secondary): L1 على أحسن مجموعة موديلات (≥2) — المجموعة متعلَّمة على الـvalidation.
#   L1-5 (exploratory): L1 بـ5 مرشحين (+PaliGemma). مفيش validation لـPaliGemma، فده exploratory بس.
# المقاييس: R-L / BS-gen / BS-bio / BioLORD + التنوّع. BiomedCLIP retrieval مش هيتستخدم كدليل (هو نفس إشارة الاختيار).
import subprocess, sys, itertools, time, traceback
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'open_clip_torch'], check=True)
import torch, open_clip
TARGET = 'bertscore_biomed'
VAL_SLICE = list(range(30, 180))          # نفس الـ150 صورة validation اللي اتولّدت (الـmonitor مستبعد)
CLIP_ID = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'

# ── 1) validation captions + per-image quality (نفس خلية K) ──
if 'PERS_V' not in globals() or 'CAPS_V' not in globals():
    VAL = {}
    for k in ENSEMBLE_MODELS:
        n = 'generations/' + os.path.basename(G.out_path(k, 'sftresp', 'rocoval', 3407))
        rows_ = G.read_jsonl(hf_hub_download(C.HF_RESULTS_REPO, n, repo_type='dataset', local_dir=C.WORK_DIR, force_download=True))
        assert len(rows_) == 150 and not any(r.get('error') for r in rows_), f'{k}: incomplete validation file'
        VAL[k] = rows_
    refs_v = [r['reference'] for r in VAL[ENSEMBLE_MODELS[0]]]
    assert all([r['reference'] for r in VAL[k]] == refs_v for k in ENSEMBLE_MODELS), 'validation references differ'
    CAPS_V = {k: [r['generated'] for r in VAL[k]] for k in ENSEMBLE_MODELS}
    PERS_V = {}
    for k in ENSEMBLE_MODELS:
        qn = f'metrics/evalq__{k}__sftresp__s3407__rocoval.json'
        try:
            PERS_V[k] = json.load(open(hf_hub_download(C.HF_RESULTS_REPO, qn, repo_type='dataset', local_dir=C.WORK_DIR)))['per_sample']
            print('val quality cached', k)
        except Exception:
            print('scoring val quality', k); _, per_ = M.quality_report(CAPS_V[k], refs_v, device='cpu'); PERS_V[k] = per_
            p_ = os.path.join(C.WORK_DIR, qn); os.makedirs(os.path.dirname(p_), exist_ok=True)
            json.dump({'per_sample': per_}, open(p_, 'w'))
            api.upload_file(path_or_fileobj=p_, path_in_repo=qn, repo_id=C.HF_RESULTS_REPO, repo_type='dataset')
if 'ANV' not in globals():
    ANV = EN.analyse(CAPS_V, embed)
assert not set(refs_v) & set(refs), 'validation/test overlap'

# ── 2) BiomedCLIP image–caption cosine (reference-free) ──
clip, preprocess = open_clip.create_model_from_pretrained(CLIP_ID)
ctok = open_clip.get_tokenizer(CLIP_ID); clip.eval()

def img_emb(ds, idx):
    idx = list(idx); out = []
    with torch.no_grad():
        for j in range(0, len(idx), 32):
            x = torch.stack([preprocess(ds[int(i)]['image'].convert('RGB')) for i in idx[j:j + 32]])
            out.append(clip.encode_image(x))
    e = torch.cat(out); return (e / e.norm(dim=-1, keepdim=True)).numpy()

def txt_emb(caps):
    caps = [str(c)[:500] if str(c).strip() else '.' for c in caps]; out = []
    with torch.no_grad():
        for j in range(0, len(caps), 64):
            out.append(clip.encode_text(ctok(caps[j:j + 64], context_length=256)))
    e = torch.cat(out); return (e / e.norm(dim=-1, keepdim=True)).numpy()

t0 = time.time()
test_ds, test_caps_ = data.load_split('test')
assert list(test_caps_) == refs, 'test images not aligned with references'
IMT = img_emb(test_ds, range(300))
print(f'test images embedded ({time.time() - t0:.0f}s); loading ROCO train for validation images (big download, once)…')
val_ds, val_caps_ = data.load_split('val')
assert [val_caps_[i] for i in VAL_SLICE] == refs_v, 'validation images not aligned with validation captions'
IMV = img_emb(val_ds, VAL_SLICE)
CLIP_T = {k: (txt_emb(CAPS[k]) * IMT).sum(1) for k in CAPS}               # 4 models + PaliGemma (if loaded)
CLIP_V = {k: (txt_emb(CAPS_V[k]) * IMV).sum(1) for k in ENSEMBLE_MODELS}
print(f'BiomedCLIP done ({time.time() - t0:.0f}s). mean image–caption cosine (test):',
      {NAMES[k]: round(float(v.mean()), 4) for k, v in CLIP_T.items()})

# ── 3) selection rules ──
def pick_clip(models, clipd):
    S = np.stack([clipd[k] for k in models], 1)
    return [int(np.lexsort((np.arange(len(r)), -r))[0]) for r in S]           # argmax, ties → candidate order

def pick_mix(an, clipd, w):
    out = []
    for i, p in enumerate(an['per_image']):
        c = np.array([clipd[k][i] for k in an['models']])
        f = w * EN._minmax(c) + (1 - w) * p['norm']['similarity']
        out.append(int(np.lexsort((np.arange(len(f)), -c, -f))[0]))
    return out

def score(models, pk, pers, metric=TARGET):
    return float(np.mean([pers[models[j]][metric][i] for i, j in enumerate(pk)]))

def caps_of(models, pk, capsd):
    return [capsd[models[j]][i] for i, j in enumerate(pk)]

# ── 4) choices on VALIDATION only ──
V = {'consensus (equal)': score(ANV['models'], EN.choose(ANV), PERS_V)}
V.update({f'single {NAMES[k]}': float(np.mean(PERS_V[k][TARGET])) for k in ENSEMBLE_MODELS})
V['L1 clip'] = score(ENSEMBLE_MODELS, pick_clip(ENSEMBLE_MODELS, CLIP_V), PERS_V)
W_GRID = [round(a / 20, 2) for a in range(21)]
l2_val = {w: score(ANV['models'], pick_mix(ANV, CLIP_V, w), PERS_V) for w in W_GRID}
W_L2 = max(W_GRID, key=lambda w: (l2_val[w], w))
V[f'L2 mix w={W_L2}'] = l2_val[W_L2]
subsets = [list(s) for r in range(2, len(ENSEMBLE_MODELS) + 1) for s in itertools.combinations(ENSEMBLE_MODELS, r)]
l3_val = {tuple(s): score(s, pick_clip(s, CLIP_V), PERS_V) for s in subsets}
S_L3 = list(max(l3_val, key=lambda s: (l3_val[s], -len(s))))
V[f'L3 clip on {"+".join(NAMES[k] for k in S_L3)}'] = l3_val[tuple(S_L3)]
print(f'\n── validation ({TARGET}, 150 images) ──')
for k_, v_ in V.items(): print(f'   {k_:45s} {v_:.4f}')
print('   L2 curve:', {w: round(v, 4) for w, v in l2_val.items()})
print('   L3 subsets:', {'+'.join(NAMES[k] for k in s): round(v, 4) for s, v in sorted(l3_val.items(), key=lambda x: -x[1])})

PLAN = {'target': TARGET, 'L2_weight_clip': W_L2, 'L3_subset': S_L3, 'validation_scores': V,
        'L2_curve': l2_val, 'L3_all': {'+'.join(s): v for s, v in l3_val.items()},
        'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'note': 'saved BEFORE any test-set evaluation of L1–L3'}
p_ = os.path.join(C.METRIC_DIR, 'ensemble_L_plan.json'); json.dump(PLAN, open(p_, 'w'), indent=1, default=str)
api.upload_file(path_or_fileobj=p_, path_in_repo='metrics/ensemble_L_plan.json', repo_id=C.HF_RESULTS_REPO, repo_type='dataset')
print('✅ plan frozen on HF → now evaluating on test (once)')

# ── 5) TEST: one evaluation of every pre-specified system ──
SYS = {'Consensus (equal, main)': (AN['models'], picks)}
SYS['L1 image-grounded'] = (ENSEMBLE_MODELS, pick_clip(ENSEMBLE_MODELS, CLIP_T))
SYS[f'L2 clip+similarity (w={W_L2})'] = (AN['models'], pick_mix(AN, CLIP_T, W_L2))
SYS[f'L3 image-grounded, {"+".join(NAMES[k] for k in S_L3)}'] = (S_L3, pick_clip(S_L3, CLIP_T))
if 'paligemma3b' in CAPS:
    M5 = ENSEMBLE_MODELS + ['paligemma3b']
    SYS['L1-5 image-grounded +PaliGemma (exploratory)'] = (M5, pick_clip(M5, CLIP_T))

def random_per(models): return {m: list(np.mean([PERS[k][m] for k in models], 0)) for m in PER}
def best_per_image_hit(models, pk):
    B = np.stack([PERS[k][PRIMARY] for k in models], 1); return 100 * float(np.mean(B.argmax(1) == np.array(pk)))

rows_L, tests_L, div_L, SEL = [], [], [], {}
for label, (models, pk) in SYS.items():
    per = EN.selection_per_sample(PERS, models, pk); caps_ = caps_of(models, pk, CAPS); SEL[label] = (models, pk, caps_)
    r = summarize(label, caps_, per)
    r.update({f'n_{NAMES[k]}': v for k, v in EN.selection_counts(models, pk).items()})
    r['per-image best hit %'] = best_per_image_hit(models, pk); r['chance %'] = 100 / len(models)
    rows_L.append(r)
    for ref_name, ref_per in [(NAMES[BEST], PERS[BEST]), ('random', random_per(models)), ('consensus', ens_per)]:
        if label.startswith('Consensus') and ref_name == 'consensus': continue
        rs = [M.paired_bootstrap(per[m], ref_per[m]) for m in PER]
        adj = holm(np.array([x['p_two_sided'] for x in rs]))
        for m, x, a in zip(PER, rs, adj):
            tests_L.append({'system': label, 'vs': ref_name, 'metric': m, 'diff': x['diff'], 'lo': x['lo'], 'hi': x['hi'],
                            'p': x['p_two_sided'], 'p_holm': a})
    if not label.startswith('Consensus'):
        try:
            rs = M.fast_diversity_permutations(caps_, CAPS[BEST], C.EVAL.near_dup_jaccard, B=1000, B_selfbleu=200)
            adj = holm(np.array([x['p_two_sided'] for x in rs.values()]))
            for (n_, x), a in zip(rs.items(), adj):
                div_L.append({'system': label, 'vs': NAMES[BEST], 'metric': n_, 'diff': x['diff'], 'p': x['p_two_sided'], 'p_holm': a})
        except Exception: traceback.print_exc()

pd.set_option('display.width', 250, 'display.max_columns', 12, 'display.max_rows', 200)
best_row = summarize(NAMES[BEST] + ' (best single)', CAPS[BEST], PERS[BEST])
TAB_L = pd.DataFrame([best_row] + rows_L).set_index('system')
TEST_L, DIV_L = pd.DataFrame(tests_L), pd.DataFrame(div_L)
print('\n── test: systems ──'); print(TAB_L.T.round(4).to_string())
print('\n── test: quality, system − reference (paired bootstrap, Holm over 4 metrics) ──')
print(TEST_L.pivot_table(index=['system', 'vs'], columns='metric', values=['diff', 'p_holm'], sort=False).round(4).to_string())
if len(DIV_L):
    print(f'\n── test: diversity, system − {NAMES[BEST]} (permutation, Holm) ──')
    print(DIV_L.pivot_table(index='system', columns='metric', values=['diff', 'p_holm'], sort=False).round(4).to_string())

# ── 6) save everything (tables, per-image clip scores, selected captions for concept F1 later) ──
for fn, df_ in {'ensemble_L_systems.csv': TAB_L, 'ensemble_L_quality_tests.csv': TEST_L, 'ensemble_L_diversity_tests.csv': DIV_L}.items():
    p_ = os.path.join(C.METRIC_DIR, fn); df_.to_csv(p_)
    api.upload_file(path_or_fileobj=p_, path_in_repo='metrics/' + fn, repo_id=C.HF_RESULTS_REPO, repo_type='dataset')
p_ = os.path.join(C.METRIC_DIR, 'ensemble_L_clip_scores.json')
json.dump({'test': {k: v.tolist() for k, v in CLIP_T.items()}, 'val': {k: v.tolist() for k, v in CLIP_V.items()}}, open(p_, 'w'))
api.upload_file(path_or_fileobj=p_, path_in_repo='metrics/ensemble_L_clip_scores.json', repo_id=C.HF_RESULTS_REPO, repo_type='dataset')
for tag, label in [('L1', 'L1 image-grounded'), ('L2', next(s for s in SYS if s.startswith('L2'))),
                   ('L3', next(s for s in SYS if s.startswith('L3'))), ('L1-5', next((s for s in SYS if s.startswith('L1-5')), None))]:
    if label is None: continue
    models, pk, caps_ = SEL[label]
    sel = os.path.join(C.GEN_DIR, f'ensemble__{tag}__s3407__roco.jsonl')
    with open(sel, 'w') as f:
        for i, j in enumerate(pk):
            f.write(json.dumps({'sample_id': i, 'chosen_model': models[j], 'generated': caps_[i], 'reference': refs[i],
                                'clip': {k: float(CLIP_T[k][i]) for k in models}}) + '\n')
    api.upload_file(path_or_fileobj=sel, path_in_repo='generations/' + os.path.basename(sel), repo_id=C.HF_RESULTS_REPO, repo_type='dataset')
print('\n✅✅ L done — ابعتيلي كل الـoutput من أول "── validation" لحد هنا')
