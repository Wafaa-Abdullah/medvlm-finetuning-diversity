# ═══ فحص سريع (CPU، دقيقة واحدة) — خلية واحدة في notebook جديد، مش محتاج GPU ═══
# Settings: Accelerator = None · Internet On · Secret HF_TOKEN
# بيتأكد إن درجات ll_llama للـ3 nucleus بتوع Llama على roco مش متطابقة بالغلط
import json, numpy as np
from huggingface_hub import login, hf_hub_download
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret('HF_TOKEN')
except Exception:
    from google.colab import userdata
    HF_TOKEN = userdata.get('HF_TOKEN')
login(token=HF_TOKEN)
REPO = 'WafaaFraih/mc-study-v1'
get = lambda f: hf_hub_download(REPO, f, repo_type='dataset', force_download=True)

def caps(f):
    rows = [json.loads(l) for l in open(get('generations/' + f), encoding='utf-8')]
    rows.sort(key=lambda r: r['sample_id']); return [r['generated'].strip() for r in rows]

for split in ['roco', 'rocoval300']:
    print(f'\n━━ {split}')
    ll = json.load(open(get(f'metrics/ens2_ll__ll_llama__{split}.json')))
    C = {s: caps(f'llama32v_11b__sftresp-nuc{s}__s3407__{split}.jsonl') for s in (1, 2, 3)}
    V = {s: np.array(ll[f'llama32v_11b|nuc{s}']) for s in (1, 2, 3)}
    for s in (1, 2, 3):
        print(f'  nuc{s}: n={len(V[s])}  mean ll={V[s].mean():.6f}  first caption: {C[s][0][:60]!r}')
    for a, b in [(1, 2), (1, 3), (2, 3)]:
        same_cap = np.mean([x == y for x, y in zip(C[a], C[b])])
        same_ll = np.mean(np.isclose(V[a], V[b]))
        print(f'  nuc{a} vs nuc{b}: identical captions {100 * same_cap:.1f}% | identical scores {100 * same_ll:.1f}%')
print('\n✅ ابعتيلي كل اللي اتطبع')
