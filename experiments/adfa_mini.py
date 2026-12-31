#!/usr/bin/env python3
"""Mini replication on a second, real dataset: ADFA-LD (Linux system-call traces recorded on an Ubuntu server;
833 normal training traces, 4,372 normal validation traces, 746 attack traces of six attack types).

Same design as the main study, scaled down:
  seeds   300 attack traces (50 per type) and 350 normal training traces (50 of them held out from training,
          to measure false alarms on normal twins of the generator, as in RQ4)
  twins   GPT-4.1-mini (via OpenRouter) rewrites each seed. As in the Windows prompt, it gets one REAL example of
          the same kind (another trace; for attacks, of the same attack type), the label and attack type,
          the length and the set of system calls of the seed -- not the seed sequence itself.
  rounds  six: one attack type is held out; neither its traces nor their twins are trained on
  sets    (1) all real: all normal training traces + all attacks of the other five types
          (2) real seeds: the 300 normal seeds + the attack seeds of the other five types
          (3) twins of exactly these seeds
  test    the 4,372 real normal validation traces + all real attacks of the held-out type
  detector  TF-IDF on 1-3 grams of system calls, LR once, RF and XGBoost five seeds each, same settings and
          threshold rule as the main runs (structure_aware/common.py); traces cut to their first 300 calls.

    python experiments/adfa_mini.py --data ~/Desktop/adfa_ld_download/extracted/ADFA-LD gen --workers 6
    python experiments/adfa_mini.py --data ~/Desktop/adfa_ld_download/extracted/ADFA-LD eval
Twins: ~/Desktop/synthlogs_twins/adfa_gpt-4.1-mini/twins.jsonl ; results: final_results/adfa_mini/.
"""
import argparse, json, os, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--twins', default=os.path.expanduser('~/Desktop/synthlogs_twins/adfa_gpt-4.1-mini'))
ap.add_argument('step', choices=['gen', 'eval'])
ap.add_argument('--workers', type=int, default=6)
A = ap.parse_args()
D = os.path.expanduser(A.data); MAXLEN = 300
TYPES = {'Hydra_FTP': 'password guessing against the FTP server with Hydra',
         'Hydra_SSH': 'password guessing against the SSH server with Hydra',
         'Adduser': 'a malicious program run by a user that adds a new superuser account',
         'Java_Meterpreter': 'a Java Meterpreter remote shell started through a Java exploit',
         'Meterpreter': 'a Meterpreter remote shell started through an exploited program',
         'Web_Shell': 'a PHP web shell uploaded to the web server and used to run commands'}


def read(p): return [int(x) for x in open(p).read().split()][:MAXLEN]


def load():
    rows = []
    for f in sorted(os.listdir(f'{D}/Training_Data_Master')):
        rows.append(dict(id='train/' + f, split='train', y=0, kind='normal', calls=read(f'{D}/Training_Data_Master/{f}')))
    for f in sorted(os.listdir(f'{D}/Validation_Data_Master')):
        rows.append(dict(id='val/' + f, split='test', y=0, kind='normal', calls=read(f'{D}/Validation_Data_Master/{f}')))
    for d in sorted(os.listdir(f'{D}/Attack_Data_Master')):
        t = d.rsplit('_', 1)[0]
        for f in sorted(os.listdir(f'{D}/Attack_Data_Master/{d}')):
            rows.append(dict(id=f'attack/{d}/{f}', split='attack', y=1, kind=t, calls=read(f'{D}/Attack_Data_Master/{d}/{f}')))
    df = pd.DataFrame(rows); df = df[df.calls.str.len() > 0].reset_index(drop=True)
    rng = np.random.RandomState(42)
    normal_seeds = df[df.split == 'train'].sample(350, random_state=rng)
    held = normal_seeds.sample(50, random_state=rng).id
    att_seeds = pd.concat([g.sample(50, random_state=rng) for _, g in df[df.split == 'attack'].groupby('kind')])
    df['seed'] = df.id.isin(set(normal_seeds.id) | set(att_seeds.id)); df['held'] = df.id.isin(set(held))
    return df


df = load()
os.makedirs(A.twins, exist_ok=True); TW = os.path.join(A.twins, 'twins.jsonl')

if A.step == 'gen':
    from openai import OpenAI
    for line in open(os.path.join(ROOT, '.env')):
        k, _, v = line.partition('=')
        if k.strip() == 'OPENROUTER_API_KEY': key = v.strip().strip('"').strip("'")
    client = OpenAI(base_url='https://openrouter.ai/api/v1', api_key=key, timeout=180, max_retries=2)
    SYSTEM = ("You write realistic Linux system-call traces for security research. A trace is the sequence of system-call "
              "numbers (32-bit x86 Linux numbering, as recorded by auditd on Ubuntu 11.04) made by one process. "
              "Output only JSON that follows the schema.")
    SCHEMA = {'type': 'object', 'required': ['calls'], 'additionalProperties': False,
              'properties': {'calls': {'type': 'array', 'items': {'type': 'integer'}}}}
    lock = threading.Lock()
    done = {json.loads(l)['seed_id'] for l in open(TW)} if os.path.exists(TW) else set()
    seeds = df[df.seed & ~df.id.isin(done)]
    print(len(done), 'done,', len(seeds), 'to go', flush=True)

    def one(s):
        pool = df[(df.split == ('attack' if s.y else 'train')) & (df.kind == s.kind) & (df.id != s.id) & ~df.held]
        ex = pool.sample(1, random_state=random.Random(s.id).randint(0, 10**6)).iloc[0]
        what = f'an ATTACK: {TYPES[s.kind]}' if s.y else 'NORMAL activity on the server (no attack)'
        user = (f"Here is one REAL example trace of the same kind:\n{json.dumps({'calls': ex.calls})}\n\n"
                f"Now write a NEW, different trace with these properties:\n- It shows {what}.\n"
                f"- Length: about {len(s.calls)} system calls.\n"
                f"- System calls that appear in it: {', '.join(map(str, sorted(set(s.calls))))}\n"
                f"Do not copy the example.")
        raw, ok = '', False
        for attempt in (1, 2):
            try:
                r = client.chat.completions.create(model='openai/gpt-4.1-mini', temperature=0.8, seed=42, max_completion_tokens=4000,
                    messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}],
                    response_format={'type': 'json_schema', 'json_schema': {'name': 'trace', 'strict': True, 'schema': SCHEMA}})
                raw = r.choices[0].message.content or ''
                calls = [int(c) for c in json.loads(raw)['calls']]; ok = len(calls) > 0
                if ok: break
            except Exception as e:
                raw = f'error: {type(e).__name__}'
        with lock, open(TW, 'a') as f:
            f.write(json.dumps(dict(seed_id=s.id, kind=s.kind, y=int(s.y), held=bool(s.held), example_id=ex.id,
                                    valid=ok, calls=calls if ok else None)) + '\n')
        return s.id, ok
    with ThreadPoolExecutor(A.workers) as pool:
        for i, f in enumerate(as_completed([pool.submit(one, s) for s in seeds.itertuples()]), 1):
            sid, ok = f.result()
            if i % 25 == 0 or not ok: print(f'[{i}/{len(seeds)}] {sid} {"OK" if ok else "FAILED"}', flush=True)
    sys.exit(0)

# ---------------- eval ----------------
sys.path[:0] = [os.path.join(ROOT, 'evaluation'), os.path.join(ROOT, 'structure_aware')]
import common as C
from metrics import all_metrics
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.stats import wilcoxon

doc = lambda calls: ' '.join(f's{c}' for c in calls[:MAXLEN])
df['doc'] = df.calls.apply(doc)
tw = pd.read_json(TW, lines=True); tw = tw[tw.valid].copy(); tw['doc'] = tw.calls.apply(doc)
vec_f = lambda: TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, sublinear_tf=True, min_df=2, ngram_range=(1, 3))
OUT = os.path.join(ROOT, 'final_results', 'adfa_mini'); os.makedirs(OUT, exist_ok=True)
rows = []
for held_type in TYPES:
    te = df[(df.split == 'test') | ((df.split == 'attack') & (df.kind == held_type))].reset_index(drop=True)
    sets = {
        'All real': df[((df.split == 'train')) | ((df.split == 'attack') & (df.kind != held_type))],
        'Real seeds': df[df.seed & ~df.held & ((df.y == 0) | (df.kind != held_type))],
        'Twins': tw[~tw.held & ((tw.y == 0) | (tw.kind != held_type))],
    }
    held_twins = tw[tw.held]
    for name, tr in sets.items():
        vec = vec_f(); Xtr = vec.fit_transform(tr.doc); Xte, Xh = vec.transform(te.doc), vec.transform(held_twins.doc)
        per = {}
        for det in C.G_DETECTORS:
            runs = []
            for seed in ([0] if det == 'logreg' else range(C.G_SEEDS)):
                (s_te, s_h), thr, _, _ = C.g_fit_predict(det, seed, Xtr, tr.y.values, [Xte, Xh])
                m = all_metrics(te.y, s_te, thr)
                runs.append(dict(AUPRC=m['AUPRC'], FPR=m['FPR'], recall=m['recall'], FAR_own_twins=float((s_h >= thr).mean())))
            per[det] = pd.DataFrame(runs).mean()
        r = dict(held_out=held_type, train_on=name, n_train=len(tr), attack_share=float(tr.y.mean()), **pd.DataFrame(per).T.mean())
        rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'rows.csv'), index=False)
S = R.groupby('train_on')[['AUPRC', 'FPR', 'recall', 'FAR_own_twins', 'n_train', 'attack_share']].mean()
piv = R.pivot(index='held_out', columns='train_on', values='AUPRC'); pf = R.pivot(index='held_out', columns='train_on', values='FPR')
summ = dict(means=S.round(4).to_dict(orient='index'),
            twins_vs_seeds=dict(rounds_twins_lower=int((piv['Twins'] < piv['Real seeds']).sum()),
                                p_wilcoxon=float(wilcoxon(piv['Twins'], piv['Real seeds']).pvalue),
                                rounds_more_false_alarms=int((pf['Twins'] > pf['Real seeds']).sum())),
            n=dict(normal_train=int((df.split == 'train').sum()), normal_test=int((df.split == 'test').sum()),
                   attacks=int((df.split == 'attack').sum()), twins=len(tw), twins_invalid=int(pd.read_json(TW, lines=True).valid.eq(False).sum())))
json.dump(summ, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
print(json.dumps(summ, indent=1))
