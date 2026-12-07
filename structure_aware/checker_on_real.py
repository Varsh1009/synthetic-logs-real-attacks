"""Sanity check for the graph checker: how many REAL windows would it accept?

A checker that rejects real logs is just measuring its own taste. We run the real windows through the same
prompt context and checker the generator uses and count how many pass (paper, Appendix E).
Run from inside structure_aware/:  python checker_on_real.py
"""
import sys
sys.argv = ['checker_on_real.py', '--out', 'unused.jsonl']   # the generator script needs an --out, nothing is written
exec(open('generate_structured.py').read().split("# ---------------- model calls")[0])
from collections import Counter
res = {}
for name, df, cond in [('benign test days', w[w.in_B & (w.benign_split=='test')].sample(400, random_state=0), 'B'),
                       ('attack windows (BM)', w[w.gen_BM & (w.y==1)], 'BM'),
                       ('attack-day benign (BM)', w[w.gen_BM & (w.y==0)].sample(100, random_state=0), 'BM'),
                       ('attack only (M)', w[w.gen_M], 'M')]:
    ok, why = 0, Counter()
    for r in df.itertuples():
        user, ctx, _ = build(r, cond)
        g = graph_from_short(ctx['real'])
        e = graph_errors(g, ctx)
        ok += not e
        for x in e: why[re.sub(r'node \d+', 'node', x)[:70]] += 1
    res[name] = ok / len(df)
    print(name, f'{ok}/{len(df)} pass', why.most_common(6))
