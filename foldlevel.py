import sys, pandas as pd, numpy as np
from scipy.stats import wilcoxon, ttest_rel
E=sys.argv[1]; OUT=sys.argv[2]
rows=[]
def holm(p):
    p=np.asarray(p); o=np.argsort(p); m=len(p); adj=np.empty(m); run=0
    for r,i in enumerate(o): run=max(run,(m-r)*p[i]); adj[i]=min(1,run)
    return adj
def test(fam, d, a, b, metric='AUPRC', by=('fold',), extra=''):
    A=d[d.train_on==a].groupby(list(by))[metric].mean(); B=d[d.train_on==b].groupby(list(by))[metric].mean()
    j=A.index.intersection(B.index); diff=(A[j]-B[j])
    if len(j)<3: return
    try: pw=wilcoxon(diff).pvalue
    except ValueError: pw=1.0
    pt=ttest_rel(A[j],B[j]).pvalue if diff.std()>0 else 1.0
    rows.append(dict(family=fam,detector=extra,a=a,b=b,metric=metric,n_folds=len(j),mean_a=A[j].mean(),mean_b=B[j].mean(),
        diff=diff.mean(),folds_better=int((diff>0).sum()),p_wilcoxon=pw,p_ttest=pt,per_fold=' '.join(f'{x:+.3f}' for x in diff.values)))
# 1. main transfer (X2 grouped), pooled over detectors and per detector
x2=pd.read_csv(f'{E}/x2_g1_fair_metrics_grouped.csv')
for a in x2.train_on.unique():
    if a=='real': continue
    for m in ['AUPRC','recall_at_1pct_FPR','FAR_real_benign']:
        test('X2 transfer vs real',x2,a,'real',m,extra='all')
for det in x2.detector.unique():
    for mm in ['gpt-4.1-mini','mistral:7b','qwen2.5:7b']:
        test('X2 real+twins vs real, per detector',x2[x2.detector==det],f'real + llm_{mm}','real',extra=det)
# 2. scarcity (X3), fold-level averaged over k and reps; also per k
x3=pd.read_csv(f'{E}/x3_scarcity_baselines.csv')
for a in x3.train_on.unique():
    if a=='real k': continue
    test('X3 scarcity vs real k (all k)',x3,a,'real k',extra='lr+rf')
    if a!='real k + copies (oversample)': test('X3 scarcity vs copies (all k)',x3,a,'real k + copies (oversample)',extra='lr+rf')
for mm in ['gpt-4.1-mini','mistral:7b','qwen2.5:7b']:
    test('X3 all twins vs own twins',x3,f'real k + all twins ({mm})',f'real k + own twins ({mm})',extra='lr+rf')
    for k in sorted(x3.k.unique()):
        test(f'X3 own twins vs real k, k={k}',x3[x3.k==k],f'real k + own twins ({mm})','real k',extra='lr+rf')
# 3. GNN transfer
gt=pd.read_csv(f'{E}/gnn_transfer.csv')
for det in gt.detector.unique():
    for mm in ['gpt-4.1-mini','mistral:7b','qwen2.5:7b']:
        test('GNN real+twins vs real',gt[gt.detector==det],f'real + llm_{mm}','real',extra=det)
for tr in gt.train_on.unique():
    s=gt[gt.train_on==tr]
    for b in ['tfidf_logreg','gnn_no_timing']:
        A=s[s.detector=='gnn'].groupby('fold').AUPRC.mean(); B=s[s.detector==b].groupby('fold').AUPRC.mean(); diff=A-B
        rows.append(dict(family=f'GNN vs {b}',detector='',a=tr,b=b,metric='AUPRC',n_folds=len(diff),mean_a=A.mean(),mean_b=B.mean(),diff=diff.mean(),
            folds_better=int((diff>0).sum()),p_wilcoxon=wilcoxon(diff).pvalue if diff.abs().sum()>0 else 1,p_ttest=ttest_rel(A,B).pvalue,per_fold=' '.join(f'{x:+.3f}' for x in diff)))
# 4. GNN scarcity (old run: all twins only)
gs=pd.read_csv(f'{E}/gnn_scarcity.csv')
for a in gs.train_on.unique():
    if a!='real k': test('GNN scarcity vs real k',gs,a,'real k',extra='gnn')
    if 'all twins' in a: test('GNN scarcity vs copies',gs,a,'real k + copies (oversample)',extra='gnn')
R=pd.DataFrame(rows)
R['p_holm_in_family']=R.groupby('family').p_wilcoxon.transform(holm)
R.to_csv(OUT,index=False)
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',60); pd.set_option('display.max_rows',500)
print(R[['family','detector','a','metric','mean_a','mean_b','diff','folds_better','p_wilcoxon','p_ttest','p_holm_in_family','per_fold']].round(3).to_string())
