import pandas as pd, numpy as np, sys
sys.path.insert(0,'/mnt/project-files/modelo_apuestas')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from scipy.optimize import minimize
d=pd.read_csv('/mnt/project-files/modelo_apuestas/resultados/predicciones_todos_modelos.csv')
d['y']=d.FTR.map({'H':0,'D':1,'A':2}); d=d.dropna(subset=['y'])
bases=['poisson','dixon_coles','poisson_biv','bradley_terry','elo','pi_ratings','xg_tiros','logistica','gbm']
cols=lambda m:[f'{m}_{r}' for r in 'HDA']
allc=[c for m in bases+['mercado_shin'] for c in cols(m)]
d=d.dropna(subset=allc+cols('ensamble_mercado'))
X=lambda df,bs: np.log(np.clip(df[[c for m in bs for c in cols(m)]].values,1e-4,1))
seasons=sorted(d.Season.unique()); test_s=[s for s in seasons if s>=1920]
res={}
def run(name,fn):
    P=[];Y=[]
    for t in test_s:
        tr=d[d.Season<t]; te=d[d.Season==t]
        P.append(fn(tr,te)); Y.append(te.y.values)
    P=np.vstack(P); Y=np.concatenate(Y); res[name]=log_loss(Y,P); print(f'{name:40s} {res[name]:.5f}',flush=True)
B=bases+['mercado_shin']
run('mercado_shin', lambda tr,te: te[cols('mercado_shin')].values)
run('stack LR C=0.1 (actual)', lambda tr,te: LogisticRegression(C=0.1,max_iter=3000).fit(X(tr,B),tr.y).predict_proba(X(te,B)))
for C in (0.01,0.03,1.0):
    run(f'stack LR C={C}', lambda tr,te,C=C: LogisticRegression(C=C,max_iter=3000).fit(X(tr,B),tr.y).predict_proba(X(te,B)))
def wdecay(tr,te,h=2.0):
    age=(te.Season.max()-tr.Season).values//101  # seasons ago
    w=0.5**(age/h)
    return LogisticRegression(C=0.1,max_iter=3000).fit(X(tr,B),tr.y,sample_weight=w).predict_proba(X(te,B))
run('stack LR + peso por recencia', wdecay)
run('stack GBM', lambda tr,te: HistGradientBoostingClassifier(max_iter=150,learning_rate=0.03,max_depth=2).fit(X(tr,B),tr.y).predict_proba(X(te,B)))
# solo mercado + 3 mejores
B2=['mercado_shin','logistica','pi_ratings','dixon_coles']
run('stack LR reducido (mercado+logistica+pi+DC)', lambda tr,te: LogisticRegression(C=0.1,max_iter=3000).fit(X(tr,B2),tr.y).predict_proba(X(te,B2)))
# mezcla lineal óptima mercado/ensamble en log (opinion pooling)
def pool(tr,te):
    lm,le=np.log(tr[cols('mercado_shin')].values),np.log(np.clip(tr[cols('logistica')].values,1e-4,1))
    def f(a): 
        z=a[0]*lm+a[1]*le; p=np.exp(z); p/=p.sum(1,keepdims=True); return log_loss(tr.y,p)
    a=minimize(f,[1,0.1],method='Nelder-Mead').x
    z=a[0]*np.log(te[cols('mercado_shin')].values)+a[1]*np.log(np.clip(te[cols('logistica')].values,1e-4,1)); p=np.exp(z); return p/p.sum(1,keepdims=True)
run('pooling logarítmico mercado+logistica', pool)
# calibración por temperatura del stack actual
def temp(tr,te):
    # entrenar stack en temporadas < t-1, calibrar T en t-1
    last=tr.Season.max(); a=tr[tr.Season<last]; b=tr[tr.Season==last]
    if len(a)==0: return LogisticRegression(C=0.1,max_iter=3000).fit(X(tr,B),tr.y).predict_proba(X(te,B))
    m=LogisticRegression(C=0.1,max_iter=3000).fit(X(a,B),a.y)
    lb=np.log(m.predict_proba(X(b,B)))
    T=minimize(lambda t: log_loss(b.y, (lambda p:p/p.sum(1,keepdims=True))(np.exp(lb/t[0]))), [1.0], method='Nelder-Mead').x[0]
    m=LogisticRegression(C=0.1,max_iter=3000).fit(X(tr,B),tr.y)
    p=np.exp(np.log(m.predict_proba(X(te,B)))/T); return p/p.sum(1,keepdims=True)
run('stack + calibración por temperatura', temp)
# por liga: interacción
def porliga(tr,te):
    out=np.zeros((len(te),3))
    for div in te.Div.unique():
        a=tr[tr.Div==div]; b=te.Div==div
        out[b.values]=LogisticRegression(C=0.1,max_iter=3000).fit(X(a,B),a.y).predict_proba(X(te[b],B))
    return out
run('stack separado por liga', porliga)
pd.Series(res).sort_values().to_csv('/mnt/project-files/modelo_apuestas/resultados/experimentos_ml.csv',header=['log_loss'])
