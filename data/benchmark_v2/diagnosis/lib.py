import sys,warnings,pickle,json; sys.path.insert(0,'.')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from s3paper.metrics import seasonal_naive_scale
PRIOR={'m3':'ets_ad','m4':'ets_n','tourism':'theta'}
def load(p): return pickle.load(open(p+'/paths.pkl','rb'))
class PathPrior:
    """Prior whose one-step forecasts are already computed."""
    name='path'
    def __init__(self,path): self.path=np.asarray(path)
    def clone(self): return PathPrior(self.path)
    def fit(self,y): self.h=pd.Series(y,copy=True); return self
    def fitted_values(self): return pd.Series(self.path[:len(self.h)],index=self.h.index)
    def predict(self,horizon=1):
        i=self.h.index[-1]+pd.offsets.MonthBegin(1) if self.h.index[-1].day==1 else self.h.index[-1]+pd.offsets.MonthEnd(1)
        return pd.Series([self.path[len(self.h)]],index=[i])
    def predict_one(self): return float(self.path[len(self.h)])
    def update(self,t,v=None):
        v=t if v is None else v; i=self.predict().index[0]; self.h.loc[i]=float(v); return self
    def get_params(self): return {}
def table(name,res,base,ds):
    """res, base: mean absolute scaled error per series"""
    res,base=np.array(res),np.array(base); ds=np.array(ds); out=[]
    for d in ('m3','m4','tourism','all'):
        k=np.ones(len(ds),bool) if d=='all' else ds==d; x,b=res[k],base[k]; dif=x-b; nz=dif[np.abs(dif)>1e-12]
        out.append(f"{d}: {dif.mean()/b.mean():+.2%} w{(dif<-1e-12).mean():.0%}/l{(dif>1e-12).mean():.0%} p={wilcoxon(nz).pvalue if len(nz)>5 else 1:.2g}")
    print(f"{name:34s}",' | '.join(out),flush=True)
