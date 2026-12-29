"""OOS metrics only; no simulated PnL or Sharpe claims."""
import numpy as np
from .dataset import target


def metrics(samples,pred,spec):
    from sklearn.metrics import (mean_absolute_error,mean_squared_error,r2_score,accuracy_score,
        precision_score,recall_score,f1_score,roc_auc_score,log_loss,balanced_accuracy_score,brier_score_loss)
    mask=np.asarray([s.label is not None for s in samples],dtype=bool)
    p=np.asarray(pred,dtype=float)[mask]
    rows=[s for s in samples if s.label is not None]
    y=np.asarray([target(s,spec) for s in rows],dtype=float)
    if not len(y): return {"n":0}
    result={"n":len(y)}
    if spec.task=="regression":
        result.update(mae=float(mean_absolute_error(y,p)),rmse=float(np.sqrt(mean_squared_error(y,p))),
                      r2=float(r2_score(y,p)) if len(y)>1 and np.std(y)>1e-12 else None,
                      directional_accuracy=float(np.mean((y>0)==(p>0))))
    else:
        predicted=(p>=.5).astype(int)
        both=len(np.unique(y))==2
        result.update(accuracy=float(accuracy_score(y,predicted)),precision=float(precision_score(y,predicted,zero_division=0)),
                      recall=float(recall_score(y,predicted,zero_division=0)),f1=float(f1_score(y,predicted,zero_division=0)),
                      balanced_accuracy=float(balanced_accuracy_score(y,predicted)) if both else None,
                      roc_auc=float(roc_auc_score(y,p)) if both else None,
                      log_loss=float(log_loss(y,np.clip(p,1e-12,1-1e-12),labels=[0,1])),
                      brier=float(brier_score_loss(y,p)))
    # Cross-sectional daily rank/linear association with raw forward returns.
    import pandas as pd
    daily=[]
    for day in sorted({s.session for s in rows}):
        idx=[i for i,s in enumerate(rows) if s.session==day]
        a=p[idx]; b=np.asarray([rows[i].label for i in idx])
        if len(idx)<3 or np.std(a)<=1e-12 or np.std(b)<=1e-12: continue
        pear=float(np.corrcoef(a,b)[0,1])
        rank=float(np.corrcoef(pd.Series(a).rank(),pd.Series(b).rank())[0,1])
        if np.isfinite(pear) and np.isfinite(rank): daily.append((pear,rank))
    result.update(ic_days=len(daily),mean_ic=float(np.mean([a for a,b in daily])) if daily else None,
                  mean_rank_ic=float(np.mean([b for a,b in daily])) if daily else None)
    return result
