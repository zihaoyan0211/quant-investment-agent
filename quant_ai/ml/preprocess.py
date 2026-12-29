"""Train-only median, variance filter, supervised correlation selection, scaling."""
import numpy as np


def array(samples):
    return np.asarray([s.window for s in samples],dtype=float)


class Preprocessor:
    def fit(self,x,y,names,top_k):
        if x.ndim!=3 or len(x)!=len(y) or x.shape[2]!=len(names):
            raise ValueError("Invalid training tensor")
        # Fit on training sequences only. Overlapping windows weight repeated
        # observations; scores computed from last steps of each sample.
        flat=x.reshape(-1,x.shape[-1])
        finite=np.isfinite(flat)
        indices=np.flatnonzero(finite.any(axis=0))
        if not len(indices): raise ValueError("All training features missing")
        med=np.array([np.median(flat[finite[:,j],j]) for j in indices])
        data=np.where(np.isfinite(x[...,indices]),x[...,indices],med)
        last=data[:,-1,:]
        std=last.std(axis=0)
        viable=np.flatnonzero(std>1e-12)
        if not len(viable): raise ValueError("All training features constant")
        scores=[]
        for j in viable:
            corr=0. if np.std(y)<=1e-12 else float(np.corrcoef(last[:,j],y)[0,1])
            scores.append((abs(corr) if np.isfinite(corr) else 0.,int(j)))
        keep=np.array(sorted([j for _,j in sorted(scores,key=lambda p:(-p[0],p[1]))[:top_k]]),dtype=int)
        self.indices=indices[keep]
        self.medians=med[keep]
        selected=data[...,keep].reshape(-1,len(keep))
        self.mean=selected.mean(axis=0)
        scale=selected.std(axis=0)
        self.scale=np.where(scale>1e-12,scale,1.)
        self.names=tuple(names[j] for j in self.indices)
        return self

    def transform(self,x):
        if x.ndim!=3: raise ValueError("Expected (N,T,F)")
        selected=x[...,self.indices]
        result=(np.where(np.isfinite(selected),selected,self.medians)-self.mean)/self.scale
        if not np.isfinite(result).all(): raise ValueError("Nonfinite transformed feature")
        return result
