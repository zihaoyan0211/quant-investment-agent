"""Lazy optional model adapters. Neural checkpoints are device-neutral weights."""
import numpy as np
from .preprocess import Preprocessor,array
from .dataset import target


def _classical(spec):
    if spec.model=="baseline":
        from sklearn.dummy import DummyRegressor,DummyClassifier
        return DummyRegressor(strategy="mean") if spec.task=="regression" else DummyClassifier(strategy="prior")
    if spec.model in ("linear","logistic"):
        from sklearn.linear_model import LinearRegression,LogisticRegression
        return LinearRegression() if spec.model=="linear" else LogisticRegression(max_iter=1000,random_state=spec.seed)
    if spec.model=="random_forest":
        from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
        cls=RandomForestRegressor if spec.task=="regression" else RandomForestClassifier
        return cls(n_estimators=60,max_depth=5,min_samples_leaf=5,random_state=spec.seed,n_jobs=1)
    if spec.model=="xgboost":
        from xgboost import XGBRegressor,XGBClassifier
        cls=XGBRegressor if spec.task=="regression" else XGBClassifier
        return cls(n_estimators=60,max_depth=3,learning_rate=.05,subsample=1.,colsample_bytree=1.,
                   random_state=spec.seed,n_jobs=1,tree_method="hist")
    if spec.model=="lightgbm":
        from lightgbm import LGBMRegressor,LGBMClassifier
        cls=LGBMRegressor if spec.task=="regression" else LGBMClassifier
        return cls(n_estimators=60,num_leaves=15,max_depth=4,learning_rate=.05,
                   random_state=spec.seed,n_jobs=1,verbosity=-1,deterministic=True,force_col_wise=True)
    raise ValueError("Unknown model")


def _network(spec,nfeatures):
    import torch
    from torch import nn
    if spec.model=="mlp":
        return nn.Sequential(nn.Linear(nfeatures,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    class LSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm=nn.LSTM(nfeatures,24,batch_first=True)
            self.head=nn.Linear(24,1)
        def forward(self,x):
            seq,_=self.lstm(x)
            return self.head(seq[:,-1,:])
    return LSTMNet()


def neural_healthcheck(timeout=45):
    """Probe native Torch in a child process, so SIGABRT/SIGSEGV is diagnosable."""
    import json
    import platform
    import subprocess
    import sys
    from importlib.metadata import version,PackageNotFoundError
    try:
        installed=version("torch")
    except PackageNotFoundError:
        installed=None
    report={"python":sys.executable,"architecture":platform.machine(),"torch_version":installed}
    try:
        probe=subprocess.run([sys.executable,"-X","faulthandler","-c",
            "import torch,json; x=torch.tensor([1.,2.]); print(json.dumps({'cpu_ok':float(x.sum())==3.,'mps_available':torch.backends.mps.is_available()}))"],
            capture_output=True,text=True,timeout=timeout)
        if probe.returncode==0:
            report.update(json.loads(probe.stdout.strip().splitlines()[-1]),ok=True,returncode=0)
        else:
            report.update(ok=False,returncode=probe.returncode,stderr=probe.stderr[-6000:])
    except (subprocess.TimeoutExpired,OSError,ValueError,IndexError) as exc:
        report.update(ok=False,error=str(exc))
    return report


def resolve_device(request):
    import torch
    available=bool(torch.backends.mps.is_available())
    return "mps" if request in ("auto","mps") and available else "cpu"


def _fit_neural(spec,x,y,device):
    import torch
    from torch import nn
    torch.manual_seed(spec.seed)
    # Local CPU generator for deterministic shuffled minibatches.
    rng=np.random.default_rng(spec.seed)
    net=_network(spec,x.shape[-1]).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    loss_fn=nn.MSELoss() if spec.task=="regression" else nn.BCEWithLogitsLoss()
    # Regression target scaling improves optimization; fitted only on training.
    mean=float(np.mean(y)) if spec.task=="regression" else 0.
    std=float(np.std(y)) if spec.task=="regression" else 1.
    if std<1e-12: std=1.
    yt=(y-mean)/std
    data=x if spec.model=="lstm" else x[:,-1,:]
    for _ in range(spec.epochs):
        for idx in np.array_split(rng.permutation(len(y)),max(1,(len(y)+63)//64)):
            a=torch.as_tensor(data[idx],dtype=torch.float32,device=device)
            b=torch.as_tensor(yt[idx],dtype=torch.float32,device=device).reshape(-1,1)
            opt.zero_grad()
            loss=loss_fn(net(a),b)
            if not torch.isfinite(loss): raise ValueError("Nonfinite training loss")
            loss.backward(); opt.step()
    # Store plain NumPy arrays; don't pickle an MPS tensor / local class.
    weights={k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
    return weights,mean,std


class FittedModel:
    def __init__(self,spec,preprocessor,estimator=None,weights=None,mean=0.,scale=1.,device="cpu"):
        self.spec,self.preprocessor,self.estimator=spec,preprocessor,estimator
        self.weights,self.target_mean,self.target_scale,self.device=weights,mean,scale,device

    def predict_transformed(self,x):
        if not len(x): return np.empty(0)
        if self.weights is None:
            data=x[:,-1,:]
            pred=self.estimator.predict(data) if self.spec.task=="regression" else self.estimator.predict_proba(data)[:,1]
        else:
            import torch
            # Inference on CPU is portable even for a checkpoint trained via MPS.
            net=_network(self.spec,x.shape[-1])
            net.load_state_dict({k:torch.from_numpy(v) for k,v in self.weights.items()})
            net.eval()
            data=x if self.spec.model=="lstm" else x[:,-1,:]
            with torch.inference_mode():
                result=net(torch.as_tensor(data,dtype=torch.float32)).reshape(-1)
                if self.spec.task=="classification": result=torch.sigmoid(result)
                pred=result.numpy()*self.target_scale+self.target_mean
        pred=np.asarray(pred,dtype=float).reshape(-1)
        if not np.isfinite(pred).all(): raise ValueError("Nonfinite predictions")
        return pred

    def predict(self,x):
        return self.predict_transformed(self.preprocessor.transform(x))


def fit(spec,train):
    x=array(train); y=np.asarray([target(s,spec) for s in train],dtype=float)
    if len(y)<spec.min_train_samples: raise ValueError("Insufficient training samples")
    if spec.task=="classification" and len(np.unique(y))!=2:
        raise ValueError("Both classification classes required in training fold")
    prep=Preprocessor().fit(x,y,spec.features,spec.top_k)
    x=prep.transform(x)
    if spec.model in ("mlp","lstm"):
        device=resolve_device(spec.device)
        try:
            weights,mean,scale=_fit_neural(spec,x,y,device)
        except (RuntimeError,NotImplementedError):
            if device!="mps": raise
            device="cpu"
            weights,mean,scale=_fit_neural(spec,x,y,device)
        return FittedModel(spec,prep,weights=weights,mean=mean,scale=scale,device=device)
    model=_classical(spec)
    model.fit(x[:,-1,:],y)
    return FittedModel(spec,prep,estimator=model)
