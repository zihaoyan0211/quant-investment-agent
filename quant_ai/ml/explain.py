"""Optional model-agnostic SHAP in selected, transformed feature space."""
import numpy as np
from .preprocess import array


def explain(model,train,test,max_rows=5,background_rows=12):
    import shap
    if not 1<=max_rows<=20 or not 1<=background_rows<=32:
        raise ValueError("Invalid explanation limits")
    if not train or not test: raise ValueError("SHAP needs train and OOS samples")
    indices=np.linspace(0,len(train)-1,min(background_rows,len(train)),dtype=int)
    bg=model.preprocessor.transform(array([train[i] for i in indices]))
    x=model.preprocessor.transform(array(test[:max_rows]))
    if model.spec.model!="lstm":
        bg=bg[:,-1:,:]; x=x[:,-1:,:]
    shape=x.shape[1:]
    names=[f"{name}@lag{shape[0]-1-t}" for t in range(shape[0]) for name in model.preprocessor.names]
    predict=lambda a:model.predict_transformed(np.asarray(a,dtype=float).reshape((-1,*shape)))
    background=bg.reshape(len(bg),-1); data=x.reshape(len(x),-1)
    explainer=shap.Explainer(predict,background,algorithm="permutation",feature_names=names,seed=model.spec.seed)
    sv=explainer(data,max_evals=2*len(names)+1)
    values=np.asarray(sv.values,dtype=float)
    return {"space":"train-fitted standardized selected features; prediction output units",
            "rows":len(x),"background_rows":len(bg),"mean_abs_shap":dict(zip(names,np.mean(np.abs(values),axis=0).tolist())),
            "base_values":np.asarray(sv.base_values).tolist(),"values":values.tolist()}
