"""Immutable, local trusted-artifact model registry with integrity validation."""
from pathlib import Path
from dataclasses import asdict
import hashlib
import json
import os
import re
import shutil
import tempfile
from importlib.metadata import version,PackageNotFoundError
from quant_ai.features.domain import digest,canonical,utc
from .domain import VERSION
from quant_ai.features.pipeline import run_identity


def _sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def feature_digest(run):
    if run_identity(run.snapshot,run.spec,run.engine)!=run.run_id:
        raise ValueError("Feature run identity mismatch")
    return digest([{"symbol":r.symbol,"session":r.session.isoformat(),
                    "decision":utc(r.decision_at).isoformat(),
                    "known":utc(r.known_at).isoformat() if r.known_at else None,"values":r.values}
                   for r in sorted(run.features,key=lambda r:(r.session,r.symbol))])


def training_digest(samples):
    return digest([{"symbol":s.symbol,"session":s.session.isoformat(),"decision":s.decision_at.isoformat(),
                    "known":s.known_at.isoformat(),"window":s.window,"label":s.label,
                    "exit":s.exit_session.isoformat(),"label_known":s.label_known_at.isoformat()} for s in samples])


def versions():
    result={}
    for name in ("numpy","pandas","scikit-learn","joblib","torch","xgboost","lightgbm"):
        try: result[name]=version(name)
        except PackageNotFoundError: pass
    return result


class ModelRegistry:
    def __init__(self,root):
        self.root=Path(root)

    def register(self,model,run,fold):
        import joblib
        self.root.mkdir(parents=True,exist_ok=True)
        work=Path(tempfile.mkdtemp(prefix=".pending-",dir=self.root))
        try:
            artifact=work/"model.joblib"
            joblib.dump(model,artifact,compress=3)
            manifest={"engine":VERSION,"dependencies":versions(),"feature_run_id":run.run_id,
                      "feature_engine":run.engine,"feature_spec":asdict(run.spec),"feature_digest":feature_digest(run),
                      "spec":asdict(model.spec),"selected_features":model.preprocessor.names,
                      "fold":fold.number,"train_start":fold.train_start.isoformat(),
                      "test_start":fold.test_start.isoformat(),"test_end":fold.test_end.isoformat(),
                      "training_cutoff":fold.cutoff.isoformat(),"training_digest":training_digest(fold.train),
                      "train_samples":len(fold.train),"device_used":model.device,
                      "research_only":bool(model.spec.retrospective or run.spec.mode!="strict"),
                      "artifact_sha256":_sha(artifact)}
            model_id=digest(manifest)
            manifest=dict(manifest,model_id=model_id)
            (work/"manifest.json").write_text(canonical(manifest),encoding="utf-8")
            dest=self.root/model_id
            try:
                os.rename(work,dest)
            except OSError:
                if not dest.is_dir(): raise
                if self.manifest(model_id)!=json.loads(canonical(manifest)): raise ValueError("Model identity conflict")
            return model_id
        finally:
            if work.exists(): shutil.rmtree(work)

    def _path(self,model_id):
        if not re.fullmatch(r"[a-f0-9]{64}",model_id):
            raise ValueError("Invalid model ID")
        path=self.root/model_id
        if path.is_symlink(): raise ValueError("Symlink model path not allowed")
        return path

    def manifest(self,model_id):
        path=self._path(model_id)
        if (path/"manifest.json").is_symlink() or (path/"model.joblib").is_symlink():
            raise ValueError("Registry symlink not allowed")
        m=json.loads((path/"manifest.json").read_text(encoding="utf-8"))
        identity={k:v for k,v in m.items() if k!="model_id"}
        if m.get("model_id")!=model_id or digest(identity)!=model_id or _sha(path/"model.joblib")!=m["artifact_sha256"]:
            raise ValueError("Model artifact integrity check failed")
        return m

    def load(self,model_id,*,trusted=False):
        # joblib/pickle can execute code. SHA is integrity, not authentication.
        if not trusted: raise ValueError("Load only explicitly trusted local registry artifacts")
        import joblib
        m=self.manifest(model_id)
        # Exact used dependency versions required for portable checkpoint load.
        current=versions()
        required=["numpy","pandas","scikit-learn","joblib"]
        if m["spec"]["model"] in ("mlp","lstm"): required.append("torch")
        if m["spec"]["model"] in ("xgboost","lightgbm"): required.append(m["spec"]["model"])
        if m["engine"]!=VERSION or any(current.get(k)!=m["dependencies"].get(k) for k in required):
            raise ValueError("Incompatible model engine/dependency versions")
        model=joblib.load(self._path(model_id)/"model.joblib")
        if canonical(asdict(model.spec))!=canonical(m["spec"]) or list(model.preprocessor.names)!=m["selected_features"]:
            raise ValueError("Model metadata mismatch")
        return model,m
