"""Operator-curated sources: request bodies may refer to IDs, never paths or SQL."""
from dataclasses import dataclass
from pathlib import Path
import re
import json
from quant_ai.features.demo import demo_snapshot
from quant_ai.features.domain import FeatureSpec
from quant_ai.features.pipeline import build_features
from quant_ai.agent.tools import checked_json

@dataclass(frozen=True)
class Source:
    id: str
    label: str
    kind: str
    sessions: int=100
    horizon: int=3
    feature_run_id: str=""
    report: str=""
    registry: str=""
    tracking_db: str=""
    allow_compute: bool=False

    def __post_init__(self):
        if not re.fullmatch(r"[a-z0-9_-]{1,40}",self.id) or self.kind not in ("demo","database"):
            raise ValueError("Invalid catalog entry")
        if self.kind=="database" and not re.fullmatch(r"[a-f0-9]{64}",self.feature_run_id):
            raise ValueError("Database source requires strict FeatureRun ID")
        if self.kind=="demo" and not (2<=self.sessions<=500 and 1<=self.horizon<=20):
            raise ValueError("Demo scope invalid")
        if bool(self.report)!=bool(self.registry):
            raise ValueError("Review report and registry must be supplied together")

    def load_run(self):
        if self.kind=="demo":
            return build_features(demo_snapshot(self.sessions),FeatureSpec(horizon=self.horizon))
        from quant_ai.market_data.config import MarketSettings
        from quant_ai.market_data.db import make_sessions
        from quant_ai.ml.dataset import load_feature_run
        sessions=make_sessions(MarketSettings.from_env().database_url)
        try: return load_feature_run(sessions,self.feature_run_id)
        finally: sessions.kw["bind"].dispose()

    def public(self):
        return {"id":self.id,"label":self.label,"kind":self.kind,
                "review":bool(self.report),"compute":self.allow_compute}

def load_catalog(project, path=None):
    project=Path(project).resolve()
    raw=json.loads(Path(path).read_text()) if path else [
        {"id":"demo","label":"Synthetic 100-session research","kind":"demo",
         "report":"artifacts/m07_grid.json","registry":"artifacts/m07_registry",
         "tracking_db":"artifacts/m07_experiments.db","allow_compute":True}
    ]
    sources={}
    for item in raw:
        item=dict(item)
        for key in ("report","registry","tracking_db"):
            if item.get(key):
                item[key]=str((project/item[key]).resolve())
        s=Source(**item)
        if s.id in sources: raise ValueError("Duplicate catalog ID")
        sources[s.id]=s
    return sources
