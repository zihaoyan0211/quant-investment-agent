"""Typed, operator-scoped adapters to Modules 02–07. No arbitrary tool args or execution."""
from contextlib import closing
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
import json
import sqlite3
from quant_ai.features.domain import digest, canonical, utc
from quant_ai.features.evaluation import daily_ic, summarize_ic
from quant_ai.ml.registry import ModelRegistry, feature_digest
from quant_ai.backtest.domain import BacktestSpec
from quant_ai.backtest.engine import serial
from quant_ai.portfolio.domain import PortfolioSpec
from quant_ai.portfolio.risk import historical_var_cvar
from quant_ai.research.domain import ResearchSpec, SearchSpace
from quant_ai.research.service import configuration, nested_research
from quant_ai.research.splits import nested_folds
from quant_ai.research.tracking import ResearchTracker

READ_TOOLS = ("market_snapshot", "factor_ic", "registry_manifest", "backtest_summary",
              "portfolio_risk", "research_experiment")
COMPUTE_TOOL = "run_nested_research"
SOURCES = {
    "market_snapshot":"M02 OHLCV / M03 frozen Snapshot",
    "factor_ic":"M03 daily_ic / summarize_ic (ex-post; matured labels only)",
    "registry_manifest":"M04 ModelRegistry.manifest (no pickle deserialization)",
    "backtest_summary":"M05 strict OOS BacktestEngine reports",
    "portfolio_risk":"M06 historical_var_cvar / M07 ledger stress",
    "research_experiment":"M07 nested_research report / ResearchTracker events",
}

def checked_json(path):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 50_000_000:
        raise ValueError("Expected operator-selected regular JSON file <=50 MB")
    value = json.loads(path.read_text(encoding="utf-8"))
    canonical(value)
    return value

def check_id(data, key):
    if data.get(key) != digest({k:v for k,v in data.items() if k != key}):
        raise ValueError("Content identity mismatch: " + key)

def verify_research(report, run):
    """Integrity and linkage, not authenticity: operator must trust the file source."""
    check_id(report, "report_id")
    cfg = report["configuration"]
    fh = feature_digest(run)
    if (run.spec.mode != "strict" or report["research_only"] is not True
            or cfg["engine"] != "m07-v1" or cfg["feature_run_id"] != run.run_id
            or cfg["feature_digest"] != fh
            or report["synthetic_input"] != all(i.source == "fixture" for i in run.snapshot.instruments)):
        raise ValueError("Research report not bound to this strict FeatureRun")
    blocks = nested_folds(len(run.snapshot.sessions), ResearchSpec(**cfg["research"]))
    if len(blocks) != len(report["folds"]):
        raise ValueError("Unexpected outer fold count")
    for block, f in zip(blocks, report["folds"]):
        outer = block.outer
        start = run.snapshot.sessions[outer.start].day.isoformat()
        end = run.snapshot.sessions[outer.stop-1].day.isoformat()
        if f["fold"] != outer.number:
            raise ValueError("Invalid fold order")
        for key in ("outer_report", "benchmark_report"):
            bt = f[key]
            check_id(bt,"backtest_id")
            m = bt["manifest"]
            if (bt["research_only"] is not True or bt["retrospective"] is not False
                    or bt["synthetic_input"] != report["synthetic_input"] or m["engine"] != "m05-v1"
                    or m["feature_run_id"] != run.run_id or m["feature_digest"] != fh
                    or m["start"] != start or m["end"] != end):
                raise ValueError("Backtest provenance mismatch")
        m = f["outer_report"]["manifest"]
        proof = f["outer_model"]
        if (m["strategy"] != "ml" or m.get("allocation_engine") != "m06-v1"
                or m["model_ids"] != [proof["model_id"]] or proof["test_start"] != start
                or proof["test_end"] != end or f["benchmark_report"]["manifest"]["strategy"] != "buy_hold"):
            raise ValueError("OOS model/allocator mismatch")
    last = report["folds"][-1]["outer_report"]["manifest"]["end"]
    return date.fromisoformat(last)

class ResearchTools:
    """One in-process session; the model sees none of these capabilities directly."""
    def __init__(self, run, registry, audit, directory, *, report=None, tracking_db=None,
                 compute=False, cfg=None, space=None, bt=None, portfolio=None):
        if run.spec.mode != "strict":
            raise ValueError("Module 08 requires strict FeatureRun")
        if not 2 <= len(run.snapshot.sessions) <= 500 or len(run.snapshot.instruments) > 25:
            raise ValueError("Agent research budget: 2..500 sessions, <=25 instruments")
        self.run, self.audit, self.directory = run, audit, Path(directory)
        self.registry = registry
        self.report, self.tracking_db = report, tracking_db
        self.compute = compute
        self.cfg = cfg or ResearchSpec(search="random",trials=2,simulations=100)
        self.space = space or SearchSpace()
        self.bt = bt or BacktestSpec(max_weight=".35",price_mode="raw_fixture"
                                    if run.spec.basis=="vendor_close" else "adjusted_units")
        self.portfolio = portfolio or PortfolioSpec(lookback=30,min_observations=20)
        self.calls = 0
        self.used = set()
        self.approved = False
        self.plan = None
        if compute:
            if report is not None or registry.root != self.directory/"registry" or tracking_db is not None:
                raise ValueError("Compute must use new session-local registry and tracker")
            blocks = nested_folds(len(run.snapshot.sessions),self.cfg)
            n = len(self.space.candidates())
            trials = n if self.cfg.search=="grid" else min(n,self.cfg.trials) if self.cfg.search=="random" else self.cfg.trials
            if (len(blocks)>5 or trials>8 or self.cfg.inner_folds>3 or self.cfg.simulations>1000
                    or len(self.cfg.cost_multipliers)>4 or self.bt.retrospective):
                raise ValueError("Compute budget exceeded")
            # No undeclared corporate action inputs in this bounded assistant.
            self.end = run.snapshot.sessions[blocks[-1].outer.stop-1].day
        else:
            if report is None:
                raise ValueError("Review requires verified Module 07 report")
            self.end = verify_research(report, run)

    def scope(self):
        return {"feature_run_id":self.run.run_id,"feature_digest":feature_digest(self.run),
                "mode":"compute" if self.compute else "review","end":self.end.isoformat(),
                "report_id":None if self.compute else self.report["report_id"],
                "configuration":configuration(self.run,self.cfg,self.space,self.bt,self.portfolio) if self.compute else None,
                "policy":{"broker":False,"max_tool_calls":7 if self.compute else 6,
                          "requires_approval":self.compute,"market_source":"frozen strict snapshot"}}

    def bind(self, plan):
        if self.plan is not None:
            raise ValueError("Plan already locked")
        self.plan = plan

    def approve(self, token):
        if not self.compute or self.plan is None or self.approved or token != self.plan["plan_id"]:
            self.audit.emit("approval_denied", {"reason":"invalid or absent approval"})
            return False
        # Only called by graph's human-resume node. No tool can grant permission.
        self.audit.emit("approval_granted", {"plan_id":token})
        self.approved = True
        return True

    def call(self, name):
        allowed = name in READ_TOOLS or (name == COMPUTE_TOOL and self.compute and self.approved)
        if (not allowed or self.plan is None or name not in self.plan["tools"] or name in self.used
                or self.calls >= self.plan["scope"]["policy"]["max_tool_calls"]
                or (self.compute and not self.approved)
                or (name in READ_TOOLS and self.report is None)):
            self.audit.emit("tool_denied", {"tool":str(name)[:100]})
            raise PermissionError("Tool not permitted by locked plan, approval or budget")
        self.used.add(name)
        self.calls += 1
        self.audit.emit("tool_started", {"tool":name,"plan_id":self.plan["plan_id"]})
        try:
            method = {
                "market_snapshot":self.market, "factor_ic":self.factor,
                "registry_manifest":self.models, "backtest_summary":self.backtests,
                "portfolio_risk":self.risk, "research_experiment":self.research,
                COMPUTE_TOOL:self.execute,
            }[name]
            payload = method()
            record = {"tool":name,"source":SOURCES.get(name,"M07 nested_research"),
                      "scope_end":self.end.isoformat(),"payload":serial(payload)}
            record["evidence_id"] = digest(record)
            self.audit.emit("tool_completed", {"tool":name,"evidence_id":record["evidence_id"]})
            return record
        except Exception as exc:
            self.audit.emit("tool_failed", {"tool":name,"error_type":type(exc).__name__})
            raise

    def market(self):
        # Use frozen M02 BarObservation, not a live provider/revised latest data.
        days = {s.day:s.close_at+timedelta(minutes=self.run.spec.decision_delay_minutes)
                for s in self.run.snapshot.sessions if s.day <= self.end}
        rows = [o for o in self.run.snapshot.observations if o.bar.session in days]
        available = [o for o in rows if utc(o.observed_at) <= days[o.bar.session]]
        by_symbol=[]
        for i in sorted(self.run.snapshot.instruments,key=lambda x:x.symbol):
            bars=sorted((o.bar for o in available if o.instrument==i),key=lambda b:b.session)
            by_symbol.append({"symbol":i.symbol,"available_count":len(bars),
                              "first_session":bars[0].session.isoformat() if bars else None,
                              "last_session":bars[-1].session.isoformat() if bars else None,
                              "last_ohlcv":serial({"open":bars[-1].open,"high":bars[-1].high,"low":bars[-1].low,
                                                   "close":bars[-1].close,"volume":bars[-1].volume,
                                                   "adjusted_close":bars[-1].adjusted_close}) if bars else None})
        return {"by_symbol":by_symbol,"run_id":self.run.run_id,"sessions":len(days),"symbols":sorted(i.symbol for i in self.run.snapshot.instruments),
                "expected_bars":len(days)*len(self.run.snapshot.instruments),"eligible_bars":len(available),
                "late_bars":len(rows)-len(available),"missing_bars":len(days)*len(self.run.snapshot.instruments)-len(rows),
                "source":self.run.snapshot.instruments[0].source,"basis":self.run.spec.basis,
                "first_session":min(days).isoformat(),"last_session":self.end.isoformat()}

    def factor(self):
        cutoff = next(s.close_at for s in self.run.snapshot.sessions if s.day==self.end)+timedelta(
            minutes=self.run.spec.decision_delay_minutes)
        factor = self.plan["intent"]["factor"]
        features = tuple(f for f in self.run.features if f.session <= self.end)
        labels = tuple(l for l in self.run.labels if l.exit_session<=self.end and l.known_at<=cutoff)
        rows = daily_ic(features, labels, factor, minimum=self.run.spec.min_cross_section,require_known=True)
        return {"factor":factor,"label_cutoff":cutoff.isoformat(),"eligible_labels":len(labels),
                "summary":summarize_ic(rows),"usage":"descriptive ex-post only; never fed into selection or fitting"}

    def models(self):
        results=[]
        for f in self.report["folds"]:
            p=f["outer_model"]
            m=self.registry.manifest(p["model_id"])
            if (m["research_only"] is not False or m["feature_run_id"]!=self.run.run_id
                    or m["feature_digest"]!=feature_digest(self.run) or m["feature_engine"]!=self.run.engine
                    or any(m[k]!=p[k] for k in ("test_start","test_end","training_cutoff","training_digest","train_samples"))):
                raise ValueError("Model manifest mismatch")
            results.append({"fold":f["fold"],"model_id":m["model_id"],"model":m["spec"]["model"],
                            "task":m["spec"]["task"],"selected_features":m["selected_features"],
                            "training_cutoff":m["training_cutoff"],"test_start":m["test_start"],
                            "test_end":m["test_end"],"train_samples":m["train_samples"],
                            "training_digest":m["training_digest"],"artifact_sha256":m["artifact_sha256"]})
        return {"models":results,"scope":"manifest integrity only; no joblib load during review"}

    def backtests(self):
        rows=[]
        for f in self.report["folds"]:
            bt=f["outer_report"]; bench=f["benchmark_report"]
            metrics={k:bt["metrics"][k] for k in ("cumulative_return","sharpe","sortino","calmar","max_drawdown",
                                               "total_turnover","fees","slippage_cost","return_observations")}
            rows.append({"fold":f["fold"],"backtest_id":bt["backtest_id"],"benchmark_id":bench["backtest_id"],
                         "start":bt["manifest"]["start"],"end":bt["manifest"]["end"],"metrics":metrics,
                         "benchmark_return":bench["metrics"]["cumulative_return"]})
        return {"folds":rows,"scope":"independent cash resets, not continuous NAV"}

    def risk(self):
        rows=[]
        for f in self.report["folds"]:
            b=f["outer_report"]; r=b["realized_risk"]; confidence=r["confidence"]
            var,cvar=historical_var_cvar(b["metrics"]["daily_returns"],confidence)
            if abs(var-r["historical_var"])>1e-10 or abs(cvar-r["historical_cvar"])>1e-10:
                raise ValueError("M06 realized risk disagrees with recomputation")
            nav=b["nav"][-1]
            total=Decimal(nav["nav"])
            weights={p["symbol"]:float(Decimal(p["units"])*Decimal(p["mark"])/total) for p in nav["positions"]}
            rows.append({"fold":f["fold"],"confidence":confidence,"end_cash_weight":float(Decimal(nav["cash"])/total),
                         "end_asset_weights":weights,"end_gross_exposure":sum(abs(w) for w in weights.values()),"historical_var":var,"historical_cvar":cvar,
                         "observations":len(b["metrics"]["daily_returns"]),
                         "effective_tail_count":len(b["metrics"]["daily_returns"])*(1-confidence),
                         "risk_decisions":len(b["risk_decisions"]),
                         "solver_failures":sum(d["reason"]=="solver_failure_cash" for d in b["risk_decisions"])})
        stress=[{"fold":r["fold"],"session":r["session"],
                 "returns":{k:v["return"] for k,v in r["scenarios"].items()}} for r in self.report["stress"]["folds"]]
        return {"folds":rows,"stress":stress,"scope":"ex-post signed daily loss, static stress, not forecast"}

    def research(self):
        r=self.report
        tracker={"status":"not_supplied"}
        if self.tracking_db is not None:
            p=Path(self.tracking_db)
            if not p.is_file() or p.is_symlink():
                raise ValueError("Tracking database must be an existing regular file")
            with closing(sqlite3.connect(p.resolve().as_uri()+"?mode=ro",uri=True)) as db:
                matches=db.execute("SELECT experiment_id, configuration FROM research_experiments WHERE status='completed' AND report_id=?",
                                   (r["report_id"],)).fetchall()
                if not matches:
                    raise ValueError("No completed tracker experiment for report")
                # Identical deterministic runs may share a report ID.
                verified=[]
                for exp,config in matches:
                    if json.loads(config)!=r["configuration"]:
                        raise ValueError("Tracker configuration mismatch")
                    events=db.execute("SELECT kind,outer_fold,payload FROM research_events WHERE experiment_id=? ORDER BY id",(exp,)).fetchall()
                    for f in r["folds"]:
                        kinds=[(k,json.loads(p)) for k,j,p in events if j==f["fold"]]
                        locks=[i for i,(k,p) in enumerate(kinds) if k=="selection_locked" and p==f["selection"]]
                        evals=[i for i,(k,p) in enumerate(kinds) if k=="outer_evaluated" and p["backtest_id"]==f["outer_report"]["backtest_id"]]
                        if len(locks)!=1 or len(evals)!=1 or not locks[0]<evals[0] or not any(k=="inner_trial" for k,p in kinds[:locks[0]]):
                            raise ValueError("Tracker selection/evaluation ordering mismatch")
                    verified.append({"experiment_id":exp,"events":len(events)})
                tracker={"status":"matched","experiments":verified}
        return {"report_id":r["report_id"],"oos":r["oos_summary"],"benchmark":r["buy_hold_summary"],
                "cost_sensitivity":[{"multiplier":s["multiplier"],"delta_vs_base":s["delta_vs_base"],
                     "return":s["summary"]["fold_reset_compounded_return"]} for s in r["cost_sensitivity"]],
                "bootstrap":r["resampling"]["moving_block_bootstrap"],
                "regimes":r["regime_analysis"]["groups"],"selection_stability":r["selection_stability"],
                "reserved_holdout":r["reserved_holdout"],"tracker":tracker,"limitations":r["limitations"]}

    def execute(self):
        self.tracking_db=self.directory/"research.db"
        tracker=ResearchTracker(self.tracking_db,configuration(self.run,self.cfg,self.space,self.bt,self.portfolio))
        try:
            r=nested_research(self.run,self.registry,self.cfg,self.space,self.bt,self.portfolio,tracker)
            verify_research(r,self.run)
            with (self.directory/"nested_report.json").open("x",encoding="utf-8") as f:
                json.dump(r,f,indent=2,allow_nan=False)
            tracker.finish("completed",r["report_id"])
            self.report=r
            return {"report_id":r["report_id"],"experiment_id":tracker.id,"folds":len(r["folds"])}
        except BaseException:
            tracker.finish("failed")
            raise
        finally:
            tracker.close()
