"""Module 06 adapter: verified OOS signals + bounded history -> M05 targets."""
from dataclasses import asdict
from importlib.metadata import version
import numpy as np
from quant_ai.backtest.domain import D, ZERO, TargetWeight, floor_units
from quant_ai.features.domain import utc, digest
from .domain import PortfolioSpec
from .estimates import estimate_returns, expected_excess, black_litterman
from .optimization import (ExposureConstraints, OptimizationError, mean_variance,
                           minimum_variance, risk_parity, efficient_frontier)
from .risk import portfolio_risk, risk_scale, risk_violations, historical_var_cvar


def mapping(symbols, values):
    return {s:float(v) for s,v in zip(symbols,values)}


class PortfolioAllocator:
    """A stateful allocator, reset by BacktestEngine.begin_run on each run.

    Never receives the full FeatureRun, future price, or label. Prediction
    authenticity is enforced by Engine + Module 04 RegistryStrategy; this layer
    additionally validates prediction-to-signal correspondence.
    """
    requires_strict_ml = True

    def __init__(self, spec=None):
        self.spec = spec or PortfolioSpec()
        self.history_sessions = self.spec.lookback
        self._symbols = None
        self.last_decision = None
        self.frontier_report = None

    def begin_run(self, instruments, backtest, task, feature_run_id):
        symbols = tuple(sorted(i.symbol for i in instruments))
        self.spec.validate_universe(symbols)
        if task not in ("regression","classification"):
            raise ValueError("Invalid registry prediction task")
        if task=="classification" and self.spec.method in ("mean_variance","black_litterman"):
            raise ValueError("Mean-variance/Black-Litterman require OOS regression return forecasts, not probabilities")
        self._symbols,self._task,self._run_id = symbols,task,feature_run_id
        self._counter = -1
        self._last_rebalance = None
        self.last_decision = None
        self.frontier_report = None
        if task=="classification":
            self.frontier_report = {"status":"not_applicable","reason":"No OOS expected-return forecast"}
        elif not self.spec.frontier_points:
            self.frontier_report = {"status":"disabled"}

    def configuration(self):
        return {"portfolio_spec":asdict(self.spec),"numpy":version("numpy"),
                "scipy":version("scipy"),"prediction_task":self._task,
                "forecast_units":"annual arithmetic excess = 252 * (h-session prediction/h - daily rf)",
                "risk_limits":"estimated decision-time target; execution drift evaluated next decision",
                "frontier":"first eligible OOS decision, before risk scaling and rebalancing",
                "solver":"HiGHS linear feasibility and SLSQP constrained optimization"}

    def _validate_predictions(self, signals, context):
        preds = context.predictions
        seen = {}
        for p in preds:
            if (p.symbol in seen or p.symbol not in context.universe or p.research_only
                or p.task!=self._task or p.feature_run_id!=self._run_id
                or p.session!=context.session or utc(p.known_at)>utc(context.cutoff)
                or utc(p.decision_at)>utc(context.cutoff) or utc(p.trained_through)>=utc(context.cutoff)
                or not np.isfinite(p.value) or
                (p.task=="classification" and not 0<=p.value<=1)):
                raise ValueError("Invalid OOS allocation prediction")
            seen[p.symbol] = p
        positive = {s:p for s,p in seen.items() if p.value>(0.5 if p.task=="classification" else 0.)}
        if len(signals)!=len(positive) or set(s.symbol for s in signals)!=set(positive):
            raise ValueError("Allocation signals do not match verified OOS predictions")
        for s in signals:
            if s.score!=positive[s.symbol].value or s.model_id!=positive[s.symbol].model_id:
                raise ValueError("Allocation signal has invalid provenance")
        return positive

    def _rounded(self, w, backtest, exposure):
        # Strict Decimal target caps: optimizers allow small numerical errors.
        # Clamp negative/over-cap values, then scale down rather than renormalize
        # up; round towards zero. Group caps checked with the same Decimal math.
        caps = {s:min(backtest.max_weight,D(dict(self.spec.asset_caps).get(s,1.)))
                for s in exposure.symbols}
        result = {s:floor_units(max(ZERO,min(caps[s],D(float(v)))))
                  for s,v in zip(exposure.symbols,w)}
        limits = [(exposure.symbols,backtest.gross_limit)] + [
            (g.symbols,D(g.limit)) for g in self.spec.groups]
        for members,limit in limits:
            total = sum((result.get(s,ZERO) for s in members),ZERO)
            if total>limit:
                factor = limit/total
                for s in members:
                    if s in result:
                        result[s] = floor_units(result[s]*factor)
        if any(sum((result.get(s,ZERO) for s in members),ZERO)>limit
               for members,limit in limits):
            raise OptimizationError("Decimal exposure check failed")
        return result

    def allocate(self, signals, context, backtest):
        if self._symbols is None or tuple(context.universe)!=self._symbols or backtest.retrospective:
            raise ValueError("Allocator must begin a strict registry-backed run")
        self._counter += 1
        cfg = self.spec
        positive = self._validate_predictions(signals,context)
        symbols = self._symbols
        weights_now = {p.symbol:float(p.units*p.mark/context.portfolio.nav)
                       for p in context.portfolio.positions}
        current = np.array([weights_now.get(s,0.) for s in symbols])
        exposure = ExposureConstraints.from_specs(symbols,backtest,cfg)
        history = context.history
        est = estimate_returns(context,cfg)
        current_risk = portfolio_risk(current,est.covariance,est.rows,cfg.confidence) if est else None
        pre_violations = exposure.violations(current)
        if current_risk is not None:
            pre_violations.extend(risk_violations(current_risk,cfg))
        # Assets with a zero cap cannot join the invested sleeve.
        blocked = {s for s,v in cfg.asset_caps if v==0}
        blocked |= {s for g in cfg.groups if g.limit==0 for s in g.symbols}
        candidates = tuple(s for s in symbols if s in positive and s not in blocked)
        pre_violations.extend("ineligible:"+s for s,w in zip(symbols,current)
                              if w>1e-8 and s not in candidates)
        audit = {
            "session":context.session.isoformat(),"cutoff":context.cutoff.isoformat(),
            "feature_run_id":self._run_id,"model_ids":sorted({p.model_id for p in context.predictions}),
            "task":self._task,"prediction_horizon":context.prediction_horizon,
            "positive_signals":list(positive),"eligible":list(candidates),
            "history_count":len(history),"history_start":history[0].session.isoformat() if history else None,
            "history_end":history[-1].session.isoformat() if history else None,
            "history_known_through":max(r.known_at for r in history).isoformat() if history else None,
            "history_digest":digest([{"session":h.session.isoformat(),"known":h.known_at.isoformat(),
                                      "returns":h.returns} for h in history]),
            "symbols":list(symbols),"current_weights":mapping(symbols,current),
            "current_group_exposures":exposure.group_exposures(current),
            "current_risk":current_risk,"current_violations":pre_violations,
            "current_cash_weight":float(context.portfolio.cash/context.portfolio.nav),
            "risk_target_scale":None,"risk_scaling_factors":{},
            "target_weights":mapping(symbols,np.zeros(len(symbols))),
            "target_cash_weight":1.0,"target_group_exposures":exposure.group_exposures(np.zeros(len(symbols))),
            "target_risk":None,"rebalance":True,"reason":None,
        }
        if est is not None:
            audit["annual_sample_covariance"] = est.sample_covariance.tolist()
            audit["annual_covariance"] = est.covariance.tolist()
            audit["historical_annual_mean"] = mapping(symbols,est.mean_annual)

        def finish_cash(reason, error=None):
            audit["reason"] = reason
            audit["rebalance"] = True
            audit["target_weights"] = mapping(symbols,np.zeros(len(symbols)))
            audit["target_cash_weight"] = 1.0
            audit["target_group_exposures"] = exposure.group_exposures(np.zeros(len(symbols)))
            if error:
                audit["optimizer_error"] = str(error)
                audit["optimizer"] = {"status":"failure","error":str(error)}
            if est is not None:
                audit["target_risk"] = portfolio_risk(np.zeros(len(symbols)),est.covariance,est.rows,cfg.confidence)
            audit["target_turnover_estimate"] = float(current.sum())
            audit["effective_weights"] = audit["target_weights"]
            if current.sum()>1e-8:
                self._last_rebalance = self._counter
            self.last_decision = audit
            return ()

        if not candidates:
            return finish_cash("no_eligible_oos_signal")
        if est is None:
            return finish_cash("insufficient_causal_history")
        subset = [symbols.index(s) for s in candidates]
        cov = est.covariance[np.ix_(subset,subset)]
        eligible_exposure = ExposureConstraints.from_specs(candidates,backtest,cfg)
        try:
            initial = eligible_exposure.maximum_risky_sleeve()
            budget = float(initial.sum())
            audit["feasible_risky_budget"] = budget
            if budget<=1e-8:
                return finish_cash("zero_feasible_exposure")
            equal = np.full(len(initial),budget/len(initial))
            if not eligible_exposure.violations(equal):
                initial=equal
            mu = None
            if self._task=="regression":
                mu = expected_excess([positive[s].value for s in candidates],
                                     context.prediction_horizon,backtest.annual_rf)
                audit["annual_oos_excess_mean"] = mapping(candidates,mu)
            if cfg.method=="black_litterman":
                # No market-cap weighting in this project: declared equal-weight proxy.
                bl = black_litterman(cov,np.full(len(candidates),1/len(candidates)),
                                     np.eye(len(candidates)),mu,cfg.risk_aversion,
                                     cfg.bl_tau,cfg.bl_confidence)
                audit["black_litterman"] = {
                    "reference":"equal_weight_proxy",
                    "prior":mapping(candidates,bl["prior"]),
                    "posterior":mapping(candidates,bl["posterior"]),
                    "omega":bl["omega"].tolist(),
                    "mean_uncertainty":bl["mean_uncertainty"].tolist(),
                    "predictive_covariance":bl["predictive_covariance"].tolist(),
                    "optimizer_covariance":"regularized_historical"}
                mu=bl["posterior"]
            if cfg.method in ("mean_variance","black_litterman"):
                solution=mean_variance(mu,cov,eligible_exposure,initial,cfg.risk_aversion,
                                       previous=current[subset],turnover_penalty=cfg.turnover_penalty)
            elif cfg.method=="minimum_variance":
                solution=minimum_variance(cov,eligible_exposure,initial)
            else:
                custom=dict(cfg.risk_budgets)
                budgets=np.array([custom.get(s,1.) for s in candidates])
                budgets=budgets/budgets.max()
                budgets=budgets/budgets.sum()
                solution=risk_parity(cov,eligible_exposure,initial,budgets)
                audit["risk_budget_target"]=mapping(candidates,budgets)
            audit["optimizer"]={"status":"success","scaled_objective":solution.objective,
                                "iterations":solution.iterations}
            # Diagnostic frontier at first successful regression allocation: no
            # label or realized portfolio outcome is used to select that day.
            if self.frontier_report is None and mu is not None and cfg.frontier_points:
                info={"session":context.session.isoformat(),"cutoff":context.cutoff.isoformat(),
                      "symbols":list(candidates),"source_model_ids":audit["model_ids"],
                      "risky_budget":budget,"annual_excess_mean":mapping(candidates,mu),
                      "scope":"fixed feasible risky sleeve before target risk scaling"}
                try:
                    info.update(status="success",points=efficient_frontier(mu,cov,eligible_exposure,
                                                                           initial,cfg.frontier_points))
                except OptimizationError as ex:
                    info.update(status="solver_failure",error=str(ex),points=[])
                self.frontier_report=info
            proposed=np.zeros(len(symbols))
            proposed[subset]=solution.weights
            audit["unscaled_weights"]=mapping(symbols,proposed)
            unscaled_risk=portfolio_risk(proposed,est.covariance,est.rows,cfg.confidence)
            audit["unscaled_risk"]=unscaled_risk
            scale,factors=risk_scale(unscaled_risk,cfg)
            scale *= 1-cfg.exposure_buffer
            audit["exposure_buffer"]=cfg.exposure_buffer
            audit["risk_target_scale"]=scale
            audit["risk_scaling_factors"]=factors
            targets=self._rounded(proposed*scale,backtest,exposure)
            target=np.array([float(targets[s]) for s in symbols])
            target_risk=portfolio_risk(target,est.covariance,est.rows,cfg.confidence)
            if exposure.violations(target) or risk_violations(target_risk,cfg):
                raise OptimizationError("Target failed post-rounding risk check")
            audit["target_weights"]=mapping(symbols,target)
            audit["target_cash_weight"]=max(0.,1-float(target.sum()))
            audit["target_group_exposures"]=exposure.group_exposures(target)
            audit["target_risk"]=target_risk
            drift=float(np.abs(target-current).sum())
            audit["target_turnover_estimate"]=drift
            if cfg.method=="risk_parity":
                actual=np.array(target_risk["risk_contribution_fractions"])[subset]
                audit["risk_budget_achieved"]=mapping(candidates,actual)
                audit["risk_budget_max_abs_error"]=float(np.max(np.abs(actual-budgets))) if target.sum()>0 else None
            due=(self._last_rebalance is None or
                 self._counter-self._last_rebalance>=cfg.rebalance_every)
            entry=current.sum()<=1e-8 and target.sum()>1e-8
            if pre_violations:
                reason="risk_or_eligibility_override"
            elif target.sum()<=1e-8:
                reason="risk_scaled_to_cash"
            elif entry or self._last_rebalance is None:
                reason="initial_entry"
            elif not due:
                reason="hold_interval"
            elif drift<=cfg.drift_threshold:
                reason="hold_deadband"
            else:
                reason="scheduled_rebalance"
            audit["reason"]=reason
            audit["rebalance"]=reason not in ("hold_interval","hold_deadband")
            audit["effective_weights"]=audit["target_weights"] if audit["rebalance"] else audit["current_weights"]
            self.last_decision=audit
            if not audit["rebalance"]:
                return None
            self._last_rebalance=self._counter
            return tuple(TargetWeight(s,targets[s]) for s in symbols if targets[s]>ZERO)
        except (OptimizationError,np.linalg.LinAlgError) as ex:
            # Do not silently use a failed optimizer iterate or fake a risk number.
            return finish_cash("solver_failure_cash",ex)

    def realized_risk(self, returns):
        """Ex-post NAV loss statistics; never used in historical allocation."""
        if not returns:
            return {"historical_var":None,"historical_cvar":None,"observations":0,
                    "confidence":self.spec.confidence}
        var,cvar=historical_var_cvar(returns,self.spec.confidence)
        return {"historical_var":var,"historical_cvar":cvar,"observations":len(returns),
                "confidence":self.spec.confidence,"scope":"ex_post_strategy_NAV_returns"}
