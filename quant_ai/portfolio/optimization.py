"""Constrained long-only Markowitz, minimum variance, risk budgeting and frontier.

All covariance/mean inputs are annualized. Optimization is of a fixed feasible
risky sleeve; the risk layer can reduce gross exposure afterwards.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog, minimize

TOL = 1e-7


class OptimizationError(ValueError):
    """A solver failed; the allocation layer must not publish its weights."""


@dataclass
class ExposureConstraints:
    symbols: tuple
    gross: float
    caps: np.ndarray
    group_matrix: np.ndarray
    group_limits: np.ndarray
    group_names: tuple

    @classmethod
    def from_specs(cls, symbols, backtest, portfolio):
        symbols = tuple(symbols)
        personal = dict(portfolio.asset_caps)
        caps = np.array([min(float(backtest.max_weight), personal.get(s,1.))
                         for s in symbols])
        groups = tuple(portfolio.groups)
        matrix = np.array([[float(s in g.symbols) for s in symbols] for g in groups],
                          dtype=float).reshape(len(groups),len(symbols))
        limits = np.array([g.limit for g in groups],dtype=float)
        return cls(symbols,float(backtest.gross_limit),caps,matrix,limits,
                   tuple(g.name for g in groups))

    def violations(self, weights, tol=TOL):
        w = np.asarray(weights,dtype=float)
        if w.shape!=self.caps.shape or not np.isfinite(w).all():
            raise ValueError("Invalid weight vector")
        result = []
        if np.any(w < -tol):
            result.append("long_only")
        if w.sum()>self.gross+tol:
            result.append("gross_limit")
        result.extend("asset:"+s for s,x,cap in zip(self.symbols,w,self.caps) if x>cap+tol)
        result.extend("group:"+s for s,x,cap in zip(self.group_names,self.group_matrix@w,
                                                   self.group_limits) if x>cap+tol)
        return result

    def group_exposures(self, weights):
        return dict(zip(self.group_names,(self.group_matrix@weights).tolist()))

    def lp(self, objective, budget=None):
        n = len(self.symbols)
        if n==0:
            return np.zeros(0)
        a = np.vstack([np.ones(n),self.group_matrix])
        b = np.r_[self.gross,self.group_limits]
        res = linprog(np.asarray(objective,dtype=float),A_ub=a,b_ub=b,
                      A_eq=None if budget is None else np.ones((1,n)),
                      b_eq=None if budget is None else [budget],
                      bounds=list(zip(np.zeros(n),self.caps)),method="highs")
        if (not res.success or self.violations(res.x) or
            (budget is not None and abs(res.x.sum()-budget)>TOL)):
            raise OptimizationError("Exposure LP failed: "+str(res.message))
        return np.maximum(res.x,0)

    def maximum_risky_sleeve(self):
        return self.lp(-np.ones(len(self.symbols)))

    def constraints(self, budget, mu=None, floor=None):
        n = len(self.symbols)
        c = [{"type":"eq","fun":lambda w: w.sum()-budget,
              "jac":lambda w: np.ones(n)}]
        if len(self.group_limits):
            c.append({"type":"ineq","fun":lambda w: self.group_limits-self.group_matrix@w,
                      "jac":lambda w: -self.group_matrix})
        if floor is not None:
            c.append({"type":"ineq","fun":lambda w: float(mu@w-floor),
                      "jac":lambda w: mu})
        return c


@dataclass(frozen=True)
class Solution:
    weights: np.ndarray
    objective: float
    iterations: int


def _check(covariance, exposure, initial):
    cov = np.asarray(covariance,dtype=float)
    x = np.asarray(initial,dtype=float)
    n = len(exposure.symbols)
    if (n==0 or cov.shape!=(n,n) or x.shape!=(n,) or not np.isfinite(cov).all()
        or not np.allclose(cov,cov.T) or np.linalg.eigvalsh(cov).min()<=0
        or exposure.violations(x) or x.sum()<=0):
        raise ValueError("Invalid risk matrix or feasible initial allocation")
    return cov,x


def _solve(exposure, start, objective, jacobian, *, mu=None, return_floor=None):
    start = np.asarray(start,dtype=float)
    budget = float(start.sum())
    if len(start)==1:
        if return_floor is not None and float(mu@start)<return_floor-TOL:
            raise OptimizationError("Single asset cannot satisfy return floor")
        return Solution(start.copy(),float(objective(start)),0)
    result = minimize(objective,start,jac=jacobian,method="SLSQP",
                      bounds=list(zip(np.zeros(len(start)),exposure.caps)),
                      constraints=exposure.constraints(budget,mu,return_floor),
                      options={"maxiter":400,"ftol":1e-12})
    w = np.asarray(result.x,dtype=float)
    if (not result.success or not np.isfinite(w).all() or exposure.violations(w)
        or abs(w.sum()-budget)>TOL or
        (return_floor is not None and float(mu@w)<return_floor-TOL)):
        raise OptimizationError("SLSQP failed: "+str(result.message))
    return Solution(np.maximum(w,0),float(objective(w)),int(result.nit))


def minimum_variance(covariance, exposure, initial, *, mu=None, return_floor=None):
    cov,x = _check(covariance,exposure,initial)
    scale = max(float(np.abs(cov).max()),1e-12)
    scaled = cov/scale
    return _solve(exposure,x,lambda w: float(w@scaled@w),
                  lambda w: 2*scaled@w,mu=mu,return_floor=return_floor)


def mean_variance(expected_excess, covariance, exposure, initial,
                  risk_aversion=4.0, previous=None, turnover_penalty=0.0):
    """Maximize w'mu - lambda/2*w'Sigma*w - k*||w-w_prev||²."""
    cov,x = _check(covariance,exposure,initial)
    mu = np.asarray(expected_excess,dtype=float)
    prev = np.zeros(len(x)) if previous is None else np.asarray(previous,dtype=float)
    if (mu.shape!=x.shape or prev.shape!=x.shape or not np.isfinite(mu).all()
        or not np.isfinite(prev).all() or not risk_aversion>0 or turnover_penalty<0):
        raise ValueError("Invalid MVO parameters")
    scale = max(float(np.abs(mu).max()),risk_aversion*float(np.abs(cov).max()),
                turnover_penalty,1e-10)
    def objective(w):
        return float((-mu@w + risk_aversion/2*(w@cov@w)
                      + turnover_penalty*np.sum((w-prev)**2))/scale)
    def jacobian(w):
        return (-mu+risk_aversion*cov@w+2*turnover_penalty*(w-prev))/scale
    return _solve(exposure,x,objective,jacobian)


def risk_contribution_fractions(weights, covariance):
    w,cov = np.asarray(weights,dtype=float),np.asarray(covariance,dtype=float)
    variance = float(w@cov@w)
    if variance<=0:
        return np.zeros_like(w)
    return w*(cov@w)/variance


def risk_parity(covariance, exposure, initial, budgets):
    """Minimize squared risk-budget errors on the constrained risky sleeve.
    The constrained problem is nonconvex: audit deviations, no guarantee of
    exact parity or global optimality. Multiple deterministic starts.
    """
    cov,x = _check(covariance,exposure,initial)
    b = np.asarray(budgets,dtype=float)
    if b.shape!=x.shape or not np.isfinite(b).all() or np.any(b<=0):
        raise ValueError("Risk budgets must be finite and positive")
    b = b/b.max()
    b = b/b.sum()
    def objective(w):
        rc = risk_contribution_fractions(w,cov)
        return float(np.sum((rc-b)**2))
    def jac(w):
        m = cov@w
        var = float(w@m)
        contributions = w*m
        j = (np.diag(m)+w[:,None]*cov)/var - np.outer(contributions,2*m)/(var**2)
        return 2*j.T@(contributions/var-b)
    starts = [x]
    equal = np.full(len(x),x.sum()/len(x))
    if not exposure.violations(equal):
        starts.append(equal)
    try:
        starts.append(minimum_variance(cov,exposure,x).weights)
    except OptimizationError:
        pass
    answers = []
    for start in starts:
        try:
            answers.append(_solve(exposure,start,objective,jac))
        except OptimizationError:
            continue
    if not answers:
        raise OptimizationError("Risk-budget solver failed on all starts")
    return min(answers,key=lambda a:a.objective)


def efficient_frontier(expected_excess, covariance, exposure, initial, points=7):
    """Upper efficient branch from minimum variance to maximum feasible return.
    Fixed risky sleeve, excludes later risk scaling/rebalance deadband.
    """
    mu = np.asarray(expected_excess,dtype=float)
    cov,x = _check(covariance,exposure,initial)
    if mu.shape!=x.shape or not np.isfinite(mu).all() or points<2:
        raise ValueError("Invalid efficient frontier inputs")
    start = minimum_variance(cov,exposure,x).weights
    end = exposure.lp(-mu,budget=float(x.sum()))
    lo,hi = float(mu@start),float(mu@end)
    if hi<lo-TOL:
        raise OptimizationError("Inconsistent efficient frontier endpoints")
    # The return-maximizing endpoint is also optimized for min variance
    # among portfolios attaining the (possibly tied) return maximum.
    returns = np.linspace(lo,hi,points) if hi-lo>1e-10 else [lo]
    result = []
    for goal in returns:
        blend = (goal-lo)/(hi-lo) if hi-lo>1e-10 else 0.
        seed = start*(1-blend)+end*blend
        solution = minimum_variance(cov,exposure,seed,mu=mu,return_floor=float(goal))
        w = solution.weights
        result.append({"target_excess_return":float(goal),"annual_excess_return":float(mu@w),
                       "annual_volatility":float(np.sqrt(w@cov@w)),
                       "weights":dict(zip(exposure.symbols,w.tolist()))})
    return result
