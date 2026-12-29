"""Historical and Gaussian loss risk; homogeneous target risk scaling."""
import math
import numpy as np
from scipy.stats import norm
from .domain import ANNUAL_SESSIONS
from .optimization import risk_contribution_fractions


def historical_var_cvar(returns, confidence=0.95):
    """Empirical left quantile of loss and mean of the worst tail probability.
    CVaR (expected shortfall) weights fractional boundary observations.
    Signed losses; a negative VaR means a gain at this sample quantile.
    """
    x = np.asarray(returns,dtype=float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or not 0<confidence<1:
        raise ValueError("Invalid historical risk sample")
    loss = np.sort(-x)
    index = max(0,min(len(loss)-1,math.ceil(confidence*len(loss)-1e-12)-1))
    tail_mass = (1-confidence)*len(loss)
    ordered = loss[::-1]
    full = min(len(loss),int(math.floor(tail_mass)))
    fraction = max(0.,tail_mass-full)
    total = float(ordered[:full].sum())
    if full<len(loss):
        total += fraction*float(ordered[full])
    return float(loss[index]),total/tail_mass


def gaussian_var_cvar(mean_daily, std_daily, confidence=0.95):
    if (not math.isfinite(mean_daily) or not math.isfinite(std_daily)
        or std_daily<0 or not 0<confidence<1):
        raise ValueError("Invalid normal risk parameters")
    z = norm.ppf(confidence)
    return (float(-mean_daily+std_daily*z),
            float(-mean_daily+std_daily*norm.pdf(z)/(1-confidence)))


def portfolio_risk(weights, covariance, returns, confidence):
    """Portfolio-level risk per initial NAV; residual cash earns zero."""
    w,cov,x = (np.asarray(a,dtype=float) for a in (weights,covariance,returns))
    if (w.ndim!=1 or cov.shape!=(len(w),len(w)) or x.ndim!=2 or
        x.shape[1]!=len(w) or len(x)<2 or not all(np.isfinite(a).all() for a in (w,cov,x))):
        raise ValueError("Invalid portfolio risk data")
    variance = max(0.,float(w@cov@w))
    vol = math.sqrt(variance)
    pnl = x@w
    hvar,hcvar = historical_var_cvar(pnl,confidence)
    gvar,gcvar = gaussian_var_cvar(float(pnl.mean()),vol/math.sqrt(ANNUAL_SESSIONS),confidence)
    return {"annual_volatility":vol,"historical_var":hvar,"historical_cvar":hcvar,
            "gaussian_var":gvar,"gaussian_cvar":gcvar,
            "risk_contribution_fractions":risk_contribution_fractions(w,cov).tolist(),
            "scenario_count":len(pnl),"tail_effective_count":len(pnl)*(1-confidence),
            "confidence":confidence}


def risk_scale(risk, spec):
    """Reduce risky sleeve homogeneously. Never increase exposure or borrow."""
    pairs=(("annual_volatility",spec.target_volatility),
           ("historical_var",spec.daily_var_limit),("historical_cvar",spec.daily_cvar_limit))
    factors = {key:min(1.,float(limit)/risk[key]) for key,limit in pairs
               if limit is not None and risk[key]>max(0.,float(limit))}
    return min([1.,*factors.values()]),factors


def risk_violations(risk, spec, tolerance=1e-8):
    limits = (("annual_volatility",spec.target_volatility),
              ("historical_var",spec.daily_var_limit),("historical_cvar",spec.daily_cvar_limit))
    return [key for key,lim in limits if lim is not None and risk[key]>lim+tolerance]
