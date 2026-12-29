"""Causal complete-case return estimates and Black-Litterman views."""
from dataclasses import dataclass
import numpy as np
from quant_ai.features.domain import utc
from .domain import ANNUAL_SESSIONS


@dataclass(frozen=True)
class ReturnEstimate:
    symbols: tuple
    rows: np.ndarray
    mean_annual: np.ndarray
    sample_covariance: np.ndarray
    covariance: np.ndarray


def regularized_covariance(returns, shrinkage=0.2, eigen_floor=1e-8):
    """Annualized sample covariance, diagonal shrinkage and eigenvalue floor."""
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite complete return matrix (T,N), T>=2")
    if not 0 <= shrinkage <= 1 or not np.isfinite(eigen_floor) or eigen_floor <= 0:
        raise ValueError("Invalid covariance parameters")
    centered = x - x.mean(axis=0)
    sample = centered.T @ centered / (len(x)-1) * ANNUAL_SESSIONS
    shrunk = (1-shrinkage)*sample + shrinkage*np.diag(np.diag(sample))
    eig, vectors = np.linalg.eigh((shrunk + shrunk.T)/2)
    cov = (vectors * np.maximum(eig, eigen_floor)) @ vectors.T
    return sample, (cov+cov.T)/2


def estimate_returns(context, spec):
    """Uses only the bounded history supplied by BacktestEngine, never labels."""
    symbols = tuple(context.universe)
    observations = context.history
    dates = [r.session for r in observations]
    if dates != sorted(set(dates)) or len(dates)>spec.lookback:
        raise ValueError("Invalid causal return window")
    rows = []
    for row in observations:
        if row.session > context.session or utc(row.known_at)>utc(context.cutoff):
            raise ValueError("Future return observation in risk window")
        values = dict(row.returns)
        if len(row.returns)!=len(symbols) or set(values)!=set(symbols):
            raise ValueError("Incomplete return observation")
        rows.append([values[s] for s in symbols])
    if len(rows)<spec.min_observations:
        return None
    x = np.asarray(rows,dtype=float)
    sample, cov = regularized_covariance(x,spec.shrinkage,spec.eigen_floor)
    return ReturnEstimate(symbols,x,x.mean(axis=0)*ANNUAL_SESSIONS,sample,cov)


def expected_excess(predictions, horizon, annual_rf):
    """Convert OOS h-session simple-return forecast to annual arithmetic excess.
    A linear approximation, not a compounded return or probability conversion.
    """
    if type(horizon) is not int or horizon<1:
        raise ValueError("Invalid prediction horizon")
    y = np.asarray(predictions,dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite forecast")
    rf_daily = np.expm1(np.log1p(float(annual_rf))/ANNUAL_SESSIONS)
    return (y/horizon-rf_daily)*ANNUAL_SESSIONS


def black_litterman(covariance, reference_weights, view_matrix, views,
                    risk_aversion=4.0, tau=0.05, confidence=0.5):
    """Gaussian BL posterior of annual excess mean; also mean uncertainty.
    The reference portfolio can be a proxy (no market-cap data required).
    """
    cov = np.asarray(covariance,dtype=float)
    w = np.asarray(reference_weights,dtype=float)
    p = np.asarray(view_matrix,dtype=float)
    q = np.asarray(views,dtype=float)
    n = len(w)
    if (cov.shape!=(n,n) or p.ndim!=2 or p.shape[1]!=n or q.shape!=(len(p),)
        or len(p)==0 or not all(np.isfinite(a).all() for a in (cov,w,p,q))
        or np.any(w<0) or not np.isclose(w.sum(),1) or
        not risk_aversion>0 or not tau>0 or not 0<confidence<1):
        raise ValueError("Invalid BL inputs")
    if not np.allclose(cov,cov.T) or np.linalg.eigvalsh(cov).min()<=0:
        raise ValueError("BL covariance must be symmetric positive definite")
    prior = risk_aversion*cov@w
    prior_uncertainty = tau*cov
    pv = p@prior_uncertainty@p.T
    # Independent view errors proportional to each view's prior variance.
    omega = np.diag(np.maximum(np.diag(pv),1e-16)*(1-confidence)/confidence)
    system = pv+omega
    gain = np.linalg.solve(system,p@prior_uncertainty).T
    posterior = prior+gain@(q-p@prior)
    uncertainty = prior_uncertainty-gain@p@prior_uncertainty
    uncertainty = (uncertainty+uncertainty.T)/2
    return {"prior":prior,"posterior":posterior,"omega":omega,
            "mean_uncertainty":uncertainty,"predictive_covariance":cov+uncertainty}
