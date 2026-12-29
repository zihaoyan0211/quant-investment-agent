"""Daily NAV performance, with explicit undefined-ratio behavior."""
import math
import statistics


def performance(points,initial_cash,annual_rf=0):
    if not points or points[0].nav!=initial_cash: raise ValueError("Expected initial cash NAV point")
    nav=[float(p.nav) for p in points]
    # first snapshot is initial cash (no trade); first session has no return
    returns=[b/a-1 for a,b in zip(nav,nav[1:])]
    peak=nav[0]; dd=[]
    for n in nav:
        peak=max(peak,n); dd.append(n/peak-1)
    n=len(returns); cumulative=nav[-1]/nav[0]-1
    cagr=(nav[-1]/nav[0])**(252/n)-1 if n else None
    rf=(1+float(annual_rf))**(1/252)-1
    excess=[r-rf for r in returns]
    std=statistics.stdev(returns) if n>=2 else None
    downside=math.sqrt(sum(min(0,r)**2 for r in excess)/n) if n else 0.
    sharpe=statistics.mean(excess)/std*math.sqrt(252) if std is not None and std>1e-12 else None
    sortino=statistics.mean(excess)/downside*math.sqrt(252) if n>=2 and downside>1e-12 else None
    mdd=min(dd)
    return {"sessions":len(points),"return_observations":n,"cumulative_return":cumulative,
            "annualized_return":cagr,"annualized_volatility":std*math.sqrt(252) if std is not None else None,
            "sharpe":sharpe,"sortino":sortino,"calmar":cagr/abs(mdd) if cagr is not None and mdd<-1e-12 else None,
            "max_drawdown":mdd,"total_turnover":sum(float(p.turnover) for p in points),
            "daily_returns":returns,"drawdowns":dd}
