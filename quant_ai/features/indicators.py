"""Pure causal pandas operations on a calendar-aligned price series."""
import numpy as np
import pandas as pd


def _ema_segmented(series, span):
    # Restart EMA after each missing session; full warmup for each segment.
    groups = series.isna().cumsum()
    return series.groupby(groups).transform(lambda x: x.ewm(span=span,adjust=False,min_periods=span).mean()).where(series.notna())


def _wilder(values, window):
    """Initialize with an arithmetic mean, then Wilder recursion; reset on gaps."""
    result=np.full(len(values),np.nan)
    seed=[]
    avg=None
    for j,x in enumerate(values):
        if not np.isfinite(x):
            seed=[]; avg=None
            continue
        if avg is None:
            seed.append(x)
            if len(seed)==window:
                avg=float(np.mean(seed))
        else:
            avg=(avg*(window-1)+x)/window
        if avg is not None:
            result[j]=avg
    return pd.Series(result,index=values.index)


def indicators(price, volume, spec):
    ret=price/price.shift(1)-1
    logret=np.log(price/price.shift(1))
    delta=price.diff()
    gain=_wilder(delta.clip(lower=0),spec.rsi_window)
    loss=_wilder((-delta).clip(lower=0),spec.rsi_window)
    rsi=100-100/(1+gain/loss)
    rsi=rsi.mask((gain==0)&(loss==0),50).mask((gain>0)&(loss==0),100)
    sma_short=price.rolling(spec.short_window).mean()
    sma_long=price.rolling(spec.long_window).mean()
    ema_short=_ema_segmented(price,spec.short_window)
    ema_long=_ema_segmented(price,spec.long_window)
    macd=_ema_segmented(price,spec.macd_fast)-_ema_segmented(price,spec.macd_slow)
    macd_signal=_ema_segmented(macd,spec.macd_signal)
    bb_mid=price.rolling(spec.bollinger_window).mean()
    bb_std=price.rolling(spec.bollinger_window).std(ddof=0)
    # Require all w+1 consecutive price observations, including endpoints.
    momentum=(price/price.shift(spec.momentum_window)-1).where(price.rolling(spec.momentum_window+1).count()==spec.momentum_window+1)
    vol=ret.rolling(spec.volatility_window).std(ddof=1)*np.sqrt(252)
    mean=momentum.rolling(spec.z_window).mean()
    std=momentum.rolling(spec.z_window).std(ddof=0)
    out=pd.DataFrame({"price":price,"volume":volume,"return_1":ret,"log_return_1":logret,
        "sma_short":sma_short,"sma_long":sma_long,"ema_short":ema_short,"ema_long":ema_long,
        "sma_ratio":sma_short/sma_long-1,"macd":macd,"macd_signal":macd_signal,
        "macd_hist":macd-macd_signal,"rsi":rsi,"bb_mid":bb_mid,
        "bb_upper":bb_mid+2*bb_std,"bb_lower":bb_mid-2*bb_std,
        "momentum":momentum,"volatility":vol,"mean_reversion":-(price/bb_mid-1),
        "momentum_ts_z":(momentum-mean)/std.where(std>1e-12)})
    return out.replace([np.inf,-np.inf],np.nan)


CS_FACTORS=("momentum","volatility","mean_reversion","sma_ratio")


def cross_section_z(values, minimum=3):
    """Same-session, finite values only; no constant or undersized universe."""
    result=pd.Series(np.nan,index=values.index,dtype=float)
    valid=values.dropna()
    valid=valid[np.isfinite(valid)]
    if len(valid)<minimum:
        return result
    std=valid.std(ddof=0)
    if not np.isfinite(std) or std<=1e-12:
        return result
    result.loc[valid.index]=(valid-valid.mean())/std
    return result
