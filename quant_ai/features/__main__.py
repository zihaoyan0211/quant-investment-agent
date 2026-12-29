import argparse
from dataclasses import asdict
from datetime import date
import json
from .domain import FeatureSpec
from .demo import demo_snapshot
from .pipeline import build_features
from .evaluation import daily_ic,summarize_ic


def main():
    p=argparse.ArgumentParser(description="Research-only daily feature pipeline")
    p.add_argument("command",choices=["demo","build","report"])
    p.add_argument("--symbols",nargs="+")
    p.add_argument("--source",default="yahoo")
    p.add_argument("--start",type=date.fromisoformat)
    p.add_argument("--end",type=date.fromisoformat)
    p.add_argument("--mode",choices=["strict","retrospective"],default="strict")
    p.add_argument("--basis",choices=["vendor_close","adjusted_close"],default="vendor_close")
    p.add_argument("--horizon",type=int,default=1)
    p.add_argument("--factor",default="momentum")
    p.add_argument("--store",action="store_true")
    p.add_argument("--show",type=int,default=0,help="Show up to N recent feature rows")
    p.add_argument("--run-id")
    args=p.parse_args()
    sessions=None
    try:
        if not 0<=args.show<=20: p.error("--show must be between 0 and 20")
        spec=FeatureSpec(basis=args.basis,mode=args.mode,horizon=args.horizon)
        store=None
        if args.command!="demo" or args.store:
            from quant_ai.market_data.config import MarketSettings
            from quant_ai.market_data.db import make_sessions
            from .repository import FeatureStore
            sessions=make_sessions(MarketSettings.from_env().database_url)
            store=FeatureStore(sessions)
        if args.command=="demo":
            run=build_features(demo_snapshot(),spec)
            if args.store: store.publish(run)
        elif args.command=="build":
            if not args.symbols or not args.start or not args.end:
                p.error("build requires --symbols --start --end")
            from quant_ai.market_data.domain import Instrument
            from quant_ai.market_data.repository import MarketRepository
            from quant_ai.market_data.service import MarketDataService
            from quant_ai.market_data.calendar import ExchangeCalendar
            from .service import FeatureService
            instruments=[Instrument(s,args.source,"XNYS","USD") for s in args.symbols]
            run=FeatureService(MarketDataService(MarketRepository(sessions)),ExchangeCalendar("XNYS"),store).run(
                instruments,args.start,args.end,spec,persist=args.store)
        else:
            if not args.run_id: p.error("report requires --run-id")
            snap,spec,engine=store.manifest(args.run_id)
            features=store.features(args.run_id,strict=False)
            labels=store.labels(args.run_id)
            report=summary(args.run_id,spec,features,labels,args.factor,args.show)
            print(json.dumps(report,indent=2,allow_nan=False,default=str))
            return
        print(json.dumps(summary(run.run_id,run.spec,run.features,run.labels,args.factor,args.show),indent=2,allow_nan=False,default=str))
    except (ValueError,KeyError) as exc:
        p.error(str(exc))
    finally:
        if sessions is not None: sessions.kw["bind"].dispose()


def summary(run_id,spec,features,labels,factor,show=0):
    rows=daily_ic(features,labels,factor,spec.min_cross_section,require_known=spec.mode=="strict")
    report={"run_id":run_id,"mode":spec.mode,"basis":spec.basis,"feature_rows":len(features),
            "nonempty_features":sum(any(v is not None for v in r.values.values()) for r in features),
            "label_rows":len(labels),"factor":factor,"ic":summarize_ic(rows),
            "warning":"Synthetic or latest-snapshot research; IC is descriptive, not trading performance."}
    if show: report["recent_features"]=[asdict(r) for r in features[-show:]]
    return report


if __name__=="__main__":
    main()
