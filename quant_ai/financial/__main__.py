"""Research operator commands; ingestion is never a remotely available tool."""
import argparse,json,os
from pathlib import Path
from datetime import datetime,timezone
from .domain import parse_observation,timestamp
from .store import FinancialStore
from .demo import fixture
from .nlp import search
from .fundamentals import fundamentals
from .sec import parse_companyfacts,fetch_companyfacts
from .overlay import build_overlay

def write(value,path):
    raw=json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)
    if path:
        with Path(path).open("x",encoding="utf-8") as f:f.write(raw)
    else:print(raw)
def main():
    p=argparse.ArgumentParser(description="M11 financial text/fundamentals, research only")
    p.add_argument("--root",default=os.getenv("QUANT_DASHBOARD_ROOT","artifacts/m10"))
    cmd=p.add_subparsers(dest="cmd",required=True)
    cmd.add_parser("demo")
    i=cmd.add_parser("ingest-jsonl");i.add_argument("path")
    rr=cmd.add_parser("rss-import");rr.add_argument("symbol");rr.add_argument("path");rr.add_argument("--source",required=True);rr.add_argument("--observed-at",required=True)
    zz=cmd.add_parser("sentiment");zz.add_argument("--text",required=True);zz.add_argument("--model-dir");zz.add_argument("--device",choices=("auto","mps","cpu"),default="auto")
    s=cmd.add_parser("sec-import");s.add_argument("symbol");s.add_argument("path");s.add_argument("--observed-at",required=True)
    s=cmd.add_parser("sec-fetch");s.add_argument("symbol");s.add_argument("cik")
    for name in ("news","fundamentals"):
        a=cmd.add_parser(name);a.add_argument("symbol");a.add_argument("--as-of",required=True);a.add_argument("--synthetic",action="store_true");a.add_argument("--output")
        if name=="news":a.add_argument("--query",required=True)
    a=cmd.add_parser("overlay");a.add_argument("--source-id",required=True);a.add_argument("--catalog");a.add_argument("--evaluate-as-of");a.add_argument("--output",required=True);a.add_argument("--evaluation-output")
    a=p.parse_args()
    if a.cmd=="sentiment":
        if a.model_dir:
            from .finbert import LocalFinBERT
            write(LocalFinBERT(a.model_dir,a.device).score(a.text),None)
        else:
            from .nlp import sentiment
            write(sentiment(a.text),None)
        return
    if a.cmd in ("demo","ingest-jsonl","rss-import","sec-import","sec-fetch"):
        store=FinancialStore(a.root,create=True)
        if a.cmd=="demo":rows=fixture()
        elif a.cmd=="ingest-jsonl":
            path=Path(a.path)
            if path.stat().st_size>30_000_000:raise ValueError("Input file too large")
            rows=[parse_observation(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]
        elif a.cmd=="rss-import":
            from .providers import RSSArchiveProvider
            rows=RSSArchiveProvider(a.path,a.symbol,a.source,a.observed_at).load()
        elif a.cmd=="sec-import":
            path=Path(a.path)
            if path.stat().st_size>30_000_000:raise ValueError("Input file too large")
            rows=parse_companyfacts(json.loads(path.read_text()),a.symbol,a.observed_at)
        else:
            payload,observed=fetch_companyfacts(a.cik,os.environ.get("SEC_USER_AGENT"))
            rows=parse_companyfacts(payload,a.symbol,observed)
        print(json.dumps({"inserted":store.ingest(rows),"watermark":store.watermark(),"research_only":True}))
    else:
        store=FinancialStore(a.root)
        if a.cmd=="news":write(search(store,a.symbol,a.as_of,a.query,synthetic=a.synthetic),a.output)
        elif a.cmd=="fundamentals":write(fundamentals(store,a.symbol,a.as_of,synthetic=a.synthetic),a.output)
        else:
            from quant_ai.dashboard.catalog import load_catalog
            sources=load_catalog(Path.cwd(),a.catalog or os.environ.get("QUANT_CATALOG"))
            if a.source_id not in sources:raise ValueError("Unknown source ID")
            if a.evaluate_as_of and not a.evaluation_output:raise ValueError("Specify new --evaluation-output")
            out,ev=build_overlay(sources[a.source_id].load_run(),store,evaluate_as_of=a.evaluate_as_of)
            write(out,a.output)
            if ev:write(ev,a.evaluation_output)
if __name__=="__main__":main()
