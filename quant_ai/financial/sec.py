"""Operator-only SEC Company Facts adapter. No automatic network calls."""
from datetime import date,datetime,time,timedelta,timezone
from zoneinfo import ZoneInfo
import json,re
import requests
from .domain import Fact,TAGS,timestamp,symbol

ALIASES={"RevenueFromContractWithCustomerExcludingAssessedTax":"Revenue","Revenues":"Revenue","SalesRevenueNet":"Revenue"}
def parse_companyfacts(payload,sym,observed_at):
    symbol(sym);obs=timestamp(observed_at)
    cik=int(payload["cik"])
    if not 0<cik<=9999999999:raise ValueError("Invalid CIK")
    result=[]
    for rawtag,concept in payload["facts"]["us-gaap"].items():
        tag=ALIASES.get(rawtag,rawtag)
        if tag not in TAGS:continue
        for row in concept.get("units",{}).get("USD",[]):
            if row.get("form") not in ("10-K","10-K/A","10-Q","10-Q/A") or not row.get("filed") or not row.get("accn"):continue
            acc=row["accn"]
            if not re.fullmatch(r"\d{10}-\d{2}-\d{6}",acc):raise ValueError("Invalid accession")
            end=date.fromisoformat(row["end"]);start=date.fromisoformat(row["start"]) if row.get("start") else None
            filed=date.fromisoformat(row["filed"])
            # CompanyFacts filing DATE only: conservative following midnight US Eastern.
            published=datetime.combine(filed+timedelta(days=1),time.min,tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
            # Do not assume an old filing was actually observed before download.
            ext=f"{acc}:{rawtag}:{start}:{end}:USD"
            result.append(Fact(symbol=sym,source=f"sec-cik-{cik}",external_id=ext,url=f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-','')}/",
                published_at=published,observed_at=obs,tag=tag,unit="USD",period_start=start,period_end=end,value=row["val"],form=row["form"],accession=acc))
    return result

def fetch_companyfacts(cik,user_agent):
    if not re.fullmatch(r"\d{1,10}",str(cik)) or int(cik)==0:raise ValueError("Invalid CIK")
    if not user_agent or "@" not in user_agent or len(user_agent)>200:raise ValueError("Provide SEC contact User-Agent")
    url=f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"
    with requests.Session() as client:
        # Fixed destination, no redirects, bounded response; operator invokes one issuer at a time.
        with client.get(url,headers={"User-Agent":user_agent,"Accept":"application/json"},timeout=(5,30),allow_redirects=False,stream=True) as resp:
            if resp.status_code!=200:raise RuntimeError(f"SEC HTTP {resp.status_code}")
            raw=bytearray()
            for chunk in resp.iter_content(65536):
                raw.extend(chunk)
                if len(raw)>30_000_000:raise ValueError("SEC response too large")
    payload=json.loads(raw)
    if int(payload["cik"])!=int(cik):raise ValueError("CIK mismatch")
    return payload,datetime.now(timezone.utc)
