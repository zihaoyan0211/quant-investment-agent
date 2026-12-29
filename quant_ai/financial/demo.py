"""Original deterministic fixture with late news and subsequent revisions."""
from datetime import datetime,timedelta,timezone,date
from .domain import News,Fact
from quant_ai.features.demo import demo_snapshot

def fixture():
    rows=[]
    snap=demo_snapshot(100)
    for j,i in enumerate(snap.instruments):
        for k,s in enumerate(snap.sessions):
            if k%4!=0:continue
            published=s.close_at-timedelta(hours=4)
            text=("Revenue growth improved and profit beat expectations." if (j+k//4)%3==0 else
                  "Revenue decline and operating loss missed expectations." if (j+k//4)%3==1 else "Management announced scheduled earnings release.")
            rows.append(News(symbol=i.symbol,source="fixture-news",external_id=f"{j}-{k}",url=f"fixture://news/{j}-{k}",
                published_at=published,observed_at=published+timedelta(minutes=5) if k%8==0 else s.close_at+timedelta(hours=2),
                synthetic=True,title=f"Synthetic quarter update {j}-{k}",text=text))
        for year,revenue in ((2022,100+j*10),(2023,110+j*20)):
            end=date(year,12,31);published=datetime(year+1,1,5,17,tzinfo=timezone.utc)
            for tag,value,flow in (("Revenue",revenue,True),("NetIncomeLoss",revenue*(.1+j*.02),True),
                                  ("OperatingIncomeLoss",revenue*.18,True),("Assets",200+j*20,False),
                                  ("Liabilities",70+j*10,False),("AssetsCurrent",75+j*5,False),("LiabilitiesCurrent",30+j*5,False)):
                rows.append(Fact(symbol=i.symbol,source="fixture-filing",external_id=f"{j}-{year}-{tag}",url=f"fixture://filing/{j}-{year}",
                    published_at=published,observed_at=published,synthetic=True,tag=tag,unit="USD",
                    period_start=date(year,1,1) if flow else None,period_end=end,value=value,form="fixture",accession=f"fixture-{j}-{year}"))
    return rows
