"""Deterministic, explainable sentiment and point-in-time TF-IDF search."""
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from .domain import timestamp
from datetime import timedelta
from quant_ai.features.domain import digest

ENGINE="m11-lexicon-v1"
POS={"growth","grows","improved","improves","profit","profitable","beat","beats","upgrade","strong","record","expansion","recovery","surplus","rebound","increase"}
NEG={"loss","losses","decline","declines","miss","misses","downgrade","weak","layoffs","default","fraud","shortfall","impairment","decrease","recession"}
NEGATION={"not","no","never","without"}
def sentiment(text):
    tokens=re.findall(r"[a-z]+",text.lower())
    hits=[]
    for i,t in enumerate(tokens):
        sign=1 if t in POS else -1 if t in NEG else 0
        if sign:
            if any(x in NEGATION for x in tokens[max(0,i-3):i]):sign=-sign
            hits.append((t,sign))
    return {"score":sum(v for _,v in hits)/len(hits) if hits else 0.0,
            "matched_terms":len(hits),"method":ENGINE}

def search(store,sym,as_of,query,*,synthetic=False,limit=8,watermark=None,days=30):
    if not 1<=limit<=20 or not 1<=days<=365 or len(query.strip())==0 or len(query)>500:raise ValueError("Invalid search budget")
    cutoff=timestamp(as_of);mark=store.watermark() if watermark is None else watermark
    rows=[r for r in store.eligible("news",sym,cutoff,synthetic=synthetic,watermark=mark) if r.published_at>=cutoff-timedelta(days=days)]
    # Fit on eligible text only; no future IDF vocabulary.
    scores=[]
    if rows:
        vectorizer=TfidfVectorizer(ngram_range=(1,2),max_features=10000,sublinear_tf=True)
        try:
            x=vectorizer.fit_transform([r.title+" "+r.text for r in rows]);q=vectorizer.transform([query]);scores=(x@q.T).toarray().ravel().tolist()
        except ValueError as exc:
            if "empty vocabulary" not in str(exc):raise
            scores=[0.0]*len(rows)
    hits=[]
    for score,r in sorted(zip(scores,rows),key=lambda t:(-t[0],t[1].evidence_id))[:limit]:
        if score<=0:continue
        hits.append({"evidence_id":r.evidence_id,"title":r.title,"excerpt":r.text[:500],"source":r.source,"url":r.url,
                     "published_at":r.published_at.isoformat(),"observed_at":r.observed_at.isoformat(),
                     "available_at":r.available_at.isoformat(),"similarity":float(score),"sentiment":sentiment(r.title+" "+r.text)})
    out={"symbol":sym,"as_of":cutoff.isoformat(),"synthetic":synthetic,"corpus_watermark":mark,"eligible_documents":len(rows),
         "query":query,"method":"pit-tfidf-v1","hits":hits,"untrusted_text":True,"research_only":True,"real_orders":False}
    out["report_id"]=digest(out);return out
