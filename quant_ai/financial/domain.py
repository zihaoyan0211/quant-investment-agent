"""Immutable source observations with UTC point-in-time availability."""
from datetime import date, datetime, timezone
import math
import re
from urllib.parse import urlsplit
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing import Literal, Optional
from quant_ai.features.domain import digest

def timestamp(v):
    d=v if isinstance(v,datetime) else datetime.fromisoformat(str(v).replace("Z","+00:00"))
    if d.utcoffset() is None:raise ValueError("Timezone-aware timestamp required")
    return d.astimezone(timezone.utc)

def symbol(v):
    if not isinstance(v,str) or not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,19}",v):raise ValueError("Invalid symbol")
    return v

TAGS=("Revenue","NetIncomeLoss","Assets","Liabilities","StockholdersEquity",
      "AssetsCurrent","LiabilitiesCurrent","OperatingIncomeLoss","NetCashProvidedByUsedInOperatingActivities")

class Observation(BaseModel):
    model_config=ConfigDict(extra="forbid",frozen=True)
    symbol:str
    source:str=Field(min_length=1,max_length=80)
    external_id:str=Field(min_length=1,max_length=200)
    url:str=Field(min_length=1,max_length=2000)
    published_at:datetime
    observed_at:datetime
    synthetic:bool=False
    @field_validator("symbol")
    @classmethod
    def sym(cls,v):return symbol(v)
    @field_validator("published_at","observed_at")
    @classmethod
    def times(cls,v):return timestamp(v)
    @field_validator("url")
    @classmethod
    def urls(cls,v):
        p=urlsplit(v)
        if p.scheme not in ("https","http","fixture") or not p.netloc or p.username or p.password:
            raise ValueError("Source locator must be a public HTTP(S) URL or fixture ID")
        return v
    @property
    def available_at(self):return max(self.published_at,self.observed_at)
    def payload(self):return self.model_dump(mode="json")
    @property
    def evidence_id(self):return digest(self.payload())

class News(Observation):
    kind:Literal["news"]="news"
    title:str=Field(min_length=1,max_length=500)
    text:str=Field(min_length=1,max_length=16000)
    @model_validator(mode="after")
    def validate_news(self):
        if self.observed_at<self.published_at:raise ValueError("News cannot be observed before publication")
        return self

class Fact(Observation):
    kind:Literal["fact"]="fact"
    tag:str
    unit:Literal["USD","CAD"]
    period_start:Optional[date]=None
    period_end:date
    value:float
    form:Literal["10-K","10-K/A","10-Q","10-Q/A","fixture"]
    accession:str=Field(min_length=1,max_length=80)
    @model_validator(mode="after")
    def validate_fact(self):
        if self.tag not in TAGS or not math.isfinite(self.value):raise ValueError("Unsupported fact or nonfinite value")
        if self.period_start and self.period_start>self.period_end:raise ValueError("Invalid reporting period")
        if self.period_end>self.published_at.date():raise ValueError("Period ends after publication")
        return self

def parse_observation(raw):
    if raw.get("kind")=="news":return News.model_validate(raw)
    if raw.get("kind")=="fact":return Fact.model_validate(raw)
    raise ValueError("Unknown observation kind")
