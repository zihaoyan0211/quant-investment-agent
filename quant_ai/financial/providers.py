"""Explicit operator-selected news inputs. No arbitrary remote fetching."""
from pathlib import Path
from typing import Protocol,Iterable
from datetime import datetime
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
import json,xml.etree.ElementTree as ET
from .domain import News,timestamp,symbol

class NewsProvider(Protocol):
    def load(self)->Iterable[News]:...

class JSONLNewsProvider:
    def __init__(self,path):self.path=Path(path)
    def load(self):
        if self.path.stat().st_size>30_000_000:raise ValueError("Input too large")
        return [News.model_validate(json.loads(line)) for line in self.path.read_text().splitlines() if line.strip()]

class TextOnly(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.parts=[]
    def handle_data(self,data):self.parts.append(data)
def strip_html(text):
    p=TextOnly();p.feed(text);return " ".join(p.parts).strip()

class RSSArchiveProvider:
    """An operator-supplied RSS 2.0 archive with actual observed timestamp and symbol mapping."""
    def __init__(self,path,sym,source,observed_at):
        self.path=Path(path);self.sym=symbol(sym);self.source=source;self.observed_at=timestamp(observed_at)
    def load(self):
        if self.path.stat().st_size>5_000_000:raise ValueError("RSS archive too large")
        raw=self.path.read_bytes()
        if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():raise ValueError("RSS entities prohibited")
        root=ET.fromstring(raw);channel=root.find("channel")
        if channel is None:raise ValueError("Expected RSS 2.0 channel")
        result=[]
        for item in channel.findall("item"):
            title=strip_html(item.findtext("title",""));text=strip_html(item.findtext("description","")) or title
            url=item.findtext("link","").strip();external=item.findtext("guid",url).strip()
            published=parsedate_to_datetime(item.findtext("pubDate",""))
            result.append(News(symbol=self.sym,source=self.source,external_id=external,url=url,published_at=published,
                              observed_at=self.observed_at,title=title,text=text))
        return result
