"""Application orchestration seam for future research / backtest modules."""
from datetime import datetime, timezone
from .domain import Snapshot, Session, utc
from .pipeline import build_features


class FeatureService:
    def __init__(self, market_service, calendar, store=None, clock=lambda:datetime.now(timezone.utc)):
        self.market_service,self.calendar,self.store,self.clock=market_service,calendar,store,clock

    def capture(self,instruments,start,end):
        instruments=tuple(instruments)
        if start>end or not instruments or any(i.calendar!=self.calendar.name for i in instruments):
            raise ValueError("Invalid range or calendar")
        now=utc(self.clock())
        sessions=tuple(Session(d,self.calendar.close_at(d)) for d in self.calendar.sessions(start,min(end,now.date()))
                       if utc(self.calendar.close_at(d))<=now)
        if not sessions:
            raise ValueError("No completed sessions")
        observations=self.market_service.universe_observations(instruments,sessions[0].day,sessions[-1].day)
        return Snapshot(instruments,sessions,tuple(observations))

    def run(self,instruments,start,end,spec,persist=False):
        if persist and self.store is None:
            raise ValueError("Feature store required")
        run=build_features(self.capture(instruments,start,end),spec)
        if persist:
            self.store.publish(run)
        return run
