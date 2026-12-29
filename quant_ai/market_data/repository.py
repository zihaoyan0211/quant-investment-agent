"""Transaction boundary plus atomic PostgreSQL upserts."""
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from .models import InstrumentRow, BarRow, ActionRow, IngestionRunRow
from .domain import OHLCV, CorporateAction, BarObservation


def _bar(row):
    return OHLCV(row.session, row.open, row.high, row.low, row.close, row.volume, row.adjusted_close)


class MarketRepository:
    def __init__(self, sessions):
        self.sessions = sessions

    def _instrument(self, db, instrument, lock=False):
        stmt = select(InstrumentRow).where(InstrumentRow.source == instrument.source,
                                          InstrumentRow.symbol == instrument.symbol)
        if lock:
            stmt = stmt.with_for_update()
        row = db.scalar(stmt)
        if row and (row.currency, row.calendar) != (instrument.currency, instrument.calendar):
            raise ValueError("Existing instrument metadata differs")
        return row

    def existing_dates(self, instrument, start, end):
        with self.sessions() as db:
            row = self._instrument(db, instrument)
            if not row:
                return set()
            return set(db.scalars(select(BarRow.session).where(BarRow.instrument_id == row.id,
                                                               BarRow.session.between(start, end))))

    def revision(self, instrument):
        with self.sessions() as db:
            row = self._instrument(db, instrument)
            return f'{row.id}:{row.revision}' if row else None

    def read_observations(self, instrument, start, end):
        with self.sessions() as db:
            row = self._instrument(db, instrument)
            if not row:
                return ()
            records = db.scalars(select(BarRow).where(BarRow.instrument_id == row.id,
                       BarRow.session.between(start, end)).order_by(BarRow.session))
            return tuple(BarObservation(instrument, _bar(r), r.available_at, r.observed_at) for r in records)

    def read_universe_observations(self, instruments, start, end):
        """Single transaction snapshot across all symbols (PostgreSQL MVCC)."""
        observations = []
        with self.sessions.begin() as db:
            db.connection(execution_options={"isolation_level": "REPEATABLE READ"})
            for instrument in instruments:
                row = self._instrument(db, instrument)
                if row is None:
                    continue
                records = db.scalars(select(BarRow).where(
                    BarRow.instrument_id == row.id, BarRow.session.between(start, end)
                ).order_by(BarRow.session))
                observations.extend(BarObservation(instrument, _bar(r), r.available_at, r.observed_at)
                                    for r in records)
        return tuple(observations)

    def read_bars(self, instrument, start, end):
        return tuple(o.bar for o in self.read_observations(instrument, start, end))

    def read_actions(self, instrument, start, end):
        with self.sessions() as db:
            row = self._instrument(db, instrument)
            if not row:
                return ()
            records = db.scalars(select(ActionRow).where(ActionRow.instrument_id == row.id,
                      ActionRow.session.between(start, end)).order_by(ActionRow.session))
            return tuple(CorporateAction(r.session, r.dividend, r.split_ratio) for r in records
                         if r.dividend or r.split_ratio != 1)

    def publish(self, batch, calendar, start, end, missing):
        i = batch.instrument
        with self.sessions.begin() as db:
            db.execute(insert(InstrumentRow).values(source=i.source, symbol=i.symbol,
                       calendar=i.calendar, currency=i.currency, revision=0)
                       .on_conflict_do_nothing(index_elements=["source", "symbol"]))
            row = self._instrument(db, i, lock=True)
            def upsert(model, values):
                stmt = insert(model).values(**values)
                changes = {k: getattr(stmt.excluded, k) for k in values
                           if k not in ("instrument_id", "session")}
                db.execute(stmt.on_conflict_do_update(index_elements=["instrument_id", "session"],
                           set_=changes, where=stmt.excluded.observed_at > model.observed_at))
            by_session = {a.session: a for a in batch.actions}
            for bar in batch.bars:
                upsert(BarRow, dict(instrument_id=row.id, session=bar.session, open=bar.open,
                       high=bar.high, low=bar.low, close=bar.close, volume=bar.volume,
                       adjusted_close=bar.adjusted_close, available_at=calendar.close_at(bar.session),
                       observed_at=batch.observed_at))
            # A provider batch describes action state for each returned bar. Neutral rows
            # allow corrections/retractions without deleting previously observed data.
            for d in sorted(set(by_session) | {b.session for b in batch.bars}):
                a = by_session.get(d, CorporateAction(d))
                upsert(ActionRow, dict(instrument_id=row.id, session=d, dividend=a.dividend,
                                      split_ratio=a.split_ratio, observed_at=batch.observed_at))
            row.revision += 1
            run = IngestionRunRow(instrument_id=row.id, start=start, end=end,
                                  observed_at=batch.observed_at, received=len(batch.bars),
                                  missing=",".join(d.isoformat() for d in missing))
            db.add(run)
            db.flush()
            return run.id
