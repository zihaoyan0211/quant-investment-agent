"""PostgreSQL daily bars: vendor-native prices and separate adjusted close."""
from sqlalchemy import BigInteger, CheckConstraint, Date, DateTime, ForeignKey, Identity, Numeric, String, Integer, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from datetime import date, datetime
from decimal import Decimal
from typing import Optional


class Base(DeclarativeBase):
    pass


class InstrumentRow(Base):
    __tablename__ = "instrument"
    __table_args__ = (UniqueConstraint("source", "symbol"),)
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source: Mapped[str] = mapped_column(String(32))
    symbol: Mapped[str] = mapped_column(String(16))
    calendar: Mapped[str] = mapped_column(String(16))
    currency: Mapped[str] = mapped_column(String(3))
    revision: Mapped[int] = mapped_column(BigInteger, default=0)


class BarRow(Base):
    __tablename__ = "market_bar"
    __table_args__ = (
        CheckConstraint("low > 0 AND high >= open AND high >= close AND low <= open AND low <= close", name="ck_bar_ohlc"),
        CheckConstraint("volume >= 0 AND (adjusted_close IS NULL OR adjusted_close > 0)", name="ck_bar_volume_adj"),
    )
    instrument_id: Mapped[int] = mapped_column(ForeignKey("instrument.id"), primary_key=True)
    session: Mapped[date] = mapped_column(Date, primary_key=True)
    open: Mapped[Decimal] = mapped_column(Numeric)
    high: Mapped[Decimal] = mapped_column(Numeric)
    low: Mapped[Decimal] = mapped_column(Numeric)
    close: Mapped[Decimal] = mapped_column(Numeric)
    volume: Mapped[int] = mapped_column(BigInteger)
    adjusted_close: Mapped[Optional[Decimal]] = mapped_column(Numeric)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ActionRow(Base):
    __tablename__ = "corporate_action"
    __table_args__ = (CheckConstraint("dividend >= 0 AND split_ratio > 0", name="ck_action_values"),)
    instrument_id: Mapped[int] = mapped_column(ForeignKey("instrument.id"), primary_key=True)
    session: Mapped[date] = mapped_column(Date, primary_key=True)
    dividend: Mapped[Decimal] = mapped_column(Numeric)
    split_ratio: Mapped[Decimal] = mapped_column(Numeric)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class IngestionRunRow(Base):
    __tablename__ = "ingestion_run"
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    instrument_id: Mapped[int] = mapped_column(ForeignKey("instrument.id"), index=True)
    start: Mapped[date] = mapped_column(Date)
    end: Mapped[date] = mapped_column(Date)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    received: Mapped[int] = mapped_column(Integer)
    missing: Mapped[str] = mapped_column(String)
