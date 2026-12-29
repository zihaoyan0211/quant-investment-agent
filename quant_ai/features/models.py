"""Immutable feature runs using Module 02 SQLAlchemy Base."""
from datetime import date, datetime
from typing import Optional
from sqlalchemy import String, Date, DateTime, ForeignKey, Float, CheckConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped,mapped_column
from quant_ai.market_data.models import Base


class FeatureRunRow(Base):
    __tablename__="feature_run"
    run_id: Mapped[str]=mapped_column(String(64),primary_key=True)
    engine: Mapped[str]=mapped_column(String(128))
    output_hash: Mapped[str]=mapped_column(String(64))
    spec: Mapped[dict]=mapped_column(JSONB)
    snapshot: Mapped[dict]=mapped_column(JSONB)
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True))


class FeatureValueRow(Base):
    __tablename__="feature_value"
    run_id: Mapped[str]=mapped_column(ForeignKey("feature_run.run_id",ondelete="CASCADE"),primary_key=True)
    session: Mapped[date]=mapped_column(Date,primary_key=True)
    symbol: Mapped[str]=mapped_column(String(16),primary_key=True)
    decision_at: Mapped[datetime]=mapped_column(DateTime(timezone=True))
    known_at: Mapped[Optional[datetime]]=mapped_column(DateTime(timezone=True))
    values: Mapped[dict]=mapped_column(JSONB)


class FeatureLabelRow(Base):
    __tablename__="feature_label"
    __table_args__=(CheckConstraint("session < entry_session AND entry_session < exit_session",name="ck_label_horizon"),)
    run_id: Mapped[str]=mapped_column(ForeignKey("feature_run.run_id",ondelete="CASCADE"),primary_key=True)
    session: Mapped[date]=mapped_column(Date,primary_key=True)
    symbol: Mapped[str]=mapped_column(String(16),primary_key=True)
    entry_session: Mapped[date]=mapped_column(Date)
    exit_session: Mapped[date]=mapped_column(Date)
    known_at: Mapped[datetime]=mapped_column(DateTime(timezone=True))
    forward_return: Mapped[float]=mapped_column(Float)
