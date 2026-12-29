"""Initial market data schema."""
from alembic import op
import sqlalchemy as sa

revision = "0001_market_data"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("instrument",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("symbol", sa.String(16), nullable=False),
        sa.Column("calendar", sa.String(16), nullable=False),
        sa.Column("currency", sa.String(3), nullable=False),
        sa.Column("revision", sa.BigInteger(), nullable=False),
        sa.UniqueConstraint("source", "symbol"))
    op.create_table("market_bar",
        sa.Column("instrument_id", sa.BigInteger(), sa.ForeignKey("instrument.id"), primary_key=True),
        sa.Column("session", sa.Date(), primary_key=True),
        *[sa.Column(c, sa.Numeric(), nullable=False) for c in ("open","high","low","close")],
        sa.Column("volume", sa.BigInteger(), nullable=False),
        sa.Column("adjusted_close", sa.Numeric(), nullable=True),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("low > 0 AND high >= open AND high >= close AND low <= open AND low <= close", name="ck_bar_ohlc"),
        sa.CheckConstraint("volume >= 0 AND (adjusted_close IS NULL OR adjusted_close > 0)", name="ck_bar_volume_adj"))
    op.create_table("corporate_action",
        sa.Column("instrument_id", sa.BigInteger(), sa.ForeignKey("instrument.id"), primary_key=True),
        sa.Column("session", sa.Date(), primary_key=True),
        sa.Column("dividend", sa.Numeric(), nullable=False),
        sa.Column("split_ratio", sa.Numeric(), nullable=False),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("dividend >= 0 AND split_ratio > 0", name="ck_action_values"))
    op.create_table("ingestion_run",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("instrument_id", sa.BigInteger(), sa.ForeignKey("instrument.id"), nullable=False),
        sa.Column("start", sa.Date(), nullable=False),
        sa.Column("end", sa.Date(), nullable=False),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("received", sa.Integer(), nullable=False),
        sa.Column("missing", sa.String(), nullable=False))
    op.create_index("ix_ingestion_run_instrument_id", "ingestion_run", ["instrument_id"])


def downgrade():
    op.drop_table("ingestion_run")
    op.drop_table("corporate_action")
    op.drop_table("market_bar")
    op.drop_table("instrument")
