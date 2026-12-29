"""Immutable feature runs and physically separate research labels."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision="0002_features"
down_revision="0001_market_data"
branch_labels=None
depends_on=None


def upgrade():
    op.create_table("feature_run",
        sa.Column("run_id",sa.String(64),primary_key=True),
        sa.Column("engine",sa.String(128),nullable=False),
        sa.Column("output_hash",sa.String(64),nullable=False),
        sa.Column("spec",JSONB,nullable=False),
        sa.Column("snapshot",JSONB,nullable=False),
        sa.Column("created_at",sa.DateTime(timezone=True),nullable=False))
    op.create_table("feature_value",
        sa.Column("run_id",sa.String(64),sa.ForeignKey("feature_run.run_id",ondelete="CASCADE"),primary_key=True),
        sa.Column("session",sa.Date,primary_key=True),
        sa.Column("symbol",sa.String(16),primary_key=True),
        sa.Column("decision_at",sa.DateTime(timezone=True),nullable=False),
        sa.Column("known_at",sa.DateTime(timezone=True),nullable=True),
        sa.Column("values",JSONB,nullable=False))
    op.create_table("feature_label",
        sa.Column("run_id",sa.String(64),sa.ForeignKey("feature_run.run_id",ondelete="CASCADE"),primary_key=True),
        sa.Column("session",sa.Date,primary_key=True),
        sa.Column("symbol",sa.String(16),primary_key=True),
        sa.Column("entry_session",sa.Date,nullable=False),
        sa.Column("exit_session",sa.Date,nullable=False),
        sa.Column("known_at",sa.DateTime(timezone=True),nullable=False),
        sa.Column("forward_return",sa.Float,nullable=False),
        sa.CheckConstraint("session < entry_session AND entry_session < exit_session",name="ck_label_horizon"))


def downgrade():
    op.drop_table("feature_label")
    op.drop_table("feature_value")
    op.drop_table("feature_run")
