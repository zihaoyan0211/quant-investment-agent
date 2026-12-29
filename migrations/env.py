from alembic import context
from sqlalchemy import create_engine, pool
from quant_ai.market_data.config import MarketSettings
from quant_ai.market_data.models import Base
from quant_ai.features import models  # register feature tables

url = MarketSettings.from_env().database_url
if context.is_offline_mode():
    context.configure(url=url, target_metadata=Base.metadata, literal_binds=True,
                      dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = create_engine(url, poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()
