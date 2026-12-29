from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


def make_sessions(url):
    engine = create_engine(url, pool_pre_ping=True)
    return sessionmaker(engine, expire_on_commit=False)
