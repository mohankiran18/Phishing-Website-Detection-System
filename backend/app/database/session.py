from __future__ import annotations
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from backend.app.core.config import PROJECT_ROOT
from backend.app.models.scan import Base

def create_database(database_url: str):
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    if database_url in ("sqlite://", "sqlite:///:memory:"):
        engine = create_engine("sqlite://", connect_args=connect_args, poolclass=StaticPool)
    elif database_url.startswith("sqlite:///./"):
        db_file = PROJECT_ROOT / database_url.removeprefix("sqlite:///./")
        db_file.parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args=connect_args)
    else:
        engine = create_engine(database_url, connect_args=connect_args)
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
