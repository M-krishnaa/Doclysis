"""Alembic environment. Uses the app's own engine factory so migrations get the same SQLite pragmas."""

from logging.config import fileConfig

from alembic import context

from docylsis.config import get_settings
from docylsis.db.models import Base
from docylsis.db.session import make_engine

config = context.config
if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

# Tests pass an explicit URL; otherwise use application settings.
db_url = config.get_main_option("sqlalchemy.url") or get_settings().db_url


def run_migrations_offline() -> None:
    context.configure(url=db_url, target_metadata=target_metadata, literal_binds=True,
                      render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = make_engine(db_url)
    with engine.connect() as connection:
        # render_as_batch lets later migrations ALTER tables on SQLite.
        context.configure(connection=connection, target_metadata=target_metadata,
                          render_as_batch=True)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
