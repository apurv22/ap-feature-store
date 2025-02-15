"""Shared test fixtures for the ap-feature-store test suite.

Provides domain object fixtures used by both unit and integration tests,
as well as testcontainer-backed fixtures for Postgres and Redis used by
integration tests.
"""

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from featurestore.types import (
    DataSource,
    Entity,
    FeatureDefinition,
    FeatureDtype,
    FeatureView,
    MaterializationJob,
)


# ---------------------------------------------------------------------------
# pytest configuration
# ---------------------------------------------------------------------------


def pytest_configure(config: pytest.Config) -> None:
    """Register the ``integration`` marker so it can be used without warnings."""
    config.addinivalue_line(
        "markers",
        "integration: marks tests as integration tests requiring external services",
    )


# ---------------------------------------------------------------------------
# Domain-object fixtures (used by both unit and integration tests)
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_entity() -> Entity:
    """Return a sample Entity for testing."""
    return Entity(
        name="user",
        join_key="user_id",
        value_type=FeatureDtype.STRING,
        description="A user entity",
    )


@pytest.fixture
def sample_data_source() -> DataSource:
    """Return a sample DataSource for testing."""
    return DataSource(
        name="user_table",
        query="SELECT * FROM users",
        timestamp_field="event_timestamp",
        created_timestamp_field="created_at",
    )


@pytest.fixture
def sample_feature_view() -> FeatureView:
    """Return a sample FeatureView for testing."""
    return FeatureView(
        name="user_features",
        entities=["user"],
        features=[
            FeatureDefinition(name="age", dtype=FeatureDtype.INT64),
            FeatureDefinition(name="balance", dtype=FeatureDtype.FLOAT64),
        ],
        source=DataSource(
            name="user_table",
            query="SELECT * FROM users",
            timestamp_field="event_timestamp",
        ),
        ttl_seconds=3600,
        tags={"team": "ml"},
        owner="data-team",
        description="User feature view for testing",
    )


@pytest.fixture
def sample_feature_view_updated() -> FeatureView:
    """Return a FeatureView with a non-breaking update (new feature added)."""
    return FeatureView(
        name="user_features",
        entities=["user"],
        features=[
            FeatureDefinition(name="age", dtype=FeatureDtype.INT64),
            FeatureDefinition(name="balance", dtype=FeatureDtype.FLOAT64),
            FeatureDefinition(name="signup_days", dtype=FeatureDtype.INT32),
        ],
        source=DataSource(
            name="user_table",
            query="SELECT * FROM users",
            timestamp_field="event_timestamp",
        ),
        ttl_seconds=7200,
        owner="data-team",
        description="Updated user feature view",
    )


@pytest.fixture
def sample_feature_view_breaking_dtype() -> FeatureView:
    """Return a FeatureView with a breaking dtype change on 'age'."""
    return FeatureView(
        name="user_features",
        entities=["user"],
        features=[
            FeatureDefinition(name="age", dtype=FeatureDtype.STRING),  # was INT64
            FeatureDefinition(name="balance", dtype=FeatureDtype.FLOAT64),
        ],
        source=DataSource(
            name="user_table",
            query="SELECT * FROM users",
            timestamp_field="event_timestamp",
        ),
    )


@pytest.fixture
def sample_feature_view_breaking_removed() -> FeatureView:
    """Return a FeatureView with a breaking change: 'balance' removed."""
    return FeatureView(
        name="user_features",
        entities=["user"],
        features=[
            FeatureDefinition(name="age", dtype=FeatureDtype.INT64),
            # 'balance' removed -- breaking change
        ],
        source=DataSource(
            name="user_table",
            query="SELECT * FROM users",
            timestamp_field="event_timestamp",
        ),
    )


# ---------------------------------------------------------------------------
# In-memory SQLite engine fixture for unit tests
#
# The registry models use ``sqlalchemy.dialects.postgresql.JSON``. When
# running against SQLite we need to compile that type as a plain JSON column.
# We register a DDL-level compilation rule so that ``create_all`` produces
# valid SQLite DDL.
# ---------------------------------------------------------------------------


@pytest.fixture
def sqlite_engine() -> Engine:
    """Create an in-memory SQLite engine with tables for the feature registry.

    The PostgreSQL-specific ``JSON`` column type is compiled to ``JSON`` on
    SQLite via a compiler-level override, allowing the same ORM models to
    work in unit tests without a real PostgreSQL instance.
    """
    from sqlalchemy.dialects.postgresql import JSON as PG_JSON
    from sqlalchemy.types import JSON as GenericJSON

    engine = create_engine("sqlite:///:memory:", echo=False)

    # Replace PG-specific JSON with generic JSON for SQLite.
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record):  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    # Monkey-patch the PG JSON compile for SQLite so ``create_all`` works.
    from sqlalchemy.ext.compiler import compiles

    @compiles(PG_JSON, "sqlite")
    def _compile_pg_json_for_sqlite(type_, compiler, **kw):  # type: ignore[no-untyped-def]
        return "JSON"

    from featurestore.registry.models import Base

    Base.metadata.create_all(engine)
    return engine


@pytest.fixture
def sqlite_session(sqlite_engine: Engine) -> Session:
    """Return a new SQLAlchemy session bound to the in-memory SQLite engine."""
    factory = sessionmaker(bind=sqlite_engine, expire_on_commit=False)
    session = factory()
    yield session  # type: ignore[misc]
    session.close()


# ---------------------------------------------------------------------------
# Integration-test fixtures (testcontainers for Postgres and Redis)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def postgres_container():
    """Start a PostgreSQL testcontainer for the integration test session.

    Yields the container object. The container is stopped after all
    integration tests complete.
    """
    from testcontainers.postgres import PostgresContainer

    container = PostgresContainer(
        image="postgres:15",
        username="featurestore",
        password="featurestore",
        dbname="featurestore",
    )
    container.start()
    yield container
    container.stop()


@pytest.fixture(scope="session")
def redis_container():
    """Start a Redis testcontainer for the integration test session.

    Yields the container object. The container is stopped after all
    integration tests complete.
    """
    from testcontainers.redis import RedisContainer

    container = RedisContainer(image="redis:7.2-alpine")
    container.start()
    yield container
    container.stop()


@pytest.fixture(scope="session")
def postgres_url(postgres_container) -> str:
    """Return the JDBC-style connection URL for the Postgres testcontainer."""
    return postgres_container.get_connection_url()


@pytest.fixture(scope="session")
def redis_url(redis_container) -> str:
    """Return the connection URL for the Redis testcontainer."""
    host = redis_container.get_container_host_ip()
    port = redis_container.get_exposed_port(6379)
    return f"redis://{host}:{port}/0"


@pytest.fixture
def registry(postgres_url: str):
    """Create a FeatureRegistry backed by the Postgres testcontainer.

    Creates all tables before yielding so the registry is ready to use.
    """
    from featurestore.registry.registry import FeatureRegistry

    reg = FeatureRegistry(postgres_url=postgres_url)
    reg.create_tables()
    return reg


@pytest.fixture
def offline_store(postgres_url: str):
    """Create a PostgresOfflineStore backed by the Postgres testcontainer."""
    from featurestore.store.offline.postgres import PostgresOfflineStore

    return PostgresOfflineStore(postgres_url)


@pytest.fixture
def online_store(redis_url: str):
    """Create a RedisOnlineStore backed by the Redis testcontainer."""
    from featurestore.store.online.redis_store import RedisOnlineStore

    return RedisOnlineStore(redis_url)
