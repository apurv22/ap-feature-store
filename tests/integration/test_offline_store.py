"""Integration tests for the PostgresOfflineStore.

These tests require a real PostgreSQL instance and are marked with
``pytest.mark.integration``. The Postgres testcontainer fixture in
``conftest.py`` provides the database automatically.
"""

from datetime import datetime, timezone

import pandas as pd
import pytest
from sqlalchemy import text

from featurestore.store.offline.postgres import PostgresOfflineStore
from featurestore.types import DataSource, FeatureDefinition, FeatureDtype, FeatureView

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def feature_view_users() -> FeatureView:
    """Return a FeatureView that queries the ``users`` table."""
    return FeatureView(
        name="user_features",
        entities=["user_id"],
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
    )


@pytest.fixture
def populated_offline_store(
    offline_store: PostgresOfflineStore,
) -> PostgresOfflineStore:
    """Create the ``users`` table and insert test data.

    The table contains feature rows at various timestamps for two users,
    allowing point-in-time correctness to be verified.
    """
    with offline_store.engine.connect() as conn:
        conn.execute(
            text("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT NOT NULL,
                    age INTEGER,
                    balance DOUBLE PRECISION,
                    event_timestamp TIMESTAMP WITH TIME ZONE NOT NULL
                )
            """)
        )
        conn.execute(text("DELETE FROM users"))

        # User u1: two feature snapshots at different times.
        conn.execute(
            text("""
                INSERT INTO users (user_id, age, balance, event_timestamp) VALUES
                ('u1', 25, 100.0, '2024-01-01T00:00:00Z'),
                ('u1', 26, 150.0, '2024-01-05T00:00:00Z'),
                ('u2', 30, 200.0, '2024-01-01T00:00:00Z'),
                ('u2', 31, 250.0, '2024-01-03T00:00:00Z'),
                ('u2', 32, 300.0, '2024-01-08T00:00:00Z')
            """)
        )
        conn.commit()

    return offline_store


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGetHistoricalFeatures:
    """Tests for point-in-time correct historical feature retrieval."""

    def test_pit_correctness(
        self,
        populated_offline_store: PostgresOfflineStore,
        feature_view_users: FeatureView,
    ) -> None:
        """Features should reflect values available BEFORE the event timestamp.

        Query for u1 at 2024-01-03: should get age=25, balance=100
        (the 2024-01-05 snapshot is in the future relative to the query time).

        Query for u2 at 2024-01-04: should get age=31, balance=250
        (the 2024-01-03 snapshot is the latest before the query time).
        """
        entity_df = pd.DataFrame(
            {
                "user_id": ["u1", "u2"],
                "event_timestamp": [
                    datetime(2024, 1, 3, tzinfo=timezone.utc),
                    datetime(2024, 1, 4, tzinfo=timezone.utc),
                ],
            }
        )

        result = populated_offline_store.get_historical_features(
            entity_df=entity_df,
            feature_view=feature_view_users,
            features=["age", "balance"],
        )

        assert len(result) == 2

        u1_row = result[result["user_id"] == "u1"].iloc[0]
        assert u1_row["age"] == 25
        assert u1_row["balance"] == 100.0

        u2_row = result[result["user_id"] == "u2"].iloc[0]
        assert u2_row["age"] == 31
        assert u2_row["balance"] == 250.0

    def test_pit_with_latest_data(
        self,
        populated_offline_store: PostgresOfflineStore,
        feature_view_users: FeatureView,
    ) -> None:
        """Querying at a late timestamp should return the latest snapshot."""
        entity_df = pd.DataFrame(
            {
                "user_id": ["u1", "u2"],
                "event_timestamp": [
                    datetime(2024, 6, 1, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, tzinfo=timezone.utc),
                ],
            }
        )

        result = populated_offline_store.get_historical_features(
            entity_df=entity_df,
            feature_view=feature_view_users,
            features=["age", "balance"],
        )

        u1_row = result[result["user_id"] == "u1"].iloc[0]
        assert u1_row["age"] == 26
        assert u1_row["balance"] == 150.0

        u2_row = result[result["user_id"] == "u2"].iloc[0]
        assert u2_row["age"] == 32
        assert u2_row["balance"] == 300.0

    def test_pit_no_data_before_timestamp(
        self,
        populated_offline_store: PostgresOfflineStore,
        feature_view_users: FeatureView,
    ) -> None:
        """Querying before any data exists should return nulls."""
        entity_df = pd.DataFrame(
            {
                "user_id": ["u1"],
                "event_timestamp": [
                    datetime(2023, 1, 1, tzinfo=timezone.utc),
                ],
            }
        )

        result = populated_offline_store.get_historical_features(
            entity_df=entity_df,
            feature_view=feature_view_users,
            features=["age", "balance"],
        )

        assert len(result) == 1
        # Features should be null since no data existed before this timestamp.
        assert pd.isna(result.iloc[0]["age"])
        assert pd.isna(result.iloc[0]["balance"])


class TestGetFeatureRange:
    """Tests for time-range feature retrieval."""

    def test_returns_correct_range(
        self,
        populated_offline_store: PostgresOfflineStore,
        feature_view_users: FeatureView,
    ) -> None:
        """Only rows within the specified time range should be returned."""
        start = datetime(2024, 1, 2, tzinfo=timezone.utc)
        end = datetime(2024, 1, 6, tzinfo=timezone.utc)

        result = populated_offline_store.get_feature_range(
            feature_view=feature_view_users,
            start_time=start,
            end_time=end,
        )

        # Expected rows:
        # u2 at 2024-01-03
        # u1 at 2024-01-05
        assert len(result) == 2
        user_ids = sorted(result["user_id"].tolist())
        assert user_ids == ["u1", "u2"]

    def test_empty_range(
        self,
        populated_offline_store: PostgresOfflineStore,
        feature_view_users: FeatureView,
    ) -> None:
        """A range with no data should return an empty DataFrame."""
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        end = datetime(2025, 1, 2, tzinfo=timezone.utc)

        result = populated_offline_store.get_feature_range(
            feature_view=feature_view_users,
            start_time=start,
            end_time=end,
        )

        assert len(result) == 0

    def test_full_range(
        self,
        populated_offline_store: PostgresOfflineStore,
        feature_view_users: FeatureView,
    ) -> None:
        """A range covering all data should return all rows."""
        start = datetime(2023, 1, 1, tzinfo=timezone.utc)
        end = datetime(2025, 1, 1, tzinfo=timezone.utc)

        result = populated_offline_store.get_feature_range(
            feature_view=feature_view_users,
            start_time=start,
            end_time=end,
        )

        assert len(result) == 5
