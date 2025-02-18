"""Integration tests for the RedisOnlineStore.

These tests require a real Redis instance and are marked with
``pytest.mark.integration``. The Redis testcontainer fixture in
``conftest.py`` provides the server automatically.
"""

import time

import pytest

from featurestore.store.online.redis_store import RedisOnlineStore

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestWriteAndReadSingleEntity:
    """Tests for writing and reading features for a single entity."""

    def test_write_and_read(self, online_store: RedisOnlineStore) -> None:
        """Writing features for an entity and reading them back should match."""
        online_store.write_online_features(
            feature_view="user_features",
            entity_id="u1",
            features={"age": 25, "balance": 100.5},
            ttl_seconds=60,
        )

        result = online_store.read_online_features(
            feature_view="user_features",
            entity_ids=["u1"],
            features=["age", "balance"],
        )

        assert "u1" in result
        assert result["u1"]["age"] == 25
        assert result["u1"]["balance"] == 100.5

    def test_read_partial_features(self, online_store: RedisOnlineStore) -> None:
        """Requesting a subset of features should return only those."""
        online_store.write_online_features(
            feature_view="user_features_partial",
            entity_id="u2",
            features={"age": 30, "balance": 200.0, "score": 0.9},
            ttl_seconds=60,
        )

        result = online_store.read_online_features(
            feature_view="user_features_partial",
            entity_ids=["u2"],
            features=["age", "score"],
        )

        assert "u2" in result
        assert result["u2"]["age"] == 30
        assert result["u2"]["score"] == 0.9
        assert "balance" not in result["u2"]

    def test_overwrite_entity(self, online_store: RedisOnlineStore) -> None:
        """Writing to the same entity again should overwrite the previous values."""
        online_store.write_online_features(
            feature_view="overwrite_test",
            entity_id="u1",
            features={"age": 25},
            ttl_seconds=60,
        )
        online_store.write_online_features(
            feature_view="overwrite_test",
            entity_id="u1",
            features={"age": 26},
            ttl_seconds=60,
        )

        result = online_store.read_online_features(
            feature_view="overwrite_test",
            entity_ids=["u1"],
            features=["age"],
        )
        assert result["u1"]["age"] == 26


class TestBatchOperations:
    """Tests for batch write and read operations."""

    def test_write_batch_and_read(self, online_store: RedisOnlineStore) -> None:
        """Writing a batch and reading back should return all entities."""
        data = [
            {"user_id": "b1", "age": 20, "balance": 50.0},
            {"user_id": "b2", "age": 25, "balance": 75.0},
            {"user_id": "b3", "age": 30, "balance": 100.0},
        ]

        online_store.write_online_features_batch(
            feature_view="batch_test",
            data=data,
            join_key="user_id",
            ttl_seconds=60,
        )

        result = online_store.read_online_features(
            feature_view="batch_test",
            entity_ids=["b1", "b2", "b3"],
            features=["age", "balance"],
        )

        assert len(result) == 3
        assert result["b1"]["age"] == 20
        assert result["b2"]["balance"] == 75.0
        assert result["b3"]["age"] == 30

    def test_batch_empty_data(self, online_store: RedisOnlineStore) -> None:
        """Writing an empty batch should succeed without error."""
        online_store.write_online_features_batch(
            feature_view="empty_batch",
            data=[],
            join_key="user_id",
            ttl_seconds=60,
        )


class TestTTL:
    """Tests for TTL (time-to-live) expiration on feature entries."""

    def test_ttl_is_set(self, online_store: RedisOnlineStore) -> None:
        """The Redis key should have a TTL set after writing."""
        online_store.write_online_features(
            feature_view="ttl_test",
            entity_id="u1",
            features={"age": 25},
            ttl_seconds=10,
        )

        key = "feature:ttl_test:u1"
        ttl = online_store.client.ttl(key)
        assert ttl > 0
        assert ttl <= 10

    def test_expired_key_returns_empty(
        self, online_store: RedisOnlineStore
    ) -> None:
        """After TTL expires, reading should return an empty dict."""
        online_store.write_online_features(
            feature_view="ttl_expire_test",
            entity_id="u1",
            features={"age": 25},
            ttl_seconds=1,
        )

        # Wait for the key to expire.
        time.sleep(2)

        result = online_store.read_online_features(
            feature_view="ttl_expire_test",
            entity_ids=["u1"],
            features=["age"],
        )

        assert result["u1"] == {}


class TestNonExistentEntity:
    """Tests for reading entities that do not exist in the store."""

    def test_read_nonexistent_returns_empty_dict(
        self, online_store: RedisOnlineStore
    ) -> None:
        """Reading a non-existent entity should return an empty dict."""
        result = online_store.read_online_features(
            feature_view="user_features",
            entity_ids=["nonexistent_entity"],
            features=["age", "balance"],
        )

        assert "nonexistent_entity" in result
        assert result["nonexistent_entity"] == {}

    def test_read_empty_entity_ids(
        self, online_store: RedisOnlineStore
    ) -> None:
        """Reading with an empty entity list should return an empty dict."""
        result = online_store.read_online_features(
            feature_view="user_features",
            entity_ids=[],
            features=["age"],
        )
        assert result == {}

    def test_read_mix_existing_and_nonexistent(
        self, online_store: RedisOnlineStore
    ) -> None:
        """A mix of existing and non-existent entities should return data for existing ones."""
        online_store.write_online_features(
            feature_view="mix_test",
            entity_id="exists",
            features={"score": 0.95},
            ttl_seconds=60,
        )

        result = online_store.read_online_features(
            feature_view="mix_test",
            entity_ids=["exists", "missing"],
            features=["score"],
        )

        assert result["exists"]["score"] == 0.95
        assert result["missing"] == {}
