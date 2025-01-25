"""Redis-backed online feature store with pipeline batch operations."""

import logging
from typing import Any

import msgpack
import redis

from featurestore.exceptions import FeatureStoreError
from featurestore.store.base import OnlineStore

logger = logging.getLogger(__name__)


class RedisOnlineStore(OnlineStore):
    """Online feature store backed by Redis.

    Stores feature values as msgpack-serialized dictionaries keyed by
    ``feature:{feature_view}:{entity_id}``. All batch operations use
    Redis pipelines for single-round-trip efficiency.

    Args:
        client_or_url: Either a :class:`redis.Redis` client instance or a
            Redis connection URL string (e.g. ``redis://localhost:6379/0``).
    """

    def __init__(self, client_or_url: redis.Redis | str) -> None:
        if isinstance(client_or_url, str):
            try:
                self._client: redis.Redis = redis.Redis.from_url(
                    client_or_url, decode_responses=False
                )
            except Exception as exc:
                raise FeatureStoreError(
                    f"Failed to create Redis client: {exc}"
                ) from exc
        else:
            self._client = client_or_url
        logger.info("RedisOnlineStore initialized")

    @property
    def client(self) -> redis.Redis:
        """Return the underlying Redis client."""
        return self._client

    @staticmethod
    def _build_key(feature_view: str, entity_id: str) -> str:
        """Build the Redis key for a feature view and entity.

        Args:
            feature_view: Name of the feature view.
            entity_id: The entity identifier.

        Returns:
            The Redis key string in the format
            ``feature:{feature_view}:{entity_id}``.
        """
        return f"feature:{feature_view}:{entity_id}"

    @staticmethod
    def _serialize(features: dict[str, Any]) -> bytes:
        """Serialize a feature dictionary to msgpack bytes.

        Args:
            features: Dictionary of feature name-value pairs.

        Returns:
            Msgpack-encoded bytes.
        """
        return msgpack.packb(features, use_bin_type=True)

    @staticmethod
    def _deserialize(data: bytes) -> dict[str, Any]:
        """Deserialize msgpack bytes to a feature dictionary.

        Args:
            data: Msgpack-encoded bytes.

        Returns:
            Dictionary of feature name-value pairs.
        """
        return msgpack.unpackb(data, raw=False)

    def read_online_features(
        self,
        feature_view: str,
        entity_ids: list[str],
        features: list[str],
    ) -> dict[str, dict[str, Any]]:
        """Read feature values for a batch of entities using a pipeline.

        Performs a single-round-trip batch GET via a Redis pipeline,
        deserializes the results, and filters to the requested feature
        names.

        Args:
            feature_view: Name of the feature view to read from.
            entity_ids: List of entity identifiers to look up.
            features: List of feature names to return for each entity.

        Returns:
            A dictionary mapping each entity_id to a dictionary of
            feature name-value pairs. Entities not found in the store
            are mapped to an empty dict.

        Raises:
            FeatureStoreError: If the Redis read operation fails.
        """
        if not entity_ids:
            return {}

        logger.debug(
            "Reading online features for '%s': %d entities, %d features",
            feature_view,
            len(entity_ids),
            len(features),
        )

        try:
            pipe = self._client.pipeline(transaction=False)
            for entity_id in entity_ids:
                key = self._build_key(feature_view, str(entity_id))
                pipe.get(key)
            raw_results: list[bytes | None] = pipe.execute()
        except Exception as exc:
            raise FeatureStoreError(
                f"Failed to read online features for '{feature_view}': {exc}"
            ) from exc

        result: dict[str, dict[str, Any]] = {}
        feature_set = set(features)

        for entity_id, raw in zip(entity_ids, raw_results):
            entity_key = str(entity_id)
            if raw is None:
                result[entity_key] = {}
                continue

            try:
                all_features = self._deserialize(raw)
            except Exception as exc:
                logger.warning(
                    "Failed to deserialize features for entity '%s' in "
                    "feature view '%s': %s",
                    entity_key,
                    feature_view,
                    exc,
                )
                result[entity_key] = {}
                continue

            # Filter to only the requested features.
            result[entity_key] = {
                k: v for k, v in all_features.items() if k in feature_set
            }

        logger.debug(
            "Read online features complete: %d entities returned",
            len(result),
        )
        return result

    def write_online_features(
        self,
        feature_view: str,
        entity_id: str,
        features: dict[str, Any],
        ttl_seconds: int,
    ) -> None:
        """Write feature values for a single entity with TTL.

        Serializes the feature dictionary with msgpack and stores it in
        Redis with the specified expiration time.

        Args:
            feature_view: Name of the feature view to write to.
            entity_id: The entity identifier.
            features: Dictionary of feature name-value pairs to store.
            ttl_seconds: Time-to-live in seconds after which the entry
                expires automatically.

        Raises:
            FeatureStoreError: If the Redis write operation fails.
        """
        key = self._build_key(feature_view, str(entity_id))

        logger.debug(
            "Writing online features for '%s' entity '%s': %d features, "
            "ttl=%ds",
            feature_view,
            entity_id,
            len(features),
            ttl_seconds,
        )

        try:
            serialized = self._serialize(features)
            pipe = self._client.pipeline(transaction=False)
            pipe.set(key, serialized)
            pipe.expire(key, ttl_seconds)
            pipe.execute()
        except Exception as exc:
            raise FeatureStoreError(
                f"Failed to write online features for entity '{entity_id}' "
                f"in feature view '{feature_view}': {exc}"
            ) from exc

    def write_online_features_batch(
        self,
        feature_view: str,
        data: list[dict[str, Any]],
        join_key: str,
        ttl_seconds: int,
    ) -> None:
        """Write feature values for a batch of entities using a pipeline.

        Performs a single-round-trip batch write via a Redis pipeline,
        with SET + EXPIRE for each entity.

        Args:
            feature_view: Name of the feature view to write to.
            data: List of dictionaries, each containing the join key and
                feature values for one entity.
            join_key: The column name in each dict that holds the entity
                identifier.
            ttl_seconds: Time-to-live in seconds after which each entry
                expires automatically.

        Raises:
            FeatureStoreError: If the Redis write operation fails or
                a row is missing the join key.
        """
        if not data:
            return

        logger.info(
            "Writing batch of %d entities for feature view '%s' with ttl=%ds",
            len(data),
            feature_view,
            ttl_seconds,
        )

        try:
            pipe = self._client.pipeline(transaction=False)

            for row in data:
                if join_key not in row:
                    raise FeatureStoreError(
                        f"Row is missing join key '{join_key}': {row}"
                    )
                entity_id = str(row[join_key])
                # Build feature dict excluding the join key itself.
                features = {k: v for k, v in row.items() if k != join_key}
                key = self._build_key(feature_view, entity_id)
                serialized = self._serialize(features)
                pipe.set(key, serialized)
                pipe.expire(key, ttl_seconds)

            pipe.execute()
        except FeatureStoreError:
            raise
        except Exception as exc:
            raise FeatureStoreError(
                f"Failed to write batch online features for "
                f"'{feature_view}': {exc}"
            ) from exc

        logger.info(
            "Batch write complete: %d entities written for '%s'",
            len(data),
            feature_view,
        )
